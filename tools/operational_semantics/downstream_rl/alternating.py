#!/usr/bin/env python3
"""Build a frozen alternating Stage17 SFT/OPSD recipe without opening a service client."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "training"))

from tinker_js.likelihood_opsd_rl import build_privileged_hint_text
from tinker_multimodal.downstream_package import verify_downstream
from tinker_multimodal.encoder_downstream import validate_encoder_row
from tinker_multimodal.pseudo_notation import restore_module
from tinker_multimodal.pseudo_text import parse

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
ROLES = ("encoder", "executor")
HEX = re.compile(r"[0-9a-f]{64}")
REV = re.compile(r"[0-9a-f]{40}")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != raw:
        raise ValueError(f"{path}: existing frozen plan differs")
    if not path.exists():
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
            tmp.write(raw)
        Path(tmp.name).replace(path)


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def lineage(repo):
    repo = repo.lower().rstrip("/").removesuffix(".git")
    return repo.removeprefix("https://").removeprefix("http://").removeprefix("github.com/")


def row_lineages(row):
    projects = {lineage(row["oss_repo"])}

    def collect(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in {"repo", "repository", "oss_repo"} and isinstance(child, str):
                    projects.add(lineage(child))
                elif isinstance(child, (dict, list)):
                    collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)

    collect(row.get("provenance"))
    return projects


def source(path, name):
    return {"name": name, "path": str(path.resolve()), "sha256": file_digest(path), "required": True}


def validate_public(data, role):
    paired = {}
    counts = set()
    for row in data:
        if row.get("split") != "train" or row.get("passed") is not True:
            raise ValueError(f"{role}: expected verified public training rows")
        package = lineage(row["oss_repo"])
        revision = row["oss_commit"]
        if not package or not REV.fullmatch(revision) or not row["oss_license"]:
            raise ValueError(f"{role}: missing source provenance")
        messages = row["messages"]
        if len(messages) < 2 or messages[-1]["role"] != "assistant" or not messages[-1].get("content"):
            raise ValueError(f"{role}: missing SFT and OPSD target")
        trace = row.get("mechanistic_trace")
        if not isinstance(trace, str) or not trace.strip() or any(
            trace in str(message.get("content")) for message in messages[:-1]
        ) or "<mechanistic_trace>" not in build_privileged_hint_text(messages, turn_msg_index=len(messages) - 1, row=row):
            raise ValueError(f"{role}: missing or leaked teacher-only native trace")
        native = row["native_output_sha256"]
        artifact = row["artifact_sha256"]
        case = row["native_corpus_id"]
        if not isinstance(case, str) or not case or not HEX.fullmatch(native) or not HEX.fullmatch(artifact):
            raise ValueError(f"{role}: missing paired native or artifact identity")
        if role == "executor":
            verifier = row["verifier"]
            if (verifier["kind"] != "neural_package_apply"
                    or digest(json.loads(verifier["expected_json"])) != native
                    or not verify_downstream(row, messages[-1]["content"])["passed"]):
                raise ValueError("Executor target does not match the paired native observation")
        else:
            modules = json.loads(messages[-1]["content"])
            if not isinstance(modules, dict) or not modules or digest({
                name: restore_module(module) for name, module in modules.items()
            }) != artifact:
                raise ValueError("Encoder SFT target does not restore the paired shared-IR artifact")
        identity = case, artifact
        metadata = package, revision, row["oss_license"], native
        if identity in paired and paired[identity] != metadata:
            raise ValueError(f"{role}: disagrees on one paired target's identity")
        paired[identity] = metadata
        ident = row["id"]
        if ident in counts:
            raise ValueError(f"{role}: duplicate training ID {ident}")
        counts.add(ident)
    if not paired:
        raise ValueError(f"{role}: empty public corpus")
    return paired


def sampler(value):
    if value == "base" or value.startswith("tinker://") and "/sampler_weights/" in value:
        return value
    raise ValueError("Expected base or an explicit frozen sampler weights URI")


def initial(value):
    if value is None:
        return None
    if value.startswith("tinker://") and "/weights/" in value and "/sampler_weights/" not in value:
        return value
    raise ValueError("Expected a training-state weights URI for the learner")


def phase_config(args, role, path, workspace):
    teacher = sampler(getattr(args, role + "_teacher"))
    name = f"shared_vocabulary_{role}"
    pool = source(path, name)
    replay_pool = {
        **pool, "dedup_group": name + "_replay",
        "dedup_fields": ["artifact_sha256"] if role == "encoder" else ["native_corpus_id", "artifact_sha256"],
    }
    likelihood_pool = {**pool, "dedup_group": name + "_opsd", "dedup_fields": ["native_corpus_id", "artifact_sha256"]}
    cfg = {
        "model": args.model, "initial_checkpoint": initial(getattr(args, role + "_initial")),
        "output_dir": str((args.out / (role + "-run")).resolve()),
        "rl_steps": args.steps, "effort": 0.4, "max_ctx": args.max_ctx,
        "max_tokens": args.max_tokens, "likelihood_rl_max_thought_tokens": args.thought_tokens,
        "single_tasks_per_step": 0, "bridge_tasks_per_step": 0,
        "vloop_tasks_per_step": 0, "num_every_n_steps": 0,
        "group_size": 4, "likelihood_rl_tasks_per_step": args.tasks_per_step,
        "likelihood_rl_max_turns_per_row": 1, "opsd_coef": 0.25,
        "target_anchor_weight": 0.25,
        "replay_every_n_steps": 1, "replay_batch_size": args.tasks_per_step,
        "replay_sources": [replay_pool], "likelihood_rl_sources": [likelihood_pool],
        "reference_checkpoint": sampler(args.anchor), "reference_kl_coef": 0.05,
        "specialist_teacher_checkpoints": {f"source:{name}": teacher},
        "require_specialist_teachers": True,
    }
    if role == "encoder" and workspace:
        workspace_name = "shared_vocabulary_encoder_environment"
        cfg.update(
            visual_loop_sources=[source(workspace, workspace_name)], vloop_tasks_per_step=1,
            vloop_max_turns=24, downstream_encoder_sources=[workspace_name],
            downstream_executor_checkpoint=sampler(args.counterpart),
            downstream_executor_max_tokens=args.executor_max_tokens,
        )
        cfg["specialist_teacher_checkpoints"][f"source:{workspace_name}"] = teacher
    return cfg


def preflight(args, public_rows, public_files):
    # Load the same cached renderer as the actual trainer. Never create a service client.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.likelihood_opsd_rl import extract_turn_targets_from_row, resolve_thinking_token_ids
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    tokenizer = tokenizer_utils.get_tokenizer(args.model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(args.model), tokenizer)
    ids = resolve_thinking_token_ids(renderer, tokenizer)
    results, failed_pairs = {}, set()
    for role, data in public_rows.items():
        results[role] = []
        for row in data:
            result = {"id": row["id"], "native_corpus_id": row["native_corpus_id"],
                      "artifact_sha256": row["artifact_sha256"], "errors": []}
            try:
                datums, length = build_multimodal_sft_datums(
                    renderer, renderers.TrainOnWhat.CUSTOMIZED, row, effort=0.4, max_ctx=args.max_ctx
                )
                result["sft_context_tokens"] = length
                result["sft_datums"] = len(datums)
                if not datums:
                    result["errors"].append("no_sft_datums")
            except ValueError as exc:
                result["errors"].append(str(exc))
            try:
                targets = extract_turn_targets_from_row(renderer, row, ids, effort=0.4, max_ctx=args.max_ctx)
                result["opsd_turns"] = len(targets)
                budgets = []
                for target in targets:
                    student = target["thinking_prompt_mi"]
                    teacher = target["teacher_thinking_prompt_mi"]
                    action = len(target["target_action_tokens"])
                    if teacher is None:
                        continue
                    student_budget = max(0, min(args.thought_tokens, args.max_ctx - 64 - student.length - action))
                    teacher_budget = max(0, min(student_budget, args.max_ctx - teacher.length))
                    budgets.append(int(teacher_budget))
                result["teacher_thought_budgets"] = budgets
                if not budgets or min(budgets) < 64 or len(budgets) != len(targets):
                    result["errors"].append("no_eligible_privileged_opsd_budget")
            except ValueError as exc:
                result["errors"].append(str(exc))
            if result["errors"]:
                failed_pairs.add((result["native_corpus_id"], result["artifact_sha256"]))
            results[role].append(result)
    ready = not failed_pairs
    write(args.out / "context-preflight.json", {
        "ready": ready, "roles": {role: len(data) for role, data in public_rows.items()},
        "source_sha256": {role: file_digest(path) for role, path in public_files.items()},
        "model": args.model, "max_ctx": args.max_ctx, "thought_tokens": args.thought_tokens,
        "pair_failures": [{"native_corpus_id": case, "artifact_sha256": artifact}
                          for case, artifact in sorted(failed_pairs)],
        "results": results,
    })
    return ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, default=ROOT / "runs/shared-vocabulary")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    for role in ROLES:
        parser.add_argument(f"--{role}-initial")
        parser.add_argument(f"--{role}-teacher", default="base")
    parser.add_argument("--anchor", default="base")
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--counterpart")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--tasks-per-step", type=int, default=2)
    parser.add_argument("--max-ctx", type=int, default=65536)
    parser.add_argument("--max-tokens", type=int, default=6144)
    parser.add_argument("--thought-tokens", type=int, default=2048)
    parser.add_argument("--executor-max-tokens", type=int, default=2048)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.tasks_per_step < 1 or not 0 < args.thought_tokens < args.max_ctx or not 0 < args.max_tokens < args.max_ctx:
        parser.error("Expected positive phase budgets within the model context")
    if bool(args.workspace) != bool(args.counterpart):
        parser.error("--workspace and --counterpart are required together")
    paired, public_files, public_rows = {}, {}, {}
    for role in ROLES:
        path = args.public / f"{role}.jsonl"
        public_files[role] = path
        public_rows[role] = rows(path)
        paired[role] = validate_public(public_rows[role], role)
    if paired["encoder"] != paired["executor"]:
        raise ValueError("Encoder and executor public pools have different native cases, labels, or artifacts")
    for row in public_rows["executor"]:
        prompt = "\n".join(message["content"] for message in row["messages"][:-1] if message["role"] == "user")
        section = prompt.partition("\nEntry: ")[2].partition("\nInitial world and calls: ")[0]
        block = section.split("\n")[1:]  # Entry line precedes one three-line module record per file.
        if not block or len(block) % 3:
            raise ValueError("Malformed executor artifact rendering")
        decoded = {block[i]: parse(block[i + 1] + "\n" + block[i + 2]) for i in range(0, len(block), 3)}
        if len(decoded) * 3 != len(block) or digest(decoded) != row["artifact_sha256"]:
            raise ValueError("Executor question does not contain the exact artifact from encoder supervision")
    ready = preflight(args, public_rows, public_files)
    if not ready:
        print("Paired context preflight failed. See context-preflight.json.", file=sys.stderr)
        return 2
    if args.preflight_only:
        print("All paired rows fit both SFT and privileged OPSD context.")
        return 0
    if args.workspace:
        workspace_rows = rows(args.workspace)
        if not workspace_rows:
            raise ValueError("Empty optional encoder environment pool")
        known = {(repo, revision) for repo, revision, _, _ in paired["encoder"].values()}
        for row in workspace_rows:
            validate_encoder_row(row)
            if (lineage(row["oss_repo"]), row["oss_commit"]) not in known:
                raise ValueError("Counterpart workspace project is absent from public paired supervision")

    plans = {
        "public": {role: source(path, role) for role, path in public_files.items()},
        "paired_cases": len({case for case, _ in paired["encoder"]}),
        "paired_artifacts": len({artifact for _, artifact in paired["encoder"]}),
        "public_lineages": sorted({repo for repo, _, _, _ in paired["encoder"].values()}),
        "phase_order": [
            {"role": "encoder", "counterpart": args.counterpart, "config": "encoder.json"},
            {"role": "executor", "input": "native-verified public artifacts frozen before this phase",
             "config": "executor.json"},
        ],
        "advance_requires": "After an encoder phase, publish and verify new artifacts before generating the next "
                            "executor recipe; admit a new round only after the held-lineage matrix qualifies.",
    }
    for role in ROLES:
        path = args.out / f"{role}.json"
        write(path, phase_config(args, role, public_files[role], args.workspace if role == "encoder" else None))
    write(args.out / "plan.json", plans)
    if args.dry_run:
        for role in ROLES:
            process = subprocess.run(
                [sys.executable, "-m", "tinker_js.stage17b_unified_rl", "--dry-run",
                 "--config", str(args.out / f"{role}.json")],
                cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "training"),
                               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
                capture_output=True, text=True, timeout=180, check=True,
            )
            result = json.loads(process.stdout)
            if not (result["mode"] == "dry_run" and result["checked_replay"] and result["checked_likelihood"]):
                raise ValueError(f"{role}: Stage17 did not check both SFT replay and OPSD pools")
            write(args.out / f"{role}-dry-run.json", result)
    print(json.dumps(plans, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
