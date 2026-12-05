"""One-step matched Apply experiment on prospectively reserved OSS revision pairs."""

import argparse
from collections import defaultdict
import fcntl
import gzip
import hashlib
from itertools import combinations
import json
import re
from pathlib import Path
import sys

from held_pilot import CAP, EFFORT, GATE, GATE_SHA, ROOT, SEED, file_sha, select
from agent_teacher import recorded_sample, save, sha, visible_prefix
from score import fixture_world, grade, read_jsonl, relation, summarize, target, verified_observation
from tinker_js.multimodal_stage17 import build_multimodal_sft_datums
from tinker_js.spec_to_exec import _read_tinker_api_key

sys.path.insert(0, str(ROOT / "tools/operator_portfolio"))
from attainability.executor.field_metrics import summarize_fields
from attainability.executor.observation_diagnostics import diagnose_full_observation
from ledger import PROJECT_HOLDOUTS, lineages, repo_slug, require_train_language, require_training_lineages

ARMS = ("control", "targeted")
MAX_CTX = 24576
# Same limits, eight equally weighted examples, one optimizer update per arm.
MAX_BATCH_CONTEXT = 98304
MAX_BATCH_TARGET = 3072
LR = 1.5e-5
DEFAULT = ROOT / "runs/operator-repair-transfer/executor"
CONTROL = (
    "faulty-apply-curriculum/apply-train.jsonl",
    "faulty-apply/apply-train.jsonl",
    "partial-native-apply/train.jsonl",
    "partial-native-coreutils/train.jsonl",
)


def frozen_settings(archived_gate=None):
    raw = archived_gate.encode() if archived_gate is not None else GATE.read_bytes()
    gate = json.loads(raw)
    parent = json.loads((ROOT / "tools/operator_portfolio/pilot-checkpoints.json").read_bytes())["pilots"][
        "translation-rl"
    ]["parent_training_checkpoint"]
    if (
        hashlib.sha256(raw).hexdigest() != GATE_SHA
        or not gate["passed"]
        or parent.replace("/weights/", "/sampler_weights/") != gate["checkpoint"]
    ):
        raise ValueError("unbound pilot parent")
    return gate, parent


def renderer_for(model):
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    tok = tokenizer_utils.get_tokenizer(model)
    return renderers.get_renderer(model_info.get_recommended_renderer_name(model), tok), tok


def bind(path, value):
    if path.exists() and json.loads(path.read_bytes()) != value:
        raise ValueError(f"{path}: protocol or previously recorded evidence changed")
    if not path.exists():
        save(path, value)


def training_choices(rows, renderer):
    from tinker_cookbook.renderers import TrainOnWhat

    groups = defaultdict(dict)
    for row in rows:
        if row["split"] != "train" or not row.get("passed") or not grade(row, target(row)):
            raise ValueError(f"unqualified train observation {row['id']}")
        require_train_language(row)
        require_training_lineages(lineages(row), row)
        role, view = row["artifact_role"], row.get("apply_view", "complete")
        group = groups[row["pair_id"]]
        if (role, view) in group:
            raise ValueError(f"duplicate observation in pair {row['pair_id']}")
        group[role, view] = row
    choices, cache = [], {}
    for pair, group in sorted(groups.items()):
        required = {
            (role, view)
            for role in ("faulty", "corrected")
            for view in ("status", "filesystem_delta", "complete")
        }
        if set(group) != required:
            continue
        full = [group[role, "complete"] for role in ("faulty", "corrected")]
        if len({r["fixture"]["input_sha256"] for r in group.values()}) != 1:
            raise ValueError(f"{pair}: training members must share a native invocation")
        if grade(full[0], target(full[1])):
            continue
        # Both full members, and complementary short and delta views. Alternate which
        # member gets each projection across the two training repositories.
        for short, delta in [("faulty", "corrected"), ("corrected", "faulty")]:
            batch = full + [group[short, "status"], group[delta, "filesystem_delta"]]
            for row in batch:
                key = row["id"]
                if key in cache:
                    continue
                try:
                    ds, length = build_multimodal_sft_datums(
                        renderer, TrainOnWhat.CUSTOMIZED, row, max_ctx=MAX_CTX
                    )
                except ValueError as exc:
                    if "exceeds max_ctx" not in str(exc):
                        raise
                    cache[key] = None
                else:
                    if len(ds) != 1:
                        raise ValueError(f"{key}: expected one datum per target")
                    count = sum(w > 0 for w in ds[0].loss_fn_inputs["weights"].data)
                    if count == 0:
                        raise ValueError(f"{key}: empty supervision")
                    cache[key] = (length, count)
            ids = [r["id"] for r in batch]
            if all(cache[key] for key in ids):
                a, b = [verified_observation(r) for r in full]
                features = set()
                if a["exit"] == b["exit"] and a["exception"] != b["exception"]:
                    features.add("same_exit_exception_change")
                if a["world"] != b["world"]:
                    features.add("different_final_worlds")
                if any(obs["exit"] and obs["world"] != r["initial_world"] for r, obs in zip(full, (a, b))):
                    features.add("failed_after_write")
                if any(not obs["world"] for obs in (a, b)):
                    features.add("empty_final_world")
                choices.append((full[0]["oss_repo"], short, ids, features))
    batches = []
    for left, right in combinations(choices, 2):
        if left[0] == right[0] or left[1] == right[1]:
            continue
        ids = left[2] + right[2]
        context = sum(cache[i][0] for i in ids)
        tokens = sum(cache[i][1] for i in ids)
        if context <= MAX_BATCH_CONTEXT and tokens <= MAX_BATCH_TARGET:
            batches.append(
                {
                    "ids": ids,
                    "context_tokens": context,
                    "supervised_tokens": tokens,
                    "native_features": sorted(left[3] | right[3]),
                }
            )
    if not batches:
        raise ValueError("no eligible two-repository native training batch")
    return batches


def plan(args, renderer, tokenizer, gate, parent):
    paths = {"control": [ROOT / "runs" / k for k in CONTROL], "targeted": args.train}
    rows, input_hashes = {}, {}
    for arm, shards in paths.items():
        rows[arm], input_hashes[arm] = [], []
        for shard in shards:
            raw = gzip.decompress(shard.read_bytes()) if shard.suffix == ".gz" else shard.read_bytes()
            rows[arm].extend(json.loads(line) for line in raw.splitlines() if line.strip())
            input_hashes[arm].append(hashlib.sha256(raw).hexdigest())
    for group in rows.values():
        for row in group:
            if row.get("initial_world") is None:
                row["initial_world"] = fixture_world(
                    json.loads(row["messages"][0]["content"].rsplit("\n\nFixture\n", 1)[1])
                )
    choices = {arm: training_choices(group, renderer) for arm, group in rows.items()}
    previous = None
    if args.grounded_followup:
        previous = json.loads(Path(__file__).with_name("transfer-observed.json").read_bytes())["protocol"]
        archive = gzip.decompress(Path(__file__).with_name("transfer-train.jsonl.gz").read_bytes())
        if [hashlib.sha256(archive).hexdigest()] != previous["train_sha256"]["targeted"]:
            raise ValueError("unbound original inputs")

        def labels(dataset):
            return {r["id"]: (r["verifier"], target(r)) for r in dataset}

        if labels(rows["targeted"]) != labels(json.loads(line) for line in archive.splitlines()):
            raise ValueError("grounding changed a native answer or verifier")
        for arm in ARMS:
            choices[arm] = [c for c in choices[arm] if c["ids"] == previous["train"][arm]["ids"]]
            if len(choices[arm]) != 1:
                raise ValueError(f"{arm}: original examples no longer fit the fixed budget")
    # Prefer targeted batches exercising the native mechanisms, then match the two token budgets.
    # Only training data enters batch selection.
    pair = min(
        ((a, b) for a in choices["control"] for b in choices["targeted"]),
        key=lambda ab: (
            -len(ab[1]["native_features"]),
            abs(ab[0]["supervised_tokens"] - ab[1]["supervised_tokens"]),
            abs(ab[0]["context_tokens"] - ab[1]["context_tokens"]),
            ab[0]["ids"],
            ab[1]["ids"],
        ),
    )
    held = read_jsonl(args.held)
    for row in held:
        if (
            row["split"] != "heldout"
            or PROJECT_HOLDOUTS.get(repo_slug(row["oss_repo"])) != "paired execution development panel"
        ):
            raise ValueError(f"unreserved held repository: {row['oss_repo']}")
    chosen = select(held, lambda t: len(tokenizer.encode(t)))
    if len({r["id"] for r in chosen}) != 4:
        raise ValueError("held sampling requires four unique rows")
    agreeing = defaultdict(list)
    for row in held:
        if row.get("apply_view") == "complete":
            agreeing[row["oss_repo"], row["fixture"]["test_case"], row["pair_id"]].append(row)
    for _, pair_rows in sorted(agreeing.items()):
        if (
            len(pair_rows) == 2
            and relation(pair_rows) == "agreement"
            and all(grade(r, target(r)) and len(tokenizer.encode(target(r))) <= CAP for r in pair_rows)
        ):
            chosen.extend(sorted(pair_rows, key=lambda row: row["id"]))
            break
    training_ids = {row["id"] for group in rows.values() for row in group}
    if training_ids.intersection(r["id"] for r in held):
        raise ValueError("train/held identity overlap")
    protocol = {
        "gate": GATE_SHA,
        "parent": parent,
        "frozen": gate["checkpoint"],
        "model": gate["model"],
        "held_sha256": file_sha(args.held),
        "held_ids": [r["id"] for r in chosen],
        "train_sha256": input_hashes,
        "train": dict(zip(ARMS, pair)),
        "seed": SEED,
        "max_reply": CAP,
        "lr": LR,
        "steps": 1,
        "context_limit": MAX_CTX,
        "batch_context_limit": MAX_BATCH_CONTEXT,
        "batch_target_limit": MAX_BATCH_TARGET,
    }
    if previous:
        for key in previous.keys() - {"train", "train_sha256"}:
            if protocol[key] != previous[key]:
                raise ValueError(f"grounded follow-up differs on {key}")
        if (
            input_hashes["control"] != previous["train_sha256"]["control"]
            or protocol["train"]["targeted"]["supervised_tokens"]
            != previous["train"]["targeted"]["supervised_tokens"]
        ):
            raise ValueError("grounding changed the control or supervised-token count")
        protocol["matched_protocol_sha256"] = sha(previous)
    bind(args.out / "protocol.json", protocol)
    return protocol, rows, chosen


def fit(arm, config, rows, renderer, folder):
    import tinker
    from tinker_cookbook.renderers import TrainOnWhat

    receipt = folder / "fit.json"
    binding = {"protocol_sha256": sha(config), "arm": arm}
    if receipt.exists():
        value = json.loads(receipt.read_bytes())
        if not binding.items() <= value.items():
            raise ValueError("fit receipt differs from protocol")
        return value["checkpoint"]
    ids = config["train"][arm]["ids"]
    by_id = {r["id"]: r for r in rows}
    ds = [
        build_multimodal_sft_datums(renderer, TrainOnWhat.CUSTOMIZED, by_id[k], max_ctx=MAX_CTX)[0][0]
        for k in ids
    ]
    if (folder / "update-issued.json").exists():
        raise ValueError("unreconciled pilot update")
    client = (
        tinker.ServiceClient(api_key=_read_tinker_api_key())
        .create_training_client_from_state(config["parent"])
        .result(timeout=900)
    )
    client.forward_backward(ds, loss_fn="cross_entropy").result(timeout=360)
    bind(folder / "update-issued.json", binding)
    client.optim_step(tinker.types.AdamParams(learning_rate=LR, grad_clip_norm=1)).result(timeout=180)
    checkpoint = (
        client.save_weights_for_sampler(name="native-execution-" + arm + "-step1").result(timeout=240).path
    )
    bind(receipt, {**binding, "checkpoint": checkpoint})
    return checkpoint


def evaluate(arm, config, chosen, renderer, folder, sample, archive=None):
    import tinker

    checkpoint = (
        config["frozen"] if arm == "frozen" else json.loads((folder / "fit.json").read_bytes())["checkpoint"]
    )
    samples, raw, errors, diagnostics = {}, {}, {}, {}
    prefix = visible_prefix(renderer, EFFORT)
    sampler = None
    for row in chosen:
        key = row["id"]
        prompt = renderer.build_generation_prompt([row["messages"][0]], effort=EFFORT)
        prompt = tinker.ModelInput.from_ints(prompt.to_ints() + prefix)
        if int(prompt.length) + CAP > MAX_CTX:
            raise ValueError("held prompt exceeds context cap")
        capture = folder / (hashlib.sha256(key.encode()).hexdigest()[:20] + ".private.json")
        if archive is not None:
            s = archive["samples"][key]
            if (s["prompt_sha256"], s["prompt_tokens"], s["cap"]) != (
                sha(prompt.to_ints()),
                int(prompt.length),
                CAP,
            ) or not 0 <= s["tokens"] <= CAP:
                raise ValueError(f"{key}: archived response disagrees with public prompt or budget")
        else:
            if not capture.exists() and not sample:
                raise FileNotFoundError(capture)
            try:
                if not capture.exists() and sampler is None:
                    sampler = (
                        tinker.ServiceClient(api_key=_read_tinker_api_key())
                        .create_sampling_client(model_path=checkpoint)
                        .result(timeout=120)
                    )
                s = recorded_sample(capture, sampler, renderer, prompt, CAP, prefix, SEED)
            except Exception as exc:
                errors[key] = str(exc)
                continue
        raw[key] = s["visible"]
        implementation = (
            row["messages"][0]["content"].split("\n\nImplementation\n", 1)[1].rsplit("\n\nFixture\n", 1)[0]
        )
        paths = re.findall(r"^([\w./-]+\.(?:py|js))\n```\n", implementation, re.M)
        if not paths:
            raise ValueError(f"{key}: expected a named source file in the public prompt")
        diagnostics[key] = diagnose_full_observation(
            s["visible"],
            gold_json=target(row),
            implementation_paths=paths,
            initial_paths=row["initial_world"],
        )
        samples[key] = {
            k: s[k]
            for k in ("visible", "parsed", "stop_reason", "tokens", "prompt_sha256", "prompt_tokens", "cap")
        }
    strict = {
        k: raw[k]
        for k, s in samples.items()
        if s["parsed"] and s["stop_reason"] not in {"length", "max_length", "max_tokens"}
    }
    result = summarize(chosen, strict)
    fields = summarize_fields(chosen, raw, strict)
    report = {
        "protocol_sha256": sha(config),
        "arm": arm,
        "checkpoint": checkpoint,
        "samples": samples,
        "scores": result["groups"]["all"],
        "pairs": result["per_pair"],
        "errors": errors,
        "fields": fields["groups"]["all"],
        "fields_by_row": fields["per_row"],
        "diagnostics": diagnostics,
    }
    if archive is not None and report != archive:
        raise ValueError(f"{arm}: rescored visible predictions differ from archive")
    save(folder / "results.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "fit", "sample", "replay"))
    parser.add_argument("--arm", choices=("frozen", *ARMS))
    parser.add_argument(
        "--train",
        type=Path,
        nargs="+",
        default=[Path(__file__).with_name("transfer-train.jsonl.gz")],
        help="Targeted pilot inputs, optionally gzip compressed",
    )
    parser.add_argument(
        "--grounded-followup",
        action="store_true",
        help="Fix training IDs, targets, held requests and limits to the original experiment",
    )
    parser.add_argument("--held", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument(
        "--archive", type=Path, help="Portable evidence JSON containing protocol, fits and visible results"
    )
    args = parser.parse_args()
    if args.archive and args.action != "replay":
        parser.error("archived responses are for offline replay")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.action != "prepare" and (not args.arm or args.arm == "frozen" and args.action == "fit"):
        parser.error("specify an eligible arm")
    evidence = json.loads(args.archive.read_bytes()) if args.archive else None
    gate, parent = frozen_settings(evidence["gate_json"] if evidence else None)
    renderer, tokenizer = renderer_for(gate["model"])
    with (args.out / "plan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config, rows, chosen = plan(args, renderer, tokenizer, gate, parent)
    if args.action == "prepare":
        print(json.dumps(config["train"], indent=2))
        return
    folder = args.out / args.arm
    folder.mkdir(exist_ok=True)
    with (folder / "arm.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.action == "fit":
            print(fit(args.arm, config, rows[args.arm], renderer, folder))
        else:
            archived = None
            if evidence:
                if config != evidence["protocol"]:
                    raise ValueError("portable pilot protocol mismatch")
                if args.arm in ARMS:
                    saved = evidence["fits"][args.arm]
                    if saved["protocol_sha256"] != sha(config) or saved["arm"] != args.arm:
                        raise ValueError("archived checkpoint is not bound to this arm")
                    bind(folder / "fit.json", saved)
                archived = evidence["results"][args.arm]
            report = evaluate(args.arm, config, chosen, renderer, folder, args.action == "sample", archived)
            print(json.dumps(report["scores"], indent=2))
            if report["errors"]:
                raise RuntimeError(report["errors"])


if __name__ == "__main__":
    main()
