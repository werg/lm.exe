#!/usr/bin/env python3
"""Train and evaluate a gated, public-only downstream neural IR Apply pilot."""

import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[3]
OPERATIONAL = ROOT / "tools/operational_semantics"
CURRICULUM = ROOT / "tools/interpreter_encoder/curriculum_gettext"
for path in (ROOT / "training", OPERATIONAL, CURRICULUM):
    sys.path.insert(0, str(path))

import neural_interpreter as existing
from corpus import apply_prompt, load_jsonl, write_jsonl
from evaluate import SYSTEM, sample_jobs
from tinker_js.canary_gate import require_passing_canary
from tinker_multimodal.pseudo_notation import module_reference, restore_module
from tinker_multimodal.pseudo_runner import run as run_pseudo
from tinker_multimodal.pseudo_text import parse, reference, render
from tinker_multimodal.semantic_json import observation

LANGUAGES = ("jq", "pointer", "gettext")
CASES_PER_LANGUAGE = 5
TRAIN_STEPS = 2
LEARNING_RATE = 1.5e-5
MAX_CONTEXT = 16384
GENERATION_CAP = 2048


def retain(gate, jobs, path, effort, visible):
    cached = {row["job"]: row for row in load_jsonl(path)} if path.exists() else {}
    records = {}
    for job, prompt, cap in jobs:
        old = cached.get(job, {})
        if (old.get("checkpoint") == gate["checkpoint"] and old.get("prompt_sha256") == digest(prompt)
                and old.get("effort") == effort and old.get("max_tokens") == cap
                and old.get("visible_mode") is visible and "text" in old):
            records[job] = old

    for attempt in range(2):
        missing = [job for job in jobs if job[0] not in records or "text" not in records[job[0]]]
        if not missing:
            break
        attempt_file = path.with_name(f"{path.stem}.attempt-{attempt + 1}.jsonl")
        fresh = sample_jobs(gate, missing, attempt_file, effort, visible_channel=visible)
        for job, record in fresh.items():
            previous = records.get(job, {})
            records[job] = {
                **record, "checkpoint": gate["checkpoint"], "effort": effort, "visible_mode": visible,
                "failed_attempts": int(previous.get("failed_attempts", 0)) + int(bool(record.get("error"))),
            }
        write_jsonl(path, [records[key] for key in sorted(records)])
    return records


def digest(raw):
    return hashlib.sha256(raw if isinstance(raw, bytes) else raw.encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def observe(text):
    return observation(text.encode())


def repo_identity(path):
    return (urlparse(path).path if "://" in path else path).strip("/").removesuffix(".git").lower()


def stable(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def case_key(case):
    return case["language"] + "/" + case["id"]


def presentation(ir):
    document = existing.canonical(existing.module_document(ir))
    compact = render(ir)
    if stable(parse(compact)) != stable(ir):
        raise ValueError("Text representation changed the shared tree")
    return {"positional_json": document, "shared_text": compact}


def artifact_sources(runs):
    source = runs / "neural-interpreter-apply"
    frozen = read(source / "frozen-encoders.json")
    artifacts = {}
    for language in ("pointer", "jq"):
        record = frozen[language + "/qualified"]
        path = source / "ir" / f"{record['sha256']}.json"
        raw = path.read_bytes()
        if digest(raw) != record["sha256"]:
            raise ValueError(f"{language} artifact differs from its frozen manifest")
        ir = restore_module(json.loads(raw))
        artifacts[language] = {"ir": ir, "payloads": presentation(ir), "path": str(path),
                               "sha256": record["sha256"]}
    directory = runs / "interpreter-encoder-neural-ir"
    path = directory / "frozen-interpreter.json"
    document = read(path)
    sha = digest(existing.canonical(document))
    if sha != read(directory / "encoder-identity.json")["artifact_sha256"]:
        raise ValueError("Gettext artifact differs from its frozen manifest")
    ir = restore_module(document)
    artifacts["gettext"] = {"ir": ir, "payloads": presentation(ir), "path": str(path), "sha256": sha}
    return artifacts, frozen


def gettext_cases(runs, split):
    panel = "public" if split == "train" else "blind"
    for row in load_jsonl(runs / "interpreter-encoder" / f"{panel}.jsonl"):
        pin = row["provenance"]
        yield {"id": row["id"], "language": "gettext", "args": [row["expression"], row["counts"], row["nplurals"]],
               "query": row, "gold": existing.canonical(row["expected"]), "repo": pin["repo"],
               "revision": pin["revision"], "split": split}


def prompts(case, artifact, public_source=None):
    raw = artifact["payloads"]["positional_json"]
    compact = artifact["payloads"]["shared_text"]
    if case["language"] == "gettext":
        positional = (
            apply_prompt(case["query"]) + "\n\nUse the frozen shared interpreter below as instructions. "
            "Read the representation and apply its exported function to the expression, counts and nplurals. "
            "Produce the resulting JSON array yourself.\n\n" + module_reference()
            + "\n\nFrozen interpreter\n" + raw
        )
    else:
        positional = public_source or existing.prompt(case, raw)
    if positional.count(raw) != 1 or positional.count(module_reference()) != 1:
        raise ValueError("Expected the approved positional prompt with one frozen interpreter")
    return {"positional_json": positional,
            "shared_text": positional.replace(raw, compact, 1).replace(module_reference(), reference(), 1)}


def diversity_key(case):
    value = json.loads(case["gold"])
    if isinstance(value, list):
        return ("array", min(len(value), 3), tuple(sorted({type(item).__name__ for item in value})))
    return (type(value).__name__,)


def balanced(cases):
    buckets = defaultdict(list)
    for case in sorted(cases, key=lambda row: digest(case_key(row))):
        buckets[diversity_key(case)].append(case)
    flattened = []
    while any(buckets.values()):
        for signature in sorted(buckets):
            if buckets[signature]:
                flattened.append(buckets[signature].pop(0))
    return flattened[:CASES_PER_LANGUAGE]


def matching_native(artifacts, frozen, runs, cases):
    verified = {}
    for language in LANGUAGES:
        selected = [case for case in cases if case["language"] == language]
        if language == "gettext":
            outputs = {case["id"]: existing.canonical(run_pseudo("apply-one", ir=artifacts[language]["ir"],
                                                                  args=case["args"])) for case in selected}
        else:
            outputs = existing.vm_outputs(runs / "neural-interpreter-apply", frozen[language + "/qualified"], selected)
        for case in selected:
            answer = outputs[case["id"]]
            verified[case_key(case)] = answer is not None and observe(answer) == observe(case["gold"])
    return verified


def build_data(runs, out):
    artifacts, frozen = artifact_sources(runs)
    public = existing.cases(runs, "train") + list(gettext_cases(runs, "train"))
    source_path = runs / "neural-interpreter-apply/train.jsonl"
    supplied = {row["id"]: row for row in load_jsonl(source_path)}
    available = []
    for case in public:
        if case["language"] == "gettext":
            available.append(case)
            continue
        name = f"neural-apply/{case['language']}/qualified/{existing.key(case['id'])[:18]}"
        reference_row = supplied.get(name)
        if reference_row is None:
            continue
        first, last = reference_row["messages"]
        if (reference_row["split"] != "train" or reference_row["oss_repo"] != case["repo"]
                or reference_row["oss_commit"] != case["revision"]
                or reference_row["encoded_interpreter_sha256"] != artifacts[case["language"]]["sha256"]
                or first != {"role": "user", "content": existing.prompt(case, artifacts[case["language"]]["payloads"]["positional_json"])}
                or last["role"] != "assistant" or observe(last["content"]) != observe(case["gold"])):
            raise ValueError(f"Public source is not equivalent to registered native evidence for {name}")
        available.append({**case, "public_prompt": first["content"]})
    verification = matching_native(artifacts, frozen, runs, available)
    selected = [
        case for language in LANGUAGES
        for case in balanced([row for row in available if row["language"] == language and verification[case_key(row)]])
    ]
    if Counter(case["language"] for case in selected) != {lang: CASES_PER_LANGUAGE for lang in LANGUAGES}:
        raise ValueError("Insufficient independently verified public cases for a balanced cohort")
    blind = existing.cases(runs, "blind") + list(gettext_cases(runs, "blind"))
    # Select blind cases by input order only, before running verification or scoring.
    blind = [case for language in LANGUAGES for case in sorted(
        (row for row in blind if row["language"] == language), key=lambda row: digest(case_key(row))
    )[:CASES_PER_LANGUAGE]]
    for language in LANGUAGES:
        train = [row for row in selected if row["language"] == language]
        test = [row for row in blind if row["language"] == language]
        if len(test) != CASES_PER_LANGUAGE or {repo_identity(row["repo"]) for row in train} & {
            repo_identity(row["repo"]) for row in test
        } or {stable(row["args"]) for row in train} & {stable(row["args"]) for row in test}:
            raise ValueError(f"{language} training and held-out inputs are not disjoint")
    # VM results qualify public training references and are an independent control on blind labels.
    # An out-of-scope blind result stays in the evaluation panel.
    blind_verification = matching_native(artifacts, frozen, runs, blind)
    train_rows, eval_rows = [], []
    for case in selected + blind:
        language = case["language"]
        is_train = case["split"] == "train"
        for arm, prompt in prompts(case, artifacts[language], case.get("public_prompt")).items():
            row = {
                "id": f"{arm}/{case_key(case)}", "split": "train" if is_train else "eval",
                "language": language, "rendering": arm, "oss_repo": case["repo"], "oss_commit": case["revision"],
                "encoded_interpreter_sha256": artifacts[language]["sha256"],
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            }
            if is_train:
                row["messages"].append({"role": "assistant", "content": case["gold"]})
                row["passed"] = True
                train_rows.append(row)
            else:
                eval_rows.append({**row, "native_gold": case["gold"],
                                  "vm_matches_native": blind_verification[case_key(case)]})
    immutable = out / "input-protocol.json"
    train_path, eval_path = out / "verified-train.jsonl", out / "heldout.private.jsonl"
    protocol = {
        "source_sha256": digest(source_path.read_bytes()),
        "artifacts": {lang: {key: item[key] for key in ("path", "sha256")} for lang, item in artifacts.items()},
        "training_rows": len(train_rows), "evaluation_rows": len(eval_rows),
        "per_language_per_rendering": CASES_PER_LANGUAGE, "training_steps": TRAIN_STEPS,
        "learn_rate": LEARNING_RATE, "training_max_context": MAX_CONTEXT, "apply_completion_cap": GENERATION_CAP,
        "source_partitions": {
            language: {split: sorted({row["repo"] for row in panel if row["language"] == language})
                       for split, panel in (("train", selected), ("heldout", blind))}
            for language in LANGUAGES
        },
    }
    for path, rows, key in ((train_path, train_rows, "train_sha256"), (eval_path, eval_rows, "heldout_sha256")):
        staging = out / f"{path.stem}.staging.jsonl"
        write_jsonl(staging, rows)
        protocol[key] = digest(staging.read_bytes())
        if path.exists() and digest(path.read_bytes()) != protocol[key]:
            raise ValueError(f"Existing frozen cohort changed at {path}")
        staging.replace(path)
    if immutable.exists() and read(immutable) != protocol:
        raise ValueError("Existing output was prepared with another protocol")
    write(immutable, protocol)
    return protocol


def prepare(args):
    with (args.output / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        protocol = args.output / "input-protocol.json"
        if not protocol.exists():
            build_data(args.runs, args.output)
        result = read(protocol)
        for name, key in (("verified-train.jsonl", "train_sha256"), ("heldout.private.jsonl", "heldout_sha256")):
            if digest((args.output / name).read_bytes()) != result[key]:
                raise ValueError(f"Frozen {name} has changed")
        return result


def export_course(args, protocol):
    """Emit verifier-ready public tasks without opening the held-out cohort."""
    path = args.output / "verified-train.jsonl"
    if digest(path.read_bytes()) != protocol["train_sha256"]:
        raise ValueError("Frozen public training rows have changed")
    supplied = load_jsonl(args.runs / "neural-interpreter-apply/train.jsonl")
    licenses = {(row["oss_repo"], row["oss_commit"]): row["oss_license"] for row in supplied}
    for row in load_jsonl(args.runs / "interpreter-encoder/public.jsonl"):
        pin = row["provenance"]
        licenses[pin["repo"], pin["revision"]] = pin["license"]
    records = []
    for row in load_jsonl(args.output / "verified-train.jsonl"):
        if row.get("split") != "train" or row.get("passed") is not True:
            raise ValueError("Course export requires qualified public native tasks")
        answer = row["messages"][-1]
        if answer["role"] != "assistant":
            raise ValueError("Missing canonical native answer")
        observe(answer["content"])
        records.append({
            **row, "task_mode": "neural_interpreter_apply",
            "oss_license": licenses[row["oss_repo"], row["oss_commit"]],
            "verifier": {"kind": "neural_interpreter_apply", "expected_json": answer["content"]},
        })
    course = args.output / "course-train.jsonl"
    write_jsonl(course, records)
    manifest = {
        "source_sha256": protocol["train_sha256"],
        "train_sha256": digest(course.read_bytes()),
        "native_verified_rows": len(records),
        "domain_rendering_counts": dict(Counter(f"{row['language']}/{row['rendering']}" for row in records)),
        "lineages": {name: partitions["train"] for name, partitions in protocol["source_partitions"].items()},
    }
    write(args.output / "course.json", manifest)
    print(json.dumps(manifest, indent=2))


def train(args, gate, parent, protocol):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import Stage17MixConfig, build_multimodal_sft_datums, run_stage17_unified_sft

    with (args.output / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model = gate["model"]
        renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model),
                                          tokenizer_utils.get_tokenizer(model))
        path = args.output / "verified-train.jsonl"
        train_rows = load_jsonl(path)
        tally = Counter()
        for row in train_rows:
            datums, tokens = build_multimodal_sft_datums(
                renderer, renderers.TrainOnWhat.CUSTOMIZED, row, effort=0.0, max_ctx=MAX_CONTEXT
            )
            if (len(datums) != 1 or row["split"] != "train"
                    or not any(weight > 0 for weight in datums[0].loss_fn_inputs["weights"].data)):
                raise ValueError("Expected exactly one nonempty supervised training datum per verified row")
            tally[f"{row['language']}/{row['rendering']}"] += tokens
        receipt = {"model": model, "parent_training_checkpoint": parent, "parent_sampler": gate["checkpoint"],
                   "rendered_tokens_per_pass": dict(tally), **protocol}
        receipt_path = args.output / "training.json"
        if receipt_path.exists() and read(receipt_path) != receipt:
            raise ValueError("Training protocol differs from previously recorded inputs")
        write(receipt_path, receipt)
        print(f"Starting Stage17 text SFT with {len(train_rows)} verified rows and {sum(tally.values())} tokens per pass", flush=True)
        config = Stage17MixConfig(
            model=model, initial_checkpoint=parent, output_dir=str(args.output),
            max_ctx=MAX_CONTEXT, effort=0.0, total_steps=TRAIN_STEPS, sft_batch_size=len(train_rows),
            num_tracks=(), num_train_tasks=0, num_eval_tasks=0, checkpoint_every=1, lr=LEARNING_RATE,
            sft_sources=({"path": str(path)},),
        )
        state_path = args.output / "state.json"
        old = read(state_path) if state_path.exists() else {}
        if not old.get("final"):
            run_stage17_unified_sft(config, resume=bool(old))
        state = read(state_path)
        metrics = {row["step"]: row for row in load_jsonl(args.output / "metrics.jsonl")}
        if not state.get("final") or set(metrics) != set(range(1, TRAIN_STEPS + 1)) or any(
            row.get("sft_skipped") != 0 or row.get("sft_datums") != len(train_rows) for row in metrics.values()
        ):
            raise ValueError("No complete trained checkpoint for the verified cohort")
        checkpoint = state["recovery_sampler_checkpoint"]
        write(args.output / "trained.json", {**receipt, "checkpoint": checkpoint,
                                              "training_checkpoint": state["recovery_training_checkpoint"],
                                              "rendered_training_tokens": sum(tally.values()) * TRAIN_STEPS,
                                              "metrics": list(metrics.values())})
        print(f"Verified trained sampler {checkpoint}", flush=True)


def evaluate(args, gate, protocol, stage):
    if stage == "trained":
        receipt = read(args.output / "trained.json")
        if receipt["train_sha256"] != protocol["train_sha256"] or receipt["parent_sampler"] != gate["checkpoint"]:
            raise ValueError("Trained checkpoint does not match the gated comparison")
        gate = {**gate, "checkpoint": receipt["checkpoint"]}
    directory = args.output / stage
    directory.mkdir(exist_ok=True)
    with (directory / "sample.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        panel = load_jsonl(args.output / "heldout.private.jsonl")
        if any(row["messages"][0] != {"role": "system", "content": SYSTEM} for row in panel):
            raise ValueError("Held-out system prompt differs from the sampler protocol")
        jobs = [(row["id"], row["messages"][1]["content"], GENERATION_CAP) for row in panel]
        records = retain(gate, jobs, directory / "samples.private.jsonl", 0.0, True)
        totals = defaultdict(Counter)
        evidence = {}
        for case in panel:
            label = case["id"]
            record = records[label]
            eligible = "text" in record
            prediction = None
            if eligible:
                try:
                    prediction = observe(record["text"])
                except (ValueError, TypeError):
                    pass
            native = observe(case["native_gold"])
            passed = prediction == native
            bucket = totals[f"{case['language']}/{case['rendering']}"]
            bucket.update(cases=1, passed=int(passed), valid_json=int(prediction is not None),
                          vm_matches_native=int(case["vm_matches_native"]), prompt_tokens=record["prompt_tokens"],
                          completion_tokens=record.get("tokens", 0), sampling_errors=int(not eligible))
            evidence[label] = {"passed": passed, "sampling_failed": not eligible,
                               "prompt_sha256": record["prompt_sha256"], "tokens": record.get("tokens"),
                               "stop_reason": record.get("stop_reason")}
        report = {"checkpoint": gate["checkpoint"], "model": gate["model"],
                  "heldout_sha256": protocol["heldout_sha256"], "effort": 0.0,
                  "visible_output_prefix": True, "completion_cap": GENERATION_CAP,
                  "scores": dict(totals), "cases": evidence}
        write(directory / "report.json", report)
        print(json.dumps({"stage": stage, "scores": report["scores"]}), flush=True)
        if stage == "trained" and not any(bucket["sampling_errors"] for bucket in totals.values()):
            prune_recovery_sampler(args.output, receipt)


def prune_recovery_sampler(output, receipt):
    import tinker

    final = receipt["checkpoint"]
    directory, name = final.rsplit("/", 1)
    if name != f"stage17-final-{TRAIN_STEPS:06d}" or directory == receipt["parent_sampler"].rsplit("/", 1)[0]:
        raise ValueError("Cannot identify the pilot's superseded recovery sampler")
    path = f"{directory}/stage17-step-000001"
    log = output / "cleanup.json"
    if log.exists():
        return
    try:
        tinker.RestClient().delete_checkpoint_from_tinker_path(path).result(timeout=30)
        status = "pruned"
    except Exception as exc:
        if getattr(exc, "status_code", None) != 404:
            print(f"Recovery sampler cleanup failed: {type(exc).__name__}", flush=True)
            return
        status = "already_missing"
    write(log, {"status": status, "recovery_sampler": path, "preserved_final_sampler": final})


def compare(args):
    before_path, after_path = (args.output / stage / "report.json" for stage in ("parent", "trained"))
    before, after = read(before_path), read(after_path)
    receipt = read(args.output / "trained.json")
    if (before["heldout_sha256"] != after["heldout_sha256"] or before["cases"].keys() != after["cases"].keys()
            or receipt["checkpoint"] != after["checkpoint"] or receipt["parent_sampler"] != before["checkpoint"]
            or any(before["cases"][name]["prompt_sha256"] != after["cases"][name]["prompt_sha256"] for name in before["cases"])
            or any(bucket["sampling_errors"] for report in (before, after) for bucket in report["scores"].values())):
        raise ValueError("Incomplete paired evaluation or mismatched checkpoints")
    changes = {name: {"gained": [],
                      "lost": []} for name in before["scores"]}
    for name, old in before["cases"].items():
        arm, language, _ = name.split("/", 2)
        new = after["cases"][name]
        if new["passed"] != old["passed"]:
            changes[f"{language}/{arm}"]["gained" if new["passed"] else "lost"].append(name)
    aggregate = {
        "parent": before["scores"], "trained": after["scores"], "changes": changes,
        "parent_report_sha256": digest(before_path.read_bytes()), "trained_report_sha256": digest(after_path.read_bytes()),
        "training": receipt,
    }
    write(args.output / "comparison.json", aggregate)
    archive = {
        **aggregate,
        "changes": {name: {direction: len(cases) for direction, cases in bucket.items()}
                    for name, bucket in changes.items()},
        "sampling_protocol": {key: before[key] for key in ("effort", "visible_output_prefix", "completion_cap")},
        "native_case_count": sum(bucket["cases"] for name, bucket in before["scores"].items()
                                 if name.endswith("/positional_json")),
    }
    write(args.output / "public-receipt.json", archive)
    print(json.dumps(aggregate, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "course", "train", "parent", "trained", "compare"))
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/neural-ir-apply-pilot")
    parser.add_argument("--gate", type=Path, default=ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "course":
        export_course(args, read(args.output / "input-protocol.json"))
        return
    gate = read(args.gate)
    parent, _ = require_passing_canary(args.gate, model=gate["model"], initial_checkpoint=None)
    protocol = prepare(args)
    if args.stage == "train":
        train(args, gate, parent, protocol)
    elif args.stage in ("parent", "trained"):
        evaluate(args, gate, protocol, args.stage)
    elif args.stage == "compare":
        compare(args)
    else:
        print(json.dumps(protocol, indent=2))


if __name__ == "__main__":
    main()
