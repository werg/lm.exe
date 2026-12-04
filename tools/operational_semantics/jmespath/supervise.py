"""Trace the verified JMESPath artifact, export scoped Stage17 rows, and ablate a worked example."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from build import HERE, ROOT, OUTPUT, dump, rows, sha, same, store_rows, types, write
from induce import frozen_panel, panels, sample
from tinker_multimodal.pseudo_runner import apply_arguments
from tinker_multimodal.pseudo_text import parse, reference, render
from tinker_multimodal.semantic_json import observation
from tinker_multimodal.transform_cli import invoke
from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

DEFAULT = OUTPUT / "execution-supervision"
GATE = ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json"
REQUIRED = ("projection", "value_projection", "filter_projection", "flatten")


def pinned(data):
    compact = (HERE / "observed-interpreter.ir.txt").read_text().strip()
    identity = json.loads((HERE / "live-observed.json").read_text())["artifact"]
    ir = parse(compact)
    if sha(compact) != identity["compact_sha256"] or sha(dump(ir)) != identity["artifact_sha256"]:
        raise ValueError("checked-in shared artifact differs from the native-verified identity")
    return ir, compact, identity


def native_trace(ir, panel):
    mounts = [
        "--ro-bind", "/usr/bin/node", "/node", "--dev", "/dev", "--tmpfs", "/tmp",
        "--ro-bind", str(ROOT / "tools/lm_pseudo/core.mjs"), "/app/lm_pseudo/core.mjs",
        "--ro-bind", str(ROOT / "node_modules/acorn"), "/app/node_modules/acorn",
        "--ro-bind", str(HERE / "trace-worker.mjs"), "/app/jmespath/trace-worker.mjs",
    ]
    for directory in ("/usr/share/nodejs", "/lib", "/lib64"):
        if Path(directory).exists():
            mounts.extend(["--ro-bind", directory, directory])
    results = []
    for offset in range(0, len(panel), 4):
        selected = panel[offset:offset + 4]
        request = {"ir": ir, "programs": [[r["syntax"], r["data"]] for r in selected]}
        status, stdout, stderr, _ = invoke(mounts, ["/node", "--max-old-space-size=96", "/app/jmespath/trace-worker.mjs"],
                                          cwd="/tmp", stdin=dump(request).encode(), seconds=10, memory_mb=1792)
        if status:
            raise ValueError(stderr[:500].decode(errors="replace"))
        results.extend(json.loads(stdout))
    return results


def public_selection(public):
    # Source feature and fixture size determine selection. No blind files are opened here.
    eligible = [r for r in public if len(dump([r["syntax"], r["data"]]).encode()) < 2400]
    grouped = {}
    for kind in REQUIRED:
        candidates = sorted((r for r in eligible if kind in types(r["syntax"])), key=lambda r: sha(r["id"]))
        grouped[kind] = candidates[:7]
    return list({r["id"]: r for group in grouped.values() for r in group}.values())


def instructions(compact):
    return ("Apply this frozen JMESPath evaluator. Syntax is already supplied. Return strict JSON only.\n"
            + reference() + "\nShared module:\n" + compact)


def full_prompt(compact, syntax, data):
    return instructions(compact) + "\nCall evaluate with syntax and input.\n" + dump([syntax, data])


def call_steps(frames):
    children = {}
    for frame in frames:
        children.setdefault(frame["parent"], []).append(frame)
    for frame in frames:
        if frame["name"] != "operation":
            continue
        kind, base = frame["args"]
        if not isinstance(base, list) or not base or len(base) > 8:
            continue
        calls = children.get(frame["id"], [])
        if any(c["name"] != "evaluate" for c in calls):
            raise ValueError("operation called an unexpected traced branch")
        if kind == "flatten":
            if calls:
                raise ValueError("flatten unexpectedly evaluated a callback")
            if any(isinstance(v, list) for v in base):
                yield "one-call", frame, [], None
            continue
        if not calls:
            continue
        # The operation record contains actual callback returns, not reconstructed pseudo-execution.
        if kind == "project" and len(calls) != len(base):
            raise ValueError("projection callback count differs from the actual base")
        if kind == "filter":
            # Pair the successful Boolean decision's callback result without simulating the projection.
            cursor = 0
            pairs = []
            for item in base:
                decision = calls[cursor]
                cursor += 1
                if not same(item, decision["args"][1]):
                    raise ValueError("filter predicate did not visit its original element")
                accepted = decision["value"] is not None and decision["value"] is not False and not (
                    isinstance(decision["value"], (str, list, dict)) and len(decision["value"]) == 0
                )
                projected = None
                if accepted:
                    projected = calls[cursor]
                    cursor += 1
                    if not same(item, projected["args"][1]):
                        raise ValueError("filter projection did not visit the passing element")
                pairs.append({"predicate_value": decision["value"], **(
                    {"projected": projected["value"]} if projected is not None else {})})
            if len(calls) != cursor:
                raise ValueError("unaccounted filter callbacks")
            yield "continuation", frame, calls, pairs
        else:
            if any(not same(item, c["args"][1]) for item, c in zip(base, calls, strict=True)):
                raise ValueError("projection callback input changed")
            yield "continuation", frame, calls, [{"projected": c["value"]} for c in calls]
        for c in calls:
            if c["args"][0]["type"] not in {"current", "identity", "literal"}:
                yield "one-call", c, [], None
                break


def validate_renderer(rows, gate):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_cookbook.renderers import TrainOnWhat

    model = gate["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    sizes = Counter()
    max_length = 0
    count = 0
    for row in rows:
        rendered, length = build_multimodal_sft_datums(renderer, TrainOnWhat.CUSTOMIZED,
                                                      row, max_ctx=16384, repo_root=ROOT)
        if len(rendered) != 1:
            raise ValueError(f"{row['id']}: expected one datum per example")
        for datum in rendered:
            weights = datum.loss_fn_inputs["weights"].data
            active = sum(w > 0 for w in weights)
            if not active or active > 1024:
                raise ValueError(f"{row['id']}: unexpected assistant loss mask")
            sizes[row["type"]] += active
        max_length = max(max_length, length)
        count += len(rendered)
    return {"model": model, "datums": count, "max_context_tokens": max_length, "trainable_tokens": dict(sizes)}


def collect(args, gate):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    ir, compact, identity = pinned(args.data)
    native = json.loads((args.data / "native.json").read_text())
    panel = public_selection(frozen_panel(args.data, "public.jsonl"))
    traces = native_trace(ir, panel)
    machine = apply_arguments(ir, [[r["syntax"], r["data"]] for r in panel])
    store_rows(out / "trace.private.jsonl", [{"id": r["id"], **trace} for r, trace in zip(panel, traces, strict=True)])
    dataset, suitable = [], []
    rejected = {}
    observed_ops = Counter()
    for row, trace, standard in zip(panel, traces, machine, strict=True):
        if "error" in trace:
            rejected[row["id"]] = trace["error"]
            continue
        expected = row["expected"]
        if "value" not in standard or not same(expected, standard["value"]) or not same(expected, trace["value"]):
            raise ValueError("trace or original artifact disagrees with public native gold")
        frames = trace["frames"]
        if not frames or frames[0]["parent"] is not None or not same(frames[0]["value"], expected):
            raise ValueError("trace root differs from native output")
        trace_sha = sha(dump(frames))
        origin = {
            "task_mode": "neural_interpreter_apply", "split": "train", "lang": "jmespath",
            "oss_repo": native["pins"]["jmespath.js"]["repo"], "oss_commit": native["pins"]["jmespath.js"]["commit"],
            "oss_license": native["pins"]["jmespath.js"]["license"], "source_receipt": row["source"],
            "native_receipt_sha256": sha((args.data / "native.json").read_bytes()),
            "artifact_sha256": identity["artifact_sha256"], "trace_sha256": trace_sha, "passed": True,
        }

        def add(kind, suffix, question, value):
            data = {**origin, "id": f"jmespath/trace/{row['id']}/{suffix}", "type": kind,
                    "messages": [{"role": "user", "content": question}, {"role": "assistant", "content": dump(value)}],
                    "verifier": {"kind": "neural_interpreter_apply", "expected_json": dump(value)}}
            dataset.append(data)

        add("full", "full", full_prompt(compact, row["syntax"], row["data"]), expected)
        seen = set()
        for kind, frame, calls, pairs in call_steps(frames):
            label = frame["args"][0] if frame["name"] == "operation" else frame["args"][0]["type"]
            if (kind, label) in seen:
                continue
            seen.add((kind, label))
            if len(dump([frame["args"], pairs, frame["value"]]).encode()) > 1800:
                continue
            observed_ops[label] += 1
            query = "\nExecute just this actual " + frame["name"] + " call with arguments:\n" + dump(frame["args"])
            if kind == "continuation":
                query += ("\nThe listed evaluated predicate operands and callback values are already computed in input order. "
                          "Apply JMESPath truth to a predicate_value. Continue the operation.\n"
                          + dump(pairs))
            add(kind, frame["id"], instructions(compact) + query, frame["value"])
            if kind == "continuation" and label == "project" and any(p["projected"] is None for p in pairs):
                worked = {"syntax": row["syntax"], "input": row["data"], "base": frame["args"][1],
                          "callback_returns": pairs, "projection_return": frame["value"], "full_return": expected}
                if len(dump(worked).encode()) <= 1400:
                    suitable.append({"id": row["id"], "source": row["source"], "trace_sha256": trace_sha, "worked": worked})
    if not suitable:
        raise ValueError("no qualified nontrivial null-elision worked example")
    selected = min(suitable, key=lambda row: (len(dump(row["worked"])), row["id"]))
    renderer = validate_renderer(dataset, gate)
    report = {
        "artifact": identity["artifact_sha256"], "native_receipt": sha((args.data / "native.json").read_bytes()),
        "selected_public": len(panel), "qualified_public": len(panel) - len(rejected), "trace_rejections": rejected,
        "rows": dict(Counter(r["type"] for r in dataset)), "subcall_operations": dict(observed_ops),
        "renderer": renderer, "train_jsonl_sha256": sha("".join(dump(row) + "\n" for row in dataset)),
        "trace_worker_sha256": sha((HERE / "trace-worker.mjs").read_bytes()),
        "worked_example": {"id": selected["id"], "sha256": sha(dump(selected)),
                                                   "bytes": len(dump(selected["worked"]).encode())},
    }
    store_rows(out / "train.jsonl", dataset)
    write(out / "worked-public.json", selected)
    write(out / "train-report.json", report)
    print(json.dumps(report, indent=2), flush=True)


def planned(args):
    _, compact, identity = pinned(args.data)
    worked = json.loads((args.out / "worked-public.json").read_text())
    train = json.loads((args.out / "train-report.json").read_text())
    if train["artifact"] != identity["artifact_sha256"] or sha(dump(worked)) != train["worked_example"]["sha256"]:
        raise ValueError("public example or instructor changed")
    jobs = []
    for i, group in enumerate(panels(args.data)):
        base = (instructions(compact) + "\nEvaluate the supplied syntax independently on every input in order. "
                "Return a JSON array with one result per input.\nSyntax: " + dump(group[0]["syntax"])
                + "\nInputs: " + dump([r["data"] for r in group]))
        jobs.extend([
            (f"same-ir/{i}", base, 2048),
            (f"worked/{i}", base + "\nSeparate public worked example with actual callback results. "
             "Use the procedure, then answer the requested inputs, not this example:\n" + dump(worked["worked"]), 2048),
        ])
    return jobs, identity, worked


def apply(args, gate):
    jobs, identity, worked = planned(args)
    write(args.out / "neural-protocol.json", {"identity": sha(dump(jobs)), "artifact": identity["artifact_sha256"],
                                             "worked": sha(dump(worked)), "checkpoint": gate["checkpoint"],
                                             "generation_cap": 2048, "effort": 0.1, "temperature": 0})
    sample(gate, jobs, args.out / "neural.private.jsonl")


def grade(args, gate):
    grouped = panels(args.data)
    gold = {row["id"]: row for row in frozen_panel(args.data, "blind.private.jsonl")}
    samples = {row["job"]: row for row in rows(args.out / "neural.private.jsonl")}
    jobs, identity, worked = planned(args)
    protocol = json.loads((args.out / "neural-protocol.json").read_text())
    if (protocol["identity"] != sha(dump(jobs)) or protocol["artifact"] != identity["artifact_sha256"]
            or protocol["worked"] != sha(dump(worked)) or protocol["checkpoint"] != gate["checkpoint"]):
        raise ValueError("held-out evaluation differs from the frozen protocol")
    for job, prompt, cap in jobs:
        if samples[job]["prompt_sha256"] != sha(prompt) or samples[job]["max_tokens"] != cap:
            raise ValueError(f"{job}: sample receipt does not match the held-out prompt")
    scores, flags = {}, {}
    for mode in ("same-ir", "worked"):
        scores[mode] = {"passed": 0, "valid": 0, "total": len(gold), "prompt_tokens": 0, "generated_tokens": 0}
        flags[mode] = {}
        for i, group in enumerate(grouped):
            receipt = samples[f"{mode}/{i}"]
            cell = scores[mode]
            cell["prompt_tokens"] += receipt["prompt_tokens"]
            cell["generated_tokens"] += receipt.get("tokens", 0)
            try:
                result = observation(receipt["text"].encode()) if receipt["stop_reason"] == "stop" else None
            except ValueError:
                result = None
            if result and result[0] == "array" and len(result[1]) == len(group):
                cell["valid"] += len(group)
                for case, value in zip(group, result[1], strict=True):
                    passed = value == observation(dump(gold[case["id"]]["expected"]).encode())
                    cell["passed"] += passed
                    flags[mode][case["id"]] = passed
    overlap = set(flags["same-ir"]) & set(flags["worked"])
    report = {"training": json.loads((args.out / "train-report.json").read_text()),
              "protocol": protocol,
              "consumer_panel_reuse": "Matched reused Botocore and AWS CLI dev page queries. Public worked example chosen without opening consumer data or outcomes.",
              "matrix": scores, "common_valid": {"rows": len(overlap), **{mode: sum(f[k] for k in overlap) for mode, f in flags.items()}}}
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("collect", "apply", "grade"))
    parser.add_argument("--data", type=Path, default=OUTPUT)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--gate", type=Path, default=GATE)
    args = parser.parse_args()
    gate = json.loads(args.gate.read_text())
    if gate["passed"] is not True:
        raise ValueError("expected gated checkpoint")
    {"collect": collect, "apply": apply, "grade": grade}[args.phase](args, gate)


if __name__ == "__main__":
    main()
