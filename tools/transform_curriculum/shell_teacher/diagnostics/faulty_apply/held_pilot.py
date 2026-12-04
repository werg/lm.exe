"""Run or replay four bounded frozen Apply requests on two held native pairs."""

import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "tools/transform_curriculum"))

from agent_teacher import recorded_sample, save, sha, visible_prefix
from score import grade, read_jsonl, relation, success_baseline, summarize, target
from tinker_js.spec_to_exec import _read_tinker_api_key
from tinker_multimodal.semantic_json import verify_neural_apply

PANEL_SHA = "dfc1177ae7e34c1e5ccdb325efb8a39c80b47456c2d20f11e78ddd36453df9e4"
REQUESTS_SHA = "46d615bbdf8410f842dca0769d2c40289d016e6776c4c5c1034575d2b33c8749"
GATE = ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json"
GATE_SHA = "5d9fb7788990464cde93cb3e99924f16b9fe55da15292ef75b709a7cf1ff97f2"
CAP = 768
SEED = 31
EFFORT = 0


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_panel(panel):
    held, public = (panel / name for name in ("apply-held.jsonl", "apply-held-requests.jsonl"))
    if (file_sha(held), file_sha(public)) != (PANEL_SHA, REQUESTS_SHA):
        raise ValueError("the held grader or public request bytes changed")
    rows = read_jsonl(held)
    requests = read_jsonl(public)
    wanted = [{"id": row["id"], "prompt": row["messages"][0]["content"]} for row in rows]
    if requests != wanted or any(row["split"] != "heldout" for row in rows):
        raise ValueError("public requests differ from exactly the held prompts")
    return rows, {row["id"]: row for row in requests}


def select(rows, token_count):
    repositories = {row["oss_repo"] for row in rows}
    pairs = defaultdict(list)
    for row in rows:
        if row["apply_view"] == "complete":
            pairs[row["oss_repo"], row["fixture"]["test_case"], row["pair_id"]].append(row)
    selected, selected_roots = [], set()
    for (repo, fixture, pair_id), members in sorted(pairs.items()):
        if repo in selected_roots:
            continue
        if sorted(row["artifact_role"] for row in members) != ["corrected", "faulty"]:
            raise ValueError(f"{pair_id}: missing an artifact member")
        if relation(members) == "agreement" or max(token_count(target(row)) for row in members) > CAP:
            continue
        if not all(grade(row, target(row)) and not grade(row, target(other))
                   for row, other in (members, members[::-1])):
            raise ValueError(f"{pair_id}: native pair failed exact-answer controls")
        ordered = sorted(members, key=lambda row: row["id"])
        selected.extend(ordered)
        selected_roots.add(repo)
    if selected_roots != repositories or len(selected_roots) != 2 or len(selected) != 4:
        raise ValueError("expected exactly two independent and eligible held pairs")
    return selected


def execute(args):
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    if file_sha(GATE) != GATE_SHA:
        raise ValueError("frozen checkpoint gate changed")
    gate = json.loads(GATE.read_bytes())
    if not gate.get("passed") or "/sampler_weights/" not in gate["checkpoint"]:
        raise ValueError("expected a gated frozen samplable checkpoint")
    model = gate["model"]
    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)
    prefix = visible_prefix(renderer, EFFORT)
    held, public = exact_panel(args.panel)
    token_count = lambda text: len(tokenizer.encode(text))
    rows = select(held, token_count)
    renders = {}
    for row in rows:
        user = {"role": "user", "content": public[row["id"]]["prompt"]}
        prompt = renderer.build_generation_prompt([user], effort=EFFORT)
        renders[row["id"]] = tinker.ModelInput.from_ints(prompt.to_ints() + prefix)
    if max(int(render.length) for render in renders.values()) + CAP > 24576:
        raise ValueError("selected prompts exceed the held context budget")
    protocol = {
        "checkpoint": gate["checkpoint"], "model": model, "gate_sha256": GATE_SHA,
        "held_sha256": PANEL_SHA, "held_requests_sha256": REQUESTS_SHA,
        "request_ids": list(renders), "render_sha256": {key: sha(render.to_ints()) for key, render in renders.items()},
        "cap": CAP, "seed": SEED, "effort": EFFORT, "visible_prefix": prefix,
        "selection": "first lexicographic real test_case per held repository with native divergence and both gold answers within cap",
    }
    protocol_file = args.out / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_bytes()) != protocol:
        raise ValueError("the frozen sampling protocol changed")
    if not protocol_file.exists():
        save(protocol_file, protocol)
    captures = {key: args.out / (key.rsplit("/", 1)[-1] + ".private.json") for key in renders}
    previously_stopped = args.out / "transport-stop.json"
    issued = {
        key: capture.with_name(capture.name.removesuffix(".private.json") + ".issued.json")
        for key, capture in captures.items()
    }
    sampler = None
    transport = json.loads(previously_stopped.read_bytes()) if previously_stopped.exists() else None
    if args.sample and transport is None and not all(capture.exists() for capture in captures.values()):
        unreconciled = [key for key, marker in issued.items() if marker.exists() and not captures[key].exists()]
        if unreconciled:
            transport = {"status": "unreconciled", "id": unreconciled[0]}
        else:
            try:
                key = _read_tinker_api_key()
                if not key:
                    raise RuntimeError("no credential")
                sampler = tinker.ServiceClient(api_key=key).create_sampling_client(
                    model_path=gate["checkpoint"]
                ).result(timeout=90)
            except Exception as exc:
                transport = {"status": "sampler_unavailable", "error_type": type(exc).__name__}
    other_answer_tokens = {
        row["id"]: token_count(target(other))
        for row in rows
        for other in rows
        if row["pair_id"] == other["pair_id"] and row["id"] != other["id"]
    }
    predictions, raw_predictions, records = {}, {}, {}
    for row in rows:
        key = row["id"]
        capture = captures[key]
        tokens = {"prompt": int(renders[key].length), "gold": token_count(target(row)),
                  "success_unchanged": token_count(success_baseline(row)),
                  "paired_answer_swap": other_answer_tokens[key]}
        record = {"repository": row["oss_repo"], "fixture": row["fixture"]["test_case"],
                  "artifact_role": row["artifact_role"], "tokens": tokens}
        if capture.exists() or (sampler is not None and transport is None):
            try:
                sample = recorded_sample(capture, sampler, renderer, renders[key], CAP, prefix, SEED)
            except Exception as exc:
                if capture.exists():
                    raise
                transport = {"status": "sample_unavailable", "id": key, "error_type": type(exc).__name__}
            else:
                visible = sample["visible"]
                raw_predictions[key] = visible
                verdict = verify_neural_apply(row, visible)
                truncated = sample["stop_reason"] in {"length", "max_tokens", "max_length"}
                protocol_error = not sample["parsed"] or verdict["reason"] == "invalid_json"
                status = "truncated" if truncated else "protocol_error" if protocol_error else "complete"
                if status == "complete":
                    predictions[key] = visible
                tokens.update(generated=sample["tokens"], visible=token_count(visible))
                record.update(status=status, stop_reason=sample["stop_reason"], renderer_parsed=sample["parsed"],
                              protocol_error=protocol_error, raw_verifier_reason=verdict["reason"],
                              capture_sha256=file_sha(capture), elapsed_seconds=sample["elapsed_seconds"])
        if "status" not in record:
            record["status"] = "unavailable" if transport is not None or issued[key].exists() else "missing"
        records[key] = record
    if transport is not None and not previously_stopped.exists():
        save(previously_stopped, transport)
    scores = summarize(rows, predictions)
    raw_scores = summarize(rows, raw_predictions)
    result = {
        "scope": "Two prospectively selected repository-held development pairs with frozen sampling.",
        "protocol": protocol, "calls_reserved": sum(path.exists() for path in issued.values()),
        "captures": len(raw_predictions), "status_counts": dict(Counter(row["status"] for row in records.values())),
        "transport": transport, "final_scores": scores["groups"]["all"], "raw_scores": raw_scores["groups"]["all"],
        "pairs": scores["per_pair"], "raw_pairs": raw_scores["per_pair"],
        "responses": {key: {**record, "strict_scores": scores["per_row"][key], "raw_model_score": raw_scores["per_row"][key]["model"]}
                      for key, record in records.items()},
    }
    save(args.out / "held-pilot-report.json", result)
    print(json.dumps({"calls_reserved": result["calls_reserved"], "captures": result["captures"],
                      "status_counts": result["status_counts"], "scores": result["final_scores"],
                      "transport": transport}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=ROOT / "runs/faulty-apply-curriculum")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/faulty-apply-curriculum/held-pilot")
    parser.add_argument("--sample", action="store_true", help="issue up to four bound requests; default replay is offline")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        execute(args)


if __name__ == "__main__":
    main()
