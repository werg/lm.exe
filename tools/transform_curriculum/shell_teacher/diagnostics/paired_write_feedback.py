"""Summarize the frozen manual and automatic public-feedback sampling arms."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record import ROOT, save
from sample_batch import plan
from sampled_results import digest, read

ARMS = ("manual", "automatic")
TASKS = 8
TASK_CAP = 8000
TURNS = 30
STEP_CAP = 1800


def load_arm(root, arm):
    campaign = root / arm
    manifest = read(campaign / "manifest.json")
    frozen = root / f"{arm}-plan.json"
    planned = plan(SimpleNamespace(campaign=campaign, tasks=TASKS, generated_tokens=TASKS * TASK_CAP,
                                   turns=TURNS, step_tokens=STEP_CAP, checkpoint="base", include_paged=False))
    if (read(frozen) != planned or len(planned["jobs"]) != TASKS
            or manifest["public_after_write"] != (arm == "automatic")):
        raise ValueError(f"{arm}: the frozen plan changed")
    batch = campaign / "sample-batch"
    if (batch / "plan.json").exists() and read(batch / "plan.json") != planned:
        raise ValueError(f"{arm}: the launched batch differs from the frozen plan")
    out = campaign / "export"
    report = read(out / "report.json") if (out / "report.json").is_file() else {}
    if report and (report["campaign_manifest_sha256"] != planned["manifest_sha256"]
                   or report["exports"]["teacher"] != digest(out / "train.jsonl")):
        raise ValueError(f"{arm}: mismatched export")
    return campaign, manifest, frozen, planned, report


def last_tree_public_failure(receipt):
    reason = receipt["public_failure"]
    if "must contain the exact bytes of src://" in reason:
        return "required_source_copy"
    if reason == "entry must identify a file in the submitted tree":
        return "missing_entrypoint"
    return reason.partition(":")[0] if reason.startswith(("build_failed:", "semantic_mismatch")) else "other"


def observe(campaign, manifest, job, report):
    key, task, cap = (job[name] for name in ("key", "task", "cap"))
    session = campaign / "sessions" / key
    batch_path = campaign / "sample-batch" / f"{key}.json"
    batch = read(batch_path) if batch_path.exists() else {}
    if batch and (batch["task"], batch["cap"]) != (task, cap):
        raise ValueError(f"{task}: mismatched batch receipt")
    protocol_path = session / "teacher-protocol.json"
    result = {"cap": cap, "returncode": batch.get("returncode"), "generated": 0, "calls": 0,
              "unresolved_calls": 0, "unresolved_reserved_tokens": 0}
    if not protocol_path.exists():
        return result
    protocol = read(protocol_path)
    expected = {"task": task, "tokens": cap, "seed": 31, "turns": TURNS, "step_tokens": STEP_CAP,
                "checkpoint": "base:" + manifest["model"], "model": manifest["model"],
                "instruction": manifest["instruction"], "expose_public_worlds": True,
                "public_after_write": manifest["public_after_write"]}
    if any(protocol[k] != v for k, v in expected.items()) or "source_context" in protocol:
        raise ValueError(f"{task}: protocol differs from the plan")
    result["row_sha256"] = protocol["row_sha256"]
    result["guide_sha256"] = protocol["guide_sha256"]
    spent = 0
    state_path = session / "state.json"
    events = []
    if state_path.exists():
        state = read(state_path)
        result["initial_tree_sha256"] = state["initial"]
        result["source_tree_sha256"] = state["source"]
        events = state["events"]
    for i, issued in enumerate(sorted(session.glob("model-*.issued.json"))):
        if issued.name != f"model-{i:02d}.issued.json":
            raise ValueError(f"{task}: gap in remote reservations")
        reservation = read(issued)
        response_file = session / f"model-{i:02d}.private.json"
        if not response_file.is_file():
            result["unresolved_calls"] += 1
            result["unresolved_reserved_tokens"] += reservation["reserved_tokens"]
            continue
        response = read(response_file)
        if not 0 <= response["tokens"] <= reservation["reserved_tokens"] <= min(STEP_CAP, cap - spent):
            raise ValueError(f"{task}: generated tokens exceed the recorded cap")
        before = session / f"before-{i:02d}.json"
        # A shell command can persist its event before its action receipt. Only attribute committed feedback.
        action_path = session / f"action-{i:02d}.json"
        action = read(action_path).get("kind") if action_path.exists() else None
        if action in {"shell", "public"} and before.exists():
            index = read(before)["events"]
            if index >= len(events):
                # The recorder may have committed between reading state and the action.
                events = read(state_path)["events"]
            event = events[index]
            if event["kind"] != action:
                raise ValueError(f"{task}: mismatched recorder event on turn {i + 1}")
            position = {"turn": i + 1, "tokens_before": spent,
                        "repair_tokens_remaining": cap - spent - response["tokens"]}
            if event["before"] != event["after"]:
                result.setdefault("first_write", position)
            if "public" in event:
                result.setdefault("first_public_verdict", {**position, "passed": event["public"]["passed"],
                                                            "trigger": event.get("public_trigger", "requested")})
        spent += response["tokens"]
        result["calls"] += 1
    result["generated"] = spent
    result["writes"] = sum(e["kind"] == "shell" and e["before"] != e["after"] for e in events)
    result["public_passes"] = sum(e.get("public", {}).get("passed", False) for e in events)
    if spent + result["unresolved_reserved_tokens"] > cap:
        raise ValueError(f"{task}: unresolved reservations exceed the task cap")
    result_path = session / "teacher-result.json"
    result["sampling_finished"] = result_path.is_file()
    if result["sampling_finished"]:
        saved = read(result_path)
        if saved["tokens_used"] == cap:
            result["reached_generated_cap"] = True
        if len(saved["actions"]) == TURNS:
            result["reached_turn_cap"] = True
        if events:
            result["last_tree_sha256"] = events[-1]["after"]
    receipt = next((r for r in report.get("tasks_observed", []) if r["task"] == task), None)
    if receipt is not None:
        if (receipt["replayed_prompt_count"] != result["calls"] or receipt["generated"] != spent
                or receipt["result_sha256"] != digest(result_path)):
            raise ValueError(f"{task}: export differs from the saved sampling result")
        result["receipt"] = {k: v for k, v in receipt.items() if k not in ("mismatch", "detail", "public_failure")}
        if receipt["reason"] == "last_tree_failed_public":
            result["last_tree_public_failure"] = last_tree_public_failure(receipt)
    elif task in report.get("unreconciled_tasks", {}):
        result["audit_error"] = True
    return result


def summarize(root):
    arms = {arm: load_arm(root, arm) for arm in ARMS}
    manual, automatic = (arms[arm][3]["jobs"] for arm in ARMS)
    manifests = [arms[arm][1] for arm in ARMS]
    for field in ("candidate_rows_sha256", "gate_sha256", "model", "renderer", "instruction"):
        if manifests[0][field] != manifests[1][field]:
            raise ValueError(f"Arms differ on {field}")
    pairs = []
    for left, right in zip(manual, automatic, strict=True):
        if ((left["key"], left["task"], left["cap"]) != (right["key"], right["task"], right["cap"])
                or left["cap"] != TASK_CAP):
            raise ValueError("The arms must contain the same tasks and caps in order")
        pair = {"task": left["task"], "key": left["key"]}
        for arm, job in zip(ARMS, (left, right), strict=True):
            campaign, manifest, _, _, report = arms[arm]
            pair[arm] = observe(campaign, manifest, job, report)
        for field in ("row_sha256", "initial_tree_sha256", "source_tree_sha256"):
            if len({pair[arm][field] for arm in ARMS if field in pair[arm]}) > 1:
                raise ValueError(f'{pair["task"]}: mismatched {field}')
        pairs.append(pair)
    summary = {}
    for arm in ARMS:
        _, _, frozen, planned, report = arms[arm]
        attempts = [p[arm] for p in pairs]
        receipts = [v["receipt"] for v in attempts if "receipt" in v]
        counts = Counter(r["reason"] for r in receipts)
        summary[arm] = {
            "plan_sha256": digest(frozen), "manifest_sha256": planned["manifest_sha256"],
            "generated_cap": planned["generated_cap"],
            **{name: sum(a[name] for a in attempts)
               for name in ("generated", "calls", "unresolved_calls", "unresolved_reserved_tokens")},
            "sampling_finished": sum(a.get("sampling_finished", False) for a in attempts),
            "replayed_prompts": sum(r["replayed_prompt_count"] for r in receipts),
            "prompt_tokens": sum(r["prompt_tokens"] for r in receipts),
            "tasks_with_writes": sum(bool(a.get("writes")) for a in attempts),
            "writes": sum(a.get("writes", 0) for a in attempts),
            "tasks_with_public_feedback": sum("first_public_verdict" in a for a in attempts),
            "public_passes": sum(a.get("public_passes", 0) for a in attempts),
            "teacher_submissions": sum(r["teacher_submitted"] for r in receipts),
            "automatic_public_checks": sum(r["automatic_public_checks"] for r in receipts),
            "explicit_public_checks": sum(r["actions"].get("public", 0) for r in receipts),
            "adjudication": dict(counts),
            "last_tree_public_failures": dict(Counter(a["last_tree_public_failure"] for a in attempts
                                                       if "last_tree_public_failure" in a)),
            "independently_verified_tasks": counts["passed"],
            "verified_views": sum(r["verified_views"] for r in receipts),
            "export_sha256": report.get("exports", {}).get("teacher"),
        }
    return {"model": manifests[0]["model"], "candidate_rows_sha256": manifests[0]["candidate_rows_sha256"],
            "aggregate_generated_cap": TASKS * TASK_CAP * len(ARMS), "arms": summary, "pairs": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "runs/shell-write-feedback-check")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = summarize(args.root)
    if args.out:
        save(args.out, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
