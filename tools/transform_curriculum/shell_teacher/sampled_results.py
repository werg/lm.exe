"""Audit actual teacher calls and export only independently replayed native successes."""
import argparse
from collections import Counter
import hashlib
import json
import shutil
from pathlib import Path
import tempfile
from types import SimpleNamespace

from record import ROOT, repo_snapshot, save


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def sampled_session(session, job):
    from project import validate_public_history
    from sample_shell import shell_feedback, visible_feedback

    protocol = read(session / "teacher-protocol.json")
    result = read(session / "teacher-result.json")
    if protocol["task"] != job["task"] or any(result[k] != v for k, v in protocol.items()):
        raise ValueError(f"{session}: different task or sampling protocol")
    state = read(session / "state.json")
    if bool(state.get("public_after_write")) != protocol.get("public_after_write", False):
        raise ValueError(f"{session}: recorder and sampler disagree about automatic public checks")
    validate_public_history(state)
    costs = []
    prompt_sizes = []
    actions = Counter()
    stops = Counter()
    for i, turn in enumerate(result["actions"]):
        sample = read(session / f"model-{i:02d}.private.json")
        if (sample["prompt_sha256"] != turn["prompt_sha256"] or sample["tokens"] != turn["tokens"]
                or sample["stop_reason"] != turn["stop"]):
            raise ValueError(f"{session}: mismatched turn {i}")
        issued = session / f"model-{i:02d}.issued.json"
        if issued.exists():
            reservation = read(issued)
            if (reservation["prompt_sha256"] != sample["prompt_sha256"]
                    or reservation["reserved_tokens"] != sample["cap"]):
                raise ValueError(f"{session}: mismatched remote reservation for turn {i}")
        if not 0 <= sample["tokens"] <= sample["cap"]:
            raise ValueError(f"{session}: response exceeded its reservation for turn {i}")
        receipt = session / f"action-{i:02d}.json"
        if receipt.is_file():
            reply = read(receipt)
            action = reply["kind"]
            if action != turn.get("action"):
                raise ValueError(f"{session}: action mismatch {i}")
            if protocol.get("public_after_write") and action == "shell":
                index = read(session / f"before-{i:02d}.json")["events"]
                if not 0 <= index < len(state["events"]) or state["events"][index]["kind"] != "shell":
                    raise ValueError(f"{session}: missing shell event for turn {i}")
                event = state["events"][index]
                feedback = shell_feedback(repo_snapshot.load_json(session / "logs", event["transcript"]), event)
                if (feedback != reply["feedback"]
                        or json.dumps(feedback, ensure_ascii=False) != visible_feedback(reply)):
                    raise ValueError(f"{session}: shell feedback changed on turn {i}")
            actions[action] += 1
        stops[turn["stop"]] += 1
        costs.append(sample["tokens"])
        prompt_sizes.append(sample["prompt_tokens"])
    if (len(costs) != len(list(session.glob("model-*.private.json")))
            or sum(costs) != result["tokens_used"] or sum(costs) > protocol["tokens"]):
        raise ValueError(f"{session}: unreconciled generation")
    unresolved = [p for p in session.glob("model-*.issued.json")
                  if not p.with_name(p.name.replace(".issued.json", ".private.json")).exists()]
    if unresolved:
        raise ValueError(f"{session}: remote calls still await reconciliation")
    return {"task": job["task"], "checkpoint": protocol["checkpoint"], "row_sha256": protocol["row_sha256"],
            "guide_sha256": protocol["guide_sha256"], "budget": protocol["tokens"], "generated": sum(costs),
            "prompt_tokens": sum(prompt_sizes), "largest_prompt_tokens": max(prompt_sizes, default=0),
            "calls": len(costs), "final_turn_allowance": protocol["turns"],
            "turns_extended_at": sorted(int(k) for k in read(session / "extensions.json"))
                                if (session / "extensions.json").exists() else [],
            "continuation_response_caps": result.get("continuation_response_caps", {}),
            "actions": dict(actions), "stops": dict(stops),
            "writes": sum(e["kind"] == "shell" and e["before"] != e["after"] for e in state["events"]),
            "automatic_public_checks": sum(e.get("public_trigger") == "after_write" for e in state["events"]),
            "teacher_submitted": result["submitted"], "teacher_passed": result["passed"],
            "result_sha256": digest(session / "teacher-result.json")}


def qualify(session, item, check_last_tree):
    from project import qualification
    if not item["writes"]:
        return [], "no_workspace_write"
    original = read(session / "state.json")
    if not original.get("sealed") and not check_last_tree:
        return [], "teacher_did_not_submit"
    row = read(session / "row.private.json")
    with tempfile.TemporaryDirectory() as work:
        staging = Path(work)
        # Qualification may add public feedback. Keep original sampled work immutable.
        for folder in ("trees", "logs"):
            shutil.copytree(session / folder, staging / folder)
        save(staging / "row.private.json", row)
        state = read(session / "state.json")
        final = state.get("sealed") or state["events"][-1]["after"]
        repo_snapshot.restore(staging / "work", staging / "trees", final)
        # Reconstruct the student's exact starting state and prove recorded source provenance.
        from record import episode
        with episode(row, staging) as env:
            (env._require_ws() / "src").rename(staging / "src")
        if repo_snapshot.snapshot(staging / "src") != state["source"]:
            raise ValueError("protected source digest changed")
        if not state.get("sealed"):
            # Independent adjudication records a public check in the replay copy only.
            from project import grade
            feedback = grade(staging, state, "public", final)
            if not feedback["passed"]:
                item["public_failure"] = str(feedback.get("reason", ""))[:1000]
                if "mismatch" in feedback:
                    item["mismatch"] = feedback["mismatch"]
                return [], "last_tree_failed_public"
            state["sealed"] = final
        assessed, views = qualification(staging, row, state)
        if not assessed["passed"]:
            return [], "concealed_verification_failed"
        if any(v["task_id"] != row["id"] or v["artifact"] != assessed["artifact"] for v in views):
            raise ValueError("qualified view does not identify the exact replayed artifact")
        item["artifact_id"] = assessed["artifact"]["artifact_id"]
        item["private_batches"] = assessed["private_batches"]
        item["public_batches"] = assessed["public_batches"]
        item["adjudication"] = "teacher_submission" if original.get("sealed") else "final_recorded_workspace"
        return views, "passed"


def replay_prompts(campaign, session):
    from sample_shell import learn

    p = read(session / "teacher-protocol.json")
    paged = p.get("paged_prompt", {})
    args = SimpleNamespace(rows=campaign / "candidates.jsonl", task=p["task"], instruction=p["instruction"],
                           checkpoint="base" if p["checkpoint"] == "base:" + p["model"] else p["checkpoint"],
                           tokens=p["tokens"], turns=p["turns"], step_tokens=p.get("step_tokens"),
                           public_after_write=p.get("public_after_write", False),
                           expose_public_worlds=p["expose_public_worlds"], paged_writing_context=bool(paged),
                           paged_context_tokens=paged.get("context_tokens"), paged_prompt_tokens=paged.get("prompt_tokens"))
    learn(args, session, replay_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check-last-tree", action="store_true")
    parser.add_argument("--replay-prompts", action="store_true", help="Render and verify each frozen prompt and response budget offline.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = read(args.campaign / "manifest.json")
    views, receipts, pending, audit_errors = [], [], [], {}
    for job in manifest["selection"]:
        session = args.campaign / "sessions" / job["key"]
        if not (session / "teacher-protocol.json").is_file():
            continue
        if not (session / "teacher-result.json").is_file():
            pending.append(job["task"])
            continue
        try:
            item = sampled_session(session, job)
            if args.replay_prompts:
                replay_prompts(args.campaign, session)
                item["replayed_prompt_count"] = item["calls"]
        except (ValueError, KeyError, OSError) as exc:
            audit_errors[job["task"]] = str(exc)
            continue
        try:
            fresh, reason = qualify(session, item, args.check_last_tree)
            for view in fresh:
                view["teacher_sampler"] = item["checkpoint"]
                view["teacher_result_sha256"] = item["result_sha256"]
                view["teacher_submission_mode"] = item["adjudication"]
            views.extend(fresh)
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            fresh, reason = [], "replay_error"
            item["detail"] = str(exc)[:400]
        item.update(reason=reason, verified_views=len(fresh))
        receipts.append(item)
    shard = args.out / "train.jsonl"
    content = b"".join((json.dumps(v, sort_keys=True, ensure_ascii=True) + "\n").encode() for v in views)
    with tempfile.NamedTemporaryFile(dir=args.out, delete=False) as tmp:
        tmp.write(content)
    Path(tmp.name).replace(shard)
    report = {"campaign_manifest_sha256": digest(args.campaign / "manifest.json"),
              "tasks": len(receipts), "pending": pending, "calls": sum(r["calls"] for r in receipts),
              "prompt_tokens": sum(r["prompt_tokens"] for r in receipts),
              "largest_prompt_tokens": max((r["largest_prompt_tokens"] for r in receipts), default=0),
              "generated": sum(r["generated"] for r in receipts), "generated_cap": sum(r["budget"] for r in receipts),
              "training": {"accepted_tasks": sum(r["reason"] == "passed" for r in receipts), "verified_views": len(views)},
              "exports": {"teacher": digest(shard)}, "tasks_observed": receipts}
    if audit_errors:
        report["unreconciled_tasks"] = audit_errors
    if args.replay_prompts:
        report["replayed_prompt_count"] = sum(r["replayed_prompt_count"] for r in receipts)
    save(args.out / "report.json", report)
    if views:
        prefix = args.out.resolve().relative_to(ROOT / "runs").as_posix()
        ident = "base-shell-writing-" + report["exports"]["teacher"][:12]
        path = prefix + "/train.jsonl"
        save(args.out / "registry.json", {
            "inventory_entry": {"id": ident, "operator": "transpile", "evidence": "developmental_model",
                                "path": prefix + "/report.json", "rows": [path], "select": ["exports", "training"],
                                "row_sha256": {path: ["exports", "teacher"]}},
            "sources": [{"path": path, "inventory": ident, "pool": "likelihood_rl_sources", "privileged_trace": True}]})
    else:
        (args.out / "registry.json").unlink(missing_ok=True)
    print(json.dumps({k:v for k,v in report.items() if k != "tasks_observed"}))
    if audit_errors:
        raise SystemExit("Some tasks have unreconciled generation. Reported token totals cover reconciled tasks only.")


if __name__ == "__main__":
    main()
