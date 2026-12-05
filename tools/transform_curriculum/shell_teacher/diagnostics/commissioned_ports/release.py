"""Freeze and independently replay the commissioned ordinary-shell package ports."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import tempfile

from prepare import BASE, CONFIG, HERE, ROOT, digest
from held import EXTERNAL

sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "bounded_ports"))
from replay import ACTION_LIMIT, Renderer
from campaign import read, write_rows
from evidence import pack, restore_members
from project import qualification
from record import episode, save
from tinker_multimodal import repo_snapshot
from tinker_multimodal.repo_artifact import publish
from tinker_multimodal.transform_cli import verify

INVENTORY = "native-commissioned-shell-package-ports"
ARCHIVES = HERE / "archives"


def capture(out, name, conf):
    package = out / name
    session = package / "session"
    ARCHIVES.mkdir(exist_ok=True)
    pack(session, ARCHIVES / f"{name}-shell.json.gz")
    row = read(session / "row.private.json")
    if row != read(package / "task.jsonl"):
        raise ValueError(f"{name}: captured teacher used a different task")
    extra = package / "additional-held.json"
    held = [*read(package / "held.json"), *(read(extra) if extra.is_file() else [])]
    notices = []
    if pin := EXTERNAL.get(name):
        cache = out / "external" / pin["repo"] / pin["notice"]
        if extra.is_file():
            notice = cache.read_bytes()
            if digest(notice) != pin["paths"][pin["notice"]]:
                raise ValueError(f"{name}: external notice changed")
            notices.append({"repo": "https://github.com/" + pin["repo"], "revision": pin["rev"],
                            "license": pin["license"], "path": pin["notice"], "text": notice.decode()})
    packet = {"row": row, "held": held, "external_notices": notices}
    raw = json.dumps(packet, sort_keys=True, ensure_ascii=True).encode()
    (ARCHIVES / f"{name}-cases.json.gz").write_bytes(gzip.compress(raw, mtime=0))


def replay(name, conf, out, renderer, *, base=BASE):
    arch = ARCHIVES / f"{name}-shell.json.gz"
    packet = ARCHIVES / f"{name}-cases.json.gz"
    history = arch.read_bytes()
    cases = packet.read_bytes()
    bundle = json.loads(gzip.decompress(history))
    state = bundle["state"]
    case_bundle = json.loads(gzip.decompress(cases))
    row, held = case_bundle["row"], case_bundle["held"]
    if row["oss_commit"] != conf["rev"] or state["task"] != row["id"]:
        raise ValueError(f"{name}: source revision or task changed")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        restore_members(root, bundle)
        with episode(row, root) as env:
            (env._require_ws() / "src").rename(root / "src")
        if repo_snapshot.snapshot(root / "src") != state["source"]:
            raise ValueError(f"{name}: protected source tree changed")
        result, views = qualification(root, row, state)
        if not result["passed"] or result["tree_sha256"] != state["sealed"] or len(views) != 1:
            raise ValueError(f"{name}: sealed teacher trajectory did not reproduce")
        required = []
        target = root / "target"
        repo_snapshot.restore(target, root / "trees", state["sealed"])
        notice = (root / "src" / conf["notice"]).read_bytes()
        if (target / "SOURCE-LICENSE").read_bytes() != notice:
            raise ValueError(f"{name}: target notice changed")
        held_evidence = []
        for case in held:
            outcome = verify(root / "artifacts", result["artifact"], [case])
            stable = {key: value for key, value in outcome.items() if key != "run_seconds"}
            held_evidence.append({"id": case["id"], "lineage": case["lineage"], "outcome": stable})
        if not held_evidence or not all(case["outcome"]["passed"] for case in held_evidence):
            raise ValueError(f"{name}: independent held mismatch {held_evidence}")
        suffix = Path(row["verifier"]["target_contract"]["entry"]).suffix
        for candidate in sorted(target.glob("*" + suffix)):
            saved = root / candidate.name
            candidate.rename(saved)
            try:
                artifact = publish(target, root / "artifacts", **row["verifier"]["target_contract"])
                outcome = verify(root / "artifacts", artifact, row["verifier"]["public_cases"])
            except ValueError as exc:
                if candidate.name != row["verifier"]["target_contract"]["entry"] and not str(exc).startswith("build_failed:"):
                    raise ValueError(f"{candidate.name}: unexpected removal failure") from exc
                outcome = {"passed": False}
            finally:
                saved.rename(candidate)
            if outcome["passed"]:
                raise ValueError(f"{name}: {candidate.name} is dispensable on the public panel")
            required.append(candidate.name)

    view, = views
    view.update(teacher_history_sha256=digest(history), authoring="independent_ordinary_shell_commission")
    loader = renderer.verify(view)
    loader["opsd_action_tokens"] = list(loader["opsd_action_tokens"].values())
    path = out / "notices" / digest(notice)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(notice)
    pin = {**row["provenance"][0], "path": conf["notice"],
           "runs_copy": f"{base}/notices/{path.name}", "sha256": path.name}
    for external in case_bundle["external_notices"]:
        body = external["text"].encode()
        (out / "notices" / digest(body)).write_bytes(body)
    writes = [{"before": event["before"], "after": event["after"], "public": event.get("public"),
               "transcript_sha256": event["transcript"]}
              for event in state["events"] if event["kind"] == "shell" and event["before"] != event["after"]]
    result.update(history_sha256=digest(history), cases_sha256=digest(cases), source_tree_sha256=state["source"],
                  writes=writes, required_target_modules=required, held=held_evidence, loaders=loader,
                  claim_scope=conf["prompt"])
    return view, result, pin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / BASE)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    renderer = Renderer()
    rows, tasks, notices, failures = [], {}, [], {}
    for name, conf in CONFIG.items():
        try:
            if args.capture:
                capture(args.out, name, conf)
            row, receipt, pin = replay(name, conf, args.out, renderer)
            rows.append(row)
            tasks[name] = receipt
            notices.append(pin)
            print(name, receipt["artifact"]["artifact_id"], len(receipt["held"]), flush=True)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            failures[name] = str(exc)
    if failures:
        write_rows(args.out / "qualified-partial.jsonl", rows)
        save(args.out / "failures.json", failures)
        raise SystemExit(failures)
    path = args.out / "train.jsonl"
    write_rows(path, rows)
    report = {
        "exports": {"teacher": digest(path.read_bytes())}, "rows": len(rows), "qualified_artifacts": len(tasks),
        "model": renderer.model, "action_limit": ACTION_LIMIT,
        "max_action_tokens": max(max(task["loaders"]["opsd_action_tokens"]) for task in tasks.values()),
        "max_sft_context_tokens": max(task["loaders"]["sft_context_tokens"] for task in tasks.values()),
        "scope": "Independent Python ports from empty targets for the pinned upstream package profiles.",
        "tasks": tasks,
    }
    receipt_path = HERE / "observed.json"
    if args.capture:
        save(receipt_path, report)
    elif read(receipt_path) != report:
        raise ValueError("the portable replay differs from the frozen receipt")
    save(args.out / "report.json", report)
    name = f"{BASE}/train.jsonl"
    registry = {
        "inventory_entry": {
            "id": INVENTORY, "operator": "transpile", "evidence": "native_reference",
            "path": f"{BASE}/report.json", "rows": [name], "row_sha256": {name: ["exports", "teacher"]},
            "select": list(report), "supporting_notices": notices,
            "workload": "commissioned_whole_package_translation",
        },
        "sources": [{"path": name, "inventory": INVENTORY, "pool": "likelihood_rl_sources",
                     "privileged_trace": True, "dedup_group": "shell-writing-view",
                     "dedup_fields": ["task_id", "artifact_id"]}],
    }
    save(args.out / "registry.json", registry)


if __name__ == "__main__":
    main()
