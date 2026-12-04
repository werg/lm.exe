"""Qualify archived ruby/csv shell writes after bounded public navigation."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

from evidence import pack, restore_members
from project import PAGED_WINDOW_LIMIT, grade, record_page
from record import ROOT, initialize, repo_snapshot, save

HERE = Path(__file__).resolve().parent
RELEASE = ROOT / "runs/shell-paged-native-release"


def replay(rows, session):
    archive = HERE / "csv-shell.json.gz"
    historical = json.loads((HERE / "observed.json").read_text())
    archive_digest = sha256(archive.read_bytes()).hexdigest()
    if archive_digest != historical["history_sha256"]:
        raise ValueError("the archived shell history changed")
    with gzip.open(archive, "rt") as fp:
        bundle = json.load(fp)
    archived = bundle["state"]
    session.mkdir(parents=True, exist_ok=True)
    restore_members(session, bundle)
    initialize(SimpleNamespace(rows=rows, task=archived["task"], instruction=archived["instruction"],
                               paged_writing_context=True), session, teacher_context=False)
    state = json.loads((session / "state.json").read_text())
    if any(state[key] != archived[key] for key in ("initial", "source", "task")):
        raise ValueError("the archived source or initial target changed")

    for request in [
        {"tool": "list", "glob": "src://**/*"},
        {"tool": "search", "glob": "src://csv/*.rb", "pattern": "liberal|nil_value|empty_value|row_separator"},
        {"path": "src://main.rb", "start_line": 1, "end_line": 80},
        *({"path": "src://csv/parser.rb", "start_line": start, "end_line": min(start + 79, 1311)}
          for start in range(653, 1312, 80)),
        {"path": "src://csv/row.rb", "start_line": 80, "end_line": 120},
        {"path": "src://csv.rb", "start_line": 956, "end_line": 1020},
        {"path": "src://csv.rb", "start_line": 1827, "end_line": 1856},
        {"path": "src://csv.rb", "start_line": 2036, "end_line": 2115},
        {"path": "src://csv.rb", "start_line": 2116, "end_line": 2125},
    ]:
        while True:
            page = record_page(session, state, state["initial"], request)
            if not page["ok"]:
                raise ValueError(f"public navigation failed: {page}")
            if not (cursor := page.get("nextCursor")):
                break
            request = {**request, "cursor": cursor}
    state["events"].extend(archived["events"])
    (session / "work").rename(session / "initial-work")
    repo_snapshot.restore(session / "work", session / "trees", archived["sealed"])
    save(session / "state.json", state)

    result = grade(session, state, "finish", archived["sealed"])
    views = [json.loads(line) for line in (session / "train.jsonl").read_text().splitlines()]
    sizes = [len(json.dumps(view["messages"], ensure_ascii=False).encode()) for view in views]
    if (not result["passed"] or result["artifact"] != historical["artifact"]
            or result["views"] != len(views) or len(views) < 2 or max(sizes) > PAGED_WINDOW_LIMIT
            or any(view["view"] != "incremental" or view["source_context"] != "paged" for view in views)
            or not any("Workspace checkpoint:" in message["content"] for message in views[-1]["messages"])):
        raise ValueError(f"paged replay did not reproduce a verified multi-window trajectory: {result}")
    pack(session, session / "paged-shell.json.gz")
    return {**result, "history_sha256": archive_digest, "window_bytes": sizes, "remote_samples": 0}


def publish_replay(session):
    observed = json.loads((HERE / "paged-observed.json").read_bytes())
    train = (session / "train.jsonl").read_bytes()
    digest = sha256(train).hexdigest()
    if digest != observed["exports"]["train"]:
        raise ValueError("the replay train shard differs from the verified receipt")
    RELEASE.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=RELEASE, delete=False) as output:
        output.write(train)
    Path(output.name).replace(RELEASE / "train.jsonl")
    report = {**observed, "training": {"verified_views": observed["views"]},
              "teacher_origin": {"task": observed["task"], "history_sha256": observed["history_sha256"]}}
    save(RELEASE / "report.json", report)
    prefix = RELEASE.relative_to(ROOT / "runs").as_posix()
    path = prefix + "/train.jsonl"
    inventory = "native-paged-shell-ruby-csv"
    save(RELEASE / "registry.json", {
        "inventory_entry": {"id": inventory, "operator": "transpile", "evidence": "native_reference",
                            "path": prefix + "/report.json", "rows": [path],
                            "select": ["training", "exports", "artifact", "teacher_origin"],
                            "row_sha256": {path: ["exports", "train"]}},
        "sources": [{"path": path, "inventory": inventory, "pool": "likelihood_rl_sources",
                     "privileged_trace": True}],
    })
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rows", type=Path, default=ROOT / "runs/bulk-ports/curriculum/train.jsonl")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="qualify an archived replay in a fresh directory")
    mode.add_argument("--publish-replay", type=Path, help="publish the exact train shard from a verified replay directory")
    args = cli.parse_args()
    result = publish_replay(args.publish_replay) if args.publish_replay else replay(args.rows, args.out)
    print(json.dumps(result, indent=2, sort_keys=True))
