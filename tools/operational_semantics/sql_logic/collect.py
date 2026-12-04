"""Harvest bounded, independently verified SQLite programs from conformance suites."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tarfile
import tempfile
from time import perf_counter
from urllib.request import urlopen

from dialects import duck_slt, sqlite_tcl
from worker import split_sql, wire

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools/polyglot_farm/expansion"))
from run import invoke, mounts_for, write
from tinker_multimodal.semantic_json import observation

PROJECTS = {
    "sqlite": {"repo": "sqlite/sqlite", "revision": "f3d536d37825302e31ed0eddd811c689f38f85a3",
               "archive_sha256": "fe98738b43ba53ab03fb8f1b76a0b2ede417b9089492838accb7390a6551d9e1",
               "notice": "LICENSE.md", "license": "public-domain", "split": "train"},
    "duckdb": {"repo": "duckdb/duckdb", "revision": "6ddac802ffa9bcfbcc3f5f0d71de5dff9b0bc250",
               "archive_sha256": "42c80948c1eb071ad9e49aa86310fd4ed616afc17c1cbeb3ac4f803aa9e438f9",
               "notice": "LICENSE", "license": "MIT", "split": "dev"},
}
DUCK_FOLDERS = {"aggregate", "alter", "append", "constraints", "create", "cte", "delete", "filter",
                "generated_columns", "index", "insert", "join", "limit", "order", "projection", "returning",
                "select", "setops", "subquery", "transactions", "update", "upsert", "window"}
SQLITE_STEMS = {"agg", "alter", "analyze", "between", "cast", "check", "collate", "conflict", "count", "create",
                "delete", "distinct", "drop", "expr", "fkey", "func", "groupby", "having", "in", "index",
                "insert", "join", "limit", "null", "orderby", "quote", "replace", "returning", "rowvalue",
                "savepoint", "select", "sort", "subquery", "table", "trans", "trigger", "union", "update",
                "upsert", "values", "view", "where", "window", "with", "without_rowid"}
CORE = ("transaction", "schema", "write", "window", "cte", "join", "set", "aggregate", "subquery",
        "ordering", "constraint", "scalar")
MUTATION = {"CREATE", "ALTER", "DROP", "INSERT", "UPDATE", "DELETE", "REPLACE", "BEGIN", "COMMIT",
            "END", "ROLLBACK", "SAVEPOINT", "RELEASE", "WITH"}
KEYWORD = re.compile(r"\b(SELECT|VALUES|CREATE|ALTER|DROP|INSERT|UPDATE|DELETE|REPLACE|BEGIN|COMMIT|END|"
                     r"ROLLBACK|SAVEPOINT|RELEASE|WITH|EXPLAIN)\b", re.I)


def digest(value):
    return sha256(value).hexdigest()


def acquire(cache, name, project):
    cache.mkdir(parents=True, exist_ok=True)
    file = cache / f'{name}-{project["revision"]}.tar.gz'
    legacy = cache / f"{name}.tar.gz"
    if legacy.exists() and not file.exists():
        file.hardlink_to(legacy)
    if not file.exists():
        url = f'https://codeload.github.com/{project["repo"]}/tar.gz/{project["revision"]}'
        with urlopen(url, timeout=100) as response, tempfile.NamedTemporaryFile(dir=cache, delete=False) as pending:
            shutil.copyfileobj(response, pending)
            downloaded = Path(pending.name)
        if file_digest(downloaded) != project["archive_sha256"]:
            downloaded.unlink()
            raise ValueError(f"{name} archive hash mismatch")
        downloaded.replace(file)
    if file_digest(file) != project["archive_sha256"]:
        raise ValueError(f"{name} cached archive hash mismatch")
    repo = cache / f'{name}-{project["revision"]}'
    if not repo.is_dir():
        with tempfile.TemporaryDirectory(dir=cache) as directory, tarfile.open(file) as raw:
            raw.extractall(directory, filter="data")
            (Path(directory) / repo.name).replace(repo)
    return repo


def file_digest(path):
    with path.open("rb") as stream:
        from hashlib import file_digest as stream_digest
        return stream_digest(stream, "sha256").hexdigest()


def keywords(sql):
    found = []
    for stmt in split_sql(sql):
        text = re.sub(r"\A(?:\s|--[^\n]*\n|/\*.*?\*/)*", "", stmt, flags=re.S)
        token = KEYWORD.match(text)
        if token:
            found.append(token[1].upper())
        elif text and not text.startswith("--"):
            found.append("UNKNOWN")
    return found


def semantic_features(sql):
    upper = sql.upper()
    tests = {
        "transaction": r"\b(BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE)\b",
        "schema": r"\b(CREATE|ALTER|DROP)\b",
        "write": r"\b(INSERT|UPDATE|DELETE|REPLACE)\b",
        "window": r"\bOVER\s*\(",
        "cte": r"\bWITH\b",
        "join": r"\bJOIN\b",
        "set": r"\b(UNION|EXCEPT|INTERSECT)\b",
        "aggregate": r"\b(COUNT|SUM|AVG|MIN|MAX|GROUP\s+BY)\b",
        "subquery": r"\(\s*SELECT\b",
        "ordering": r"\b(ORDER\s+BY|LIMIT|OFFSET)\b",
        "constraint": r"\b(UNIQUE|CHECK|PRIMARY\s+KEY|FOREIGN\s+KEY|CONFLICT)\b",
        "scalar": r"\b(SELECT|VALUES)\b",
    }
    return tuple(name for name, regex in tests.items() if re.search(regex, upper))


def signature(text, template=False):
    clean = re.sub(r"/\*.*?\*/|--[^\n]*", " ", text, flags=re.S).lower()
    if template:
        clean = re.sub(r"'(?:''|[^'])*'|(?<!\w)\d+(?:\.\d+)?", "?", clean)
    return re.sub(r"\s+", "", clean).strip(";")


def file_paths(name, source):
    if name == "sqlite":
        return sorted(source.joinpath("test").glob("*.test"),
                      key=lambda p: (re.match(r"[a-z_]+", p.stem)[0] if re.match(r"[a-z_]+", p.stem) else "", p.name))
    return sorted(p for p in (source / "test/sql").rglob("*.test") if p.relative_to(source).parts[2] in DUCK_FOLDERS)


def candidates(name, source):
    records = []
    failures = Counter()
    for path in file_paths(name, source):
        if name == "sqlite":
            stem = re.match(r"[a-z_]+", path.stem)
            if not stem or stem[0] not in SQLITE_STEMS or path.stem.startswith(("savepoint", "trigger", "trans")):
                # The earlier registered SQLite panel owns savepoint and trigger domains.
                continue
        if not (150 <= path.stat().st_size <= 120_000):
            failures["file size bound"] += 1
            continue
        raw = path.read_bytes()
        try:
            if name == "sqlite":
                items, barrier = sqlite_tcl(raw.decode())
            else:
                items, barrier = duck_slt(raw.decode())
        except Exception:
            failures["source parser rejected"] += 1
            continue
        if barrier:
            failures[barrier] += 1
        prefix = []
        qualified_file = []
        relative = path.relative_to(source).as_posix()
        for index, record in enumerate(items):
            if record.assertion["kind"] == "reset":
                prefix.clear()
                continue
            if not record.sql.strip():
                continue
            keys = keywords(record.sql)
            if not keys or "UNKNOWN" in keys:
                failures["unsupported SQL statement prefix"] += 1
                break
            block = asdict(record)
            target = [block]
            if any(key in MUTATION for key in keys) and index+1 < len(items):
                following = items[index+1]
                following_keys = keywords(following.sql)
                if following_keys and set(following_keys) <= {"SELECT", "VALUES", "WITH"}:
                    target.append(asdict(following))
            source_sql = "\n".join(b["sql"] for b in [*prefix, *target])
            if len(source_sql.encode()) > 5000 or len(prefix) > 25:
                failures["prefix bound"] += 1
                break
            asserted = any(step["assertion"]["kind"] != "ok" for step in target)
            if asserted and (prefix or sum(len(list(split_sql(b["sql"]))) for b in target) > 1):
                ids = "-".join(str(x["line"]) for x in target)
                primary_sql = "\n".join(b["sql"] for b in target)
                features = semantic_features(primary_sql)
                if features:
                    qualified_file.append({
                        "id": f"sql-logic:{name}:{relative}:{ids}", "project": name, "path": relative,
                        "source_sha256": digest(raw), "setup": list(prefix), "steps": target,
                        "features": features, "program_signature": digest(signature(source_sql).encode()),
                        "target_signature": digest(signature(primary_sql, True).encode()),
                        "target_exact": digest(signature(primary_sql).encode()),
                    })
            if set(keys) & MUTATION:
                prefix.append(block)
        if qualified_file:
            groups = defaultdict(list)
            for candidate in qualified_file:
                groups[candidate["features"][0]].append(candidate)
            # Favor breadth within a test file and preserve the original source lineage.
            by_priority = sorted(qualified_file, key=lambda row: (
                groups[row["features"][0]].index(row), len(row["setup"]), row["id"]))
            records.extend(by_priority[:12])
    return records, failures


def queue_order(records, limit):
    grouped = {kind: [] for kind in CORE}
    for row in records:
        grouped[row["features"][0]].append(row)
    for group in grouped.values():
        group.sort(key=lambda row: digest(row["id"].encode()))
    ordered = []
    seen = set()
    for rank in range(max(map(len, grouped.values()), default=0)):
        for group in grouped.values():
            if rank < len(group):
                row = group[rank]
                if row["program_signature"] not in seen:
                    seen.add(row["program_signature"])
                    ordered.append(row)
                    if len(ordered) >= limit:
                        return ordered
    return ordered


def native_batch(batch, library, tool):
    with tempfile.TemporaryDirectory(prefix="native-sql-conformance-") as directory:
        root = Path(directory)
        mounts = mounts_for(root, {}) + ["--ro-bind", str(HERE / "worker.py"), "/verify.py"]
        env = {"HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1"}
        if library:
            env["LD_PRELOAD"] = str(library)
            if not library.is_relative_to(Path("/nix/store")) and not library.is_relative_to(Path("/usr")):
                mounts += ["--ro-bind", str(library), str(library)]
        status, stdout, stderr, _ = invoke(mounts, [str(tool), "/verify.py"], cwd="/work", stdin=wire(batch).encode(),
                                          env=env, seconds=30, memory_mb=1024)
        if status or stderr:
            raise ValueError(f"Native sandbox exited {status}: {stderr.decode(errors='replace')[-350:]}")
        return json.loads(stdout)


def verify_batch(batch, library, tool, cache, identities):
    cache_key = digest(wire([identities, batch]).encode())
    file = cache / (cache_key + ".json")
    if file.exists():
        return json.loads(file.read_text())
    primary = native_batch(batch, None, tool)
    reference = native_batch(batch, library, tool)
    if (primary["engine"], primary["source_id"]) == (reference["engine"], reference["source_id"]):
        raise ValueError("Both runs resolved to the same SQLite build")
    result = {"primary": primary, "reference": reference}
    write(file, result)
    return result


def same_world(first, second):
    return wire(first) == wire(second)


def selectable(case, pair):
    first, second = pair
    if not first["passed"]:
        return "primary: " + first["error"]
    if not second["passed"]:
        return "reference: " + second["error"]
    if not same_world(first["answer"], second["answer"]):
        return "independent typed/order/world mismatch"
    answer = first["answer"]
    initial = answer["initial"]
    meaningful = any(step["query_results"] or step["error"] or any(
        not same_world(step[key], initial[key]) for key in ("writer", "committed", "in_transaction")
    ) for step in answer["steps"])
    if not meaningful:
        return "no observable semantic change"
    # Use a mutation of a real result or actual committed schema to check the equality contract.
    mutant = json.loads(wire(answer))
    mutant["committed_after_close"]["schema"].append(["table", "not_present", "not_present", None])
    if same_world(answer, mutant):
        raise ValueError(f"Committed-schema mutation passed for {case['id']}")
    return None


PROMPT = (
    "Run the provided SQLite setup and step blocks in order on one new file-backed database, with the "
    "driver in autocommit mode unless SQL opens a transaction. Predict only a JSON object with initial, "
    "steps, and committed_after_close. Initial and each step have in_transaction, writer and committed. "
    "Committed is what a separate read connection sees. Each world has schema and tables. Schema lists "
    "the SQLite sqlite_schema type, name, tbl_name and sql ordered by type then name, including internal "
    "objects. Tables maps each table to columns (PRAGMA table_xinfo rows) and rows, sorted by canonical JSON. "
    "A cell is [storage-class, value] using null, integer, real, text or blob. Encode real values as decimal "
    "strings and blobs as lowercase hex. Each step also has query_results and error. Query results include "
    "the zero-based SQL statement index, column names, and rows in native order or sorted by canonical JSON "
    "when the block says canonical. An error is null or has statement, code and message. A failed statement "
    "stops its block. Finally close the writer and report the surviving committed world."
)


def conversation(candidate, answer, split):
    project = PROJECTS[candidate["project"]]
    prompt = {"setup": [block["sql"] for block in candidate["setup"]],
              "steps": [{"sql": block["sql"], "row_order": "canonical" if block["assertion"].get("order") in
                         {"rowsort", "valuesort"} else "native"} for block in candidate["steps"]]}
    messages = [{"role": "user", "content": PROMPT + "\n\n" + json.dumps(prompt, ensure_ascii=False, indent=2)}]
    if split == "train":
        messages.append({"role": "assistant", "content": wire(answer), "train": True})
    row = {"id": candidate["id"], "language": "SQLite SQL", "task": "sqlite-conformance-continuation",
           "split": split, "oss_repo": "https://github.com/" + project["repo"], "oss_commit": project["revision"],
           "oss_license": project["license"], "source": candidate["path"], "messages": messages}
    if split == "train":
        row["task_mode"] = "neural_interpreter_apply"
        row["verifier"] = {"kind": "neural_interpreter_apply", "expected_json": wire(answer)}
    return row


def jsonl(path, rows):
    pending = path.with_suffix(".tmp")
    pending.write_text("".join(wire(row) + "\n" for row in rows))
    pending.replace(path)


def compact_error(reason):
    if "assertion mismatch" in reason:
        return reason.split(";")[0].rsplit(":", 1)[0]
    return reason


def collect(args):
    started = perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    tool = Path("/usr/bin/python3").resolve()
    library = args.reference_library.resolve(strict=True)
    identities = [file_digest(library), file_digest(tool), digest((HERE / "worker.py").read_bytes()),
                  sqlite3.sqlite_version]
    projects = {}
    ready = {}
    exclusions = Counter()
    for name, project in PROJECTS.items():
        source = acquire(args.out / "cache", name, project)
        notice = (source / project["notice"]).read_bytes()
        (args.out / f"{name}-LICENSE.txt").write_bytes(notice)
        projects[name] = project | {"notice_sha256": digest(notice)}
        harvested, failures = candidates(name, source)
        ready[name] = queue_order(harvested, args.attempts)
        projects[name]["candidate_count_before_dedup_limit"] = len(harvested)
        for label, count in failures.items():
            exclusions[name + " discovery: " + label] += count
        print(name, "scanned", len(harvested), "queued", len(ready[name]), flush=True)
    timings = Counter()
    results = {}
    batch_cache = args.out / "native-cache"
    batch_width = 16
    combined = [row for group in ready.values() for row in group]
    batches = [combined[start:start+batch_width] for start in range(0, len(combined), batch_width)]
    engines = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(verify_batch, batch, library, tool, batch_cache, identities): batch for batch in batches}
        for future in as_completed(futures):
            try:
                pair = future.result()
                for arm, result in pair.items():
                    engines[arm] = {"engine": result["engine"], "source_id": result["source_id"]}
                    timings[arm] += sum(row["cpu_ns"] for row in result["results"])
                for first, second in zip(pair["primary"]["results"], pair["reference"]["results"], strict=True):
                    if first["id"] != second["id"]:
                        raise ValueError("Native runners reported different batch identities")
                    results[first["id"]] = (first, second)
            except Exception as error:
                for candidate in futures[future]:
                    results[candidate["id"]] = str(error)

    # Admit held-out lineage first, then exclude any exact overlapping SQL from train.
    accepted = {"train": [], "dev": []}
    audit = []
    private = []
    used_programs = set()
    dev_targets = set()
    for name, project in sorted(PROJECTS.items(), key=lambda item: item[1]["split"]):
        split = project["split"]
        limit = args.train_limit if split == "train" else args.dev_limit
        templates = Counter()
        paths = Counter()
        for candidate in ready[name]:
            solved = results.get(candidate["id"])
            reason = solved if isinstance(solved, str) else selectable(candidate, solved) if solved else "missing native receipt"
            if reason:
                exclusions[name + " native: " + compact_error(reason)] += 1
                continue
            primary, reference = solved
            if len(accepted[split]) == limit:
                exclusions[name + ": split cap"] += 1
                continue
            if candidate["program_signature"] in used_programs or (split == "train" and candidate["target_exact"] in dev_targets):
                exclusions[name + ": cross-case or cross-project exact duplicate"] += 1
                continue
            if templates[candidate["target_signature"]] >= 4 or paths[candidate["path"]] >= 5:
                exclusions[name + ": template or file cap"] += 1
                continue
            answer = primary["answer"]
            audit.append({
                "id": candidate["id"], "split": split, "project": name, "path": candidate["path"],
                "source_sha256": candidate["source_sha256"], "features": candidate["features"],
                "setup_lines": [block["line"] for block in candidate["setup"]],
                "step_lines": [block["line"] for block in candidate["steps"]],
                "assertion_kinds": [block["assertion"]["kind"] for block in candidate["steps"]],
                "full_sql_sha256": candidate["program_signature"], "answer_sha256": digest(wire(answer).encode()),
                "primary_cpu_ns": primary["cpu_ns"], "reference_cpu_ns": reference["cpu_ns"],
                "changed_external_state": answer["initial"]["committed"] != answer["committed_after_close"],
                "transaction_observed": answer["initial"]["in_transaction"] or any(s["in_transaction"] for s in answer["steps"]),
            })
            accepted[split].append(conversation(candidate, answer, split))
            if split == "dev":
                private.append({"id": candidate["id"], "answer": answer})
                dev_targets.add(candidate["target_exact"])
            used_programs.add(candidate["program_signature"])
            templates[candidate["target_signature"]] += 1
            paths[candidate["path"]] += 1

    for split, rows in accepted.items():
        jsonl(args.out / (split + ".jsonl"), rows)
    jsonl(args.out / "dev-oracles.private.jsonl", private)
    features = {split: dict(Counter(feature for row in audit if row["split"] == split for feature in row["features"]))
                for split in accepted}
    report = {"projects": projects, "engines": engines, "reference_library_sha256": identities[0],
              "attempted": {name: len(group) for name, group in ready.items()},
              "native_batch_cpu_ns": timings, "wall_seconds": round(perf_counter() - started, 3),
              "counts": {split: len(rows) for split, rows in accepted.items()},
              "observed_features": features, "exclusions": exclusions, "cases": audit,
              "shard_sha256": {split: file_digest(args.out / (split + ".jsonl")) for split in accepted}}
    write(args.out / "verification.json", report)
    print(wire({key: report[key] for key in ("attempted", "counts", "native_batch_cpu_ns", "wall_seconds", "engines")}), flush=True)
    if not all(accepted.values()):
        sys.exit(1)


def grade(args):
    with (args.out / "dev-oracles.private.jsonl").open() as stream:
        oracle = {row["id"]: row["answer"] for row in map(json.loads, stream)}
    try:
        kind, pairs = observation(args.grade.read_bytes())
        if kind != "object":
            raise ValueError("answer must map case IDs to observations")
    except (ValueError, UnicodeError, RecursionError) as error:
        print(wire({"passed": False, "reason": str(error)}))
        sys.exit(1)
    candidate = dict(pairs)
    correct = [key for key, answer in oracle.items() if key in candidate
               and observation(wire(answer).encode()) == candidate[key]]
    result = {"expected": len(oracle), "matched": len(correct), "ids": correct,
              "extra": sorted(set(candidate) - set(oracle))}
    print(wire(result))
    if result["matched"] != result["expected"] or result["extra"]:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/sql-logic-collection")
    parser.add_argument("--reference-library", type=Path, default=Path(
        "/nix/store/l30c488dws7z5mazacqsmj25izb9jlp2-sqlite-3.50.4/lib/libsqlite3.so.0"))
    parser.add_argument("--attempts", type=int, default=1500, help="Maximum native candidates per project")
    parser.add_argument("--train-limit", type=int, default=280)
    parser.add_argument("--dev-limit", type=int, default=180)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--grade", type=Path)
    args = parser.parse_args()
    if args.grade:
        grade(args)
    else:
        collect(args)


if __name__ == "__main__":
    main()
