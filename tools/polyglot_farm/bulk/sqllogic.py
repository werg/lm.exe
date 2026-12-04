"""Verify original asserted sqllogictest SELECT programs on two SQLite builds."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
import json
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
from time import process_time_ns
from urllib.request import urlopen

PIN = "c93ac416f05635ff5cc490009add936d9753d01d"
REPO = "https://github.com/gregrahn/sqllogictest"
ALLOWED = {
    "COPYRIGHT.md": "ff72613ed2ee289ae0d8a9d6ba02f8df624ff8dabea04a4d1fa7bb26828ca5c9",
    "test/select1.test": "e93b83d64d06f78aee0e690455b6c604e86ad9a339f77d927a782cefb6b0e1d5",
    "test/select2.test": "a8ecc3d206c4d4b2cd6a154c18999e558ec97168cd7e327a4369e23aaf31be64",
    "test/select3.test": "d5c321683bfe903c9be95ebe80a8d23da4d8f4a39193b2087dbc34cb4e137623",
    "test/select4.test": "155ff6bb9bbf7c2dcf1e5659bb1688dec5dab58126f8dc66d23dcae6df43f59e",
    "test/select5.test": "049a5d0bf90999c56db2d5880ef28febdc88906526f87069cc96af9f84c99869",
}
EXTENDED = {
    "test/random/aggregates/slt_good_0.test": "892136396d7de8e769775cacfef3c93a57f0bc961f0d7433ff5f1ba9050470f2",
    "test/random/expr/slt_good_0.test": "90af1bebe0f8320c0221907bd7bcf1942c5bdf9ba9cf95642fe851136b9db42c",
    "test/random/groupby/slt_good_0.test": "e7ee14a796828b90c09aa79d8b258950b38af6936679d69a29fbd8ea8d9dd876",
    "test/random/select/slt_good_0.test": "ac3221c9a510007545b561ce2fe625b982c43df4d9d305d2e1d8d2f0048834c3",
}
ORIGINAL_NATIVE_PROTOCOL = "915f070482733878e7a328c1f95666b11d2c7ca6e4422b0f950d59a87e41dd74"


def template(sql):
    shape = re.sub(r"(?<!\w)\d+(?:\.\d+)?|'(?:[^']|'')*'", "?", sql).lower()
    return re.sub(r"\s+", "", shape)



def parse(source):
    lines = source.splitlines()
    position = 0
    while position < len(lines):
        identifier = position + 1
        head = lines[position]
        position += 1
        if not head.strip() or head.startswith(("#", "hash-threshold ")):
            continue
        payload = []
        while position < len(lines) and lines[position].strip():
            payload.append(lines[position])
            position += 1
        enabled = True
        while head.startswith(("skipif ", "onlyif ")):
            directive, engine, *_ = head.split()
            enabled &= (engine.lower() == "sqlite") == (directive == "onlyif")
            identifier += 1
            if not payload:
                break
            head, payload = payload[0], payload[1:]
        if enabled:
            yield identifier, head.split(), payload


def display(value, tag):
    if value is None:
        return "NULL"
    if tag == "I" and type(value) is int and -(2**31) <= value < 2**31:
        return str(value)
    if tag == "R" and type(value) in (float, int):
        return f"{value:.3f}"
    if tag == "T" and type(value) is str:
        return "".join(chr(c) if 32 <= c <= 126 else "@" for c in value.encode()) or "(empty)"
    raise ValueError("storage class or numeric conversion")


def suite_expected(rows, order, values):
    if order == "rowsort":
        rows.sort()
    linear = [cell for row in rows for cell in row]
    if order == "valuesort":
        linear.sort()
    if len(values) == 1 and (m := re.fullmatch(r"(\d+) values hashing to ([a-f0-9]{32})", values[0])):
        return len(linear) == int(m[1]) and md5("".join(item + "\n" for item in linear).encode(),
                                             usedforsecurity=False).hexdigest() == m[2]
    return linear == values


def native(extended):
    from hashlib import sha256
    from worker import authorizer, connection, encode_cell, quote, wire
    sql = Path("/source.test").read_text()
    report = {"contexts": {}, "native": [], "excluded": Counter()}
    scripts = list(parse(sql))
    selected = None
    if extended:
        pool = [(line, "\n".join(block[:block.index("----")])) for line, head, block in scripts
                if head and head[0] == "query" and "----" in block]
        pool.sort(key=lambda item: sha256(f"{item[0]}:{item[1]}".encode()).digest())
        selected = set()
        forms = Counter()
        for line, query in pool:
            shape = template(query)
            if forms[shape] < 4:
                selected.add(line)
                forms[shape] += 1
            if len(selected) == 2600:
                break
        report["upstream_candidate_count"] = len(pool)
        report["preselected_candidates"] = len(selected)
    with tempfile.TemporaryDirectory(dir="/work") as d:
        db = Path(d) / "native.db"
        conn = connection(db)
        reader = connection(db)
        report["source_id"] = conn.execute("select sqlite_source_id()").fetchone()[0]
        report["version"] = sqlite3.sqlite_version
        state = []
        mutations = True
        cpu_start = process_time_ns()
        for line, head, block in scripts:
            if head == ["statement", "ok"]:
                markup = "\n".join(block)
                try:
                    conn.set_authorizer(authorizer)
                    conn.execute(markup)
                    state.append(markup)
                    mutations = True
                except sqlite3.Error:
                    report["excluded"]["setup SQL unsupported; remainder omitted"] += 1
                    break
                finally:
                    conn.set_authorizer(None)
                continue
            if len(head) < 2 or head[0] != "query" or "----" not in block:
                report["excluded"]["unsupported record; remainder omitted"] += 1
                break
            if selected is not None and line not in selected:
                continue
            order = head[2] if len(head) >= 3 else "nosort"
            if order not in ("nosort", "valuesort", "rowsort"):
                report["excluded"]["query order directive unsupported"] += 1
                continue
            if not state or conn.in_transaction:
                report["excluded"]["no committed context"] += 1
                continue
            if mutations:
                schema = reader.execute("select type,name,tbl_name,sql from sqlite_schema order by type,name").fetchall()
                tables = {}
                for kind, name, _, _ in schema:
                    if kind == "table":
                        tables[name] = sorted(([encode_cell(cell) for cell in row] for row in
                                                  reader.execute(f"select * from {quote(name)}")), key=wire)
                world = wire({"schema": schema, "tables": tables})
                context = sha256(wire(state).encode()).hexdigest()
                report["contexts"][context] = {"sql": list(state), "world_sha256": sha256(world.encode()).hexdigest()}
                mutations = False
            bound = block.index("----")
            query = "\n".join(block[:bound])
            if not re.match(r"\s*(?:SELECT|WITH)\b", query, re.I):
                report["excluded"]["non-read query"] += 1
                continue
            budget = 100
            def limit():
                nonlocal budget
                budget -= 1
                return budget <= 0

            def readonly(action, *args):
                if action not in {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}:
                    return sqlite3.SQLITE_DENY
                return authorizer(action, *args)
            try:
                reader.set_progress_handler(limit, 2000)
                reader.set_authorizer(readonly)
                result = reader.execute(query)
                rows = result.fetchmany(201)
                if len(rows) > 200:
                    raise ValueError("bounded row count")
                names = [col[0] for col in result.description]
                tags = head[1]
                if len(names) != len(tags):
                    raise ValueError("column count")
                shown = [tuple(display(value, tag) for value, tag in zip(row, tags, strict=True)) for row in rows]
                if not suite_expected(shown, order, block[bound+1:]):
                    raise ValueError("original expected assertion mismatch")
                typed = [[encode_cell(value) for value in row] for row in rows]
                if order != "nosort":
                    typed = sorted(typed, key=wire)
                visible = {"columns": names, "rows": typed}
                if len(wire(visible).encode()) > 16384:
                    raise ValueError("bounded observation size")
                report["native"].append({"line": line, "sql": query, "context": context, "order": order,
                                         "answer": visible, "assertion": "hash" if len(block[bound+1:]) == 1
                                         and " values hashing to " in block[-1] else "literal"})
            except (ValueError, sqlite3.Error) as error:
                report["excluded"][str(error)[:110]] += 1
            finally:
                reader.set_authorizer(None)
                reader.set_progress_handler(None, 0)
        report["cpu_ns"] = process_time_ns() - cpu_start
        reader.close()
        conn.close()
    Path("/work/check.json").write_text(wire(report))


def collect():
    from phpt import ROOT, canonical, file_sha, invoke, jsonl, mounts_for, sha, write
    from ple import CPU
    tool_path = Path(__file__).resolve()
    sqlite_helper = ROOT / "tools/operational_semantics/sql_logic/worker.py"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/polyglot-bulk/sql")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/polyglot-bulk/cache/sqllogictest")
    parser.add_argument("--extended", action="store_true", help="Add four structurally sampled original randomized fixture files")
    parser.add_argument("--reference", type=Path, default=Path(
        "/nix/store/l30c488dws7z5mazacqsmj25izb9jlp2-sqlite-3.50.4/lib/libsqlite3.so.0"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reference = args.reference.resolve(strict=True)
    files = ALLOWED | (EXTENDED if args.extended else {})
    for path, digest in files.items():
        local = args.cache / path
        if not local.is_file():
            local.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(f"https://raw.githubusercontent.com/gregrahn/sqllogictest/{PIN}/{path}", timeout=45) as response:
                raw = response.read(2_000_000)
            if sha(raw) != digest:
                raise ValueError(f"{path} acquisition hash mismatch")
            local.write_bytes(raw)
        if file_sha(local) != digest:
            raise ValueError(f"{path} cache hash mismatch")
    (args.out / "CC0-NOTICE.md").write_bytes((args.cache / "COPYRIGHT.md").read_bytes())

    def check(file, lib):
        protocol = file_sha(tool_path) if file in EXTENDED else ORIGINAL_NATIVE_PROTOCOL
        key = sha(canonical([files[file], protocol, file_sha(sqlite_helper),
                             file_sha(lib) if lib else sqlite3.sqlite_version]).encode())
        receipt = args.out / "native-cache" / (key + ".json")
        if receipt.is_file():
            return json.loads(receipt.read_text())
        with tempfile.TemporaryDirectory(prefix="native-slt-") as directory:
            world = Path(directory)
            mounts = mounts_for(world, {}) + ["--ro-bind", str(args.cache.resolve() / file), "/source.test",
                "--ro-bind", str(tool_path), "/sql.py", "--ro-bind", str(sqlite_helper), "/ops/worker.py"]
            env = {"HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": "/ops"}
            if lib:
                env["LD_PRELOAD"] = str(lib)
            mode = ["--extended"] if file in EXTENDED else []
            code, out, err, _ = invoke(mounts, ["/usr/bin/taskset", "-c", CPU, "/usr/bin/python3", "/sql.py", "--worker", *mode],
                                      cwd="/work", env=env, seconds=200 if mode else 100, memory_mb=1024)
            if code:
                raise ValueError(f"{file} native failed: {(err or out).decode(errors='replace')[-1000:]}")
            result = json.loads((world / "check.json").read_text())
        write(receipt, result)
        return result

    jobs = [(file, lib) for file in files if file.endswith(".test") for lib in (None, reference)]
    def attempt(job):
        try:
            return check(*job)
        except Exception as error:
            return {"error": str(error)}
    with ThreadPoolExecutor(max_workers=4) as pool:
        paired = dict(zip(jobs, pool.map(attempt, jobs), strict=True))
    contexts, rows = {}, []
    exclusions, forms, outcomes = Counter(), Counter(), set()
    seen = set()
    sources = {}
    for file in (name for name in files if name.endswith(".test")):
        a, b = [paired[(file, lib)] for lib in (None, reference)]
        if "error" in a or "error" in b:
            sources[file] = {"primary": a.get("error"), "reference": b.get("error")}
            continue
        if a["source_id"] == b["source_id"]:
            raise ValueError("Both native jobs resolved to the same SQLite build")
        arm = {item["line"]: item for item in b["native"]}
        first = len(rows)
        for item in a["native"]:
            other = arm.get(item["line"])
            setup = a["contexts"][item["context"]]
            if not other or canonical(item) != canonical(other) or setup != b["contexts"].get(item["context"]):
                exclusions["no independent typed and world consensus"] += 1
                continue
            query = re.sub(r"\s+", "", item["sql"]).lower()
            identity = sha((item["context"] + "\0" + query).encode())
            if identity in seen:
                exclusions["duplicate source program"] += 1
                continue
            shape = template(item["sql"])
            if forms[shape] >= 12:
                exclusions["twelve-case shared SQL template cap"] += 1
                continue
            seen.add(identity)
            forms[shape] += 1
            contexts[item["context"]] = setup
            outcomes.add(sha(canonical(item["answer"]).encode()))
            rows.append({"id": f"slt:{file}:{item['line']}", "source": file, "source_sha256": files[file],
                         "language": "SQLite SQL", "oss_repo": REPO, "oss_commit": PIN, "oss_license": "CC0-1.0",
                         "context_sha256": item["context"], "program_source_sha256": identity, "sql": item["sql"],
                         "row_order": item["order"], "upstream_assertion": item["assertion"], "answer": item["answer"]})
        sources[file] = {"primary": {key: a[key] for key in ("cpu_ns", "excluded", "source_id", "version")},
                         "reference": {key: b[key] for key in ("cpu_ns", "excluded", "source_id", "version")},
                         "primary_upstream_assertions": len(a["native"]), "reference_upstream_assertions": len(b["native"]),
                         "original_query_count": a.get("upstream_candidate_count"),
                         "preselected_queries": a.get("preselected_candidates"),
                         "verified": len(rows) - first}
    jsonl(args.out / "programs.jsonl", rows)
    jsonl(args.out / "contexts.jsonl", [{"sha256": key, **value} for key, value in sorted(contexts.items())])
    report = {"repo": REPO, "revision": PIN, "notice_sha256": ALLOWED["COPYRIGHT.md"],
              "license": "CC0-1.0", "runtime": "SQLite SQL", "verified": len(rows),
              "distinct_source_files": len({row["source"] for row in rows}),
              "distinct_outcomes": len(outcomes), "contexts": len(contexts), "template_cap": 12,
              "native_validation_by_file": sources, "cross_native_exclusions": exclusions,
              "program_sha256": file_sha(args.out / "programs.jsonl"),
              "contexts_sha256": file_sha(args.out / "contexts.jsonl")}
    write(args.out / "report.json", report)
    print(canonical(report))
    if not rows:
        sys.exit(1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        native("--extended" in sys.argv[2:])
    else:
        collect()
