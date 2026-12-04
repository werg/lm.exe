"""Execute one isolated batch of bounded SQLite conformance trajectories."""

from collections import Counter
import json
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
from time import process_time_ns

MAX_ROWS = 48
MAX_OUTPUT = 10_000
BLOCKED_FUNCTIONS = {
    "current_date", "current_time", "current_timestamp", "date", "datetime", "julianday",
    "load_extension", "random", "randomblob", "readfile", "sqlite_source_id", "sqlite_version",
    "strftime", "time", "timediff", "unixepoch", "writefile",
}


def wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def encode_cell(value):
    if value is None:
        return ["null", None]
    if type(value) is int:
        return ["integer", value]
    if type(value) is float:
        return ["real", repr(value)]
    if isinstance(value, bytes):
        return ["blob", value.hex()]
    if isinstance(value, str):
        return ["text", value]
    raise ValueError(f"unhandled SQLite value type {type(value)}")


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def bounded_rows(cursor):
    rows = cursor.fetchmany(MAX_ROWS + 1)
    if len(rows) > MAX_ROWS:
        raise ValueError("row bound")
    return rows


def world(conn):
    schema = bounded_rows(conn.execute(
        "select type,name,tbl_name,sql from sqlite_schema "
        "where name != 'sqlite_schema' order by type,name"
    ))
    tables = {}
    for kind, name, _, _ in schema:
        if kind != "table":
            continue
        columns = bounded_rows(conn.execute(f"pragma table_xinfo({quote(name)})"))
        values = bounded_rows(conn.execute(f"select * from {quote(name)}"))
        tables[name] = {"columns": columns, "rows": sorted([[encode_cell(v) for v in row] for row in values], key=wire)}
    return {"schema": schema, "tables": tables}


def split_sql(script):
    start = 0
    for index, character in enumerate(script):
        if character == ";" and sqlite3.complete_statement(script[start:index+1]):
            statement = script[start:index+1].strip()
            if statement:
                yield statement
            start = index + 1
    if script[start:].strip():
        yield script[start:].strip()


def authorizer(action, one, two, dbname, trigger):
    if action in {sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH, sqlite3.SQLITE_CREATE_VTABLE,
                  sqlite3.SQLITE_DROP_VTABLE, sqlite3.SQLITE_PRAGMA, sqlite3.SQLITE_ANALYZE}:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and two.lower() in BLOCKED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def connection(path):
    conn = sqlite3.connect(path, isolation_level=None, timeout=0.1)
    conn.execute("pragma trusted_schema=off")
    for kind, limit in [(sqlite3.SQLITE_LIMIT_LENGTH, 131_072), (sqlite3.SQLITE_LIMIT_SQL_LENGTH, 65_536),
                        (sqlite3.SQLITE_LIMIT_ATTACHED, 0), (sqlite3.SQLITE_LIMIT_TRIGGER_DEPTH, 16)]:
        conn.setlimit(kind, limit)
    return conn


def exec_block(conn, sql):
    results = []
    fault = None
    budget = 100
    def progress():
        nonlocal budget
        budget -= 1
        return budget <= 0

    conn.set_progress_handler(progress, 1000)
    conn.set_authorizer(authorizer)
    try:
        for index, statement in enumerate(split_sql(sql)):
            cursor = conn.execute(statement)
            if cursor.description:
                results.append({"statement": index,
                                "columns": [column[0] for column in cursor.description],
                                "rows": bounded_rows(cursor)})
    except sqlite3.Error as error:
        if error.sqlite_errorname in {"SQLITE_AUTH", "SQLITE_INTERRUPT", "SQLITE_TOOBIG"} or (
                "unsafe use" in str(error) or "not authorized" in str(error)):
            raise ValueError("blocked or bounded SQL") from error
        fault = {"statement": index, "code": error.sqlite_errorname, "message": str(error)}
    finally:
        conn.set_authorizer(None)
        conn.set_progress_handler(None, 0)
    return results, fault


def assertion_matches(expected, query_results, fault):
    kind = expected["kind"]
    if kind == "error":
        return fault is not None and fault["message"] == expected["message"]
    if fault:
        return False
    if kind == "ok":
        return not query_results
    rows = [row for result in query_results for row in result["rows"]]
    if kind == "tcl":
        vals = ["" if v is None else str(v) for row in rows for v in row]
        return vals == expected["values"]
    declared = expected["types"]
    if len(query_results) != 1 or len(query_results[0]["columns"]) != len(declared):
        return False
    def normalize_reference(value, hint):
        if value == "NULL":
            return "NULL"
        if hint == "I":
            return str(int(value))
        if hint == "R":
            return repr(float(value))
        return value.replace("(empty)", "") if value == "(empty)" else value
    def normalize_value(value, hint):
        if value is None:
            return "NULL"
        if hint == "R" and type(value) in {int, float}:
            return repr(float(value))
        if hint == "I" and type(value) is int:
            return str(value)
        if hint == "T" and type(value) is str:
            return value
        raise ValueError("SLT storage class mismatch")
    try:
        actual = [tuple(normalize_value(x, hint) for x, hint in zip(row, declared, strict=True)) for row in rows]
        gold = [tuple(normalize_reference(x, hint) for x, hint in zip(row, declared, strict=True)) for row in expected["rows"]]
    except (TypeError, ValueError):
        return False
    if expected["order"] == "rowsort":
        return Counter(actual) == Counter(gold)
    if expected["order"] == "valuesort":
        return Counter(v for row in actual for v in row) == Counter(v for row in gold for v in row)
    return actual == gold


def state(writer, reader):
    return {"in_transaction": writer.in_transaction, "writer": world(writer), "committed": world(reader)}


def execute(candidate):
    start = process_time_ns()
    report = {"id": candidate["id"]}
    try:
        with tempfile.TemporaryDirectory(dir="/work") as local:
            path = Path(local) / "subject.db"
            writer = connection(path)
            reader = connection(path)
            try:
                for block in candidate["setup"]:
                    results, fault = exec_block(writer, block["sql"])
                    if not assertion_matches(block["assertion"], results, fault):
                        raise ValueError(f"setup assertion mismatch: {block['line']}; {fault}")
                before = state(writer, reader)
                steps = []
                for block in candidate["steps"]:
                    results, fault = exec_block(writer, block["sql"])
                    if not assertion_matches(block["assertion"], results, fault):
                        raise ValueError(f"target assertion mismatch: {block['line']}; {fault}")
                    for result in results:
                        result["rows"] = [[encode_cell(v) for v in row] for row in result["rows"]]
                        if block["assertion"].get("order") in {"rowsort", "valuesort"}:
                            result["rows"] = sorted(result["rows"], key=wire)
                    steps.append({"query_results": results, "error": fault, **state(writer, reader)})
                writer.close()
                answer = {"initial": before, "steps": steps, "committed_after_close": world(reader)}
                if len(wire(answer).encode()) > MAX_OUTPUT:
                    raise ValueError("output byte bound")
                report.update(passed=True, answer=answer)
            finally:
                writer.close()
                reader.close()
    except Exception as error:
        report.update(passed=False, error=str(error)[:350])
    return report | {"cpu_ns": process_time_ns() - start}


if __name__ == "__main__":
    with sqlite3.connect(":memory:") as probe:
        identity = probe.execute("select sqlite_source_id()").fetchone()[0]
    batch = json.load(sys.stdin)
    print(wire({"engine": sqlite3.sqlite_version, "source_id": identity,
                "results": [execute(row) for row in batch]}))
