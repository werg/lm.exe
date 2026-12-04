"""Capture pinned downstream tests on a real, file-backed SQLite connection."""

from contextlib import redirect_stdout
import json
from pathlib import Path
import re
import sqlite3
import sys
import tempfile


def state(connection):
    cursor = sqlite3.Connection.cursor(connection)
    objects = cursor.execute(
        "SELECT type,name FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%' ORDER BY type,name"
    ).fetchall()
    tables = {}
    for kind, name in objects:
        if kind == "table":
            identifier = '"' + name.replace('"', '""') + '"'
            tables[name] = [list(row) for row in cursor.execute(f"SELECT * FROM {identifier} ORDER BY rowid")]
    return {"tables": tables, "triggers": [name for kind, name in objects if kind == "trigger"]}


def source_id():
    connection = sqlite3.connect(":memory:")
    try:
        return connection.execute("SELECT sqlite_source_id()").fetchone()[0]
    finally:
        connection.close()


def observation(writer, reader, error=None):
    return {"in_transaction": writer.in_transaction, "writer": state(writer), "reader": state(reader),
            "error": error.sqlite_errorname if error else None}


class Cursor(sqlite3.Cursor):
    def execute(self, sql, parameters=(), /):
        owner = self.connection
        return owner.trace({"sql": sql, "params": parameters}, super().execute, sql, parameters)

    def executemany(self, sql, parameters, /):
        values = list(parameters)
        owner = self.connection
        return owner.trace({"sql": sql, "batch": values}, super().executemany, sql, values)

    def executescript(self, sql, /):
        raise ValueError("Selected downstream workload used an unobserved script boundary")


class Connection(sqlite3.Connection):
    def __init__(self, path, *args, **kwargs):
        super().__init__(path, *args, **kwargs)
        self.trace_events = []
        self.reader = sqlite3.connect(path, isolation_level=None)
        self.active_trace = True

    def trace(self, wire, execute, *args):
        error = None
        try:
            return execute(*args)
        except sqlite3.Error as exc:
            error = exc
            raise
        finally:
            if self.active_trace:
                self.trace_events.append({"wire": wire, "observed": observation(self, self.reader, error)})

    def cursor(self, factory=Cursor):
        return super().cursor(factory)

    def execute(self, sql, parameters=(), /):
        return self.cursor().execute(sql, parameters)

    def executemany(self, sql, parameters, /):
        return self.cursor().executemany(sql, parameters)

    def executescript(self, sql, /):
        raise ValueError("Selected downstream workload used an unobserved script boundary")

    def commit(self):
        return self.trace({"action": "commit"}, super().commit)

    def rollback(self):
        return self.trace({"action": "rollback"}, super().rollback)

    def close(self):
        self.reader.close()
        super().close()


def normalize(events):
    names = {}

    def replace(match):
        name = match[0]
        if name not in names:
            names[name] = f"application_sp_{len(names) + 1}"
        return names[name]

    for event in events:
        sql = event["wire"].get("sql")
        if sql is not None:
            event["wire"]["sql"] = re.sub(r"(?<!\w)(?:sqlite_utils_|s)[a-f0-9]{32}(?!\w)", replace, sql)
    return events


def capture_sqlite_utils(case, directory):
    import runpy
    from sqlite_utils.db import Database

    conn = sqlite3.connect(str(directory / "downstream.db"), factory=Connection)
    source = runpy.run_path("/source/tests/test_atomic.py")
    source[case](Database(conn, execute_plugins=False))
    result = {"autocommit_driver": conn.isolation_level is None, "events": normalize(conn.trace_events)}
    conn.close()
    return result


def capture_peewee(case, directory):
    from tests.transactions import TestTransaction

    test = TestTransaction(case)
    test.database.init(str(directory / "downstream.db"), factory=Connection)
    test.setUp()
    try:
        getattr(test, case)()
        conn = test.database.connection()
        result = {"autocommit_driver": conn.isolation_level is None, "events": normalize(conn.trace_events[:])}
        conn.active_trace = False
        return result
    finally:
        test.tearDown()


def main():
    source, case = sys.argv[1:]
    run = {"sqlite-utils": capture_sqlite_utils, "peewee": capture_peewee}[source]
    with tempfile.TemporaryDirectory(dir="/work") as work, redirect_stdout(sys.stderr):
        result = run(case, Path(work))
    print(json.dumps({**result, "sqlite_source_id": source_id()}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
