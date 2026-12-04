"""Observe native SQLite calls from pinned sqlite-backed mapping implementations."""
import base64
import importlib.util
import json
import re
import sqlite3
import sys

effects = []
connect = sqlite3.connect


def encode_value(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


def sql_value(value):
    return {"__bytes_b64__": base64.b64encode(value).decode()} if isinstance(value, bytes) else value


def add(sql, params, op, result):
    effect = {"operation": op, "arguments": [{"sql": sql, "params": list(params)}], "result": result}
    table = re.search(r'(?i)\b(?:INTO|FROM|UPDATE)\s+"?([a-z_][a-z_0-9]*)', sql)
    if table:
        mode = "reads" if op == "db.query" else "writes"
        effect["observedResources"] = {mode: [f"sqlite:{table[1].lower()}"]}
    effects.append(effect)


class Cursor:
    def __init__(self, owner):
        self.owner = owner
        self.raw = owner.connection.cursor()
        self.rows = iter(())

    def execute(self, sql, params=()):
        before = self.owner.connection.in_transaction
        changes = self.owner.connection.total_changes
        self.raw.execute(sql, params)
        self.rowcount = self.raw.rowcount
        after = self.owner.connection.in_transaction
        if after and not before and not sql.strip().upper().startswith("BEGIN"):
            add("BEGIN", (), "db.exec", {"changes": 0})
        if sql.strip().upper().startswith("SELECT "):
            rows = self.raw.fetchall()
            self.rows = iter(rows)
            columns = [field[0] for field in self.raw.description]
            add(sql, params, "db.query", {"columns": columns, "rows": [list(map(sql_value, row)) for row in rows]})
        else:
            add(sql, params, "db.exec", {"changes": self.owner.connection.total_changes - changes})
        return self

    def close(self):
        self.raw.close()

    def fetchone(self):
        return next(self.rows, None)

    def __iter__(self):
        return self.rows


class Connection:
    def __init__(self, *args, **kwargs):
        self.connection = connect(*args, **kwargs)

    def cursor(self):
        return Cursor(self)

    def execute(self, sql, params=()):
        return self.cursor().execute(sql, params)

    def commit(self):
        before = self.connection.in_transaction
        self.connection.commit()
        if before:
            add("COMMIT", (), "db.exec", {"changes": 0})

    def close(self):
        before = self.connection.in_transaction
        self.connection.close()
        if before:
            add("ROLLBACK", (), "db.exec", {"changes": 0})


def workload():
    book = json.load(sys.stdin)
    dialect = sys.argv[1]
    paths = {"sqlitedict": "/source/sqlitedict.py", "dbm": "/source/Lib/dbm/sqlite3.py"}
    spec = importlib.util.spec_from_file_location("upstream", paths[dialect])
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    if len(sys.argv) == 2:
        sqlite3.connect = Connection
    if dialect == "sqlitedict":
        store = upstream.SqliteDict("/world/storage.db", encode=str, decode=str, outer_stack=False)
    else:
        store = upstream.open("/world/storage.db", "c")
    answers = {}
    try:
        for step in book["steps"]:
            op = step["op"]
            if op == "put":
                store[step["key"]] = step["value"]
            elif op == "get":
                answers[step["id"]] = encode_value(store[step["key"]])
            elif op == "commit":
                store.commit()
    finally:
        store.close()
    print(json.dumps({"answers": answers, "effects": effects}, sort_keys=True))


if __name__ == "__main__":
    workload()
