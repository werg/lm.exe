"""SQL query-planning and execution runtime, conversation export, audit, and live grading session.

Backed purely by Python stdlib sqlite3 in-memory (:memory:) with strict deterministic pragmas.
Supports:
  - Mode A (sqlMode="inline"): inline DDL + compact typed table rows + query or multi-statement DML/transaction.
    - worldMode="readonly": grades exact {columns, rows} (ordered when top-level ORDER BY is present,
      multiset equality otherwise) or exact SQL/constraint error (kind="throw").
    - worldMode="stateful": grades BOTH returned query result(s) AND exact mutated database table diffs
      (mutatedTables / finalWorld).
  - Mode B (sqlMode="ondemand"): prompt supplies ONLY DDL + table row-count/index catalog (no raw rows).
    Declares db.table_stats, db.index_lookup, db.scan_table (never db.explain_hint).
    Supports batched multi-tool calls in a single assistant turn (returning one role="tool" message per
    tool_call_id) and commutative read grading (any valid read plan producing the exact SQL result passes).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import sqlite3
from typing import Any

from tinker_multilang.codebase import (
    ADAPTIVE_MANIFEST_FILE_THRESHOLD,
    CODE_LIST_OPERATION,
    CODE_LIST_TOOL_SPEC,
    CODE_LOAD_OPERATION,
    CODE_SEARCH_OPERATION,
    CODE_SEARCH_TOOL_SPEC,
    MULTILANG_CODE_LOAD_TOOL_DESCRIPTION,
    is_multifile_task as _is_sql_multifile_task,
    normalize_codebase_files as _normalize_sql_codebase_files,
    render_multilang_manifest as _render_sql_manifest,
    serve_code_list as _serve_sql_code_list,
    serve_code_search as _serve_sql_code_search,
    serve_multilang_code_load as _serve_sql_code_load,
)

TINKER_SQL_EXECUTION_SCHEMA = "readable-sql-execution/1"
TINKER_SQL_TRACE_FORMATS = ("full", "compact", "actions-only")
TINKER_SQL_REASONING_CHANNELS = ("thinking", "text")

DB_TABLE_STATS_OPERATION = "db.table_stats"
DB_INDEX_LOOKUP_OPERATION = "db.index_lookup"
DB_SCAN_TABLE_OPERATION = "db.scan_table"

SQL_ONDEMAND_TOOLS: tuple[str, ...] = (
    DB_TABLE_STATS_OPERATION,
    DB_INDEX_LOOKUP_OPERATION,
    DB_SCAN_TABLE_OPERATION,
)

_NONDETERMINISTIC_SQL_RE = re.compile(
    r"\b(?:RANDOM|RANDOMBLOB)\s*\("
    r"|\b(?:CURRENT_TIMESTAMP|CURRENT_DATE|CURRENT_TIME)\b"
    r"|\b(?:DATE|DATETIME|TIME|JULIANDAY|UNIXEPOCH)\s*\(\s*'now'",
    re.IGNORECASE,
)

_FENCE_RE = re.compile(r"```(?:json)?[ \t]*\r?\n?([\s\S]*?)```")

_MAX_SCAN_LIMIT = 200
_MAX_INDEX_ROWS = 500


def _demand(condition: bool, message: str) -> None:
    if not condition:
        raise TypeError(message)


def _json_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha256(value: Any) -> str:
    text = value if isinstance(value, str) else _json_compact(value)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _validate_trace_format(trace_format: str) -> str:
    _demand(trace_format in TINKER_SQL_TRACE_FORMATS, "traceFormat must be full, compact, or actions-only")
    return trace_format


def _validate_reasoning_channel(channel: str) -> str:
    _demand(channel in TINKER_SQL_REASONING_CHANNELS, "reasoningChannel must be thinking or text")
    return channel


def _quote_ident(name: str) -> str:
    _demand(isinstance(name, str) and len(name) > 0, "SQL identifier must be a non-empty string")
    return '"' + name.replace('"', '""') + '"'


def _canonicalize_sql_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        _demand(math.isfinite(value), f"Non-finite SQL float value: {value!r}")
        if value == 0.0:
            return 0.0
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return {"$sql": "blob", "hex": bytes(value).hex()}
    raise TypeError(f"Unsupported SQL value type: {type(value).__name__}")


def _decode_sql_input_value(value: Any) -> Any:
    if isinstance(value, dict) and value.get("$sql") == "blob" and isinstance(value.get("hex"), str):
        return bytes.fromhex(value["hex"])
    if value is None or isinstance(value, (str, int, float)):
        return _canonicalize_sql_value(value)
    if isinstance(value, bool):
        return int(value)
    raise TypeError(f"Unsupported SQL parameter/cell type: {type(value).__name__}")


def _sql_values_equal(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return False
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_sql_values_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_sql_values_equal(x, y) for x, y in zip(a, b))
    return a == b


def _sql_sort_key(value: Any) -> tuple[int, Any]:
    if value is None:
        return (0, "")
    if isinstance(value, bool):
        return (1, int(value))
    if isinstance(value, int):
        return (2, value)
    if isinstance(value, float):
        return (3, round(value, 8))
    if isinstance(value, str):
        return (4, value)
    if isinstance(value, dict):
        return (5, _json_compact(value))
    return (6, str(value))


def _rows_equal(actual: Any, expected: list[list[Any]], *, ordered: bool) -> bool:
    if not isinstance(actual, list) or len(actual) != len(expected):
        return False
    for row in actual:
        if not isinstance(row, list):
            return False
    if ordered:
        return all(
            len(a_row) == len(e_row) and all(_sql_values_equal(av, ev) for av, ev in zip(a_row, e_row))
            for a_row, e_row in zip(actual, expected)
        )
    a_sorted = sorted(actual, key=lambda r: tuple(_sql_sort_key(v) for v in r))
    e_sorted = sorted(expected, key=lambda r: tuple(_sql_sort_key(v) for v in r))
    # Greedy match within sorted order, with fallback scan for near-equal floats
    used = [False] * len(e_sorted)
    for a_row in a_sorted:
        matched = False
        for idx, e_row in enumerate(e_sorted):
            if used[idx]:
                continue
            if len(a_row) == len(e_row) and all(_sql_values_equal(av, ev) for av, ev in zip(a_row, e_row)):
                used[idx] = True
                matched = True
                break
        if not matched:
            return False
    return True


def _strip_sql_comments_and_strings(sql: str) -> str:
    """Replace string literals and comments with spaces while preserving SQL structure."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if ch == "-" and nxt == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            out.append(" ")
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i = min(n, i + 2)
            out.append(" ")
            continue
        if ch in ("'", '"', "`"):
            quote = ch
            i += 1
            while i < n:
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append("''" if quote == "'" else '""')
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def split_sql_statements(sql: str) -> list[str]:
    """Split a SQL script into individual statements, preserving CREATE TRIGGER ... BEGIN ... END."""
    _demand(isinstance(sql, str), "SQL script must be a string")
    stmts: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(sql)
    in_trigger_body = False
    case_depth = 0
    word_acc: list[str] = []

    def _flush_word() -> str:
        if not word_acc:
            return ""
        w = "".join(word_acc).upper()
        word_acc.clear()
        return w

    def _stmt_is_create_trigger(text: str) -> bool:
        cleaned = _strip_sql_comments_and_strings(text).strip()
        return bool(re.match(r"^CREATE\s+(?:TEMP(?:ORARY)?\s+)?TRIGGER\b", cleaned, re.IGNORECASE))

    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        # Line comment
        if ch == "-" and nxt == "-":
            _flush_word()
            start = i
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            buf.append(sql[start:i])
            continue

        # Block comment
        if ch == "/" and nxt == "*":
            _flush_word()
            start = i
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i = min(n, i + 2)
            buf.append(sql[start:i])
            continue

        # Quoted strings / identifiers
        if ch in ("'", '"', "`"):
            _flush_word()
            quote = ch
            start = i
            i += 1
            while i < n:
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            buf.append(sql[start:i])
            continue

        if ch.isalnum() or ch == "_":
            word_acc.append(ch)
            buf.append(ch)
            i += 1
            continue

        word = _flush_word()
        if word:
            if not in_trigger_body and word == "BEGIN" and _stmt_is_create_trigger("".join(buf)):
                in_trigger_body = True
                case_depth = 0
            elif in_trigger_body:
                if word == "CASE":
                    case_depth += 1
                elif word == "END":
                    if case_depth > 0:
                        case_depth -= 1
                    else:
                        in_trigger_body = False

        if ch == ";" and not in_trigger_body:
            stmt_text = "".join(buf).strip()
            cleaned = _strip_sql_comments_and_strings(stmt_text).strip()
            if cleaned:
                stmts.append(stmt_text)
            buf = []
            i += 1
            continue

        buf.append(ch)
        i += 1

    _flush_word()
    tail = "".join(buf).strip()
    if _strip_sql_comments_and_strings(tail).strip():
        stmts.append(tail)
    return stmts


def has_top_level_order_by(sql: str) -> bool:
    """Return True iff the last query statement has a top-level ORDER BY clause (outside parens/OVER)."""
    stmts = split_sql_statements(sql)
    if not stmts:
        return False
    # Inspect the last SELECT/WITH/VALUES statement
    target = None
    for stmt in reversed(stmts):
        head = _strip_sql_comments_and_strings(stmt).strip().upper()
        if re.match(r"^(?:SELECT|WITH|VALUES)\b", head):
            target = stmt
            break
    if target is None:
        return False
    cleaned = _strip_sql_comments_and_strings(target)
    depth = 0
    top_chars: list[str] = []
    for ch in cleaned:
        if ch == "(":
            depth += 1
            top_chars.append(" ")
        elif ch == ")":
            depth = max(0, depth - 1)
            top_chars.append(" ")
        elif depth == 0:
            top_chars.append(ch)
        else:
            top_chars.append(" ")
    top_level = "".join(top_chars)
    return bool(re.search(r"\bORDER\s+BY\b", top_level, re.IGNORECASE))


def _normalize_sql_whitespace(sql: str) -> str:
    cleaned = _strip_sql_comments_and_strings(sql)
    # Keep string contents in hash by normalizing only whitespace outside strings;
    # simple canonical normalization of schema+query text:
    return re.sub(r"\s+", " ", sql.strip())


def normalized_sql_source_hash(schema: str, query: str) -> str:
    """Canonical SHA-256 hash of SQL schema + query (whitespace-normalized)."""
    norm = _normalize_sql_whitespace(schema) + "\n--\n" + _normalize_sql_whitespace(query)
    return _sha256(norm)


def _is_trigger_ddl(stmt: str) -> bool:
    cleaned = _strip_sql_comments_and_strings(stmt).strip()
    return bool(re.match(r"^CREATE\s+(?:TEMP(?:ORARY)?\s+)?TRIGGER\b", cleaned, re.IGNORECASE))


def _is_tx_control(stmt: str) -> bool:
    cleaned = _strip_sql_comments_and_strings(stmt).strip().upper()
    return bool(re.match(r"^(?:BEGIN|COMMIT|END|ROLLBACK|SAVEPOINT|RELEASE|PRAGMA)\b", cleaned))


def _stmt_verb(stmt: str) -> str:
    cleaned = _strip_sql_comments_and_strings(stmt).strip().upper()
    m = re.match(r"^([A-Z]+)\b", cleaned)
    return m.group(1) if m else "SQL"


def _open_memory_db(
    schema: str,
    initial_tables: dict[str, dict[str, Any]] | None = None,
    seed_sql: str | None = None,
) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", isolation_level=None)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA temp_store = MEMORY;")
    conn.execute("PRAGMA case_sensitive_like = OFF;")
    conn.execute("PRAGMA reverse_unordered_selects = OFF;")

    ddl_stmts = split_sql_statements(schema)
    pre_trigger_ddl = [s for s in ddl_stmts if not _is_trigger_ddl(s)]
    trigger_ddl = [s for s in ddl_stmts if _is_trigger_ddl(s)]

    for stmt in pre_trigger_ddl:
        conn.execute(stmt)

    if initial_tables:
        for table_name, tdata in initial_tables.items():
            cols = tdata["columns"]
            rows = tdata["rows"]
            if not rows:
                continue
            col_list = ", ".join(_quote_ident(c) for c in cols)
            placeholders = ", ".join("?" for _ in cols)
            insert_sql = f"INSERT INTO {_quote_ident(table_name)} ({col_list}) VALUES ({placeholders})"
            decoded_rows = [[_decode_sql_input_value(v) for v in row] for row in rows]
            conn.executemany(insert_sql, decoded_rows)

    if seed_sql:
        for stmt in split_sql_statements(seed_sql):
            conn.execute(stmt)

    for stmt in trigger_ddl:
        conn.execute(stmt)

    return conn


def _table_has_rowid(conn: sqlite3.Connection, table_name: str) -> bool:
    try:
        conn.execute(f"SELECT rowid FROM {_quote_ident(table_name)} LIMIT 0")
        return True
    except sqlite3.OperationalError:
        return False


def _snapshot_tables(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    tables = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    ]
    snap: dict[str, dict[str, Any]] = {}
    for tbl in tables:
        info = conn.execute(f"PRAGMA table_info({_quote_ident(tbl)})").fetchall()
        cols = [str(r[1]) for r in info]
        order_suffix = " ORDER BY rowid" if _table_has_rowid(conn, tbl) else ""
        raw_rows = conn.execute(f"SELECT * FROM {_quote_ident(tbl)}{order_suffix}").fetchall()
        rows = [[_canonicalize_sql_value(v) for v in r] for r in raw_rows]
        snap[tbl] = {"columns": cols, "rows": rows}
    return snap


def _compute_mutated_tables(
    before: dict[str, dict[str, Any]],
    after: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    mutated: dict[str, dict[str, Any]] = {}
    for tbl in sorted(set(before.keys()) | set(after.keys())):
        if tbl not in after:
            mutated[tbl] = {"dropped": True}
        elif tbl not in before:
            mutated[tbl] = copy.deepcopy(after[tbl])
        else:
            b = before[tbl]
            a = after[tbl]
            if b["columns"] != a["columns"] or not _rows_equal(a["rows"], b["rows"], ordered=True):
                mutated[tbl] = copy.deepcopy(a)
    return mutated


def _table_indexes(conn: sqlite3.Connection, table_name: str) -> list[dict[str, Any]]:
    info = conn.execute(f"PRAGMA table_info({_quote_ident(table_name)})").fetchall()
    pk_cols = [str(r[1]) for r in sorted((r for r in info if r[5] > 0), key=lambda r: r[5])]
    indexes: list[dict[str, Any]] = []
    if pk_cols:
        indexes.append({"name": "PRIMARY", "unique": True, "columns": pk_cols})
    idx_list = conn.execute(f"PRAGMA index_list({_quote_ident(table_name)})").fetchall()
    for idx_row in idx_list:
        idx_name = str(idx_row[1])
        unique = bool(idx_row[2])
        origin = str(idx_row[3]) if len(idx_row) > 3 else ""
        idx_info = conn.execute(f"PRAGMA index_info({_quote_ident(idx_name)})").fetchall()
        idx_cols = [str(r[2]) for r in sorted(idx_info, key=lambda r: r[0]) if r[2] is not None]
        if origin == "pk" and idx_cols == pk_cols:
            continue
        indexes.append({"name": idx_name, "unique": unique, "columns": idx_cols})
    return indexes


def _build_table_catalog(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    tables = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    ]
    catalog: list[dict[str, Any]] = []
    for tbl in tables:
        info = conn.execute(f"PRAGMA table_info({_quote_ident(tbl)})").fetchall()
        cols = [str(r[1]) for r in info]
        row_count = int(conn.execute(f"SELECT COUNT(*) FROM {_quote_ident(tbl)}").fetchone()[0])
        indexes = _table_indexes(conn, tbl)
        catalog.append({
            "table": tbl,
            "rowCount": row_count,
            "columns": cols,
            "indexes": indexes,
        })
    return catalog


def _format_eqp(conn: sqlite3.Connection, stmt: str, params: list[Any] | None = None) -> list[str]:
    if _is_tx_control(stmt):
        return []
    try:
        rows = conn.execute(f"EXPLAIN QUERY PLAN {stmt}", params or []).fetchall()
    except sqlite3.Error:
        return []
    lines: list[str] = []
    for r in rows:
        # SQLite 3.x EQP columns: (id, parent, notused, detail)
        detail = str(r[3]) if len(r) >= 4 else str(r[-1])
        lines.append(detail)
    return lines


def _compact_eqp_summary(eqp_lines: list[str]) -> str:
    if not eqp_lines:
        return "DIRECT EVAL"
    return " -> ".join(eqp_lines[:8]) + (f" (+{len(eqp_lines) - 8} steps)" if len(eqp_lines) > 8 else "")


# ---------------------------------------------------------------------------
# On-demand DB tool implementations (db.table_stats, db.index_lookup, db.scan_table)
# ---------------------------------------------------------------------------

def _sql_tool_declaration(operation: str) -> dict[str, Any]:
    if operation == DB_TABLE_STATS_OPERATION:
        return {
            "type": "function",
            "function": {
                "name": DB_TABLE_STATS_OPERATION,
                "description": (
                    "Inspect table row count, columns, indexes, and per-column min/max/distinct statistics "
                    "(1 argument: [table_name])."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "arguments": {
                            "type": "array",
                            "description": "[table_name]",
                        }
                    },
                    "required": ["arguments"],
                },
            },
        }
    if operation == DB_INDEX_LOOKUP_OPERATION:
        return {
            "type": "function",
            "function": {
                "name": DB_INDEX_LOOKUP_OPERATION,
                "description": (
                    "Fetch matching rows using a table index or PRIMARY key "
                    "(3 arguments: [table_name, index_name, conditions]). "
                    "conditions maps column name to an exact value, list of values (IN), or "
                    "{\"op\":\"=\"|\"!=\"|\"<\"|\"<=\"|\">\"|\">=\"|\"IN\"|\"BETWEEN\"|\"LIKE\"|\"IS_NULL\"|\"IS_NOT_NULL\",\"value\":...}. "
                    "Returns matching rows and rowsScanned."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "arguments": {
                            "type": "array",
                            "description": "[table_name, index_name, conditions]",
                        }
                    },
                    "required": ["arguments"],
                },
            },
        }
    if operation == DB_SCAN_TABLE_OPERATION:
        return {
            "type": "function",
            "function": {
                "name": DB_SCAN_TABLE_OPERATION,
                "description": (
                    "Paginated table scan (3 arguments: [table_name, offset, limit], max limit 200). "
                    "Returns rows page, totalRows, hasMore, and rowsScanned."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "arguments": {
                            "type": "array",
                            "description": "[table_name, offset, limit]",
                        }
                    },
                    "required": ["arguments"],
                },
            },
        }
    raise TypeError(f"Unsupported SQL tool operation: {operation}")


def _compile_condition_clause(col: str, spec: Any) -> tuple[str, list[Any]]:
    qcol = _quote_ident(col)
    if spec is None:
        return f"{qcol} IS NULL", []
    if isinstance(spec, list):
        if not spec:
            return "1 = 0", []
        vals = [_decode_sql_input_value(v) for v in spec]
        ph = ", ".join("?" for _ in vals)
        return f"{qcol} IN ({ph})", vals
    if isinstance(spec, dict):
        if "$sql" in spec:
            return f"{qcol} = ?", [_decode_sql_input_value(spec)]
        raw_op = spec.get("op")
        if raw_op is None:
            # Support shorthand like {"$gte": 10, "$lte": 20}
            clauses: list[str] = []
            params: list[Any] = []
            op_map = {
                "$eq": "=", "$ne": "!=", "$lt": "<", "$lte": "<=",
                "$gt": ">", "$gte": ">=", "$like": "LIKE", "$in": "IN",
                "$between": "BETWEEN",
            }
            for k, v in spec.items():
                mapped = op_map.get(k)
                _demand(mapped is not None, f"Unsupported condition operator: {k}")
                sub_sql, sub_p = _compile_condition_clause(col, {"op": mapped, "value": v})
                clauses.append(sub_sql)
                params.extend(sub_p)
            _demand(bool(clauses), "Empty condition dict")
            return "(" + " AND ".join(clauses) + ")", params
        op = str(raw_op).strip().upper()
        val = spec.get("value")
        if op in ("=", "EQ"):
            if val is None:
                return f"{qcol} IS NULL", []
            return f"{qcol} = ?", [_decode_sql_input_value(val)]
        if op in ("!=", "<>", "NE"):
            if val is None:
                return f"{qcol} IS NOT NULL", []
            return f"{qcol} != ?", [_decode_sql_input_value(val)]
        if op in ("<", "LT", "<=", "LTE", ">", "GT", ">=", "GTE", "LIKE"):
            sql_op = {"LT": "<", "LTE": "<=", "GT": ">", "GTE": ">="}.get(op, op)
            return f"{qcol} {sql_op} ?", [_decode_sql_input_value(val)]
        if op == "IN":
            _demand(isinstance(val, list), "IN condition requires a list value")
            if not val:
                return "1 = 0", []
            vals = [_decode_sql_input_value(v) for v in val]
            ph = ", ".join("?" for _ in vals)
            return f"{qcol} IN ({ph})", vals
        if op == "BETWEEN":
            _demand(isinstance(val, list) and len(val) == 2, "BETWEEN condition requires [low, high]")
            return f"{qcol} BETWEEN ? AND ?", [_decode_sql_input_value(val[0]), _decode_sql_input_value(val[1])]
        if op in ("IS_NULL", "IS NULL"):
            return f"{qcol} IS NULL", []
        if op in ("IS_NOT_NULL", "IS NOT NULL"):
            return f"{qcol} IS NOT NULL", []
        raise TypeError(f"Unsupported condition op: {raw_op!r}")
    return f"{qcol} = ?", [_decode_sql_input_value(spec)]


def execute_db_tool(conn: sqlite3.Connection, operation: str, args: list[Any]) -> tuple[str, Any, int]:
    """Execute one read-only db.* tool against live in-memory SQLite.

    Returns (status, result_value, rows_scanned).
    """
    _demand(isinstance(args, list), "Tool arguments must be a list")
    valid_tables = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    }

    if operation == DB_TABLE_STATS_OPERATION:
        if len(args) != 1 or not isinstance(args[0], str):
            return ("rejected", {"name": "ValueError", "message": "db.table_stats expects [table_name]"}, 0)
        tbl = args[0]
        if tbl not in valid_tables:
            return ("rejected", {"name": "OperationalError", "message": f"no such table: {tbl}"}, 0)
        qtbl = _quote_ident(tbl)
        info = conn.execute(f"PRAGMA table_info({qtbl})").fetchall()
        cols = [str(r[1]) for r in info]
        row_count = int(conn.execute(f"SELECT COUNT(*) FROM {qtbl}").fetchone()[0])
        indexes = _table_indexes(conn, tbl)
        col_stats: dict[str, dict[str, Any]] = {}
        for col in cols:
            qcol = _quote_ident(col)
            non_null, distinct, mn, mx = conn.execute(
                f"SELECT COUNT({qcol}), COUNT(DISTINCT {qcol}), MIN({qcol}), MAX({qcol}) FROM {qtbl}"
            ).fetchone()
            col_stats[col] = {
                "nonNull": int(non_null),
                "distinct": int(distinct),
                "min": _canonicalize_sql_value(mn),
                "max": _canonicalize_sql_value(mx),
            }
        return (
            "fulfilled",
            {
                "table": tbl,
                "rowCount": row_count,
                "columns": cols,
                "indexes": indexes,
                "columnStats": col_stats,
            },
            0,
        )

    if operation == DB_INDEX_LOOKUP_OPERATION:
        if len(args) != 3 or not isinstance(args[0], str) or not isinstance(args[1], str) or not isinstance(args[2], dict):
            return (
                "rejected",
                {"name": "ValueError", "message": "db.index_lookup expects [table_name, index_name, conditions]"},
                0,
            )
        tbl, idx_name, conditions = args[0], args[1], args[2]
        if tbl not in valid_tables:
            return ("rejected", {"name": "OperationalError", "message": f"no such table: {tbl}"}, 0)
        indexes = _table_indexes(conn, tbl)
        idx_map = {idx["name"]: idx for idx in indexes}
        if idx_name.upper() in ("PRIMARY", "PK") and "PRIMARY" in idx_map:
            idx_obj = idx_map["PRIMARY"]
            canonical_idx = "PRIMARY"
        elif idx_name in idx_map:
            idx_obj = idx_map[idx_name]
            canonical_idx = idx_name
        else:
            return ("rejected", {"name": "OperationalError", "message": f"no such index {idx_name} on table {tbl}"}, 0)

        qtbl = _quote_ident(tbl)
        cols = [str(r[1]) for r in conn.execute(f"PRAGMA table_info({qtbl})").fetchall()]
        col_set = set(cols)
        if not conditions:
            return ("rejected", {"name": "ValueError", "message": "db.index_lookup requires non-empty conditions"}, 0)
        for c in conditions:
            if c not in col_set:
                return ("rejected", {"name": "OperationalError", "message": f"no such column {c} in table {tbl}"}, 0)
        idx_cols = idx_obj["columns"]
        if idx_cols and not any(c in conditions for c in idx_cols):
            return (
                "rejected",
                {
                    "name": "ValueError",
                    "message": f"index {canonical_idx} covers {idx_cols}; conditions must include at least one indexed column",
                },
                0,
            )
        where_parts: list[str] = []
        where_params: list[Any] = []
        idx_parts: list[str] = []
        idx_params: list[Any] = []
        try:
            for c, spec in conditions.items():
                clause, c_params = _compile_condition_clause(c, spec)
                where_parts.append(clause)
                where_params.extend(c_params)
                if c in idx_cols:
                    idx_parts.append(clause)
                    idx_params.extend(c_params)
        except Exception as exc:
            return ("rejected", {"name": "ValueError", "message": str(exc)}, 0)

        order_suffix = " ORDER BY rowid" if _table_has_rowid(conn, tbl) else ""
        where_sql = " AND ".join(where_parts)
        raw_rows = conn.execute(
            f"SELECT * FROM {qtbl} WHERE {where_sql}{order_suffix} LIMIT {_MAX_INDEX_ROWS + 1}",
            where_params,
        ).fetchall()
        truncated = len(raw_rows) > _MAX_INDEX_ROWS
        if truncated:
            raw_rows = raw_rows[:_MAX_INDEX_ROWS]
        rows = [[_canonicalize_sql_value(v) for v in r] for r in raw_rows]
        if idx_parts:
            rows_scanned = int(
                conn.execute(f"SELECT COUNT(*) FROM {qtbl} WHERE {' AND '.join(idx_parts)}", idx_params).fetchone()[0]
            )
        else:
            rows_scanned = len(rows)
        result_obj: dict[str, Any] = {
            "table": tbl,
            "index": canonical_idx,
            "columns": cols,
            "rows": rows,
            "rowCount": len(rows),
            "rowsScanned": rows_scanned,
        }
        if truncated:
            result_obj["truncated"] = True
        return ("fulfilled", result_obj, rows_scanned)

    if operation == DB_SCAN_TABLE_OPERATION:
        if len(args) < 1 or len(args) > 3 or not isinstance(args[0], str):
            return ("rejected", {"name": "ValueError", "message": "db.scan_table expects [table_name, offset, limit]"}, 0)
        tbl = args[0]
        offset = args[1] if len(args) >= 2 else 0
        limit = args[2] if len(args) >= 3 else 50
        if (
            isinstance(offset, bool)
            or not isinstance(offset, int)
            or offset < 0
            or isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit < 1
            or limit > _MAX_SCAN_LIMIT
        ):
            return (
                "rejected",
                {"name": "ValueError", "message": f"offset must be int >= 0 and limit int in [1, {_MAX_SCAN_LIMIT}]"},
                0,
            )
        if tbl not in valid_tables:
            return ("rejected", {"name": "OperationalError", "message": f"no such table: {tbl}"}, 0)
        qtbl = _quote_ident(tbl)
        cols = [str(r[1]) for r in conn.execute(f"PRAGMA table_info({qtbl})").fetchall()]
        total_rows = int(conn.execute(f"SELECT COUNT(*) FROM {qtbl}").fetchone()[0])
        order_suffix = " ORDER BY rowid" if _table_has_rowid(conn, tbl) else ""
        raw_rows = conn.execute(f"SELECT * FROM {qtbl}{order_suffix} LIMIT ? OFFSET ?", [limit, offset]).fetchall()
        rows = [[_canonicalize_sql_value(v) for v in r] for r in raw_rows]
        return (
            "fulfilled",
            {
                "table": tbl,
                "columns": cols,
                "offset": offset,
                "limit": limit,
                "totalRows": total_rows,
                "rows": rows,
                "hasMore": (offset + len(rows)) < total_rows,
                "rowsScanned": len(rows),
            },
            len(rows),
        )

    return ("rejected", {"name": "ValueError", "message": f"Unknown SQL tool operation: {operation}"}, 0)


# ---------------------------------------------------------------------------
# Prompts & Rendering
# ---------------------------------------------------------------------------

def _build_sql_system_prompt(sql_mode: str, world_mode: str) -> str:
    lines = [
        "Execute the supplied SQLite SQL query/transaction accurately.",
        "- SQLite pragmas: PRAGMA foreign_keys = ON; standard SQLite 3-valued NULL logic and types (int/float/str/null).",
        "- Never invoke undeclared tools or attempt to run the query via an external shell or interpreter.",
    ]
    if sql_mode == "ondemand":
        lines.append(
            "- On-demand database mode: only the DDL schema and table catalog are shown initially. "
            "Use db.table_stats, db.index_lookup, and db.scan_table to retrieve needed data. "
            "You should plan your own index lookups/joins and batch multiple independent tool calls in a single turn."
        )
    if world_mode == "stateful":
        lines.append(
            "- Stateful DML/transaction mode: when execution finishes, end with one JSON completion in a ```json code fence (or bare JSON):"
        )
        lines.append(
            '  {"type":"complete","kind":"return","value":{"columns":[...],"rows":[[...],...],"mutatedTables":{"tbl":{"columns":[...],"rows":[[...],...]}}}}'
        )
        lines.append(
            '  or on SQL/constraint error (with uncommitted transaction changes rolled back): '
            '{"type":"complete","kind":"throw","value":{"name":"IntegrityError","message":"...","mutatedTables":{...}}}'
        )
        lines.append(
            "- mutatedTables must list every table whose rows changed relative to the initial state (empty {} if no table changed)."
        )
    else:
        lines.append(
            "- When execution finishes, end with one JSON completion in a ```json code fence (or bare JSON):"
        )
        lines.append(
            '  {"type":"complete","kind":"return","value":{"columns":[...],"rows":[[...],...]}}'
        )
        lines.append(
            '  or on SQL/constraint error: {"type":"complete","kind":"throw","value":{"name":"IntegrityError","message":"..."}}'
        )
    return "\n".join(lines)


def _render_inline_tables(tables: dict[str, dict[str, Any]]) -> str:
    parts: list[str] = []
    for tbl, data in tables.items():
        cols = data["columns"]
        rows = data["rows"]
        parts.append(f"Table `{tbl}` ({len(rows)} rows):")
        parts.append("```json")
        parts.append(_json_compact({"columns": cols, "rows": rows}))
        parts.append("```")
    return "\n".join(parts)


def _render_table_catalog(catalog: list[dict[str, Any]]) -> str:
    lines = [
        "Table Catalog (rows are stored externally; query via db.table_stats, db.index_lookup, or db.scan_table; "
        "batch independent calls in one turn):"
    ]
    for entry in catalog:
        idx_desc = ", ".join(
            f"{idx['name']}({','.join(idx['columns'])})" + (" UNIQUE" if idx["unique"] and idx["name"] != "PRIMARY" else "")
            for idx in entry["indexes"]
        ) or "none"
        lines.append(
            f"- {entry['table']} ({entry['rowCount']} rows) | columns: {', '.join(entry['columns'])} | indexes: {idx_desc}"
        )
    return "\n".join(lines)


def _sql_code_tool_declarations(prepared: dict[str, Any]) -> list[dict[str, Any]]:
    if not _is_sql_multifile_task(prepared):
        return []
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": CODE_LOAD_OPERATION,
                "description": MULTILANG_CODE_LOAD_TOOL_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "arguments": {
                            "type": "array",
                            "description": "One or more code.load request objects ({path, mode?, symbol?, start_line?, end_line?}).",
                        }
                    },
                    "required": ["arguments"],
                },
            },
        }
    ]
    files = prepared["files"]
    if len(files) > ADAPTIVE_MANIFEST_FILE_THRESHOLD or (prepared.get("task") or {}).get("enableCodeSearch"):
        tools.append(copy.deepcopy(CODE_LIST_TOOL_SPEC))
        tools.append(copy.deepcopy(CODE_SEARCH_TOOL_SPEC))
    return tools


def initial_sql_messages(prepared: dict[str, Any]) -> list[dict[str, Any]]:
    """Build initial public messages (system, optional tool_declare, user) for a SQL task."""
    sql_mode = prepared["sqlMode"]
    world_mode = prepared["worldMode"]
    multifile = _is_sql_multifile_task(prepared)
    system_prompt = _build_sql_system_prompt(sql_mode, world_mode)
    if multifile:
        system_prompt += (
            '\n- Multi-file SQL repository mode: only the entry SQL file is shown initially. Call code.load with '
            '{"arguments":[{"path":"..."}]} (whole file), {"arguments":[{"path":"...","mode":"outline"|"imports"}]}, '
            '{"arguments":[{"path":"...","symbol":"..."}]}, or {"arguments":[{"path":"...","start_line":N,"end_line":M}]} '
            "(and code.list / code.search when declared) to inspect schema, views, triggers, and query files; batch independent calls."
        )

    user_parts: list[str] = []
    if multifile:
        files = prepared["files"]
        entry_file = prepared["entryFile"]
        loaded_files = prepared.get("initialLoadedFiles") or [entry_file]
        if sql_mode == "ondemand":
            user_parts.append("Plan and execute this multi-file SQLite repository against the on-demand database:")
        elif world_mode == "stateful":
            user_parts.append("Execute this multi-file SQLite stateful DML/transaction repository:")
        else:
            user_parts.append("Execute this multi-file SQLite repository:")
        user_parts.append(_render_sql_manifest(files, entry_file, loaded_files, language="sql"))
        user_parts.append(f"Loaded entry file ({entry_file}):")
        user_parts.append("```sql\n" + files[entry_file].strip() + "\n```")
        for extra_path in loaded_files:
            if extra_path != entry_file and extra_path in files:
                user_parts.append(f"Loaded file ({extra_path}):")
                user_parts.append("```sql\n" + files[extra_path].strip() + "\n```")
        if sql_mode == "ondemand":
            user_parts.append(_render_table_catalog(prepared["catalog"]))
        else:
            user_parts.append("Initial Table Data:")
            user_parts.append(_render_inline_tables(prepared["initialSnapshot"]))
        if prepared.get("params"):
            user_parts.append("Parameters: " + _json_compact(prepared["params"]))
    else:
        if sql_mode == "ondemand":
            user_parts.append("Plan and execute this SQLite query against the on-demand database:")
        elif world_mode == "stateful":
            user_parts.append("Execute this SQLite stateful DML/transaction:")
        else:
            user_parts.append("Execute this SQLite query:")

        user_parts.append("Schema (DDL):")
        user_parts.append("```sql\n" + prepared["schema"].strip() + "\n```")

        if sql_mode == "ondemand":
            user_parts.append(_render_table_catalog(prepared["catalog"]))
        else:
            user_parts.append("Initial Table Data:")
            user_parts.append(_render_inline_tables(prepared["initialSnapshot"]))

        user_parts.append("SQL:")
        user_parts.append("```sql\n" + prepared["query"].strip() + "\n```")
        if prepared.get("params"):
            user_parts.append("Parameters: " + _json_compact(prepared["params"]))

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    tools: list[dict[str, Any]] = []
    if sql_mode == "ondemand":
        tools.extend(_sql_tool_declaration(op) for op in SQL_ONDEMAND_TOOLS)
    if multifile:
        tools.extend(_sql_code_tool_declarations(prepared))
    if tools:
        messages.append({"role": "tool_declare", "content": _json_compact(tools)})
    messages.append({"role": "user", "content": "\n".join(user_parts)})
    return messages


# ---------------------------------------------------------------------------
# Task Normalization & Preparation
# ---------------------------------------------------------------------------

def _normalize_initial_tables(raw: Any) -> dict[str, dict[str, Any]] | None:
    if raw is None:
        return None
    _demand(isinstance(raw, dict), "initialTables must be a dict")
    out: dict[str, dict[str, Any]] = {}
    for tbl, spec in raw.items():
        _demand(isinstance(tbl, str) and len(tbl) > 0, "Table name must be non-empty string")
        _demand(isinstance(spec, dict), f"Table spec for {tbl} must be a dict")
        cols = spec.get("columns")
        rows = spec.get("rows", [])
        _demand(
            isinstance(cols, list) and len(cols) > 0 and all(isinstance(c, str) and c for c in cols),
            f"Table {tbl} requires non-empty column list",
        )
        _demand(isinstance(rows, list), f"Table {tbl} rows must be a list")
        norm_rows: list[list[Any]] = []
        for row in rows:
            _demand(isinstance(row, list) and len(row) == len(cols), f"Table {tbl} row arity mismatch")
            norm_rows.append([_canonicalize_sql_value(v) for v in row])
        out[tbl] = {"columns": list(cols), "rows": norm_rows}
    return out


def normalize_sql_task(input_task: dict[str, Any]) -> dict[str, Any]:
    _demand(isinstance(input_task, dict), "Task must be a dict")
    task_id = input_task.get("id")
    family = input_task.get("family")
    _demand(isinstance(task_id, str) and 0 < len(task_id) <= 256, "Task id required")
    _demand(isinstance(family, str) and len(family) > 0, "Source family required")

    language = input_task.get("language", "sql")
    _demand(language == "sql", "Language must be sql")

    sql_mode = input_task.get("sqlMode", "inline")
    _demand(sql_mode in ("inline", "ondemand"), "sqlMode must be inline or ondemand")

    world_mode = input_task.get("worldMode", "readonly")
    _demand(world_mode in ("readonly", "stateful"), "worldMode must be readonly or stateful")
    if sql_mode == "ondemand":
        _demand(world_mode == "readonly", "ondemand SQL mode requires worldMode='readonly'")

    schema = input_task.get("schema")
    query = input_task.get("query")
    _demand(isinstance(schema, str) and 0 < len(schema.strip()) <= 262144, "Bounded SQL schema DDL required")
    _demand(isinstance(query, str) and 0 < len(query.strip()) <= 262144, "Bounded SQL query required")
    _demand(not _NONDETERMINISTIC_SQL_RE.search(query), "Nondeterministic SQL function not allowed")

    initial_tables = _normalize_initial_tables(input_task.get("initialTables"))
    seed_sql = input_task.get("seedSql")
    if seed_sql is not None:
        _demand(isinstance(seed_sql, str) and len(seed_sql) <= 262144, "Bounded seedSql required")

    params_raw = input_task.get("params") or []
    _demand(isinstance(params_raw, list) and len(params_raw) <= 64, "SQL params must be a bounded list")
    params = [_canonicalize_sql_value(v) for v in params_raw]

    ordered = input_task.get("ordered")
    if ordered is None:
        ordered = has_top_level_order_by(query)
    else:
        _demand(isinstance(ordered, bool), "ordered must be a boolean")

    teacher_tool_batches = input_task.get("teacherToolBatches")
    if teacher_tool_batches is not None:
        _demand(isinstance(teacher_tool_batches, list), "teacherToolBatches must be a list")

    max_turns = input_task.get("maxTurns", 32 if sql_mode == "ondemand" else 8)
    _demand(
        isinstance(max_turns, int) and not isinstance(max_turns, bool) and 0 < max_turns <= 256,
        "Invalid maxTurns",
    )

    multifile = _is_sql_multifile_task(input_task)
    norm_files: dict[str, str] | None = None
    norm_entry_file: str | None = None
    norm_initial_loaded: list[str] | None = None
    if multifile:
        entry_file_raw = input_task.get("entryFile")
        _demand(isinstance(entry_file_raw, str) and len(entry_file_raw) > 0, "entryFile required for multi-file SQL task")
        norm_files, norm_entry_file, norm_initial_loaded = _normalize_sql_codebase_files(
            input_task["files"],
            entry_file_raw,
            input_task.get("initialLoadedFiles"),
        )

    source_hash = normalized_sql_source_hash(schema, query)
    canonical_task: dict[str, Any] = {
        **copy.deepcopy(input_task),
        "id": task_id,
        "family": family,
        "language": "sql",
        "sqlMode": sql_mode,
        "worldMode": world_mode,
        "schema": schema,
        "query": query,
        "ordered": ordered,
        "maxTurns": max_turns,
    }
    if initial_tables is not None:
        canonical_task["initialTables"] = initial_tables
    if seed_sql is not None:
        canonical_task["seedSql"] = seed_sql
    if params:
        canonical_task["params"] = params
    if teacher_tool_batches is not None:
        canonical_task["teacherToolBatches"] = copy.deepcopy(teacher_tool_batches)
    if multifile:
        assert norm_files is not None and norm_entry_file is not None and norm_initial_loaded is not None
        canonical_task["files"] = norm_files
        canonical_task["entryFile"] = norm_entry_file
        if "initialLoadedFiles" in input_task or norm_initial_loaded != [norm_entry_file]:
            canonical_task["initialLoadedFiles"] = norm_initial_loaded

    out_norm: dict[str, Any] = {
        "id": task_id,
        "family": family,
        "language": "sql",
        "sqlMode": sql_mode,
        "worldMode": world_mode,
        "schema": schema,
        "query": query,
        "initialTables": initial_tables,
        "seedSql": seed_sql,
        "params": params,
        "ordered": ordered,
        "teacherToolBatches": copy.deepcopy(teacher_tool_batches) if teacher_tool_batches is not None else None,
        "maxTurns": max_turns,
        "sourceHash": source_hash,
        "task": canonical_task,
    }
    if multifile:
        out_norm["files"] = norm_files
        out_norm["entryFile"] = norm_entry_file
        out_norm["initialLoadedFiles"] = norm_initial_loaded
    return out_norm


def _describe_query_features(query: str) -> list[str]:
    cleaned = _strip_sql_comments_and_strings(query).upper()
    tags: list[str] = []
    if re.search(r"\bWITH\s+RECURSIVE\b", cleaned):
        tags.append("recursive-cte")
    elif re.search(r"\bWITH\b", cleaned):
        tags.append("cte")
    if re.search(r"\bOVER\s*\(", cleaned):
        tags.append("window")
    if re.search(r"\bLEFT\s+(?:OUTER\s+)?JOIN\b", cleaned):
        tags.append("left-join")
    elif re.search(r"\bJOIN\b", cleaned):
        tags.append("join")
    if re.search(r"\bGROUP\s+BY\b", cleaned):
        tags.append("group-by")
    if re.search(r"\bHAVING\b", cleaned):
        tags.append("having")
    if re.search(r"\bNOT\s+IN\b|\bIS\s+NULL\b|\bCOALESCE\b|\bNULLIF\b", cleaned):
        tags.append("null-3vl")
    if re.search(r"\b(?:UNION|INTERSECT|EXCEPT)\b", cleaned):
        tags.append("set-op")
    if re.search(r"\bORDER\s+BY\b", cleaned):
        tags.append("order-by")
    if re.search(r"\bLIMIT\b", cleaned):
        tags.append("limit")
    return tags


def _execute_sql_workload(normalized: dict[str, Any]) -> dict[str, Any]:
    conn = _open_memory_db(normalized["schema"], normalized["initialTables"], normalized["seedSql"])
    try:
        initial_snap = _snapshot_tables(conn)
        catalog = _build_table_catalog(conn)
        stmts = split_sql_statements(normalized["query"])
        _demand(len(stmts) > 0, "SQL query contains no executable statements")
        params = [_decode_sql_input_value(v) for v in normalized["params"]]
        world_mode = normalized["worldMode"]

        eqp_all: list[str] = []
        exec_steps: list[str] = []
        last_cols: list[str] = []
        last_rows: list[list[Any]] = []
        error_info: dict[str, str] | None = None

        for idx, stmt in enumerate(stmts):
            verb = _stmt_verb(stmt)
            stmt_params = params if (len(stmts) == 1 and params) else []
            eqp_lines = _format_eqp(conn, stmt, stmt_params)
            if eqp_lines:
                eqp_all.extend(eqp_lines)

            try:
                cur = conn.execute(stmt, stmt_params)
                if cur.description is not None:
                    last_cols = [str(d[0]) for d in cur.description]
                    raw_rows = cur.fetchall()
                    last_rows = [[_canonicalize_sql_value(v) for v in r] for r in raw_rows]
                    exec_steps.append(
                        f"S{idx + 1} {verb}: returned {len(last_rows)} row(s) with columns {last_cols}"
                    )
                else:
                    if verb in ("BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "RELEASE"):
                        exec_steps.append(f"S{idx + 1} {stmt.strip().splitlines()[0][:64]}")
                    else:
                        exec_steps.append(f"S{idx + 1} {verb}: affected {cur.rowcount} row(s)")
            except sqlite3.Error as exc:
                error_info = {"name": type(exc).__name__, "message": str(exc)}
                exec_steps.append(f"S{idx + 1} {verb}: ERROR {error_info['name']}: {error_info['message']}")
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                    exec_steps.append("TX: uncommitted transaction rolled back")
                break

        final_snap = _snapshot_tables(conn)
        mutated_tables = _compute_mutated_tables(initial_snap, final_snap)

        if error_info is not None:
            err_val: dict[str, Any] = dict(error_info)
            if world_mode == "stateful":
                err_val["mutatedTables"] = mutated_tables
            outcome: dict[str, Any] = {"kind": "throw", "value": err_val}
        else:
            ret_val: dict[str, Any] = {"columns": last_cols, "rows": last_rows}
            if world_mode == "stateful":
                ret_val["mutatedTables"] = mutated_tables
            outcome = {"kind": "return", "value": ret_val}

        return {
            "initialSnapshot": initial_snap,
            "finalSnapshot": final_snap,
            "mutatedTables": mutated_tables,
            "catalog": catalog,
            "eqpLines": eqp_all,
            "execSteps": exec_steps,
            "outcome": outcome,
        }
    finally:
        conn.close()


def _resolve_dynamic_arg(spec: Any, observed_by_table: dict[str, dict[str, Any]]) -> Any:
    """Resolve dynamic join-key references strictly from prior tool observations."""
    if isinstance(spec, dict):
        if "$from_prev_values" in spec:
            ref = spec["$from_prev_values"]
            tbl = ref["table"]
            col = ref["column"]
            where = ref.get("where") or {}
            obs = observed_by_table.get(tbl)
            _demand(obs is not None, f"Dynamic batch reference to unobserved table {tbl}")
            cols = obs["columns"]
            _demand(col in cols, f"Column {col} missing in observed table {tbl}")
            cidx = cols.index(col)
            where_checks: list[tuple[int, Any]] = []
            for wcol, wval in where.items():
                _demand(wcol in cols, f"Filter column {wcol} missing in observed table {tbl}")
                where_checks.append((cols.index(wcol), wval))
            seen: list[Any] = []
            for row in obs["rows"]:
                if any(row[wi] != wv for wi, wv in where_checks):
                    continue
                val = row[cidx]
                if val is not None and val not in seen:
                    seen.append(val)
            return seen
        return {k: _resolve_dynamic_arg(v, observed_by_table) for k, v in spec.items()}
    if isinstance(spec, list):
        return [_resolve_dynamic_arg(x, observed_by_table) for x in spec]
    return spec


def _auto_ondemand_batches(catalog: list[dict[str, Any]], query: str) -> list[list[dict[str, Any]]]:
    """Fallback planner when teacherToolBatches is not explicitly supplied."""
    cleaned = _strip_sql_comments_and_strings(query).lower()
    referenced = [entry for entry in catalog if re.search(rf"\b{re.escape(entry['table'].lower())}\b", cleaned)]
    if not referenced:
        referenced = catalog[:2]
    batch1: list[dict[str, Any]] = []
    for entry in referenced:
        tbl = entry["table"]
        row_count = entry["rowCount"]
        if row_count <= _MAX_SCAN_LIMIT:
            batch1.append({"operation": DB_SCAN_TABLE_OPERATION, "arguments": [tbl, 0, max(1, row_count)]})
        else:
            batch1.append({"operation": DB_TABLE_STATS_OPERATION, "arguments": [tbl]})
    batches: list[list[dict[str, Any]]] = [batch1]
    # If any referenced table exceeded _MAX_SCAN_LIMIT, add paginated scan pages in turn 2
    batch2: list[dict[str, Any]] = []
    for entry in referenced:
        if entry["rowCount"] > _MAX_SCAN_LIMIT:
            tbl = entry["table"]
            offset = 0
            while offset < entry["rowCount"]:
                batch2.append({"operation": DB_SCAN_TABLE_OPERATION, "arguments": [tbl, offset, _MAX_SCAN_LIMIT]})
                offset += _MAX_SCAN_LIMIT
    if batch2:
        batches.append(batch2)
    return batches


def _build_inline_trace(prepared: dict[str, Any]) -> list[str]:
    eqp_summary = _compact_eqp_summary(prepared["eqpLines"])
    lines = [f"PLAN: {eqp_summary}"]
    tags = _describe_query_features(prepared["query"])
    if tags:
        lines.append(f"EXEC: operators=[{', '.join(tags)}]")
    for step in prepared["execSteps"]:
        lines.append(f"EXEC: {step}")
    outcome = prepared["outcome"]
    if prepared["worldMode"] == "stateful":
        mutated = prepared["mutatedTables"]
        if mutated:
            mut_desc = ", ".join(
                f"{t}({len(v['rows'])} rows)" if "rows" in v else f"{t}(dropped)"
                for t, v in sorted(mutated.items())
            )
            lines.append(f"EXEC: mutatedTables=[{mut_desc}]")
        else:
            lines.append("EXEC: mutatedTables=[] (no committed mutations)")
    if outcome["kind"] == "return":
        val = outcome["value"]
        sample_rows = val["rows"][:4]
        suffix = f" ... (+{len(val['rows']) - 4} more)" if len(val["rows"]) > 4 else ""
        lines.append(f"EXEC: result={len(val['rows'])} rows {val['columns']}: {_json_compact(sample_rows)}{suffix}")
    else:
        val = outcome["value"]
        lines.append(f"EXEC: throw {val['name']}: {val['message']}")
    return lines


def _build_ondemand_teacher_turns(prepared: dict[str, Any]) -> list[dict[str, Any]]:
    """Simulate teacher batched db.* tool turns strictly causally against live in-memory SQLite."""
    conn = _open_memory_db(prepared["schema"], prepared["initialTables"], prepared["seedSql"])
    try:
        raw_batches = (
            prepared["teacherToolBatches"]
            if prepared.get("teacherToolBatches")
            else _auto_ondemand_batches(prepared["catalog"], prepared["query"])
        )
        eqp_summary = _compact_eqp_summary(prepared["eqpLines"])
        observed_by_table: dict[str, dict[str, Any]] = {}
        turns: list[dict[str, Any]] = []
        call_seq = 0

        for turn_idx, batch_spec in enumerate(raw_batches):
            _demand(isinstance(batch_spec, list) and len(batch_spec) > 0, "Each teacher tool batch must be non-empty")
            # Snapshot strictly prior observations BEFORE executing this turn's calls!
            prev_summary = ", ".join(
                f"{t}:{len(d['rows'])} rows" for t, d in sorted(observed_by_table.items())
            )
            resolved_calls: list[dict[str, Any]] = []
            observations: list[dict[str, Any]] = []
            desc_parts: list[str] = []

            for call_spec in batch_spec:
                op = call_spec["operation"]
                args = _resolve_dynamic_arg(call_spec["arguments"], observed_by_table)
                call_seq += 1
                call_id = f"call_{call_seq}"
                if op == CODE_LOAD_OPERATION:
                    _demand(_is_sql_multifile_task(prepared), "code.load requires multi-file SQL task")
                    status = "fulfilled"
                    value = _serve_sql_code_load(prepared["files"], args, language="sql")
                elif op == CODE_LIST_OPERATION:
                    _demand(_is_sql_multifile_task(prepared), "code.list requires multi-file SQL task")
                    status = "fulfilled"
                    value = _serve_sql_code_list(prepared["files"], args)
                elif op == CODE_SEARCH_OPERATION:
                    _demand(_is_sql_multifile_task(prepared), "code.search requires multi-file SQL task")
                    status = "fulfilled"
                    value = _serve_sql_code_search(prepared["files"], args)
                else:
                    status, value, rows_scanned = execute_db_tool(conn, op, args)
                _demand(status == "fulfilled", f"Teacher SQL tool {op}({args!r}) failed: {value!r}")
                resolved_calls.append({
                    "id": call_id,
                    "operation": op,
                    "arguments": args,
                })
                observations.append({
                    "role": "tool",
                    "name": op,
                    "tool_call_id": call_id,
                    "content": _json_compact({"status": status, "value": value}),
                })
                if op in (DB_INDEX_LOOKUP_OPERATION, DB_SCAN_TABLE_OPERATION) and isinstance(value, dict):
                    tbl = value["table"]
                    if tbl not in observed_by_table:
                        observed_by_table[tbl] = {"columns": value["columns"], "rows": list(value["rows"])}
                    else:
                        observed_by_table[tbl]["rows"].extend(value["rows"])
                desc_parts.append(f"{op}({_json_compact(args)})")

            # Strictly causal thinking: Turn 0 uses ONLY DDL/catalog/query/EQP; later turns cite only prior observations!
            if turn_idx == 0:
                trace_lines = [
                    f"PLAN: {eqp_summary}",
                    f"EXEC: Batch {len(resolved_calls)} independent read(s) from catalog/indexes: {'; '.join(desc_parts)}",
                ]
            else:
                trace_lines = [
                    f"EXEC: Prior observations loaded ({prev_summary}); batch {len(resolved_calls)} follow-up lookup(s): {'; '.join(desc_parts)}",
                ]

            turns.append({
                "trace": trace_lines,
                "calls": resolved_calls,
                "observations": observations,
            })

        # Final synthesis turn (strictly after all observations)
        obs_summary = ", ".join(f"{t}:{len(d['rows'])} rows" for t, d in sorted(observed_by_table.items()))
        tags = _describe_query_features(prepared["query"])
        outcome = prepared["outcome"]
        final_trace = [
            f"EXEC: Observed data [{obs_summary}]; evaluate operators [{', '.join(tags) or 'project/filter'}].",
        ]
        if outcome["kind"] == "return":
            val = outcome["value"]
            sample_rows = val["rows"][:4]
            suffix = f" ... (+{len(val['rows']) - 4} more)" if len(val["rows"]) > 4 else ""
            final_trace.append(
                f"EXEC: Final result {len(val['rows'])} row(s) {val['columns']}: {_json_compact(sample_rows)}{suffix}"
            )
        else:
            val = outcome["value"]
            final_trace.append(f"EXEC: Final error {val['name']}: {val['message']}")

        turns.append({
            "trace": final_trace,
            "calls": None,
            "observations": [],
        })
        return turns
    finally:
        conn.close()


def prepare_sql_task(input_task: dict[str, Any], *, trace_format: str = "compact") -> dict[str, Any]:
    """Normalize, execute on live deterministic in-memory SQLite, and prepare a SQL task."""
    fmt = _validate_trace_format(trace_format)
    normalized = normalize_sql_task(input_task)
    exec_res = _execute_sql_workload(normalized)
    prepared: dict[str, Any] = {
        **normalized,
        **exec_res,
        "fixture": {"calls": []},
    }
    if prepared["sqlMode"] == "ondemand" or (_is_sql_multifile_task(prepared) and prepared.get("teacherToolBatches")):
        prepared["teacherTurns"] = _build_ondemand_teacher_turns(prepared)
    else:
        prepared["teacherTurns"] = [{"trace": _build_inline_trace(prepared), "calls": None, "observations": []}]
    # Validate message generation eagerly
    readable_messages_from_sql(prepared, trace_format=fmt)
    return prepared


# ---------------------------------------------------------------------------
# Message Formatting & Action Parsing
# ---------------------------------------------------------------------------

def _assistant_completion_message(action: dict[str, Any], trace: list[str], channel: str) -> dict[str, Any]:
    action_block = "```json\n" + _json_compact(action) + "\n```"
    if channel == "thinking":
        if not trace:
            return {"role": "assistant", "content": action_block}
        return {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "\n".join(trace)},
                {"type": "text", "text": action_block},
            ],
        }
    prefix = ("\n".join(trace) + "\n") if trace else ""
    return {"role": "assistant", "content": prefix + action_block}


def _assistant_batched_tool_message(
    calls: list[dict[str, Any]],
    trace: list[str],
    channel: str,
) -> dict[str, Any]:
    tool_calls = [
        {
            "type": "function",
            "id": c["id"],
            "function": {
                "name": c["operation"],
                "arguments": _json_compact({"arguments": c["arguments"]}),
            },
        }
        for c in calls
    ]
    if channel == "thinking":
        if not trace:
            return {"role": "assistant", "content": "", "tool_calls": tool_calls}
        return {
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": "\n".join(trace)}],
            "tool_calls": tool_calls,
        }
    return {"role": "assistant", "content": "\n".join(trace), "tool_calls": tool_calls}


def readable_messages_from_sql(
    prepared: dict[str, Any],
    *,
    trace_format: str = "compact",
    reasoning_channel: str = "thinking",
) -> list[dict[str, Any]]:
    """Build causal readable conversation messages from a prepared SQL task."""
    fmt = _validate_trace_format(trace_format)
    channel = _validate_reasoning_channel(reasoning_channel)
    messages = initial_sql_messages(prepared)
    turns = prepared.get("teacherTurns") or []
    include_trace = fmt != "actions-only"

    for turn in turns:
        trace_lines = turn["trace"] if include_trace else []
        if turn["calls"]:
            messages.append(_assistant_batched_tool_message(turn["calls"], trace_lines, channel))
            messages.extend(copy.deepcopy(turn["observations"]))
        else:
            completion_action = {
                "type": "complete",
                "kind": prepared["outcome"]["kind"],
                "value": prepared["outcome"]["value"],
            }
            messages.append(_assistant_completion_message(completion_action, trace_lines, channel))
    return messages


def _assistant_visible_text(message: Any) -> str:
    if isinstance(message, str):
        return message
    content = message.get("content", "") if isinstance(message, dict) else ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") in ("text", "output_text")
        )
    return ""


def _assistant_thinking_text(message: Any) -> str:
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if not isinstance(content, list):
        return ""
    return "\n".join(
        part.get("thinking", "")
        for part in content
        if isinstance(part, dict) and part.get("type") == "thinking"
    )


def _parse_single_tool_call(tc: Any) -> dict[str, Any]:
    _demand(isinstance(tc, dict), "Invalid tool call")
    fn = tc.get("function")
    _demand(isinstance(fn, dict) and isinstance(fn.get("name"), str) and len(fn["name"]) > 0, "Invalid tool call function")
    raw_args = fn.get("arguments")
    if isinstance(raw_args, str):
        trimmed = raw_args.strip()
        raw_args = json.loads(trimmed) if trimmed else {}
    if isinstance(raw_args, list):
        args = raw_args
    elif isinstance(raw_args, dict) and len(raw_args) == 1 and isinstance(raw_args.get("arguments"), list):
        args = raw_args["arguments"]
    elif isinstance(raw_args, dict) and len(raw_args) == 0:
        args = []
    else:
        raise TypeError("Invalid SQL tool call arguments")
    parsed: dict[str, Any] = {"type": "call", "operation": fn["name"], "arguments": args}
    tc_id = tc.get("id")
    if isinstance(tc_id, str) and len(tc_id) > 0:
        parsed["toolCallId"] = tc_id
    return parsed


def _validate_sql_action_object(action: Any) -> dict[str, Any]:
    _demand(isinstance(action, dict), "Expected a JSON action object")
    action_type = action.get("type")
    if action_type == "call":
        _demand(
            isinstance(action.get("operation"), str)
            and isinstance(action.get("arguments"), list)
            and set(action.keys()).issubset({"type", "operation", "arguments", "toolCallId"}),
            "Invalid SQL call action",
        )
        return action
    if action_type == "calls":
        raw_calls = action.get("calls")
        _demand(isinstance(raw_calls, list) and len(raw_calls) > 0, "Invalid batched SQL calls action")
        validated_calls: list[dict[str, Any]] = []
        for item in raw_calls:
            _demand(isinstance(item, dict), "Batched call item must be a dict")
            if "function" in item:
                validated_calls.append(_parse_single_tool_call(item))
            else:
                norm = {**item, "type": "call"}
                validated_calls.append(_validate_sql_action_object(norm))
        return {"type": "calls", "calls": validated_calls}
    if action_type == "complete" or (action_type is None and action.get("kind") in ("return", "throw")):
        keys = set(action.keys())
        allowed_sets = (
            {"type", "kind", "value"},
            {"type", "kind", "value", "arguments"},
            {"kind", "value"},
            {"kind", "value", "arguments"},
        )
        _demand(
            keys in allowed_sets
            and action.get("kind") in ("return", "throw"),
            "Invalid SQL completion action",
        )
        return {"type": "complete", "kind": action["kind"], "value": action["value"]}
    raise TypeError("Unknown SQL action type")


def parse_sql_action(input_val: Any) -> dict[str, Any]:
    """Parse native tool_calls (single or batched), fenced JSON action, or bare JSON action."""
    if isinstance(input_val, dict) and isinstance(input_val.get("tool_calls"), list) and len(input_val["tool_calls"]) > 0:
        tcs = input_val["tool_calls"]
        if len(tcs) == 1:
            return _parse_single_tool_call(tcs[0])
        return {"type": "calls", "calls": [_parse_single_tool_call(tc) for tc in tcs]}

    text = input_val if isinstance(input_val, str) else _assistant_visible_text(input_val)
    _demand(isinstance(text, str) and len(text) <= 1_048_576, "Invalid action text")
    trimmed = text.strip()
    fenced = list(_FENCE_RE.finditer(trimmed))
    action_fences: list[tuple[re.Match[str], dict[str, Any]]] = []
    for match in fenced:
        try:
            parsed = json.loads(match.group(1).strip())
            if isinstance(parsed, dict) and (
                isinstance(parsed.get("type"), str) or parsed.get("kind") in ("return", "throw")
            ):
                action_fences.append((match, parsed))
        except Exception:
            pass

    if action_fences:
        _demand(len(action_fences) == 1, "Expected exactly one action fence")
        match, parsed = action_fences[0]
        trailing = trimmed[match.end() :].strip()
        _demand(len(trailing) == 0 or bool(re.fullmatch(r"[.!?]+", trailing)), "Action fence must end the turn")
        return _validate_sql_action_object(parsed)

    if fenced:
        last = fenced[-1]
        trailing = trimmed[last.end() :].strip()
        _demand(len(trailing) == 0 or bool(re.fullmatch(r"[.!?]+", trailing)), "Action fence must end the turn")
        try:
            parsed = json.loads(last.group(1).strip())
        except Exception as exc:
            raise TypeError("Expected one JSON action") from exc
        return _validate_sql_action_object(parsed)

    action: Any = None
    try:
        action = json.loads(trimmed)
    except Exception:
        body = re.sub(r"[.!?]+$", "", trimmed).rstrip()
        if body.endswith("}"):
            pos = body.rfind("{")
            while pos >= 0:
                try:
                    cand = json.loads(body[pos:])
                    if isinstance(cand, dict) and (
                        isinstance(cand.get("type"), str) or cand.get("kind") in ("return", "throw")
                    ):
                        action = cand
                        break
                except Exception:
                    pass
                pos = body.rfind("{", 0, pos)
        if action is None:
            raise TypeError("Expected one JSON action")
    return _validate_sql_action_object(action)


# ---------------------------------------------------------------------------
# Live SQL Execution & Grading Session
# ---------------------------------------------------------------------------

def _mutated_tables_equal(actual: Any, expected: dict[str, dict[str, Any]]) -> bool:
    if not isinstance(actual, dict):
        return False
    if set(actual.keys()) != set(expected.keys()):
        return False
    for tbl, exp_tbl in expected.items():
        act_tbl = actual[tbl]
        if not isinstance(act_tbl, dict):
            return False
        if exp_tbl.get("dropped"):
            if not act_tbl.get("dropped"):
                return False
            continue
        if act_tbl.get("columns") != exp_tbl.get("columns"):
            return False
        if not _rows_equal(act_tbl.get("rows"), exp_tbl["rows"], ordered=True):
            return False
    return True


class SqlExecutionSession:
    """Live in-memory SQLite grading session supporting inline, stateful, and on-demand batched tool modes."""

    def __init__(self, prepared: dict[str, Any]) -> None:
        self._prepared = prepared
        self._sql_mode: str = prepared["sqlMode"]
        self._world_mode: str = prepared["worldMode"]
        self._ordered: bool = bool(prepared["ordered"])
        self._conn: sqlite3.Connection | None = (
            _open_memory_db(prepared["schema"], prepared["initialTables"], prepared["seedSql"])
            if self._sql_mode == "ondemand"
            else None
        )
        self.messages = initial_sql_messages(prepared)
        self._done = False
        self._completed = False
        self._success = False
        self._reason = "incomplete"
        self._failure_category: str | None = "incomplete"
        self._generated_tokens = 0
        self._turns = 0
        self._max_turns: int = int(prepared.get("maxTurns", 32))
        self._db_tool_calls = 0
        self._db_data_read_calls = 0
        self._batched_tool_turns = 0
        self._total_rows_scanned = 0
        self._tool_counts: dict[str, int] = {op: 0 for op in SQL_ONDEMAND_TOOLS}

    def _count(self, total: int) -> None:
        _demand(
            isinstance(total, int) and not isinstance(total, bool) and total >= self._generated_tokens,
            "Generated token count must be cumulative and monotonic",
        )
        self._generated_tokens = total

    def grade(self, total: int | None = None) -> dict[str, Any]:
        if total is not None:
            self._count(total)
        ok = self._done and self._success
        result: dict[str, Any] = {
            "success": ok,
            "reward": (1.0 / (1.0 + self._generated_tokens / 1000.0)) if ok else 0.0,
            "reason": self._reason,
            "failureCategory": self._failure_category,
            "generatedTokens": self._generated_tokens,
            "externalCalls": 0,
            "matchedExternalCalls": 0,
            "expectedExternalCalls": 0,
            "matched_external_calls": 0,
            "expected_external_calls": 0,
            "codeLoadCalls": self._db_tool_calls,
            "dbToolCalls": self._db_tool_calls,
            "batchedToolTurns": self._batched_tool_turns,
            "totalRowsScanned": self._total_rows_scanned,
            "dbToolBreakdown": dict(self._tool_counts),
            "complete": self._completed,
        }
        if self._world_mode == "stateful":
            result["finalWorld"] = self._prepared["finalSnapshot"]
            result["mutatedTables"] = self._prepared["mutatedTables"]
        return result

    def _reject(self, why: str, category: str | None = None) -> dict[str, Any]:
        self._done = True
        self._success = False
        self._reason = why
        self._failure_category = category if category is not None else why
        return {"messages": [], "done": self._done, "grade": self.grade()}

    def _grade_completion(self, action: dict[str, Any]) -> dict[str, Any]:
        self._completed = True
        self._done = True

        # In on-demand mode, verify the model actually read data from the DB (unless DB has 0 rows everywhere)
        if self._sql_mode == "ondemand":
            total_db_rows = sum(e["rowCount"] for e in self._prepared["catalog"])
            if total_db_rows > 0 and self._db_data_read_calls == 0:
                self._success = False
                self._reason = "missing-db-reads"
                self._failure_category = "missing-db-reads"
                return {"messages": [], "done": self._done, "grade": self.grade()}

        expected = self._prepared["outcome"]
        exp_kind = expected["kind"]
        exp_val = expected["value"]
        act_kind = action["kind"]
        act_val = action["value"]

        if act_kind != exp_kind:
            self._success = False
            self._reason = "outcome-mismatch"
            self._failure_category = "wrong-completion-kind"
            return {"messages": [], "done": self._done, "grade": self.grade()}

        if not isinstance(act_val, dict):
            self._success = False
            self._reason = "outcome-mismatch"
            self._failure_category = "invalid-completion"
            return {"messages": [], "done": self._done, "grade": self.grade()}

        if exp_kind == "throw":
            name_ok = act_val.get("name") == exp_val.get("name")
            msg_ok = act_val.get("message") == exp_val.get("message")
            mut_ok = (
                True
                if self._world_mode != "stateful"
                else _mutated_tables_equal(act_val.get("mutatedTables"), exp_val.get("mutatedTables", {}))
            )
            if name_ok and msg_ok and mut_ok:
                self._success = True
                self._reason = "verified-complete-execution"
                self._failure_category = None
            else:
                self._success = False
                self._reason = "outcome-mismatch" if not (name_ok and msg_ok) else "world-state-mismatch"
                self._failure_category = "wrong-exception" if not (name_ok and msg_ok) else "mutated-tables-mismatch"
            return {"messages": [], "done": self._done, "grade": self.grade()}

        # kind == "return"
        cols_ok = act_val.get("columns") == exp_val["columns"]
        rows_ok = _rows_equal(act_val.get("rows"), exp_val["rows"], ordered=self._ordered)
        mut_ok = (
            True
            if self._world_mode != "stateful"
            else _mutated_tables_equal(act_val.get("mutatedTables"), exp_val.get("mutatedTables", {}))
        )
        if cols_ok and rows_ok and mut_ok:
            self._success = True
            self._reason = "verified-complete-execution"
            self._failure_category = None
        else:
            self._success = False
            if not cols_ok:
                self._reason = "outcome-mismatch"
                self._failure_category = "wrong-columns"
            elif not rows_ok:
                self._reason = "outcome-mismatch"
                self._failure_category = "wrong-rows"
            else:
                self._reason = "world-state-mismatch"
                self._failure_category = "mutated-tables-mismatch"
        return {"messages": [], "done": self._done, "grade": self.grade()}

    def step(self, action_input: Any, total: int | None = None) -> dict[str, Any]:
        if total is not None:
            self._count(total)
        if self._done:
            return {"messages": [], "done": self._done, "grade": self.grade()}
        self._turns += 1
        if self._turns > self._max_turns:
            return self._reject("turn-limit")

        try:
            action = parse_sql_action(action_input)
        except Exception:
            return self._reject("invalid-action", "malformed-action")

        if action["type"] == "complete":
            return self._grade_completion(action)

        # Tool calls (single or batched parallel calls)
        multifile = _is_sql_multifile_task(self._prepared)
        if self._sql_mode != "ondemand" and not multifile:
            return self._reject("undeclared-tool-call", "incorrect-external-request")

        batch = action["calls"] if action["type"] == "calls" else [action]
        if len(batch) > 1:
            self._batched_tool_turns += 1

        observations: list[dict[str, Any]] = []
        for item in batch:
            op = item["operation"]
            args = item["arguments"]
            if multifile and op in (CODE_LOAD_OPERATION, CODE_LIST_OPERATION, CODE_SEARCH_OPERATION):
                if op == CODE_LOAD_OPERATION:
                    value = _serve_sql_code_load(self._prepared["files"], args, language="sql")
                elif op == CODE_LIST_OPERATION:
                    value = _serve_sql_code_list(self._prepared["files"], args)
                else:
                    value = _serve_sql_code_search(self._prepared["files"], args)
                status = "fulfilled"
                self._db_tool_calls += 1
                tool_call_id = item.get("toolCallId") or f"call_{self._db_tool_calls}"
                observations.append({
                    "role": "tool",
                    "name": op,
                    "tool_call_id": tool_call_id,
                    "content": _json_compact({"status": status, "value": value}),
                })
                continue
            if self._sql_mode != "ondemand" or self._conn is None or op not in SQL_ONDEMAND_TOOLS:
                return self._reject("undeclared-tool-call", "incorrect-external-request")
            status, value, rows_scanned = execute_db_tool(self._conn, op, args)
            self._db_tool_calls += 1
            self._tool_counts[op] += 1
            self._total_rows_scanned += rows_scanned
            if op in (DB_INDEX_LOOKUP_OPERATION, DB_SCAN_TABLE_OPERATION) and status == "fulfilled":
                self._db_data_read_calls += 1
            tool_call_id = item.get("toolCallId") or f"call_{self._db_tool_calls}"
            observations.append({
                "role": "tool",
                "name": op,
                "tool_call_id": tool_call_id,
                "content": _json_compact({"status": status, "value": value}),
            })
        return {"messages": observations, "done": False}

    def close(self) -> None:
        self._done = True
        if self._conn is not None:
            self._conn.close()
            self._conn = None


def create_sql_session(prepared: dict[str, Any]) -> SqlExecutionSession:
    return SqlExecutionSession(prepared)


# ---------------------------------------------------------------------------
# Audit & Export
# ---------------------------------------------------------------------------

def audit_sql_conversation(
    prepared: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    trace_format: str = "compact",
    reasoning_channel: str = "thinking",
) -> dict[str, Any]:
    """Replay SQL teacher conversation through a fresh live session and verify exact match."""
    fmt = _validate_trace_format(trace_format)
    channel = _validate_reasoning_channel(reasoning_channel)
    _demand(isinstance(messages, list), "Teacher conversation must be a list")
    initial = initial_sql_messages(prepared)
    _demand(messages[: len(initial)] == initial, "Teacher initial prompt differs from live prompt")
    expected_messages = readable_messages_from_sql(
        prepared,
        trace_format=fmt,
        reasoning_channel=channel,
    )
    _demand(messages == expected_messages, "Teacher narration or observations differ from canonical SQL trace")

    session = create_sql_session(prepared)
    index = len(initial)
    calls = 0
    narration_lines = 0
    assistant_bytes = 0
    observation_bytes = 0
    try:
        while index < len(messages):
            message = messages[index]
            index += 1
            _demand(
                message.get("role") == "assistant" and isinstance(message.get("content"), (str, list)),
                "Expected a teacher assistant message",
            )
            visible = _assistant_visible_text(message)
            thinking = _assistant_thinking_text(message)
            action = parse_sql_action(message)
            fence = visible.find("```")
            if isinstance(message.get("tool_calls"), list) and message["tool_calls"]:
                prose = visible.strip()
            else:
                prose = "" if fence < 0 else visible[:fence].strip()
            narration = "\n".join(part for part in (thinking.strip(), prose) if part)
            if narration:
                narration_lines += len(narration.split("\n"))
            assistant_bytes += len(visible.encode("utf-8")) + len(thinking.encode("utf-8"))
            if message.get("tool_calls"):
                assistant_bytes += len(_json_compact(message["tool_calls"]).encode("utf-8"))
            step_res = session.step(message, 0)
            _demand(not step_res["done"] or step_res["grade"]["success"], "Teacher replay failed complete SQL execution")
            if action["type"] == "call":
                calls += 1
            elif action["type"] == "calls":
                calls += len(action["calls"])
            for obs in step_res["messages"]:
                _demand(index < len(messages) and messages[index] == obs, "Teacher tool observation differs from live SQLite")
                index += 1
                observation_bytes += len(obs["content"].encode("utf-8"))
            _demand(not step_res["done"] or index == len(messages), "Teacher conversation continues after completion")
        final_grade = session.grade()
        _demand(final_grade["success"], "Teacher SQL conversation never completed")
        if fmt == "actions-only":
            _demand(narration_lines == 0, "Removed teacher narration remains in actions-only format")
        return {
            "replayVerified": True,
            "canonicalCausalNarration": True,
            "observationsMatched": True,
            "traceFormat": fmt,
            "reasoningChannel": channel,
            "messages": len(messages),
            "calls": calls,
            "dbToolCalls": final_grade["dbToolCalls"],
            "batchedToolTurns": final_grade["batchedToolTurns"],
            "totalRowsScanned": final_grade["totalRowsScanned"],
            "narrationLines": narration_lines,
            "assistantBytes": assistant_bytes,
            "observationBytes": observation_bytes,
        }
    finally:
        session.close()


def export_sql_example(
    task: dict[str, Any],
    *,
    trace_format: str = "compact",
    reasoning_channel: str = "thinking",
) -> dict[str, Any]:
    """Execute SQL task on live deterministic SQLite, generate causal conversation, and verify via replay audit."""
    fmt = _validate_trace_format(trace_format)
    channel = _validate_reasoning_channel(reasoning_channel)
    prepared = prepare_sql_task(task, trace_format=fmt)
    messages = readable_messages_from_sql(prepared, trace_format=fmt, reasoning_channel=channel)
    trace_audit = audit_sql_conversation(prepared, messages, trace_format=fmt, reasoning_channel=channel)
    meta: dict[str, Any] = dict(task.get("metadata") or {})
    if task.get("features") is not None:
        meta["features"] = list(task["features"])
    if task.get("tier") is not None:
        meta["tier"] = task["tier"]
    meta.update({
        "language": "sql",
        "sqlMode": prepared["sqlMode"],
        "worldMode": prepared["worldMode"],
        "ordered": prepared["ordered"],
        "sourceVerified": True,
        "teacher": "native-sqlite-reference",
        "sqliteVersion": sqlite3.sqlite_version,
        "traceFormat": fmt,
        "reasoningChannel": channel,
        "traceAudit": trace_audit,
        "traceRenderer": "sqlite-eqp-semantic-compact",
        "externalObservationsTrainable": False,
        "runtimeIdentifiersInTargets": False,
        "externalCalls": 0,
        "dbToolCalls": trace_audit["dbToolCalls"],
        "batchedToolTurns": trace_audit["batchedToolTurns"],
        "totalRowsScanned": trace_audit["totalRowsScanned"],
        "profile": "sql-query-plan-execution",
        "optimizerSteps": 0,
    })
    return {
        "schema": TINKER_SQL_EXECUTION_SCHEMA,
        "id": prepared["id"],
        "family": prepared["family"],
        "language": "sql",
        "sourceHash": prepared["sourceHash"],
        "task": prepared["task"],
        "messages": messages,
        "metadata": meta,
    }


def audit_sql_supervision(
    tasks: list[dict[str, Any]],
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit a batch of SQL tasks across trace formats and verify replay + causal pair divergence."""
    opts = options or {}
    formats = opts.get("formats") or ["compact", "actions-only"]
    channel = opts.get("reasoningChannel") or "thinking"
    rows: list[dict[str, Any]] = []
    all_replayed = True
    by_pair_key: dict[str, list[dict[str, Any]]] = {}

    for raw in tasks:
        task = raw.get("task") if isinstance(raw.get("task"), dict) else raw
        for fmt in formats:
            exported = export_sql_example(task, trace_format=fmt, reasoning_channel=channel)
            ta = exported["metadata"]["traceAudit"]
            ok = bool(ta.get("replayVerified"))
            all_replayed = all_replayed and ok
            rows.append({
                "id": exported["id"],
                "family": exported["family"],
                "format": fmt,
                "replayVerified": ok,
                "dbToolCalls": ta["dbToolCalls"],
                "batchedToolTurns": ta["batchedToolTurns"],
            })
        meta = task.get("metadata") or {}
        pair_id = meta.get("pairId") or meta.get("counterfactualPair")
        if isinstance(pair_id, str) and pair_id:
            prepared = prepare_sql_task(task, trace_format="actions-only")
            by_pair_key.setdefault(pair_id, []).append({
                "id": prepared["id"],
                "outcome": prepared["outcome"],
                "eqp": prepared["eqpLines"],
                "ordered": prepared["ordered"],
            })

    causal_pairs: list[dict[str, Any]] = []
    for pair_id, members in sorted(by_pair_key.items()):
        if len(members) >= 2:
            outcomes = {_json_compact(m["outcome"]) for m in members}
            eqps = {_json_compact(m["eqp"]) for m in members}
            diverged = len(outcomes) > 1 or len(eqps) > 1
            causal_pairs.append({
                "pairId": pair_id,
                "members": [m["id"] for m in members],
                "outcomeDiverged": len(outcomes) > 1,
                "planDiverged": len(eqps) > 1,
                "diverged": diverged,
            })

    pairs_ok = all(p["diverged"] for p in causal_pairs)
    return {
        "valid": bool(all_replayed and pairs_ok),
        "success": bool(all_replayed and pairs_ok),
        "allReplayed": all_replayed,
        "inputTasks": len(tasks),
        "sampleTasks": len(tasks),
        "rows": rows,
        "causalPairs": causal_pairs,
        "causalDivergencesChecked": len(causal_pairs),
    }
