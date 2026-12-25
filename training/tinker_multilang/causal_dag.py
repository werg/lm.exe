"""Causal-DAG / Commutative-Effect Grader for lm.exe host effect traces.

Builds a causal partial-order DAG over recorded host effects (`fs.*`, `http.*`,
`env.*`, `kv.*`, `db.*`, `proc.exec`, `net.*`, `time.*`, `rand.*`, `code.*`) and
verifies whether an actual execution trace is a valid linear extension (topological
ordering) of the expected causal DAG with exact semantic argument matching.

Key semantics:
  - Commutative / unordered: independent reads (`fs.readText`, `fs.readBytes`,
    `env.get`, `code.load`, `db.query`, GET/HEAD/OPTIONS `http.request`) AND
    independent writes on disjoint resources (e.g. `fs.writeText("a.txt")` vs
    `fs.writeText("b.txt")`, `db.exec` on disjoint tables, `http.post` to disjoint
    endpoints, `net.*` on disjoint connections).
  - Strict causal edges: same-resource RAW / WAR / WAW (`fs.writeText(p) -> fs.readText(p)`,
    `fs.writeText(p) -> fs.unlink(p)`, `db.exec(t) -> db.query(t)`, `fs.writeText(dir/f) -> fs.readdir(dir)`,
    `net.connect -> net.write -> net.read -> net.close`, `time.sleep -> time.now`,
    `rand.bytes` stream order, `proc.exec` barriers unless explicitly marked pure).
  - Semantic argument matching: flat semantic equality, semantic JSON HTTP bodies,
    case-insensitive / transport-default HTTP headers, normalized POSIX paths,
    and whitespace-normalized SQL — never brittle pointer-aliasing `$ref` ceremony.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import math
import posixpath
import re
from typing import Any, Iterable
from urllib.parse import urlsplit


_OP_ALIASES: dict[str, str] = {
    "fs_read_text": "fs.readText",
    "fs_read_bytes": "fs.readBytes",
    "fs_write_text": "fs.writeText",
    "fs_write_bytes": "fs.writeBytes",
    "fs_append_text": "fs.appendText",
    "fs_exists": "fs.exists",
    "fs_is_file": "fs.isFile",
    "fs_is_dir": "fs.isDir",
    "fs_stat": "fs.stat",
    "fs_listdir": "fs.readdir",
    "fs.listdir": "fs.readdir",
    "fs_readdir": "fs.readdir",
    "fs_mkdir": "fs.mkdir",
    "fs_unlink": "fs.unlink",
    "fs.remove": "fs.unlink",
    "fs_remove": "fs.unlink",
    "fs_rename": "fs.rename",
    "fs_copy_file": "fs.copyFile",
    "env_get": "env.get",
    "env_has": "env.has",
    "env_keys": "env.keys",
    "kv_get": "kv.get",
    "kv_set": "kv.set",
    "kv_del": "kv.delete",
    "kv_delete": "kv.delete",
    "kv_has": "kv.has",
    "kv_keys": "kv.keys",
    "http_request": "http.request",
    "http_get": "http.get",
    "db_query": "db.query",
    "sqlite3.query": "db.query",
    "db_exec": "db.exec",
    "proc_exec": "proc.exec",
    "shell.exec": "proc.exec",
    "net_connect": "net.connect",
    "net_write": "net.write",
    "net_read": "net.read",
    "net_close": "net.close",
    "time_now": "time.now",
    "time_sleep": "time.sleep",
    "rand_bytes": "rand.bytes",
    "code_load": "code.load",
    "code_list": "code.list",
    "coro_spawn": "coro.spawn",
    "coro_resume": "coro.resume",
    "coro_yield": "coro.yield",
    "coro_fork": "coro.fork",
    "coro_close": "coro.close",
    "code_search": "code.search",
}

_READ_ONLY_HTTP_METHODS: frozenset[str] = frozenset({"GET", "HEAD", "OPTIONS"})
_DEFAULT_TRANSPORT_CONTENT_TYPES: frozenset[str] = frozenset(
    {"application/x-www-form-urlencoded", "text/plain"}
)
_SQL_KEYWORDS_NOT_TABLES: frozenset[str] = frozenset(
    {
        "select",
        "where",
        "set",
        "values",
        "inner",
        "left",
        "right",
        "full",
        "outer",
        "cross",
        "natural",
        "join",
        "on",
        "using",
        "group",
        "order",
        "limit",
        "having",
        "union",
        "except",
        "intersect",
        "as",
        "if",
        "not",
        "exists",
        "temp",
        "temporary",
        "table",
        "only",
        "lateral",
    }
)


def canonicalize_effect_op(op: Any) -> str:
    if not isinstance(op, str):
        return str(op)
    return _OP_ALIASES.get(op, op)


def _extract_op_args(effect: dict[str, Any]) -> tuple[str, list[Any]]:
    raw_op = effect.get("operation") if "operation" in effect else effect.get("op")
    op = canonicalize_effect_op(raw_op)
    if "arguments" in effect:
        raw_args = effect["arguments"]
    elif "args" in effect:
        raw_args = effect["args"]
    else:
        raw_args = []
    if isinstance(raw_args, list):
        args = raw_args
    elif isinstance(raw_args, tuple):
        args = list(raw_args)
    elif raw_args is None:
        args = []
    else:
        args = [raw_args]
    return (op, args)


def _norm_path(raw: Any) -> str:
    if not isinstance(raw, str) or not raw:
        return str(raw)
    cleaned = raw.replace("\\", "/")
    norm = posixpath.normpath(cleaned)
    if len(norm) > 1 and norm.endswith("/"):
        norm = norm[:-1]
    if norm.startswith("./"):
        norm = norm[2:]
    return norm or "."


def _parent_dir(norm_path: str) -> str:
    if norm_path in ("/", "."):
        return norm_path
    parent = posixpath.dirname(norm_path)
    return parent if parent else "."


def _extract_fs_path(args: list[Any], *, index: int = 0, key: str = "path") -> str | None:
    if len(args) > index and isinstance(args[index], str):
        return _norm_path(args[index])
    if len(args) == 1 and isinstance(args[0], dict) and isinstance(args[0].get(key), str):
        return _norm_path(args[0][key])
    return None


def _normalize_http_request(op: str, args: list[Any]) -> dict[str, Any] | None:
    if op == "http.get":
        if len(args) == 1 and isinstance(args[0], str):
            return {"method": "GET", "url": args[0], "headers": {}, "body": ""}
        if len(args) == 1 and isinstance(args[0], dict) and isinstance(args[0].get("url"), str):
            req = args[0]
            return {
                "method": str(req.get("method") or "GET").strip().upper(),
                "url": req["url"],
                "headers": _normalize_headers_dict(req.get("headers")),
                "body": "" if req.get("body") is None else req.get("body"),
            }
        return None

    if len(args) == 1 and isinstance(args[0], dict):
        req = args[0]
        url = req.get("url")
        if not isinstance(url, str):
            return None
        method = str(req.get("method") or "GET").strip().upper()
        return {
            "method": method,
            "url": url,
            "headers": _normalize_headers_dict(req.get("headers")),
            "body": "" if req.get("body") is None else req.get("body"),
        }
    if len(args) in (2, 3, 4) and isinstance(args[0], str) and isinstance(args[1], str):
        first_up = args[0].strip().upper()
        second_up = args[1].strip().upper()
        http_verbs = ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS")
        if second_up in http_verbs:
            return {
                "method": second_up,
                "url": args[0],
                "headers": _normalize_headers_dict(args[2]) if len(args) >= 3 else {},
                "body": "" if (len(args) < 4 or args[3] is None) else args[3],
            }
        if first_up in http_verbs:
            body = "" if len(args) < 3 or args[2] is None else args[2]
            return {"method": first_up, "url": args[1], "headers": {}, "body": body}
    return None


def _normalize_headers_dict(value: Any) -> dict[str, Any]:
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        trimmed = value.strip()
        if trimmed.startswith("{") and trimmed.endswith("}"):
            try:
                parsed = json.loads(trimmed)
                if isinstance(parsed, dict):
                    value = parsed
            except Exception:
                return {}
        else:
            return {}
    if not isinstance(value, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in value.items():
        if isinstance(k, str):
            lk = k.strip().lower()
            if lk:
                out[lk] = v.strip() if isinstance(v, str) else v
    return out


def _http_endpoint_key(url: str) -> str:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    path = parts.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path[:-1]
    return f"{scheme}://{netloc}{path}" if netloc else path


def _strip_sql_strings_and_comments(sql: str) -> str:
    # Remove -- comments, /* */ comments, and single-quoted string literals so table regex never misfires
    no_block = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", " ", no_block)
    no_str = re.sub(r"'(?:''|[^'])*'", " '' ", no_line)
    return no_str


def _clean_sql_ident(raw: str) -> str:
    ident = raw.strip().strip('"`[]')
    if "." in ident:
        ident = ident.split(".")[-1].strip('"`[]')
    return ident.lower()


def _analyze_sql_tables(sql: str) -> tuple[set[str], set[str], bool]:
    """Return `(read_tables, write_tables, is_db_barrier)` for a SQL string."""
    cleaned = _strip_sql_strings_and_comments(sql)
    upper = cleaned.strip().upper()
    if not upper:
        return (set(), set(), True)

    # Explicit transaction / pragma control acts as a DB barrier across all tables
    if re.search(r"\b(BEGIN|COMMIT|END\s+TRANSACTION|ROLLBACK|SAVEPOINT|RELEASE|ATTACH|DETACH|VACUUM)\b", upper):
        return (set(), set(), True)

    write_tables: set[str] = set()
    read_tables: set[str] = set()

    # Write target matchers
    write_patterns = [
        r"\bINSERT\s+(?:OR\s+\w+\s+)?INTO\s+([A-Za-z_\"`\[\]][A-Za-z0-9_.\"`\[\]]*)",
        r"\bREPLACE\s+INTO\s+([A-Za-z_\"`\[\]][A-Za-z0-9_.\"`\[\]]*)",
        r"\bUPDATE\s+(?:OR\s+\w+\s+)?([A-Za-z_\"`\[\]][A-Za-z0-9_.\"`\[\]]*)",
        r"\bDELETE\s+FROM\s+([A-Za-z_\"`\[\]][A-Za-z0-9_.\"`\[\]]*)",
        r"\bCREATE\s+(?:TEMP(?:ORARY)?\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z_\"`\[\]][A-Za-z0-9_.\"`\[\]]*)",
        r"\bDROP\s+TABLE\s+(?:IF\s+EXISTS\s+)?([A-Za-z_\"`\[\]][A-Za-z0-9_.\"`\[\]]*)",
        r"\bALTER\s+TABLE\s+([A-Za-z_\"`\[\]][A-Za-z0-9_.\"`\[\]]*)",
    ]
    for pat in write_patterns:
        for m in re.finditer(pat, cleaned, flags=re.IGNORECASE):
            tbl = _clean_sql_ident(m.group(1))
            if tbl and tbl not in _SQL_KEYWORDS_NOT_TABLES:
                write_tables.add(tbl)

    # Read table matchers (FROM / JOIN)
    read_patterns = [
        r"\bFROM\s+([A-Za-z_\"`\[\]][A-Za-z0-9_.\"`\[\]]*)",
        r"\bJOIN\s+([A-Za-z_\"`\[\]][A-Za-z0-9_.\"`\[\]]*)",
    ]
    for pat in read_patterns:
        for m in re.finditer(pat, cleaned, flags=re.IGNORECASE):
            tbl = _clean_sql_ident(m.group(1))
            if tbl and tbl not in _SQL_KEYWORDS_NOT_TABLES and tbl not in write_tables:
                read_tables.add(tbl)

    return (read_tables, write_tables, False)


def _normalize_sql_for_match(sql: str) -> str:
    # Normalize SQL outside single-quoted string literals:
    # - collapse whitespace & strip trailing semicolons
    # - lowercase unquoted SQL keywords/identifiers (SQLite is case-insensitive for them)
    # - canonicalize spacing around `(`, `)`, `,` so `INSERT INTO t (a, b)` == `INSERT INTO t(a,b)`
    # Single-quoted string literals are preserved verbatim.
    out: list[str] = []
    i = 0
    n = len(sql)
    in_single = False
    prev_space = True
    while i < n:
        ch = sql[i]
        if in_single:
            out.append(ch)
            if ch == "'" and i + 1 < n and sql[i + 1] == "'":
                out.append("'")
                i += 2
                continue
            if ch == "'":
                in_single = False
            i += 1
            continue
        if ch == "'":
            in_single = True
            out.append(ch)
            prev_space = False
            i += 1
            continue
        if ch.isspace():
            if not prev_space:
                out.append(" ")
                prev_space = True
            i += 1
            continue
        out.append(ch.lower())
        prev_space = False
        i += 1
    raw_norm = "".join(out).strip().rstrip(";").strip()
    # Remove spaces directly adjacent to `(`, `)`, `,` outside single quotes
    canon: list[str] = []
    in_sq = False
    j = 0
    m = len(raw_norm)
    while j < m:
        c = raw_norm[j]
        if in_sq:
            canon.append(c)
            if c == "'" and j + 1 < m and raw_norm[j + 1] == "'":
                canon.append("'")
                j += 2
                continue
            if c == "'":
                in_sq = False
            j += 1
            continue
        if c == "'":
            in_sq = True
            canon.append(c)
            j += 1
            continue
        if c == " ":
            prev_c = canon[-1] if canon else ""
            next_c = raw_norm[j + 1] if j + 1 < m else ""
            if prev_c in ("(", ",") or next_c in ("(", ")", ","):
                j += 1
                continue
        canon.append(c)
        j += 1
    norm = "".join(canon).strip()
    up = norm.upper()
    if up in ("BEGIN", "BEGIN TRANSACTION", "BEGIN DEFERRED", "BEGIN DEFERRED TRANSACTION", "BEGIN IMMEDIATE", "BEGIN IMMEDIATE TRANSACTION", "BEGIN EXCLUSIVE", "BEGIN EXCLUSIVE TRANSACTION"):
        return "BEGIN"
    if up in ("COMMIT", "COMMIT TRANSACTION", "END", "END TRANSACTION"):
        return "COMMIT"
    if up in ("ROLLBACK", "ROLLBACK TRANSACTION"):
        return "ROLLBACK"
    return norm


def _normalize_sql_json_literals(sql: str) -> str:
    """Canonicalize JSON object/array string literals embedded inside single-quoted SQL literals."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        if sql[i] != "'":
            out.append(sql[i])
            i += 1
            continue
        j = i + 1
        chars: list[str] = []
        while j < n:
            if sql[j] == "'":
                if j + 1 < n and sql[j + 1] == "'":
                    chars.append("'")
                    j += 2
                    continue
                j += 1
                break
            chars.append(sql[j])
            j += 1
        lit = "".join(chars)
        trimmed = lit.strip()
        if trimmed and trimmed[0] in "{[":
            try:
                parsed = json.loads(trimmed)
                lit = json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            except Exception:
                pass
        out.append("'" + lit.replace("'", "''") + "'")
        i = j
    return "".join(out)


def _inline_sql_params(sql: str, params: list[Any]) -> str | None:
    """Substitute `?` SQLite placeholders outside single-quoted strings with SQL literals."""
    if not params:
        return sql
    out: list[str] = []
    in_sq = False
    p_idx = 0
    i = 0
    n = len(sql)
    while i < n:
        c = sql[i]
        if in_sq:
            out.append(c)
            if c == "'" and i + 1 < n and sql[i + 1] == "'":
                out.append("'")
                i += 2
                continue
            if c == "'":
                in_sq = False
            i += 1
            continue
        if c == "'":
            in_sq = True
            out.append(c)
            i += 1
            continue
        if c == "?":
            if p_idx >= len(params):
                return None
            val = params[p_idx]
            p_idx += 1
            if val is None:
                out.append("null")
            elif isinstance(val, bool):
                out.append("1" if val else "0")
            elif isinstance(val, (int, float)):
                out.append(str(val))
            else:
                out.append("'" + str(val).replace("'", "''") + "'")
            i += 1
            continue
        out.append(c)
        i += 1
    if p_idx != len(params):
        return None
    return "".join(out)


def _db_param_equal(a: Any, b: Any) -> bool:
    if _semantic_flat_equal(a, b):
        return True
    if isinstance(a, str) and isinstance(b, str):
        return _http_bodies_match(a, b, strict_bytes=False)
    return False


def _db_args_match(a_db: tuple[str, Any], e_db: tuple[str, Any]) -> bool:
    a_sql, a_params = a_db
    e_sql, e_params = e_db
    if a_sql == e_sql:
        if _semantic_flat_equal(a_params, e_params):
            return True
        if isinstance(a_params, list) and isinstance(e_params, list) and len(a_params) == len(e_params):
            if all(_db_param_equal(x, y) for x, y in zip(a_params, e_params)):
                return True
    # Match parameterized SQL (`VALUES (?, ?)`) against semantically identical inline SQL (`VALUES ('a', 'b')`)
    if isinstance(a_params, list) and isinstance(e_params, list):
        a_inlined = _inline_sql_params(a_sql, a_params)
        e_inlined = _inline_sql_params(e_sql, e_params)
        if a_inlined is not None and e_inlined is not None:
            if _normalize_sql_json_literals(a_inlined) == _normalize_sql_json_literals(e_inlined):
                return True
    return False


# ===========================================================================
# Semantic Value & Argument Comparison
# ===========================================================================


def _semantic_flat_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return type(a) is type(b) and a == b
    if isinstance(a, (str, bytes, bytearray)) or isinstance(b, (str, bytes, bytearray)):
        return type(a) is type(b) and a == b
    if a is None or b is None:
        return a is b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_semantic_flat_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_semantic_flat_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if len(a) != len(b) or set(a.keys()) != set(b.keys()):
            return False
        return all(_semantic_flat_equal(a[k], b[k]) for k in a)
    return a == b


def _media_type(ct: Any) -> str | None:
    if not isinstance(ct, str):
        return None
    val = ct.split(";", 1)[0].strip().lower()
    return val or None


def _http_headers_match(actual_h: dict[str, Any], expected_h: dict[str, Any], *, has_body: bool) -> bool:
    for k, av in actual_h.items():
        if k == "content-type":
            continue
        if k not in expected_h:
            return False
        ev = expected_h[k]
        if isinstance(av, str) and isinstance(ev, str):
            a_cmp = av.lower() if k == "accept" else av
            e_cmp = ev.lower() if k == "accept" else ev
            if a_cmp != e_cmp:
                return False
        elif not _semantic_flat_equal(av, ev):
            return False
    for k in expected_h:
        if k == "content-type":
            continue
        if k not in actual_h:
            return False

    a_has_ct = "content-type" in actual_h
    e_has_ct = "content-type" in expected_h
    if not a_has_ct and not e_has_ct:
        return True
    if a_has_ct and e_has_ct:
        am = _media_type(actual_h["content-type"])
        em = _media_type(expected_h["content-type"])
        if am is not None and em is not None:
            return am == em
        return _semantic_flat_equal(actual_h["content-type"], expected_h["content-type"])
    if not a_has_ct and e_has_ct:
        em = _media_type(expected_h["content-type"])
        return bool(has_body) and em in _DEFAULT_TRANSPORT_CONTENT_TYPES
    if a_has_ct and not e_has_ct:
        am = _media_type(actual_h["content-type"])
        return bool(has_body) and am in _DEFAULT_TRANSPORT_CONTENT_TYPES
    return False


def _http_bodies_match(actual_body: Any, expected_body: Any, *, strict_bytes: bool = False) -> bool:
    if _semantic_flat_equal(actual_body, expected_body):
        return True
    if strict_bytes:
        return False
    if isinstance(actual_body, str) and isinstance(expected_body, str):
        a_trim = actual_body.strip()
        b_trim = expected_body.strip()
        if a_trim and b_trim and a_trim[0] in "{[" and b_trim[0] in "{[":
            try:
                return _semantic_flat_equal(json.loads(a_trim), json.loads(b_trim))
            except Exception:
                return False
    return False


def _canonicalize_fs_args(op: str, args: list[Any]) -> tuple[Any, ...] | None:
    if op in ("fs.readText", "fs.readBytes", "fs.exists", "fs.isFile", "fs.isDir", "fs.stat", "fs.readdir", "fs.unlink", "fs.mkdir"):
        p = _extract_fs_path(args)
        return (p,) if p is not None else None
    if op in ("fs.writeText", "fs.appendText"):
        if len(args) == 2 and isinstance(args[0], str):
            return (_norm_path(args[0]), args[1])
        if len(args) == 1 and isinstance(args[0], dict) and isinstance(args[0].get("path"), str):
            if "text" in args[0]:
                text = args[0]["text"]
            elif "content" in args[0]:
                text = args[0]["content"]
            else:
                text = args[0].get("data")
            return (_norm_path(args[0]["path"]), text)
        return None
    if op == "fs.writeBytes":
        if len(args) == 2 and isinstance(args[0], str):
            raw = args[1] if isinstance(args[1], bytes) else base64.b64decode(str(args[1]))
            return (_norm_path(args[0]), raw)
        if len(args) == 1 and isinstance(args[0], dict) and isinstance(args[0].get("path"), str):
            raw_val = args[0].get("base64")
            raw = raw_val if isinstance(raw_val, bytes) else base64.b64decode(str(raw_val or ""))
            return (_norm_path(args[0]["path"]), raw)
        return None
    if op in ("fs.rename", "fs.copyFile"):
        if len(args) == 2 and isinstance(args[0], str) and isinstance(args[1], str):
            return (_norm_path(args[0]), _norm_path(args[1]))
        if len(args) == 1 and isinstance(args[0], dict):
            src = args[0].get("src") or args[0].get("from") or args[0].get("oldPath")
            dst = args[0].get("dst") or args[0].get("to") or args[0].get("newPath")
            if isinstance(src, str) and isinstance(dst, str):
                return (_norm_path(src), _norm_path(dst))
        return None
    return None


def _canonicalize_db_args(args: list[Any]) -> tuple[str, Any] | None:
    if len(args) == 1 and isinstance(args[0], dict) and isinstance(args[0].get("sql"), str):
        sql = _normalize_sql_for_match(args[0]["sql"])
        params = args[0].get("params")
        norm_params = [] if params is None else (list(params) if isinstance(params, tuple) else params)
        return (sql, norm_params)
    if len(args) >= 1 and isinstance(args[0], str):
        sql = _normalize_sql_for_match(args[0])
        params = args[1] if len(args) > 1 else None
        norm_params = [] if params is None else (list(params) if isinstance(params, tuple) else params)
        return (sql, norm_params)
    return None


def _canonicalize_proc_args(args: list[Any]) -> dict[str, Any] | None:
    if len(args) == 1 and isinstance(args[0], dict):
        d = args[0]
        cmd = str(d.get("cmd") or "")
        argv = [str(x) for x in (d.get("argv") or [])]
        if not cmd and argv:
            cmd, argv = argv[0], argv[1:]
        return {
            "cmd": cmd,
            "argv": argv,
            "stdin": d.get("stdin"),
            "env": dict(d.get("env") or {}),
            "cwd": _norm_path(d["cwd"]) if d.get("cwd") else ".",
        }
    return None


def _canonicalize_net_args(op: str, args: list[Any]) -> dict[str, Any] | None:
    if len(args) != 1 or not isinstance(args[0], dict):
        return None
    d = args[0]
    if op == "net.connect":
        return {"host": str(d.get("host") or "127.0.0.1"), "port": int(d.get("port", 0))}
    if op == "net.write":
        enc = str(d.get("encoding") or "utf-8")
        data = d.get("data", "")
        raw = data if isinstance(data, bytes) else (base64.b64decode(data) if enc == "base64" else str(data).encode("utf-8"))
        return {"connId": d.get("connId"), "bytes": raw}
    if op == "net.read":
        return {"connId": d.get("connId"), "encoding": str(d.get("encoding") or "utf-8")}
    if op == "net.close":
        return {"connId": d.get("connId")}
    return None


def _effect_outcomes_match(
    actual: dict[str, Any], expected: dict[str, Any], operation: str, *, strict_http_body_bytes: bool
) -> bool:
    status = expected.get("status", "fulfilled")
    if actual.get("status", "fulfilled") != status:
        return False

    expected_key = next((key for key in ("result", "value") if key in expected), None)
    if expected_key is None:
        # Some native observations only capture the request and its settlement status.
        return True
    actual_key = next((key for key in ("result", "value") if key in actual), None)
    if actual_key is None:
        return False

    a_result, e_result = actual[actual_key], expected[expected_key]
    if isinstance(a_result, dict) and isinstance(e_result, dict):
        if status == "rejected" and set(e_result) == {"code"}:
            # Native errno and host error text can differ for the same failure.
            return a_result.get("code") == e_result["code"]
        if operation in ("http.get", "http.request") and "body" in e_result and "body" in a_result:
            defaults = {"connection", "content-length", "date", "server", "transfer-encoding"}
            a_headers = {k: v for k, v in _normalize_headers_dict(a_result.get("headers")).items() if k not in defaults}
            e_headers = {k: v for k, v in _normalize_headers_dict(e_result.get("headers")).items() if k not in defaults}
            a_body, e_body = a_result["body"], e_result["body"]
            return (
                _http_headers_match(a_headers, e_headers, has_body=bool(a_body) or bool(e_body))
                and _http_bodies_match(a_body, e_body, strict_bytes=strict_http_body_bytes)
                and _semantic_flat_equal(
                    {k: v for k, v in a_result.items() if k not in {"headers", "body"}},
                    {k: v for k, v in e_result.items() if k not in {"headers", "body"}},
                )
            )
    return _semantic_flat_equal(a_result, e_result)


def effects_semantically_match(
    actual: dict[str, Any],
    expected: dict[str, Any],
    *,
    strict_http_body_bytes: bool = False,
) -> bool:
    """Compare operation, arguments, settlement and the recorded semantic result."""
    a_op, a_args = _extract_op_args(actual)
    e_op, e_args = _extract_op_args(expected)
    if a_op != e_op and {a_op, e_op} != {"http.get", "http.request"}:
        return False
    if "actor" in expected and actual.get("actor") != expected["actor"]:
        return False
    if "handle" in expected and actual.get("handle") != expected["handle"]:
        return False
    if not _effect_outcomes_match(actual, expected, e_op, strict_http_body_bytes=strict_http_body_bytes):
        return False

    if a_op in ("http.request", "http.get"):
        a_req = _normalize_http_request(a_op, a_args)
        e_req = _normalize_http_request(e_op, e_args)
        if a_req is not None and e_req is not None:
            defaults = {"credentials": "same-origin", "redirect": "follow", "cache": "default", "mode": "cors"}
            a_options = a_args[0] if a_args and isinstance(a_args[0], dict) else {}
            e_options = e_args[0] if e_args and isinstance(e_args[0], dict) else {}
            if any(a_options.get(key, default) != e_options.get(key, default) for key, default in defaults.items()):
                return False
            has_body = bool(a_req["body"]) or bool(e_req["body"])
            return (
                a_req["method"] == e_req["method"]
                and a_req["url"] == e_req["url"]
                and _http_headers_match(a_req["headers"], e_req["headers"], has_body=has_body)
                and _http_bodies_match(a_req["body"], e_req["body"], strict_bytes=strict_http_body_bytes)
            )

    if a_op == "dom.commit" and len(a_args) == len(e_args) == 1:
        from .browser_world import _dom_tree_has_focused, _html_string_to_dom_snapshot, normalized_dom
        a, e = a_args[0], e_args[0]
        if isinstance(a, dict) and "state" not in a:
            if isinstance(a.get("html"), str):
                a = {
                    **{k: v for k, v in a.items() if k not in ("html", "title")},
                    "state": _html_string_to_dom_snapshot(a["html"], title=a.get("title")),
                }
            elif "body" in a:
                a = {
                    **({k: a[k] for k in ("eventId",) if k in a}),
                    "state": {k: v for k, v in a.items() if k != "eventId"},
                }
        if isinstance(a, dict) and isinstance(e, dict) and "state" in a and "state" in e:
            a_meta = {k: v for k, v in a.items() if k != "state"}
            e_meta = {k: v for k, v in e.items() if k != "state"}
            # eventId is optional per schema: enforce equality when both specify it
            if "eventId" in a_meta and "eventId" in e_meta and a_meta["eventId"] != e_meta["eventId"]:
                return False
            a_other_meta = {k: v for k, v in a_meta.items() if k != "eventId"}
            e_other_meta = {k: v for k, v in e_meta.items() if k != "eventId"}
            if _semantic_flat_equal(a_other_meta, e_other_meta):
                a_st, e_st = a["state"], e["state"]
                if isinstance(a_st, dict) and isinstance(e_st, dict):
                    # Symmetrically ignore optional Chromium-only metadata (url/viewport/aria)
                    # whenever either side omits it, while enforcing equality when both provide it.
                    optional_dom_meta = {"url", "viewport", "aria"}
                    a_st_cmp = {
                        k: v for k, v in a_st.items() if (k in e_st or k not in optional_dom_meta)
                    }
                    e_st_cmp = {
                        k: v for k, v in e_st.items() if (k in a_st or k not in optional_dom_meta)
                    }
                    drop_focus = not _dom_tree_has_focused(a_st_cmp.get("body"))
                    if _semantic_flat_equal(a_st_cmp, e_st_cmp) or _semantic_flat_equal(
                        normalized_dom(a_st_cmp, drop_focus=drop_focus),
                        normalized_dom(e_st_cmp, drop_focus=drop_focus),
                    ):
                        return True
                elif _semantic_flat_equal(a_st, e_st) or _semantic_flat_equal(
                    normalized_dom(a_st), normalized_dom(e_st)
                ):
                    return True

    if a_op == "event.recv":
        def _is_valid_event_recv_args(ea: list[Any]) -> bool:
            if len(ea) == 0:
                return True
            if len(ea) == 1 and isinstance(ea[0], dict):
                extra = set(ea[0].keys()) - {"timeoutMs", "timeout_ms", "timeout"}
                return len(extra) == 0
            return False

        if _is_valid_event_recv_args(a_args) and _is_valid_event_recv_args(e_args):
            return True

    if a_op == "event.reply" and len(a_args) == len(e_args) == 1 and all(isinstance(v,dict) for v in (a_args[0],e_args[0])):
        a, e = a_args[0], e_args[0]
        if any(k in e for k in ("body", "headers")):
            return (_http_bodies_match(a.get("body"), e.get("body"), strict_bytes=strict_http_body_bytes)
                    and _http_headers_match(_normalize_headers_dict(a.get("headers")), _normalize_headers_dict(e.get("headers")),
                                            has_body=bool(e.get("body")))
                    and _semantic_flat_equal({k:v for k,v in a.items() if k not in ("headers","body")},
                                             {k:v for k,v in e.items() if k not in ("headers","body")}))
        # Semantic wrapper canonicalization: `{eventId, result: {state, ok}}` <-> `{eventId, state, ok}`
        # when the wrapper key (`result`/`payload`/`data`) is not itself a distinct expected key.
        def _unwrap_event_reply(obj: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
            non_id = [k for k in obj.keys() if k != "eventId"]
            if len(non_id) == 1 and non_id[0] in ("result", "payload", "data"):
                wk = non_id[0]
                inner = obj.get(wk)
                if isinstance(inner, dict) and wk not in other:
                    merged = dict(inner)
                    if "eventId" in obj and "eventId" not in merged:
                        merged["eventId"] = obj["eventId"]
                    return merged
            return obj

        a_flat = _unwrap_event_reply(a, e)
        e_flat = _unwrap_event_reply(e, a)
        if _semantic_flat_equal(a_flat, e_flat):
            return True

    if a_op.startswith("fs."):
        a_fs = _canonicalize_fs_args(a_op, a_args)
        e_fs = _canonicalize_fs_args(e_op, e_args)
        if a_fs is not None and e_fs is not None:
            if (
                a_op == "fs.writeText"
                and len(a_fs) == 2
                and len(e_fs) == 2
                and a_fs[0] == e_fs[0]
                and isinstance(a_fs[0], str)
                and a_fs[0].lower().endswith(".json")
            ):
                return _http_bodies_match(a_fs[1], e_fs[1], strict_bytes=False)
            return _semantic_flat_equal(a_fs, e_fs)

    if a_op in ("db.query", "db.exec"):
        a_db = _canonicalize_db_args(a_args)
        e_db = _canonicalize_db_args(e_args)
        if a_db is not None and e_db is not None:
            return _db_args_match(a_db, e_db)

    if a_op == "proc.exec":
        a_proc = _canonicalize_proc_args(a_args)
        e_proc = _canonicalize_proc_args(e_args)
        if a_proc is not None and e_proc is not None:
            return _semantic_flat_equal(a_proc, e_proc)

    if a_op.startswith("net."):
        a_net = _canonicalize_net_args(a_op, a_args)
        e_net = _canonicalize_net_args(e_op, e_args)
        if a_net is not None and e_net is not None:
            return _semantic_flat_equal(a_net, e_net)

    if a_op == "mujoco.step" and len(a_args) == len(e_args) == 1:
        a_d, e_d = a_args[0], e_args[0]
        if isinstance(a_d, dict) and isinstance(e_d, dict):
            a_ctrl = a_d.get("ctrl")
            e_ctrl = e_d.get("ctrl")
            a_steps = int(a_d.get("steps", 1))
            e_steps = int(e_d.get("steps", 1))
            if (
                isinstance(a_ctrl, list)
                and isinstance(e_ctrl, list)
                and len(a_ctrl) == len(e_ctrl)
                and a_steps == e_steps
                and all(
                    isinstance(x, (int, float))
                    and not isinstance(x, bool)
                    and isinstance(y, (int, float))
                    and not isinstance(y, bool)
                    and math.isclose(float(x), float(y), rel_tol=1e-5, abs_tol=1e-5)
                    for x, y in zip(a_ctrl, e_ctrl)
                )
            ):
                return True

    if a_op.startswith("coro.") and len(a_args) == len(e_args) == 1:
        a_d, e_d = a_args[0], e_args[0]
        if isinstance(a_d, dict) and isinstance(e_d, dict):
            # Ignore optional budget/routing hints (`maxSteps`, `kbFamily`) if omitted by gold
            opt_coro_keys = {"maxSteps", "kbFamily"}
            a_cmp = {k: v for k, v in a_d.items() if (k in e_d or k not in opt_coro_keys)}
            e_cmp = {k: v for k, v in e_d.items() if (k in a_d or k not in opt_coro_keys)}
            return _semantic_flat_equal(a_cmp, e_cmp)

    if a_op == "time.now":
        return True

    if a_op == "time.sleep":
        a_ms = a_args[0]["ms"] if (len(a_args) == 1 and isinstance(a_args[0], dict) and "ms" in a_args[0]) else (a_args[0] if len(a_args) == 1 else None)
        e_ms = e_args[0]["ms"] if (len(e_args) == 1 and isinstance(e_args[0], dict) and "ms" in e_args[0]) else (e_args[0] if len(e_args) == 1 else None)
        if a_ms is not None and e_ms is not None:
            return int(a_ms) == int(e_ms)

    if a_op == "rand.bytes":
        def _norm_rand(ra: list[Any]) -> tuple[int, str] | None:
            if len(ra) == 1 and isinstance(ra[0], dict) and "n" in ra[0]:
                return (int(ra[0]["n"]), str(ra[0].get("encoding") or "hex"))
            if len(ra) == 1 and isinstance(ra[0], int):
                return (int(ra[0]), "hex")
            if len(ra) == 2 and isinstance(ra[0], int):
                return (int(ra[0]), str(ra[1]))
            return None

        ar = _norm_rand(a_args)
        er = _norm_rand(e_args)
        if ar is not None and er is not None:
            return ar == er

    if a_op == "mujoco.observe":
        def _norm_observe(oa: list[Any]) -> dict[str, Any] | None:
            if len(oa) == 0:
                return {}
            if len(oa) == 1 and isinstance(oa[0], dict):
                return dict(oa[0])
            return None

        ao = _norm_observe(a_args)
        eo = _norm_observe(e_args)
        if ao is not None and eo is not None:
            return _semantic_flat_equal(ao, eo)

    if a_op == "io.readLine":
        def _norm_readline(ra: list[Any]) -> dict[str, Any] | None:
            if len(ra) == 0:
                return {"maxBytes": 65536}
            if len(ra) == 1 and isinstance(ra[0], dict):
                d = dict(ra[0])
                d.setdefault("maxBytes", 65536)
                return d
            if len(ra) == 1 and isinstance(ra[0], int) and not isinstance(ra[0], bool):
                return {"maxBytes": int(ra[0])}
            return None

        ar_rl = _norm_readline(a_args)
        er_rl = _norm_readline(e_args)
        if ar_rl is not None and er_rl is not None:
            return _semantic_flat_equal(ar_rl, er_rl)

    if a_op in ("scpi.query", "scpi.write"):
        def _norm_scpi(sa: list[Any]) -> str | None:
            if len(sa) == 1 and isinstance(sa[0], dict) and isinstance(sa[0].get("command"), str):
                return sa[0]["command"].strip()
            if len(sa) == 1 and isinstance(sa[0], str):
                return sa[0].strip()
            if len(sa) == 2 and isinstance(sa[0], str) and isinstance(sa[1], str):
                # Standard VISA positional form: (resource_str, scpi_command)
                return sa[1].strip()
            return None

        as_cmd = _norm_scpi(a_args)
        es_cmd = _norm_scpi(e_args)
        if as_cmd is not None and es_cmd is not None:
            return as_cmd == es_cmd

    return _semantic_flat_equal(a_args, e_args)


# ===========================================================================
# Causal Access Classification & DAG Construction
# ===========================================================================


@dataclass
class _EffectAccess:
    op: str
    reads: set[tuple[str, str]] = field(default_factory=set)
    writes: set[tuple[str, str]] = field(default_factory=set)
    dir_reads: set[str] = field(default_factory=set)
    dir_mutates: set[str] = field(default_factory=set)
    kv_reads_all: bool = False
    kv_mutates: bool = False
    is_db_op: bool = False
    db_barrier: bool = False
    global_barrier: bool = False


def _resolve_net_conn_keys(effects: list[dict[str, Any]]) -> dict[int, str]:
    """Associate `net.connect` / `net.write` / `net.read` / `net.close` entries to connection keys."""
    keys: dict[int, str] = {}
    unlinked_connects: list[int] = []
    seen_conn_ids: set[str] = set()

    for idx, eff in enumerate(effects):
        op, args = _extract_op_args(eff)
        if not op.startswith("net."):
            continue
        arg0 = args[0] if len(args) == 1 and isinstance(args[0], dict) else {}
        res = eff.get("result") if isinstance(eff.get("result"), dict) else {}
        cid = arg0.get("connId") or res.get("connId")

        if op == "net.connect":
            if cid is not None:
                cid_s = str(cid)
                keys[idx] = cid_s
                seen_conn_ids.add(cid_s)
            else:
                unlinked_connects.append(idx)
        else:
            if cid is not None:
                cid_s = str(cid)
                keys[idx] = cid_s
                if cid_s not in seen_conn_ids and unlinked_connects:
                    c_idx = unlinked_connects.pop(0)
                    keys[c_idx] = cid_s
                    seen_conn_ids.add(cid_s)
            else:
                keys[idx] = "__default__"
                if unlinked_connects and "__default__" not in seen_conn_ids:
                    c_idx = unlinked_connects.pop(0)
                    keys[c_idx] = "__default__"
                    seen_conn_ids.add("__default__")

    for k_i, c_idx in enumerate(unlinked_connects):
        keys[c_idx] = f"__unlinked_{k_i}__"
    return keys


def _classify_effect(
    idx: int,
    effect: dict[str, Any],
    *,
    net_conn_keys: dict[int, str],
    pure_proc_commands: frozenset[str],
) -> _EffectAccess:
    op, args = _extract_op_args(effect)
    acc = _EffectAccess(op=op)

    # Code inspection ops: always pure commutative reads
    if op in ("code.load", "code.list", "code.search"):
        acc.reads.add(("code", str(args[0]) if args else "*"))
        return acc

    # Environment ops: read-only
    if op in ("env.get", "env.has"):
        key = str(args[0]) if args else "*"
        acc.reads.add(("env", key))
        return acc
    if op == "env.keys":
        acc.reads.add(("env_all", "*"))
        return acc

    # Filesystem ops
    if op in ("fs.readText", "fs.readBytes", "fs.isFile"):
        p = _extract_fs_path(args)
        if p is None:
            acc.global_barrier = True
        else:
            acc.reads.add(("fs", p))
        return acc

    if op in ("fs.exists", "fs.isDir", "fs.stat"):
        p = _extract_fs_path(args)
        if p is None:
            acc.global_barrier = True
        else:
            acc.reads.add(("fs", p))
            acc.dir_reads.add(p)
        return acc

    if op == "fs.readdir":
        p = _extract_fs_path(args)
        if p is None:
            acc.global_barrier = True
        else:
            acc.dir_reads.add(p)
        return acc

    if op in ("fs.writeText", "fs.writeBytes", "fs.appendText", "fs.unlink"):
        p = _extract_fs_path(args)
        if p is None:
            acc.global_barrier = True
        else:
            acc.writes.add(("fs", p))
            acc.dir_mutates.add(_parent_dir(p))
        return acc

    if op == "fs.mkdir":
        p = _extract_fs_path(args)
        if p is None:
            acc.global_barrier = True
        else:
            acc.writes.add(("fs", p))
            acc.dir_mutates.add(p)
            acc.dir_mutates.add(_parent_dir(p))
        return acc

    if op == "fs.rename":
        pair = _canonicalize_fs_args(op, args)
        if pair is None:
            acc.global_barrier = True
        else:
            src, dst = pair
            acc.reads.add(("fs", src))
            acc.writes.add(("fs", src))
            acc.writes.add(("fs", dst))
            acc.dir_mutates.add(_parent_dir(src))
            acc.dir_mutates.add(_parent_dir(dst))
        return acc

    if op == "fs.copyFile":
        pair = _canonicalize_fs_args(op, args)
        if pair is None:
            acc.global_barrier = True
        else:
            src, dst = pair
            acc.reads.add(("fs", src))
            acc.writes.add(("fs", dst))
            acc.dir_mutates.add(_parent_dir(dst))
        return acc

    # Each push/commit, signal, and schema-wide change retains the default
    # barrier below. Keyed storage and message streams may commute across keys.
    spec = args[0] if len(args) == 1 and isinstance(args[0], dict) else {}
    for domain, key, reads, writes in (
        ("local", "key", {"storage.localGet"}, {"storage.localSet", "storage.localRemove"}),
        ("session", "key", {"storage.sessionGet"}, {"storage.sessionSet", "storage.sessionRemove"}),
        ("channel", "name", set(), {"channel.broadcast"}),
        ("worker", "workerId", set(), {"worker.postMessage", "worker.terminate"}),
        ("socket", "socketId", set(), {"ws.send", "ws.close"}),
    ):
        if op in reads | writes and isinstance(spec.get(key), str):
            target = acc.reads if op in reads else acc.writes
            target.add((domain, spec[key]))
            return acc
    # Coroutine lifecycle causal dependencies:
    # - Strict order per coroId (`spawn -> resume -> ... -> close`)
    # - `fork(parent -> child)` reads `parent` and writes `child` so parallel forked branches commute!
    if op == "coro.spawn" and isinstance(spec.get("coroId"), str):
        acc.writes.add(("coro", spec["coroId"]))
        return acc
    if op in ("coro.resume", "coro.close") and isinstance(spec.get("coroId"), str):
        acc.reads.add(("coro", spec["coroId"]))
        acc.writes.add(("coro", spec["coroId"]))
        return acc
    if op == "coro.fork" and isinstance(spec.get("coroId"), str):
        acc.reads.add(("coro", spec["coroId"]))
        new_id = spec.get("newCoroId")
        if isinstance(new_id, str) and new_id:
            acc.writes.add(("coro", new_id))
        else:
            acc.writes.add(("coro", spec["coroId"]))
        return acc
    if op == "coro.yield":
        acc.writes.add(("coro_yield", str(spec.get("coroId") or "self")))
        return acc
    if op in ("storage.cacheMatch", "storage.cachePut", "storage.cacheDelete") and "cache" in spec:
        target = acc.reads if op == "storage.cacheMatch" else acc.writes
        target.add(("cache", json.dumps([spec["cache"], spec.get("url")])))
        return acc
    if op == "storage.cookieSet":
        acc.writes.add(("cookie", json.dumps([spec.get("domain", ""), spec.get("path", "/"), spec.get("name")])))
        return acc
    if op in ("storage.opfsWrite", "storage.opfsDelete"):
        acc.writes.add(("opfs", str(spec.get("path"))))
        return acc
    if op == "storage.idbTx" and isinstance(spec.get("db"), str):
        stores = spec.get("stores")
        if isinstance(stores, list) and stores and all(isinstance(s, str) for s in stores):
            target = acc.reads if spec.get("mode") == "readonly" else acc.writes
            target.update(("idb", json.dumps([spec["db"], store])) for store in stores)
            return acc

    # KV ops
    if op in ("kv.get", "kv.has"):
        key = str(args[0]) if args else "*"
        acc.reads.add(("kv", key))
        return acc
    if op == "kv.keys":
        acc.kv_reads_all = True
        return acc
    if op in ("kv.set", "kv.delete"):
        key = str(args[0]) if args else "*"
        acc.writes.add(("kv", key))
        acc.kv_mutates = True
        return acc

    # HTTP ops
    if op in ("http.request", "http.get"):
        req = _normalize_http_request(op, args)
        if req is None:
            acc.global_barrier = True
            return acc
        ep = _http_endpoint_key(req["url"])
        if req["method"] in _READ_ONLY_HTTP_METHODS:
            acc.reads.add(("http", ep))
        else:
            acc.writes.add(("http", ep))
        return acc

    # Database ops
    if op in ("db.query", "db.exec"):
        acc.is_db_op = True
        parsed = _canonicalize_db_args(args)
        if parsed is None:
            acc.db_barrier = True
            return acc
        sql, _ = parsed
        r_tbls, w_tbls, is_barrier = _analyze_sql_tables(sql)
        if is_barrier:
            acc.db_barrier = True
            return acc
        if op == "db.query":
            for t in r_tbls:
                acc.reads.add(("db", t))
            for t in w_tbls:
                acc.writes.add(("db", t))
        else:
            if not w_tbls:
                acc.db_barrier = True
                return acc
            for t in r_tbls:
                acc.reads.add(("db", t))
            for t in w_tbls:
                acc.writes.add(("db", t))
        return acc

    # Network socket ops: totally ordered per connection, independent across connections
    if op in ("net.connect", "net.write", "net.read", "net.close"):
        ckey = net_conn_keys.get(idx, "__default__")
        acc.writes.add(("net", ckey))
        return acc

    # Deterministic time ops
    if op == "time.now":
        acc.reads.add(("time", "clock"))
        return acc
    if op == "time.sleep":
        acc.writes.add(("time", "clock"))
        return acc

    # Deterministic RNG stream ops
    if op in ("rand.bytes", "platform.random", "platform.uuid", "platform.secrets"):
        acc.writes.add(("rand", "stream"))
        return acc

    # Output stream ops
    if op in ("platform.print", "platform.log"):
        acc.writes.add(("stdout", "stream"))
        return acc

    # Subprocess ops: global barrier unless explicitly marked pure
    if op == "proc.exec":
        arg0 = args[0] if len(args) == 1 and isinstance(args[0], dict) else {}
        cmd = str(arg0.get("cmd") or "")
        is_pure = bool(effect.get("pure")) or bool(arg0.get("pure")) or (cmd in pure_proc_commands)
        if is_pure:
            acc.reads.add(("proc_pure", cmd))
        else:
            acc.global_barrier = True
        return acc

    # Unknown operation: conservative global barrier
    acc.global_barrier = True
    return acc


def _effects_conflict(earlier: _EffectAccess, later: _EffectAccess) -> bool:
    if earlier.global_barrier or later.global_barrier:
        return True
    # RAW, WAW, WAR on shared resources
    if earlier.writes & later.reads:
        return True
    if earlier.writes & later.writes:
        return True
    if earlier.reads & later.writes:
        return True
    # Directory listing / existence vs child mutations (never sibling-write vs sibling-write!)
    if earlier.dir_mutates & later.dir_reads:
        return True
    if earlier.dir_reads & later.dir_mutates:
        return True
    # KV full-key scan vs KV write
    if (earlier.kv_mutates and later.kv_reads_all) or (earlier.kv_reads_all and later.kv_mutates):
        return True
    # DB transaction / unknown-table barrier vs any DB op
    if (earlier.db_barrier and later.is_db_op) or (earlier.is_db_op and later.db_barrier):
        return True
    return False


def _boundary_access(effect, access):
    """Additional dependencies supplied by the trusted reference observer."""
    footprint = effect.get("observedResources")
    if footprint is None:
        if access.op.startswith(("http.", "db.")):
            access.global_barrier = True
        return
    if not isinstance(footprint, dict) or not footprint or footprint.keys() - {"reads", "writes"}:
        raise ValueError("invalid observedResources")
    for kind, targets in footprint.items():
        if not isinstance(targets, list) or not all(isinstance(t, str) and t for t in targets):
            raise ValueError("resource identifiers must be nonempty strings")
        getattr(access, kind).update(("observer", t) for t in targets)


def observable_trace(effects, private_files, *, reference=False):
    """Project successful implementation-private text writes out of the public trace."""
    kept = []
    for i, effect in enumerate(effects):
        op, args = _extract_op_args(effect)
        if (op in {"fs.writeText", "fs.appendText"} and _extract_fs_path(args) in private_files
                and effect.get("status", "fulfilled") == "fulfilled" and "error" not in effect):
            continue
        kept.append(i)
    if not reference or len(kept) == len(effects):
        return [effects[i] for i in kept]
    # Preserve constraints that pass through removed writes, including explicit
    # synchronization edges indexed in the original trace.
    preds, _ = build_causal_dag(effects, observe_resources=True)
    return [{**effects[i], "syncAfter": [j for j, k in enumerate(kept) if k in preds[i]]} for i in kept]


def build_causal_dag(
    expected_effects: list[dict[str, Any]],
    *,
    pure_proc_commands: Iterable[str] | None = None,
    sync_edges: Iterable[tuple[int, int]] | None = None,
    observe_resources: bool = False,
) -> tuple[list[set[int]], list[tuple[int, int]]]:
    """Build the causal partial-order DAG over ``expected_effects``.

    Combines inferred resource-conflict edges with optional explicit synchronization
    / visibility edges ``sync_edges`` (pairs ``(u, v)`` with ``0 <= u < v < n``, e.g.,
    lock release -> acquire, tx commit -> reader snapshot, child exit -> parent wait,
    HTTP response -> pending request resolution).

    Returns ``(full_preds, minimal_edges)`` where:
      - ``full_preds[v]`` is the set of all strict causal predecessors ``u < v``.
      - ``minimal_edges`` is the transitive reduction (Hasse diagram) as sorted ``(u, v)`` pairs.
    """
    n = len(expected_effects)
    pure_set = frozenset(str(c) for c in (pure_proc_commands or ()))
    net_keys = _resolve_net_conn_keys(expected_effects)
    accesses = [
        _classify_effect(i, eff, net_conn_keys=net_keys, pure_proc_commands=pure_set)
        for i, eff in enumerate(expected_effects)
    ]

    if observe_resources:
        for effect, access in zip(expected_effects, accesses):
            _boundary_access(effect, access)

    # Direct conflict edges (u -> v with u < v)
    direct_adj: list[set[int]] = [set() for _ in range(n)]
    for u in range(n):
        for v in range(u + 1, n):
            if _effects_conflict(accesses[u], accesses[v]):
                direct_adj[u].add(v)

    # Explicit cross-actor synchronization / visibility edges
    if sync_edges is not None:
        for edge in sync_edges:
            u, v = int(edge[0]), int(edge[1])
            if 0 <= u < v < n:
                direct_adj[u].add(v)
    for v, eff in enumerate(expected_effects):
        raw_after = eff.get("syncAfter")
        if isinstance(raw_after, (list, tuple)):
            for u_raw in raw_after:
                u = int(u_raw)
                if 0 <= u < v:
                    direct_adj[u].add(v)

    # Transitive closure (reach[u] = all v reachable from u in >= 1 step)
    reach: list[set[int]] = [set() for _ in range(n)]
    for u in range(n - 1, -1, -1):
        r: set[int] = set(direct_adj[u])
        for nxt in direct_adj[u]:
            r |= reach[nxt]
        reach[u] = r

    # Predecessors for each node
    full_preds: list[set[int]] = [set() for _ in range(n)]
    for u in range(n):
        for v in reach[u]:
            full_preds[v].add(u)

    # Transitive reduction (keep edge (u, v) iff no w with u ->+ w and w ->+ v)
    minimal_edges: list[tuple[int, int]] = []
    for u in range(n):
        for v in sorted(direct_adj[u]):
            redundant = any(v in reach[w] for w in direct_adj[u] if w != v)
            if not redundant:
                minimal_edges.append((u, v))

    return (full_preds, minimal_edges)


def grade_causal_effect_trace(
    actual_effects: list[dict[str, Any]],
    expected_effects: list[dict[str, Any]],
    *,
    strict_http_body_bytes: bool = False,
    pure_proc_commands: Iterable[str] | None = None,
    sync_edges: Iterable[tuple[int, int]] | None = None,
    observe_resources: bool = False,
) -> dict[str, Any]:
    """Verify whether ``actual_effects`` is a valid linear extension of ``expected_effects``'s causal DAG.

    Returns:
      ``{
          "passed": bool,
          "matched_count": int,
          "expected_count": int,
          "actual_count": int,
          "first_violation": dict | None,
          "causal_dag_edges": list[tuple[int, int]],
          "mapping": list[int] | None,
      }``
    """
    if any(e.get("operation") == "dom.commit" for e in actual_effects + expected_effects):
        from .browser_world import expand_dom_trace
        expected_effects = expand_dom_trace(expected_effects)
        try:
            actual_effects = expand_dom_trace(actual_effects)
        except (ValueError, KeyError, TypeError, IndexError):
            return {"passed": False, "matched_count": 0, "expected_count": len(expected_effects),
                    "actual_count": len(actual_effects), "first_violation": {"reason": "invalid DOM patch"},
                    "causal_dag_edges": [], "mapping": None}

    n_exp = len(expected_effects)
    n_act = len(actual_effects)
    full_preds, minimal_edges = build_causal_dag(
        expected_effects,
        pure_proc_commands=pure_proc_commands,
        sync_edges=sync_edges,
        observe_resources=observe_resources,
    )

    if n_exp == n_act and all(
        effects_semantically_match(actual, expected, strict_http_body_bytes=strict_http_body_bytes)
        for actual, expected in zip(actual_effects, expected_effects)
    ):
        return {
            "passed": True,
            "matched_count": n_exp,
            "expected_count": n_exp,
            "actual_count": n_act,
            "first_violation": None,
            "causal_dag_edges": minimal_edges,
            "mapping": list(range(n_exp)),
        }

    # Precompute compatibility matrix: compat[act_i] = list of matching exp_j
    compat: list[list[int]] = []
    for a_eff in actual_effects:
        matches = [
            e_idx
            for e_idx, e_eff in enumerate(expected_effects)
            if effects_semantically_match(
                a_eff,
                e_eff,
                strict_http_body_bytes=strict_http_body_bytes,
            )
        ]
        compat.append(matches)

    # Exact backtracking linear-extension matcher with memoized failed states
    pred_masks: list[int] = [0] * n_exp
    for v in range(n_exp):
        mask = 0
        for u in full_preds[v]:
            mask |= 1 << u
        pred_masks[v] = mask

    failed_states: set[tuple[int, int]] = set()
    best_depth = -1
    best_violation: dict[str, Any] | None = None
    solution_mapping: list[int] = []

    def _describe_violation(act_idx: int, matched_mask: int) -> dict[str, Any]:
        if act_idx >= n_act:
            missing_indices = [j for j in range(n_exp) if not (matched_mask & (1 << j))]
            first_missing = missing_indices[0]
            op, _ = _extract_op_args(expected_effects[first_missing])
            return {
                "kind": "missing_expected_effect",
                "actualIndex": act_idx,
                "expectedIndex": first_missing,
                "expectedOperation": op,
                "message": f"Actual trace ended after {n_act} effects; missing expected[{first_missing}] ({op})",
            }

        a_op, _ = _extract_op_args(actual_effects[act_idx])
        unmatched_compatible = [j for j in compat[act_idx] if not (matched_mask & (1 << j))]
        if unmatched_compatible and all(pred_masks[j] & ~matched_mask for j in unmatched_compatible):
            target = unmatched_compatible[0]
            missing_preds = sorted(p for p in full_preds[target] if not (matched_mask & (1 << p)))
            first_pred = missing_preds[0]
            pred_op, _ = _extract_op_args(expected_effects[first_pred])
            return {
                "kind": "causal_order_violation",
                "actualIndex": act_idx,
                "actualOperation": a_op,
                "expectedIndex": target,
                "missingPredecessors": missing_preds,
                "message": (
                    f"Causal violation at actual[{act_idx}] ({a_op}): matches expected[{target}], "
                    f"which causally depends on unmet predecessor expected[{first_pred}] ({pred_op})"
                ),
            }

        return {
            "kind": "unexpected_or_mismatched_effect",
            "actualIndex": act_idx,
            "actualOperation": a_op,
            "message": f"Effect at actual[{act_idx}] ({a_op}) does not match any remaining expected effect",
        }

    # Fast necessary-condition check: if any actual effect cannot match ANY expected effect,
    # reject immediately instead of exploring exponential permutations of earlier commutative nodes.
    for i, cands in enumerate(compat):
        if not cands:
            return {
                "passed": False,
                "matched_count": i,
                "expected_count": n_exp,
                "actual_count": n_act,
                "first_violation": _describe_violation(i, 0),
                "causal_dag_edges": minimal_edges,
                "mapping": None,
            }

    # Use an explicit backtracking stack so episode length is independent of Python's recursion limit.
    stack = [(0, iter(compat[0] if n_act else ()))]
    mapping: list[int] = []
    passed = False
    while stack:
        act_idx = len(mapping)
        matched_mask, candidates = stack[-1]
        if act_idx == n_act and matched_mask == (1 << n_exp) - 1:
            solution_mapping = list(mapping)
            passed = True
            break

        for e_idx in candidates:
            bit = 1 << e_idx
            if matched_mask & bit or pred_masks[e_idx] & ~matched_mask:
                continue
            next_mask = matched_mask | bit
            if (act_idx + 1, next_mask) in failed_states:
                continue
            mapping.append(e_idx)
            next_idx = act_idx + 1
            stack.append((next_mask, iter(compat[next_idx] if next_idx < n_act else ())))
            break
        else:
            if act_idx > best_depth:
                best_depth = act_idx
                best_violation = _describe_violation(act_idx, matched_mask)
            failed_states.add((act_idx, matched_mask))
            stack.pop()
            if mapping:
                mapping.pop()

    if passed:
        return {
            "passed": True,
            "matched_count": n_exp,
            "expected_count": n_exp,
            "actual_count": n_act,
            "first_violation": None,
            "causal_dag_edges": minimal_edges,
            "mapping": solution_mapping,
        }

    return {
        "passed": False,
        "matched_count": max(0, best_depth),
        "expected_count": n_exp,
        "actual_count": n_act,
        "first_violation": best_violation,
        "causal_dag_edges": minimal_edges,
        "mapping": None,
    }


__all__ = [
    "build_causal_dag",
    "canonicalize_effect_op",
    "effects_semantically_match",
    "grade_causal_effect_trace",
]
