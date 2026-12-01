#!/usr/bin/env python3
"""Shared real-OSS repo harvesting, verbatim source extraction, AST/source
counterfactual transforms, and 100% native execution runners (`python3`, `node`,
`gcc`, `sqlite3`) for Wave 29A (Counterfactual-Cue Anti-Shortcut Suite).
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from wave17a_oss_lib import detect_license, json_compact  # noqa: E402
import wave26c_sql_scenarios as w26c_sql  # noqa: E402


# ---------------------------------------------------------------------------
# Local OSS Repository Resolution
# ---------------------------------------------------------------------------

PY_REPO_PATHS: dict[str, Path] = {
    # Train (10 repos)
    "mahmoud/boltons": Path("/tmp/py-oss-repos-65k/boltons"),
    "suor/funcy": Path("/tmp/py-oss-repos-65k/funcy"),
    "pallets/itsdangerous": Path("/tmp/py-oss-repos-65k/itsdangerous"),
    "urllib3/urllib3": Path("/tmp/py-oss-repos-65k/urllib3"),
    "pallets/click": Path("/tmp/py-oss-repos-65k/click"),
    "andialbrecht/sqlparse": Path("/tmp/py-oss-repos-65k/sqlparse"),
    "lepture/mistune": Path("/tmp/py-oss-repos-65k/mistune"),
    "python-markdown/markdown": Path("/tmp/py-oss-repos-65k/markdown"),
    "python-attrs/attrs": Path("/tmp/py-oss-repos-65k/attrs"),
    "textualize/rich": Path("/tmp/py-oss-repos-65k/rich"),
    # Eval (5 repos)
    "kjd/idna": Path("/tmp/py-oss-repos-65k-batch2/idna"),
    "python-hyper/hpack": Path("/tmp/py-oss-repos-65k-batch2/hpack"),
    "msiemens/tinydb": Path("/tmp/py-oss-repos-65k-batch2/tinydb"),
    "pycqa/isort": Path("/tmp/py-oss-repos-65k-batch2/isort"),
    "ousret/charset_normalizer": Path("/tmp/py-oss-repos-65k-batch2/charset_normalizer"),
}

JS_OSS_ROOT = Path("/tmp/wave23_oss_repos")
C_OSS_ROOT = Path("/tmp/wave29a_oss_repos/c")
SQL_OSS_ROOT = Path("/tmp/wave29a_oss_repos/sql")

_COMMIT_CACHE: dict[str, str] = {}
_LICENSE_CACHE: dict[str, str] = {}


def resolve_repo_dir(language: str, oss_repo: str) -> Path:
    slug = oss_repo.replace("/", "__")
    if language == "python":
        p = PY_REPO_PATHS.get(oss_repo)
        if p and p.is_dir():
            return p
    elif language == "javascript":
        p = JS_OSS_ROOT / slug
        if p.is_dir():
            return p
    elif language == "c":
        p = C_OSS_ROOT / slug
        if p.is_dir():
            return p
    elif language == "sql":
        p = SQL_OSS_ROOT / slug
        if p.is_dir():
            return p
    raise FileNotFoundError(f"OSS repo not found locally: ({language}, {oss_repo})")


def get_repo_meta(language: str, oss_repo: str) -> dict[str, str]:
    rdir = resolve_repo_dir(language, oss_repo)
    key = str(rdir)
    if key not in _COMMIT_CACHE:
        try:
            cp = subprocess.run(
                ["git", "-C", str(rdir), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            _COMMIT_CACHE[key] = cp.stdout.strip() if cp.returncode == 0 else ""
        except Exception:
            _COMMIT_CACHE[key] = ""
    if key not in _LICENSE_CACHE:
        _LICENSE_CACHE[key] = detect_license(rdir)
    return {
        "oss_repo": oss_repo,
        "oss_url": f"https://github.com/{oss_repo}",
        "oss_commit": _COMMIT_CACHE[key],
        "license": _LICENSE_CACHE[key],
    }


# ---------------------------------------------------------------------------
# Verbatim Source Extractors
# ---------------------------------------------------------------------------

def extract_py_nodes(
    oss_repo: str,
    rel_path: str,
    symbol_names: list[str],
    prelude: str = "",
) -> str:
    """Extract verbatim top-level Python functions/classes/assignments from a real OSS file."""
    rdir = resolve_repo_dir("python", oss_repo)
    fpath = rdir / rel_path
    src = fpath.read_text(encoding="utf-8")
    lines = src.splitlines()
    tree = ast.parse(src)

    node_map: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            node_map[node.name] = node
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    node_map[tgt.id] = node
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            node_map[node.target.id] = node

    parts: list[str] = []
    if prelude.strip():
        parts.append(prelude.strip())
    for sym in symbol_names:
        node = node_map.get(sym)
        if node is None:
            raise KeyError(f"Symbol `{sym}` not found in {oss_repo}/{rel_path}")
        start = getattr(node, "lineno") - 1
        # Include decorators if present
        decs = getattr(node, "decorator_list", None) or []
        if decs:
            start = min(start, min(d.lineno - 1 for d in decs))
        end = getattr(node, "end_lineno")
        seg = "\n".join(lines[start:end])
        parts.append(seg)
    return "\n\n".join(parts) + "\n"


def extract_js_file(oss_repo: str, rel_path: str) -> str:
    """Read verbatim JavaScript source from a real cloned OSS repo."""
    rdir = resolve_repo_dir("javascript", oss_repo)
    fpath = rdir / rel_path
    return fpath.read_text(encoding="utf-8")


def extract_c_file(oss_repo: str, rel_path: str) -> str:
    """Read verbatim C/H source from a real cloned OSS repo."""
    rdir = resolve_repo_dir("c", oss_repo)
    fpath = rdir / rel_path
    return fpath.read_text(encoding="utf-8", errors="replace")


def extract_c_slice(oss_repo: str, rel_path: str, start_marker: str, end_marker: str | None = None, *, include_end: bool = True) -> str:
    """Extract a verbatim contiguous slice from a real C/H file using exact markers."""
    txt = extract_c_file(oss_repo, rel_path)
    idx = txt.find(start_marker)
    if idx < 0:
        raise ValueError(f"Start marker not found in {oss_repo}/{rel_path}: {start_marker!r}")
    if end_marker is None:
        return txt[idx:]
    end_idx = txt.find(end_marker, idx + len(start_marker))
    if end_idx < 0:
        raise ValueError(f"End marker not found in {oss_repo}/{rel_path}: {end_marker!r}")
    if include_end:
        end_idx += len(end_marker)
    return txt[idx:end_idx]


def extract_c_function_block(oss_repo: str, rel_path: str, sig_marker: str) -> str:
    """Extract a complete brace-balanced C function verbatim starting at `sig_marker`."""
    txt = extract_c_file(oss_repo, rel_path)
    idx = txt.find(sig_marker)
    if idx < 0:
        raise ValueError(f"C signature marker not found in {oss_repo}/{rel_path}: {sig_marker!r}")
    # Step back to start of line (and include immediately preceding doc comment if any)
    line_start = txt.rfind("\n", 0, idx) + 1
    # Look backwards for contiguous comment block immediately above
    prefix_lines = txt[:line_start].splitlines()
    comment_start_line = len(prefix_lines)
    i = len(prefix_lines) - 1
    in_block = False
    while i >= 0:
        s = prefix_lines[i].strip()
        if in_block:
            comment_start_line = i
            if "/*" in s:
                in_block = False
            i -= 1
            continue
        if s.startswith("//"):
            comment_start_line = i
            i -= 1
        elif s.endswith("*/"):
            comment_start_line = i
            if "/*" not in s:
                in_block = True
            i -= 1
        else:
            break
    start_pos = sum(len(ln) + 1 for ln in prefix_lines[:comment_start_line])

    brace_pos = txt.find("{", idx)
    if brace_pos < 0:
        raise ValueError(f"No opening brace after {sig_marker!r} in {oss_repo}/{rel_path}")
    depth = 0
    in_str = False
    in_chr = False
    in_line_cmt = False
    in_blk_cmt = False
    p = brace_pos
    n = len(txt)
    while p < n:
        ch = txt[p]
        nxt = txt[p + 1] if p + 1 < n else ""
        if in_line_cmt:
            if ch == "\n":
                in_line_cmt = False
            p += 1
            continue
        if in_blk_cmt:
            if ch == "*" and nxt == "/":
                in_blk_cmt = False
                p += 2
                continue
            p += 1
            continue
        if in_str:
            if ch == "\\":
                p += 2
                continue
            if ch == '"':
                in_str = False
            p += 1
            continue
        if in_chr:
            if ch == "\\":
                p += 2
                continue
            if ch == "'":
                in_chr = False
            p += 1
            continue
        if ch == "/" and nxt == "/":
            in_line_cmt = True
            p += 2
            continue
        if ch == "/" and nxt == "*":
            in_blk_cmt = True
            p += 2
            continue
        if ch == '"':
            in_str = True
            p += 1
            continue
        if ch == "'":
            in_chr = True
            p += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return txt[start_pos : p + 1] + "\n"
        p += 1
    raise ValueError(f"Unbalanced braces for {sig_marker!r} in {oss_repo}/{rel_path}")


_SQL_TABLE_CACHE: dict[str, dict[str, tuple[str, str]]] = {}


def extract_sql_tables(oss_repo: str, table_names: list[str]) -> tuple[str, list[str]]:
    """Extract real CREATE TABLE DDL from a cloned SQL OSS repo and normalize to SQLite."""
    rdir = resolve_repo_dir("sql", oss_repo)
    key = str(rdir)
    if key not in _SQL_TABLE_CACHE:
        found: dict[str, tuple[str, str]] = {}
        for f in sorted(rdir.rglob("*.sql")):
            if "test" in str(f).lower():
                continue
            try:
                txt = f.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            tmap = w26c_sql.extract_create_tables(txt)
            rel = str(f.relative_to(rdir))
            for tname, ddl in tmap.items():
                if tname not in found:
                    found[tname] = (rel, ddl)
        _SQL_TABLE_CACHE[key] = found

    table_map = _SQL_TABLE_CACHE[key]
    ddls: list[str] = []
    source_files: list[str] = []
    for tname in table_names:
        if tname not in table_map:
            raise KeyError(f"Table `{tname}` not found in SQL repo {oss_repo}; available sample: {list(table_map)[:10]}")
        rel, raw_ddl = table_map[tname]
        norm = _extra_sqlite_normalize(w26c_sql.normalize_ddl_to_sqlite(raw_ddl))
        ddls.append(norm)
        if rel not in source_files:
            source_files.append(rel)
    return "\n\n".join(ddls) + "\n", source_files


def _extra_sqlite_normalize(stmt: str) -> str:
    """Extra lightweight SQLite dialect cleanup for real Postgres/MySQL OSS DDL."""
    s = stmt
    # Remove Postgres/MySQL CHECK constraints with regex or custom syntax that sqlite rejects
    s = re.sub(r"\bCHARACTER\s+SET\s+[A-Za-z0-9_]+\b", "", s, flags=re.I)
    s = re.sub(r"\bDEFAULT\s+CURRENT_TIMESTAMP\s+ON\s+UPDATE\s+CURRENT_TIMESTAMP\b", "DEFAULT CURRENT_TIMESTAMP", s, flags=re.I)
    s = re.sub(r"\bON\s+UPDATE\s+CURRENT_TIMESTAMP\b", "", s, flags=re.I)
    s = re.sub(r"\bGENERATED\s+ALWAYS\s+AS\s+IDENTITY\b", "", s, flags=re.I)
    s = re.sub(r"\bBIGINT\s+PRIMARY\s+KEY\b", "INTEGER PRIMARY KEY", s, flags=re.I)
    s = re.sub(r"\bDEFAULT\s+uuid_generate_v4\(\)", "DEFAULT ''", s, flags=re.I)
    s = re.sub(r"\bDEFAULT\s+timezone\([^)]*\)", "DEFAULT CURRENT_TIMESTAMP", s, flags=re.I)
    s = re.sub(r"\bDEFAULT\s+CURRENT_DATE\b", "DEFAULT ''", s, flags=re.I)
    s = re.sub(r"\bJSON\b", "TEXT", s, flags=re.I)
    s = re.sub(r"\bBYTEA\b", "BLOB", s, flags=re.I)
    s = re.sub(r"\bSMALLINT\b", "INTEGER", s, flags=re.I)
    s = re.sub(r"\bNUMERIC\(\d+(?:,\s*\d+)?\)", "REAL", s, flags=re.I)
    s = re.sub(r"\bDECIMAL\(\d+(?:,\s*\d+)?\)", "REAL", s, flags=re.I)
    s = re.sub(r"\bVARCHAR\(\d+\)", "TEXT", s, flags=re.I)
    s = re.sub(r"\bCHAR\(\d+\)", "TEXT", s, flags=re.I)
    s = re.sub(r"\bENUM\s*\([^)]*\)", "TEXT", s, flags=re.I)
    s = re.sub(r"\bDEFAULT\s+NULL\b", "DEFAULT NULL", s, flags=re.I)
    s = re.sub(r"\bREFERENCES\s+[`\"\[]?[A-Za-z0-9_]+[`\"\]]?(?:\s*\([^)]*\))?(?:\s+ON\s+(?:DELETE|UPDATE)\s+(?:CASCADE|SET\s+NULL|RESTRICT|NO\s+ACTION))*", "", s, flags=re.I)
    s = re.sub(r",\s*CONSTRAINT\s+[`\"\[]?[A-Za-z0-9_]+[`\"\]]?\s+FOREIGN\s+KEY\s*\([^)]*\)\s*[^,)]*", "", s, flags=re.I)
    s = re.sub(r",\s*FOREIGN\s+KEY\s*\([^)]*\)\s*[^,)]*", "", s, flags=re.I)
    s = re.sub(r",\s*CONSTRAINT\s+[`\"\[]?[A-Za-z0-9_]+[`\"\]]?\s+CHECK\s*\((?:[^()]|\([^()]*\))*\)", "", s, flags=re.I)
    s = re.sub(r"\bCHECK\s*\((?:[^()]|\([^()]*\))*\)", "", s, flags=re.I)
    s = re.sub(r",\s*UNIQUE\s+KEY\s+(?:[`\"\[]?[A-Za-z0-9_]+[`\"\]]?\s*)?\([^)]*\)", "", s, flags=re.I)
    s = re.sub(r",\s*FULLTEXT\s*(?:INDEX|KEY)?\s*(?:[`\"\[]?[A-Za-z0-9_]+[`\"\]]?\s*)?\([^)]*\)", "", s, flags=re.I)
    s = re.sub(r",\s*PRIMARY\s+KEY\s+USING\s+\w+\s*\(", ", PRIMARY KEY (", s, flags=re.I)
    s = re.sub(r"\s+WITH\s+TIME\s+ZONE\b", "", s, flags=re.I)
    s = re.sub(r"\s+WITHOUT\s+TIME\s+ZONE\b", "", s, flags=re.I)
    s = re.sub(r"(PRIMARY\s+KEY\s*\([^)]*\))\s*\)\s*,", r"\1,", s, flags=re.I)
    s = re.sub(r",\s*\)", "\n)", s)
    s = re.sub(r"\)\s*\)\s*\)\s*;", "));", s)
    return s.strip()


# ---------------------------------------------------------------------------
# Counterfactual Source Transformations
# ---------------------------------------------------------------------------

def mutate_once(code: str, old: str, new: str, *, occurrence: int = 1) -> str:
    """Apply a surgical 1-occurrence semantic mutation, failing loudly if `old` is absent."""
    idx = -1
    start = 0
    for _ in range(occurrence):
        idx = code.find(old, start)
        if idx < 0:
            raise ValueError(f"Mutation target not found (occ={occurrence}): {old!r}")
        start = idx + len(old)
    return code[:idx] + new + code[idx + len(old) :]


def replace_py_docstring(code: str, func_name: str, new_doc: str) -> str:
    """Replace or insert a docstring on `func_name` while leaving its body 100% intact."""
    tree = ast.parse(code)
    lines = code.splitlines(keepends=True)
    target: ast.FunctionDef | None = None
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == func_name:
            target = n
            break
    if target is None:
        raise ValueError(f"Function `{func_name}` not found in Python snippet")

    first_stmt = target.body[0]
    indent = " " * first_stmt.col_offset
    doc_lines = new_doc.strip("\n").splitlines()
    if len(doc_lines) == 1:
        formatted_doc = f'{indent}"""{doc_lines[0]}"""\n'
    else:
        inner = "\n".join((indent + ln if ln.strip() else "") for ln in doc_lines)
        formatted_doc = f'{indent}"""\n{inner}\n{indent}"""\n'

    has_doc = (
        isinstance(first_stmt, ast.Expr)
        and isinstance(first_stmt.value, ast.Constant)
        and isinstance(first_stmt.value.value, str)
    )
    if has_doc:
        s_idx = first_stmt.lineno - 1
        e_idx = first_stmt.end_lineno
        new_lines = lines[:s_idx] + [formatted_doc] + lines[e_idx:]
    else:
        s_idx = first_stmt.lineno - 1
        new_lines = lines[:s_idx] + [formatted_doc] + lines[s_idx:]
    out = "".join(new_lines)
    ast.parse(out)  # verify syntactically valid
    return out


def inject_py_dead_branch(code: str, func_name: str, dead_lines: list[str]) -> str:
    """Inject a syntactically valid unreachable branch + misleading comment after docstring."""
    tree = ast.parse(code)
    lines = code.splitlines(keepends=True)
    target: ast.FunctionDef | None = None
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == func_name:
            target = n
            break
    if target is None:
        raise ValueError(f"Function `{func_name}` not found in Python snippet")

    first_stmt = target.body[0]
    indent = " " * first_stmt.col_offset
    has_doc = (
        isinstance(first_stmt, ast.Expr)
        and isinstance(first_stmt.value, ast.Constant)
        and isinstance(first_stmt.value.value, str)
    )
    insert_at = first_stmt.end_lineno if has_doc else first_stmt.lineno - 1
    block = "".join((indent + ln + "\n") if ln.strip() else "\n" for ln in dead_lines)
    out = "".join(lines[:insert_at] + [block] + lines[insert_at:])
    ast.parse(out)
    return out


def rename_py_symbols(code: str, rename_map: dict[str, str], *, strip_docstring_of: str | None = None) -> str:
    """Scope-safely rename Python function/parameter/variable identifiers via token/AST rewrite."""
    import io
    import tokenize

    work = code
    if strip_docstring_of is not None:
        # Remove original docstring so the misleading identifier name is the primary surface cue
        tree = ast.parse(work)
        lines = work.splitlines(keepends=True)
        for n in tree.body:
            if isinstance(n, ast.FunctionDef) and n.name == strip_docstring_of:
                first_stmt = n.body[0]
                if (
                    isinstance(first_stmt, ast.Expr)
                    and isinstance(first_stmt.value, ast.Constant)
                    and isinstance(first_stmt.value.value, str)
                ):
                    work = "".join(lines[: first_stmt.lineno - 1] + lines[first_stmt.end_lineno :])
                break

    tokens = list(tokenize.generate_tokens(io.StringIO(work).readline))
    import_lines: set[int] = set()
    for node in ast.walk(ast.parse(work)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                import_lines.add(ln)

    new_tokens: list[tokenize.TokenInfo] = []
    for idx, tok in enumerate(tokens):
        if tok.type == tokenize.NAME and tok.string in rename_map and tok.start[0] not in import_lines:
            # Avoid renaming attribute access `.foo`
            prev_tok = tokens[idx - 1] if idx > 0 else None
            if prev_tok is not None and prev_tok.string == ".":
                new_tokens.append(tok)
                continue
            new_tokens.append(tok._replace(string=rename_map[tok.string]))
        else:
            new_tokens.append(tok)
    out = tokenize.untokenize(new_tokens)
    ast.parse(out)
    return out


# ---------------------------------------------------------------------------
# Native Execution Runners (python3, node, gcc, sqlite3)
# ---------------------------------------------------------------------------

def run_python_native(code: str, driver_expr: str, *, timeout_s: int = 10) -> Any:
    """Execute Python code + driver expression natively in a fresh `python3` subprocess."""
    script = (
        code
        + "\n\nimport json as _w29_json\n"
        + f"_w29_res = ({driver_expr})\n"
        + "print(_w29_json.dumps(_w29_res, sort_keys=True))\n"
    )
    cp = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"Native python3 execution failed:\nSTDERR: {cp.stderr}\nDRIVER: {driver_expr}")
    out = cp.stdout.strip().splitlines()[-1]
    return json.loads(out)


def run_node_native(code: str, driver_js: str, *, is_esm: bool = False, timeout_s: int = 10) -> Any:
    """Execute JavaScript code + driver natively in a fresh `node` subprocess."""
    with tempfile.TemporaryDirectory(prefix="w29a_js_") as td:
        ext = ".mjs" if is_esm else ".cjs"
        fpath = Path(td) / f"run{ext}"
        full = code + "\n\n" + driver_js + "\n"
        fpath.write_text(full, encoding="utf-8")
        cp = subprocess.run(
            ["node", str(fpath)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if cp.returncode != 0:
            raise RuntimeError(f"Native node execution failed:\nSTDERR: {cp.stderr}\nSTDOUT: {cp.stdout}")
        lines = [ln for ln in cp.stdout.strip().splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError("Native node execution produced empty stdout")
        return json.loads(lines[-1])


def run_c_native(c_code: str, main_c: str, *, extra_flags: list[str] | None = None, timeout_s: int = 15) -> Any:
    """Compile C code + harness with `gcc` and execute natively, returning parsed JSON."""
    with tempfile.TemporaryDirectory(prefix="w29a_c_") as td:
        src_path = Path(td) / "prog.c"
        bin_path = Path(td) / "prog"
        src_path.write_text(c_code + "\n\n" + main_c + "\n", encoding="utf-8")
        cmd = [
            "gcc",
            "-O1",
            "-std=c11",
            "-Wall",
            "-Wno-unused-function",
            "-Wno-unused-variable",
            "-Wno-sign-compare",
            str(src_path),
            "-o",
            str(bin_path),
            "-lm",
        ]
        if extra_flags:
            cmd.extend(extra_flags)
        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        if comp.returncode != 0:
            raise RuntimeError(f"Native gcc compilation failed:\n{comp.stderr}\n--- SOURCE ---\n{c_code[:1200]}")
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=timeout_s, check=False)
        if run.returncode != 0:
            raise RuntimeError(f"Native C binary exited {run.returncode}:\nSTDERR: {run.stderr}\nSTDOUT: {run.stdout}")
        lines = [ln for ln in run.stdout.strip().splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError("Native C binary produced empty stdout")
        return json.loads(lines[-1])


def run_sqlite_native(ddl_sql: str, seed_sql: str, query_sql: str, *, timeout_s: int = 10) -> Any:
    """Execute SQLite DDL + seed + query via native `sqlite3 -json :memory:` CLI."""
    sqlite_bin = shutil.which("sqlite3")
    if not sqlite_bin:
        raise RuntimeError("Native `sqlite3` binary not found on PATH")
    full_sql = f"{ddl_sql}\n\n{seed_sql}\n\n{query_sql}\n"
    cp = subprocess.run(
        [sqlite_bin, "-json", ":memory:"],
        input=full_sql,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"Native sqlite3 execution failed:\nSTDERR: {cp.stderr}\nSQL:\n{full_sql[:1200]}")
    out = cp.stdout.strip()
    if not out:
        return []
    return json.loads(out)


def strip_js_exports(code: str) -> str:
    """Convert ESM/CJS exports into plain top-level declarations for self-contained execution."""
    s = code
    s = re.sub(r"^\s*export\s+default\s+function\b", "function", s, flags=re.M)
    s = re.sub(r"^\s*export\s+function\b", "function", s, flags=re.M)
    s = re.sub(r"^\s*export\s+const\b", "const", s, flags=re.M)
    s = re.sub(r"^\s*export\s+let\b", "let", s, flags=re.M)
    s = re.sub(r"^\s*export\s+class\b", "class", s, flags=re.M)
    s = re.sub(r"^\s*export\s*\{[^}]*\}\s*;?\s*$", "", s, flags=re.M)
    s = re.sub(r"^\s*module\.exports\s*=\s*.*$", "", s, flags=re.M)
    return s.strip() + "\n"
