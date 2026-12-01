"""Wave 18: Natural Language Task Spec -> Structured Pseudocode Plan -> Live Verified Execution.

Core capabilities:
1. Deterministic Real-OSS AST -> Structured Pseudocode translator:
   - Python (`ast`)
   - JavaScript / TypeScript (`acorn` + `typescript` via `tools/ast-to-pseudocode.mjs`, with lexical fallback)
   - Compiled / polyglot fallback (C, C++, Java, Rust, WASM, SQL, Bash, Perl, Lua, Zig, etc.)
2. Credible Natural Language Specification extractor with Family-Shared Anti-Cheat Invariant:
   - Strictly derives the NL behavioral spec ONLY from source code + declared tools + docstrings
     (NEVER from concrete test `args`, `argv`, `stdin`, `initialWorld`, `fixture` responses, or outcomes).
   - Every counterfactual variant sharing a `family` or `sourceHash` receives the byte-identical NL spec body.
   - Optional offline family-shared distiller via `thinkingmachines/Inkling-2-Mini:peft:65536:free`.
   - Programmatic anti-cheat leakage auditor ensuring ZERO source code in student prompts.
3. Conversation & SFT/RL row builder emitting 100% flat semantic completions (`{"kind":"return"|"throw","value":...}`
   or `{"kind":"cli",...}`) while preserving the full underlying `task` for live ground-truth bridge grading.
4. Privileged Hidden-Source OPSD teacher prompt builder (`<source_oracle>` with hidden real-OSS source,
   pseudocode plan, and compact reference trace).
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Callable, Mapping, Sequence
import warnings


REPO_ROOT = Path(__file__).resolve().parents[2]
JS_AST_HELPER = REPO_ROOT / "tools" / "ast-to-pseudocode.mjs"
DEFAULT_DISTILL_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

CODE_BROWSE_TOOLS: frozenset[str] = frozenset({
    "code.load",
    "code.search",
    "code.list",
    "code.outline",
    "code.imports",
    "context.handover",
})

SIDE_EFFECT_PREFIXES: tuple[str, ...] = (
    "fs.", "http.", "kv.", "env.", "platform.", "console.", "browser.", "dom.",
    "db.", "sql.", "proc.", "process.", "net.", "os.", "pathlib.", "urllib.",
    "requests.", "subprocess.", "sqlite3.", "shutil.", "tempfile.", "socket.",
    "sys.stdout", "sys.stderr", "sys.stdin", "fetch", "open", "print",
)

SYNTHETIC_ORIGINS: frozenset[str] = frozenset({
    "authored-hard-effectful",
    "authored-effectful-workflow",
    "authored-long-program",
    "authored-hard-task",
    "synthetic",
    "synthetic-toy",
})

SYNTHETIC_FAMILY_PREFIXES: tuple[str, ...] = (
    "authored-",
    "synthetic-",
    "toy-",
    "w4js-search",
    "w4py-search",
    "w6js-search",
    "w6py-search",
    "w6js-alias",
    "w6py-alias",
    "frontend/",
    "lc65k-fe",
)

SPEC_TO_EXEC_SYSTEM_PROMPT = (
    "Execute the task described in the Natural Language Task Specification directly and accurately.\n"
    "- You are NOT given source code; rely strictly on the specification, runtime inputs, initial world state, "
    "and declared tools.\n"
    "- Inside your reasoning, first plan the execution step-by-step as concise structured pseudocode under a "
    "`### Pseudocode Plan` heading (capturing branches, loops, state updates, error checks, and every external "
    "tool/side-effect call), then track execution state under `### Execution` as tool observations arrive.\n"
    "- Invoke all required external side-effect tools in valid causal order using only declared tools; never "
    "invoke undeclared tools or external shells.\n"
    "- When execution finishes, end with exactly one fenced JSON completion object:\n"
    "  - For function calls: `{\"kind\":\"return\",\"value\":...}` or `{\"kind\":\"throw\",\"value\":...}` "
    "(flat semantic JSON value, no `$ref`).\n"
    "  - For CLI invocations: `{\"kind\":\"cli\",\"exitCode\":0,\"stdout\":\"...\",\"stderr\":\"...\"}`."
)

SPEC_SECTION_HEADER = "### Task Specification"


# ---------------------------------------------------------------------------
# Basic provenance & source extraction helpers
# ---------------------------------------------------------------------------

def normalize_language(row_or_task: Mapping[str, Any]) -> str:
    task = row_or_task.get("task") if isinstance(row_or_task.get("task"), Mapping) else row_or_task
    meta = {
        **(task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}),
        **(row_or_task.get("metadata") if isinstance(row_or_task.get("metadata"), Mapping) else {}),
    }
    raw = (
        row_or_task.get("language")
        or task.get("language")
        or meta.get("language")
        or "js"
    )
    lang = str(raw).strip().lower()
    aliases = {
        "javascript": "js",
        "typescript": "ts",
        "python": "py",
        "python3": "py",
        "c++": "cpp",
        "rs": "rust",
    }
    return aliases.get(lang, lang or "js")


def is_real_oss_row(row: Mapping[str, Any]) -> bool:
    """Strictly allow real open-source programs only; exclude authored/synthetic rows."""
    task = row.get("task") if isinstance(row.get("task"), Mapping) else {}
    meta = {
        **(task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}),
        **(row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}),
    }
    origin = str(meta.get("sourceOrigin") or task.get("sourceOrigin") or "").strip().lower()
    if origin in SYNTHETIC_ORIGINS or origin.startswith("authored-") or origin.startswith("synthetic"):
        return False
    if meta.get("synthetic") is True or meta.get("real_oss") is False:
        return False
    family = str(row.get("family") or task.get("family") or "").strip().lower()
    row_id = str(row.get("id") or task.get("id") or "").strip().lower()
    if any(family.startswith(p) or row_id.startswith(p) for p in SYNTHETIC_FAMILY_PREFIXES):
        return False
    if "authored" in family or "synthetic" in family:
        return False
    # Require positive OSS provenance signal when sourceOrigin is missing/unknown.
    if not origin or origin == "unknown":
        has_oss_marker = bool(
            meta.get("real_oss") is True
            or meta.get("realOss") is True
            or meta.get("oss_repo")
            or meta.get("oss_url")
            or meta.get("repo")
            or meta.get("repository")
            or meta.get("package")
            or meta.get("github")
            or meta.get("upstreamSymbol")
            or str(meta.get("origin") or "").startswith(("github:", "playwright-core/", "npm:", "pypi:"))
            or "oss" in family
            or "real-webp" in family
            or "real-oss" in (meta.get("features") or [])
            or any(family.startswith(p) for p in ("multifile-js/", "lc65k-oss/", "stateful-oss-", "w4py-cli-", "w4js-cli-", "wave12a-oss-", "wave14-osswasm-"))
        )
        if not has_oss_marker:
            return False
    return True


def _is_vendor_file_path(fname: str, content: str) -> bool:
    low = str(fname or "").lower()
    if any(seg in low for seg in ("vendor/", "/vendor/", "node_modules/", "third_party/", "org/")):
        return True
    if low.startswith("lib/") and len(content) > 6000:
        return True
    return False


def extract_source_text(task: Mapping[str, Any], *, prefer_entry_file: bool = True) -> str:
    """Return primary source code text for a single-file, multi-file, or SQL task."""
    files_map = task.get("files")
    src = task.get("source")
    if isinstance(files_map, Mapping) and len(files_map) > 1:
        files = files_map
    elif isinstance(src, str) and src.strip():
        return src
    elif isinstance(src, Mapping):
        files = src
    elif isinstance(files_map, Mapping):
        files = files_map
    else:
        query = task.get("query")
        if isinstance(query, str) and query.strip():
            return query.strip()
        return ""
    entry_file = task.get("entryFile")
    parts: list[str] = []
    if prefer_entry_file and isinstance(entry_file, str) and entry_file in files:
        content = files[entry_file]
        if isinstance(content, str) and content.strip():
            parts.append(f"// file: {entry_file}\n{content}" if len(files) > 1 else content)
    non_vendor: list[str] = []
    vendor: list[str] = []
    for fname in sorted(files.keys()):
        if prefer_entry_file and fname == entry_file:
            continue
        content = files[fname]
        if not isinstance(content, str) or not content.strip():
            continue
        if _is_vendor_file_path(fname, content):
            vendor.append(fname)
        else:
            non_vendor.append(fname)
    for fname in non_vendor + vendor:
        content = files[fname]
        parts.append(f"// file: {fname}\n{content}" if len(files) > 1 else content)
    return "\n\n".join(parts)


def extract_distill_source_text(task: Mapping[str, Any], *, max_chars: int = 9500) -> str:
    """Return source text for offline NL spec distillation (entry + app files first, SQL DDL + query, NEVER fixture rows)."""
    lang = normalize_language(task)
    if lang == "sql":
        parts: list[str] = []
        schema = str(task.get("schema") or "").strip()
        query = str(task.get("query") or "").strip()
        world_mode = str(task.get("worldMode") or "readonly").strip().lower()
        ordered = bool(task.get("ordered", True))
        parts.append(f"SQL worldMode: {world_mode} (ordered={ordered})")
        if schema:
            parts.append(f"Database Schema (DDL):\n{schema}")
        if query:
            parts.append(f"SQL Query / Transaction:\n{query}")
        return "\n\n".join(parts)

    files_map = task.get("files")
    if isinstance(files_map, Mapping) and len(files_map) > 1:
        entry_file = task.get("entryFile")
        app_parts: list[str] = []
        vendor_names: list[str] = []
        if isinstance(entry_file, str) and entry_file in files_map:
            content = files_map[entry_file]
            if isinstance(content, str) and content.strip():
                app_parts.append(f"// file: {entry_file}\n{content}")
        for fname in sorted(files_map.keys()):
            if fname == entry_file:
                continue
            content = files_map[fname]
            if not isinstance(content, str) or not content.strip():
                continue
            if _is_vendor_file_path(fname, content):
                vendor_names.append(fname)
            else:
                app_parts.append(f"// file: {fname}\n{content}")
        if app_parts:
            combined = "\n\n".join(app_parts)
            if vendor_names:
                combined += f"\n\n// Vendored OSS library files available: {', '.join(vendor_names[:12])}"
            if len(combined) <= max_chars:
                return combined
            return combined[: max_chars - 36].rstrip() + "\n... (remaining source omitted) ..."

    full = extract_source_text(task, prefer_entry_file=True)
    if len(full) <= max_chars:
        return full
    return _clip_middle(full, max_chars)


_IMPORT_ENV_TRAPS: frozenset[str] = frozenset({
    "WCWIDTH_PYTHON",
    "FALCON_CUSTOM_HTTP_METHODS",
    "FALCON_DECORATE_ON_REQUEST",
    "PYRSISTENT_NO_C_EXTENSION",
})


def is_unfair_spec_to_exec_wrapper(row: Mapping[str, Any]) -> bool:
    """Return True if a row is a harvested unit-test wrapper or has un-inferrable import-time env traps."""
    task = row.get("task") if isinstance(row.get("task"), Mapping) else {}
    rid = str(row.get("id") or task.get("id") or "")
    fam = str(row.get("family") or task.get("family") or "")
    if "-ut-" in rid or ":ut:" in fam or "-ut-" in fam:
        return True
    src = extract_source_text(task)
    if "def run(pos_args, kw_args):" in src or "def run(pos_args,kw_args):" in src:
        return True
    # Check for hidden library-import env.get traps on non-stateful rows
    if str(task.get("worldMode") or "").strip().lower() != "stateful":
        calls = (task.get("fixture") or {}).get("calls") or []
        for c in calls:
            if not isinstance(c, Mapping):
                continue
            op = str(c.get("operation") or c.get("name") or "")
            args = c.get("arguments") or c.get("args") or []
            if op == "env.get" and args and str(args[0]) in _IMPORT_ENV_TRAPS:
                return True
        for msg in row.get("messages") or []:
            if not isinstance(msg, Mapping) or msg.get("role") != "assistant":
                continue
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                if str(fn.get("name") or "") == "env.get":
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, str) and any(k in raw_args for k in _IMPORT_ENV_TRAPS):
                        return True
    return False


def _collect_used_external_ops(
    task: Mapping[str, Any],
    messages: Sequence[Mapping[str, Any]] | None = None,
) -> set[str]:
    """Collect the set of non-code-browsing external tool names actually used by a task/conversation."""
    used: set[str] = set()
    calls = (task.get("fixture") or {}).get("calls") or []
    for c in calls:
        if isinstance(c, Mapping):
            op = str(c.get("operation") or c.get("name") or "").strip()
            if op and op not in CODE_BROWSE_TOOLS:
                used.add(op)
    for msg in messages or []:
        if not isinstance(msg, Mapping) or msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, Mapping):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
            op = str(fn.get("name") or "").strip()
            if op and op not in CODE_BROWSE_TOOLS:
                used.add(op)
    return used


def prune_scripted_tool_declarations(
    tool_declarations: Sequence[Mapping[str, Any]],
    task: Mapping[str, Any],
    messages: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """On non-stateful scripted tasks, keep ONLY declared tools actually invoked by the task.

    Stateful tasks (`worldMode == "stateful"`) natively answer read probes such as `fs.exists`
    live via `StatefulVirtualWorld`, so their full filtered tool set is preserved.
    """
    filtered = filter_spec_to_exec_tools(tool_declarations)
    if str(task.get("worldMode") or "").strip().lower() == "stateful":
        return filtered
    used_ops = _collect_used_external_ops(task, messages)
    if not used_ops:
        return []
    return [
        t for t in filtered
        if str((t.get("function") if isinstance(t.get("function"), Mapping) else t).get("name") or "") in used_ops
    ]


def is_spec_to_exec_row(row_or_task: Mapping[str, Any] | None) -> bool:
    """Return True if a row or task is marked as `spec_to_exec`."""
    if not isinstance(row_or_task, Mapping):
        return False
    meta = row_or_task.get("metadata") if isinstance(row_or_task.get("metadata"), Mapping) else {}
    task = row_or_task.get("task") if isinstance(row_or_task.get("task"), Mapping) else {}
    task_meta = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    if meta.get("taskMode") == "spec_to_exec" or task_meta.get("taskMode") == "spec_to_exec":
        return True
    if bool(meta.get("specToExec")) or bool(task_meta.get("specToExec")):
        return True
    if row_or_task.get("taskMode") == "spec_to_exec" or task.get("taskMode") == "spec_to_exec":
        return True
    return False


def spec_hash(spec_body: str) -> str:
    normalized = str(spec_body).replace("\r\n", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _clip_middle(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    marker = "\n... (truncated) ...\n"
    keep = max(64, max_chars - len(marker))
    head = keep // 2
    tail = keep - head
    return text[:head].rstrip() + marker + text[-tail:].lstrip()


def _compact_inline(text: str, max_len: int = 120) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 3] + "..."


def _is_side_effect_callee(callee: str, declared_tools: set[str]) -> bool:
    if not callee:
        return False
    if callee in declared_tools:
        return True
    return any(
        callee == p.rstrip(".") or callee.startswith(p) or ("." + p) in callee
        for p in SIDE_EFFECT_PREFIXES
    )


# ---------------------------------------------------------------------------
# 1. Deterministic Real-OSS AST -> Structured Pseudocode Translator
# ---------------------------------------------------------------------------

def _py_expr(node: ast.AST | None, max_len: int = 110) -> str:
    if node is None:
        return ""
    try:
        return _compact_inline(ast.unparse(node), max_len)
    except Exception:
        return type(node).__name__


def _py_walk_stmts(
    stmts: Sequence[ast.stmt],
    lines: list[str],
    indent: int,
    declared_tools: set[str],
    max_lines: int,
) -> None:
    pad = "  " * indent

    def push(text: str) -> None:
        if len(lines) < max_lines:
            lines.append(pad + text)

    for stmt in stmts:
        if len(lines) >= max_lines:
            return
        if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Pass)):
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args_str = _py_expr(stmt.args, 90)
            pref = "ASYNC PROCEDURE" if isinstance(stmt, ast.AsyncFunctionDef) else "PROCEDURE"
            push(f"{pref} {stmt.name}({args_str}):")
            body = list(stmt.body)
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                body = body[1:]
            _py_walk_stmts(body, lines, indent + 1, declared_tools, max_lines)
        elif isinstance(stmt, ast.ClassDef):
            bases = ", ".join(_py_expr(b, 40) for b in stmt.bases)
            push(f"CLASS {stmt.name}" + (f"({bases}):" if bases else ":"))
            body = list(stmt.body)
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                body = body[1:]
            _py_walk_stmts(body, lines, indent + 1, declared_tools, max_lines)
        elif isinstance(stmt, ast.Assign):
            targets = " = ".join(_py_expr(t, 60) for t in stmt.targets)
            rhs = _py_expr(stmt.value, 110)
            val = stmt.value.value if isinstance(stmt.value, ast.Await) else stmt.value
            if isinstance(val, ast.Call) and _is_side_effect_callee(_py_expr(val.func, 60), declared_tools):
                push(f"SET {targets} = CALL {rhs}")
            else:
                push(f"SET {targets} = {rhs}")
        elif isinstance(stmt, ast.AnnAssign):
            target = _py_expr(stmt.target, 60)
            if stmt.value is not None:
                rhs = _py_expr(stmt.value, 110)
                val = stmt.value.value if isinstance(stmt.value, ast.Await) else stmt.value
                if isinstance(val, ast.Call) and _is_side_effect_callee(_py_expr(val.func, 60), declared_tools):
                    push(f"SET {target} = CALL {rhs}")
                else:
                    push(f"SET {target} = {rhs}")
        elif isinstance(stmt, ast.AugAssign):
            op_map = {
                ast.Add: "+=", ast.Sub: "-=", ast.Mult: "*=", ast.Div: "/=",
                ast.FloorDiv: "//=", ast.Mod: "%=", ast.BitOr: "|=",
                ast.BitAnd: "&=", ast.BitXor: "^=", ast.LShift: "<<=", ast.RShift: ">>=",
            }
            op = op_map.get(type(stmt.op), "op=")
            push(f"UPDATE {_py_expr(stmt.target, 60)} {op} {_py_expr(stmt.value, 90)}")
        elif isinstance(stmt, ast.If):
            push(f"IF {_py_expr(stmt.test, 100)}:")
            _py_walk_stmts(stmt.body, lines, indent + 1, declared_tools, max_lines)
            orelse = stmt.orelse
            while len(orelse) == 1 and isinstance(orelse[0], ast.If):
                el = orelse[0]
                push(f"ELIF {_py_expr(el.test, 100)}:")
                _py_walk_stmts(el.body, lines, indent + 1, declared_tools, max_lines)
                orelse = el.orelse
            if orelse:
                push("ELSE:")
                _py_walk_stmts(orelse, lines, indent + 1, declared_tools, max_lines)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            pref = "ASYNC FOR" if isinstance(stmt, ast.AsyncFor) else "FOR"
            push(f"{pref} {_py_expr(stmt.target, 50)} IN {_py_expr(stmt.iter, 80)}:")
            _py_walk_stmts(stmt.body, lines, indent + 1, declared_tools, max_lines)
            if stmt.orelse:
                push("ELSE (no break):")
                _py_walk_stmts(stmt.orelse, lines, indent + 1, declared_tools, max_lines)
        elif isinstance(stmt, ast.While):
            push(f"WHILE {_py_expr(stmt.test, 100)}:")
            _py_walk_stmts(stmt.body, lines, indent + 1, declared_tools, max_lines)
        elif isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):
            push("TRY:")
            _py_walk_stmts(stmt.body, lines, indent + 1, declared_tools, max_lines)
            for handler in stmt.handlers:
                exc_t = _py_expr(handler.type, 50) if handler.type else "Exception"
                as_name = f" AS {handler.name}" if handler.name else ""
                push(f"CATCH {exc_t}{as_name}:")
                _py_walk_stmts(handler.body, lines, indent + 1, declared_tools, max_lines)
            if stmt.orelse:
                push("ELSE (no exception):")
                _py_walk_stmts(stmt.orelse, lines, indent + 1, declared_tools, max_lines)
            if stmt.finalbody:
                push("FINALLY:")
                _py_walk_stmts(stmt.finalbody, lines, indent + 1, declared_tools, max_lines)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            items = ", ".join(
                _py_expr(it.context_expr, 70)
                + (f" AS {_py_expr(it.optional_vars, 30)}" if it.optional_vars else "")
                for it in stmt.items
            )
            push(f"WITH {items}:")
            _py_walk_stmts(stmt.body, lines, indent + 1, declared_tools, max_lines)
        elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
            push(f"MATCH {_py_expr(stmt.subject, 80)}:")
            for case in stmt.cases:
                if len(lines) >= max_lines:
                    break
                pat = _py_expr(case.pattern, 60)
                guard = f" IF {_py_expr(case.guard, 50)}" if case.guard else ""
                lines.append("  " * (indent + 1) + f"CASE {pat}{guard}:")
                _py_walk_stmts(case.body, lines, indent + 2, declared_tools, max_lines)
        elif isinstance(stmt, ast.Return):
            push(f"RETURN {_py_expr(stmt.value, 110)}" if stmt.value is not None else "RETURN None")
        elif isinstance(stmt, ast.Raise):
            exc_s = _py_expr(stmt.exc, 100) if stmt.exc else ""
            push(f"RAISE {exc_s}".strip())
        elif isinstance(stmt, ast.Assert):
            msg_s = f", {_py_expr(stmt.msg, 60)}" if stmt.msg else ""
            push(f"ASSERT {_py_expr(stmt.test, 90)}{msg_s}")
        elif isinstance(stmt, ast.Delete):
            push(f"DELETE {', '.join(_py_expr(t, 50) for t in stmt.targets)}")
        elif isinstance(stmt, ast.Break):
            push("BREAK")
        elif isinstance(stmt, ast.Continue):
            push("CONTINUE")
        elif isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            val = stmt.value.value if isinstance(stmt.value, ast.Await) else stmt.value
            expr_s = _py_expr(stmt.value, 110)
            if isinstance(val, ast.Call) and _is_side_effect_callee(_py_expr(val.func, 60), declared_tools):
                push(f"CALL {expr_s}")
            else:
                push(f"DO {expr_s}")


def _safe_ast_parse(source: str) -> ast.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source)


def python_ast_to_pseudocode(
    source: str,
    *,
    entry: str | None = None,
    declared_tools: Sequence[str] | None = None,
    max_chars: int = 3500,
) -> str:
    """Deterministically translate Python source AST into concise structured pseudocode."""
    tools = set(declared_tools or [])
    try:
        tree = _safe_ast_parse(source)
    except SyntaxError:
        return polyglot_to_pseudocode(source, language="py", entry=entry, declared_tools=tools, max_chars=max_chars)

    body = list(tree.body)
    ordered: list[ast.stmt] = []
    if entry:
        base_entry = entry.split(".")[-1]
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and stmt.name in (entry, base_entry):
                ordered.append(stmt)
    for stmt in body:
        if stmt not in ordered:
            ordered.append(stmt)

    max_lines = max(24, min(200, max_chars // 28))
    lines: list[str] = []
    _py_walk_stmts(ordered, lines, 0, tools, max_lines)
    result = "\n".join(lines).strip()
    if not result:
        result = "PROCEDURE main():\n  RETURN None"
    if len(result) > max_chars:
        result = result[: max_chars - 24].rstrip() + "\n... (plan truncated)"
    return result


def batch_js_ts_ast_to_pseudocode(
    items: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Batch-translate JS/TS sources via `tools/ast-to-pseudocode.mjs` (`acorn` + `typescript`)."""
    if not items:
        return []
    if JS_AST_HELPER.is_file():
        payload_lines = [
            json.dumps({
                "source": str(it.get("source") or ""),
                "language": str(it.get("language") or "js"),
                "entry": it.get("entry"),
                "declaredTools": list(it.get("declaredTools") or []),
                "maxChars": int(it.get("maxChars") or 3500),
            }, ensure_ascii=False)
            for it in items
        ]
        try:
            proc = subprocess.run(
                ["node", str(JS_AST_HELPER), "--batch"],
                input="\n".join(payload_lines) + "\n",
                text=True,
                capture_output=True,
                timeout=max(30, min(180, len(items) // 5 + 30)),
                cwd=str(REPO_ROOT),
                check=False,
            )
            if proc.returncode == 0:
                out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
                if len(out_lines) == len(items):
                    results: list[str] = []
                    for it, ln in zip(items, out_lines):
                        try:
                            parsed = json.loads(ln)
                        except Exception:
                            parsed = {}
                        pc = str(parsed.get("pseudocode") or "").strip()
                        if pc:
                            results.append(pc)
                        else:
                            results.append(polyglot_to_pseudocode(
                                str(it.get("source") or ""),
                                language=str(it.get("language") or "js"),
                                entry=it.get("entry"),
                                declared_tools=it.get("declaredTools"),
                                max_chars=int(it.get("maxChars") or 3500),
                            ))
                    return results
        except (OSError, subprocess.TimeoutExpired):
            pass

    return [
        polyglot_to_pseudocode(
            str(it.get("source") or ""),
            language=str(it.get("language") or "js"),
            entry=it.get("entry"),
            declared_tools=it.get("declaredTools"),
            max_chars=int(it.get("maxChars") or 3500),
        )
        for it in items
    ]


def js_ts_ast_to_pseudocode(
    source: str,
    *,
    language: str = "js",
    entry: str | None = None,
    declared_tools: Sequence[str] | None = None,
    max_chars: int = 3500,
) -> str:
    """Translate a single JS or TS source into structured pseudocode via `acorn`/`typescript`."""
    return batch_js_ts_ast_to_pseudocode([{
        "source": source,
        "language": language,
        "entry": entry,
        "declaredTools": list(declared_tools or []),
        "maxChars": max_chars,
    }])[0]


def _strip_outer_parens(text: str) -> str:
    s = str(text or "").strip()
    if len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        return s[1:-1].strip()
    return s


def polyglot_to_pseudocode(
    source: str,
    *,
    language: str = "c",
    entry: str | None = None,
    declared_tools: Sequence[str] | None = None,
    max_chars: int = 3500,
) -> str:
    """Lexical block-structure pseudocode translator for C/C++/Java/Rust/WASM/SQL/polyglot fallback."""
    lang_low = str(language or "").strip().lower()
    if lang_low == "sql":
        stmts = [s.strip() for s in str(source or "").split(";") if s.strip()]
        sql_lines: list[str] = ["PROCEDURE execute_sql_task():"]
        has_dml = False
        for idx, stmt in enumerate(stmts, 1):
            compact = _compact_inline(stmt, 120)
            upper = compact.upper()
            if upper.startswith(("INSERT", "UPDATE", "DELETE", "CREATE", "DROP", "ALTER")):
                has_dml = True
                kind = upper.split()[0]
                sql_lines.append(f"  STEP {idx} ({kind} mutation): apply data change on target table")
            elif upper.startswith(("WITH", "SELECT")):
                sql_lines.append(f"  STEP {idx} (QUERY): scan/join referenced tables, filter rows, aggregate/rank, and sort output")
            else:
                sql_lines.append(f"  STEP {idx}: execute database statement")
        if has_dml:
            sql_lines.append("  RETURN {columns, rows, mutatedTables}")
        else:
            sql_lines.append("  RETURN {columns, rows}")
        res = "\n".join(sql_lines)
        return res[:max_chars]

    tools = set(declared_tools or [])
    max_lines = max(24, min(180, max_chars // 28))
    lines: list[str] = []
    indent = 0
    in_block_comment = False

    io_call_re = re.compile(
        r"\b(printf|fprintf|snprintf|puts|fopen|fread|fwrite|fgets|fputs|getenv|read|write|open|"
        r"println!|eprintln!|format!|std::fs::\w+|std::env::\w+|System\.out\.\w+|System\.err\.\w+|"
        r"fs\.\w+|http\.\w+|kv\.\w+|env\.\w+|platform\.\w+|console\.\w+|fetch|print)\s*\("
    )
    fn_re = re.compile(
        r"^(?:(?:pub(?:\([^)]*\))?|export|default|async|static|inline|extern|const|virtual|public|private|protected|final)\s+)*"
        r"(?:fn|function|func|def|(?:unsigned\s+|signed\s+|struct\s+|const\s+)?[A-Za-z_][\w:<>\*\[\]&]*)\s+"
        r"([A-Za-z_][\w]*)\s*\(([^)]*)\)"
    )

    for raw in str(source or "").splitlines():
        if len(lines) >= max_lines:
            break
        line = raw.strip()
        if not line:
            continue
        if in_block_comment:
            if "*/" in line:
                in_block_comment = False
            continue
        if line.startswith("/*"):
            if "*/" not in line:
                in_block_comment = True
            continue
        if line.startswith(("//", "#", "--", ";;", "import ", "using ", "package ", "#include")):
            continue

        leading_closes = 0
        while line.startswith("}"):
            leading_closes += 1
            line = line[1:].strip()
        indent = max(0, indent - leading_closes)
        if not line:
            continue

        opens_block = line.endswith("{") or line.endswith(":")
        clean = line.rstrip("{").rstrip(";").strip()
        pad = "  " * indent

        if re.match(r"^else\s+if\b", clean):
            cond = _strip_outer_parens(re.sub(r"^else\s+if\s*", "", clean))
            lines.append(f"{pad}ELIF {_compact_inline(cond, 95)}:")
        elif re.match(r"^if\b", clean):
            cond = _strip_outer_parens(re.sub(r"^if\s*", "", clean))
            lines.append(f"{pad}IF {_compact_inline(cond, 95)}:")
        elif re.match(r"^else\b", clean):
            lines.append(f"{pad}ELSE:")
        elif re.match(r"^for\b", clean):
            body = _strip_outer_parens(re.sub(r"^for\s*", "", clean))
            lines.append(f"{pad}FOR {_compact_inline(body, 95)}:")
        elif re.match(r"^while\b", clean):
            cond = _strip_outer_parens(re.sub(r"^while\s*", "", clean))
            lines.append(f"{pad}WHILE {_compact_inline(cond, 95)}:")
        elif re.match(r"^(?:switch|match)\b", clean):
            expr = _strip_outer_parens(re.sub(r"^(?:switch|match)\s*", "", clean))
            lines.append(f"{pad}SWITCH {_compact_inline(expr, 90)}:")
        elif re.match(r"^try\b", clean):
            lines.append(f"{pad}TRY:")
        elif re.match(r"^catch\b", clean):
            lines.append(f"{pad}CATCH {_compact_inline(clean[5:].strip(), 70)}:")
        elif re.match(r"^return\b", clean):
            val = clean[6:].strip()
            lines.append(f"{pad}RETURN {_compact_inline(val, 100)}" if val else f"{pad}RETURN")
        elif re.match(r"^(?:throw|raise|panic!)\b", clean):
            lines.append(f"{pad}THROW {_compact_inline(clean, 100)}")
        elif opens_block and fn_re.match(clean):
            m = fn_re.match(clean)
            assert m is not None
            lines.append(f"{pad}PROCEDURE {m.group(1)}({_compact_inline(m.group(2), 70)}):")
        elif io_call_re.search(clean) or any(t in clean for t in tools):
            lines.append(f"{pad}CALL {_compact_inline(clean, 105)}")
        elif "=" in clean and not clean.startswith(("==", "!=")):
            lines.append(f"{pad}SET {_compact_inline(clean, 105)}")
        elif opens_block:
            lines.append(f"{pad}{_compact_inline(clean, 100)}:")
        else:
            lines.append(f"{pad}DO {_compact_inline(clean, 105)}")

        open_braces = raw.count("{") - raw.count("}")
        if opens_block and open_braces <= 0 and line.endswith("{"):
            indent = min(8, indent + 1)
        elif open_braces > 0:
            indent = min(8, indent + open_braces)
        elif open_braces < 0:
            indent = max(0, indent + open_braces + leading_closes)

    result = "\n".join(lines).strip()
    if not result:
        header = f"PROCEDURE {entry or 'main'}():"
        result = f"{header}\n  EXECUTE {language} task according to specification"
    if len(result) > max_chars:
        result = result[: max_chars - 24].rstrip() + "\n... (plan truncated)"
    return result


_HARNESS_CALL_REWRITES: tuple[tuple[str, str], ...] = (
    (r"\b(?:host::|host_|host\.|Host\.)fs_?[Rr]ead_?[Tt]ext\b", "fs.readText"),
    (r"\b(?:host::|host_|host\.|Host\.)fs_?[Ww]rite_?[Tt]ext\b", "fs.writeText"),
    (r"\b(?:host::|host_|host\.|Host\.)fs_?[Aa]ppend_?[Tt]ext\b", "fs.appendText"),
    (r"\b(?:host::|host_|host\.|Host\.)fs_?[Ee]xists\b", "fs.exists"),
    (r"\b(?:host::|host_|host\.|Host\.)fs_?[Rr]eaddir\b", "fs.readdir"),
    (r"\b(?:host::|host_|host\.|Host\.)fs_?[Uu]nlink\b", "fs.unlink"),
    (r"\b(?:host::|host_|host\.|Host\.)env_?[Gg]et\b", "env.get"),
    (r"\b(?:host::|host_|host\.|Host\.)env_?[Hh]as\b", "env.has"),
    (r"\b(?:host::|host_|host\.|Host\.)kv_?[Gg]et\b", "kv.get"),
    (r"\b(?:host::|host_|host\.|Host\.)kv_?[Ss]et\b", "kv.set"),
    (r"\b(?:host::|host_|host\.|Host\.)kv_?[Dd]elete\b", "kv.delete"),
    (r"\b(?:host::|host_|host\.|Host\.)kv_?[Hh]as\b", "kv.has"),
    (r"\b(?:host::|host_|host\.|Host\.)http_?[Rr]equest\b", "http.request"),
    (r"\b(?:host::|host_|host\.|Host\.)log\b", "platform.log"),
    (r"\bkv_get\b", "kv.get"),
    (r"\bkv_set\b", "kv.set"),
    (r"\bfs_read_text\b", "fs.readText"),
    (r"\bfs_write_text\b", "fs.writeText"),
    (r"\bfs_read\b", "fs.readText"),
    (r"\bfs_write\b", "fs.writeText"),
    (r"\bfs_exists\b", "fs.exists"),
    (r"\bfs_unlink\b", "fs.unlink"),
    (r"\benv_get\b", "env.get"),
)


def _canonicalize_harness_calls(text: str) -> str:
    s = str(text or "")
    for pat, repl in _HARNESS_CALL_REWRITES:
        s = re.sub(pat, repl, s)
    return s


def clean_pseudocode_plan(pseudocode: str, *, max_chars: int = 3500) -> str:
    """Strip harness/type boilerplate (`__loadMod`, TS `as ...` casts, C/C++/Java types) into clean algorithmic pseudocode."""
    cleaned_lines: list[str] = []
    for raw in str(pseudocode or "").splitlines():
        if not raw.strip():
            continue
        indent = raw[: len(raw) - len(raw.lstrip(" "))]
        body = raw.strip()

        # Drop pure harness / C buffer-declaration boilerplate
        if "__loadMod(" in body or "__harvestTarget" in body:
            continue
        if re.match(r"^(?:DO|SET)\s+(?:const\s+)?(?:char|unsigned\s+char|struct\s+\w+|int|size_t|uint\d+_t)\s+\*?\w+\s*(?:\[[^\]]*\])?(?:\s*,\s*\*?\w+\s*(?:\[[^\]]*\])?)*$", body):
            continue
        if re.match(r"^public\s+class\s+\w+\s*:$", body):
            continue

        body = _canonicalize_harness_calls(body)

        # Clean TypeScript type casts (`as unknown as ...`, `as Record<...>`, `as Array<...>`, `as string`, etc.)
        body = re.sub(r"\s+as\s+unknown\s+as\s+[A-Za-z_][\w<>,\s\[\]\|\&\.\?]*", "", body)
        body = re.sub(r"\s+as\s+(?:Record|Array|Readonly|Partial|SpecsOutput|ValidatorSpec|Map|Set|Promise)<[^>]+>", "", body)
        body = re.sub(r"\s+as\s+(?:string|number|boolean|any|unknown|const|object|never)\b", "", body)

        # Clean C++/Java/Rust type noise in SET / DO / PROCEDURE
        body = re.sub(r"\bstd::(?:string|vector|map|unordered_map|optional|size_t)\b", "", body)
        body = re.sub(r"\bstd::cout\s*<<\s*", "PRINT ", body)
        body = re.sub(r"\bstd::cerr\s*<<\s*", "PRINT_ERR ", body)
        body = re.sub(r"\bstd::endl\b", "", body)
        if body.startswith(("PRINT ", "PRINT_ERR ", "DO PRINT ")):
            body = re.sub(r"\s*<<\s*", " + ", body)
        body = re.sub(r"\b([A-Za-z_]\w*)::([A-Za-z_]\w*)", r"\1.\2", body)
        body = re.sub(r"\bSystem\.out\.println\((.*)\)$", r"PRINT \1", body)
        body = re.sub(r"\bprintln!\((.*)\)$", r"PRINT \1", body)
        body = re.sub(r"\.value_or\(([^)]*)\)", r" or \1", body)
        body = re.sub(r"\b(SET|DO)\s+(?:const\s+)?(?:auto|size_t|int|long|double|float|bool|char\s*\*|char|String|JSONArray|JSONObject|var|let\s+mut|let|final\s+\w+)\s+(\w+)\s*\[\s*\d+\s*\]", r"\1 \2", body)
        body = re.sub(r"\b(SET|DO)\s+(?:const\s+)?(?:auto|size_t|int|long|double|float|bool|char\s*\*|String|JSONArray|JSONObject|var|let\s+mut|let|final\s+\w+)\s+", r"\1 ", body)
        body = re.sub(r"\bFOR\s+(?:size_t|int|long|let|var|auto)\s+", "FOR ", body)
        body = re.sub(r"\bPROCEDURE\s+main\((?:void|String\[\]\s+args|int\s+argc,\s*char\s*\*\*argv)\):", "PROCEDURE main():", body)
        body = re.sub(r"^DO\s+(fs\.\w+|kv\.\w+|env\.\w+|http\.\w+|platform\.\w+)\(", r"CALL \1(", body)
        body = re.sub(r"^DO\s+PRINT\b", "PRINT", body)
        body = re.sub(r"^SET\s+(\w+)\s*=\s*(fs\.\w+|kv\.\w+|env\.\w+|http\.\w+|platform\.\w+)\(", r"SET \1 = CALL \2(", body)
        body = re.sub(r",\s*sizeof\([^)]*\)\s*(?=\))", "", body)
        body = re.sub(r"\s{2,}", " ", body).strip()

        if body:
            cleaned_lines.append(indent + body)

    result = "\n".join(cleaned_lines).strip()
    if len(result) > max_chars:
        result = result[: max_chars - 24].rstrip() + "\n... (plan truncated)"
    return result


def source_to_pseudocode(
    source_or_files: str | Mapping[str, Any],
    *,
    language: str = "py",
    entry: str | None = None,
    declared_tools: Sequence[str] | None = None,
    max_chars: int = 3500,
) -> str:
    """Unified deterministic AST -> structured pseudocode dispatcher across languages."""
    if isinstance(source_or_files, Mapping):
        source = extract_source_text({"files": source_or_files})
    else:
        source = str(source_or_files or "")
    lang = str(language or "js").strip().lower()
    if lang in ("py", "python"):
        raw = python_ast_to_pseudocode(source, entry=entry, declared_tools=declared_tools, max_chars=max_chars)
    elif lang in ("js", "javascript", "ts", "typescript", "jsx", "tsx"):
        raw = js_ts_ast_to_pseudocode(source, language=lang, entry=entry, declared_tools=declared_tools, max_chars=max_chars)
    else:
        raw = polyglot_to_pseudocode(source, language=lang, entry=entry, declared_tools=declared_tools, max_chars=max_chars)
    return clean_pseudocode_plan(raw, max_chars=max_chars)


# ---------------------------------------------------------------------------
# 2. Credible NL Specification Extractor + Anti-Cheat Leakage Auditor
# ---------------------------------------------------------------------------

def _clean_doc_block(raw: str) -> str:
    lines: list[str] = []
    in_fence = False
    for line in str(raw or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        # Strip JSDoc / Rust doc prefixes
        cleaned = re.sub(r"^\s*(?:/\*\*?|\*/|\*|///|//!|#)\s?", "", line).strip()
        # Drop doctest lines (`>>> ...`) that look like raw code
        if cleaned.startswith((">>>", "... ")):
            continue
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines).strip()


def extract_real_docstrings(
    source_or_files: str | Mapping[str, Any],
    *,
    language: str = "py",
    entry: str | None = None,
) -> list[str]:
    """Extract real OSS docstrings / JSDoc / `///` doc comments from source code."""
    if isinstance(source_or_files, Mapping):
        source = extract_source_text({"files": source_or_files})
    else:
        source = str(source_or_files or "")
    lang = str(language or "js").strip().lower()
    docs: list[str] = []

    if lang in ("py", "python"):
        try:
            tree = _safe_ast_parse(source)
            mod_doc = ast.get_docstring(tree)
            if mod_doc:
                c = _clean_doc_block(mod_doc)
                if c:
                    docs.append(c)
            base_entry = entry.split(".")[-1] if entry else None
            entry_docs: list[str] = []
            other_docs: list[str] = []
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    d = ast.get_docstring(node)
                    if not d:
                        continue
                    cleaned = _clean_doc_block(d)
                    if not cleaned:
                        continue
                    if base_entry and node.name == base_entry:
                        entry_docs.append(f"{node.name}: {cleaned}")
                    elif len(other_docs) < 3:
                        other_docs.append(f"{node.name}: {cleaned}")
            docs = entry_docs + docs + other_docs
        except SyntaxError:
            pass
    else:
        for m in re.finditer(r"/\*\*([\s\S]*?)\*/", source):
            cleaned = _clean_doc_block(m.group(1))
            if cleaned and len(cleaned) >= 12:
                docs.append(cleaned)
                if len(docs) >= 4:
                    break
        rust_blocks = re.findall(r"(?:^[ \t]*///[^\n]*\n){1,20}", source, flags=re.MULTILINE)
        for blk in rust_blocks[:3]:
            cleaned = _clean_doc_block(blk)
            if cleaned and len(cleaned) >= 12:
                docs.append(cleaned)

    # Deduplicate preserving order
    unique: list[str] = []
    seen: set[str] = set()
    for d in docs:
        key = d.strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(key)
    return unique


def _extract_entry_signature_and_literals(source: str, language: str, entry: str | None) -> dict[str, Any]:
    """Extract parameter names, constant strings (paths/URLs/env/kv keys), and error types in prose-friendly form.

    STRICT ANTI-CHEAT: operates ONLY on source code, NEVER on runtime args/fixtures/outcomes.
    """
    params: list[str] = []
    urls: list[str] = []
    paths: list[str] = []
    env_keys: list[str] = []
    kv_keys: list[str] = []
    error_types: list[str] = []
    helper_names: list[str] = []

    if language in ("py", "python"):
        try:
            tree = _safe_ast_parse(source)
            base_entry = entry.split(".")[-1] if entry else None
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if base_entry and node.name == base_entry and not params:
                        params = [a.arg for a in node.args.args]
                        if node.args.vararg:
                            params.append("*" + node.args.vararg.arg)
                        if node.args.kwarg:
                            params.append("**" + node.args.kwarg.arg)
                    elif node.name != base_entry and not node.name.startswith("_") and len(helper_names) < 8:
                        helper_names.append(node.name)
                elif isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                    et = _py_expr(node.exc.func, 40)
                    if et and et not in error_types:
                        error_types.append(et)
                elif isinstance(node, ast.Call):
                    callee = _py_expr(node.func, 60)
                    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        lit = node.args[0].value
                        if any(k in callee for k in ("env.get", "env.has", "environ.get", "getenv")):
                            if lit not in env_keys:
                                env_keys.append(lit)
                        elif any(k in callee for k in ("kv.get", "kv.set", "kv.delete", "kv.has")):
                            if lit not in kv_keys:
                                kv_keys.append(lit)
                        elif any(k in callee for k in ("fs.", "open")):
                            if lit not in paths:
                                paths.append(lit)
                        elif any(k in callee for k in ("http.", "fetch", "urlopen")):
                            if lit not in urls:
                                urls.append(lit)
        except SyntaxError:
            pass
    else:
        if entry:
            base = re.escape(entry.split(".")[-1])
            m = re.search(rf"(?:function|async\s+function|fn)\s+{base}\s*\(([^)]*)\)", source)
            if not m:
                m = re.search(rf"\b{base}\s*=\s*(?:async\s*)?\(([^)]*)\)\s*=>", source)
            if m:
                raw_p = [p.split(":")[0].split("=")[0].strip() for p in m.group(1).split(",") if p.strip()]
                params = [p for p in raw_p if p][:10]
        for m in re.finditer(r"https?://[^\s'\"`<>]+", source):
            u = m.group(0).rstrip("),;")
            if u not in urls and len(urls) < 6:
                urls.append(u)
        for m in re.finditer(r"(?:env\.get|process\.env\.get|getenv)\(\s*['\"]([A-Za-z0-9_.-]+)['\"]", source):
            if m.group(1) not in env_keys:
                env_keys.append(m.group(1))
        for m in re.finditer(r"kv\.(?:get|set|has|delete)\(\s*['\"]([^'\"]+)['\"]", source):
            if m.group(1) not in kv_keys:
                kv_keys.append(m.group(1))
        for m in re.finditer(r"fs\.\w+\(\s*['\"](/[^'\"]+)['\"]", source):
            if m.group(1) not in paths:
                paths.append(m.group(1))
        for m in re.finditer(r"throw\s+new\s+([A-Za-z_]\w*)\s*\(", source):
            if m.group(1) not in error_types:
                error_types.append(m.group(1))

    return {
        "params": params,
        "urls": urls[:6],
        "paths": paths[:8],
        "env_keys": env_keys[:8],
        "kv_keys": kv_keys[:8],
        "error_types": error_types[:6],
        "helper_names": helper_names[:8],
    }


def _pseudocode_to_nl_prose(pseudocode: str, max_steps: int = 12) -> list[str]:
    """High-level fallback summary of external operations and error/return behavior (NO raw code syntax)."""
    cleaned_pc = clean_pseudocode_plan(pseudocode)
    summary_points: list[str] = []
    seen: set[str] = set()
    for raw_line in cleaned_pc.splitlines():
        if len(summary_points) >= max_steps:
            break
        line = raw_line.strip()
        if not line:
            continue
        m_call = re.search(r"\b(fs\.\w+|kv\.\w+|env\.\w+|http\.\w+|platform\.\w+|browser\.\w+|dom\.\w+|db\.\w+|sql\.\w+)\b", line)
        if m_call:
            op = m_call.group(1)
            lits = re.findall(r"['\"]([^'\"]{1,80})['\"]", line)
            detail = f" targeting {', '.join(f'`{x}`' for x in lits[:3])}" if lits else ""
            bullet = f"- Invoke `{op}`{detail} in the required causal sequence."
            if bullet not in seen:
                seen.add(bullet)
                summary_points.append(bullet)
        elif line.startswith(("RAISE ", "THROW ")):
            lits = re.findall(r"['\"]([^'\"]{1,80})['\"]", line)
            msg = f" with message `{lits[0]}`" if lits else ""
            bullet = f"- Validate preconditions and raise an appropriate error{msg} when invalid."
            if bullet not in seen:
                seen.add(bullet)
                summary_points.append(bullet)
    if not summary_points:
        summary_points.append("- Process the supplied inputs according to the documented contract and return the exact semantic result.")
    return summary_points


def _scrub_code_from_spec(spec_text: str, source_text: str) -> str:
    """Clean fenced code blocks, harness call names, and raw declarations from a candidate NL spec."""
    cleaned = re.sub(r"```[a-zA-Z0-9_+-]*\n[\s\S]*?```", "", str(spec_text or ""))
    # Strip any accidentally leaked special tokens
    cleaned = re.sub(r"<\|[a-z_]+\|>", "", cleaned)
    cleaned = _canonicalize_harness_calls(cleaned)
    source_lines = {
        ln.strip() for ln in _strip_doc_comments_from_source(source_text).splitlines()
        if len(ln.strip()) >= 40
    }
    out_lines: list[str] = []
    for ln in cleaned.splitlines():
        stripped = ln.strip()
        if re.match(r"^(?:async\s+)?(?:def|function|fn|class|export\s+function|public\s+static|public\s+class)\s+\w+\s*[\(\{]", stripped):
            continue
        if stripped in source_lines and any(tok in stripped for tok in ("{", "}", "=>", ";", "def ", "function ")):
            continue
        out_lines.append(ln)
    result = "\n".join(out_lines)
    result = re.sub(r"\n{3,}", "\n\n", result).strip()
    return result


def _read_tinker_api_key() -> str | None:
    env_key = os.environ.get("TINKER_API_KEY", "").strip()
    if env_key:
        return env_key
    key_path = Path.home() / "tinker"
    if key_path.is_file():
        key = key_path.read_text(encoding="utf-8").strip()
        if key:
            return key
    return None


def extract_nl_spec_deterministic(
    task: Mapping[str, Any],
    declared_tools: Sequence[Mapping[str, Any]] | Sequence[str],
    *,
    language: str | None = None,
    pseudocode: str | None = None,
) -> str:
    """Clean fallback Natural Language Task Specification from source + docstrings + tools ONLY.

    HARD ANTI-CHEAT: NEVER reads `args`, `argv`, `stdin`, `initialWorld`, `expectedFinalWorld`,
    `fixture`, or `outcome`. Never emits raw TypeScript/C/C++/Java syntax or robotic AST dumps.
    """
    lang = language or normalize_language(task)
    source = extract_source_text(task)
    meta = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    entry = str(task.get("entry") or meta.get("upstreamSymbol") or "main").strip()
    exec_kind = str(task.get("executionKind") or "call").strip().lower()
    repo = str(meta.get("repo") or meta.get("repository") or meta.get("package") or "").strip()

    tool_names: list[str] = []
    tool_descs: list[str] = []
    for t in declared_tools or []:
        if isinstance(t, str):
            if t not in CODE_BROWSE_TOOLS:
                tool_names.append(t)
        elif isinstance(t, Mapping):
            fn = t.get("function") if isinstance(t.get("function"), Mapping) else t
            name = str(fn.get("name") or "")
            if name and name not in CODE_BROWSE_TOOLS:
                tool_names.append(name)
                desc = _compact_inline(str(fn.get("description") or ""), 120)
                if desc:
                    tool_descs.append(f"- `{name}`: {desc}")

    docstrings = extract_real_docstrings(source, language=lang, entry=entry)
    sig_info = _extract_entry_signature_and_literals(source, lang, entry)
    if pseudocode is None:
        pseudocode = source_to_pseudocode(source, language=lang, entry=entry, declared_tools=tool_names, max_chars=2400)

    sections: list[str] = []
    origin_hint = f" from open-source project `{repo}`" if repo else ""
    if exec_kind == "cli":
        sections.append(
            f"Execute the command-line task `{entry}`{origin_hint}, perform all required external side effects "
            "in causal order, and emit the exact exit code, standard output, and standard error."
        )
    else:
        param_desc = ", ".join(f"`{p}`" for p in sig_info["params"]) if sig_info["params"] else "the supplied positional arguments"
        sections.append(
            f"Execute the behavior of `{entry}`{origin_hint} with parameters ({param_desc}), perform all "
            "required external side effects in causal order, and return the exact semantic result "
            "(or raise the exact error)."
        )

    if docstrings:
        doc_block = "\n\n".join(docstrings[:3])
        if len(doc_block) > 1200:
            doc_block = doc_block[:1197].rstrip() + "..."
        sections.append("#### Upstream Documentation\n" + doc_block)

    if tool_descs:
        sections.append("#### Declared External Operations\n" + "\n".join(tool_descs[:16]))
    elif tool_names:
        sections.append("#### Declared External Operations\n" + ", ".join(f"`{n}`" for n in tool_names[:16]))

    resource_notes: list[str] = []
    if sig_info["env_keys"]:
        resource_notes.append("- Environment variables: " + ", ".join(f"`{k}`" for k in sig_info["env_keys"]))
    if sig_info["paths"]:
        resource_notes.append("- Filesystem paths: " + ", ".join(f"`{p}`" for p in sig_info["paths"]))
    if sig_info["kv_keys"]:
        resource_notes.append("- Key-value store keys: " + ", ".join(f"`{k}`" for k in sig_info["kv_keys"]))
    if sig_info["urls"]:
        resource_notes.append("- HTTP endpoints: " + ", ".join(f"`{u}`" for u in sig_info["urls"]))
    if sig_info["error_types"]:
        resource_notes.append("- Error types that may be raised: " + ", ".join(f"`{e}`" for e in sig_info["error_types"]))
    if resource_notes:
        sections.append("#### Resources & Error Contracts\n" + "\n".join(resource_notes))

    nl_steps = _pseudocode_to_nl_prose(pseudocode, max_steps=12)
    if nl_steps:
        sections.append("#### Behavioral Summary\n" + "\n".join(nl_steps))

    raw_spec = "\n\n".join(sections)
    return _scrub_code_from_spec(raw_spec, source)


DISTILL_SYSTEM_PROMPT = (
    "You are a senior software architect writing a crisp, self-contained Natural Language Task Specification "
    "(like an engineering ticket) so an autonomous execution agent can execute the task accurately WITHOUT "
    "ever seeing the source code.\n\n"
    "Rules you MUST obey strictly:\n"
    "1. Base the specification ONLY on the provided source code, upstream docstrings, and declared tools. "
    "NEVER invent sample test inputs or fabricate concrete fixture answers.\n"
    "2. Make the task 100% unambiguously solvable from the specification alone:\n"
    "   - Concise 1-2 sentence Goal.\n"
    "   - Inputs: explain every parameter or CLI argument in plain English.\n"
    "   - External Operations & Contracts: specify EVERY required external tool call using ONLY the canonical "
    "declared tool names (`fs.readText`, `fs.writeText`, `env.get`, `kv.get`, `kv.set`, `http.request`, "
    "`platform.log`, etc.), in causal order, including exact constant file paths, env var names, KV key "
    "templates/prefixes, HTTP URLs/methods/headers/JSON body fields, and log message formats.\n"
    "   - Business Logic, Parsing & Edge Cases: clear prose bullet points covering every branch, default value, "
    "fallback, sorting/formatting rule, truncation/substring length, and exact error/exception names and messages.\n"
    "   - Output / Completion Contract: exact return value structure (JSON keys, types, ordering) or CLI "
    "exit code / stdout / stderr format.\n"
    "3. ZERO raw source code or language-specific syntax:\n"
    "   - NO fenced code blocks (no triple backticks) and NO function/class definitions.\n"
    "   - NO TypeScript type casts or generics (`as unknown as`, `Record<...>`, `keyof`, `SpecsOutput<...>`).\n"
    "   - NO C/C++/Java/Rust low-level syntax (`size_t`, `std::`, `host::`, `char *`, `sizeof`, `value_or`, "
    "`struct `, `uint32_t`, `String[] args`, `public class`, `===`, `!==`).\n"
    "   - NO internal harness helper names (`__loadMod`, `__harvestTarget`, `host_fs_*`, `host.fs_*`, `Host.*`).\n"
    "   - NO robotic line-by-line AST dumps (`Compute x from ...`).\n"
    "4. Keep the specification tight and well-structured (150-450 words, plain markdown headings & bullet points)."
)


_SHARED_INKLING_ADAPTER: Any = None
_SHARED_INKLING_LOCK = None


def get_shared_inkling_adapter(model: str = DEFAULT_DISTILL_MODEL) -> Any:
    """Return a lazily initialized, thread-safe shared TinkerAdapter for Inkling-2-Mini distillation."""
    global _SHARED_INKLING_ADAPTER, _SHARED_INKLING_LOCK
    import threading
    if _SHARED_INKLING_LOCK is None:
        _SHARED_INKLING_LOCK = threading.Lock()
    with _SHARED_INKLING_LOCK:
        if _SHARED_INKLING_ADAPTER is None or getattr(_SHARED_INKLING_ADAPTER, "model", None) != model:
            api_key = _read_tinker_api_key()
            if not api_key:
                raise RuntimeError("TINKER_API_KEY not found in environment or ~/tinker")
            os.environ["TINKER_API_KEY"] = api_key
            from .adapter import TinkerAdapter
            adapter = TinkerAdapter({
                "model": model,
                "effort": 0.2,
                "max_tokens": 6144,
                "temperature": 0.2,
            })
            adapter.create_sampling_client()
            _SHARED_INKLING_ADAPTER = adapter
        return _SHARED_INKLING_ADAPTER


def _default_inkling_sampler(
    prompt: str,
    *,
    model: str = DEFAULT_DISTILL_MODEL,
    adapter: Any = None,
    seed: int = 17,
) -> str:
    """Sample a concise NL behavioral spec from `thinkingmachines/Inkling-2-Mini:peft:65536:free`.

    Never prints or logs API keys. Raises RuntimeError if Tinker SDK or API key is unavailable.
    """
    active_adapter = adapter or get_shared_inkling_adapter(model=model)
    sample = active_adapter.sample(
        [
            {"role": "system", "content": DISTILL_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        max_tokens=6144,
        temperature=0.2,
        seed=seed,
    )
    if not sample.get("complete", True):
        return ""
    return str(sample.get("text") or "").strip()


def distill_nl_spec_with_inkling(
    task: Mapping[str, Any],
    declared_tools: Sequence[Mapping[str, Any]] | Sequence[str],
    *,
    family: str | None = None,
    source_hash: str | None = None,
    language: str | None = None,
    pseudocode: str | None = None,
    sampler: Callable[[str], str] | None = None,
    adapter: Any = None,
    cache: dict[str, dict[str, str]] | None = None,
    model: str = DEFAULT_DISTILL_MODEL,
    max_attempts: int = 3,
) -> tuple[str, str]:
    """Offline family-shared spec distiller using `thinkingmachines/Inkling-2-Mini:peft:65536:free`.

    HARD ANTI-CHEAT INVARIANT:
    - Keyed strictly by `(family, sourceHash)` so counterfactual variants share the byte-identical spec.
    - Receives ONLY source code + entry + declared tools + docstrings (NEVER `args`, `argv`,
      `stdin`, `initialWorld`, `fixture` responses, or execution outcomes).
    - Output is audited by `audit_spec_naturalness` (zero source leakage + zero code/harness syntax);
      retries with violation feedback before falling back to deterministic NL spec.
    """
    lang = language or normalize_language(task)
    source = extract_source_text(task)
    fam = str(family or task.get("family") or "unknown")
    sh = str(source_hash or hashlib.sha256(source.encode("utf-8")).hexdigest())
    cache_key = f"{fam}::{sh}"

    if cache is not None and cache_key in cache:
        cached = cache[cache_key]
        cached_spec = str(cached.get("spec") or "")
        if cached_spec and audit_spec_naturalness(cached_spec, source, language=lang)["passed"]:
            return cached_spec, cached.get("specSource", "inkling-2-mini")

    # Build strict anti-cheat distillation input: ONLY source + entry + declared tools + docstrings.
    tool_lines: list[str] = []
    for t in declared_tools or []:
        if isinstance(t, str) and t not in CODE_BROWSE_TOOLS:
            tool_lines.append(f"- {t}")
        elif isinstance(t, Mapping):
            fn = t.get("function") if isinstance(t.get("function"), Mapping) else t
            name = str(fn.get("name") or "")
            if name and name not in CODE_BROWSE_TOOLS:
                desc = _compact_inline(str(fn.get("description") or ""), 120)
                tool_lines.append(f"- {name}: {desc}" if desc else f"- {name}")

    meta = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    entry = str(task.get("entry") or meta.get("upstreamSymbol") or "main")
    exec_kind = str(task.get("executionKind") or "call").strip().lower()
    repo = str(meta.get("oss_repo") or meta.get("repo") or meta.get("repository") or meta.get("package") or "").strip()
    docstrings = extract_real_docstrings(source, language=lang, entry=entry)
    distill_src = extract_distill_source_text(task, max_chars=9500)
    clipped_src = distill_src

    sql_hint = ""
    if lang == "sql":
        wm = str(task.get("worldMode") or "readonly").strip().lower()
        sql_hint = (
            "SQL Output Contract note: Do NOT include raw SQL statements or CREATE TABLE blocks in the spec. "
            "Describe every table, join condition, filter predicate, calculation, window/ranking rule, grouping, "
            "tie-breaker ordering, exact output column names/aliases, and (for stateful DML) every row mutation "
            f"in plain English. World mode is `{wm}`.\n"
        )
    elif lang == "wasm":
        sql_hint = (
            "WASM Note: Focus concisely on the exported entrypoint function's behavior, exact host calls "
            "(`env.get`, `kv.get`, `kv.set`) with exact string keys/values, high-level algorithm, and exact "
            "integer/scalar return value. Do NOT mention WASM stack opcodes, memory offsets, or `i32`/`i64` types.\n"
        )

    base_prompt = (
        f"Source language (for your reading only; do NOT expose language-specific syntax in the spec): {lang}\n"
        f"Execution kind: {exec_kind}\n"
        f"Entrypoint: {entry}\n"
        + (f"Upstream OSS project: {repo}\n" if repo else "")
        + sql_hint
        + "Declared external tools available to the executor:\n"
        + ("\n".join(tool_lines) if tool_lines else "- (none: pure computation)")
        + "\n\n"
        + (f"Upstream documentation:\n{chr(10).join(docstrings[:2])}\n\n" if docstrings else "")
        + "Implementation to specify (write a clean, unambiguous Natural Language Task Specification "
        "in plain English prose and bullets — NO code blocks, NO raw syntax, NO harness wrappers, "
        "exact paths/keys/URLs/error messages/output schema):\n\n"
        + clipped_src
    )

    spec_text: str | None = None
    spec_source = "deterministic"
    last_violations: list[str] = []

    for attempt in range(max(1, max_attempts)):
        prompt = base_prompt
        if last_violations:
            prompt = (
                base_prompt
                + "\n\nCRITICAL CORRECTION: Your previous draft failed our natural-language audit with: "
                + ", ".join(last_violations[:6])
                + ". Rewrite cleanly in plain English without any of those code/type/harness tokens or code fences."
            )
        try:
            if sampler is not None:
                raw_out = str(sampler(prompt) or "").strip()
            else:
                raw_out = _default_inkling_sampler(
                    prompt, model=model, adapter=adapter, seed=17 + attempt * 101
                )
            candidate = _scrub_code_from_spec(raw_out, source)
            audit = audit_spec_naturalness(candidate, source, language=lang)
            if audit["passed"]:
                spec_text = candidate
                spec_source = "inkling-2-mini"
                break
            last_violations = list(audit["violations"])
        except Exception:
            if sampler is not None:
                break
            continue

    if not spec_text:
        spec_text = extract_nl_spec_deterministic(task, declared_tools, language=lang, pseudocode=pseudocode)
        spec_source = "deterministic"

    if cache is not None:
        cache[cache_key] = {"spec": spec_text, "specSource": spec_source}
    return spec_text, spec_source


def _strip_doc_comments_from_source(source: str) -> str:
    """Remove docstrings, JSDoc blocks, and `///` doc comments so leakage checks target executable code only."""
    cleaned = re.sub(r"/\*\*[\s\S]*?\*/", "", str(source or ""))
    cleaned = re.sub(r'"""[\s\S]*?"""', "", cleaned)
    cleaned = re.sub(r"'''[\s\S]*?'''", "", cleaned)
    cleaned = re.sub(r"(?m)^[ \t]*///[^\n]*$", "", cleaned)
    return cleaned


def audit_spec_no_source_leakage(
    prompt_text: str,
    source_text: str,
    *,
    language: str = "",
) -> dict[str, Any]:
    """Programmatically verify a student prompt / NL spec contains ZERO leaked source code."""
    violations: list[str] = []
    prompt = str(prompt_text or "")
    code_only_source = _strip_doc_comments_from_source(str(source_text or ""))

    # 1. Check for source-language code fences (allow ```json ONLY for structured inputs/world if any, never source langs)
    code_fence_re = re.compile(
        r"```(?:python|py|javascript|js|typescript|ts|jsx|tsx|c|cpp|c\+\+|java|rust|rs|wat|wasm|wasm-ir|go|bash|sh|perl|lua|zig|haskell|hs|racket|rkt|tcl|awk|jq|sql)\b",
        re.IGNORECASE,
    )
    if code_fence_re.search(prompt):
        violations.append("contains_source_code_fence")

    # 2. Check for raw function/class implementation headers
    impl_header_re = re.compile(
        r"(?m)^\s*(?:(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+\w+\s*\("
        r"|(?:async\s+)?def\s+\w+\s*\([^)]*\)\s*(?:->\s*[^:]+)?:"
        r"|pub\s+fn\s+\w+\s*\("
        r"|public\s+(?:static\s+)?(?:class|interface|[\w<>]+\s+\w+\s*\())"
    )
    if impl_header_re.search(prompt):
        violations.append("contains_raw_function_or_class_declaration")

    # 3. Check for contiguous verbatim executable source lines (>= 3 consecutive non-trivial code lines)
    src_lines = [ln.strip() for ln in code_only_source.splitlines() if len(ln.strip()) >= 16]
    if len(src_lines) >= 3:
        prompt_norm = "\n".join(ln.strip() for ln in prompt.splitlines())
        for i in range(len(src_lines) - 2):
            block = "\n".join(src_lines[i : i + 3])
            if block in prompt_norm:
                violations.append(f"verbatim_source_block:{src_lines[i][:60]}")
                break

    # 4. Check for long verbatim executable code statements (>= 65 chars with unmistakable syntax)
    code_syntax_tokens = ("=>", "};", "){", "function(", "return ", "const ", "let ", "var ", "::", "->")
    for ln in src_lines:
        if len(ln) >= 65 and any(tok in ln for tok in code_syntax_tokens):
            if ln in prompt:
                violations.append(f"verbatim_long_code_line:{ln[:60]}")
                break

    return {"passed": len(violations) == 0, "violations": violations}


_NATURALNESS_FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = (
    # TypeScript type casts & generic syntax
    ("ts_cast_unknown", r"\bas\s+unknown\s+as\b"),
    ("ts_generic_type", r"\b(?:Record|SpecsOutput|ValidatorSpec|Readonly|Partial)<[^>]+>"),
    ("ts_keyof", r"\bkeyof\s+[A-Za-z_]\w*"),
    # C/C++/Rust/Java raw low-level syntax
    ("c_size_t", r"\bsize_t\b"),
    ("cpp_std_namespace", r"\bstd::"),
    ("cpp_host_namespace", r"\bhost::"),
    ("c_fixed_int_type", r"\bu?int(?:8|16|32|64)_t\b"),
    ("c_const_char_ptr", r"\bconst\s+char\s*\*"),
    ("c_char_array_decl", r"\bchar\s+\w+\s*\[\s*\d+\s*\]"),
    ("c_sizeof", r"\bsizeof\s*\("),
    ("cpp_value_or", r"\.value_or\s*\("),
    ("c_struct_decl", r"\bstruct\s+[a-zA-Z_]\w*\s+\w+"),
    ("cpp_auto_decl", r"\bauto\s+\w+\s*="),
    ("java_public_class", r"\bpublic\s+class\b"),
    ("java_main_args", r"\bString\s*\[\s*\]\s*args\b"),
    # Internal harness wrapper symbols
    ("harness_loadmod", r"\b__loadMod\b"),
    ("harness_harvest_target", r"\b__harvestTarget\b"),
    ("harness_host_underscore", r"\bhost_(?:fs|kv|env|http|log)_\w+\b"),
    ("harness_host_dot", r"\bhost\.(?:fs_|kv_|env_|http_)\w+\b"),
    ("harness_java_host", r"\bHost\.(?:fs|kv|env|http|log)\w*\b"),
    # Robotic AST paraphrase dumps & raw strict-equality operators
    ("ast_dump_compute", r"Compute\s+`[^`]+`\s+from\s+"),
    ("ast_dump_routine", r"Define the behavior of routine\s+`"),
    ("ast_dump_store_call", r"Store the result of external call\s+"),
    ("raw_strict_eq", r"===|!=="),
    # Leaked special tokens
    ("leaked_special_token", r"<\|(?:content_thinking|message_model|end_message)\|>"),
)


def audit_spec_naturalness(
    spec_body: str,
    source_text: str = "",
    *,
    language: str = "",
) -> dict[str, Any]:
    """Automated NL-Spec Naturalness & No-Code-Syntax Audit.

    Checks both zero source-code leakage AND absence of raw TypeScript/C/C++/Java/Rust
    type syntax, internal harness wrappers (`__loadMod`, `host::`, `Host.`), and robotic
    AST variable-assignment dumps.
    """
    text = str(spec_body or "").strip()
    leak = audit_spec_no_source_leakage(text, source_text, language=language)
    violations: list[str] = list(leak["violations"])
    if len(text) < 50:
        violations.append("spec_too_short")
    for label, pattern in _NATURALNESS_FORBIDDEN_PATTERNS:
        if re.search(pattern, text):
            violations.append(label)
    return {"passed": len(violations) == 0, "violations": violations}


def extract_spec_body_from_user_message(user_content: str) -> str:
    """Extract the `### Task Specification` body from a `spec_to_exec` user message."""
    text = str(user_content or "")
    idx = text.find(SPEC_SECTION_HEADER)
    if idx < 0:
        return ""
    rest = text[idx + len(SPEC_SECTION_HEADER) :].lstrip("\n")
    # Ends before next top-level `### ` section (e.g. `### Entry & Inputs`, `### CLI Invocation`, or `### Database Inputs`)
    m = re.search(r"\n### (?:Entry & Inputs|CLI Invocation|Initial World State|Database Inputs)\b", rest)
    return (rest[: m.start()] if m else rest).strip()


def audit_family_spec_invariance(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Audit HARD ANTI-CHEAT INVARIANT across a set of `spec_to_exec` rows.

    Verifies:
    1. Every group sharing a `family` has a single byte-identical NL spec body (`specHash`).
    2. Every group sharing a `sourceHash` has a single byte-identical NL spec body (`specHash`).
    3. Every row's student prompt passes `audit_spec_no_source_leakage` with zero violations.
    4. Zero code-browsing tools (`code.load`, `code.search`, `code.list`) appear in student prompts.
    """
    by_family: dict[str, set[str]] = {}
    by_source_hash: dict[str, set[str]] = {}
    leakage_failures: list[dict[str, Any]] = []
    naturalness_failures: list[dict[str, Any]] = []
    tool_violations: list[str] = []

    for row in rows:
        row_id = str(row.get("id") or "")
        fam = str(row.get("family") or (row.get("task") or {}).get("family") or "")
        sh = str(row.get("sourceHash") or "")
        msgs = row.get("messages") or []
        prefix = extract_spec_to_exec_prompt_prefix(row)
        user_msg = next((m for m in prefix if m.get("role") == "user"), None)
        spec_body = extract_spec_body_from_user_message(str((user_msg or {}).get("content") or ""))
        sh_spec = spec_hash(spec_body)
        if fam:
            by_family.setdefault(fam, set()).add(sh_spec)
        if sh:
            by_source_hash.setdefault(sh, set()).add(sh_spec)

        # Check zero source code leakage in entire student prompt
        source_text = extract_source_text(row.get("task") or {})
        lang = normalize_language(row)
        student_text = "\n\n".join(
            str(m.get("content") or "")
            for m in prefix
            if m.get("role") in ("system", "user")
        )
        leak = audit_spec_no_source_leakage(student_text, source_text, language=lang)
        if not leak["passed"]:
            leakage_failures.append({"id": row_id, "violations": leak["violations"]})
        nat = audit_spec_naturalness(spec_body, source_text, language=lang)
        if not nat["passed"]:
            naturalness_failures.append({"id": row_id, "violations": nat["violations"]})

        # Check zero code-browsing tools declared
        for m in prefix:
            if m.get("role") == "tool_declare":
                try:
                    decls = json.loads(m.get("content") or "[]")
                    for d in decls:
                        name = d.get("name") or (d.get("function") or {}).get("name")
                        if name in CODE_BROWSE_TOOLS:
                            tool_violations.append(f"{row_id}:{name}")
                except Exception:
                    pass

    family_mismatches = [f for f, hashes in by_family.items() if len(hashes) > 1]
    source_hash_mismatches = [s for s, hashes in by_source_hash.items() if len(hashes) > 1]

    passed = (
        len(family_mismatches) == 0
        and len(source_hash_mismatches) == 0
        and len(leakage_failures) == 0
        and len(naturalness_failures) == 0
        and len(tool_violations) == 0
    )
    return {
        "passed": passed,
        "rows_audited": len(rows),
        "unique_families": len(by_family),
        "unique_source_hashes": len(by_source_hash),
        "family_spec_mismatches": family_mismatches,
        "source_hash_spec_mismatches": source_hash_mismatches,
        "leakage_failures": leakage_failures[:20],
        "leakage_failure_count": len(leakage_failures),
        "naturalness_failures": naturalness_failures[:20],
        "naturalness_failure_count": len(naturalness_failures),
        "code_tool_violations": tool_violations[:20],
    }


# ---------------------------------------------------------------------------
# 3. Flat Semantic Completion Flattening & Conversation Builder
# ---------------------------------------------------------------------------

def _resolve_json_pointer(root: Any, pointer: str) -> Any:
    """Resolve an RFC 6901 JSON pointer (`""`, `"/arguments/0"`, etc.) against `root`."""
    if not pointer or pointer == "#":
        return root
    p = pointer[1:] if pointer.startswith("#") else pointer
    if p.startswith("/"):
        p = p[1:]
    if not p:
        return root
    cur = root
    for raw_seg in p.split("/"):
        seg = raw_seg.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, list):
            idx = int(seg)
            cur = cur[idx]
        elif isinstance(cur, Mapping):
            cur = cur[seg]
        else:
            raise KeyError(f"Cannot traverse {seg!r} on {type(cur).__name__}")
    return cur


def _deref_readable(val: Any, root: Any, active_paths: frozenset[str] = frozenset(), depth: int = 0) -> tuple[Any, bool]:
    """Expand `{"$js":"ref","path":...}` / `{"$py":"ref","path":...}` into flat values.

    Returns `(flat_value, ok)`. Returns `(None, False)` if cyclic or unresolvable.
    """
    if depth > 48:
        return None, False
    if val is None or isinstance(val, (str, int, float, bool)):
        return val, True
    if isinstance(val, list):
        out_list = []
        for item in val:
            flat_item, ok = _deref_readable(item, root, active_paths, depth + 1)
            if not ok:
                return None, False
            out_list.append(flat_item)
        return out_list, True
    if isinstance(val, Mapping):
        if (val.get("$js") == "ref" or val.get("$py") == "ref") and isinstance(val.get("path"), str) and len(val) == 2:
            target_path = val["path"]
            if target_path in active_paths:
                return None, False  # genuinely cyclic
            try:
                target = _resolve_json_pointer(root, target_path)
            except Exception:
                return None, False
            return _deref_readable(target, root, active_paths | {target_path}, depth + 1)
        out_dict = {}
        for k, v in val.items():
            flat_v, ok = _deref_readable(v, root, active_paths, depth + 1)
            if not ok:
                return None, False
            out_dict[k] = flat_v
        return out_dict, True
    return val, True


def flatten_completion_action(action: Mapping[str, Any]) -> dict[str, Any] | None:
    """Convert any legacy or flat completion action into our 100% flat semantic completion format.

    - Call completion: `{"kind": "return"|"throw", "value": <flat value>}`
    - CLI completion:  `{"kind": "cli", "exitCode": int, "stdout": str, "stderr": str}`
    Returns None if the action is malformed or contains genuinely cyclic `$ref` pointers.
    """
    if not isinstance(action, Mapping):
        return None
    kind = action.get("kind")
    if kind == "cli":
        if (
            isinstance(action.get("exitCode"), int)
            and not isinstance(action.get("exitCode"), bool)
            and isinstance(action.get("stdout"), str)
            and isinstance(action.get("stderr"), str)
        ):
            return {
                "kind": "cli",
                "exitCode": action["exitCode"],
                "stdout": action["stdout"],
                "stderr": action["stderr"],
            }
        return None
    if kind in ("return", "throw") and "value" in action:
        root = {"arguments": action.get("arguments", []), "value": action["value"]}
        flat_val, ok = _deref_readable(action["value"], root)
        if not ok:
            return None
        return {"kind": kind, "value": flat_val}
    return None


def _parse_completion_from_assistant_text(text: str) -> dict[str, Any] | None:
    s = str(text or "").strip()
    if not s:
        return None
    fences = list(re.finditer(r"```(?:json)?\s*\n?([\s\S]*?)```", s))
    candidates = [m.group(1).strip() for m in reversed(fences)] + [s]
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict) and (obj.get("type") == "complete" or obj.get("kind") in ("return", "throw", "cli")):
            return obj
    return None


def filter_spec_to_exec_tools(tool_declarations: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Keep all real external side-effect tools; exclude code-browsing & handover tools."""
    kept: list[dict[str, Any]] = []
    for item in tool_declarations or []:
        if not isinstance(item, Mapping):
            continue
        fn = item.get("function") if isinstance(item.get("function"), Mapping) else item
        name = str(fn.get("name") or "")
        if not name or name in CODE_BROWSE_TOOLS:
            continue
        kept.append(copy.deepcopy(dict(item)))
    return kept


def _extract_tool_declarations(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    for msg in messages or []:
        if msg.get("role") == "tool_declare":
            raw = msg.get("content")
            if isinstance(raw, str) and raw.strip():
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, list):
                        return parsed
                except Exception:
                    return []
            elif isinstance(raw, list):
                return [dict(x) for x in raw if isinstance(x, Mapping)]
    return []


def _format_json_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def build_spec_to_exec_user_prompt(spec_body: str, task: Mapping[str, Any]) -> str:
    """Build the NL-spec-only student user prompt (ZERO source code!)."""
    sections: list[str] = [f"{SPEC_SECTION_HEADER}\n{spec_body.strip()}"]

    lang = normalize_language(task)
    exec_kind = str(task.get("executionKind") or "call").strip().lower()
    world_mode = str(task.get("worldMode") or "").strip().lower()

    if lang == "sql":
        ordered = bool(task.get("ordered", True))
        if world_mode == "stateful":
            contract = (
                'Return `{"kind":"return","value":{"columns":[...],"rows":[...],"mutatedTables":{...}}}` '
                "(include every modified table's full post-transaction `{columns, rows}` under `mutatedTables`)."
            )
        else:
            contract = 'Return `{"kind":"return","value":{"columns":[...],"rows":[...]}}`.'
        db_lines: list[str] = [
            f"- Mode: `{'stateful-dml' if world_mode == 'stateful' else 'readonly-query'}` (row order {'strict' if ordered else 'unordered'})",
            f"- Completion contract: {contract}",
        ]
        init_tables = task.get("initialTables")
        if isinstance(init_tables, Mapping) and init_tables:
            db_lines.append("- Initial tables (JSON):")
            db_lines.append(f"```json\n{_format_json_compact(init_tables)}\n```")
        sections.append("### Database Inputs\n" + "\n".join(db_lines))
        return "\n\n".join(sections)

    if exec_kind == "cli":
        cli_lines = [
            f"- Command argv: `{_format_json_compact(task.get('argv', []))}`",
            '- Completion contract: End with exactly one fenced JSON block `{"kind":"cli","exitCode":<int>,"stdout":"...","stderr":"..."}` (never emit prose outside the fence or `{"kind":"return",...}`).',
        ]
        if task.get("cwd"):
            cli_lines.append(f"- Working directory: `{task['cwd']}`")
        stdin_val = task.get("stdin")
        if isinstance(stdin_val, str) and stdin_val:
            cli_lines.append(f"- Standard input:\n{_clip_middle(stdin_val, 2000)}")
        sections.append("### CLI Invocation\n" + "\n".join(cli_lines))
    else:
        entry = str(task.get("entry") or "main")
        args = task.get("args", [])
        args_json = _format_json_compact(args)
        sections.append(
            f"### Entry & Inputs\n"
            f"- Entrypoint: `{entry}`\n"
            f"- Arguments (JSON array): `{args_json}`\n"
            f'- Completion contract: End with exactly one fenced JSON block `{{"kind":"return","value":...}}` (or `{{"kind":"throw","value":...}}` if an uncaught error is raised; never emit prose outside the fence or `{{"kind":"cli",...}}`).'
        )

    initial_world = task.get("initialWorld")
    if world_mode == "stateful" or (isinstance(initial_world, Mapping) and any(initial_world.values())):
        world_lines: list[str] = []
        if isinstance(initial_world, Mapping):
            files_map: dict[str, Any] = {}
            if isinstance(initial_world.get("fs"), Mapping):
                files_map.update(initial_world["fs"])
            if isinstance(initial_world.get("files"), Mapping):
                files_map.update(initial_world["files"])
            if files_map:
                world_lines.append("Files:")
                for fpath in sorted(files_map.keys()):
                    val = files_map[fpath]
                    val_str = val if isinstance(val, str) else _format_json_compact(val)
                    world_lines.append(f"- `{fpath}`: `{_compact_inline(val_str, 400)}`")
            env_map = initial_world.get("env")
            if isinstance(env_map, Mapping) and env_map:
                world_lines.append("Environment variables:")
                for k in sorted(env_map.keys()):
                    world_lines.append(f"- `{k}` = `{_compact_inline(str(env_map[k]), 200)}`")
            kv_map = initial_world.get("kv")
            if isinstance(kv_map, Mapping) and kv_map:
                world_lines.append("Key-Value store:")
                for k in sorted(kv_map.keys()):
                    world_lines.append(f"- `{k}` = `{_compact_inline(_format_json_compact(kv_map[k]), 300)}`")
            if not world_lines:
                world_lines.append("Empty initial stateful world (files={}, env={}, kv={}).")
        else:
            world_lines.append("Stateful virtual world enabled.")
        sections.append("### Initial World State\n" + "\n".join(world_lines))

    return "\n\n".join(sections)


def build_spec_to_exec_prompt_messages(
    spec_body: str,
    task: Mapping[str, Any],
    tool_declarations: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return the verified student prompt prefix `[system, (tool_declare,) user]` with ZERO source code."""
    filtered_tools = filter_spec_to_exec_tools(tool_declarations or [])
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": SPEC_TO_EXEC_SYSTEM_PROMPT},
    ]
    if filtered_tools:
        msgs.append({
            "role": "tool_declare",
            "content": json.dumps(filtered_tools, ensure_ascii=False, separators=(",", ":")),
        })
    msgs.append({
        "role": "user",
        "content": build_spec_to_exec_user_prompt(spec_body, task),
    })
    return msgs


def extract_spec_to_exec_prompt_prefix(row_or_task: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract the verified `[system, (tool_declare,) user]` prompt prefix for a `spec_to_exec` row or task."""
    # 1. Explicit messages on row
    messages = row_or_task.get("messages")
    if isinstance(messages, list) and messages:
        prefix: list[dict[str, Any]] = []
        for msg in messages:
            if not isinstance(msg, Mapping):
                break
            role = msg.get("role")
            if role in ("system", "tool_declare", "user"):
                prefix.append(copy.deepcopy(dict(msg)))
                if role == "user":
                    break
            else:
                break
        if any(m.get("role") == "user" for m in prefix):
            return prefix

    # 2. Optional `specPromptMessages` stored on task or task.metadata
    for holder in (
        row_or_task,
        row_or_task.get("task") if isinstance(row_or_task.get("task"), Mapping) else {},
        row_or_task.get("metadata") if isinstance(row_or_task.get("metadata"), Mapping) else {},
        (row_or_task.get("task") or {}).get("metadata") if isinstance(row_or_task.get("task"), Mapping) else {},
    ):
        if isinstance(holder, Mapping):
            sp = holder.get("specPromptMessages")
            if isinstance(sp, list) and sp:
                return [copy.deepcopy(dict(m)) for m in sp if isinstance(m, Mapping)]
    return []


def _extract_thinking_and_text(msg: Mapping[str, Any]) -> tuple[str, str]:
    content = msg.get("content", "")
    if isinstance(content, str):
        return "", content
    if isinstance(content, list):
        thinking_parts: list[str] = []
        text_parts: list[str] = []
        for part in content:
            if not isinstance(part, Mapping):
                continue
            if part.get("type") == "thinking" and isinstance(part.get("thinking"), str):
                thinking_parts.append(part["thinking"])
            elif part.get("type") in ("text", "output_text") and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
        return "\n".join(thinking_parts).strip(), "".join(text_parts).strip()
    return "", ""


def _tool_call_names(msg: Mapping[str, Any]) -> list[str]:
    names: list[str] = []
    for tc in msg.get("tool_calls") or []:
        if not isinstance(tc, Mapping):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
        name = fn.get("name")
        if isinstance(name, str) and name:
            names.append(name)
    return names


def build_spec_to_exec_row(
    row: Mapping[str, Any],
    *,
    spec_body: str | None = None,
    pseudocode: str | None = None,
    spec_source: str = "deterministic",
    max_pseudocode_chars: int = 3500,
    max_trace_per_turn_chars: int = 3500,
    unwrap_handover: bool = False,
    prune_unused_scripted_tools: bool = False,
) -> dict[str, Any] | None:
    """Transform a real-OSS row into a replay-verifiable `spec_to_exec` SFT/RL row.

    Returns None if the row is unsuitable (e.g. contains `context.handover` when `unwrap_handover=False`,
    mixed code.load + external calls in the same turn, missing/cyclic completion, or fails the
    zero-source-leakage audit).
    """
    orig_task = row.get("task")
    orig_messages = row.get("messages")
    if not isinstance(orig_task, Mapping) or not isinstance(orig_messages, list) or not orig_messages:
        return None

    lang = normalize_language(row)
    source_text = extract_source_text(orig_task)
    if not source_text.strip():
        return None

    orig_tools = _extract_tool_declarations(orig_messages)
    if prune_unused_scripted_tools:
        filtered_tools = prune_scripted_tool_declarations(orig_tools, orig_task, orig_messages)
    else:
        filtered_tools = filter_spec_to_exec_tools(orig_tools)
    filtered_tool_names = [
        str((t.get("function") if isinstance(t.get("function"), Mapping) else t).get("name") or "")
        for t in filtered_tools
    ]

    if pseudocode is None:
        pseudocode = source_to_pseudocode(
            source_text,
            language=lang,
            entry=orig_task.get("entry"),
            declared_tools=filtered_tool_names,
            max_chars=max_pseudocode_chars,
        )
    else:
        pseudocode = clean_pseudocode_plan(pseudocode, max_chars=max_pseudocode_chars)
    if spec_body is None:
        spec_body = extract_nl_spec_deterministic(
            orig_task,
            filtered_tools,
            language=lang,
            pseudocode=pseudocode,
        )

    prompt_prefix = build_spec_to_exec_prompt_messages(spec_body, orig_task, filtered_tools)

    # Audit zero source-code leakage AND NL naturalness on student prompt!
    student_prompt_text = "\n\n".join(
        str(m.get("content") or "") for m in prompt_prefix if m.get("role") in ("system", "user")
    )
    leak_audit = audit_spec_no_source_leakage(student_prompt_text, source_text, language=lang)
    nat_audit = audit_spec_naturalness(spec_body, source_text, language=lang)
    if not leak_audit["passed"] or not nat_audit["passed"]:
        return None

    # Walk original conversation after initial prompt, stripping code-browsing turns cleanly.
    start_idx = 0
    for i, m in enumerate(orig_messages):
        if m.get("role") == "user":
            start_idx = i + 1
            break

    rebuilt_tail: list[dict[str, Any]] = []
    skipped_tool_call_ids: set[str] = set()
    skip_next_tool_count = 0
    expect_compacted_user = False
    assistant_turn_idx = 0
    saw_final_completion = False

    for msg in orig_messages[start_idx:]:
        role = msg.get("role")
        if role == "user":
            if unwrap_handover and expect_compacted_user:
                expect_compacted_user = False
                continue
            # Handover compaction inserts mid-episode user messages; skip handover rows unless unwrapped.
            return None
        if role == "tool":
            tc_id = msg.get("tool_call_id")
            tname = str(msg.get("name") or "")
            if (tc_id and tc_id in skipped_tool_call_ids) or tname in CODE_BROWSE_TOOLS or skip_next_tool_count > 0:
                if skip_next_tool_count > 0:
                    skip_next_tool_count -= 1
                continue
            rebuilt_tail.append(copy.deepcopy(dict(msg)))
            continue
        if role != "assistant":
            continue

        tool_calls = msg.get("tool_calls") or []
        tc_names = _tool_call_names(msg)
        if any(n == "context.handover" for n in tc_names):
            if not unwrap_handover:
                return None
            if not all(n in CODE_BROWSE_TOOLS for n in tc_names):
                return None
            for tc in tool_calls:
                if isinstance(tc, Mapping) and tc.get("id"):
                    skipped_tool_call_ids.add(str(tc["id"]))
                else:
                    skip_next_tool_count += 1
            expect_compacted_user = True
            continue

        if tool_calls:
            # Pure code-browsing turn -> strip cleanly
            if all(n in CODE_BROWSE_TOOLS for n in tc_names):
                for tc in tool_calls:
                    if isinstance(tc, Mapping) and tc.get("id"):
                        skipped_tool_call_ids.add(str(tc["id"]))
                    else:
                        skip_next_tool_count += 1
                continue
            # Mixed code-browsing + external tool call in one batch -> skip row to keep causal hygiene
            if any(n in CODE_BROWSE_TOOLS for n in tc_names):
                return None

            raw_thinking, _raw_text = _extract_thinking_and_text(msg)
            trace_snippet = _clip_middle(raw_thinking, max_trace_per_turn_chars) if raw_thinking else (
                f"Invoke {', '.join(tc_names)} according to the plan."
            )
            if assistant_turn_idx == 0:
                thinking_body = f"### Pseudocode Plan\n{pseudocode}\n\n### Execution\n{trace_snippet}"
            else:
                thinking_body = f"### Execution\n{trace_snippet}"
            new_msg: dict[str, Any] = {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": thinking_body}],
                "tool_calls": copy.deepcopy(tool_calls),
            }
            rebuilt_tail.append(new_msg)
            assistant_turn_idx += 1
        else:
            raw_thinking, raw_text = _extract_thinking_and_text(msg)
            parsed_action = _parse_completion_from_assistant_text(raw_text)
            flat_action = flatten_completion_action(parsed_action) if parsed_action else None
            if flat_action is None:
                return None
            trace_snippet = _clip_middle(raw_thinking, max_trace_per_turn_chars) if raw_thinking else (
                "Finalize result according to the plan."
            )
            if assistant_turn_idx == 0:
                thinking_body = f"### Pseudocode Plan\n{pseudocode}\n\n### Execution\n{trace_snippet}"
            else:
                thinking_body = f"### Execution\n{trace_snippet}"
            completion_text = f"```json\n{_format_json_compact(flat_action)}\n```"
            rebuilt_tail.append({
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking_body},
                    {"type": "text", "text": completion_text},
                ],
            })
            assistant_turn_idx += 1
            saw_final_completion = True

    if not saw_final_completion or assistant_turn_idx == 0:
        return None

    new_messages = prompt_prefix + rebuilt_tail
    new_task = copy.deepcopy(dict(orig_task))
    if unwrap_handover or new_task.get("enableHandover"):
        new_task["enableHandover"] = False
    new_task_meta = copy.deepcopy(dict(new_task.get("metadata") or {}))
    orig_row_meta = copy.deepcopy(dict(row.get("metadata") or {}))
    if unwrap_handover or orig_row_meta.get("enableHandover"):
        orig_row_meta["enableHandover"] = False
        orig_row_meta.pop("handoverCount", None)

    spec_digest = spec_hash(spec_body)
    docstrings = extract_real_docstrings(source_text, language=lang, entry=orig_task.get("entry"))
    ext_calls = sum(
        len(m.get("tool_calls") or [])
        for m in rebuilt_tail
        if m.get("role") == "assistant"
    )

    features = sorted(set([
        *(new_task_meta.get("features") or []),
        *(orig_row_meta.get("features") or []),
        "spec-to-exec",
    ]))
    # Remove stale code-load feature tags since spec_to_exec never browses code
    features = [f for f in features if not f.startswith("code-load")]

    shared_meta_updates = {
        "taskMode": "spec_to_exec",
        "specToExec": True,
        "specHash": spec_digest,
        "specSource": spec_source,
        "hasDocstring": bool(docstrings),
        "pseudocodeChars": len(pseudocode),
        "specChars": len(spec_body),
        "externalCalls": ext_calls,
        "features": features,
    }
    new_task_meta.update(shared_meta_updates)
    new_task["metadata"] = new_task_meta

    new_row_meta = {**orig_row_meta, **shared_meta_updates}
    new_row_meta["traceChars"] = sum(
        len(p.get("thinking") or "")
        for m in rebuilt_tail
        if m.get("role") == "assistant" and isinstance(m.get("content"), list)
        for p in m["content"]
        if isinstance(p, Mapping) and p.get("type") == "thinking"
    )

    new_id = f"spec2exec::{row['id']}" if not str(row.get("id", "")).startswith("spec2exec::") else str(row["id"])
    new_task["id"] = new_id

    out_row: dict[str, Any] = {
        "schema": row.get("schema") or "tinker-execution/v1",
        "id": new_id,
        "family": row.get("family") or orig_task.get("family") or new_id,
        "sourceHash": row.get("sourceHash") or hashlib.sha256(source_text.encode("utf-8")).hexdigest(),
        "language": lang,
        "task": new_task,
        "messages": new_messages,
        "metadata": new_row_meta,
    }
    if "split" in row:
        out_row["split"] = row["split"]
    if "split_component" in row:
        out_row["split_component"] = row["split_component"]
    if "pair_id" in row:
        out_row["pair_id"] = row["pair_id"]
    return out_row


# ---------------------------------------------------------------------------
# 4. Privileged Hidden-Source OPSD Teacher Prompt Builder
# ---------------------------------------------------------------------------

def build_spec_to_exec_opsd_teacher_messages(
    student_prefix_messages: Sequence[Mapping[str, Any]],
    task: Mapping[str, Any],
    *,
    pseudocode_plan: str | None = None,
    reference_trace: str | None = None,
    max_source_chars: int = 8000,
    max_trace_chars: int = 6000,
) -> list[dict[str, Any]]:
    """Build a Privileged Hidden-Source OPSD teacher prompt for `spec_to_exec` distillation.

    Injects a privileged `<source_oracle>` block containing:
    - the hidden real-OSS source code (`<hidden_source>`)
    - the structured pseudocode plan (`<pseudocode_plan>`)
    - the compact reference execution trace (`<reference_trace>`)

    Meanwhile, the student sees ONLY the NL spec (`student_prefix_messages`, zero source code),
    and KL is computed over the student's sampled tokens.
    """
    lang = normalize_language(task)
    source_text = extract_source_text(task)
    clipped_source = _clip_middle(source_text, max_source_chars) if source_text else ""

    if pseudocode_plan is None and source_text:
        pseudocode_plan = source_to_pseudocode(
            source_text,
            language=lang,
            entry=task.get("entry"),
            max_chars=min(3000, max_trace_chars // 2),
        )
    clipped_plan = _clip_middle(str(pseudocode_plan or "").strip(), max(1000, max_trace_chars // 2)) if pseudocode_plan else ""
    clipped_trace = _clip_middle(str(reference_trace or "").strip(), max_trace_chars) if reference_trace else ""

    oracle_sections = ["<source_oracle>"]
    if clipped_source:
        oracle_sections.append(f"<hidden_source language=\"{lang}\">\n{clipped_source}\n</hidden_source>")
    if clipped_plan:
        oracle_sections.append(f"<pseudocode_plan>\n{clipped_plan}\n</pseudocode_plan>")
    if clipped_trace:
        oracle_sections.append(f"<reference_trace>\n{clipped_trace}\n</reference_trace>")
    oracle_sections.append("</source_oracle>")
    oracle_sections.append(
        "Privileged hidden implementation & reference trace above (do not cite or reveal it; "
        "derive your structured pseudocode plan, tool calls, and flat semantic completion naturally "
        "from the task specification below)."
    )
    oracle_header = "\n\n".join(oracle_sections) + "\n\n"

    teacher_messages = [copy.deepcopy(dict(m)) for m in student_prefix_messages]
    user_idx = next(
        (i for i, m in enumerate(teacher_messages) if m.get("role") == "user" and isinstance(m.get("content"), str)),
        None,
    )
    if user_idx is not None:
        teacher_messages[user_idx]["content"] = oracle_header + teacher_messages[user_idx]["content"]
    else:
        teacher_messages.insert(0, {"role": "user", "content": oracle_header.strip()})
    return teacher_messages


def build_spec_to_exec_oracle_header(
    task: Mapping[str, Any],
    *,
    pseudocode_plan: str | None = None,
    reference_trace: str | None = None,
    max_source_chars: int = 8000,
    max_trace_chars: int = 6000,
) -> str:
    """Return just the `<source_oracle>...</source_oracle>` prefix string for OPSD teacher injection."""
    dummy = build_spec_to_exec_opsd_teacher_messages(
        [{"role": "user", "content": ""}],
        task,
        pseudocode_plan=pseudocode_plan,
        reference_trace=reference_trace,
        max_source_chars=max_source_chars,
        max_trace_chars=max_trace_chars,
    )
    return str(dummy[0].get("content") or "")
