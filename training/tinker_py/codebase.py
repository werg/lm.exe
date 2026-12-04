"""Virtual multi-file Python codebase index, AST slicer, in-memory importer, and causal code.load tracer.

Supports on-demand multi-file codebase loading (`code.load`) where only the
entry file (and optional `initialLoadedFiles`) + a compact repository manifest
are shown initially, and additional files/symbols/line ranges are loaded on demand.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib.abc
import importlib.machinery
import json
import re
import sys
import types
from typing import Any, Callable

from .repo_pages import bounded_load, view_revision
from .tracer import (
    CompactPythonTracer,
    TraceLimitError,
    _BranchMeta,
    _FrameState,
    _extract_branch_map,
    _format_value,
    _is_exact_container,
    _is_exact_scalar,
    _safe_exception_message,
)

CODE_LOAD_OPERATION = "code.load"
CODE_SEARCH_OPERATION = "code.search"
CODE_LIST_OPERATION = "code.list"
WHOLE_FILE_THRESHOLD_BYTES = 3072
MAX_CODE_LOAD_BATCH = 64
MAX_CODE_LOAD_RESPONSE_BYTES = 64_000
MAX_CODE_SEARCH_RESPONSE_BYTES = 32_000
MAX_CODE_LIST_RESPONSE_BYTES = 32_000
MAX_CODEBASE_FILES = 2048
MAX_CODEBASE_TOTAL_BYTES = 32 * 1024 * 1024
MAX_CODEBASE_FILE_BYTES = 524288
ADAPTIVE_MANIFEST_FILE_THRESHOLD = 120
GUEST_FILENAME_PREFIX = "<guest:"

CODE_LOAD_TOOL_DESCRIPTION = (
    "Load Python source code from repository files on demand. "
    'Pass {"arguments": [req1, ...]} where each request supports optional "mode": "file" | "range" | "outline" | "imports": '
    '{"path": "pkg/utils.py"} (whole file; prefer for small files <= 3 KB to save round-trips), '
    '{"path": "pkg/parser.py", "mode": "outline"} (compact AST outline of classes, functions, methods, and constants with exact line ranges), '
    '{"path": "pkg/parser.py", "mode": "imports"} (imports & exports with resolved repo-relative paths for dependency mapping), '
    '{"path": "pkg/parser.py", "symbol": "parse_expr"} (AST symbol snippet with imports & constants), '
    'or {"path": "pkg/parser.py", "startLine": 40, "endLine": 95} (bounded 1-based line range; start_line/end_line also accepted). '
    "Batch requests or set maxBytes for a smaller text page. Repeat the same request with cursor set to nextCursor to continue; retryFrom indexes the first unserved batch request."
)

CODE_SEARCH_TOOL_DESCRIPTION = (
    "Search source code across repository files deterministically (sorted by path, then 1-based line number). "
    'Pass {"arguments": [{"query": "...", "pathPrefix": "...", "glob": "*.py", '
    '"isRegex": false, "caseSensitive": false, "maxResults": 30, "contextLines": 0}]} '
    "(maxResults up to 100, contextLines up to 5). "
    "Returns {query, totalMatches, truncated, matches: [{path, line, text, contextBefore?, contextAfter?}]} capped at 32 KB."
)

CODE_LIST_TOOL_DESCRIPTION = (
    "List and paginate repository files and directory summaries deterministically. "
    'Pass {"arguments": [{"prefix": "...", "glob": "*.py", "includeSymbols": false, "maxEntries": 100, "offset": 0}]} '
    '(or {"arguments": []} for defaults; maxEntries up to 250). '
    "Returns {totalFiles, returned, truncated, directories: [{path, fileCount, totalBytes}], "
    "files: [{path, bytes, lines, symbols?}]} capped at 32 KB."
)

CODE_SEARCH_TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": CODE_SEARCH_OPERATION,
        "description": CODE_SEARCH_TOOL_DESCRIPTION,
        "parameters": {
            "type": "object",
            "properties": {
                "arguments": {
                    "type": "array",
                    "description": (
                        "Single-element array containing a code.search request object "
                        "({query, pathPrefix?, glob?, isRegex?, caseSensitive?, maxResults?, contextLines?})."
                    ),
                }
            },
            "required": ["arguments"],
        },
    },
}

CODE_LIST_TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": CODE_LIST_OPERATION,
        "description": CODE_LIST_TOOL_DESCRIPTION,
        "parameters": {
            "type": "object",
            "properties": {
                "arguments": {
                    "type": "array",
                    "description": (
                        "Optional single-element array containing a code.list request object "
                        "({prefix?, glob?, includeSymbols?, maxEntries?, offset?})."
                    ),
                }
            },
            "required": ["arguments"],
        },
    },
}

_CONST_NAME_RE = re.compile(r"^_?[A-Z][A-Z0-9_]*$")


def _demand(condition: bool, message: str) -> None:
    if not condition:
        raise TypeError(message)


def _json_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def normalize_rel_path(path: str) -> str:
    """Normalize a repository-relative POSIX path and reject traversal or invalid paths."""
    _demand(isinstance(path, str), "Repository path must be a string")
    raw = path.strip().replace("\\", "/")
    _demand(len(raw) > 0 and "\x00" not in raw, "Invalid repository path")
    while raw.startswith("./"):
        raw = raw[2:]
    raw = raw.lstrip("/")
    raw = re.sub(r"/+", "/", raw)
    parts = raw.split("/")
    _demand(
        len(parts) > 0 and all(p not in ("", ".", "..") for p in parts),
        f"Invalid repository path: {path!r}",
    )
    return "/".join(parts)


def guest_filename_for(rel_path: str) -> str:
    return f"{GUEST_FILENAME_PREFIX}{rel_path}>"


def rel_path_from_guest_filename(filename: str) -> str | None:
    if isinstance(filename, str) and filename.startswith(GUEST_FILENAME_PREFIX) and filename.endswith(">"):
        return filename[len(GUEST_FILENAME_PREFIX) : -1]
    return None


def is_multifile_task(obj: dict[str, Any]) -> bool:
    files = obj.get("files")
    return isinstance(files, dict) and len(files) > 0


def normalize_codebase_files(
    files: dict[str, str],
    entry_file: str,
    initial_loaded_files: list[str] | None = None,
) -> tuple[dict[str, str], str, list[str]]:
    """Validate and deterministically normalize multi-file task files, entryFile, and initialLoadedFiles."""
    _demand(
        isinstance(files, dict) and 0 < len(files) <= MAX_CODEBASE_FILES,
        f"files must be a dict with 1..{MAX_CODEBASE_FILES} entries",
    )
    norm_entries: list[tuple[str, str]] = []
    seen_paths: set[str] = set()
    total_bytes = 0
    for raw_path, content in files.items():
        norm_path = normalize_rel_path(raw_path)
        _demand(norm_path not in seen_paths, f"Duplicate normalized path: {norm_path!r}")
        _demand(isinstance(content, str), f"File content for {norm_path!r} must be a string")
        seen_paths.add(norm_path)
        file_bytes = len(content.encode("utf-8"))
        _demand(file_bytes <= MAX_CODEBASE_FILE_BYTES, f"File exceeds size limit: {norm_path!r}")
        total_bytes += file_bytes
        _demand(total_bytes <= MAX_CODEBASE_TOTAL_BYTES, "Total codebase size exceeds limit")
        norm_entries.append((norm_path, content))

    norm_entries.sort(key=lambda pair: pair[0])
    norm_files = dict(norm_entries)

    norm_entry = normalize_rel_path(entry_file)
    _demand(norm_entry in norm_files, f"entryFile {norm_entry!r} not found in files")

    if initial_loaded_files is None:
        norm_initial = [norm_entry]
    else:
        _demand(isinstance(initial_loaded_files, list), "initialLoadedFiles must be a list")
        norm_initial = []
        seen_init: set[str] = set()
        for raw_p in initial_loaded_files:
            np = normalize_rel_path(raw_p)
            _demand(np in norm_files, f"initialLoadedFiles entry {np!r} not found in files")
            if np not in seen_init:
                seen_init.add(np)
                norm_initial.append(np)
        if norm_entry not in seen_init:
            norm_initial.insert(0, norm_entry)

    # A large entry point or an eager preload list must still leave room for
    # navigation and execution. Only mark entire files as already observed.
    remaining = 16_384
    visible = []
    for path in norm_initial:
        cost = len(norm_files[path].encode()) + len(path.encode()) + 64
        if cost <= remaining:
            visible.append(path)
            remaining -= cost
    return norm_files, norm_entry, visible


@lru_cache(maxsize=4096)
def _ast_normalized_file_digest(src: str) -> str:
    try:
        digest_input = ast.dump(ast.parse(src), include_attributes=False)
    except SyntaxError:
        digest_input = src
    return hashlib.sha256(digest_input.encode("utf-8")).hexdigest()


def normalized_multifile_source_hash(files: dict[str, str], entry_file: str) -> str:
    """AST-normalized SHA-256 hash across all repository files + entryFile."""
    parts: list[list[str]] = [
        [rel_path, _ast_normalized_file_digest(files[rel_path])]
        for rel_path in sorted(files.keys())
    ]
    payload = _json_compact({"entryFile": entry_file, "files": parts})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SymbolEntry:
    name: str
    kind: str  # "function" | "async_function" | "class" | "constant" | "assign"
    start_line: int
    end_line: int
    methods: tuple[tuple[str, int, int], ...] = ()


@dataclass(frozen=True)
class FileIndex:
    path: str
    bytes: int
    lines: int
    symbols: tuple[SymbolEntry, ...]
    import_ranges: tuple[tuple[int, int], ...]
    constant_ranges: tuple[tuple[int, int, str], ...]


def _decorator_start_line(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> int:
    starts = [node.lineno]
    for dec in node.decorator_list:
        d_line = getattr(dec, "lineno", None)
        if isinstance(d_line, int):
            starts.append(d_line)
    return min(starts)


def _is_simple_constant_expr(node: ast.AST | None, depth: int = 0) -> bool:
    if node is None or depth > 4:
        return False
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.UnaryOp):
        return _is_simple_constant_expr(node.operand, depth + 1)
    if isinstance(node, ast.BinOp):
        return _is_simple_constant_expr(node.left, depth + 1) and _is_simple_constant_expr(node.right, depth + 1)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return len(node.elts) <= 16 and all(_is_simple_constant_expr(e, depth + 1) for e in node.elts)
    if isinstance(node, ast.Dict):
        return (
            len(node.keys) <= 16
            and all(k is not None and _is_simple_constant_expr(k, depth + 1) for k in node.keys)
            and all(_is_simple_constant_expr(v, depth + 1) for v in node.values)
        )
    if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)):
        # Allow simple constructors like re.compile(...), frozenset(...), tuple(...), namedtuple(...)
        return len(node.args) <= 4 and len(node.keywords) <= 4 and all(
            _is_simple_constant_expr(a, depth + 1) for a in node.args
        )
    return False


@lru_cache(maxsize=4096)
def index_file_symbols(source: str, path: str = "") -> FileIndex:
    """AST-index top-level functions, classes, constants, and imports for a Python file."""
    src_bytes = len(source.encode("utf-8"))
    src_lines = source.splitlines()
    line_count = len(src_lines)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return FileIndex(
            path=path,
            bytes=src_bytes,
            lines=line_count,
            symbols=(),
            import_ranges=(),
            constant_ranges=(),
        )

    symbols: list[SymbolEntry] = []
    import_ranges: list[tuple[int, int]] = []
    constant_ranges: list[tuple[int, int, str]] = []
    seen_sym_names: set[str] = set()

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            end = node.end_lineno or node.lineno
            import_ranges.append((node.lineno, end))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = _decorator_start_line(node)
            end = node.end_lineno or node.lineno
            kind = "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
            if node.name not in seen_sym_names:
                seen_sym_names.add(node.name)
                symbols.append(SymbolEntry(name=node.name, kind=kind, start_line=start, end_line=end))
        elif isinstance(node, ast.ClassDef):
            start = _decorator_start_line(node)
            end = node.end_lineno or node.lineno
            methods: list[tuple[str, int, int]] = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_start = _decorator_start_line(item)
                    m_end = item.end_lineno or item.lineno
                    methods.append((item.name, m_start, m_end))
            if node.name not in seen_sym_names:
                seen_sym_names.add(node.name)
                symbols.append(
                    SymbolEntry(
                        name=node.name,
                        kind="class",
                        start_line=start,
                        end_line=end,
                        methods=tuple(methods),
                    )
                )
        elif isinstance(node, ast.Assign):
            start = node.lineno
            end = node.end_lineno or node.lineno
            span_lines = end - start + 1
            simple_val = _is_simple_constant_expr(node.value)
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    name = tgt.id
                    is_const = bool(_CONST_NAME_RE.match(name)) or (simple_val and not name.startswith("__"))
                    kind = "constant" if is_const else "assign"
                    if name not in seen_sym_names:
                        seen_sym_names.add(name)
                        symbols.append(SymbolEntry(name=name, kind=kind, start_line=start, end_line=end))
                    if is_const and span_lines <= 6 and name != "__all__":
                        constant_ranges.append((start, end, name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            start = node.lineno
            end = node.end_lineno or node.lineno
            span_lines = end - start + 1
            name = node.target.id
            simple_val = _is_simple_constant_expr(node.value)
            is_const = bool(_CONST_NAME_RE.match(name)) or (simple_val and not name.startswith("__"))
            kind = "constant" if is_const else "assign"
            if name not in seen_sym_names:
                seen_sym_names.add(name)
                symbols.append(SymbolEntry(name=name, kind=kind, start_line=start, end_line=end))
            if is_const and span_lines <= 6 and node.value is not None and name != "__all__":
                constant_ranges.append((start, end, name))

    return FileIndex(
        path=path,
        bytes=src_bytes,
        lines=line_count,
        symbols=tuple(symbols),
        import_ranges=tuple(import_ranges),
        constant_ranges=tuple(constant_ranges),
    )


def resolve_enclosing_top_level_symbol(index: FileIndex, lineno: int) -> str | None:
    """Resolve the enclosing top-level function or class name for a 1-based line number."""
    for sym in index.symbols:
        if sym.kind in ("function", "async_function", "class") and sym.start_line <= lineno <= sym.end_line:
            return sym.name
    return None


def _posix_dirname(rel_path: str) -> str:
    return rel_path.rsplit("/", 1)[0] if "/" in rel_path else "."


def _posix_basename(rel_path: str) -> str:
    return rel_path.rsplit("/", 1)[-1]


def _format_byte_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024.0 * 1024.0):.1f} MB"
    return f"{num_bytes / 1024.0:.1f} KB"


def _truncate_dir_depth(dir_key: str, max_depth: int) -> str:
    if dir_key == ".":
        return "."
    parts = dir_key.split("/")
    if len(parts) <= max_depth:
        return dir_key
    return "/".join(parts[:max_depth])


def _format_manifest_file_line(
    path: str,
    src: str,
    loaded_set: set[str],
    *,
    large_repo: bool,
    sym_limit: int,
    char_limit: int,
) -> str:
    idx = index_file_symbols(src, path)
    size_kb = idx.bytes / 1024.0
    loaded_tag = " [loaded]" if path in loaded_set else ""
    if large_repo:
        callables = [
            s.name
            for s in idx.symbols
            if s.kind in ("class", "function", "async_function") and not s.name.startswith("_")
        ]
        private_callables = [
            s.name
            for s in idx.symbols
            if s.kind in ("class", "function", "async_function")
            and s.name.startswith("_")
            and not s.name.startswith("__")
        ]
        constants = [
            s.name
            for s in idx.symbols
            if s.kind == "constant" and not s.name.startswith("__")
        ]
        display_syms = [*callables, *private_callables, *constants]
    else:
        display_syms = [
            s.name
            for s in idx.symbols
            if s.kind in ("function", "async_function", "class", "constant") and not s.name.startswith("__")
        ]
    if not display_syms:
        display_syms = [s.name for s in idx.symbols if not s.name.startswith("__")]

    truncated = False
    if len(display_syms) > sym_limit:
        shown = display_syms[:sym_limit]
        truncated = True
    else:
        shown = list(display_syms)

    if char_limit > 0 and shown:
        bounded: list[str] = []
        used = 0
        for sym in shown:
            add_len = len(sym) + (2 if bounded else 0)
            if bounded and used + add_len > char_limit:
                truncated = True
                break
            bounded.append(sym)
            used += add_len
        shown = bounded

    if truncated and sym_limit > 0:
        shown = [*shown, "..."]

    if shown:
        return f"- {path} ({size_kb:.1f} KB, {idx.lines} lines){loaded_tag}: {', '.join(shown)}"
    return f"- {path} ({size_kb:.1f} KB, {idx.lines} lines){loaded_tag}"


def render_adaptive_directory_manifest(
    files: dict[str, str],
    norm_entry: str,
    loaded_set: set[str],
    *,
    sym_limit: int,
    char_limit: int,
    format_row: Callable = _format_manifest_file_line,
) -> str:
    max_neighborhood_files = 30
    max_summary_dirs = 60
    max_manifest_chars = 11_500

    all_paths = sorted(files.keys())
    file_bytes: dict[str, int] = {p: len(files[p].encode("utf-8")) for p in all_paths}
    total_bytes = sum(file_bytes.values())

    entry_dir = _posix_dirname(norm_entry)
    neighborhood: list[str] = []
    neighborhood_set: set[str] = set()

    def _add_neighbor(p: str) -> None:
        if len(neighborhood) >= max_neighborhood_files:
            return
        if p in files and p not in neighborhood_set:
            neighborhood_set.add(p)
            neighborhood.append(p)

    _add_neighbor(norm_entry)
    for p in sorted(loaded_set):
        _add_neighbor(p)
    for p in all_paths:
        if len(neighborhood) >= max_neighborhood_files:
            break
        if _posix_dirname(p) == entry_dir:
            _add_neighbor(p)

    neighborhood_dirs = {_posix_dirname(p) for p in neighborhood}
    other_paths = [p for p in all_paths if p not in neighborhood_set]

    def _group_dirs(max_depth: int) -> dict[str, tuple[list[str], int]]:
        groups: dict[str, tuple[list[str], int]] = {}
        for p in other_paths:
            raw_dir = _posix_dirname(p)
            key = _truncate_dir_depth(raw_dir, max_depth) if max_depth > 0 else raw_dir
            rec = groups.get(key)
            if rec is None:
                groups[key] = ([p], file_bytes[p])
            else:
                rec[0].append(p)
                groups[key] = (rec[0], rec[1] + file_bytes[p])
        return groups

    dir_groups = _group_dirs(0)
    if len(dir_groups) > max_summary_dirs:
        for depth in (3, 2, 1):
            dir_groups = _group_dirs(depth)
            if len(dir_groups) <= max_summary_dirs:
                break

    sorted_dirs = sorted(dir_groups.items(), key=lambda kv: kv[0])

    lines: list[str] = [
        f"Repository manifest ({len(all_paths)} files, {_format_byte_size(total_bytes)}; adaptive directory summary):",
        "Hint: use `code.list` to browse directories/files, `code.search` to locate symbols/text, and `code.load` to read files/symbols/line ranges.",
        f"Entry & neighborhood ({len(neighborhood)} file{'' if len(neighborhood) == 1 else 's'}):",
    ]
    for p in neighborhood:
        lines.append(
            format_row(
                p,
                files[p],
                loaded_set,
                large_repo=True,
                sym_limit=sym_limit,
                char_limit=char_limit,
            )
        )

    if other_paths:
        dir_word = "directory" if len(sorted_dirs) == 1 else "directories"
        file_word = "file" if len(other_paths) == 1 else "files"
        lines.append(f"Directories ({len(other_paths)} other {file_word} across {len(sorted_dirs)} {dir_word}):")
        used_chars = sum(len(ln) + 1 for ln in lines)
        shown_dirs = 0
        for i, (dir_key, (dir_files, dir_bytes)) in enumerate(sorted_dirs):
            display_dir = "./" if dir_key == "." else f"{dir_key}/"
            prefix_strip = "" if dir_key == "." else f"{dir_key}/"
            samples: list[str] = []
            sample_chars = 0
            for fp in dir_files:
                if len(samples) >= 3:
                    break
                label = fp[len(prefix_strip) :] if prefix_strip and fp.startswith(prefix_strip) else fp
                if len(label) > 28:
                    label = _posix_basename(fp)
                next_chars = sample_chars + (2 if samples else 0) + len(label)
                if samples and next_chars > 60:
                    break
                samples.append(label)
                sample_chars = next_chars
            n = len(dir_files)
            if dir_key in neighborhood_dirs:
                count_label = f"{n} more file{'' if n == 1 else 's'}"
            else:
                count_label = f"{n} file{'' if n == 1 else 's'}"
            row = f"- {display_dir} ({count_label}, {dir_bytes / 1024.0:.1f} KB, sample: {', '.join(samples)})"
            reserve = 140 if i < len(sorted_dirs) - 1 else 0
            if shown_dirs >= max_summary_dirs or (used_chars + len(row) + 1 + reserve > max_manifest_chars):
                rem_dirs = len(sorted_dirs) - i
                rem_files = sum(len(item[1][0]) for item in sorted_dirs[i:])
                rem_bytes = sum(item[1][1] for item in sorted_dirs[i:])
                rem_word = "directory" if rem_dirs == 1 else "directories"
                lines.append(
                    f"- ... (+{rem_dirs} more {rem_word}, {rem_files} files, "
                    f"{rem_bytes / 1024.0:.1f} KB; use code.list to explore)"
                )
                break
            lines.append(row)
            used_chars += len(row) + 1
            shown_dirs += 1

    return "\n".join(lines)


def render_repo_manifest(
    files: dict[str, str],
    entry_file: str,
    initial_loaded_files: list[str] | None = None,
    *,
    max_symbols_per_file: int | None = None,
    max_symbol_chars_per_file: int | None = None,
) -> str:
    """Render a deterministic compact repository manifest for the initial user prompt.

    For <= 120 files, lists every file's path, size/lines, and top-level symbols.
    For > 120 files (up to 2,048 files), automatically switches to a compact
    hierarchical directory-summary + entry-file neighborhood manifest (< 12 KB).
    """
    norm_entry = normalize_rel_path(entry_file)
    loaded_set = set(initial_loaded_files) if initial_loaded_files is not None else {norm_entry}
    ordered_paths = [norm_entry] + sorted(p for p in files.keys() if p != norm_entry)
    file_count = len(ordered_paths)

    if max_symbols_per_file is None:
        if file_count <= 40:
            sym_limit = 12
        elif file_count <= 100:
            sym_limit = 8
        else:
            sym_limit = 6
    else:
        sym_limit = max(0, max_symbols_per_file)

    if max_symbol_chars_per_file is None:
        if file_count <= 40:
            char_limit = 0  # Unlimited for small repos (preserves exact behavior).
        elif file_count <= 100:
            char_limit = 140
        else:
            char_limit = 96
    else:
        char_limit = max(0, max_symbol_chars_per_file)

    if file_count > ADAPTIVE_MANIFEST_FILE_THRESHOLD:
        return render_adaptive_directory_manifest(
            files,
            norm_entry,
            loaded_set,
            sym_limit=sym_limit,
            char_limit=char_limit,
        )

    large_repo = file_count > 40

    lines = [
        "Repository files (call `code.load` on demand; load small files whole to save round-trips, "
        "or specific symbols from large files to save tokens):"
    ]
    for path in ordered_paths:
        lines.append(
            _format_manifest_file_line(
                path,
                files[path],
                loaded_set,
                large_repo=large_repo,
                sym_limit=sym_limit,
                char_limit=char_limit,
            )
        )
    return "\n".join(lines)


def _merge_line_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e + 1:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def _build_symbol_snippet(
    src_lines: list[str],
    index: FileIndex,
    target_start: int,
    target_end: int,
    *,
    max_const_lines: int = 15,
    max_const_bytes: int = 1200,
) -> str:
    """Assemble module imports + bounded simple top-level constants + target symbol snippet."""
    selected: list[tuple[int, int]] = []
    for s, e in index.import_ranges:
        if e < target_start or s > target_end:
            selected.append((s, e))

    const_lines_used = 0
    const_bytes_used = 0
    for s, e, _name in index.constant_ranges:
        if not (e < target_start or s > target_end):
            continue
        span = e - s + 1
        chunk = "\n".join(src_lines[s - 1 : e])
        chunk_bytes = len(chunk.encode("utf-8"))
        if const_lines_used + span > max_const_lines or const_bytes_used + chunk_bytes > max_const_bytes:
            continue
        const_lines_used += span
        const_bytes_used += chunk_bytes
        selected.append((s, e))

    selected.append((target_start, target_end))
    merged = _merge_line_ranges(selected)

    blocks: list[str] = []
    prev_end: int | None = None
    for s, e in merged:
        if prev_end is not None and s > prev_end + 1:
            blocks.append(f"# ... (lines {prev_end + 1}-{s - 1} omitted)")
        blocks.append("\n".join(src_lines[s - 1 : e]))
        prev_end = e
    return "\n".join(blocks)


def _normalize_code_load_requests(requests: Any) -> list[Any]:
    if isinstance(requests, dict):
        return [requests]
    if isinstance(requests, (list, tuple)):
        items = list(requests)
        # Gracefully unwrap a single nested list of request dicts, e.g. {"arguments": [[req1, req2]]}.
        if len(items) == 1 and isinstance(items[0], (list, tuple)):
            return list(items[0])
        return items
    return [requests]


def _safe_unparse(node: ast.AST | None, max_chars: int = 80) -> str:
    if node is None:
        return ""
    try:
        text = ast.unparse(node).replace("\n", " ")
    except Exception:
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def _format_py_func_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    args_str = _safe_unparse(node.args, max_chars=90)
    ret_str = f" -> {_safe_unparse(node.returns, max_chars=40)}" if node.returns is not None else ""
    decs = [f"@{_safe_unparse(d, max_chars=32)}" for d in node.decorator_list[:2]]
    dec_prefix = (" ".join(decs) + " ") if decs else ""
    return f"{dec_prefix}{prefix}{node.name}({args_str}){ret_str}"


def build_python_outline(source: str, rel_path: str) -> dict[str, Any]:
    """Build a compact AST structural outline of a Python file with exact 1-based line ranges."""
    src_bytes = len(source.encode("utf-8"))
    src_lines = source.splitlines()
    total_lines = len(src_lines)
    entries: list[dict[str, Any]] = []
    import_spans: list[tuple[int, int]] = []

    try:
        tree = ast.parse(source)
    except SyntaxError:
        header = f"# Outline: {rel_path} ({total_lines} lines, {src_bytes} bytes)"
        return {
            "entries": [],
            "content": header,
            "total_lines": total_lines,
            "full_bytes": src_bytes,
            "bytes": len(header.encode("utf-8")),
        }

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            import_spans.append((node.lineno, node.end_lineno or node.lineno))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = _decorator_start_line(node)
            end = node.end_lineno or node.lineno
            sig = _format_py_func_signature(node)
            entries.append({
                "name": node.name,
                "kind": "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function",
                "exported": not node.name.startswith("_"),
                "signature": sig,
                "startLine": start,
                "endLine": end,
            })
        elif isinstance(node, ast.ClassDef):
            start = _decorator_start_line(node)
            end = node.end_lineno or node.lineno
            bases = ", ".join(_safe_unparse(b, max_chars=32) for b in node.bases[:4])
            decs = [f"@{_safe_unparse(d, max_chars=32)}" for d in node.decorator_list[:2]]
            dec_prefix = (" ".join(decs) + " ") if decs else ""
            sig = f"{dec_prefix}class {node.name}({bases})" if bases else f"{dec_prefix}class {node.name}"
            methods: list[dict[str, Any]] = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_start = _decorator_start_line(item)
                    m_end = item.end_lineno or item.lineno
                    methods.append({
                        "name": item.name,
                        "kind": "async_method" if isinstance(item, ast.AsyncFunctionDef) else "method",
                        "signature": _format_py_func_signature(item),
                        "startLine": m_start,
                        "endLine": m_end,
                    })
            entries.append({
                "name": node.name,
                "kind": "class",
                "exported": not node.name.startswith("_"),
                "signature": sig,
                "startLine": start,
                "endLine": end,
                "methods": methods,
            })
        elif isinstance(node, ast.Assign):
            start = node.lineno
            end = node.end_lineno or node.lineno
            val_preview = _safe_unparse(node.value, max_chars=48)
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    is_const = bool(_CONST_NAME_RE.match(tgt.id)) or tgt.id == "__all__"
                    if is_const or _is_simple_constant_expr(node.value):
                        entries.append({
                            "name": tgt.id,
                            "kind": "export" if tgt.id == "__all__" else "const",
                            "exported": not tgt.id.startswith("_") or tgt.id == "__all__",
                            "signature": f"{tgt.id} = {val_preview}" if val_preview else tgt.id,
                            "startLine": start,
                            "endLine": end,
                        })
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            start = node.lineno
            end = node.end_lineno or node.lineno
            name = node.target.id
            ann = _safe_unparse(node.annotation, max_chars=36)
            val_preview = _safe_unparse(node.value, max_chars=36) if node.value is not None else ""
            sig = f"{name}: {ann} = {val_preview}" if val_preview else f"{name}: {ann}"
            entries.append({
                "name": name,
                "kind": "const" if bool(_CONST_NAME_RE.match(name)) else "var",
                "exported": not name.startswith("_"),
                "signature": sig,
                "startLine": start,
                "endLine": end,
            })

    out_lines = [f"# Outline: {rel_path} ({total_lines} lines, {src_bytes} bytes)"]
    if import_spans:
        merged = _merge_line_ranges(import_spans)
        span_str = ", ".join(f"L{s}" if s == e else f"L{s}-L{e}" for s, e in merged)
        out_lines.append(f"imports [{span_str}]")
    for entry in entries:
        rng = f"L{entry['startLine']}" if entry["startLine"] == entry["endLine"] else f"L{entry['startLine']}-L{entry['endLine']}"
        out_lines.append(f"{entry['signature']} [{rng}]")
        for m in entry.get("methods") or ():
            m_rng = f"L{m['startLine']}" if m["startLine"] == m["endLine"] else f"L{m['startLine']}-L{m['endLine']}"
            out_lines.append(f"  {m['signature']} [{m_rng}]")
    content = "\n".join(out_lines)
    return {
        "entries": entries,
        "content": content,
        "total_lines": total_lines,
        "full_bytes": src_bytes,
        "bytes": len(content.encode("utf-8")),
    }


def _resolve_python_module_to_file(files: dict[str, str], dotted: str) -> str | None:
    if not dotted:
        return None
    rel_base = dotted.replace(".", "/")
    for cand in (rel_base + ".py", rel_base + "/__init__.py"):
        if cand in files:
            return cand
    return None


def resolve_virtual_python_import(
    files: dict[str, str],
    from_file: str,
    module: str | None,
    level: int = 0,
    imported_names: list[str] | None = None,
) -> tuple[str | None, list[str]]:
    """Resolve a Python import statement against the virtual repo `files` map."""
    _mod_name, pkg_name = module_name_and_package_for(from_file)
    base_pkg = pkg_name
    if level > 0:
        pkg_parts = base_pkg.split(".") if base_pkg else []
        up = level - 1
        if up > len(pkg_parts):
            return None, []
        prefix_parts = pkg_parts[: len(pkg_parts) - up] if up > 0 else list(pkg_parts)
        if module:
            target_dotted = ".".join([*prefix_parts, module])
        else:
            target_dotted = ".".join(prefix_parts)
    else:
        target_dotted = module or ""

    primary = _resolve_python_module_to_file(files, target_dotted)
    resolved_list: list[str] = [primary] if primary else []
    if imported_names:
        for nm in imported_names:
            if not nm or nm == "*":
                continue
            sub_dotted = f"{target_dotted}.{nm}" if target_dotted else nm
            sub_path = _resolve_python_module_to_file(files, sub_dotted)
            if sub_path and sub_path not in resolved_list:
                resolved_list.append(sub_path)
    if primary is None and len(resolved_list) == 1:
        primary = resolved_list[0]
    return primary, resolved_list


def build_python_imports(files: dict[str, str], source: str, rel_path: str) -> dict[str, Any]:
    """Extract Python imports & exports with resolved repo-relative paths."""
    src_lines = source.splitlines()
    total_lines = len(src_lines)
    imports: list[dict[str, Any]] = []
    exports: list[dict[str, Any]] = []

    try:
        tree = ast.parse(source)
    except SyntaxError:
        content = f"# Imports & Exports: {rel_path} ({total_lines} lines)\nImports: (parse error)"
        return {"imports": [], "exports": [], "total_lines": total_lines, "bytes": len(content.encode("utf-8")), "content": content}

    explicit_all: list[str] | None = None
    top_defs: dict[str, tuple[str, int, int]] = {}

    def _visit_import_node(node: ast.AST) -> None:
        if isinstance(node, ast.Import):
            start = node.lineno
            end = node.end_lineno or node.lineno
            for alias in node.names:
                primary, resolved_paths = resolve_virtual_python_import(files, rel_path, alias.name, level=0)
                imports.append({
                    "kind": "import",
                    "module": alias.name,
                    "names": [f"{alias.name} as {alias.asname}" if alias.asname else alias.name],
                    "level": 0,
                    "resolvedPath": primary,
                    "resolvedPaths": resolved_paths,
                    "startLine": start,
                    "endLine": end,
                })
        elif isinstance(node, ast.ImportFrom):
            start = node.lineno
            end = node.end_lineno or node.lineno
            raw_names = [a.name for a in node.names]
            display_names = [f"{a.name} as {a.asname}" if a.asname else a.name for a in node.names]
            primary, resolved_paths = resolve_virtual_python_import(
                files, rel_path, node.module, level=node.level, imported_names=raw_names
            )
            spec = ("." * node.level) + (node.module or "")
            imports.append({
                "kind": "from_import",
                "module": spec,
                "names": display_names,
                "level": node.level,
                "resolvedPath": primary,
                "resolvedPaths": resolved_paths,
                "startLine": start,
                "endLine": end,
            })

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            _visit_import_node(node)
        elif isinstance(node, (ast.If, ast.Try)):
            for sub in ast.iter_child_nodes(node):
                if isinstance(sub, (ast.Import, ast.ImportFrom)):
                    _visit_import_node(sub)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_defs[node.name] = (
                "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function",
                _decorator_start_line(node),
                node.end_lineno or node.lineno,
            )
        elif isinstance(node, ast.ClassDef):
            top_defs[node.name] = ("class", _decorator_start_line(node), node.end_lineno or node.lineno)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    if tgt.id == "__all__" and isinstance(node.value, (ast.List, ast.Tuple)):
                        vals = [
                            el.value for el in node.value.elts
                            if isinstance(el, ast.Constant) and isinstance(el.value, str)
                        ]
                        explicit_all = vals
                    elif bool(_CONST_NAME_RE.match(tgt.id)) or not tgt.id.startswith("_"):
                        top_defs[tgt.id] = ("const", node.lineno, node.end_lineno or node.lineno)

    if explicit_all is not None:
        for name in explicit_all:
            if name in top_defs:
                kind, s, e = top_defs[name]
                exports.append({"name": name, "kind": kind, "startLine": s, "endLine": e})
            else:
                exports.append({"name": name, "kind": "re-export", "startLine": 1, "endLine": 1})
    else:
        for name, (kind, s, e) in top_defs.items():
            if not name.startswith("_"):
                exports.append({"name": name, "kind": kind, "startLine": s, "endLine": e})

    lines = [f"# Imports & Exports: {rel_path} ({total_lines} lines)"]
    if imports:
        lines.append("Imports:")
        for imp in imports:
            target = imp["resolvedPath"] or (", ".join(imp["resolvedPaths"]) if imp["resolvedPaths"] else "(external/stdlib)")
            if imp["kind"] == "from_import":
                lines.append(f"- L{imp['startLine']}: from {imp['module']} import {', '.join(imp['names'])} -> {target}")
            else:
                lines.append(f"- L{imp['startLine']}: import {', '.join(imp['names'])} -> {target}")
    else:
        lines.append("Imports: (none)")
    if exports:
        lines.append("Exports:")
        for exp in exports:
            rng = f"L{exp['startLine']}" if exp["startLine"] == exp["endLine"] else f"L{exp['startLine']}-L{exp['endLine']}"
            lines.append(f"- {rng}: {exp['kind']} {exp['name']}")
    else:
        lines.append("Exports: (none)")
    content = "\n".join(lines)
    return {
        "imports": imports,
        "exports": exports,
        "total_lines": total_lines,
        "bytes": len(content.encode("utf-8")),
        "content": content,
    }


def serve_code_load(
    files: dict[str, str],
    requests: Any,
    *,
    max_response_bytes: int = MAX_CODE_LOAD_RESPONSE_BYTES,
) -> list[dict[str, Any]]:
    """Serve flexible, batchable `code.load` requests against an in-memory `files` dict.

    Supports:
    - Whole file: {"path": "pkg/utils.py"} (or mode="file")
    - Structural outline: {"path": "pkg/parser.py", "mode": "outline"}
    - Imports & exports: {"path": "pkg/parser.py", "mode": "imports"}
    - Symbol snippet: {"path": "pkg/parser.py", "symbol": "parse_expr"} (or "ClassName.method")
    - Line range: {"path": "pkg/parser.py", "startLine": 40, "endLine": 95} (or start_line/end_line)

    Missing files/symbols return clean structured error dicts without raising.
    Deduplicates identical requests in a batch and caps cumulative response size.
    """
    req_list = _normalize_code_load_requests(requests)
    if not req_list:
        return bounded_load(files, [(0, {}, {"error": "empty code.load request list"})], 1, max_response_bytes)
    return bounded_load(files, _load_items(files, req_list), len(req_list), max_response_bytes)


def _load_items(files, req_list):
    index_cache: dict[str, FileIndex] = {}

    def _get_index(path: str) -> FileIndex:
        idx = index_cache.get(path)
        if idx is None:
            idx = index_file_symbols(files[path], path)
            index_cache[path] = idx
        return idx

    seen_keys: set[str] = set()

    for index, raw_req in enumerate(req_list[:MAX_CODE_LOAD_BATCH]):
        if not isinstance(raw_req, dict):
            yield index, raw_req, {"error": "invalid request: expected object with 'path'"}
            continue

        raw_path = raw_req.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            yield index, raw_req, {"error": "missing or invalid 'path'", "available_files": sorted(files.keys())[:32]}
            continue

        try:
            norm_path = normalize_rel_path(raw_path)
        except TypeError:
            yield index, raw_req, {"path": raw_path, "error": "file not found", "available_files": sorted(files.keys())[:32]}
            continue

        if norm_path not in files:
            yield index, raw_req, {"path": norm_path, "error": "file not found", "available_files": sorted(files.keys())[:32]}
            continue

        raw_mode = raw_req.get("mode")
        mode: str | None = None
        if raw_mode is not None:
            if not isinstance(raw_mode, str) or raw_mode.strip().lower() not in ("file", "range", "symbol", "outline", "imports"):
                yield index, raw_req, {
                    "path": norm_path,
                    "error": f"invalid mode {raw_mode!r}; expected 'file', 'range', 'symbol', 'outline', or 'imports'",
                }
                continue
            mode = raw_mode.strip().lower()

        raw_start = raw_req.get("startLine") if "startLine" in raw_req else raw_req.get("start_line")
        raw_end = raw_req.get("endLine") if "endLine" in raw_req else raw_req.get("end_line")
        has_symbol = "symbol" in raw_req and raw_req["symbol"] is not None
        has_range = raw_start is not None or raw_end is not None

        # Deduplicate normalized requests within the same batch.
        if mode == "outline":
            dedup_key = _json_compact(["outline", norm_path])
        elif mode == "imports":
            dedup_key = _json_compact(["imports", norm_path])
        elif (mode is None or mode == "symbol") and has_symbol:
            dedup_key = _json_compact(["symbol", norm_path, str(raw_req["symbol"]).strip()])
        elif mode == "range" or (mode is None and has_range):
            dedup_key = _json_compact(["range", norm_path, raw_start, raw_end])
        else:
            dedup_key = _json_compact(["file", norm_path])
        dedup_key += _json_compact([raw_req.get("cursor"), raw_req.get("maxBytes")])
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        src = files[norm_path]
        src_lines = src.splitlines()
        total_lines = len(src_lines)

        item: dict[str, Any]
        if mode == "outline":
            outlined = build_python_outline(src, norm_path)
            item = {
                "path": norm_path,
                "mode": "outline",
                "total_lines": total_lines,
                "totalLines": total_lines,
                "bytes": outlined["bytes"],
                "fullBytes": outlined["full_bytes"],
                "entries": outlined["entries"],
                "content": outlined["content"],
            }
        elif mode == "imports":
            imp_info = build_python_imports(files, src, norm_path)
            item = {
                "path": norm_path,
                "mode": "imports",
                "total_lines": total_lines,
                "totalLines": total_lines,
                "bytes": imp_info["bytes"],
                "imports": imp_info["imports"],
                "exports": imp_info["exports"],
                "content": imp_info["content"],
            }
        elif (mode is None or mode == "symbol") and has_symbol:
            sym_name = str(raw_req["symbol"]).strip()
            idx = _get_index(norm_path)
            target_start: int | None = None
            target_end: int | None = None

            if "." in sym_name:
                cls_name, meth_name = sym_name.split(".", 1)
                for s in idx.symbols:
                    if s.kind == "class" and s.name == cls_name:
                        for m_name, m_start, m_end in s.methods:
                            if m_name == meth_name:
                                target_start, target_end = m_start, m_end
                                break
                        break
            else:
                for s in idx.symbols:
                    if s.name == sym_name:
                        target_start, target_end = s.start_line, s.end_line
                        break

            if target_start is None or target_end is None:
                yield index, raw_req, {
                    "path": norm_path,
                    "symbol": sym_name,
                    "error": "symbol not found",
                    "available_symbols": [s.name for s in idx.symbols],
                }
                continue

            snippet = _build_symbol_snippet(src_lines, idx, target_start, target_end)
            item = {
                "path": norm_path,
                "mode": "symbol",
                "symbol": sym_name,
                "start_line": target_start,
                "end_line": target_end,
                "lines": target_end - target_start + 1,
                "bytes": len(snippet.encode("utf-8")),
                "content": snippet,
            }
        elif mode == "range" or (mode is None and has_range):
            start_val = 1 if raw_start is None else raw_start
            if isinstance(start_val, bool) or not isinstance(start_val, int):
                yield index, raw_req, {"path": norm_path, "error": "invalid start_line"}
                continue
            if raw_end is not None and (isinstance(raw_end, bool) or not isinstance(raw_end, int)):
                yield index, raw_req, {"path": norm_path, "error": "invalid end_line"}
                continue
            if total_lines == 0:
                start_line = 1
                end_line = 0
                sliced = ""
            else:
                start_line = max(1, min(start_val, total_lines))
                default_end = min(total_lines, start_line + 199)
                end_line = default_end if raw_end is None else max(start_line, min(raw_end, total_lines))
                sliced = "\n".join(src_lines[start_line - 1 : end_line])
            item = {
                "path": norm_path,
                "mode": "range",
                "start_line": start_line,
                "end_line": end_line,
                "total_lines": total_lines,
                "lines": max(0, end_line - start_line + 1),
                "bytes": len(sliced.encode("utf-8")),
                "content": sliced,
            }
        else:
            item = {
                "path": norm_path,
                "mode": "file",
                "lines": total_lines,
                "bytes": len(src.encode("utf-8")),
                "content": src,
            }

        yield index, raw_req, item
    if len(req_list) > MAX_CODE_LOAD_BATCH:
        yield MAX_CODE_LOAD_BATCH, {}, {"retryFrom": MAX_CODE_LOAD_BATCH}


def _normalize_filter_prefix(raw_prefix: Any) -> str | None:
    if raw_prefix is None or raw_prefix == "":
        return ""
    if not isinstance(raw_prefix, str) or "\x00" in raw_prefix:
        return None
    cleaned = raw_prefix.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = re.sub(r"/+", "/", cleaned.lstrip("/"))
    if cleaned in ("", "."):
        return ""
    if cleaned == ".." or cleaned.startswith("../") or "/../" in cleaned or cleaned.endswith("/.."):
        return None
    return cleaned


def _compile_glob_matcher(raw_glob: Any) -> tuple[Callable[[str], bool] | None, str | None]:
    if raw_glob is None or raw_glob == "":
        return None, None
    if not isinstance(raw_glob, str) or len(raw_glob) > 256 or "\x00" in raw_glob:
        return None, "Invalid glob pattern"
    pattern = raw_glob.replace("\\", "/").strip()
    while pattern.startswith("./"):
        pattern = pattern[2:]
    pattern = pattern.lstrip("/")
    if not pattern:
        return None, None

    match_basename_only = "/" not in pattern
    parts: list[str] = ["^"]
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                while i + 1 < n and pattern[i + 1] == "*":
                    i += 1
                if i + 1 < n and pattern[i + 1] == "/":
                    parts.append("(?:.*/)?")
                    i += 2
                else:
                    parts.append(".*")
                    i += 1
            else:
                parts.append("[^/]*")
                i += 1
        elif ch == "?":
            parts.append("[^/]")
            i += 1
        elif ch == "{":
            close = pattern.find("}", i + 1)
            if close > i + 1:
                alts = [re.escape(part) for part in pattern[i + 1 : close].split(",")]
                parts.append(f"(?:{'|'.join(alts)})")
                i = close + 1
            else:
                parts.append(r"\{")
                i += 1
        elif ch == "[":
            close = pattern.find("]", i + 1)
            if close > i + 1:
                inner = pattern[i + 1 : close]
                if inner.startswith("!") or inner.startswith("^"):
                    inner = "^" + inner[1:]
                parts.append(f"[{inner.replace(chr(92), chr(92) * 2)}]")
                i = close + 1
            else:
                parts.append(r"\[")
                i += 1
        else:
            parts.append(re.escape(ch))
            i += 1
    parts.append("$")

    try:
        compiled = re.compile("".join(parts))
    except re.error as exc:
        return None, f"Invalid glob pattern: {exc}"

    if match_basename_only:
        return (lambda rel_path: compiled.match(_posix_basename(rel_path)) is not None), None
    return (lambda rel_path: compiled.match(rel_path) is not None), None


def _unwrap_single_tool_request(raw: Any, *, allow_empty: bool = False) -> dict[str, Any] | None:
    if raw is None:
        return {} if allow_empty else None
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (list, tuple)):
        items = list(raw)
        if len(items) == 1 and isinstance(items[0], (list, tuple)):
            items = list(items[0])
        if len(items) == 0:
            return {} if allow_empty else None
        first = items[0]
        if first is None:
            return {} if allow_empty else None
        return first if isinstance(first, dict) else None
    return None


def _clamp_int(raw: Any, fallback: int, min_val: int, max_val: int) -> int:
    if raw is None or isinstance(raw, bool):
        return fallback
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return fallback
    return max(min_val, min(max_val, val))


def _truncate_search_line(line: str, max_chars: int = 400) -> str:
    return line[: max_chars - 3] + "..." if len(line) > max_chars else line


def serve_code_search(
    files: dict[str, str],
    request: Any,
    *,
    max_response_bytes: int = MAX_CODE_SEARCH_RESPONSE_BYTES,
) -> dict[str, Any]:
    """Deterministically search across all codebase files (literal substring or safe regex)."""
    req = _unwrap_single_tool_request(request, allow_empty=False)
    if req is None:
        return {
            "query": "",
            "totalMatches": 0,
            "truncated": False,
            "matches": [],
            "error": "Invalid code.search request: expected an object {query, ...} or single-element list",
        }

    query = req.get("query")
    if not isinstance(query, str) or len(query) == 0 or len(query) > 500:
        return {
            "query": query[:100] if isinstance(query, str) else "",
            "totalMatches": 0,
            "truncated": False,
            "matches": [],
            "error": "Invalid code.search request: query must be a non-empty string (<= 500 chars)",
        }

    raw_prefix = req.get("pathPrefix") if "pathPrefix" in req else req.get("path_prefix")
    norm_prefix = _normalize_filter_prefix(raw_prefix)
    if norm_prefix is None:
        return {
            "query": query,
            "totalMatches": 0,
            "truncated": False,
            "matches": [],
            "error": f"Invalid pathPrefix: {raw_prefix!r}",
        }

    glob_matcher, glob_error = _compile_glob_matcher(req.get("glob"))
    if glob_error is not None:
        return {
            "query": query,
            "totalMatches": 0,
            "truncated": False,
            "matches": [],
            "error": glob_error,
        }

    is_regex = bool(req.get("isRegex") if "isRegex" in req else req.get("is_regex", False))
    case_sensitive = bool(
        req.get("caseSensitive") if "caseSensitive" in req else req.get("case_sensitive", False)
    )
    raw_max_results = req.get("maxResults") if "maxResults" in req else req.get("max_results")
    raw_context_lines = req.get("contextLines") if "contextLines" in req else req.get("context_lines")
    max_results = _clamp_int(raw_max_results, 30, 1, 100)
    context_lines = _clamp_int(raw_context_lines, 0, 0, 5)

    line_regex: re.Pattern[str] | None = None
    precheck_regex: re.Pattern[str] | None = None
    needle = query if case_sensitive else query.lower()
    if is_regex:
        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            line_regex = re.compile(query, flags)
            precheck_regex = re.compile(query, flags | re.MULTILINE)
        except re.error as exc:
            return {
                "query": query,
                "totalMatches": 0,
                "truncated": False,
                "matches": [],
                "error": f"Invalid regex: {exc}",
            }

    matches: list[dict[str, Any]] = []
    total_matches = 0
    truncated = False
    byte_capped = False
    base_overhead = len(
        _json_compact({"query": query, "totalMatches": 999999, "truncated": True, "matches": []}).encode("utf-8")
    )
    used_bytes = base_overhead

    for rel_path in sorted(files.keys()):
        if norm_prefix and not rel_path.startswith(norm_prefix):
            continue
        if glob_matcher is not None and not glob_matcher(rel_path):
            continue
        content = files[rel_path]
        if not isinstance(content, str) or not content:
            continue

        if is_regex:
            assert precheck_regex is not None and line_regex is not None
            if precheck_regex.search(content) is None:
                continue
        elif case_sensitive:
            if needle not in content:
                continue
        else:
            if needle not in content.lower():
                continue

        lines = content.splitlines()
        num_lines = len(lines)
        for i, line_text in enumerate(lines):
            if is_regex:
                match = line_regex.search(line_text)
                column = match.start() if match else -1
            elif case_sensitive:
                column = line_text.find(needle)
            else:
                column = line_text.lower().find(needle)
            if column < 0:
                continue

            total_matches += 1
            if byte_capped or len(matches) >= max_results:
                truncated = True
                continue

            item: dict[str, Any] = {
                "path": rel_path,
                "line": i + 1,
                "text": _truncate_search_line(line_text),
            }
            if column >= 350:
                # The tool must show the matching part of a minified line and
                # give the model a direct seek into that exact range view.
                start = max(0, column - 80)
                item["text"] = _truncate_search_line(line_text[start:])
                item["loadRequest"] = {
                    "path": rel_path, "mode": "range", "startLine": i + 1, "endLine": i + 1,
                    "maxBytes": 2048,
                    "cursor": {"revision": view_revision(rel_path, "range", content, line_text),
                               "offset": len(line_text[:start].encode())},
                }
            if context_lines > 0:
                item["contextBefore"] = [_truncate_search_line(l) for l in lines[max(0, i - context_lines) : i]]
                item["contextAfter"] = [
                    _truncate_search_line(l) for l in lines[i + 1 : min(num_lines, i + 1 + context_lines)]
                ]

            item_bytes = len(_json_compact(item).encode("utf-8")) + (1 if matches else 0)
            if used_bytes + item_bytes > max_response_bytes:
                byte_capped = True
                truncated = True
                continue
            matches.append(item)
            used_bytes += item_bytes

    return {
        "query": query,
        "totalMatches": total_matches,
        "truncated": truncated,
        "matches": matches,
    }


def serve_code_list(
    files: dict[str, str],
    request: Any = None,
    *,
    max_response_bytes: int = MAX_CODE_LIST_RESPONSE_BYTES,
    symbol_names: Callable | None = None,
) -> dict[str, Any]:
    """Deterministically list and paginate repository files and directory summaries."""
    req = _unwrap_single_tool_request(request, allow_empty=True)
    if req is None:
        return {
            "totalFiles": 0,
            "returned": 0,
            "truncated": False,
            "directories": [],
            "files": [],
            "error": "Invalid code.list request: expected an optional object {prefix?, glob?, includeSymbols?, maxEntries?, offset?}",
        }

    raw_prefix = (
        req.get("prefix")
        if "prefix" in req
        else (req.get("pathPrefix") if "pathPrefix" in req else req.get("path_prefix"))
    )
    norm_prefix = _normalize_filter_prefix(raw_prefix)
    if norm_prefix is None:
        return {
            "totalFiles": 0,
            "returned": 0,
            "truncated": False,
            "directories": [],
            "files": [],
            "error": f"Invalid prefix: {raw_prefix!r}",
        }

    glob_matcher, glob_error = _compile_glob_matcher(req.get("glob"))
    if glob_error is not None:
        return {
            "totalFiles": 0,
            "returned": 0,
            "truncated": False,
            "directories": [],
            "files": [],
            "error": glob_error,
        }

    include_symbols = bool(
        req.get("includeSymbols") if "includeSymbols" in req else req.get("include_symbols", False)
    )
    raw_max_entries = req.get("maxEntries") if "maxEntries" in req else req.get("max_entries")
    max_entries = _clamp_int(raw_max_entries, 100, 1, 250)
    offset = _clamp_int(req.get("offset"), 0, 0, MAX_CODEBASE_FILES)

    matched_paths: list[str] = []
    dir_stats: dict[str, list[int]] = {}
    file_bytes_map: dict[str, int] = {}

    for rel_path in sorted(files.keys()):
        if norm_prefix and not rel_path.startswith(norm_prefix):
            continue
        if glob_matcher is not None and not glob_matcher(rel_path):
            continue
        matched_paths.append(rel_path)
        b = len(files[rel_path].encode("utf-8"))
        file_bytes_map[rel_path] = b
        d = _posix_dirname(rel_path)
        rec = dir_stats.get(d)
        if rec is None:
            dir_stats[d] = [1, b]
        else:
            rec[0] += 1
            rec[1] += b

    total_files = len(matched_paths)
    all_dirs = [
        {"path": d, "fileCount": counts[0], "totalBytes": counts[1]}
        for d, counts in sorted(dir_stats.items(), key=lambda kv: kv[0])
    ]

    base_overhead = len(
        _json_compact(
            {"totalFiles": 999999, "returned": 999999, "truncated": True, "directories": [], "files": []}
        ).encode("utf-8")
    )
    max_dir_bytes = max(1024, int(max_response_bytes * 0.4))
    directories: list[dict[str, Any]] = []
    dir_bytes_used = 0
    dirs_truncated = False
    for dir_entry in all_dirs:
        entry_bytes = len(_json_compact(dir_entry).encode("utf-8")) + (1 if directories else 0)
        if dir_bytes_used + entry_bytes > max_dir_bytes:
            dirs_truncated = True
            break
        directories.append(dir_entry)
        dir_bytes_used += entry_bytes

    used_bytes = base_overhead + dir_bytes_used
    file_items: list[dict[str, Any]] = []
    files_byte_truncated = False
    page = matched_paths[offset : offset + max_entries]
    for rel_path in page:
        content = files[rel_path]
        b = file_bytes_map[rel_path]
        line_count = len(content.splitlines())
        item: dict[str, Any] = {"path": rel_path, "bytes": b, "lines": line_count}
        if include_symbols and symbol_names is not None:
            item["symbols"] = symbol_names(content, rel_path)[:12]
        elif include_symbols:
            idx = index_file_symbols(content, rel_path)
            syms = [
                s.name
                for s in idx.symbols
                if s.kind in ("class", "function", "async_function", "constant") and not s.name.startswith("__")
            ]
            item["symbols"] = syms[:12]
        item_bytes = len(_json_compact(item).encode("utf-8")) + (1 if file_items else 0)
        if used_bytes + item_bytes > max_response_bytes:
            files_byte_truncated = True
            break
        file_items.append(item)
        used_bytes += item_bytes

    returned = len(file_items)
    truncated = (offset + returned < total_files) or files_byte_truncated or dirs_truncated
    return {
        "totalFiles": total_files,
        "returned": returned,
        "truncated": truncated,
        "directories": directories,
        "files": file_items,
    }


# ---------------------------------------------------------------------------
# In-memory multi-file Python importer (sys.meta_path)
# ---------------------------------------------------------------------------


def module_name_and_package_for(rel_path: str) -> tuple[str, str]:
    """Compute (module_name, package_name) for a normalized repository-relative .py path."""
    if rel_path == "__init__.py":
        return "__guest__", ""
    if rel_path.endswith("/__init__.py"):
        mod = rel_path[: -len("/__init__.py")].replace("/", ".")
        return mod, mod
    if rel_path.endswith(".py"):
        mod = rel_path[:-3].replace("/", ".")
    else:
        mod = rel_path.replace("/", ".")
    pkg = mod.rsplit(".", 1)[0] if "." in mod else ""
    return mod, pkg


class _NamespacePackageLoader(importlib.abc.Loader):
    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType | None:
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        return None


class VirtualCodebaseLoader(importlib.abc.Loader):
    """Compiles and executes a virtual repo module with `<guest:rel_path>` filename."""

    def __init__(
        self,
        rel_path: str,
        source: str,
        guest_builtins: dict[str, Any],
        extra_globals: dict[str, Any],
    ) -> None:
        self._rel_path = rel_path
        self._source = source
        self._guest_builtins = guest_builtins
        self._extra_globals = extra_globals

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType | None:
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        module.__dict__["__builtins__"] = self._guest_builtins
        module.__dict__["__file__"] = guest_filename_for(self._rel_path)
        for k, v in self._extra_globals.items():
            module.__dict__.setdefault(k, v)
        code = compile(self._source, guest_filename_for(self._rel_path), "exec")
        exec(code, module.__dict__)


class VirtualCodebaseFinder(importlib.abc.MetaPathFinder):
    """In-memory MetaPathFinder backed exclusively by a task's `files` mapping."""

    def __init__(
        self,
        files: dict[str, str],
        guest_builtins: dict[str, Any],
        extra_globals: dict[str, Any],
    ) -> None:
        self._files = files
        self._guest_builtins = guest_builtins
        self._extra_globals = extra_globals
        self._modules: dict[str, tuple[str, bool]] = {}
        self._namespace_pkgs: set[str] = set()

        for rel_path in sorted(files.keys()):
            if not rel_path.endswith(".py") or rel_path == "__init__.py":
                continue
            if rel_path.endswith("/__init__.py"):
                mod_name = rel_path[: -len("/__init__.py")].replace("/", ".")
                is_pkg = True
            else:
                mod_name = rel_path[:-3].replace("/", ".")
                is_pkg = False
            self._modules[mod_name] = (rel_path, is_pkg)
            # Register implicit parent namespace packages if missing an explicit __init__.py.
            parts = mod_name.split(".")
            for i in range(1, len(parts)):
                parent = ".".join(parts[:i])
                self._namespace_pkgs.add(parent)

        self._namespace_pkgs -= set(self._modules.keys())

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname in self._modules:
            rel_path, is_pkg = self._modules[fullname]
            loader = VirtualCodebaseLoader(
                rel_path,
                self._files[rel_path],
                self._guest_builtins,
                self._extra_globals,
            )
            spec = importlib.machinery.ModuleSpec(
                fullname,
                loader,
                origin=guest_filename_for(rel_path),
                is_package=is_pkg,
            )
            if is_pkg:
                spec.submodule_search_locations = [f"<virtual:{fullname}>"]
            return spec

        if fullname in self._namespace_pkgs:
            spec = importlib.machinery.ModuleSpec(
                fullname,
                _NamespacePackageLoader(),
                origin=f"<virtual-ns:{fullname}>",
                is_package=True,
            )
            spec.submodule_search_locations = [f"<virtual:{fullname}>"]
            return spec

        return None

    def managed_module_names(self) -> set[str]:
        return set(self._modules.keys()) | set(self._namespace_pkgs)


def load_virtual_entry_module(
    files: dict[str, str],
    entry_file: str,
    guest_builtins: dict[str, Any],
    extra_globals: dict[str, Any],
) -> tuple[types.ModuleType, VirtualCodebaseFinder]:
    """Install in-memory finder, load parent packages, and execute `entry_file`."""
    finder = VirtualCodebaseFinder(files, guest_builtins, extra_globals)
    sys.meta_path.insert(0, finder)

    # Ensure parent packages of entry_file are initialized in sys.modules so relative imports work.
    entry_mod_name, entry_pkg = module_name_and_package_for(entry_file)
    if entry_pkg:
        pkg_parts = entry_pkg.split(".")
        for i in range(1, len(pkg_parts) + 1):
            sub_pkg = ".".join(pkg_parts[:i])
            if sub_pkg == entry_mod_name:
                break
            if sub_pkg not in sys.modules:
                importlib.import_module(sub_pkg)

    entry_mod = types.ModuleType(entry_mod_name)
    entry_mod.__dict__["__builtins__"] = guest_builtins
    entry_mod.__dict__["__name__"] = entry_mod_name
    entry_mod.__dict__["__package__"] = entry_pkg
    entry_mod.__dict__["__file__"] = guest_filename_for(entry_file)
    if entry_file.endswith("/__init__.py"):
        entry_mod.__dict__["__path__"] = [f"<virtual:{entry_mod_name}>"]
    for k, v in extra_globals.items():
        entry_mod.__dict__.setdefault(k, v)

    sys.modules[entry_mod_name] = entry_mod
    if entry_pkg and entry_pkg != entry_mod_name and entry_pkg in sys.modules:
        setattr(sys.modules[entry_pkg], entry_mod_name.rsplit(".", 1)[-1], entry_mod)

    code = compile(files[entry_file], guest_filename_for(entry_file), "exec")
    exec(code, entry_mod.__dict__)
    return entry_mod, finder


# ---------------------------------------------------------------------------
# Multi-file causal tracer & code.load teacher synthesizer
# ---------------------------------------------------------------------------


class MultiFilePythonTracer(CompactPythonTracer):
    """Multi-file sys.settrace tracer that emits causal `code.load` events on first cross-file call.

    When `record_trace=False`, only tracks `call` events to synthesize causal `code.load`
    events without per-line trace overhead (used for `actions-only` mode).
    """

    def __init__(
        self,
        files: dict[str, str],
        entry_file: str,
        *,
        initial_loaded_files: list[str] | None = None,
        on_code_load: Callable[[dict[str, Any]], None],
        entry_name: str = "run",
        record_trace: bool = True,
        whole_file_threshold_bytes: int = WHOLE_FILE_THRESHOLD_BYTES,
        max_lines_per_turn: int = 300,
        max_total_lines: int = 1500,
        max_string_length: int = 160,
        max_events: int = 500_000,
    ) -> None:
        super().__init__(
            files[entry_file],
            entry_name=entry_name,
            filename=guest_filename_for(entry_file),
            max_lines_per_turn=max_lines_per_turn,
            max_total_lines=max_total_lines,
            max_string_length=max_string_length,
            max_events=max_events,
        )
        self._files = files
        self._entry_file = entry_file
        self._record_trace = record_trace
        self._whole_file_threshold = whole_file_threshold_bytes
        self._on_code_load = on_code_load
        self._in_code_load = False

        self._file_bytes: dict[str, int] = {p: len(src.encode("utf-8")) for p, src in files.items()}
        self._file_indices: dict[str, FileIndex] = {p: index_file_symbols(src, p) for p, src in files.items()}
        self._guest_to_rel: dict[str, str] = {guest_filename_for(p): p for p in files}
        self._branches_by_file: dict[str, dict[int, _BranchMeta]] = (
            {guest_filename_for(p): _extract_branch_map(src) for p, src in files.items()} if record_trace else {}
        )
        self._loaded_files: set[str] = set([entry_file] if initial_loaded_files is None else initial_loaded_files)
        self._loaded_symbols: set[tuple[str, str]] = set()

    def _maybe_emit_code_load(self, rel_path: str, firstlineno: int) -> None:
        if rel_path in self._loaded_files or self._in_code_load:
            return
        idx = self._file_indices[rel_path]
        top_sym = resolve_enclosing_top_level_symbol(idx, firstlineno)

        if top_sym is None or self._file_bytes[rel_path] <= self._whole_file_threshold:
            self._loaded_files.add(rel_path)
            req: dict[str, Any] = {"path": rel_path}
        else:
            key = (rel_path, top_sym)
            if key in self._loaded_symbols:
                return
            self._loaded_symbols.add(key)
            req = {"path": rel_path, "symbol": top_sym}

        self._in_code_load = True
        try:
            self._on_code_load(req)
        finally:
            self._in_code_load = False

    def trace_dispatch(self, frame: Any, event: str, arg: Any) -> Any:
        co_filename = frame.f_code.co_filename
        rel_path = self._guest_to_rel.get(co_filename)
        if rel_path is None:
            return None

        self._event_count += 1
        if self._event_count > self.max_events:
            raise TraceLimitError(f"Python trace event limit ({self.max_events}) exceeded")

        if event == "call":
            # Emit causal code.load BEFORE recording any trace inside the newly entered frame.
            self._maybe_emit_code_load(rel_path, frame.f_code.co_firstlineno)
            if not self._record_trace:
                return None
            fid = id(frame)
            fn_name = frame.f_code.co_name
            self._frames[fid] = _FrameState(fn_name, self._snapshot_locals(frame))
            return self.trace_dispatch

        if not self._record_trace:
            return None

        fid = id(frame)
        state = self._frames.get(fid)
        if state is None:
            state = _FrameState(frame.f_code.co_name, self._snapshot_locals(frame))
            self._frames[fid] = state

        if event == "line":
            state.had_exception = False
            lineno = frame.f_lineno
            self._resolve_pending_branch(state, lineno, event)
            self._emit_local_diffs(frame, state)
            branch = self._branches_by_file[co_filename].get(lineno)
            if branch is not None:
                state.pending_branch = branch
            return self.trace_dispatch

        if event == "return":
            lineno = frame.f_lineno
            if not state.had_exception:
                self._resolve_pending_branch(state, lineno, event)
                self._emit_local_diffs(frame, state)
                fn_name = state.fn_name
                scope = "" if fn_name in (self.entry_name, "<module>") else f" ({fn_name})"
                t_arg = type(arg)
                if _is_exact_scalar(t_arg) or _is_exact_container(t_arg):
                    rendered = _format_value(arg, standalone_str_max=self.max_string_length)
                    self._emit(f"return{scope} {rendered}")
                else:
                    self._emit(f"return{scope} -> {t_arg.__name__}")
            self._frames.pop(fid, None)
            return None

        if event == "exception":
            state.pending_branch = None
            state.had_exception = True
            exc_type, exc_val, _ = arg
            if isinstance(exc_val, BaseException) and not isinstance(exc_val, TraceLimitError):
                exc_id = id(exc_val)
                if exc_id != self._last_raised_id:
                    self._last_raised_id = exc_id
                    fn_name = state.fn_name
                    scope = "" if fn_name in (self.entry_name, "<module>") else f" ({fn_name})"
                    msg = _safe_exception_message(exc_val, self.max_string_length)
                    self._emit(f"raise{scope} {exc_type.__name__}: {msg}" if msg else f"raise{scope} {exc_type.__name__}")
            return self.trace_dispatch

        return self.trace_dispatch
