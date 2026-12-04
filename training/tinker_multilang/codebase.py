"""Multi-language virtual codebase indexer, manifest renderer, and on-demand `code.load` server
for Java, Rust, C, C++, Bash/Shell, Perl, Tcl, AWK, Lua, and jq repositories.

Mirrors the exact wire protocol of `tinker_py.codebase` (`code.load`, `code.search`, `code.list`,
including `mode: "file" | "range" | "symbol" | "outline" | "imports"`) while providing
language-aware declaration symbol indexing for `.java`, `.rs`, `.c`, `.h`, `.cpp`, `.hpp`,
`.sh`, `.awk`, `.jq`, `.lua`, `.pl`, `.pm`, and `.tcl`.
"""

from __future__ import annotations

from tinker_py.repo_pages import bounded_load

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import posixpath
import re
from typing import Any

from tinker_py.codebase import (
    ADAPTIVE_MANIFEST_FILE_THRESHOLD,
    CODE_LIST_OPERATION,
    CODE_LIST_TOOL_SPEC,
    CODE_LOAD_OPERATION,
    CODE_SEARCH_OPERATION,
    CODE_SEARCH_TOOL_SPEC,
    MAX_CODE_LOAD_BATCH,
    MAX_CODE_LOAD_RESPONSE_BYTES,
    WHOLE_FILE_THRESHOLD_BYTES,
    is_multifile_task,
    normalize_codebase_files,
    normalize_rel_path,
    serve_code_list as _serve_code_list,
    render_adaptive_directory_manifest,
    serve_code_search,
)

MULTILANG_CODE_LOAD_TOOL_DESCRIPTION = (
    "Load source code from repository files on demand. "
    'Pass {"arguments": [req1, ...]} where each request supports optional "mode": "file" | "range" | "symbol" | "outline" | "imports": '
    '{"path": "src/Utils.java"} (whole file; prefer for small files <= 3 KB to save round-trips), '
    '{"path": "include/engine.hpp", "mode": "outline"} (compact structural outline of classes/structs/functions with exact line ranges), '
    '{"path": "src/main.cpp", "mode": "imports"} (includes/imports/sourced scripts with resolved repo-relative paths), '
    '{"path": "src/parser.rs", "symbol": "parse_expr"} (symbol snippet with headers/imports; prefer for large files), '
    'or {"path": "scripts/lib.sh", "start_line": 10, "end_line": 60} (bounded 1-based line range; startLine/endLine also accepted). '
    "Batch requests or set maxBytes for a smaller text page. Repeat the same request with cursor set to nextCursor to continue; retryFrom indexes the first unserved batch request."
)


def _json_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _strip_comments_preserve_lines(source: str) -> str:
    """Strip // and /* ... */ comments and string contents while preserving newline counts."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
        elif ch == '"':
            out.append('"')
            i += 1
            while i < n:
                c = source[i]
                if c == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if c == '"':
                    out.append('"')
                    i += 1
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
        elif ch == "'":
            out.append("'")
            i += 1
            # Rust lifetimes like 'a vs char literals 'x' / '\n'
            if i < n and source[i] == "\\":
                while i < n and source[i] != "'" and source[i] != "\n":
                    out.append(" ")
                    i += 1
                if i < n and source[i] == "'":
                    out.append("'")
                    i += 1
            elif i + 1 < n and source[i + 1] == "'":
                out.append(" ")
                out.append("'")
                i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _strip_bash_comments_preserve_lines(source: str) -> str:
    """Strip unquoted Bash/AWK/jq # comments while preserving quotes and line numbers."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch == "\\" and i + 1 < n:
            out.append(ch)
            out.append(source[i + 1])
            i += 2
            continue
        if ch == "'":
            out.append("'")
            i += 1
            while i < n:
                c = source[i]
                out.append("\n" if c == "\n" else ("'" if c == "'" else " "))
                i += 1
                if c == "'":
                    break
            continue
        if ch == '"':
            out.append('"')
            i += 1
            while i < n:
                c = source[i]
                if c == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if c == '"':
                    out.append('"')
                    i += 1
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
            continue
        if ch == "#":
            prev = source[i - 1] if i > 0 else "\n"
            # Treat # as comment only at line start or after whitespace/command delimiters
            if prev in ("\n", "\r", " ", "\t", ";", "|", "&", "("):
                while i < n and source[i] != "\n":
                    out.append(" ")
                    i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_lua_comments_preserve_lines(source: str) -> str:
    """Strip Lua `--` and `--[=[ ... ]=]` comments and string literals while preserving line counts."""
    out: list[str] = []
    i = 0
    n = len(source)

    def _match_long_bracket(pos: int) -> int | None:
        if pos >= n or source[pos] != "[":
            return None
        j = pos + 1
        while j < n and source[j] == "=":
            j += 1
        if j < n and source[j] == "[":
            return j - pos - 1
        return None

    while i < n:
        ch = source[i]
        if ch == "-" and i + 1 < n and source[i + 1] == "-":
            eq = _match_long_bracket(i + 2)
            if eq is not None:
                close_seq = "]" + ("=" * eq) + "]"
                end_pos = source.find(close_seq, i + 4 + eq)
                stop = (end_pos + len(close_seq)) if end_pos >= 0 else n
                for k in range(i, stop):
                    out.append("\n" if source[k] == "\n" else " ")
                i = stop
            else:
                while i < n and source[i] != "\n":
                    out.append(" ")
                    i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            out.append(quote)
            i += 1
            while i < n:
                c = source[i]
                if c == "\\" and i + 1 < n:
                    out.append(" " if source[i + 1] != "\n" else "\n")
                    out.append(" ")
                    i += 2
                    continue
                if c == quote:
                    out.append(quote)
                    i += 1
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
            continue
        if ch == "[":
            eq = _match_long_bracket(i)
            if eq is not None:
                close_seq = "]" + ("=" * eq) + "]"
                end_pos = source.find(close_seq, i + 2 + eq)
                stop = (end_pos + len(close_seq)) if end_pos >= 0 else n
                out.append('"')
                for k in range(i + 1, max(i + 1, stop - 1)):
                    out.append("\n" if source[k] == "\n" else " ")
                out.append('"')
                i = stop
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_go_comments_preserve_lines(source: str) -> str:
    """Strip Go // and /* ... */ comments and string/raw-string literals while preserving line counts."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
        elif ch == "`":
            out.append('"')
            i += 1
            while i < n:
                c = source[i]
                if c == "`":
                    out.append('"')
                    i += 1
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
        elif ch in ('"', "'"):
            quote = ch
            out.append(quote)
            i += 1
            while i < n:
                c = source[i]
                if c == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if c == quote:
                    out.append(quote)
                    i += 1
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _strip_ruby_comments_preserve_lines(source: str) -> str:
    """Strip Ruby # line comments, =begin/=end blocks, and quoted string contents while preserving lines."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        at_line_start = i == 0 or source[i - 1] == "\n"
        if at_line_start and source.startswith("=begin", i) and (i + 6 >= n or source[i + 6] in (" ", "\t", "\r", "\n")):
            while i < n:
                if (i == 0 or source[i - 1] == "\n") and source.startswith("=end", i) and (i + 4 >= n or source[i + 4] in (" ", "\t", "\r", "\n")):
                    while i < n and source[i] != "\n":
                        out.append(" ")
                        i += 1
                    break
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
            continue
        ch = source[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(quote)
            i += 1
            while i < n:
                c = source[i]
                if c == "\\" and i + 1 < n:
                    out.append("\n" if source[i + 1] == "\n" else " ")
                    out.append(" ")
                    i += 2
                    continue
                if c == quote:
                    out.append(quote)
                    i += 1
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
            continue
        if ch == "#":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_php_comments_preserve_lines(source: str) -> str:
    """Strip PHP //, /* ... */, and # comments (preserving #[Attr]) and string literals."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
        elif ch == "#" and nxt != "[":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
        elif ch in ('"', "'"):
            quote = ch
            out.append(quote)
            i += 1
            while i < n:
                c = source[i]
                if c == "\\" and i + 1 < n:
                    out.append("\n" if source[i + 1] == "\n" else " ")
                    out.append(" ")
                    i += 2
                    continue
                if c == quote:
                    out.append(quote)
                    i += 1
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def normalized_multilang_source_digest(source: str, language: str = "") -> str:
    """Whitespace- and comment-normalized SHA-256 digest of supported multi-language source."""
    if language == "go":
        stripped = _strip_go_comments_preserve_lines(source)
    elif language == "ruby":
        stripped = _strip_ruby_comments_preserve_lines(source)
    elif language == "php":
        stripped = _strip_php_comments_preserve_lines(source)
    elif language in ("lua", "sql"):
        stripped = _strip_lua_comments_preserve_lines(source)
    elif language == "racket":
        stripped = _strip_racket_comments_preserve_lines(source)
    elif language == "haskell":
        stripped = _strip_haskell_comments_preserve_lines(source)
    elif language == "lean":
        stripped = _strip_lean_comments_preserve_lines(source)
    elif language in ("bash", "perl", "tcl", "awk", "jq"):
        stripped = _strip_bash_comments_preserve_lines(source)
    else:
        stripped = _strip_comments_preserve_lines(source)
    collapsed = re.sub(r"\s+", " ", stripped).strip()
    return hashlib.sha256(collapsed.encode("utf-8")).hexdigest()


def normalized_multilang_multifile_hash(files: dict[str, str], entry_file: str, language: str = "") -> str:
    parts = [
        [rel_path, normalized_multilang_source_digest(files[rel_path], _detect_lang_from_path(rel_path, language or None))]
        for rel_path in sorted(files.keys())
    ]
    payload = _json_compact({"entryFile": entry_file, "files": parts})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class MLFileSymbol:
    name: str
    kind: str
    start_line: int
    end_line: int


@dataclass(frozen=True)
class MLFileIndex:
    path: str
    bytes: int
    lines: int
    symbols: tuple[MLFileSymbol, ...]
    header_ranges: tuple[tuple[int, int], ...]


def _find_matching_brace_line(clean_lines: list[str], start_idx: int) -> int:
    depth = 0
    seen_open = False
    for idx in range(start_idx, len(clean_lines)):
        for ch in clean_lines[idx]:
            if ch == "{":
                depth += 1
                seen_open = True
            elif ch == "}":
                depth -= 1
                if seen_open and depth <= 0:
                    return idx + 1
    return min(len(clean_lines), start_idx + 1)


_JAVA_DECL_RE = re.compile(
    r"^\s*(?:(?:public|protected|private|static|final|abstract|sealed|non-sealed|strictfp)\s+)*"
    r"(class|interface|enum|record)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_JAVA_METHOD_RE = re.compile(
    r"^\s*(?:(?:public|protected|private|static|final|synchronized|abstract|default|native)\s+)+"
    r"(?:<[^>]+>\s+)?[A-Za-z_][A-Za-z0-9_<>\[\]., ?]*\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
)
_RUST_ITEM_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?"
    r"(fn|struct|enum|trait|mod|type|const|static)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_RUST_IMPL_RE = re.compile(
    r"^\s*(?:unsafe\s+)?impl(?:<[^>]*>)?\s+(?:[A-Za-z0-9_:<>]+\s+for\s+)?([A-Za-z_][A-Za-z0-9_]*)\b"
)
_C_FUNC_RE = re.compile(
    r"^\s*(?:(?:static|inline|extern|const|unsigned|signed|struct|enum)\s+)*"
    r"[A-Za-z_][A-Za-z0-9_]*[\s*]+([A-Za-z_][A-Za-z0-9_]*)\s*\([^;]*$"
)
_C_TYPE_RE = re.compile(
    r"^\s*(?:typedef\s+)?(struct|enum|union)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_C_DEFINE_RE = re.compile(r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_C_CONTROL_KW = frozenset({"if", "for", "while", "switch", "else", "do", "return", "sizeof", "catch", "try", "delete", "new"})
_CPP_TYPE_RE = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?(?:(?:inline|static|extern)\s+)*"
    r"(class|struct|enum\s+class|enum|union|namespace)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_CPP_FUNC_RE = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?(?:(?:static|inline|virtual|explicit|constexpr|consteval|extern|friend|const|unsigned|signed|typename|auto)\s+)*"
    r"(?:[A-Za-z_][A-Za-z0-9_:<>,\s*&]*[\s*&]+)?([A-Za-z_~][A-Za-z0-9_]*(?:::[A-Za-z_~][A-Za-z0-9_]*)?)\s*\([^;]*$"
)
_BASH_FUNC_RE = re.compile(
    r"^\s*(?:function\s+([A-Za-z_][A-Za-z0-9_-]*)(?:\s*\(\s*\))?\s*\{?|([A-Za-z_][A-Za-z0-9_-]*)\s*\(\s*\)\s*\{?)"
)
_BASH_CONST_RE = re.compile(r"^\s*(?:(?:export|readonly|declare(?:\s+-[a-zA-Z]+)*)\s+)?([A-Z_][A-Z0-9_]*)\s*=")
_BASH_SOURCE_RE = re.compile(r"^\s*(?:source|\.)\s+(.+)$")
_PERL_PKG_RE = re.compile(r"^\s*package\s+([A-Za-z_][A-Za-z0-9_:]*)\b")
_PERL_SUB_RE = re.compile(r"^\s*sub\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_PERL_CONST_RE = re.compile(r"^\s*use\s+constant\s+([A-Z_][A-Z0-9_]*)\b")
_TCL_NS_RE = re.compile(r"^\s*namespace\s+eval\s+([A-Za-z_:][A-Za-z0-9_:]*)\b")
_TCL_PROC_RE = re.compile(r"^\s*proc\s+([A-Za-z_:][A-Za-z0-9_:]*)\b")
_AWK_FUNC_RE = re.compile(r"^\s*function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_AWK_INCLUDE_RE = re.compile(r"^\s*#\s*@?(?:include|require):?\s+([^\s;#]+)")
_LUA_FUNC_RE = re.compile(
    r"^\s*(?:local\s+)?function\s+([A-Za-z_][A-Za-z0-9_.:]*)\s*\("
)
_LUA_ASSIGN_FUNC_RE = re.compile(
    r"^\s*(?:local\s+)?([A-Za-z_][A-Za-z0-9_.]*)\s*=\s*function\s*\("
)
_LUA_REQUIRE_RE = re.compile(
    r"""(?:^|[^A-Za-z0-9_])(?:require|dofile)\s*(?:\(\s*["']([^"']+)["']\s*\)|["']([^"']+)["'])"""
)
_LUA_WORD_RE = re.compile(r"\b(?:function|if|for|while|repeat|until|end)\b")
_JQ_DEF_RE = re.compile(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*:")
_JQ_IMPORT_RE = re.compile(r'^\s*(include|import)\s+"([^"]+)"(?:\s+as\s+([A-Za-z_$][A-Za-z0-9_]*))?\s*;')
_ZIG_FN_RE = re.compile(r"^\s*(?:pub\s+)?(?:inline\s+|export\s+|extern\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_ZIG_TYPE_CONST_RE = re.compile(
    r"^\s*(?:pub\s+)?const\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:(?:packed|extern)\s+)?(struct|enum|union|error)\b"
)
_ZIG_IMPORT_RE = re.compile(r'@import\s*\(\s*"([^"]+)"\s*\)')

_RACKET_DEFINE_RE = re.compile(r"^\s*\(\s*(define|define-type|struct|define-syntax|define-syntax-rule)\s+\(?\s*([A-Za-z_!$%&*+./:<=>?@^~-][A-Za-z0-9_!$%&*+./:<=>?@^~-]*)")
_RACKET_REQUIRE_FILE_RE = re.compile(r'"([^"]+\.(?:rkt|ss|scm))"')
_HS_TYPE_DECL_RE = re.compile(r"^(data|newtype|type|class)\s+([A-Z][A-Za-z0-9_']*)")
_HS_FN_SIG_RE = re.compile(r"^([a-z_][A-Za-z0-9_']*)\s*::")
_HS_FN_EQ_RE = re.compile(r"^([a-z_][A-Za-z0-9_']*)\b")
_HS_IMPORT_RE = re.compile(r"^\s*import\s+(?:qualified\s+)?([A-Z][A-Za-z0-9_.']*)")
_SQL_CREATE_RE = re.compile(
    r"^\s*CREATE\s+(?:TEMP\s+|TEMPORARY\s+|UNIQUE\s+)?(TABLE|VIEW|TRIGGER|INDEX)\s+(?:IF\s+NOT\s+EXISTS\s+)?[\"`\[]?([A-Za-z_][A-Za-z0-9_]*)[\"`\]]?",
    re.IGNORECASE,
)
_LEAN_DECL_RE = re.compile(
    r"^\s*(?:(?:private|protected|partial|noncomputable|unsafe|scoped|local)\s+)*"
    r"(def|theorem|lemma|structure|inductive|class|abbrev|instance|opaque|axiom|namespace)\s+([A-Za-z_][A-Za-z0-9_.']*)\b"
)
_LEAN_IMPORT_RE = re.compile(r"^\s*import\s+([A-Za-z_][A-Za-z0-9_.']*)\b")
_DAFNY_DECL_RE = re.compile(
    r"^\s*(?:(?:ghost|static|opaque|twostate|abstract|export)\s+)*"
    r"(module|class|trait|datatype|codatatype|newtype|type|method|function|predicate|lemma|constructor|iterator)\s+([A-Za-z_][A-Za-z0-9_']*)\b"
)
_DAFNY_INCLUDE_RE = re.compile(r'^\s*include\s+"([^"]+)"')
_DAFNY_IMPORT_RE = re.compile(r"^\s*import\s+(?:opened\s+)?([A-Za-z_][A-Za-z0-9_.]*)(?:\s*=\s*([A-Za-z_][A-Za-z0-9_.]*))?")
_GO_FUNC_RE = re.compile(r"^\s*func\s+(?:\(([^)]*)\)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*\(")
_GO_TYPE_RE = re.compile(r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+(?:(?:\[[^\]]*\]\s+)?(struct|interface)\b|([A-Za-z_*\[<]))")
_GO_IMPORT_STR_RE = re.compile(r'^\s*(?:[A-Za-z_.][A-Za-z0-9_.]*\s+)?"([^"]+)"')
_RUBY_CLASS_MOD_RE = re.compile(r"^\s*(class|module)\s+([A-Za-z_][A-Za-z0-9_:]*)")
_RUBY_DEF_RE = re.compile(r"^\s*def\s+(?:self\.)?([A-Za-z_][A-Za-z0-9_?!]*)")
_RUBY_REQUIRE_RE = re.compile(r"""^\s*(require_relative|require)\s*(?:\(\s*)?["']([^"']+)["']""")
_RUBY_BLOCK_OPEN_RE = re.compile(r"^\s*(?:class|module|def|begin|case|if|unless|while|until|for)\b")
_RUBY_DO_RE = re.compile(r"\bdo\b(?:\s*\|[^|]*\|)?\s*$")
_RUBY_END_RE = re.compile(r"^\s*end\b|\bend\s*$")
_PHP_TYPE_RE = re.compile(
    r"^\s*(?:(?:abstract|final|readonly)\s+)*(class|interface|trait|enum)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_PHP_FUNC_RE = re.compile(
    r"^\s*(?:(?:public|protected|private|static|final|abstract)\s+)*function\s+&?\s*([A-Za-z_][A-Za-z0-9_]*)\s*\("
)
_PHP_REQUIRE_RE = re.compile(
    r"""^\s*(?:require_once|require|include_once|include)\s*(?:\(\s*)?(?:__DIR__\s*\.\s*)?["']([^"']+)["']"""
)
_PHP_USE_RE = re.compile(r"^\s*use\s+(?:(?:function|const)\s+)?([A-Za-z_\\][A-Za-z0-9_\\]*)\s*(?:as\s+[A-Za-z_][A-Za-z0-9_]*)?\s*;")


def _strip_racket_comments_preserve_lines(source: str) -> str:
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch == ";":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "#" and i + 1 < n and source[i + 1] == "|":
            depth = 1
            out.append("  ")
            i += 2
            while i < n and depth > 0:
                if source[i] == "#" and i + 1 < n and source[i + 1] == "|":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif source[i] == "|" and i + 1 < n and source[i + 1] == "#":
                    depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    out.append("\n" if source[i] == "\n" else " ")
                    i += 1
            continue
        if ch == '"':
            out.append('"')
            i += 1
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if source[i] == '"':
                    out.append('"')
                    i += 1
                    break
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_haskell_comments_preserve_lines(source: str) -> str:
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "-" and nxt == "-":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "{" and nxt == "-":
            depth = 1
            out.append("  ")
            i += 2
            while i < n and depth > 0:
                if source[i] == "{" and i + 1 < n and source[i + 1] == "-":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif source[i] == "-" and i + 1 < n and source[i + 1] == "}":
                    depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    out.append("\n" if source[i] == "\n" else " ")
                    i += 1
            continue
        if ch == '"':
            out.append('"')
            i += 1
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if source[i] == '"':
                    out.append('"')
                    i += 1
                    break
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_lean_comments_preserve_lines(source: str) -> str:
    """Strip Lean 4 `--` line comments, nested `/- ... -/` block comments, and string literals."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "-" and nxt == "-":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "-":
            depth = 1
            out.append("  ")
            i += 2
            while i < n and depth > 0:
                if source[i] == "/" and i + 1 < n and source[i + 1] == "-":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif source[i] == "-" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    out.append("\n" if source[i] == "\n" else " ")
                    i += 1
            continue
        if ch == '"':
            out.append('"')
            i += 1
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if source[i] == '"':
                    out.append('"')
                    i += 1
                    break
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _find_lean_decl_end_line(raw_lines: list[str], clean_lines: list[str], start_idx: int) -> int:
    """Find the end line of a Lean 4 top-level/indented declaration."""
    base_indent = len(raw_lines[start_idx]) - len(raw_lines[start_idx].lstrip(" \t"))
    end_idx = start_idx
    n = len(raw_lines)
    idx = start_idx + 1
    while idx < n:
        ln = raw_lines[idx]
        s = clean_lines[idx].strip()
        if not s:
            idx += 1
            continue
        indent = len(ln) - len(ln.lstrip(" \t"))
        if indent > base_indent:
            end_idx = idx
            idx += 1
            continue
        if indent == base_indent and s.startswith(("|", "where", "deriving")):
            end_idx = idx
            idx += 1
            continue
        break
    return end_idx + 1


def _find_matching_paren_line(clean_lines: list[str], start_idx: int) -> int:
    depth = 0
    seen_open = False
    for idx in range(start_idx, len(clean_lines)):
        for ch in clean_lines[idx]:
            if ch in "([{":
                depth += 1
                seen_open = True
            elif ch in ")]}":
                depth -= 1
                if seen_open and depth <= 0:
                    return idx + 1
    return min(len(clean_lines), start_idx + 1)


def _find_hs_decl_end_line(raw_lines: list[str], start_idx: int, name: str) -> int:
    end_idx = start_idx
    n = len(raw_lines)
    idx = start_idx + 1
    while idx < n:
        ln = raw_lines[idx]
        s = ln.strip()
        if not s or s.startswith("--"):
            idx += 1
            continue
        if ln[0].isspace():
            end_idx = idx
            idx += 1
            continue
        # Continuation equation for the same function name
        m_eq = _HS_FN_EQ_RE.match(ln)
        if m_eq and m_eq.group(1) == name:
            end_idx = idx
            idx += 1
            continue
        break
    return end_idx + 1


def _find_sql_stmt_end_line(clean_lines: list[str], start_idx: int) -> int:
    in_trigger = bool(re.search(r"\bCREATE\s+(?:TEMP\s+|TEMPORARY\s+)?TRIGGER\b", clean_lines[start_idx], re.IGNORECASE))
    for idx in range(start_idx, len(clean_lines)):
        ln = clean_lines[idx]
        if in_trigger:
            if re.search(r"\bEND\s*;", ln, re.IGNORECASE):
                return idx + 1
        elif ";" in ln:
            return idx + 1
    return min(len(clean_lines), start_idx + 1)


def _find_lua_end_line(clean_lines: list[str], start_idx: int) -> int:
    depth = 0
    seen_open = False
    for idx in range(start_idx, len(clean_lines)):
        for m in _LUA_WORD_RE.finditer(clean_lines[idx]):
            kw = m.group(0)
            if kw in ("function", "if", "for", "while", "repeat"):
                depth += 1
                seen_open = True
            elif kw in ("end", "until"):
                depth -= 1
                if seen_open and depth <= 0:
                    return idx + 1
    return min(len(clean_lines), start_idx + 1)


def _find_jq_def_end_line(clean_lines: list[str], start_idx: int) -> int:
    """Find the matching top-level `;` terminating a `def ...: ...;` definition."""
    paren = 0
    bracket = 0
    brace = 0
    nested_defs = 0
    seen_colon = False
    for idx in range(start_idx, len(clean_lines)):
        line = clean_lines[idx]
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren = max(0, paren - 1)
            elif ch == "[":
                bracket += 1
            elif ch == "]":
                bracket = max(0, bracket - 1)
            elif ch == "{":
                brace += 1
            elif ch == "}":
                brace = max(0, brace - 1)
            elif not seen_colon and ch == ":" and paren == 0 and bracket == 0 and brace == 0:
                seen_colon = True
            elif seen_colon and paren == 0 and bracket == 0 and brace == 0:
                if line[i : i + 3] == "def" and (i == 0 or not (line[i - 1].isalnum() or line[i - 1] == "_")) and (i + 3 >= n or not (line[i + 3].isalnum() or line[i + 3] == "_")):
                    nested_defs += 1
                    i += 3
                    continue
                if ch == ";":
                    if nested_defs > 0:
                        nested_defs -= 1
                    else:
                        return idx + 1
            i += 1
    return min(len(clean_lines), start_idx + 1)


def _find_ruby_end_line(clean_lines: list[str], start_idx: int) -> int:
    """Find the matching `end` line for a Ruby class/module/def block."""
    first = clean_lines[start_idx].strip()
    # Endless method definition: `def foo(x) = x + 1`
    if re.match(r"^def\s+[^\n=]+\)\s*=", first) or re.match(r"^def\s+[A-Za-z_][A-Za-z0-9_.?!]*\s*=", first):
        return start_idx + 1
    if re.search(r";\s*end\s*$", first):
        return start_idx + 1
    depth = 0
    seen_open = False
    for idx in range(start_idx, len(clean_lines)):
        line = clean_lines[idx]
        s = line.strip()
        if not s:
            continue
        if _RUBY_BLOCK_OPEN_RE.match(s):
            if not (idx > start_idx and (re.match(r"^def\s+[^\n=]+\)\s*=", s) or re.match(r"^def\s+[A-Za-z_][A-Za-z0-9_.?!]*\s*=", s))):
                depth += 1
                seen_open = True
                if re.search(r";\s*end\s*$", s):
                    depth -= 1
                    if seen_open and depth <= 0:
                        return idx + 1
                continue
        if _RUBY_DO_RE.search(s):
            depth += 1
            seen_open = True
        if _RUBY_END_RE.search(s):
            depth -= 1
            if seen_open and depth <= 0:
                return idx + 1
    return min(len(clean_lines), start_idx + 1)


def _detect_lang_from_path(path: str, language: str | None = None) -> str:
    lower = path.lower()
    if lower.endswith(".java"):
        return "java"
    if lower.endswith(".rs"):
        return "rust"
    if lower.endswith(".go"):
        return "go"
    if lower.endswith((".rb", ".rake", ".gemspec")):
        return "ruby"
    if lower.endswith((".php", ".phtml")):
        return "php"
    if lower.endswith(".zig"):
        return "zig"
    if lower.endswith((".rkt", ".ss", ".scm")):
        return "racket"
    if lower.endswith(".hs"):
        return "haskell"
    if lower.endswith(".sql"):
        return "sql"
    if lower.endswith(".lean"):
        return "lean"
    if lower.endswith(".dfy"):
        return "dafny"
    if lower.endswith((".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx")):
        return "cpp"
    if lower.endswith(".awk"):
        return "awk"
    if lower.endswith((".tcl", ".tm", ".itcl")):
        return "tcl"
    if lower.endswith(".lua"):
        return "lua"
    if lower.endswith(".jq"):
        return "jq"
    if lower.endswith((".sh", ".bash")):
        return "bash"
    if lower.endswith((".pl", ".pm", ".t")):
        return "perl"
    if lower.endswith(".c"):
        return "c"
    return language or "c"


@lru_cache(maxsize=4096)
def index_multilang_file(source: str, path: str = "", language: str = "") -> MLFileIndex:
    lang = _detect_lang_from_path(path, language or None)
    src_bytes = len(source.encode("utf-8"))
    raw_lines = source.splitlines()
    if lang == "go":
        cleaner = _strip_go_comments_preserve_lines
    elif lang == "ruby":
        cleaner = _strip_ruby_comments_preserve_lines
    elif lang == "php":
        cleaner = _strip_php_comments_preserve_lines
    elif lang == "lua":
        cleaner = _strip_lua_comments_preserve_lines
    elif lang == "racket":
        cleaner = _strip_racket_comments_preserve_lines
    elif lang == "haskell":
        cleaner = _strip_haskell_comments_preserve_lines
    elif lang == "lean":
        cleaner = _strip_lean_comments_preserve_lines
    elif lang == "sql":
        cleaner = _strip_lua_comments_preserve_lines
    elif lang in ("bash", "perl", "tcl", "awk", "jq"):
        cleaner = _strip_bash_comments_preserve_lines
    else:
        cleaner = _strip_comments_preserve_lines
    clean_lines = cleaner(source).splitlines()
    if len(clean_lines) < len(raw_lines):
        clean_lines.extend([""] * (len(raw_lines) - len(clean_lines)))

    symbols: list[MLFileSymbol] = []
    header_ranges: list[tuple[int, int]] = []
    seen_names: set[str] = set()
    brace_depth = 0
    ns_depths: list[int] = []
    go_in_import = False

    for idx, clean in enumerate(clean_lines):
        lineno = idx + 1
        stripped = clean.strip()
        if lang == "java":
            if stripped.startswith(("package ", "import ")):
                header_ranges.append((lineno, lineno))
            m_cls = _JAVA_DECL_RE.match(clean)
            if m_cls:
                kind, name = m_cls.group(1), m_cls.group(2)
                end_line = _find_matching_brace_line(clean_lines, idx)
                if name not in seen_names:
                    seen_names.add(name)
                    symbols.append(MLFileSymbol(name=name, kind=kind, start_line=lineno, end_line=end_line))
            elif brace_depth == 1:
                m_meth = _JAVA_METHOD_RE.match(clean)
                if m_meth and m_meth.group(1) not in _C_CONTROL_KW:
                    name = m_meth.group(1)
                    end_line = _find_matching_brace_line(clean_lines, idx) if "{" in clean or (idx + 1 < len(clean_lines) and "{" in clean_lines[idx + 1]) else lineno
                    if name not in seen_names:
                        seen_names.add(name)
                        symbols.append(MLFileSymbol(name=name, kind="method", start_line=lineno, end_line=end_line))
        elif lang == "rust":
            if stripped.startswith(("use ", "mod ")) and stripped.endswith(";"):
                header_ranges.append((lineno, lineno))
            if brace_depth == 0:
                m_item = _RUST_ITEM_RE.match(clean)
                if m_item:
                    kind, name = m_item.group(1), m_item.group(2)
                    end_line = _find_matching_brace_line(clean_lines, idx) if "{" in clean or not stripped.endswith(";") else lineno
                    if name not in seen_names:
                        seen_names.add(name)
                        symbols.append(MLFileSymbol(name=name, kind=kind, start_line=lineno, end_line=end_line))
                else:
                    m_impl = _RUST_IMPL_RE.match(clean)
                    if m_impl:
                        name = f"impl_{m_impl.group(1)}"
                        end_line = _find_matching_brace_line(clean_lines, idx)
                        if name not in seen_names:
                            seen_names.add(name)
                            symbols.append(MLFileSymbol(name=name, kind="impl", start_line=lineno, end_line=end_line))
            elif brace_depth == 1:
                m_fn = _RUST_ITEM_RE.match(clean)
                if m_fn and m_fn.group(1) == "fn":
                    name = m_fn.group(2)
                    end_line = _find_matching_brace_line(clean_lines, idx)
                    if name not in seen_names:
                        seen_names.add(name)
                        symbols.append(MLFileSymbol(name=name, kind="fn", start_line=lineno, end_line=end_line))
        elif lang == "cpp":
            if stripped.startswith(("#include", "using namespace ")):
                header_ranges.append((lineno, lineno))
            m_def = _C_DEFINE_RE.match(clean)
            if m_def:
                name = m_def.group(1)
                if name not in seen_names:
                    seen_names.add(name)
                    symbols.append(MLFileSymbol(name=name, kind="macro", start_line=lineno, end_line=lineno))
            elif brace_depth <= len(ns_depths) + 1:
                m_type = _CPP_TYPE_RE.match(clean)
                if m_type and not stripped.endswith(";"):
                    kind_raw, name = m_type.group(1), m_type.group(2)
                    kind = "enum" if kind_raw.startswith("enum") else kind_raw
                    if "{" in clean or (idx + 1 < len(clean_lines) and "{" in clean_lines[idx + 1]):
                        end_line = _find_matching_brace_line(clean_lines, idx)
                        if kind == "namespace":
                            ns_depths.append(brace_depth + 1)
                        if name not in seen_names:
                            seen_names.add(name)
                            symbols.append(MLFileSymbol(name=name, kind=kind, start_line=lineno, end_line=end_line))
                else:
                    m_fn = _CPP_FUNC_RE.match(clean)
                    if m_fn and not stripped.startswith("#"):
                        fn_name = m_fn.group(1).split("::")[-1]
                        if fn_name not in _C_CONTROL_KW:
                            window = "\n".join(clean_lines[idx : min(len(clean_lines), idx + 3)])
                            if "{" in window and not stripped.endswith(";"):
                                full_name = m_fn.group(1)
                                end_line = _find_matching_brace_line(clean_lines, idx)
                                kind = "method" if brace_depth > len(ns_depths) else "function"
                                if full_name not in seen_names:
                                    seen_names.add(full_name)
                                    symbols.append(MLFileSymbol(name=full_name, kind=kind, start_line=lineno, end_line=end_line))
        elif lang == "bash":
            if _BASH_SOURCE_RE.match(clean) or stripped.startswith("set "):
                header_ranges.append((lineno, lineno))
            if brace_depth == 0:
                m_bfn = _BASH_FUNC_RE.match(clean)
                if m_bfn:
                    name = m_bfn.group(1) or m_bfn.group(2)
                    if name and name not in _C_CONTROL_KW:
                        end_line = _find_matching_brace_line(clean_lines, idx) if "{" in clean or (idx + 1 < len(clean_lines) and "{" in clean_lines[idx + 1]) else lineno
                        if name not in seen_names:
                            seen_names.add(name)
                            symbols.append(MLFileSymbol(name=name, kind="function", start_line=lineno, end_line=end_line))
                else:
                    m_const = _BASH_CONST_RE.match(clean)
                    if m_const:
                        name = m_const.group(1)
                        if name not in seen_names:
                            seen_names.add(name)
                            symbols.append(MLFileSymbol(name=name, kind="constant", start_line=lineno, end_line=lineno))
        elif lang == "perl":
            if stripped.startswith(("use ", "require ", "package ")):
                header_ranges.append((lineno, lineno))
            m_pkg = _PERL_PKG_RE.match(clean)
            if m_pkg:
                name = m_pkg.group(1)
                if name not in seen_names:
                    seen_names.add(name)
                    symbols.append(MLFileSymbol(name=name, kind="package", start_line=lineno, end_line=lineno))
            m_const = _PERL_CONST_RE.match(clean)
            if m_const:
                name = m_const.group(1)
                if name not in seen_names:
                    seen_names.add(name)
                    symbols.append(MLFileSymbol(name=name, kind="constant", start_line=lineno, end_line=lineno))
            elif brace_depth == 0:
                m_sub = _PERL_SUB_RE.match(clean)
                if m_sub:
                    name = m_sub.group(1)
                    end_line = (
                        _find_matching_brace_line(clean_lines, idx)
                        if "{" in clean or (idx + 1 < len(clean_lines) and "{" in clean_lines[idx + 1])
                        else lineno
                    )
                    if name not in seen_names:
                        seen_names.add(name)
                        symbols.append(MLFileSymbol(name=name, kind="sub", start_line=lineno, end_line=end_line))
        elif lang == "tcl":
            if stripped.startswith(("source ", "package ")):
                header_ranges.append((lineno, lineno))
            if brace_depth <= 1:
                m_ns = _TCL_NS_RE.match(clean)
                if m_ns:
                    name = m_ns.group(1).lstrip(":")
                    end_line = _find_matching_brace_line(clean_lines, idx) if "{" in clean else lineno
                    if name and name not in seen_names:
                        seen_names.add(name)
                        symbols.append(MLFileSymbol(name=name, kind="namespace", start_line=lineno, end_line=end_line))
                else:
                    m_proc = _TCL_PROC_RE.match(clean)
                    if m_proc:
                        name = m_proc.group(1).lstrip(":")
                        end_line = _find_matching_brace_line(clean_lines, idx) if "{" in clean else lineno
                        if name and name not in seen_names:
                            seen_names.add(name)
                            symbols.append(MLFileSymbol(name=name, kind="proc", start_line=lineno, end_line=end_line))
        elif lang == "awk":
            if _AWK_INCLUDE_RE.match(raw_lines[idx]):
                header_ranges.append((lineno, lineno))
            if brace_depth == 0:
                m_afn = _AWK_FUNC_RE.match(clean)
                if m_afn:
                    name = m_afn.group(1)
                    end_line = (
                        _find_matching_brace_line(clean_lines, idx)
                        if "{" in clean or (idx + 1 < len(clean_lines) and "{" in clean_lines[idx + 1])
                        else lineno
                    )
                    if name not in seen_names:
                        seen_names.add(name)
                        symbols.append(MLFileSymbol(name=name, kind="function", start_line=lineno, end_line=end_line))
                elif re.match(r"^\s*BEGIN\b", clean):
                    end_line = _find_matching_brace_line(clean_lines, idx) if "{" in clean else lineno
                    if "BEGIN" not in seen_names:
                        seen_names.add("BEGIN")
                        symbols.append(MLFileSymbol(name="BEGIN", kind="rule", start_line=lineno, end_line=end_line))
                elif re.match(r"^\s*END\b", clean):
                    end_line = _find_matching_brace_line(clean_lines, idx) if "{" in clean else lineno
                    if "END" not in seen_names:
                        seen_names.add("END")
                        symbols.append(MLFileSymbol(name="END", kind="rule", start_line=lineno, end_line=end_line))
        elif lang == "lua":
            if _LUA_REQUIRE_RE.search(raw_lines[idx]):
                header_ranges.append((lineno, lineno))
            m_lfn = _LUA_FUNC_RE.match(clean) or _LUA_ASSIGN_FUNC_RE.match(clean)
            if m_lfn:
                name = m_lfn.group(1)
                end_line = _find_lua_end_line(clean_lines, idx)
                if name not in seen_names:
                    seen_names.add(name)
                    symbols.append(MLFileSymbol(name=name, kind="function", start_line=lineno, end_line=end_line))
        elif lang == "jq":
            if stripped.startswith(("module ", "include ", "import ")):
                header_ranges.append((lineno, lineno))
            m_jdef = _JQ_DEF_RE.match(clean)
            if m_jdef:
                name = m_jdef.group(1)
                end_line = _find_jq_def_end_line(clean_lines, idx)
                if name not in seen_names:
                    seen_names.add(name)
                    symbols.append(MLFileSymbol(name=name, kind="def", start_line=lineno, end_line=end_line))
        elif lang == "zig":
            if _ZIG_IMPORT_RE.search(raw_lines[idx]):
                header_ranges.append((lineno, lineno))
            if brace_depth == 0:
                m_zt = _ZIG_TYPE_CONST_RE.match(clean)
                if m_zt:
                    name, kind = m_zt.group(1), m_zt.group(2)
                    end_line = _find_matching_brace_line(clean_lines, idx) if "{" in clean or not stripped.endswith(";") else lineno
                    if name not in seen_names:
                        seen_names.add(name)
                        symbols.append(MLFileSymbol(name=name, kind=kind, start_line=lineno, end_line=end_line))
                else:
                    m_zfn = _ZIG_FN_RE.match(clean)
                    if m_zfn:
                        name = m_zfn.group(1)
                        end_line = _find_matching_brace_line(clean_lines, idx) if "{" in clean or (idx + 1 < len(clean_lines) and "{" in clean_lines[idx + 1]) else lineno
                        if name not in seen_names:
                            seen_names.add(name)
                            symbols.append(MLFileSymbol(name=name, kind="fn", start_line=lineno, end_line=end_line))
            elif brace_depth == 1:
                m_zfn = _ZIG_FN_RE.match(clean)
                if m_zfn:
                    name = m_zfn.group(1)
                    end_line = _find_matching_brace_line(clean_lines, idx) if "{" in clean or (idx + 1 < len(clean_lines) and "{" in clean_lines[idx + 1]) else lineno
                    if name not in seen_names:
                        seen_names.add(name)
                        symbols.append(MLFileSymbol(name=name, kind="fn", start_line=lineno, end_line=end_line))
        elif lang == "racket":
            raw_s = raw_lines[idx].strip()
            if raw_s.startswith(("#lang ", "(require", "(provide")):
                header_ranges.append((lineno, lineno))
            m_rkt = _RACKET_DEFINE_RE.match(clean)
            if m_rkt and not raw_lines[idx][:1].isspace():
                kind_raw, name = m_rkt.group(1), m_rkt.group(2)
                kind = "type" if kind_raw == "define-type" else ("struct" if kind_raw == "struct" else ("macro" if "syntax" in kind_raw else "fn"))
                end_line = _find_matching_paren_line(clean_lines, idx)
                if name not in seen_names:
                    seen_names.add(name)
                    symbols.append(MLFileSymbol(name=name, kind=kind, start_line=lineno, end_line=end_line))
        elif lang == "haskell":
            raw_ln = raw_lines[idx]
            raw_s = raw_ln.strip()
            if raw_s.startswith(("module ", "import ", "{-#")):
                header_ranges.append((lineno, lineno))
            if raw_ln and not raw_ln[0].isspace():
                m_ht = _HS_TYPE_DECL_RE.match(clean)
                if m_ht:
                    kind, name = m_ht.group(1), m_ht.group(2)
                    end_line = _find_hs_decl_end_line(raw_lines, idx, name)
                    if name not in seen_names:
                        seen_names.add(name)
                        symbols.append(MLFileSymbol(name=name, kind=kind, start_line=lineno, end_line=end_line))
                else:
                    m_hsig = _HS_FN_SIG_RE.match(clean)
                    if m_hsig:
                        name = m_hsig.group(1)
                        if name not in seen_names:
                            seen_names.add(name)
                            end_line = _find_hs_decl_end_line(raw_lines, idx, name)
                            symbols.append(MLFileSymbol(name=name, kind="fn", start_line=lineno, end_line=end_line))
                    else:
                        m_heq = _HS_FN_EQ_RE.match(clean)
                        if m_heq and m_heq.group(1) not in ("module", "import", "data", "newtype", "type", "class", "instance", "deriving", "infix", "infixl", "infixr", "default", "where") and "=" in clean:
                            name = m_heq.group(1)
                            if name not in seen_names:
                                seen_names.add(name)
                                end_line = _find_hs_decl_end_line(raw_lines, idx, name)
                                symbols.append(MLFileSymbol(name=name, kind="fn", start_line=lineno, end_line=end_line))
        elif lang == "sql":
            m_sql = _SQL_CREATE_RE.match(clean)
            if m_sql:
                kind = m_sql.group(1).lower()
                name = m_sql.group(2)
                end_line = _find_sql_stmt_end_line(clean_lines, idx)
                if name not in seen_names:
                    seen_names.add(name)
                    symbols.append(MLFileSymbol(name=name, kind=kind, start_line=lineno, end_line=end_line))
        elif lang == "lean":
            if stripped.startswith(("import ", "open ", "set_option ", "universe ", "variable ")):
                header_ranges.append((lineno, lineno))
            m_lean = _LEAN_DECL_RE.match(clean)
            if m_lean:
                kind, name = m_lean.group(1), m_lean.group(2)
                end_line = _find_lean_decl_end_line(raw_lines, clean_lines, idx)
                if name not in seen_names:
                    seen_names.add(name)
                    symbols.append(MLFileSymbol(name=name, kind=kind, start_line=lineno, end_line=end_line))
        elif lang == "dafny":
            if stripped.startswith(("include ", "import ")):
                header_ranges.append((lineno, lineno))
            m_dfy = _DAFNY_DECL_RE.match(clean)
            if m_dfy:
                kind, name = m_dfy.group(1), m_dfy.group(2)
                window = "\n".join(clean_lines[idx : min(len(clean_lines), idx + 8)])
                end_line = _find_matching_brace_line(clean_lines, idx) if "{" in window else lineno
                if name not in seen_names:
                    seen_names.add(name)
                    symbols.append(MLFileSymbol(name=name, kind=kind, start_line=lineno, end_line=end_line))
        elif lang == "go":
            if go_in_import:
                header_ranges.append((lineno, lineno))
                if ")" in stripped:
                    go_in_import = False
            elif stripped.startswith("package "):
                header_ranges.append((lineno, lineno))
            elif stripped.startswith("import "):
                header_ranges.append((lineno, lineno))
                if "(" in stripped and ")" not in stripped:
                    go_in_import = True
            if brace_depth == 0:
                m_gfn = _GO_FUNC_RE.match(clean)
                if m_gfn:
                    recv, name = m_gfn.group(1), m_gfn.group(2)
                    kind = "method" if recv else "func"
                    end_line = _find_matching_brace_line(clean_lines, idx) if "{" in clean or (idx + 1 < len(clean_lines) and "{" in clean_lines[idx + 1]) else lineno
                    if name not in seen_names:
                        seen_names.add(name)
                        symbols.append(MLFileSymbol(name=name, kind=kind, start_line=lineno, end_line=end_line))
                else:
                    m_gty = _GO_TYPE_RE.match(clean)
                    if m_gty:
                        name = m_gty.group(1)
                        kind = m_gty.group(2) or "type"
                        end_line = _find_matching_brace_line(clean_lines, idx) if "{" in clean or (idx + 1 < len(clean_lines) and "{" in clean_lines[idx + 1]) else lineno
                        if name not in seen_names:
                            seen_names.add(name)
                            symbols.append(MLFileSymbol(name=name, kind=kind, start_line=lineno, end_line=end_line))
        elif lang == "ruby":
            if stripped.startswith(("require ", "require_relative ", "autoload ", "include ", "extend ")):
                header_ranges.append((lineno, lineno))
            m_rcm = _RUBY_CLASS_MOD_RE.match(clean)
            if m_rcm:
                kind, name = m_rcm.group(1), m_rcm.group(2)
                end_line = _find_ruby_end_line(clean_lines, idx)
                if name not in seen_names:
                    seen_names.add(name)
                    symbols.append(MLFileSymbol(name=name, kind=kind, start_line=lineno, end_line=end_line))
            else:
                m_rdef = _RUBY_DEF_RE.match(clean)
                if m_rdef:
                    name = m_rdef.group(1)
                    end_line = _find_ruby_end_line(clean_lines, idx)
                    if name not in seen_names:
                        seen_names.add(name)
                        symbols.append(MLFileSymbol(name=name, kind="def", start_line=lineno, end_line=end_line))
        elif lang == "php":
            if stripped.startswith(("<?php", "declare(", "namespace ", "use ", "require", "include")):
                header_ranges.append((lineno, lineno))
            m_pty = _PHP_TYPE_RE.match(clean)
            if m_pty:
                kind, name = m_pty.group(1), m_pty.group(2)
                end_line = _find_matching_brace_line(clean_lines, idx) if "{" in clean or (idx + 1 < len(clean_lines) and "{" in clean_lines[idx + 1]) else lineno
                if name not in seen_names:
                    seen_names.add(name)
                    symbols.append(MLFileSymbol(name=name, kind=kind, start_line=lineno, end_line=end_line))
            else:
                m_pfn = _PHP_FUNC_RE.match(clean)
                if m_pfn:
                    name = m_pfn.group(1)
                    window = "\n".join(clean_lines[idx : min(len(clean_lines), idx + 3)])
                    end_line = _find_matching_brace_line(clean_lines, idx) if "{" in window else lineno
                    kind = "method" if brace_depth >= 1 else "function"
                    if name not in seen_names:
                        seen_names.add(name)
                        symbols.append(MLFileSymbol(name=name, kind=kind, start_line=lineno, end_line=end_line))
        else:
            if stripped.startswith("#include"):
                header_ranges.append((lineno, lineno))
            m_def = _C_DEFINE_RE.match(clean)
            if m_def:
                name = m_def.group(1)
                if name not in seen_names:
                    seen_names.add(name)
                    symbols.append(MLFileSymbol(name=name, kind="macro", start_line=lineno, end_line=lineno))
            elif brace_depth == 0:
                m_type = _C_TYPE_RE.match(clean)
                if m_type and ("{" in clean or (idx + 1 < len(clean_lines) and "{" in clean_lines[idx + 1])):
                    kind, name = m_type.group(1), m_type.group(2)
                    end_line = _find_matching_brace_line(clean_lines, idx)
                    if name not in seen_names:
                        seen_names.add(name)
                        symbols.append(MLFileSymbol(name=name, kind=kind, start_line=lineno, end_line=end_line))
                else:
                    m_fn = _C_FUNC_RE.match(clean)
                    if m_fn and m_fn.group(1) not in _C_CONTROL_KW and not stripped.startswith("#"):
                        # Check that an opening brace appears within next 2 lines
                        window = "\n".join(clean_lines[idx : min(len(clean_lines), idx + 3)])
                        if "{" in window and not stripped.endswith(";"):
                            name = m_fn.group(1)
                            end_line = _find_matching_brace_line(clean_lines, idx)
                            if name not in seen_names:
                                seen_names.add(name)
                                symbols.append(MLFileSymbol(name=name, kind="function", start_line=lineno, end_line=end_line))
        brace_depth += clean.count("{") - clean.count("}")
        if brace_depth < 0:
            brace_depth = 0
        while ns_depths and brace_depth < ns_depths[-1]:
            ns_depths.pop()

    return MLFileIndex(
        path=path,
        bytes=src_bytes,
        lines=len(raw_lines),
        symbols=tuple(symbols),
        header_ranges=tuple(header_ranges),
    )


def serve_code_list(files, request=None, *, language="", **kwargs):
    def symbols(src, path):
        return [s.name for s in index_multilang_file(src, path, language).symbols]
    return _serve_code_list(files, request, symbol_names=symbols, **kwargs)


def render_multilang_manifest(
    files: dict[str, str],
    entry_file: str,
    initial_loaded_files: list[str] | None = None,
    *,
    language: str = "",
) -> str:
    norm_entry = normalize_rel_path(entry_file)
    loaded_set = set(initial_loaded_files) if initial_loaded_files is not None else {norm_entry}
    def format_row(path, src, loaded, *, sym_limit, char_limit, **kwargs):
        idx = index_multilang_file(src, path, language)
        names = ", ".join(s.name for s in idx.symbols[:sym_limit])
        if char_limit and len(names) > char_limit:
            names = names[:char_limit] + "…"
        tag = " [loaded]" if path in loaded else ""
        return f"- {path} ({idx.bytes / 1024:.1f} KB, {idx.lines} lines){tag}" + (f": {names}" if names else "")

    if len(files) > ADAPTIVE_MANIFEST_FILE_THRESHOLD:
        return render_adaptive_directory_manifest(
            files, norm_entry, loaded_set, sym_limit=6, char_limit=96, format_row=format_row
        )
    paths = [norm_entry] + sorted(files.keys() - {norm_entry})
    lines = ["Repository files (use code.load for files, imports, outlines and symbols):"]
    lines.extend(format_row(p, files[p], loaded_set, sym_limit=12, char_limit=140) for p in paths)
    return "\n".join(lines)


def _merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe + 1:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def build_multilang_outline(source: str, rel_path: str, language: str = "") -> dict[str, Any]:
    """Build a compact structural outline of a multi-language source file with exact 1-based line ranges."""
    idx = index_multilang_file(source, rel_path, language)
    raw_lines = source.splitlines()
    entries: list[dict[str, Any]] = []
    out_lines: list[str] = [f"# outline: {rel_path} ({idx.lines} lines, {idx.bytes} bytes)"]
    for sym in idx.symbols:
        sig = raw_lines[sym.start_line - 1].strip() if 0 <= sym.start_line - 1 < len(raw_lines) else sym.name
        if len(sig) > 120:
            sig = sig[:117] + "..."
        entries.append({
            "name": sym.name,
            "kind": sym.kind,
            "start_line": sym.start_line,
            "end_line": sym.end_line,
            "signature": sig,
        })
        out_lines.append(f"L{sym.start_line}-L{sym.end_line} [{sym.kind}] {sym.name}: {sig}")
    content = "\n".join(out_lines)
    return {
        "entries": entries,
        "total_lines": idx.lines,
        "full_bytes": idx.bytes,
        "bytes": len(content.encode("utf-8")),
        "content": content,
    }


def _resolve_repo_include(files: dict[str, str], rel_path: str, target: str) -> str | None:
    cleaned = target.strip().strip('"').strip("'").strip("<>")
    cleaned = re.sub(r'^\$\(dirname\s+[^)]+\)/?', "", cleaned)
    cleaned = re.sub(r'^\$\{?[A-Za-z_][A-Za-z0-9_]*\}?/?', "", cleaned)
    cleaned = re.sub(r'^\./', "", cleaned)
    if not cleaned:
        return None
    base_dir = rel_path.rsplit("/", 1)[0] if "/" in rel_path else ""
    candidates: list[str] = []
    if base_dir:
        candidates.append(f"{base_dir}/{cleaned}")
    candidates.append(cleaned)
    for cand in candidates:
        collapsed = posixpath.normpath(cand)
        if collapsed.startswith("../") or collapsed == "..":
            continue
        try:
            norm = normalize_rel_path(collapsed)
        except TypeError:
            continue
        if norm in files:
            return norm
    # Fallback by suffix match (unique)
    matches = [p for p in sorted(files.keys()) if p == cleaned or p.endswith("/" + cleaned)]
    return matches[0] if len(matches) == 1 else None


def build_multilang_imports(files: dict[str, str], source: str, rel_path: str, language: str = "") -> dict[str, Any]:
    """Extract imports/includes/sourced dependencies and exported symbols with resolved repo paths."""
    lang = _detect_lang_from_path(rel_path, language or None)
    idx = index_multilang_file(source, rel_path, lang)
    imports: list[dict[str, Any]] = []
    raw_lines = source.splitlines()

    in_go_import_block = False
    for lineno, line in enumerate(raw_lines, 1):
        s = line.strip()
        if not s:
            continue
        if lang in ("c", "cpp"):
            m = re.match(r'^#\s*include\s+([<"][^>"]+[>"])', s)
            if m:
                raw_tgt = m.group(1)
                resolved = _resolve_repo_include(files, rel_path, raw_tgt) if raw_tgt.startswith('"') else None
                rec: dict[str, Any] = {"line": lineno, "raw": s, "target": raw_tgt.strip('<>"')}
                if resolved:
                    rec["resolved_path"] = resolved
                imports.append(rec)
        elif lang == "bash":
            m_src = re.match(r"^(?:source|\.)\s+([^;#|&]+)", s)
            if m_src:
                tgt = m_src.group(1).strip()
                resolved = _resolve_repo_include(files, rel_path, tgt)
                rec = {"line": lineno, "raw": s, "target": tgt.strip("\"'")}
                if resolved:
                    rec["resolved_path"] = resolved
                imports.append(rec)
            for m_f in re.finditer(r'\b(?:awk|jq)\b[^\n|;&]*?-f\s+([^\s;#|&]+)', s):
                tgt = m_f.group(1)
                resolved = _resolve_repo_include(files, rel_path, tgt)
                rec = {"line": lineno, "raw": s, "target": tgt.strip("\"'")}
                if resolved:
                    rec["resolved_path"] = resolved
                imports.append(rec)
        elif lang == "java":
            m_imp = re.match(r"^import\s+(?:static\s+)?([A-Za-z0-9_.*]+)\s*;", s)
            if m_imp:
                tgt = m_imp.group(1)
                cls_path = tgt.replace(".", "/") + ".java"
                resolved = _resolve_repo_include(files, rel_path, cls_path)
                rec = {"line": lineno, "raw": s, "target": tgt}
                if resolved:
                    rec["resolved_path"] = resolved
                imports.append(rec)
        elif lang == "rust":
            m_mod = re.match(r"^(?:pub\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", s)
            if m_mod:
                mod_name = m_mod.group(1)
                resolved = _resolve_repo_include(files, rel_path, f"{mod_name}.rs") or _resolve_repo_include(
                    files, rel_path, f"{mod_name}/mod.rs"
                )
                rec = {"line": lineno, "raw": s, "target": mod_name}
                if resolved:
                    rec["resolved_path"] = resolved
                imports.append(rec)
            m_use = re.match(r"^(?:pub\s+)?use\s+([^;]+);", s)
            if m_use:
                imports.append({"line": lineno, "raw": s, "target": m_use.group(1).strip()})
        elif lang == "perl":
            m_use = re.match(r"^(?:use|require)\s+([A-Za-z_][A-Za-z0-9_:]*)\b", s)
            if m_use:
                mod = m_use.group(1)
                if mod not in ("strict", "warnings", "utf8", "feature", "constant", "lib", "Exporter", "overload"):
                    pm_rel = mod.replace("::", "/") + ".pm"
                    resolved = (
                        _resolve_repo_include(files, rel_path, pm_rel)
                        or _resolve_repo_include(files, rel_path, f"lib/{pm_rel}")
                    )
                    rec = {"line": lineno, "raw": s, "target": mod}
                    if resolved:
                        rec["resolved_path"] = resolved
                    imports.append(rec)
            else:
                m_req_str = re.match(r'^(?:require|do)\s+["\']([^"\']+)["\']', s)
                if m_req_str:
                    tgt = m_req_str.group(1)
                    resolved = _resolve_repo_include(files, rel_path, tgt)
                    rec = {"line": lineno, "raw": s, "target": tgt}
                    if resolved:
                        rec["resolved_path"] = resolved
                    imports.append(rec)
        elif lang == "tcl":
            m_src = re.match(r"^source\s+(.+)$", s)
            if m_src:
                raw_expr = m_src.group(1).strip()
                m_join = re.search(
                    r'file\s+join\s+\[file\s+dirname\s+\[info\s+script\]\]\s+([^\]]+)\]',
                    raw_expr,
                )
                if m_join:
                    parts = [p.strip('"\'{}') for p in m_join.group(1).strip().split()]
                    tgt = "/".join(parts)
                else:
                    tgt = raw_expr.split()[0].strip('"\'{}')
                resolved = _resolve_repo_include(files, rel_path, tgt)
                rec = {"line": lineno, "raw": s, "target": tgt}
                if resolved:
                    rec["resolved_path"] = resolved
                imports.append(rec)
        elif lang == "awk":
            m_inc = _AWK_INCLUDE_RE.match(s)
            if m_inc:
                tgt = m_inc.group(1).strip('"\'<>')
                resolved = _resolve_repo_include(files, rel_path, tgt)
                rec = {"line": lineno, "raw": s, "target": tgt}
                if resolved:
                    rec["resolved_path"] = resolved
                imports.append(rec)
        elif lang == "lua":
            for m_req in _LUA_REQUIRE_RE.finditer(s):
                tgt = m_req.group(1) or m_req.group(2) or ""
                if not tgt:
                    continue
                mod_path = tgt if tgt.endswith(".lua") else tgt.replace(".", "/") + ".lua"
                resolved = (
                    _resolve_repo_include(files, rel_path, mod_path)
                    or _resolve_repo_include(files, rel_path, f"lib/{mod_path}")
                    or _resolve_repo_include(files, rel_path, f"src/{mod_path}")
                )
                rec = {"line": lineno, "raw": s, "target": tgt}
                if resolved:
                    rec["resolved_path"] = resolved
                imports.append(rec)
        elif lang == "jq":
            m_jimp = _JQ_IMPORT_RE.match(s)
            if m_jimp:
                tgt = m_jimp.group(2)
                jq_path = tgt if tgt.endswith(".jq") else f"{tgt}.jq"
                resolved = (
                    _resolve_repo_include(files, rel_path, jq_path)
                    or _resolve_repo_include(files, rel_path, f"lib/{jq_path}")
                    or _resolve_repo_include(files, rel_path, f"{tgt}/{tgt}.jq")
                )
                rec = {"line": lineno, "raw": s, "target": tgt}
                if resolved:
                    rec["resolved_path"] = resolved
                imports.append(rec)
        elif lang == "zig":
            for m_zimp in _ZIG_IMPORT_RE.finditer(s):
                tgt = m_zimp.group(1)
                if tgt in ("std", "builtin", "root", "host", "host.zig"):
                    continue
                zig_path = tgt if tgt.endswith(".zig") else f"{tgt}.zig"
                resolved = (
                    _resolve_repo_include(files, rel_path, zig_path)
                    or _resolve_repo_include(files, rel_path, f"src/{zig_path}")
                    or _resolve_repo_include(files, rel_path, f"lib/{zig_path}")
                )
                rec = {"line": lineno, "raw": s, "target": tgt}
                if resolved:
                    rec["resolved_path"] = resolved
                imports.append(rec)
        elif lang == "racket":
            if "require" in s or s.endswith(('.rkt")', '.rkt"]')):
                for m_rimp in _RACKET_REQUIRE_FILE_RE.finditer(s):
                    tgt = m_rimp.group(1)
                    if tgt in ("host.rkt", "__tinker_racket_trace.rkt"):
                        continue
                    resolved = (
                        _resolve_repo_include(files, rel_path, tgt)
                        or _resolve_repo_include(files, rel_path, f"src/{tgt}")
                        or _resolve_repo_include(files, rel_path, f"lib/{tgt}")
                    )
                    rec = {"line": lineno, "raw": s, "target": tgt}
                    if resolved:
                        rec["resolved_path"] = resolved
                    imports.append(rec)
        elif lang == "haskell":
            m_himp = _HS_IMPORT_RE.match(s)
            if m_himp:
                mod = m_himp.group(1)
                if mod in ("Prelude", "Host", "TinkerTrace", "TinkerJson"):
                    continue
                hs_path = mod.replace(".", "/") + ".hs"
                resolved = (
                    _resolve_repo_include(files, rel_path, hs_path)
                    or _resolve_repo_include(files, rel_path, f"src/{hs_path}")
                    or _resolve_repo_include(files, rel_path, f"lib/{hs_path}")
                )
                rec = {"line": lineno, "raw": s, "target": mod}
                if resolved:
                    rec["resolved_path"] = resolved
                imports.append(rec)
        elif lang == "sql":
            m_inc = re.match(r"^\s*--\s*(?:@include|@depends)\s+(\S+)", s)
            if m_inc:
                tgt = m_inc.group(1)
                resolved = _resolve_repo_include(files, rel_path, tgt)
                rec = {"line": lineno, "raw": s, "target": tgt}
                if resolved:
                    rec["resolved_path"] = resolved
                imports.append(rec)
        elif lang == "lean":
            m_limp = _LEAN_IMPORT_RE.match(s)
            if m_limp:
                mod = m_limp.group(1)
                if mod in ("Init", "Std", "Lean", "TinkerTrace"):
                    continue
                lean_path = mod.replace(".", "/") + ".lean"
                resolved = (
                    _resolve_repo_include(files, rel_path, lean_path)
                    or _resolve_repo_include(files, rel_path, f"src/{lean_path}")
                    or _resolve_repo_include(files, rel_path, f"lib/{lean_path}")
                    or _resolve_repo_include(files, rel_path, f"vendor/{lean_path}")
                )
                rec = {"line": lineno, "raw": s, "target": mod}
                if resolved:
                    rec["resolved_path"] = resolved
                imports.append(rec)
        elif lang == "dafny":
            m_dinc = _DAFNY_INCLUDE_RE.match(s)
            if m_dinc:
                tgt = m_dinc.group(1)
                if tgt.endswith("__tinker_dafny_trace.dfy"):
                    continue
                resolved = (
                    _resolve_repo_include(files, rel_path, tgt)
                    or _resolve_repo_include(files, rel_path, f"src/{tgt}")
                    or _resolve_repo_include(files, rel_path, f"vendor/{tgt}")
                )
                rec = {"line": lineno, "raw": s, "target": tgt}
                if resolved:
                    rec["resolved_path"] = resolved
                imports.append(rec)
            else:
                m_dimp = _DAFNY_IMPORT_RE.match(s)
                if m_dimp:
                    tgt = m_dimp.group(2) or m_dimp.group(1)
                    if tgt not in ("TinkerTrace", "Std"):
                        imports.append({"line": lineno, "raw": s, "target": tgt})
        elif lang == "go":
            tgt = ""
            if in_go_import_block:
                if s.startswith(")"):
                    in_go_import_block = False
                    continue
                m_gs = _GO_IMPORT_STR_RE.match(s)
                if m_gs:
                    tgt = m_gs.group(1)
            elif s.startswith("import "):
                rest = s[7:].strip()
                if rest.startswith("("):
                    if ")" not in rest:
                        in_go_import_block = True
                    m_gs = re.search(r'"([^"]+)"', rest)
                    if m_gs:
                        tgt = m_gs.group(1)
                else:
                    m_gs = _GO_IMPORT_STR_RE.match(rest)
                    if m_gs:
                        tgt = m_gs.group(1)
            if tgt:
                resolved = None
                parts = [pt for pt in tgt.split("/") if pt]
                for i in range(len(parts)):
                    sub_dir = "/".join(parts[i:])
                    cands = [
                        p
                        for p in sorted(files.keys())
                        if p.endswith(".go") and (p.startswith(sub_dir + "/") and "/" not in p[len(sub_dir) + 1 :])
                    ]
                    if cands:
                        resolved = cands[0]
                        break
                rec = {"line": lineno, "raw": s, "target": tgt}
                if resolved:
                    rec["resolved_path"] = resolved
                imports.append(rec)
        elif lang == "ruby":
            m_rreq = _RUBY_REQUIRE_RE.match(s)
            if m_rreq:
                kind_req, tgt = m_rreq.group(1), m_rreq.group(2)
                rb_path = tgt if tgt.endswith(".rb") else f"{tgt}.rb"
                if kind_req == "require_relative":
                    resolved = _resolve_repo_include(files, rel_path, rb_path)
                else:
                    resolved = (
                        _resolve_repo_include(files, rel_path, rb_path)
                        or _resolve_repo_include(files, rel_path, f"lib/{rb_path}")
                        or _resolve_repo_include(files, rel_path, f"src/{rb_path}")
                    )
                rec = {"line": lineno, "raw": s, "target": tgt}
                if resolved:
                    rec["resolved_path"] = resolved
                imports.append(rec)
        elif lang == "php":
            m_preq = _PHP_REQUIRE_RE.match(s)
            if m_preq:
                tgt = m_preq.group(1).lstrip("/")
                resolved = (
                    _resolve_repo_include(files, rel_path, tgt)
                    or _resolve_repo_include(files, rel_path, f"src/{tgt}")
                    or _resolve_repo_include(files, rel_path, f"lib/{tgt}")
                )
                rec = {"line": lineno, "raw": s, "target": tgt}
                if resolved:
                    rec["resolved_path"] = resolved
                imports.append(rec)
            else:
                m_puse = _PHP_USE_RE.match(s)
                if m_puse:
                    ns_sym = m_puse.group(1).lstrip("\\")
                    php_path = ns_sym.replace("\\", "/") + ".php"
                    resolved = (
                        _resolve_repo_include(files, rel_path, php_path)
                        or _resolve_repo_include(files, rel_path, f"src/{php_path}")
                        or _resolve_repo_include(files, rel_path, f"lib/{php_path}")
                    )
                    rec = {"line": lineno, "raw": s, "target": ns_sym}
                    if resolved:
                        rec["resolved_path"] = resolved
                    imports.append(rec)

    exports = [s.name for s in idx.symbols]
    out_lines = [f"# imports: {rel_path}"]
    for imp in imports:
        arrow = f" -> {imp['resolved_path']}" if imp.get("resolved_path") else ""
        out_lines.append(f"L{imp['line']}: {imp['raw']}{arrow}")
    if exports:
        out_lines.append("# exports: " + ", ".join(exports[:24]))
    content = "\n".join(out_lines)
    return {
        "imports": imports,
        "exports": exports,
        "total_lines": idx.lines,
        "bytes": len(content.encode("utf-8")),
        "content": content,
    }


def serve_multilang_code_load(
    files: dict[str, str],
    requests: Any,
    *,
    language: str = "",
    max_response_bytes: int = MAX_CODE_LOAD_RESPONSE_BYTES,
) -> list[dict[str, Any]]:
    if isinstance(requests, dict):
        req_list: list[Any] = [requests]
    elif isinstance(requests, (list, tuple)):
        req_list = list(requests)
        if len(req_list) == 1 and isinstance(req_list[0], (list, tuple)):
            req_list = list(req_list[0])
    else:
        req_list = [requests]

    if not req_list:
        return bounded_load(files, [(0, {}, {"error": "empty code.load request list"})], 1, max_response_bytes)
    return bounded_load(files, _load_items(files, req_list, language), len(req_list), max_response_bytes)


def _load_items(files, req_list, language):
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
            outlined = build_multilang_outline(src, norm_path, language)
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
            imp_info = build_multilang_imports(files, src, norm_path, language)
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
            idx = index_multilang_file(src, norm_path, language)
            sym_name = str(raw_req["symbol"]).strip()
            match = next((s for s in idx.symbols if s.name == sym_name), None)
            if match is None and ("." in sym_name or "::" in sym_name):
                tail = sym_name.rsplit("::", 1)[-1].rsplit(".", 1)[-1]
                match = next((s for s in idx.symbols if s.name == tail or s.name.endswith("::" + tail)), None)
            if match is None:
                item = {
                    "path": norm_path,
                    "symbol": sym_name,
                    "error": "symbol not found",
                    "available_symbols": [s.name for s in idx.symbols[:32]],
                }
            else:
                selected = [*idx.header_ranges, (match.start_line, match.end_line)]
                merged = _merge_ranges(selected)
                blocks: list[str] = []
                prev_end: int | None = None
                det_lang = _detect_lang_from_path(norm_path, language or None)
                comment_prefix = (
                    "--"
                    if det_lang in ("lua", "haskell", "sql", "lean")
                    else (";" if det_lang == "racket" else ("#" if det_lang in ("bash", "perl", "tcl", "awk", "jq", "ruby") else "//"))
                )
                for s, e in merged:
                    if prev_end is not None and s > prev_end + 1:
                        blocks.append(f"{comment_prefix} ... (lines {prev_end + 1}-{s - 1} omitted)")
                    blocks.append("\n".join(src_lines[s - 1 : e]))
                    prev_end = e
                item = {
                    "path": norm_path,
                    "mode": "symbol",
                    "symbol": match.name,
                    "start_line": match.start_line,
                    "end_line": match.end_line,
                    "total_lines": total_lines,
                    "content": "\n".join(blocks),
                }
        elif mode == "range" or (mode is None and has_range):
            sl = 1 if raw_start is None else raw_start
            el = total_lines if raw_end is None else raw_end
            if not isinstance(sl, int) or isinstance(sl, bool) or not isinstance(el, int) or isinstance(el, bool):
                item = {"path": norm_path, "error": "start_line and end_line must be integers"}
            else:
                sl = max(1, min(sl, max(1, total_lines)))
                el = max(sl, min(el, max(1, total_lines)))
                item = {
                    "path": norm_path,
                    "mode": "range",
                    "start_line": sl,
                    "end_line": el,
                    "total_lines": total_lines,
                    "content": "\n".join(src_lines[sl - 1 : el]),
                }
        else:
            item = {
                "path": norm_path,
                "mode": "file",
                "total_lines": total_lines,
                "content": src,
            }

        yield index, raw_req, item
    if len(req_list) > MAX_CODE_LOAD_BATCH:
        yield MAX_CODE_LOAD_BATCH, {}, {"retryFrom": MAX_CODE_LOAD_BATCH}


__all__ = [
    "ADAPTIVE_MANIFEST_FILE_THRESHOLD",
    "CODE_LIST_OPERATION",
    "CODE_LIST_TOOL_SPEC",
    "CODE_LOAD_OPERATION",
    "CODE_SEARCH_OPERATION",
    "CODE_SEARCH_TOOL_SPEC",
    "MULTILANG_CODE_LOAD_TOOL_DESCRIPTION",
    "WHOLE_FILE_THRESHOLD_BYTES",
    "MLFileIndex",
    "MLFileSymbol",
    "build_multilang_imports",
    "build_multilang_outline",
    "index_multilang_file",
    "is_multifile_task",
    "normalize_codebase_files",
    "normalize_rel_path",
    "normalized_multilang_multifile_hash",
    "normalized_multilang_source_digest",
    "render_multilang_manifest",
    "serve_code_list",
    "serve_code_search",
    "serve_multilang_code_load",
]
