"""Lightweight, deterministic lexical block-level semantic trace instrumentors
and causal trace renderers for Java, Rust, C, C++20, Bash/Shell, and Perl (`DB::DB`).

Key invariants:
1. Student prompts ALWAYS show 100% clean, uninstrumented, idiomatic source.
2. Instrumentation runs ONLY on a temporary copy (or via isolated BASH_ENV for Bash)
   during reference export, and the execution engine asserts 100% behavioral parity
   against 2x uninstrumented native compilation/execution.
3. Trace events are written to a dedicated file/FD via env var `TINKER_TRACE_FILE`
   or `TINKER_TRACE_FD`, so `stdout` and `stderr` remain 100% pristine (critical for CLI tasks).
4. Host I/O RPC inserts synchronous `turn_split` markers into the trace file
   before delivering each tool response, guaranteeing strict causal partitioning
   with zero future leakage across turns.
"""

from __future__ import annotations

import json
import re
from typing import Any


def _compact_ws(text: str, max_len: int = 96) -> str:
    collapsed = re.sub(r"\s+", " ", text).strip()
    if len(collapsed) > max_len:
        return collapsed[: max_len - 3] + "..."
    return collapsed


def _c_escape(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )


def _scan_tokens(source: str, language: str) -> list[tuple[str, int, int]]:
    """Lex source into non-comment/non-string structural spans and significant chars.

    Returns list of (kind, start, end) where kind is one of:
      'brace_open', 'brace_close', 'paren_open', 'paren_close', 'semi', 'other'
    Comments and string/char literals are skipped cleanly.
    """
    n = len(source)
    i = 0
    tokens: list[tuple[str, int, int]] = []
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        # Line comment
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        # Block comment (not in Zig)
        if language != "zig" and ch == "/" and nxt == "*":
            i += 2
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    i += 2
                    break
                i += 1
            continue
        # Zig multiline string literal \\...
        if language == "zig" and ch == "\\" and nxt == "\\":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        # Rust raw string r"...", r#"..."#, br#"..."#
        if language == "rust" and (
            (ch == "r" and nxt in ('"', "#"))
            or (ch == "b" and nxt == "r" and i + 2 < n and source[i + 2] in ('"', "#"))
        ):
            j = i + (2 if ch == "b" else 1)
            hashes = 0
            while j < n and source[j] == "#":
                hashes += 1
                j += 1
            if j < n and source[j] == '"':
                j += 1
                end_seq = '"' + ("#" * hashes)
                pos = source.find(end_seq, j)
                i = n if pos < 0 else pos + len(end_seq)
                continue
        # C++ raw string literal R"delim(...)delim"
        if language == "cpp" and ch == "R" and nxt == '"' and (i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_")):
            j = i + 2
            delim_start = j
            while j < n and source[j] != "(" and source[j] != "\n" and (j - delim_start) <= 16:
                j += 1
            if j < n and source[j] == "(":
                delim = source[delim_start:j]
                end_seq = ")" + delim + '"'
                pos = source.find(end_seq, j + 1)
                i = n if pos < 0 else pos + len(end_seq)
                continue
        # Java text block """..."""
        if language == "java" and source[i : i + 3] == '"""':
            pos = source.find('"""', i + 3)
            i = n if pos < 0 else pos + 3
            continue
        # Double-quoted string
        if ch == '"':
            i += 1
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if source[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        # Single-quoted char literal (careful with Rust lifetimes like 'a and C++14 digit separators like 1'000)
        if ch == "'":
            if language == "cpp" and i > 0 and (source[i - 1].isalnum() or source[i - 1] == "_"):
                i += 1
                continue
            if language == "rust":
                if i + 1 < n and source[i + 1] == "\\":
                    i += 2
                    while i < n and source[i] != "'" and source[i] != "\n":
                        i += 1
                    if i < n and source[i] == "'":
                        i += 1
                    continue
                if i + 2 < n and source[i + 2] == "'":
                    i += 3
                    continue
                # Lifetime token
                i += 1
                continue
            i += 1
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if source[i] == "'":
                    i += 1
                    break
                i += 1
            continue
        # C/C++ preprocessor line (#include, #define, ...)
        if language in ("c", "cpp") and ch == "#":
            while i < n:
                if source[i] == "\\" and i + 1 < n and source[i + 1] == "\n":
                    i += 2
                    continue
                if source[i] == "\n":
                    i += 1
                    break
                i += 1
            continue

        if ch == "{":
            tokens.append(("brace_open", i, i + 1))
        elif ch == "}":
            tokens.append(("brace_close", i, i + 1))
        elif ch == "(":
            tokens.append(("paren_open", i, i + 1))
        elif ch == ")":
            tokens.append(("paren_close", i, i + 1))
        elif ch == ";":
            tokens.append(("semi", i, i + 1))
        i += 1
    return tokens


def _header_before_brace(source: str, brace_pos: int, prev_delim_pos: int) -> str:
    start = max(prev_delim_pos + 1, brace_pos - 260)
    segment = source[start:brace_pos]
    # Strip line/block comments and C/C++ preprocessor directives inside header segment
    segment = re.sub(r"//[^\n]*", " ", segment)
    segment = re.sub(r"/\*[\s\S]*?\*/", " ", segment)
    segment = re.sub(r"(?m)^\s*#[^\n]*", " ", segment)
    return segment.strip()


def _extract_balanced_parens_from_end(header: str) -> tuple[str, str] | None:
    """Given `... kw (cond)`, return (prefix_before_paren, cond) if header ends with `)`."""
    s = header.rstrip()
    if not s.endswith(")"):
        return None
    depth = 0
    for idx in range(len(s) - 1, -1, -1):
        if s[idx] == ")":
            depth += 1
        elif s[idx] == "(":
            depth -= 1
            if depth == 0:
                return s[:idx].strip(), s[idx + 1 : -1].strip()
    return None


def _apply_insertions(source: str, insertions: list[tuple[int, str]]) -> str:
    if not insertions:
        return source
    out: list[str] = []
    cursor = 0
    for pos, text in sorted(insertions, key=lambda pair: pair[0]):
        out.append(source[cursor:pos])
        out.append(text)
        cursor = pos
    out.append(source[cursor:])
    return "".join(out)


# ---------------------------------------------------------------------------
# Java Instrumentor & Runtime Helper
# ---------------------------------------------------------------------------

JAVA_TRACE_HELPER_CLASS = r"""
package _tinker_rt;

public final class __TinkerTrace {
    private static java.io.PrintWriter writer;
    private static int eventCount = 0;
    private static final int MAX_EVENTS = 2500;
    private static String lastLoopKey = null;
    private static int lastLoopCount = 0;

    private static synchronized java.io.PrintWriter getWriter() {
        if (writer != null) return writer;
        String path = System.getenv("TINKER_TRACE_FILE");
        if (path == null || path.isEmpty()) return null;
        try {
            writer = new java.io.PrintWriter(new java.io.BufferedWriter(
                new java.io.FileWriter(path, true)), true);
            Runtime.getRuntime().addShutdownHook(new Thread(__TinkerTrace::flushLoop));
        } catch (Exception ignored) {
            return null;
        }
        return writer;
    }

    private static String esc(String s) {
        if (s == null) return "null";
        StringBuilder sb = new StringBuilder(s.length() + 8);
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\') sb.append("\\\\");
            else if (c == '"') sb.append("\\\"");
            else if (c == '\n') sb.append("\\n");
            else if (c == '\r') sb.append("\\r");
            else if (c == '\t') sb.append("\\t");
            else if (c < 0x20) sb.append(' ');
            else sb.append(c);
        }
        return sb.toString();
    }

    public static synchronized void flushLoop() {
        if (lastLoopKey != null && lastLoopCount > 0) {
            java.io.PrintWriter w = getWriter();
            if (w != null && eventCount < MAX_EVENTS) {
                eventCount++;
                w.println("{\"ev\":\"loop\",\"msg\":\"" + esc(lastLoopKey) + "\",\"count\":" + lastLoopCount + "}");
                w.flush();
            }
        }
        lastLoopKey = null;
        lastLoopCount = 0;
    }

    public static synchronized void ev(String kind, String msg) {
        flushLoop();
        java.io.PrintWriter w = getWriter();
        if (w == null || eventCount >= MAX_EVENTS) return;
        eventCount++;
        w.println("{\"ev\":\"" + esc(kind) + "\",\"msg\":\"" + esc(msg) + "\"}");
        w.flush();
    }

    public static synchronized void loop(String hdr) {
        if (hdr.equals(lastLoopKey)) {
            lastLoopCount++;
            return;
        }
        flushLoop();
        lastLoopKey = hdr;
        lastLoopCount = 1;
    }

    public static void enter(String fn) { ev("enter", fn); }
    public static void branch(String msg) { ev("branch", msg); }
    public static void caught(Throwable t) {
        String name = t == null ? "Throwable" : t.getClass().getSimpleName();
        String m = t == null ? "" : (t.getMessage() == null ? "" : t.getMessage());
        ev("catch", name + (m.isEmpty() ? "" : ": " + m));
    }
}
""".strip() + "\n"

_JAVA_SKIP_CLASS_RE = re.compile(r"\b(class|interface|enum|record)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_JAVA_METHOD_HDR_RE = re.compile(
    r"(?:^|\s)([A-Za-z_][A-Za-z0-9_]*)\s*$"
)
_JAVA_NON_METHODS = frozenset({"if", "else", "for", "while", "switch", "catch", "try", "finally", "synchronized", "do", "new", "return", "throw"})


def instrument_java_source(source: str, *, class_prefix: str = "") -> str:
    """Inject clean `__TinkerTrace` calls into Java methods, branches, loops, catch & finally blocks."""
    tokens = _scan_tokens(source, "java")
    insertions: list[tuple[int, str]] = []
    class_stack: list[tuple[int, str]] = []
    brace_depth = 0
    paren_depth = 0
    prev_delim = -1

    for kind, start, end in tokens:
        if kind == "paren_open":
            paren_depth += 1
            continue
        if kind == "paren_close":
            paren_depth = max(0, paren_depth - 1)
            continue
        if kind == "brace_open":
            if paren_depth > 0:
                brace_depth += 1
                prev_delim = start
                continue
            hdr = _header_before_brace(source, start, prev_delim)
            # Check if opening a class/interface/enum/record
            m_cls = _JAVA_SKIP_CLASS_RE.search(hdr)
            if m_cls and not re.search(r"\bnew\s+", hdr):
                brace_depth += 1
                class_stack.append((brace_depth, m_cls.group(2)))
                prev_delim = start
                continue

            # Skip anonymous array/initializer braces (`= {`, `new int[] {`, `, {`, `( {`)
            trimmed_hdr = hdr.rstrip()
            if (
                not trimmed_hdr
                or trimmed_hdr.endswith(("=", ",", "(", "[", "]", "->", ":"))
                or re.search(r"\bnew\s+[A-Za-z0-9_<>\[\].]+\s*(?:\([^)]*\))?\s*$", trimmed_hdr)
            ):
                brace_depth += 1
                prev_delim = start
                continue

            cur_class = class_stack[-1][1] if class_stack else class_prefix
            paren = _extract_balanced_parens_from_end(trimmed_hdr)

            if re.search(r"(?:^|\b)else\s*$", trimmed_hdr):
                insertions.append((end, ' _tinker_rt.__TinkerTrace.branch("else");'))
            elif re.search(r"(?:^|\b)finally\s*$", trimmed_hdr):
                insertions.append((end, ' _tinker_rt.__TinkerTrace.ev("finally", "finally");'))
            elif re.search(r"(?:^|\b)try\s*$", trimmed_hdr):
                insertions.append((end, ' _tinker_rt.__TinkerTrace.ev("try", "try");'))
            elif re.search(r"(?:^|\b)do\s*$", trimmed_hdr):
                insertions.append((end, ' _tinker_rt.__TinkerTrace.loop("do-while");'))
            elif paren is not None:
                before_p, inside_p = paren
                if re.search(r"(?:^|\b)else\s+if\s*$", before_p):
                    cond = _compact_ws(inside_p, 72)
                    insertions.append((end, f' _tinker_rt.__TinkerTrace.branch("else if ({_c_escape(cond)}) -> true");'))
                elif re.search(r"(?:^|\b)if\s*$", before_p):
                    cond = _compact_ws(inside_p, 72)
                    insertions.append((end, f' _tinker_rt.__TinkerTrace.branch("if ({_c_escape(cond)}) -> true");'))
                elif re.search(r"(?:^|\b)for\s*$", before_p):
                    cond = _compact_ws(inside_p, 72)
                    insertions.append((end, f' _tinker_rt.__TinkerTrace.loop("for ({_c_escape(cond)})");'))
                elif re.search(r"(?:^|\b)while\s*$", before_p):
                    cond = _compact_ws(inside_p, 72)
                    insertions.append((end, f' _tinker_rt.__TinkerTrace.loop("while ({_c_escape(cond)})");'))
                elif re.search(r"(?:^|\b)catch\s*$", before_p):
                    parts = inside_p.strip().split()
                    ex_var = parts[-1] if parts else ""
                    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", ex_var):
                        insertions.append((end, f" _tinker_rt.__TinkerTrace.caught({ex_var});"))
                    else:
                        insertions.append((end, f' _tinker_rt.__TinkerTrace.ev("catch", "{_c_escape(_compact_ws(inside_p, 64))}");'))
                elif re.search(r"(?:^|\b)(?:switch|synchronized|try)\s*$", before_p):
                    pass
                else:
                    # Potential method or constructor at class body depth
                    # Strip `throws ...` before paren check doesn't apply here; handled below
                    m_fn = _JAVA_METHOD_HDR_RE.search(before_p)
                    if m_fn and brace_depth >= 1 and class_stack and brace_depth == class_stack[-1][0]:
                        fn_name = m_fn.group(1)
                        # Skip constructors (cannot call before super()/this()!)
                        if fn_name not in _JAVA_NON_METHODS and fn_name != cur_class:
                            label = f"{cur_class}.{fn_name}" if cur_class else fn_name
                            insertions.append((end, f' _tinker_rt.__TinkerTrace.enter("{_c_escape(label)}");'))
            else:
                # Handle `method(...) throws SomeException {`
                m_throws = re.search(r"\)\s*throws\s+[A-Za-z0-9_.,\s]+$", trimmed_hdr)
                if m_throws and class_stack and brace_depth == class_stack[-1][0]:
                    before_throws = trimmed_hdr[: m_throws.start() + 1]
                    paren2 = _extract_balanced_parens_from_end(before_throws)
                    if paren2 is not None:
                        m_fn = _JAVA_METHOD_HDR_RE.search(paren2[0])
                        if m_fn:
                            fn_name = m_fn.group(1)
                            if fn_name not in _JAVA_NON_METHODS and fn_name != cur_class:
                                label = f"{cur_class}.{fn_name}" if cur_class else fn_name
                                insertions.append((end, f' _tinker_rt.__TinkerTrace.enter("{_c_escape(label)}");'))

            brace_depth += 1
            prev_delim = start
        elif kind == "brace_close":
            if class_stack and brace_depth == class_stack[-1][0]:
                class_stack.pop()
            brace_depth = max(0, brace_depth - 1)
            prev_delim = start
        elif kind == "semi":
            if paren_depth == 0:
                prev_delim = start

    return _apply_insertions(source, insertions)


# ---------------------------------------------------------------------------
# Rust Instrumentor & Runtime Helper
# ---------------------------------------------------------------------------

RUST_TRACE_MODULE = r"""
pub mod __tinker_trace {
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::sync::Mutex;

    struct State {
        count: usize,
        last_loop: Option<(String, usize)>,
    }

    static STATE: Mutex<State> = Mutex::new(State { count: 0, last_loop: None });
    const MAX_EVENTS: usize = 2500;

    fn esc(s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 8);
        for c in s.chars() {
            match c {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => out.push(' '),
                c => out.push(c),
            }
        }
        out
    }

    fn write_line(line: &str) {
        if let Ok(path) = std::env::var("TINKER_TRACE_FILE") {
            if !path.is_empty() {
                if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
                    let _ = writeln!(f, "{}", line);
                    let _ = f.flush();
                }
            }
        }
    }

    fn flush_locked(st: &mut State) {
        if let Some((key, cnt)) = st.last_loop.take() {
            if cnt > 0 && st.count < MAX_EVENTS {
                st.count += 1;
                write_line(&format!("{{\"ev\":\"loop\",\"msg\":\"{}\",\"count\":{}}}", esc(&key), cnt));
            }
        }
    }

    pub fn flush() {
        if let Ok(mut st) = STATE.lock() {
            flush_locked(&mut st);
        }
    }

    pub fn ev(kind: &str, msg: &str) {
        if let Ok(mut st) = STATE.lock() {
            flush_locked(&mut st);
            if st.count >= MAX_EVENTS {
                return;
            }
            st.count += 1;
            write_line(&format!("{{\"ev\":\"{}\",\"msg\":\"{}\"}}", esc(kind), esc(msg)));
        }
    }

    pub fn enter(name: &str) { ev("enter", name); }
    pub fn branch(msg: &str) { ev("branch", msg); }

    pub fn loop_iter(hdr: &str) {
        if let Ok(mut st) = STATE.lock() {
            if let Some((ref k, ref mut c)) = st.last_loop {
                if k == hdr {
                    *c += 1;
                    return;
                }
            }
            flush_locked(&mut st);
            st.last_loop = Some((hdr.to_string(), 1));
        }
    }
}
""".strip() + "\n"

_RUST_FN_RE = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_RUST_CONST_FN_RE = re.compile(r"\bconst\s+(?:unsafe\s+)?fn\b")
_RUST_TYPE_BLOCK_RE = re.compile(r"\b(?:struct|enum|trait|impl|mod|union|extern)\b")


def instrument_rust_source(source: str, *, module_prefix: str = "") -> str:
    """Inject clean `crate::__tinker_trace` hooks into Rust functions, branches, loops, and match arms."""
    tokens = _scan_tokens(source, "rust")
    insertions: list[tuple[int, str]] = []
    prev_delim = -1
    fn_depth_stack: list[int] = []
    brace_depth = 0

    for kind, start, end in tokens:
        if kind == "brace_open":
            hdr = _header_before_brace(source, start, prev_delim)
            # Take only the tail after any unmatched opening paren/bracket or `=>`
            trimmed = hdr.strip()
            in_fn = len(fn_depth_stack) > 0

            # Skip `const fn` and type/module/impl definitions
            if _RUST_CONST_FN_RE.search(trimmed):
                brace_depth += 1
                prev_delim = start
                continue

            if not in_fn:
                m_fn = _RUST_FN_RE.search(trimmed)
                # Ensure this is an actual fn body (not `struct Foo` or `impl Foo` or `trait Bar`)
                if m_fn and not re.search(r"\b(?:struct|enum|trait|mod|union)\b", trimmed[: m_fn.start()]):
                    # Avoid `impl Foo {` accidentally matching nothing — already guarded by m_fn
                    fn_name = m_fn.group(1)
                    label = f"{module_prefix}::{fn_name}" if module_prefix else fn_name
                    insertions.append((end, f' crate::__tinker_trace::enter("{_c_escape(label)}");'))
                    brace_depth += 1
                    fn_depth_stack.append(brace_depth)
                    prev_delim = start
                    continue
                brace_depth += 1
                prev_delim = start
                continue

            # Inside a function body: check nested fn, if/else, for/while/loop, match arm `pat => {`
            m_fn = _RUST_FN_RE.search(trimmed)
            if m_fn and not re.search(r"\b(?:struct|enum|trait|mod|union)\b", trimmed[: m_fn.start()]):
                fn_name = m_fn.group(1)
                insertions.append((end, f' crate::__tinker_trace::enter("{_c_escape(fn_name)}");'))
                brace_depth += 1
                fn_depth_stack.append(brace_depth)
                prev_delim = start
                continue

            # Match arm block: `<pat> => {` (ignore closures `|x| {` and `match expr {`)
            if trimmed.endswith("=>"):
                arm_pat = _compact_ws(trimmed[:-2].split("\n")[-1], 64)
                if arm_pat:
                    insertions.append((end, f' crate::__tinker_trace::branch("match {_c_escape(arm_pat)}");'))
            elif re.search(r"(?:^|\b)else\s*$", trimmed):
                insertions.append((end, ' crate::__tinker_trace::branch("else");'))
            elif re.search(r"(?:^|\b)loop\s*$", trimmed):
                insertions.append((end, ' crate::__tinker_trace::loop_iter("loop");'))
            else:
                # Check for leading/trailing control keyword in current expression
                # Split on `=` / `return` / `=>` if this is e.g. `let x = if cond {`
                m_ctrl = re.search(r"(?:^|[=;({\n])\s*(else\s+if|if|for|while)\s+(.+)$", trimmed, re.DOTALL)
                if m_ctrl:
                    kw = re.sub(r"\s+", " ", m_ctrl.group(1))
                    cond = _compact_ws(m_ctrl.group(2), 72)
                    # Guard against struct literals or `if !match x {` inside conditions
                    if not re.search(r"\b[A-Z][A-Za-z0-9_]*\s*$", cond) and not re.search(r"\bmatch\b", cond):
                        if kw in ("if", "else if"):
                            insertions.append((end, f' crate::__tinker_trace::branch("{kw} {_c_escape(cond)} -> true");'))
                        else:
                            insertions.append((end, f' crate::__tinker_trace::loop_iter("{kw} {_c_escape(cond)}");'))

            brace_depth += 1
            prev_delim = start
        elif kind == "brace_close":
            if fn_depth_stack and brace_depth == fn_depth_stack[-1]:
                fn_depth_stack.pop()
            brace_depth = max(0, brace_depth - 1)
            prev_delim = start
        elif kind == "semi":
            prev_delim = start

    return _apply_insertions(source, insertions)


# ---------------------------------------------------------------------------
# C Instrumentor & Runtime Helper
# ---------------------------------------------------------------------------

C_TRACE_HEADER = r"""
#ifndef TINKER_TRACE_H
#define TINKER_TRACE_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static FILE *__tinker_trace_fp = NULL;
static int __tinker_trace_inited = 0;
static int __tinker_trace_count = 0;
static char __tinker_last_loop[160] = "";
static int __tinker_last_loop_count = 0;

static void __tinker_trace_esc(FILE *f, const char *s) {
    if (!s) { fputs("null", f); return; }
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '\\') fputs("\\\\", f);
        else if (*p == '"') fputs("\\\"", f);
        else if (*p == '\n') fputs("\\n", f);
        else if (*p == '\r') fputs("\\r", f);
        else if (*p == '\t') fputs("\\t", f);
        else if (*p < 0x20) fputc(' ', f);
        else fputc(*p, f);
    }
}

static FILE *__tinker_trace_open(void);

static void __tinker_trace_flush_loop(void) {
    if (__tinker_last_loop_count > 0 && __tinker_last_loop[0] != '\0') {
        FILE *f = __tinker_trace_open();
        if (f && __tinker_trace_count < 2500) {
            __tinker_trace_count++;
            fputs("{\"ev\":\"loop\",\"msg\":\"", f);
            __tinker_trace_esc(f, __tinker_last_loop);
            fprintf(f, "\",\"count\":%d}\n", __tinker_last_loop_count);
            fflush(f);
        }
    }
    __tinker_last_loop[0] = '\0';
    __tinker_last_loop_count = 0;
}

static FILE *__tinker_trace_open(void) {
    if (!__tinker_trace_inited) {
        __tinker_trace_inited = 1;
        const char *path = getenv("TINKER_TRACE_FILE");
        if (path && path[0] != '\0') {
            __tinker_trace_fp = fopen(path, "a");
            atexit(__tinker_trace_flush_loop);
        }
    }
    return __tinker_trace_fp;
}

static void __tinker_trace_ev(const char *kind, const char *msg) {
    __tinker_trace_flush_loop();
    FILE *f = __tinker_trace_open();
    if (!f || __tinker_trace_count >= 2500) return;
    __tinker_trace_count++;
    fputs("{\"ev\":\"", f);
    __tinker_trace_esc(f, kind);
    fputs("\",\"msg\":\"", f);
    __tinker_trace_esc(f, msg);
    fputs("\"}\n", f);
    fflush(f);
}

static void __tinker_trace_loop(const char *hdr) {
    if (strcmp(__tinker_last_loop, hdr) == 0) {
        __tinker_last_loop_count++;
        return;
    }
    __tinker_trace_flush_loop();
    strncpy(__tinker_last_loop, hdr, sizeof(__tinker_last_loop) - 1);
    __tinker_last_loop[sizeof(__tinker_last_loop) - 1] = '\0';
    __tinker_last_loop_count = 1;
}
#endif
""".strip() + "\n"

_C_NON_FUNC_KW = frozenset({"if", "else", "for", "while", "switch", "do", "struct", "enum", "union", "typedef", "return"})


def instrument_c_source(source: str) -> str:
    """Inject clean `__tinker_trace_*` hooks into C functions, branches, and loops."""
    tokens = _scan_tokens(source, "c")
    insertions: list[tuple[int, str]] = []
    brace_depth = 0
    paren_depth = 0
    prev_delim = -1

    for kind, start, end in tokens:
        if kind == "paren_open":
            paren_depth += 1
            continue
        if kind == "paren_close":
            paren_depth = max(0, paren_depth - 1)
            continue
        if kind == "brace_open":
            if paren_depth > 0:
                brace_depth += 1
                prev_delim = start
                continue
            hdr = _header_before_brace(source, start, prev_delim)
            trimmed = hdr.strip()

            # Skip initializers (`= {`, `, {`, `( {`, `] {`, compound literals `) {` where inside parens is type)
            if not trimmed or trimmed.endswith(("=", ",", "(", "[", "]", ":")):
                brace_depth += 1
                prev_delim = start
                continue

            if re.search(r"\b(?:struct|enum|union)\b", trimmed) and "(" not in trimmed:
                brace_depth += 1
                prev_delim = start
                continue

            paren = _extract_balanced_parens_from_end(trimmed)
            if brace_depth == 0:
                if paren is not None:
                    before_p, _inside_p = paren
                    m_fn = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", before_p)
                    if m_fn and m_fn.group(1) not in _C_NON_FUNC_KW:
                        fn_name = m_fn.group(1)
                        insertions.append((end, f' __tinker_trace_ev("enter", "{_c_escape(fn_name)}");'))
            else:
                if re.search(r"(?:^|\b)else\s*$", trimmed):
                    insertions.append((end, ' __tinker_trace_ev("branch", "else");'))
                elif re.search(r"(?:^|\b)do\s*$", trimmed):
                    insertions.append((end, ' __tinker_trace_loop("do-while");'))
                elif paren is not None:
                    before_p, inside_p = paren
                    if re.search(r"(?:^|\b)else\s+if\s*$", before_p):
                        cond = _compact_ws(inside_p, 72)
                        insertions.append((end, f' __tinker_trace_ev("branch", "else if ({_c_escape(cond)}) -> true");'))
                    elif re.search(r"(?:^|\b)if\s*$", before_p):
                        cond = _compact_ws(inside_p, 72)
                        insertions.append((end, f' __tinker_trace_ev("branch", "if ({_c_escape(cond)}) -> true");'))
                    elif re.search(r"(?:^|\b)for\s*$", before_p):
                        cond = _compact_ws(inside_p, 72)
                        insertions.append((end, f' __tinker_trace_loop("for ({_c_escape(cond)})");'))
                    elif re.search(r"(?:^|\b)while\s*$", before_p):
                        cond = _compact_ws(inside_p, 72)
                        insertions.append((end, f' __tinker_trace_loop("while ({_c_escape(cond)})");'))

            brace_depth += 1
            prev_delim = start
        elif kind == "brace_close":
            brace_depth = max(0, brace_depth - 1)
            prev_delim = start
        elif kind == "semi":
            if paren_depth == 0:
                prev_delim = start

    return '#include "__tinker_trace.h"\n' + _apply_insertions(source, insertions)


# ---------------------------------------------------------------------------
# C++20 Instrumentor & Runtime Helper (inline globals for multi-TU safety)
# ---------------------------------------------------------------------------

CPP_TRACE_HEADER = r"""
#ifndef TINKER_CPP_TRACE_HPP
#define TINKER_CPP_TRACE_HPP
#include <concepts>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <type_traits>

namespace __tinker_rt {
inline std::FILE *trace_fp = nullptr;
inline int trace_inited = 0;
inline int trace_count = 0;
inline char last_loop[160] = "";
inline int last_loop_count = 0;

inline void esc(std::FILE *f, const char *s) {
    if (!s) { std::fputs("null", f); return; }
    for (const unsigned char *p = reinterpret_cast<const unsigned char *>(s); *p; ++p) {
        if (*p == '\\') std::fputs("\\\\", f);
        else if (*p == '"') std::fputs("\\\"", f);
        else if (*p == '\n') std::fputs("\\n", f);
        else if (*p == '\r') std::fputs("\\r", f);
        else if (*p == '\t') std::fputs("\\t", f);
        else if (*p < 0x20) std::fputc(' ', f);
        else std::fputc(*p, f);
    }
}

inline std::FILE *open_fp();

inline void flush_loop() {
    if (last_loop_count > 0 && last_loop[0] != '\0') {
        std::FILE *f = open_fp();
        if (f && trace_count < 2500) {
            ++trace_count;
            std::fputs("{\"ev\":\"loop\",\"msg\":\"", f);
            esc(f, last_loop);
            std::fprintf(f, "\",\"count\":%d}\n", last_loop_count);
            std::fflush(f);
        }
    }
    last_loop[0] = '\0';
    last_loop_count = 0;
}

inline std::FILE *open_fp() {
    if (!trace_inited) {
        trace_inited = 1;
        const char *path = std::getenv("TINKER_TRACE_FILE");
        if (path && path[0] != '\0') {
            trace_fp = std::fopen(path, "a");
            std::atexit(flush_loop);
        }
    }
    return trace_fp;
}

inline void ev(const char *kind, const char *msg) {
    flush_loop();
    std::FILE *f = open_fp();
    if (!f || trace_count >= 2500) return;
    ++trace_count;
    std::fputs("{\"ev\":\"", f);
    esc(f, kind);
    std::fputs("\",\"msg\":\"", f);
    esc(f, msg);
    std::fputs("\"}\n", f);
    std::fflush(f);
}

inline void loop_iter(const char *hdr) {
    if (std::strcmp(last_loop, hdr) == 0) {
        ++last_loop_count;
        return;
    }
    flush_loop();
    std::strncpy(last_loop, hdr, sizeof(last_loop) - 1);
    last_loop[sizeof(last_loop) - 1] = '\0';
    last_loop_count = 1;
}

template <typename T>
inline void caught(const T &ex, const char *label) {
    if constexpr (std::derived_from<std::decay_t<T>, std::exception>) {
        std::string msg = std::string(label) + ": " + ex.what();
        ev("catch", msg.c_str());
    } else {
        ev("catch", label);
    }
}
} // namespace __tinker_rt
#endif
""".strip() + "\n"

_CPP_NON_FUNC_KW = frozenset({
    "if", "else", "for", "while", "switch", "do", "struct", "class", "enum", "union",
    "typedef", "return", "try", "catch", "namespace", "using", "new", "delete", "throw",
    "co_return", "co_yield", "requires", "decltype", "sizeof", "alignof", "noexcept",
})
_CPP_SCOPE_DECL_RE = re.compile(
    r"\b(class|struct|enum\s+class|enum|union|namespace)\s+(?:final\s+)?([A-Za-z_][A-Za-z0-9_]*)\b"
)


def _strip_cpp_ctor_init_list(hdr: str) -> str:
    """Strip constructor member-initializer list `: a(x), b(y)` after closing `)` at paren depth 0."""
    depth = 0
    angle = 0
    seen_paren_close = False
    i = 0
    n = len(hdr)
    while i < n:
        ch = hdr[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
            if depth == 0:
                seen_paren_close = True
        elif ch == "<" and depth == 0:
            angle += 1
        elif ch == ">" and depth == 0 and angle > 0:
            angle -= 1
        elif ch == ":" and depth == 0 and angle == 0 and seen_paren_close:
            prev_c = hdr[i - 1] if i > 0 else ""
            next_c = hdr[i + 1] if i + 1 < n else ""
            if prev_c != ":" and next_c != ":":
                return hdr[:i].rstrip()
        i += 1
    return hdr


def _strip_cpp_fn_qualifiers(hdr: str) -> str:
    """Strip trailing C++ method qualifiers (`const`, `noexcept(...)`, `override`, `final`, `-> Ret`)."""
    s = _strip_cpp_ctor_init_list(hdr).rstrip()
    # Remove trailing `-> ReturnType` if present at paren depth 0
    # Iteratively strip trailing qualifiers after final `)`
    changed = True
    while changed:
        changed = False
        m_trail = re.search(
            r"\)\s*(?:const|volatile|mutable|override|final|&|&&|noexcept(?:\s*\([^)]*\))?|\s*->\s*[^({;]+)+\s*$",
            s,
        )
        if m_trail:
            s = s[: m_trail.start() + 1].rstrip()
            changed = True
    return s


def instrument_cpp_source(source: str) -> str:
    """Inject clean `__tinker_rt::*` hooks into C++20 functions, methods, ctors, dtors, branches, loops, try/catch."""
    tokens = _scan_tokens(source, "cpp")
    insertions: list[tuple[int, str]] = []
    brace_depth = 0
    paren_depth = 0
    prev_delim = -1
    # Stack of (brace_depth_inside, kind, name) for class/struct/namespace/enum/union
    scope_stack: list[tuple[int, str, str]] = []
    # Stack of brace_depth_inside for active function/method/ctor/dtor bodies
    fn_depth_stack: list[int] = []

    for kind, start, end in tokens:
        if kind == "paren_open":
            paren_depth += 1
            continue
        if kind == "paren_close":
            paren_depth = max(0, paren_depth - 1)
            continue
        if kind == "brace_open":
            if paren_depth > 0:
                brace_depth += 1
                prev_delim = start
                continue
            hdr = _header_before_brace(source, start, prev_delim)
            trimmed = hdr.strip()
            in_fn = len(fn_depth_stack) > 0

            # Skip initializers (`= {`, `, {`, `( {`, `[ {`, `] {`, `-> {`)
            if not trimmed or trimmed.endswith(("=", ",", "(", "[", "]", "->")):
                brace_depth += 1
                prev_delim = start
                continue

            if not in_fn:
                # Check for namespace / class / struct / enum / union declaration
                # Must not be a function whose return/param type contains `struct Foo`
                m_scope = _CPP_SCOPE_DECL_RE.search(trimmed)
                is_type_scope = False
                if m_scope:
                    before_kw = trimmed[: m_scope.start()].strip()
                    after_name = trimmed[m_scope.end() :].strip()
                    # A class/struct/namespace def does not have `(` before its name unless inside template<...>
                    if "(" not in after_name and "(" not in before_kw:
                        is_type_scope = True
                if is_type_scope and m_scope is not None:
                    brace_depth += 1
                    skind = m_scope.group(1).split()[0]
                    sname = m_scope.group(2)
                    scope_stack.append((brace_depth, skind, sname))
                    prev_delim = start
                    continue
                # Anonymous namespace `namespace {` or `extern "C" {`
                if re.search(r"(?:^|\b)(?:namespace|extern\s+\"[^\"]+\")\s*$", trimmed):
                    brace_depth += 1
                    scope_stack.append((brace_depth, "namespace", ""))
                    prev_delim = start
                    continue

                # Skip constexpr / consteval functions (including uppercase CONSTEXPR macros)
                if re.search(r"\b(?:constexpr|consteval|[A-Z0-9_]*CONSTEXPR[A-Z0-9_]*)\b", trimmed):
                    brace_depth += 1
                    fn_depth_stack.append(brace_depth)
                    prev_delim = start
                    continue

                # Skip lambdas at namespace/class initializer scope (`[...] (...) {`)
                if re.search(r"\]\s*(?:<[^>]*>)?\s*\(", trimmed):
                    brace_depth += 1
                    fn_depth_stack.append(brace_depth)
                    prev_delim = start
                    continue

                cleaned_hdr = _strip_cpp_fn_qualifiers(trimmed)
                paren = _extract_balanced_parens_from_end(cleaned_hdr)
                if paren is not None:
                    before_p, _inside_p = paren
                    # Match operator overloads, destructors (~Name), qualified (A::B), or regular identifiers
                    m_op = re.search(r"(operator\s*(?:\(\)|\[\]|[^\s(]+))\s*$", before_p)
                    m_fn = re.search(r"((?:[A-Za-z_][A-Za-z0-9_]*::)*~?[A-Za-z_][A-Za-z0-9_]*)\s*$", before_p)
                    fn_raw = m_op.group(1) if m_op else (m_fn.group(1) if m_fn else "")
                    base_name = fn_raw.split("::")[-1] if fn_raw else ""
                    if fn_raw and base_name not in _CPP_NON_FUNC_KW and not before_p.rstrip().endswith((":", "?")):
                        # Qualify with enclosing class/struct if inside one
                        enclosing_cls = ""
                        for _d, sk, sn in reversed(scope_stack):
                            if sk in ("class", "struct") and sn:
                                enclosing_cls = sn
                                break
                        label = (
                            f"{enclosing_cls}::{fn_raw}"
                            if (enclosing_cls and "::" not in fn_raw)
                            else fn_raw
                        )
                        if base_name.startswith("~"):
                            ev_kind = "dtor"
                        elif enclosing_cls and base_name == enclosing_cls:
                            ev_kind = "ctor"
                        else:
                            ev_kind = "enter"
                        insertions.append((end, f' __tinker_rt::ev("{ev_kind}", "{_c_escape(label)}");'))
                        brace_depth += 1
                        fn_depth_stack.append(brace_depth)
                        prev_delim = start
                        continue

                brace_depth += 1
                prev_delim = start
                continue

            # Inside a function body (`in_fn == True`): only instrument control-flow blocks
            if re.search(r"(?:^|\b)else\s*$", trimmed):
                insertions.append((end, ' __tinker_rt::ev("branch", "else");'))
            elif re.search(r"(?:^|\b)try\s*$", trimmed):
                insertions.append((end, ' __tinker_rt::ev("try", "try");'))
            elif re.search(r"(?:^|\b)do\s*$", trimmed):
                insertions.append((end, ' __tinker_rt::loop_iter("do-while");'))
            else:
                paren = _extract_balanced_parens_from_end(trimmed)
                if paren is not None:
                    before_p, inside_p = paren
                    if re.search(r"(?:^|\b)else\s+if(?:\s+constexpr)?\s*$", before_p):
                        cond = _compact_ws(inside_p, 72)
                        insertions.append((end, f' __tinker_rt::ev("branch", "else if ({_c_escape(cond)}) -> true");'))
                    elif re.search(r"(?:^|\b)if(?:\s+constexpr)?\s*$", before_p):
                        cond = _compact_ws(inside_p, 72)
                        insertions.append((end, f' __tinker_rt::ev("branch", "if ({_c_escape(cond)}) -> true");'))
                    elif re.search(r"(?:^|\b)for\s*$", before_p):
                        cond = _compact_ws(inside_p, 72)
                        insertions.append((end, f' __tinker_rt::loop_iter("for ({_c_escape(cond)})");'))
                    elif re.search(r"(?:^|\b)while\s*$", before_p):
                        cond = _compact_ws(inside_p, 72)
                        insertions.append((end, f' __tinker_rt::loop_iter("while ({_c_escape(cond)})");'))
                    elif re.search(r"(?:^|\b)catch\s*$", before_p):
                        inside_clean = inside_p.strip()
                        if inside_clean == "...":
                            insertions.append((end, ' __tinker_rt::ev("catch", "...");'))
                        else:
                            m_var = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", inside_clean)
                            ex_var = m_var.group(1) if m_var else ""
                            type_part = _compact_ws(inside_clean[: m_var.start()].strip(), 56) if m_var else _compact_ws(inside_clean, 56)
                            if ex_var and type_part and ex_var not in ("int", "double", "char", "bool", "long", "short", "const", "auto", "exception"):
                                insertions.append((end, f' __tinker_rt::caught({ex_var}, "{_c_escape(type_part)}");'))
                            else:
                                insertions.append((end, f' __tinker_rt::ev("catch", "{_c_escape(_compact_ws(inside_clean, 64))}");'))

            brace_depth += 1
            prev_delim = start
        elif kind == "brace_close":
            if fn_depth_stack and brace_depth == fn_depth_stack[-1]:
                fn_depth_stack.pop()
            if scope_stack and brace_depth == scope_stack[-1][0]:
                scope_stack.pop()
            brace_depth = max(0, brace_depth - 1)
            prev_delim = start
        elif kind == "semi":
            if paren_depth == 0:
                prev_delim = start

    return '#include "__tinker_trace.hpp"\n' + _apply_insertions(source, insertions)


# ---------------------------------------------------------------------------
# Bash / Shell + AWK + jq Deterministic DEBUG-Trap Semantic Tracer
# ---------------------------------------------------------------------------

BASH_TRACE_ENV_SCRIPT = r"""
unset BASH_ENV
__tinker_tr_cnt=0
__tinker_tr_dbg() {
  local __rc=$?
  local __fn="${FUNCNAME[1]:-main}"
  local __ln="${BASH_LINENO[0]:-0}"
  local __cmd="${BASH_COMMAND:-}"
  if [[ "$__fn" == __tinker_tr_* || "$__cmd" == *__tinker_tr_* ]]; then return 0; fi
  if (( __tinker_tr_cnt >= 2500 )); then return 0; fi
  __tinker_tr_cnt=$((__tinker_tr_cnt + 1))
  if [[ -n "${TINKER_TRACE_FD:-}" ]]; then
    printf '%s\t%s\t%s\t%s\n' "$__fn" "$__ln" "$__rc" "${__cmd//$'\n'/ }" >&"${TINKER_TRACE_FD}" 2>/dev/null || true
  fi
  return 0
}
set -T
trap __tinker_tr_dbg DEBUG
""".strip() + "\n"


def parse_bash_raw_trace_to_jsonl(raw_tsv: str) -> str:
    """Convert raw Bash DEBUG-trap TSV lines (`fn\\tlineno\\tprev_rc\\tcmd`) into JSONL trace events."""
    events: list[dict[str, Any]] = []
    cur_fn = "main"
    last_cmd_key: str | None = None
    last_cmd_count = 0

    def _flush_cmd() -> None:
        nonlocal last_cmd_key, last_cmd_count
        if last_cmd_key is not None and last_cmd_count > 0:
            if last_cmd_count > 1:
                events.append({"ev": "loop", "msg": last_cmd_key, "count": last_cmd_count})
            else:
                events.append({"ev": "cmd", "msg": last_cmd_key})
        last_cmd_key = None
        last_cmd_count = 0

    for line in raw_tsv.splitlines():
        if not line.strip():
            continue
        if line.strip() == '{"ev":"turn_split"}':
            _flush_cmd()
            events.append({"ev": "turn_split"})
            continue
        parts = line.split("\t", 3)
        if len(parts) != 4:
            continue
        fn, _lineno, prev_rc_str, cmd_raw = parts
        cmd = _compact_ws(cmd_raw, 96)
        if not cmd or any(tok in cmd for tok in ("__tinker_tr_", "TINKER_TRACE_FD", "BASH_ENV", "trap __tinker_tr_")):
            continue
        if fn == "source" and cmd.startswith("trap "):
            continue

        try:
            prev_rc = int(prev_rc_str)
        except ValueError:
            prev_rc = 0

        if prev_rc != 0:
            _flush_cmd()
            events.append({"ev": "rc", "msg": f"prev_exit={prev_rc}"})

        if fn != cur_fn:
            cur_fn = fn
            if fn not in ("main", "source"):
                _flush_cmd()
                events.append({"ev": "enter", "msg": fn})

        if cmd == last_cmd_key:
            last_cmd_count += 1
        else:
            _flush_cmd()
            last_cmd_key = cmd
            last_cmd_count = 1

    _flush_cmd()
    return "\n".join(json.dumps(ev, ensure_ascii=False, separators=(",", ":")) for ev in events) + ("\n" if events else "")


# ---------------------------------------------------------------------------
# Perl Built-In DB::DB Semantic Tracer (`Devel::TinkerTrace`)
# ---------------------------------------------------------------------------

PERL_TRACE_MODULE = r"""
package DB;
use strict;

my $TFH;
my $EVENT_COUNT = 0;
my $MAX_EVENTS = 2500;
my @CALL_STACK = ();
my $LAST_LOOP_KEY = undef;
my $LAST_LOOP_COUNT = 0;
my $LAST_CAP = "";
my $LAST_ERR = "";
my %SEEN_LINE = ();

BEGIN {
    $^P |= 0x400;
    if (defined $ENV{TINKER_TRACE_FILE} && length $ENV{TINKER_TRACE_FILE}) {
        open($TFH, ">>:raw", $ENV{TINKER_TRACE_FILE});
    }
}

sub _esc {
    my ($s) = @_;
    $s = "" unless defined $s;
    $s =~ s/\\/\\\\/g;
    $s =~ s/"/\\"/g;
    $s =~ s/\n/\\n/g;
    $s =~ s/\r/\\r/g;
    $s =~ s/\t/\\t/g;
    $s =~ s/[\x00-\x1f]/ /g;
    return $s;
}

sub _compact {
    my ($s, $lim) = @_;
    $lim ||= 88;
    $s = "" unless defined $s;
    $s =~ s/^\s+|\s+$//g;
    $s =~ s/\s+/ /g;
    $s =~ s/\s+at\s+\S+\s+line\s+\d+\.?\s*$//;
    if (length($s) > $lim) {
        $s = substr($s, 0, $lim - 3) . "...";
    }
    return $s;
}

sub tinker_flush_loop {
    return unless $TFH;
    if (defined $LAST_LOOP_KEY && $LAST_LOOP_COUNT > 0) {
        if ($EVENT_COUNT < $MAX_EVENTS) {
            $EVENT_COUNT++;
            my $line = '{"ev":"loop","msg":"' . _esc($LAST_LOOP_KEY) . '","count":' . $LAST_LOOP_COUNT . "}\n";
            syswrite($TFH, $line);
        }
    }
    $LAST_LOOP_KEY = undef;
    $LAST_LOOP_COUNT = 0;
}

sub _emit {
    my ($ev, $msg) = @_;
    return unless $TFH;
    tinker_flush_loop();
    return if $EVENT_COUNT >= $MAX_EVENTS;
    $EVENT_COUNT++;
    my $line = '{"ev":"' . _esc($ev) . '","msg":"' . _esc($msg) . "\"}\n";
    syswrite($TFH, $line);
}

sub tinker_emit_io {
    my ($msg) = @_;
    _emit("io", _compact($msg, 88));
}

sub _is_ignored_file {
    my ($file) = @_;
    return 1 unless defined $file;
    return 1 if $file =~ m{^/usr/|^/lib/|Devel/TinkerTrace\.pm$|(?:/|^)Host\.pm$|__tinker_perl_harness\.pl$|^\(eval};
    return 0;
}

sub DB {
    return unless $TFH;
    return if $EVENT_COUNT >= $MAX_EVENTS;

    # Capture caller regex matches and eval error BEFORE running any regex in DB::DB
    my $c1 = defined($1) ? "$1" : undef;
    my $c2 = defined($2) ? "$2" : undef;
    my $c3 = defined($3) ? "$3" : undef;
    my $raw_err = "";
    if (defined $@ && $@ ne "") {
        $raw_err = ref($@) ? ref($@) : "$@";
    }

    local ($!, $^E, $?, $_, $,, $\);

    my ($pkg, $file, $line) = caller(0);
    return if _is_ignored_file($file);

    # Compute current user call-stack frames
    my @frames = ();
    my $d = 1;
    while (my @c = caller($d)) {
        my ($cf, $csub) = ($c[1], $c[3]);
        if (defined $csub && $csub ne "(eval)" && $csub !~ /^DB::/ && $csub !~ /::(?:BEGIN|END|INIT|CHECK|UNITCHECK)$/ && !_is_ignored_file($cf)) {
            unshift @frames, $csub;
        }
        $d++;
        last if $d > 40;
    }

    # Emit ret / enter transitions by diffing @CALL_STACK vs @frames
    my $common = 0;
    while ($common < scalar(@CALL_STACK) && $common < scalar(@frames) && $CALL_STACK[$common] eq $frames[$common]) {
        $common++;
    }
    while (scalar(@CALL_STACK) > $common) {
        my $left = pop @CALL_STACK;
        _emit("ret", $left);
    }
    for (my $i = $common; $i < scalar(@frames); $i++) {
        push @CALL_STACK, $frames[$i];
        _emit("enter", $frames[$i]);
    }

    # Emit eval error transitions
    my $norm_err = _compact($raw_err, 80);
    if ($norm_err ne $LAST_ERR) {
        $LAST_ERR = $norm_err;
        if ($norm_err ne "") {
            _emit("catch", "eval: $norm_err");
        }
    }

    # Emit regex capture transitions
    my @caps = ();
    push @caps, '$1=' . _compact($c1, 28) if defined $c1;
    push @caps, '$2=' . _compact($c2, 28) if defined $c2;
    push @caps, '$3=' . _compact($c3, 24) if defined $c3;
    my $cap_str = join(" ", @caps);
    if ($cap_str ne $LAST_CAP) {
        $LAST_CAP = $cap_str;
        if ($cap_str ne "") {
            _emit("regex", $cap_str);
        }
    }

    # Inspect source line for branch & loop checkpoints
    my $lines_ref;
    { no strict "refs"; $lines_ref = \@{"main::_<$file"}; }
    my $src = ($lines_ref && defined $lines_ref->[$line]) ? _compact($lines_ref->[$line], 80) : "";
    return unless length($src);

    my $loc_key = "L$line: $src";
    if ($src =~ /^(?:for|foreach|while|until)\b/) {
        if (defined $LAST_LOOP_KEY && $LAST_LOOP_KEY eq $loc_key) {
            $LAST_LOOP_COUNT++;
        } else {
            tinker_flush_loop();
            $LAST_LOOP_KEY = $loc_key;
            $LAST_LOOP_COUNT = 1;
        }
        return;
    }

    if ($src =~ /^(?:if|elsif|unless|when)\b/) {
        _emit("branch", $loc_key);
        return;
    }

    # Collapse repeated non-header loop body hits cleanly
    my $hit = ++$SEEN_LINE{"$file:$line"};
    if ($hit > 1 && defined $LAST_LOOP_KEY) {
        $LAST_LOOP_COUNT++;
    }
}

END {
    tinker_flush_loop();
    while (@CALL_STACK) {
        my $left = pop @CALL_STACK;
        _emit("ret", $left);
    }
}

1;
""".strip() + "\n"


# ---------------------------------------------------------------------------
# Tcl 8.6 Native Semantic Execution Tracer (trace add execution)
# ---------------------------------------------------------------------------

TCL_TRACE_MODULE = r"""
namespace eval ::__tinker_tcl_tr {
    variable active 0
    variable ch ""
    variable count 0
    variable max_events 220
    variable loop_key ""
    variable loop_count 0
    variable last_state ""
    variable owner_stack {}

    proc init {} {
        variable ch
        if {$ch ne ""} return
        if {[info exists ::env(TINKER_TRACE_FILE)] && $::env(TINKER_TRACE_FILE) ne ""} {
            set ch [open $::env(TINKER_TRACE_FILE) a]
            fconfigure $ch -encoding utf-8 -buffering line
        }
    }

    proc esc {s} {
        string map [list \\ \\\\ \" \\\" \n \\n \r \\r \t \\t] $s
    }

    proc compact {s {maxlen 72}} {
        set c [regsub -all {\s+} [string trim $s] " "]
        if {[string length $c] > $maxlen} {
            return "[string range $c 0 [expr {$maxlen - 4}]]..."
        }
        return $c
    }

    proc flush_loop {} {
        variable ch
        variable count
        variable max_events
        variable loop_key
        variable loop_count
        if {$loop_key eq "" || $loop_count <= 0} return
        set k $loop_key
        set n $loop_count
        set loop_key ""
        set loop_count 0
        if {$ch eq "" || $count >= $max_events} return
        incr count
        puts $ch "{\"ev\":\"loop\",\"msg\":\"[esc $k]\",\"count\":$n}"
    }

    proc emit {ev msg} {
        variable ch
        variable count
        variable max_events
        if {$ch eq ""} return
        flush_loop
        if {$count >= $max_events} return
        incr count
        puts $ch "{\"ev\":\"[esc $ev]\",\"msg\":\"[esc [compact $msg 88]]\"}"
    }

    proc on_exec {owner cmd args} {
        variable active
        variable count
        variable max_events
        variable loop_key
        variable loop_count
        variable last_state
        variable owner_stack
        if {$active || $count >= $max_events} return
        set active 1
        catch {
            set op [lindex $args end]
            set cns ""
            catch { set cns [uplevel 1 {namespace current}] }
            if {[string match "::host*" $cns] || [string match "::__tinker_*" $cns] || [string match "::tcl*" $cns] || [string match "::oo*" $cns]} {
                set active 0
                return
            }
            if {$op eq "enter"} {
                lappend owner_stack $owner
                set head [lindex $cmd 0]
                set rest [lrange $cmd 1 end]
                if {[llength $rest] > 0} {
                    emit enter "[compact $head 40]([compact $rest 44])"
                } else {
                    emit enter "[compact $head 48]()"
                }
            } elseif {$op eq "leave"} {
                if {[llength $owner_stack] > 0} {
                    set owner_stack [lrange $owner_stack 0 end-1]
                }
                set code [lindex $args 0]
                set res [lindex $args 1]
                set head [lindex $cmd 0]
                if {$code == 1} {
                    emit catch "error [compact $head 32]: [compact $res 48]"
                } else {
                    emit ret "[compact $head 36] -> [compact $res 44]"
                }
            } elseif {$op eq "enterstep"} {
                if {[llength $owner_stack] > 0 && $owner ne [lindex $owner_stack end]} {
                    set active 0
                    return
                }
                set kw [lindex $cmd 0]
                if {$kw in {while for foreach}} {
                    set lk "$kw [compact [lindex $cmd 1] 48]"
                    if {$loop_key eq $lk} {
                        incr loop_count
                    } else {
                        flush_loop
                        set loop_key $lk
                        set loop_count 1
                    }
                } elseif {$kw in {if switch}} {
                    emit branch "$kw [compact [lindex $cmd 1] 64]"
                } elseif {$kw eq "try"} {
                    emit try "try"
                } elseif {$kw eq "coroutine"} {
                    emit state "coroutine [compact [lindex $cmd 1] 40]"
                }
            } elseif {$op eq "leavestep"} {
                if {[llength $owner_stack] > 0 && $owner ne [lindex $owner_stack end]} {
                    set active 0
                    return
                }
                set code [lindex $args 0]
                set res [lindex $args 1]
                set kw [lindex $cmd 0]
                if {$kw eq "set" && [llength $cmd] >= 3} {
                    set st "[compact [lindex $cmd 1] 28]=[compact $res 44]"
                    if {$st ne $last_state} {
                        set last_state $st
                        emit state $st
                    }
                } elseif {$kw in {incr lappend} && [llength $cmd] >= 2} {
                    set st "$kw [compact [lindex $cmd 1] 24]=[compact $res 40]"
                    if {$st ne $last_state} {
                        set last_state $st
                        emit state $st
                    }
                } elseif {$kw eq "dict" && [llength $cmd] >= 3 && [lindex $cmd 1] in {set incr append lappend unset}} {
                    set st "dict [lindex $cmd 1] [compact [lindex $cmd 2] 24]"
                    if {$st ne $last_state} {
                        set last_state $st
                        emit state $st
                    }
                } elseif {$kw eq "catch" && $code == 0 && $res ne "0"} {
                    emit catch "catch code=$res"
                } elseif {$kw in {regexp regsub} && $code == 0 && $res ne "0"} {
                    emit regex "$kw match=$res"
                } elseif {$kw eq "yield" && $code == 0} {
                    emit state "yield -> [compact $res 48]"
                }
            }
        }
        set active 0
    }

    proc on_top_step {cmd args} {
        variable active
        variable count
        variable max_events
        variable loop_key
        variable loop_count
        if {$active || $count >= $max_events} return
        if {[info level] != 1} return
        set active 1
        catch {
            set op [lindex $args end]
            set kw [lindex $cmd 0]
            if {$op eq "enter"} {
                if {$kw in {while for foreach}} {
                    set lk "$kw [compact [lindex $cmd 1] 48]"
                    if {$loop_key eq $lk} {
                        incr loop_count
                    } else {
                        flush_loop
                        set loop_key $lk
                        set loop_count 1
                    }
                } elseif {$kw in {if switch}} {
                    emit branch "$kw [compact [lindex $cmd 1] 64]"
                } elseif {$kw eq "try"} {
                    emit try "try"
                }
            } elseif {$op eq "leave"} {
                set code [lindex $args 0]
                set res [lindex $args 1]
                if {$kw eq "catch" && $code == 0 && $res ne "0"} {
                    emit catch "catch code=$res"
                } elseif {$kw in {regexp regsub} && $code == 0 && $res ne "0"} {
                    emit regex "$kw match=$res"
                }
            }
        }
        set active 0
    }

    proc _attach_proc {fqn} {
        if {[string match "::__tinker_tcl_tr::*" $fqn] || [string match "::host::*" $fqn]} return
        if {[string match "::tcl::*" $fqn] || [string match "::oo::*" $fqn]} return
        set existing [trace info execution $fqn]
        foreach t $existing {
            if {[lindex [lindex $t 1] 0] eq "::__tinker_tcl_tr::on_exec"} return
        }
        trace add execution $fqn {enter leave enterstep leavestep} [list ::__tinker_tcl_tr::on_exec $fqn]
    }

    proc on_proc_def {cmd code result op} {
        variable active
        if {$active || $code != 0} return
        set active 1
        catch {
            set pname [lindex $cmd 1]
            set ns [uplevel 1 {namespace current}]
            if {[string match "::*" $pname]} {
                set fqn $pname
            } elseif {$ns eq "::"} {
                set fqn "::$pname"
            } else {
                set fqn "${ns}::$pname"
            }
            _attach_proc $fqn
        }
        set active 0
    }

    proc on_exit {cmd op} {
        variable active
        if {$active} return
        set active 1
        catch {
            if {[llength $cmd] >= 2} {
                emit rc "exit [lindex $cmd 1]"
            }
            close_trace
        }
        set active 0
    }

    proc close_trace {} {
        variable ch
        if {$ch ne ""} {
            catch { flush_loop }
            catch { close $ch }
            set ch ""
        }
    }

    proc enable {{trace_top 0}} {
        init
        trace add execution ::proc leave ::__tinker_tcl_tr::on_proc_def
        trace add execution ::exit enter ::__tinker_tcl_tr::on_exit
        if {$trace_top} {
            foreach c {::if ::switch ::while ::for ::foreach ::try} {
                trace add execution $c enter ::__tinker_tcl_tr::on_top_step
            }
            foreach c {::catch ::regexp ::regsub} {
                trace add execution $c leave ::__tinker_tcl_tr::on_top_step
            }
        }
    }
}
""".strip() + "\n"


# ---------------------------------------------------------------------------
# AWK (mawk 1.3.4 / POSIX) Source-Level Semantic Execution Tracer
# ---------------------------------------------------------------------------

AWK_TRACE_LIB = r"""
function __tinker_tr_esc(s,    r) {
    r = s
    gsub(/\\/, "\\\\", r)
    gsub(/"/, "\\\"", r)
    gsub(/\n/, "\\n", r)
    gsub(/\r/, "\\r", r)
    gsub(/\t/, "\\t", r)
    return r
}
function __tinker_tr_compact(s, maxlen,    r) {
    r = s
    gsub(/[ \t\r\n]+/, " ", r)
    sub(/^ /, "", r)
    sub(/ $/, "", r)
    if (length(r) > maxlen) {
        r = substr(r, 1, maxlen - 3) "..."
    }
    return r
}
function __tinker_tr_flush(    ln) {
    if (__tinker_tr_rk == "" || __tinker_tr_rn <= 0) return
    if (__tinker_tr_file != "" && __tinker_tr_cnt < 220) {
        __tinker_tr_cnt++
        ln = sprintf("{\"ev\":\"loop\",\"msg\":\"%s\",\"count\":%d}\n", __tinker_tr_esc(__tinker_tr_rk), __tinker_tr_rn)
        printf "%s", ln >> __tinker_tr_file
    }
    __tinker_tr_rk = ""
    __tinker_tr_rn = 0
}
function __tinker_tr_emit(ev, msg,    ln, c) {
    if (__tinker_tr_file == "") return
    __tinker_tr_flush()
    if (__tinker_tr_cnt >= 220) return
    __tinker_tr_cnt++
    c = __tinker_tr_compact(msg, 88)
    ln = sprintf("{\"ev\":\"%s\",\"msg\":\"%s\"}\n", __tinker_tr_esc(ev), __tinker_tr_esc(c))
    printf "%s", ln >> __tinker_tr_file
}
function __tinker_tr_rule(label, nr, fnr, rec,    rk, detail) {
    if (__tinker_tr_file == "" || __tinker_tr_cnt >= 220) return
    rk = sprintf("rule %s", label)
    if (__tinker_tr_rk == rk) {
        __tinker_tr_rn++
        return
    }
    __tinker_tr_flush()
    __tinker_tr_rhits[label]++
    if (__tinker_tr_rhits[label] <= 3) {
        detail = sprintf("rule %s NR=%d FNR=%d %s", label, nr, fnr, __tinker_tr_compact(rec, 36))
        __tinker_tr_emit("branch", detail)
    } else {
        __tinker_tr_rk = rk
        __tinker_tr_rn = 1
    }
}
function __tinker_tr_ret(fn, val) {
    __tinker_tr_emit("ret", sprintf("%s -> %s", fn, __tinker_tr_compact(val, 48)))
    return val
}
""".strip() + "\n"

AWK_TRACE_END = "END { __tinker_tr_flush() }\n"

_AWK_REGEX_PRECEDING_KW = frozenset({
    "return", "print", "printf", "if", "while", "for", "else", "do", "in", "delete", "getline",
})


def _awk_escape_dq(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )


def _awk_compact(text: str, maxlen: int = 44) -> str:
    c = re.sub(r"\s+", " ", text).strip()
    if len(c) > maxlen:
        return c[: maxlen - 3] + "..."
    return c


def instrument_awk_source(source: str) -> str:
    """Instrument POSIX/mawk AWK source with succinct semantic execution trace calls.

    Preserves 100% of original semantics, stdout, stderr, exitCode, NR/FNR, and RSTART/RLENGTH:
    - BEGIN / END block entry
    - Top-level pattern-action rule matches (with NR, FNR, $0 and loop collapsing)
    - User-defined function entries and single-line scalar return values
    - Braced `if (...) {` / `else if (...) {` / `else {` branch entries
    """
    n = len(source)
    insertions: list[tuple[int, str]] = []
    replacements: list[tuple[int, int, str]] = []

    i = 0
    line = 1
    brace_depth = 0
    paren_depth = 0
    bracket_depth = 0

    # Track whether the previous token allows '/' to begin a regex literal
    can_start_regex = True
    # Accumulate top-level header tokens (between top-level blocks)
    top_buf: list[str] = []
    top_start_line = 1
    current_func: str | None = None
    func_brace_depth: int | None = None

    # Track recent keyword inside blocks for braced if/else instrumentation
    pending_branch: tuple[str, int, int] | None = None  # (kind, cond_start, line)
    pending_branch_paren_start: int | None = None
    pending_branch_cond: str = ""
    awaiting_branch_brace: tuple[str, int] | None = None  # (label, line)

    while i < n:
        ch = source[i]

        # Line comment
        if ch == "#":
            j = source.find("\n", i)
            if j < 0:
                i = n
            else:
                i = j
            continue

        # Double-quoted string
        if ch == '"':
            j = i + 1
            while j < n:
                if source[j] == "\\" and j + 1 < n:
                    if source[j + 1] == "\n":
                        line += 1
                    j += 2
                    continue
                if source[j] == "\n":
                    line += 1
                if source[j] == '"':
                    j += 1
                    break
                j += 1
            tok = source[i:j]
            if brace_depth == 0:
                top_buf.append(tok)
            can_start_regex = False
            i = j
            continue

        # Regex literal vs division operator
        if ch == "/" and can_start_regex:
            j = i + 1
            in_class = False
            while j < n:
                c = source[j]
                if c == "\\" and j + 1 < n:
                    j += 2
                    continue
                if c == "[":
                    in_class = True
                elif c == "]" and in_class:
                    in_class = False
                elif c == "/" and not in_class:
                    j += 1
                    break
                elif c == "\n":
                    line += 1
                    break
                j += 1
            tok = source[i:j]
            if brace_depth == 0:
                top_buf.append(tok)
            can_start_regex = False
            i = j
            continue

        # Whitespace
        if ch in " \t\r\n":
            if ch == "\n":
                line += 1
                if brace_depth == 0 and paren_depth == 0 and bracket_depth == 0:
                    # Check if previous non-space ended a line continuation or pattern operator
                    joined = "".join(top_buf).strip()
                    if joined and not joined.endswith(("\\", ",", "&&", "||", "?", ":", "~", "!~", "(")):
                        # Bare pattern-only rule or empty; reset only if not a function header
                        if not re.match(r"^function\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s*$", joined):
                            if not joined in ("BEGIN", "END"):
                                top_buf.clear()
                                top_start_line = line
                can_start_regex = True
            else:
                if brace_depth == 0 and top_buf:
                    top_buf.append(" ")
            i += 1
            continue

        # Backslash line continuation
        if ch == "\\" and i + 1 < n and source[i + 1] == "\n":
            line += 1
            i += 2
            continue

        # Opening brace
        if ch == "{":
            if brace_depth == 0:
                header = _awk_compact("".join(top_buf), 64)
                top_buf.clear()
                m_fn = re.match(r"^function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", header)
                if m_fn:
                    fn_name = m_fn.group(1)
                    current_func = fn_name
                    func_brace_depth = 1
                    insertions.append((i + 1, f' __tinker_tr_emit("enter", "{_awk_escape_dq(fn_name)}"); '))
                elif header == "BEGIN":
                    insertions.append((i + 1, ' __tinker_tr_emit("enter", "BEGIN"); '))
                elif header == "END":
                    insertions.append((i + 1, ' __tinker_tr_flush(); __tinker_tr_emit("enter", sprintf("END NR=%d", NR)); '))
                else:
                    label = _awk_compact(header, 40) if header else f"L{top_start_line}"
                    insertions.append((i + 1, f' __tinker_tr_rule("{_awk_escape_dq(label)}", NR, FNR, $0); '))
            else:
                if awaiting_branch_brace is not None:
                    b_label, b_line = awaiting_branch_brace
                    awaiting_branch_brace = None
                    insertions.append(
                        (i + 1, f' __tinker_tr_emit("branch", "{_awk_escape_dq(f"L{b_line}: {b_label}")}"); ')
                    )
            brace_depth += 1
            can_start_regex = True
            i += 1
            continue

        if ch == "}":
            brace_depth = max(0, brace_depth - 1)
            if func_brace_depth is not None and brace_depth < func_brace_depth:
                current_func = None
                func_brace_depth = None
            awaiting_branch_brace = None
            can_start_regex = True
            if brace_depth == 0:
                top_buf.clear()
                top_start_line = line
            i += 1
            continue

        if ch == "(":
            if pending_branch is not None and pending_branch_paren_start is None:
                pending_branch_paren_start = i + 1
            paren_depth += 1
            if brace_depth == 0:
                top_buf.append(ch)
            can_start_regex = True
            i += 1
            continue

        if ch == ")":
            paren_depth = max(0, paren_depth - 1)
            if pending_branch is not None and pending_branch_paren_start is not None and paren_depth == pending_branch[1]:
                b_kind, _, b_line = pending_branch
                cond_txt = _awk_compact(source[pending_branch_paren_start:i], 42)
                pending_branch = None
                pending_branch_paren_start = None
                awaiting_branch_brace = (f"{b_kind} ({cond_txt})", b_line)
            if brace_depth == 0:
                top_buf.append(ch)
            can_start_regex = False
            i += 1
            continue

        if ch == "[":
            bracket_depth += 1
            if brace_depth == 0:
                top_buf.append(ch)
            can_start_regex = True
            i += 1
            continue

        if ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
            if brace_depth == 0:
                top_buf.append(ch)
            can_start_regex = False
            i += 1
            continue

        # Identifiers / keywords
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (source[j].isalnum() or source[j] == "_"):
                j += 1
            word = source[i:j]
            if brace_depth == 0:
                if not top_buf:
                    top_start_line = line
                top_buf.append(word)
            else:
                if word == "if":
                    pending_branch = ("if", paren_depth, line)
                    pending_branch_paren_start = None
                    awaiting_branch_brace = None
                elif word == "else":
                    # Peek ahead for `else if` vs `else {`
                    k = j
                    while k < n and source[k] in " \t\r\n":
                        k += 1
                    if source[k : k + 2] == "if" and (k + 2 >= n or not (source[k + 2].isalnum() or source[k + 2] == "_")):
                        awaiting_branch_brace = None
                    elif k < n and source[k] == "{":
                        awaiting_branch_brace = ("else", line)
                    else:
                        awaiting_branch_brace = None
                elif word == "return" and current_func is not None:
                    # Safely instrument clean single-line `return <expr>` inside user functions
                    k = j
                    while k < n and source[k] in " \t":
                        k += 1
                    line_end = source.find("\n", k)
                    if line_end < 0:
                        line_end = n
                    # Find end of expression on this line (stop at top-level ';', '}', or '#')
                    expr_end = k
                    ep = 0
                    eb = 0
                    in_s = False
                    while expr_end < line_end:
                        ec = source[expr_end]
                        if in_s:
                            if ec == "\\" and expr_end + 1 < line_end:
                                expr_end += 2
                                continue
                            if ec == '"':
                                in_s = False
                            expr_end += 1
                            continue
                        if ec == '"':
                            in_s = True
                        elif ec == "#":
                            break
                        elif ec == "(":
                            ep += 1
                        elif ec == ")":
                            if ep == 0:
                                break
                            ep -= 1
                        elif ec == "[":
                            eb += 1
                        elif ec == "]":
                            if eb == 0:
                                break
                            eb -= 1
                        elif ep == 0 and eb == 0 and ec in ";}":
                            break
                        expr_end += 1
                    expr_raw = source[k:expr_end].strip()
                    if (
                        expr_raw
                        and not in_s
                        and ep == 0
                        and eb == 0
                        and "{" not in expr_raw
                        and not expr_raw.endswith(("+", "-", "*", "/", "%", "^", "&&", "||", "?", ":", ",", "\\", "="))
                    ):
                        prefix = " " if k == j else ""
                        replacements.append((
                            k,
                            expr_end,
                            f'{prefix}__tinker_tr_ret("{_awk_escape_dq(current_func)}", ({expr_raw}))',
                        ))
                        i = expr_end
                        can_start_regex = False
                        continue
                else:
                    if awaiting_branch_brace is not None:
                        awaiting_branch_brace = None
            can_start_regex = word in _AWK_REGEX_PRECEDING_KW
            i = j
            continue

        # Numbers
        if ch.isdigit():
            j = i + 1
            while j < n and (source[j].isalnum() or source[j] == "."):
                j += 1
            if brace_depth == 0:
                if not top_buf:
                    top_start_line = line
                top_buf.append(source[i:j])
            awaiting_branch_brace = None
            can_start_regex = False
            i = j
            continue

        # Operators & punctuation
        if brace_depth == 0:
            if ch == ";" and paren_depth == 0 and bracket_depth == 0:
                top_buf.clear()
                top_start_line = line
            else:
                if not top_buf:
                    top_start_line = line
                top_buf.append(ch)
        else:
            awaiting_branch_brace = None

        if ch in ";,?!~:=+-*%^&|<>":
            can_start_regex = True
        elif ch == "$":
            can_start_regex = False
        i += 1

    # Apply replacements and insertions in reverse offset order
    edits: list[tuple[int, int, str]] = list(replacements)
    for pos, text in insertions:
        edits.append((pos, pos, text))
    edits.sort(key=lambda e: (e[0], e[1]), reverse=True)

    out = source
    for start, end, text in edits:
        out = out[:start] + text + out[end:]
    return out


# ---------------------------------------------------------------------------
# Lua 5.4 Built-in Semantic Execution Tracer (`debug.sethook`)
# ---------------------------------------------------------------------------

LUA_TRACE_MODULE = r"""
local M = {}

local _fh = nil
local _enabled = false
local _in_hook = false
local _events = 0
local _max_events = 220
local _last_src = nil
local _last_line = nil
local _loop_key = nil
local _loop_src = nil
local _loop_line = nil
local _loop_count = 0
local _orig_co_create = coroutine.create
local _orig_co_wrap = coroutine.wrap
local _hook_fn = nil

local function _jstr(s)
  s = tostring(s or "")
  s = s:gsub("\\", "\\\\")
       :gsub('"', '\\"')
       :gsub("\n", "\\n")
       :gsub("\r", "\\r")
       :gsub("\t", "\\t")
       :gsub("[%z\1-\31]", function(c)
         return string.format("\\u%04x", string.byte(c))
       end)
  return '"' .. s .. '"'
end

local function _emit(ev, msg, extra_count)
  if not _fh or _events >= _max_events then return end
  _events = _events + 1
  if extra_count ~= nil then
    _fh:write('{"ev":' .. _jstr(ev) .. ',"msg":' .. _jstr(msg) .. ',"count":' .. tostring(extra_count) .. '}\n')
  else
    _fh:write('{"ev":' .. _jstr(ev) .. ',"msg":' .. _jstr(msg) .. '}\n')
  end
  _fh:flush()
end

local function _flush_loop()
  if _loop_count > 0 and _loop_src and _loop_line then
    _emit("loop", _loop_src .. ":L" .. tostring(_loop_line), _loop_count)
  end
  _loop_key = nil
  _loop_src = nil
  _loop_line = nil
  _loop_count = 0
end

local function _is_internal(src)
  if not src then return true end
  if src == "=[C]" or src:sub(1, 2) == "=[" then return true end
  if src:find("__tinker_lua_", 1, true) then return true end
  return false
end

local function _short_src(src)
  if src:sub(1, 1) == "@" then
    src = src:sub(2)
  end
  if src:sub(1, 2) == "./" then
    src = src:sub(3)
  end
  local last_slash = src:match("^.*()/")
  if last_slash and src:find("/work_", 1, true) then
    local _, work_end = src:find("/work_%d+/")
    if work_end then
      src = src:sub(work_end + 1)
    end
  end
  return src
end

local function _fmt_val(v)
  local t = type(v)
  if t == "nil" then return "nil" end
  if t == "boolean" then return v and "true" or "false" end
  if t == "number" then return tostring(v) end
  if t == "string" then
    if #v > 24 then
      return '"' .. v:sub(1, 21) .. '..."'
    end
    return '"' .. v:gsub("\n", "\\n") .. '"'
  end
  if t == "table" then
    return "tbl#" .. tostring(#v)
  end
  return t
end

_hook_fn = function(ev, line)
  if not _enabled or _in_hook or _events >= _max_events then return end
  _in_hook = true
  pcall(function()
    local info = debug.getinfo(4, "nSl")
    if not info or _is_internal(info.source) then
      return
    end
    local src = _short_src(info.source)
    if ev == "call" or ev == "tail call" then
      _flush_loop()
      local fname = info.name
      if not fname or fname == "" then
        fname = src .. ":L" .. tostring(info.linedefined or 0)
      end
      local parts = {}
      for i = 1, 3 do
        local lname, lval = debug.getlocal(4, i)
        if not lname then break end
        if lname:sub(1, 1) ~= "(" then
          parts[#parts + 1] = lname .. "=" .. _fmt_val(lval)
        end
      end
      _emit("enter", fname .. "(" .. table.concat(parts, ", ") .. ")")
      _last_src = src
      _last_line = info.currentline or info.linedefined
    elseif ev == "return" then
      _flush_loop()
      local fname = info.name
      if not fname or fname == "" then
        fname = src .. ":L" .. tostring(info.linedefined or 0)
      end
      _emit("ret", fname)
      _last_src = src
      _last_line = info.currentline or info.linedefined
    elseif ev == "line" and line then
      if _last_src == src and _last_line ~= nil then
        if line <= _last_line then
          local k = src .. ":" .. tostring(line)
          if _loop_key == k then
            _loop_count = _loop_count + 1
          else
            _flush_loop()
            _loop_key = k
            _loop_src = src
            _loop_line = line
            _loop_count = 1
          end
        elseif line > _last_line + 1 then
          if _loop_key == nil then
            _emit("branch", src .. ":L" .. tostring(line))
          end
        end
      end
      _last_src = src
      _last_line = line
    end
  end)
  _in_hook = false
end

function M.enable()
  local path = os.getenv("TINKER_TRACE_FILE")
  if not path or path == "" then return end
  if not _fh then
    _fh = io.open(path, "a")
    if _fh then
      _fh:setvbuf("line")
    end
  end
  _enabled = true
  coroutine.create = function(f)
    local co = _orig_co_create(f)
    if _enabled then
      debug.sethook(co, _hook_fn, "lcr")
    end
    return co
  end
  coroutine.wrap = function(f)
    local co = _orig_co_create(f)
    if _enabled then
      debug.sethook(co, _hook_fn, "lcr")
    end
    return function(...)
      local res = { coroutine.resume(co, ...) }
      if not res[1] then
        error(res[2], 2)
      end
      return table.unpack(res, 2)
    end
  end
  debug.sethook(_hook_fn, "lcr")
end

function M.pause()
  local prev = _enabled
  if _enabled then
    _flush_loop()
    if _fh then _fh:flush() end
    _enabled = false
  end
  return prev
end

function M.resume(prev)
  if prev then
    _enabled = true
  end
end

function M.flush()
  _flush_loop()
  if _fh then _fh:flush() end
end

function M.close()
  _enabled = false
  debug.sethook()
  coroutine.create = _orig_co_create
  coroutine.wrap = _orig_co_wrap
  _flush_loop()
  if _fh then
    _fh:flush()
    _fh:close()
    _fh = nil
  end
end

return M
""".strip() + "\n"


# ---------------------------------------------------------------------------
# jq 1.8.1 Pipeline-Stage & Function Semantic Tracer
# ---------------------------------------------------------------------------

JQ_TRACE_SENTINEL = "\x01__TINKER_JQ_TR__"

JQ_TRACE_HEADER = (
    'def __tinker_pv: '
    'if type == "array" then "arr[" + (length|tostring) + "]" '
    'elif type == "object" then "obj{" + (keys|length|tostring) + "}" '
    'else (tojson | if length > 32 then .[0:29] + "..." else . end) end; '
    'def __tinker_tr($ev; $msg): '
    '(("\\u0001__TINKER_JQ_TR__" + ({ev:$ev, msg:$msg} | tojson) + "\\n" | stderr | empty), .);\n'
)


def _jq_escape_dq(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", " ")
        .replace("\r", " ")
        .replace("\t", " ")
    )


def _jq_skip_string(src: str, pos: int) -> int:
    """Skip a jq double-quoted string starting at `pos` (including `\\(...)` interpolations)."""
    n = len(src)
    i = pos + 1
    while i < n:
        ch = src[i]
        if ch == "\\" and i + 1 < n:
            if src[i + 1] == "(":
                i += 2
                depth = 1
                while i < n and depth > 0:
                    c = src[i]
                    if c == '"':
                        i = _jq_skip_string(src, i)
                        continue
                    if c == "#":
                        while i < n and src[i] != "\n":
                            i += 1
                        continue
                    if c == "(":
                        depth += 1
                    elif c == ")":
                        depth -= 1
                    i += 1
                continue
            i += 2
            continue
        if ch == '"':
            return i + 1
        i += 1
    return n


def _jq_scan_past_headers(src: str) -> int:
    """Return index immediately after leading comments and `module`/`import`/`include` directives."""
    n = len(src)
    i = 0
    while i < n:
        # Skip whitespace and comments
        while i < n:
            if src[i].isspace():
                i += 1
            elif src[i] == "#":
                while i < n and src[i] != "\n":
                    i += 1
            else:
                break
        if i >= n:
            break
        m = re.match(r"(?:module|import|include)\b", src[i:])
        if not m:
            break
        # Advance to the terminating `;` at depth 0
        j = i + m.end()
        brace = 0
        bracket = 0
        paren = 0
        while j < n:
            ch = src[j]
            if ch == '"':
                j = _jq_skip_string(src, j)
                continue
            if ch == "#":
                while j < n and src[j] != "\n":
                    j += 1
                continue
            if ch == "{":
                brace += 1
            elif ch == "}":
                brace = max(0, brace - 1)
            elif ch == "[":
                bracket += 1
            elif ch == "]":
                bracket = max(0, bracket - 1)
            elif ch == "(":
                paren += 1
            elif ch == ")":
                paren = max(0, paren - 1)
            elif ch == ";" and brace == 0 and bracket == 0 and paren == 0:
                j += 1
                break
            j += 1
        i = j
    return i


def _jq_find_path_used_defs(src: str) -> set[str]:
    """Identify helper def names used inside `del(...)`, `path(...)`, or LHS of update ops."""
    unsafe: set[str] = set()
    for m in re.finditer(r"\b(?:del|path|paths|getpath|setpath)\s*\(([^)]*)\)", src):
        for ident in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", m.group(1)):
            unsafe.add(ident)
    for m in re.finditer(r"([^\n;|,]+?)\s*(?:\|=|\+=|-=|\*=|/=|%=|//=|(?<![=!<>])=(?!=))", src):
        for ident in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", m.group(1)):
            unsafe.add(ident)
    return unsafe


def instrument_jq_source(source: str, *, is_library: bool = False) -> str:
    """Instrument jq source with deterministic pipeline-stage and def-entry trace markers.

    Emits sentinel-prefixed JSONL lines to `stderr` via `(... | stderr | empty)` so
    stdout, real stderr, and exit codes remain 100% identical to untraced `jq`.
    """
    header_end = _jq_scan_past_headers(source)
    header_part = source[:header_end]
    body_part = source[header_end:]
    if not body_part.strip():
        return source

    unsafe_defs = _jq_find_path_used_defs(source)

    # Scan top-level `def name(...): body;` blocks in body_part
    n = len(body_part)
    i = 0
    out_chunks: list[str] = []
    last_emit = 0

    def _skip_ws_comments(pos: int) -> int:
        while pos < n:
            if body_part[pos].isspace():
                pos += 1
            elif body_part[pos] == "#":
                while pos < n and body_part[pos] != "\n":
                    pos += 1
            else:
                break
        return pos

    # Parse sequence of leading top-level `def ...;` declarations
    while True:
        j = _skip_ws_comments(i)
        m_def = re.match(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*", body_part[j:])
        if not m_def:
            i = j
            break
        def_name = m_def.group(1)
        k = j + m_def.end()
        # Optional parameter list (...)
        if k < n and body_part[k] == "(":
            pdepth = 1
            k += 1
            while k < n and pdepth > 0:
                if body_part[k] == "(":
                    pdepth += 1
                elif body_part[k] == ")":
                    pdepth -= 1
                k += 1
        k = _skip_ws_comments(k)
        if k >= n or body_part[k] != ":":
            i = j
            break
        colon_pos = k
        k += 1
        # Find matching terminating `;` of this def at depth 0
        paren = 0
        bracket = 0
        brace = 0
        nested_defs = 0
        end_semi = -1
        while k < n:
            ch = body_part[k]
            if ch == '"':
                k = _jq_skip_string(body_part, k)
                continue
            if ch == "#":
                while k < n and body_part[k] != "\n":
                    k += 1
                continue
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
            elif paren == 0 and bracket == 0 and brace == 0:
                if (
                    body_part[k : k + 3] == "def"
                    and (k == 0 or not (body_part[k - 1].isalnum() or body_part[k - 1] == "_"))
                    and (k + 3 >= n or not (body_part[k + 3].isalnum() or body_part[k + 3] == "_"))
                ):
                    nested_defs += 1
                    k += 3
                    continue
                if ch == ";":
                    if nested_defs > 0:
                        nested_defs -= 1
                    else:
                        end_semi = k
                        break
            k += 1
        if end_semi < 0:
            i = j
            break
        def_body = body_part[colon_pos + 1 : end_semi]
        out_chunks.append(body_part[last_emit : colon_pos + 1])
        if def_name not in unsafe_defs and not def_name.startswith("__tinker_"):
            esc_name = _jq_escape_dq(def_name)
            out_chunks.append(
                f' __tinker_tr("enter"; "{esc_name} " + __tinker_pv) | ({def_body})'
            )
        else:
            out_chunks.append(def_body)
        out_chunks.append(";")
        last_emit = end_semi + 1
        i = end_semi + 1

    trailing = body_part[last_emit:]
    if is_library or not trailing.strip():
        out_chunks.append(trailing)
    else:
        # Find top-level pipe positions in `trailing` (at depth 0, not `|=`, not `||`, not inside comma-separated args)
        tn = len(trailing)
        paren = 0
        bracket = 0
        brace = 0
        try_depth = 0
        if_depth = 0
        pipe_positions: list[tuple[int, int]] = []
        t_line = 1 + source[: header_end + last_emit].count("\n")
        ti = 0
        while ti < tn:
            ch = trailing[ti]
            if ch == "\n":
                t_line += 1
                ti += 1
                continue
            if ch == '"':
                end_s = _jq_skip_string(trailing, ti)
                t_line += trailing[ti:end_s].count("\n")
                ti = end_s
                continue
            if ch == "#":
                while ti < tn and trailing[ti] != "\n":
                    ti += 1
                continue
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
            elif paren == 0 and bracket == 0 and brace == 0:
                # Track `if ... end` so we don't split inside `if ... then ... else ... end`
                if ch.isalpha() or ch == "_":
                    wj = ti + 1
                    while wj < tn and (trailing[wj].isalnum() or trailing[wj] == "_"):
                        wj += 1
                    word = trailing[ti:wj]
                    if word == "if":
                        if_depth += 1
                    elif word == "end":
                        if_depth = max(0, if_depth - 1)
                    elif word == "try":
                        try_depth += 1
                    elif word == "catch":
                        try_depth = max(0, try_depth - 1)
                    ti = wj
                    continue
                if ch == "|" and if_depth == 0 and try_depth == 0:
                    nxt = trailing[ti + 1] if ti + 1 < tn else ""
                    prv = trailing[ti - 1] if ti > 0 else ""
                    if nxt not in ("=", "|") and prv != "|":
                        pipe_positions.append((ti, t_line))
            ti += 1

        if pipe_positions:
            rebuilt: list[str] = []
            prev = 0
            for idx_p, (ppos, pline) in enumerate(pipe_positions, 1):
                rebuilt.append(trailing[prev:ppos])
                rebuilt.append(f' | __tinker_tr("stage"; "L{pline}#" + "{idx_p} " + __tinker_pv) |')
                prev = ppos + 1
            rebuilt.append(trailing[prev:])
            inst_trailing = "".join(rebuilt)
        else:
            inst_trailing = trailing

        out_chunks.append(
            f'\n(__tinker_tr("stage"; "in " + __tinker_pv) | ({inst_trailing}\n) | __tinker_tr("ret"; __tinker_pv))\n'
        )

    prefix = header_part + ("\n" if header_part and not header_part.endswith("\n") else "")
    return prefix + JQ_TRACE_HEADER + "".join(out_chunks)


def extract_jq_trace_and_stderr(raw_stderr: str) -> tuple[str, str]:
    """Split sentinel-prefixed jq trace lines from real stderr bytes cleanly."""
    if not raw_stderr:
        return "", ""
    trace_lines: list[str] = []
    clean_stderr_parts: list[str] = []
    pos = 0
    n = len(raw_stderr)
    while pos < n:
        nl = raw_stderr.find("\n", pos)
        if nl < 0:
            chunk = raw_stderr[pos:]
            pos = n
        else:
            chunk = raw_stderr[pos : nl + 1]
            pos = nl + 1
        if chunk.startswith(JQ_TRACE_SENTINEL):
            payload = chunk[len(JQ_TRACE_SENTINEL) :].strip()
            if payload:
                trace_lines.append(payload)
        else:
            clean_stderr_parts.append(chunk)
    return "\n".join(trace_lines) + ("\n" if trace_lines else ""), "".join(clean_stderr_parts)


# ---------------------------------------------------------------------------
# Zig 0.14.0 Semantic Block & Error-Union Tracer (`__TINKER_TRACE_FILE`)
# ---------------------------------------------------------------------------

ZIG_TRACE_HELPER = r"""
const std = @import("std");

const MAX_EVENTS: usize = 2500;
var event_count: usize = 0;
var last_loop_buf: [160]u8 = undefined;
var last_loop_len: usize = 0;
var last_loop_count: usize = 0;

fn getTracePath() ?[]const u8 {
    if (std.posix.getenv("__TINKER_TRACE_FILE")) |p| {
        if (p.len > 0) return p;
    }
    if (std.posix.getenv("TINKER_TRACE_FILE")) |p| {
        if (p.len > 0) return p;
    }
    return null;
}

fn appendEscaped(buf: []u8, pos: *usize, s: []const u8) void {
    for (s) |c| {
        if (pos.* + 2 >= buf.len) break;
        switch (c) {
            '\\' => {
                buf[pos.*] = '\\';
                buf[pos.* + 1] = '\\';
                pos.* += 2;
            },
            '"' => {
                buf[pos.*] = '\\';
                buf[pos.* + 1] = '"';
                pos.* += 2;
            },
            '\n' => {
                buf[pos.*] = '\\';
                buf[pos.* + 1] = 'n';
                pos.* += 2;
            },
            '\r' => {
                buf[pos.*] = '\\';
                buf[pos.* + 1] = 'r';
                pos.* += 2;
            },
            '\t' => {
                buf[pos.*] = '\\';
                buf[pos.* + 1] = 't';
                pos.* += 2;
            },
            else => {
                buf[pos.*] = if (c < 0x20) ' ' else c;
                pos.* += 1;
            },
        }
    }
}

fn writeRawLine(line: []const u8) void {
    const path = getTracePath() orelse return;
    var file = std.fs.cwd().createFile(path, .{ .truncate = false }) catch return;
    defer file.close();
    file.seekFromEnd(0) catch return;
    file.writeAll(line) catch {};
}

fn flushLoop() void {
    if (last_loop_count == 0) return;
    const saved_len = last_loop_len;
    const saved_count = last_loop_count;
    last_loop_len = 0;
    last_loop_count = 0;
    if (event_count >= MAX_EVENTS) return;
    event_count += 1;
    var out: [512]u8 = undefined;
    var pos: usize = 0;
    const prefix = "{\"ev\":\"loop\",\"msg\":\"";
    @memcpy(out[pos .. pos + prefix.len], prefix);
    pos += prefix.len;
    appendEscaped(&out, &pos, last_loop_buf[0..saved_len]);
    const mid = "\",\"count\":";
    if (pos + mid.len + 24 < out.len) {
        @memcpy(out[pos .. pos + mid.len], mid);
        pos += mid.len;
        const num_str = std.fmt.bufPrint(out[pos..], "{d}}}\n", .{saved_count}) catch return;
        pos += num_str.len;
        writeRawLine(out[0..pos]);
    }
}

pub fn flush() void {
    if (@inComptime()) return;
    flushLoop();
}

pub fn ev(kind: []const u8, msg: []const u8) void {
    if (@inComptime()) return;
    flushLoop();
    if (event_count >= MAX_EVENTS) return;
    event_count += 1;
    var out: [640]u8 = undefined;
    var pos: usize = 0;
    const p1 = "{\"ev\":\"";
    @memcpy(out[pos .. pos + p1.len], p1);
    pos += p1.len;
    appendEscaped(&out, &pos, kind);
    const p2 = "\",\"msg\":\"";
    if (pos + p2.len + 8 >= out.len) return;
    @memcpy(out[pos .. pos + p2.len], p2);
    pos += p2.len;
    appendEscaped(&out, &pos, msg);
    const p3 = "\"}\n";
    if (pos + p3.len > out.len) return;
    @memcpy(out[pos .. pos + p3.len], p3);
    pos += p3.len;
    writeRawLine(out[0..pos]);
}

pub fn enter(name: []const u8) void {
    if (@inComptime()) return;
    ev("enter", name);
}

pub fn branch(msg: []const u8) void {
    if (@inComptime()) return;
    ev("branch", msg);
}

pub fn errCatch(msg: []const u8) void {
    if (@inComptime()) return;
    ev("catch", msg);
}

pub fn errDefer(msg: []const u8) void {
    if (@inComptime()) return;
    ev("finally", msg);
}

pub fn loopIter(hdr: []const u8) void {
    if (@inComptime()) return;
    const clen = @min(hdr.len, last_loop_buf.len);
    if (last_loop_count > 0 and last_loop_len == clen and std.mem.eql(u8, last_loop_buf[0..last_loop_len], hdr[0..clen])) {
        last_loop_count += 1;
        return;
    }
    flushLoop();
    @memcpy(last_loop_buf[0..clen], hdr[0..clen]);
    last_loop_len = clen;
    last_loop_count = 1;
}
""".strip() + "\n"

ZIG_TRACE_MODULE = ZIG_TRACE_HELPER

_ZIG_FN_RE = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_ZIG_TYPE_DECL_RE = re.compile(r"\b(?:struct|enum|union|error|opaque)\b")
_ZIG_RET_TYPE_RE = re.compile(r"\)\s*(?:callconv\s*\([^)]*\)\s*)?type\s*$")


def instrument_zig_source(source: str, *, module_prefix: str = "") -> str:
    """Instrument Zig source with deterministic, comptime-safe semantic trace hooks.

    Every trace hook guards on `if (@inComptime()) return;` so comptime evaluation
    remains 100% pure while runtime execution records function entries, branches,
    optionals/error-union catches, errdefers, switch prongs, and collapsed loops
    to `__TINKER_TRACE_FILE` (leaving stdout, stderr, and exitCode 100% pristine).
    """
    tokens = _scan_tokens(source, "zig")
    insertions: list[tuple[int, str]] = []
    prev_delim = -1
    fn_depth_stack: list[int] = []
    comptime_depth_stack: list[int] = []
    brace_depth = 0

    for kind, start, end in tokens:
        if kind == "brace_open":
            hdr = _header_before_brace(source, start, prev_delim)
            trimmed = hdr.strip()
            in_fn = len(fn_depth_stack) > 0
            in_comptime = len(comptime_depth_stack) > 0

            # Skip anonymous struct/tuple literals `.{`, comptime blocks, test blocks
            if trimmed.endswith("."):
                brace_depth += 1
                prev_delim = start
                continue

            if re.search(r"(?:^|\b)comptime\s*$", trimmed):
                brace_depth += 1
                comptime_depth_stack.append(brace_depth)
                prev_delim = start
                continue

            if in_comptime:
                brace_depth += 1
                prev_delim = start
                continue

            # Check for function body `fn name(...) RetType {`
            # (Allow functions inside top-level OR inside structs/unions/enums, so check regardless of in_fn)
            m_fn = _ZIG_FN_RE.search(trimmed)
            if m_fn and not _ZIG_TYPE_DECL_RE.search(trimmed[: m_fn.start()]) and not _ZIG_RET_TYPE_RE.search(trimmed):
                # Also make sure this `{` isn't a struct/type literal after `=`
                tail_after_fn = trimmed[m_fn.start() :]
                if not re.search(r"=\s*[^=]*$", tail_after_fn):
                    fn_name = m_fn.group(1)
                    label = f"{module_prefix}.{fn_name}" if module_prefix else fn_name
                    insertions.append((end, f' __tinker_zig_trace.enter("{_c_escape(label)}");'))
                    brace_depth += 1
                    fn_depth_stack.append(brace_depth)
                    prev_delim = start
                    continue

            if not in_fn:
                brace_depth += 1
                prev_delim = start
                continue

            # Skip type definitions (`struct {`, `enum {`, `union {`, `error {`) and `switch (...) {`
            if re.search(r"(?:^|\b)(?:packed\s+|extern\s+)?(?:struct|enum|union|error|opaque)(?:\s*\([^)]*\))?\s*$", trimmed):
                brace_depth += 1
                prev_delim = start
                continue

            if re.search(r"(?:^|\b)switch\s*\([^)]*\)\s*$", trimmed):
                brace_depth += 1
                prev_delim = start
                continue

            # Inside a runtime function body:
            # 1. Switch prong block: `<pat> => {` or `<pat> => lbl: {`
            m_prong = re.search(r"^(.*?)=>\s*(?:[A-Za-z_][A-Za-z0-9_]*\s*:\s*)?$", trimmed, re.DOTALL)
            if m_prong:
                pat_raw = m_prong.group(1).strip()
                pat_line = pat_raw.split("\n")[-1].strip().lstrip(",").strip()
                if pat_line and not pat_line.endswith(")") and not pat_line.endswith("switch"):
                    pat = _compact_ws(pat_line, 64)
                    insertions.append((end, f' __tinker_zig_trace.branch("switch {_c_escape(pat)}");'))
                brace_depth += 1
                prev_delim = start
                continue

            # 2. `errdefer {` or `errdefer |err| {`
            if re.search(r"(?:^|\b)errdefer(?:\s*\|[^|]+\|)?\s*$", trimmed):
                insertions.append((end, ' __tinker_zig_trace.errDefer("errdefer");'))
                brace_depth += 1
                prev_delim = start
                continue

            # 3. `catch {` or `catch |err| {` or `catch |err| lbl: {`
            m_catch = re.search(r"(?:^|\b)catch(?:\s*\|([^|]+)\|)?\s*(?:[A-Za-z_][A-Za-z0-9_]*\s*:\s*)?$", trimmed)
            if m_catch:
                cap = _compact_ws(m_catch.group(1), 32) if m_catch.group(1) else "err"
                insertions.append((end, f' __tinker_zig_trace.errCatch("catch {_c_escape(cap)}");'))
                brace_depth += 1
                prev_delim = start
                continue

            # 4. `else {` or `else |err| {`
            if re.search(r"(?:^|\b)else(?:\s*\|[^|]+\|)?\s*$", trimmed):
                insertions.append((end, ' __tinker_zig_trace.branch("else");'))
                brace_depth += 1
                prev_delim = start
                continue

            # 5. `if (...) ... {`, `while (...) ... {`, `for (...) |...| {`
            # Strip trailing optional label `lbl:` or payload capture `|...|` and continue expr `: (...)`
            m_ctrl = re.search(
                r"(?:^|[=;({\n,:]|\belse\b)\s*(?:inline\s+)?(if|while|for)\s*\((.+)$",
                trimmed,
                re.DOTALL,
            )
            if m_ctrl:
                kw = m_ctrl.group(1)
                rest = m_ctrl.group(2)
                # Ensure this isn't a struct literal inside a condition like `if (x == Foo{`
                if not re.search(r"[A-Za-z0-9_\]\.]\s*$", rest.rstrip()) or re.search(r"(?:\)|\||\)\s*\|[^|]+\|)\s*$", rest.rstrip()):
                    cond = _compact_ws(rest, 72)
                    if kw == "if":
                        insertions.append((end, f' __tinker_zig_trace.branch("if {_c_escape(cond)} -> true");'))
                    else:
                        insertions.append((end, f' __tinker_zig_trace.loopIter("{kw} {_c_escape(cond)}");'))

            brace_depth += 1
            prev_delim = start
        elif kind == "brace_close":
            if comptime_depth_stack and brace_depth == comptime_depth_stack[-1]:
                comptime_depth_stack.pop()
            if fn_depth_stack and brace_depth == fn_depth_stack[-1]:
                fn_depth_stack.pop()
            brace_depth = max(0, brace_depth - 1)
            prev_delim = start
        elif kind == "semi":
            prev_delim = start

    if not insertions:
        return source
    body = _apply_insertions(source, insertions)
    return 'const __tinker_zig_trace = @import("__tinker_zig_trace");\n' + body


# ---------------------------------------------------------------------------
# Typed Racket / Racket 8.15 Semantic Tracer (`__TINKER_TRACE_FILE`)
# ---------------------------------------------------------------------------

RACKET_TRACE_MODULE = r"""#lang racket/base
(require json)
(provide tinker-enter! tinker-branch! tinker-ev! tinker-loop! tinker-flush!)

(define __ev-count 0)
(define __max-events 2500)
(define __last-loop #f)
(define __last-loop-count 0)

(define (write-raw-ev! obj)
  (define path (or (getenv "__TINKER_TRACE_FILE") (getenv "TINKER_TRACE_FILE")))
  (when (and path (> (string-length path) 0) (< __ev-count __max-events))
    (set! __ev-count (+ __ev-count 1))
    (with-handlers ([exn:fail? (lambda (_) (void))])
      (call-with-output-file path
        (lambda (out)
          (display (jsexpr->string obj) out)
          (newline out))
        #:exists 'append))))

(define (tinker-flush!)
  (when (> __last-loop-count 0)
    (define hdr __last-loop)
    (define cnt __last-loop-count)
    (set! __last-loop #f)
    (set! __last-loop-count 0)
    (write-raw-ev! (hasheq 'ev "loop" 'msg (or hdr "") 'count cnt))))

(define (tinker-ev! kind msg)
  (tinker-flush!)
  (write-raw-ev! (hasheq 'ev kind 'msg msg)))

(define (tinker-enter! name)
  (tinker-ev! "enter" name))

(define (tinker-branch! msg)
  (tinker-ev! "branch" msg))

(define (tinker-loop! hdr)
  (if (and (> __last-loop-count 0) (equal? __last-loop hdr))
      (set! __last-loop-count (+ __last-loop-count 1))
      (begin
        (tinker-flush!)
        (set! __last-loop hdr)
        (set! __last-loop-count 1))))
""".strip() + "\n"


def _racket_escape(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "")
        .replace("\t", " ")
    )


def _scan_racket_forms(source: str) -> list[tuple[str, int, int]]:
    """Tokenize Racket source into open/close parens/brackets and atoms, skipping strings/comments/chars."""
    tokens: list[tuple[str, int, int]] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch in " \t\r\n":
            i += 1
            continue
        # Line comment `;...`
        if ch == ";":
            while i < n and source[i] != "\n":
                i += 1
            continue
        # Block comment `#| ... |#` (nestable)
        if ch == "#" and i + 1 < n and source[i + 1] == "|":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if source[i] == "#" and i + 1 < n and source[i + 1] == "|":
                    depth += 1
                    i += 2
                elif source[i] == "|" and i + 1 < n and source[i + 1] == "#":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            continue
        # Datum comment `#;` — emit marker so parser knows next form is commented
        if ch == "#" and i + 1 < n and source[i + 1] == ";":
            tokens.append(("datum_comment", i, i + 2))
            i += 2
            continue
        # Character literal `#\...`
        if ch == "#" and i + 1 < n and source[i + 1] == "\\":
            start = i
            i += 2
            if i < n:
                if source[i].isalpha():
                    i += 1
                    while i < n and (source[i].isalnum() or source[i] in "-_"):
                        i += 1
                else:
                    i += 1
            tokens.append(("atom", start, i))
            continue
        # String literal `"..."` or byte string `#"..."` or regex `#px"..."` / `#rx"..."`
        if ch == '"' or (
            ch == "#"
            and (
                (i + 1 < n and source[i + 1] == '"')
                or (i + 3 < n and source[i + 1 : i + 3] in ("rx", "px") and source[i + 3] == '"')
            )
        ):
            start = i
            while i < n and source[i] != '"':
                i += 1
            i += 1
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if source[i] == '"':
                    i += 1
                    break
                i += 1
            tokens.append(("string", start, i))
            continue
        if ch in "([{":
            tokens.append(("open", i, i + 1))
            i += 1
            continue
        if ch in ")]}":
            tokens.append(("close", i, i + 1))
            i += 1
            continue
        if ch in "'`,@":
            start = i
            if ch == "," and i + 1 < n and source[i + 1] == "@":
                i += 2
            else:
                i += 1
            tokens.append(("quote", start, i))
            continue
        # Atom / symbol / number / #lang / #:kw
        start = i
        while i < n and source[i] not in " \t\r\n()[]{}\";":
            i += 1
        tokens.append(("atom", start, i))
    return tokens


def _parse_racket_sexps(source: str) -> list[dict[str, Any]]:
    """Parse Racket tokens into a lightweight list/atom AST with exact character offsets."""
    tokens = _scan_racket_forms(source)
    pos = 0
    ntok = len(tokens)

    def parse_one() -> dict[str, Any] | None:
        nonlocal pos
        while pos < ntok and tokens[pos][0] == "datum_comment":
            pos += 1
            parse_one()
        if pos >= ntok:
            return None
        kind, s, e = tokens[pos]
        if kind == "close":
            return None
        if kind == "quote":
            pos += 1
            inner = parse_one()
            end = inner["end"] if inner else e
            return {"kind": "quoted", "start": s, "end": end, "text": source[s:end]}
        if kind == "open":
            pos += 1
            items: list[dict[str, Any]] = []
            while pos < ntok and tokens[pos][0] != "close":
                sub = parse_one()
                if sub is None:
                    break
                items.append(sub)
            end = e
            if pos < ntok and tokens[pos][0] == "close":
                end = tokens[pos][2]
                pos += 1
            return {"kind": "list", "start": s, "end": end, "items": items}
        pos += 1
        return {"kind": kind, "start": s, "end": e, "text": source[s:e]}

    out: list[dict[str, Any]] = []
    while pos < ntok:
        node = parse_one()
        if node is None:
            pos += 1
            continue
        out.append(node)
    return out


def instrument_racket_source(
    source: str,
    *,
    module_prefix: str = "",
    trace_rel_path: str = "__tinker_racket_trace.rkt",
) -> str:
    """Instrument Typed Racket (`#lang typed/racket`) or Racket (`#lang racket`) source.

    Inserts non-intrusive `(tinker-enter! ...)` at function entry and `(tinker-branch! ...)`
    inside `match`/`cond` clauses while preserving Typed Racket occurrence typing,
    tail positions, return types, and pure stdout/stderr.
    """
    if "tinker-enter!" in source or "__tinker_racket_trace" in source:
        return source

    lines = source.splitlines(keepends=True)
    lang_idx = -1
    is_typed = False
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("#lang "):
            lang_idx = idx
            is_typed = "typed/racket" in s
            break
    if lang_idx < 0:
        return source

    header_end = sum(len(lines[i]) for i in range(lang_idx + 1))
    body_src = source[header_end:]
    sexps = _parse_racket_sexps(body_src)
    insertions: list[tuple[int, str]] = []
    pref = f"{module_prefix}." if module_prefix else ""

    def _head_text(node: dict[str, Any]) -> str:
        if node.get("kind") == "list" and node["items"]:
            first = node["items"][0]
            if first.get("kind") == "atom":
                return str(first["text"])
        return ""

    def walk(node: dict[str, Any], cur_fn: str, in_macro: bool) -> None:
        if node.get("kind") != "list" or not node["items"]:
            return
        head = _head_text(node)
        items = node["items"]

        if head in ("define-syntax", "define-syntax-rule", "syntax-rules", "syntax-case", "quote", "quasiquote"):
            return
        if in_macro:
            return

        # `(define (fn-name args...) body...)` or `(define ((curried a) b) body...)`
        if head == "define" and len(items) >= 3 and items[1].get("kind") == "list" and items[1]["items"]:
            sig = items[1]
            fname_node = sig["items"][0]
            while fname_node.get("kind") == "list" and fname_node["items"]:
                fname_node = fname_node["items"][0]
            fname = str(fname_node.get("text") or "anon")
            # Find insertion point right after signature (and after any leading `(: ...)` annotations)
            insert_pos = sig["end"]
            body_start_idx = 2
            while body_start_idx < len(items) and _head_text(items[body_start_idx]) in (":", "define", "define-values", "define-type", "struct"):
                insert_pos = items[body_start_idx]["end"]
                body_start_idx += 1
            if body_start_idx < len(items):
                insertions.append((header_end + insert_pos, f' (tinker-enter! "{_racket_escape(pref + fname)}")'))
            for child in items[2:]:
                walk(child, fname, False)
            return

        # `(cond [test body...] ...)`
        if head == "cond" and len(items) >= 2:
            for clause in items[1:]:
                if clause.get("kind") != "list" or len(clause["items"]) < 2:
                    continue
                c_items = clause["items"]
                if c_items[1].get("kind") == "atom" and c_items[1].get("text") == "=>":
                    for sub in c_items:
                        walk(sub, cur_fn, False)
                    continue
                test_txt = _compact_ws(body_src[c_items[0]["start"] : c_items[0]["end"]], 48)
                lbl = f"{pref}{cur_fn}:cond {test_txt}" if cur_fn else f"cond {test_txt}"
                ins_after = c_items[0]["end"]
                b_idx = 1
                while b_idx < len(c_items) and _head_text(c_items[b_idx]) in (":", "define", "define-values"):
                    ins_after = c_items[b_idx]["end"]
                    b_idx += 1
                if b_idx < len(c_items):
                    insertions.append((header_end + ins_after, f' (tinker-branch! "{_racket_escape(lbl)}")'))
                for sub in c_items:
                    walk(sub, cur_fn, False)
            return

        # `(match expr [pat body...] ...)`
        if head == "match" and len(items) >= 3:
            walk(items[1], cur_fn, False)
            for clause in items[2:]:
                if clause.get("kind") != "list" or len(clause["items"]) < 2:
                    continue
                c_items = clause["items"]
                # Skip `#:when` guards or `=>` failure continuations for safety
                if c_items[1].get("kind") == "atom" and c_items[1].get("text") in ("=>", "#:when"):
                    for sub in c_items:
                        walk(sub, cur_fn, False)
                    continue
                pat_txt = _compact_ws(body_src[c_items[0]["start"] : c_items[0]["end"]], 48)
                lbl = f"{pref}{cur_fn}:match {pat_txt}" if cur_fn else f"match {pat_txt}"
                ins_after = c_items[0]["end"]
                b_idx = 1
                while b_idx < len(c_items) and _head_text(c_items[b_idx]) in (":", "define", "define-values"):
                    ins_after = c_items[b_idx]["end"]
                    b_idx += 1
                if b_idx < len(c_items):
                    insertions.append((header_end + ins_after, f' (tinker-branch! "{_racket_escape(lbl)}")'))
                for sub in c_items[1:]:
                    walk(sub, cur_fn, False)
            return

        for child in items:
            walk(child, cur_fn, False)

    for top in sexps:
        walk(top, "", False)

    if not insertions:
        return source

    if is_typed:
        req_stmt = (
            f'(require/typed "{trace_rel_path}"\n'
            "  [tinker-enter! (-> String Void)]\n"
            "  [tinker-branch! (-> String Void)]\n"
            "  [tinker-ev! (-> String String Void)]\n"
            "  [tinker-loop! (-> String Void)]\n"
            "  [tinker-flush! (-> Void)])\n"
        )
    else:
        req_stmt = f'(require "{trace_rel_path}")\n'

    insertions.append((header_end, req_stmt))
    return _apply_insertions(source, insertions)


# ---------------------------------------------------------------------------
# Haskell GHC 9.10.1 Semantic Tracer (`__TINKER_TRACE_FILE`)
# ---------------------------------------------------------------------------

HASKELL_TRACE_MODULE = r"""module TinkerTrace (tEnter, tBranch, tEv, tFlush) where

import Data.IORef (IORef, newIORef, readIORef, writeIORef)
import System.Environment (lookupEnv)
import System.IO (appendFile)
import System.IO.Unsafe (unsafePerformIO)

{-# NOINLINE evCounter #-}
evCounter :: IORef Int
evCounter = unsafePerformIO (newIORef 0)

escJson :: String -> String
escJson = concatMap esc
  where
    esc '\\' = "\\\\"
    esc '"'  = "\\\""
    esc '\n' = "\\n"
    esc '\r' = "\\r"
    esc '\t' = "\\t"
    esc c    = if fromEnum c < 32 then " " else [c]

writeEv :: String -> String -> IO ()
writeEv kind msg = do
  mp <- lookupEnv "__TINKER_TRACE_FILE"
  case mp of
    Just path | not (null path) -> do
      n <- readIORef evCounter
      if n < 2500
        then do
          writeIORef evCounter (n + 1)
          appendFile path ("{\"ev\":\"" ++ escJson kind ++ "\",\"msg\":\"" ++ escJson msg ++ "\"}\n")
        else return ()
    _ -> return ()

{-# NOINLINE tEv #-}
tEv :: String -> String -> a -> a
tEv kind msg x = unsafePerformIO (writeEv kind msg >> return x)

{-# NOINLINE tEnter #-}
tEnter :: String -> a -> a
tEnter name = tEv "enter" name

{-# NOINLINE tBranch #-}
tBranch :: String -> a -> a
tBranch msg = tEv "branch" msg

tFlush :: IO ()
tFlush = return ()
""".strip() + "\n"


_HS_TOP_SKIP_KW = {
    "module",
    "import",
    "data",
    "newtype",
    "type",
    "class",
    "instance",
    "deriving",
    "infix",
    "infixl",
    "infixr",
    "default",
    "foreign",
    "where",
}
_HS_BLOCK_SKIP_KW = {"data", "newtype", "type", "class", "instance", "deriving"}
_HS_IDENT_RE = re.compile(r"^([a-z_][A-Za-z0-9_']*)\b")


def _hs_escape(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "")
        .replace("\t", " ")
    )


def _find_hs_top_eq(line: str) -> int:
    """Find the index of a top-level `=` (not `==`, `/=`, `<=`, `>=`, `=>`) outside strings/comments/parens."""
    i = 0
    n = len(line)
    depth = 0
    in_str = False
    in_chr = False
    while i < n:
        ch = line[i]
        nxt = line[i + 1] if i + 1 < n else ""
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "'":
                in_chr = False
            i += 1
            continue
        if ch == "-" and nxt == "-":
            break
        if ch == "{" and nxt == "-":
            i += 2
            while i + 1 < n and not (line[i] == "-" and line[i + 1] == "}"):
                i += 1
            i += 2
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "'" and (i == 0 or not (line[i - 1].isalnum() or line[i - 1] in "_'")):
            in_chr = True
            i += 1
            continue
        if ch in "([{":
            depth += 1
            i += 1
            continue
        if ch in ")]}":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0 and ch == "=":
            prev = line[i - 1] if i > 0 else " "
            if nxt in ("=", ">") or prev in ("=", "/", "<", ">", "!", ":"):
                i += 1
                continue
            return i
        i += 1
    return -1


def instrument_haskell_source(source: str, *, module_prefix: str = "") -> str:
    """Instrument Haskell source with pure-stdout `TinkerTrace.tEnter` / `TinkerTrace.tBranch`.

    Uses Haskell's lowest-precedence `$` operator after `=` on top-level function equations
    and guarded equations, preserving `where` blocks, laziness, polymorphism, and exact stdout/stderr.
    """
    if "TinkerTrace" in source:
        return source

    lines = source.splitlines(keepends=True)
    out_lines: list[str] = []
    pref = f"{module_prefix}." if module_prefix else ""
    in_block_comment = False
    skip_decl_block = False
    cur_fn = ""
    inserted_any = False

    # Find where to inject `import qualified TinkerTrace` (right after `module ... where` or pragmas)
    import_insert_line = 0
    seen_module_header = False
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if not s or s.startswith("--"):
            if not seen_module_header:
                import_insert_line = idx + 1
            continue
        if s.startswith("{-#"):
            if not seen_module_header:
                import_insert_line = idx + 1
            continue
        if s.startswith("module "):
            seen_module_header = True
            # Advance to line containing `where`
            j = idx
            while j < len(lines) and not re.search(r"\bwhere\b", lines[j]):
                j += 1
            import_insert_line = min(len(lines), j + 1)
            break
        break

    for idx, raw_ln in enumerate(lines):
        ln = raw_ln
        stripped = ln.strip()
        if in_block_comment:
            if "-}" in stripped:
                in_block_comment = False
            out_lines.append(ln)
            continue
        if stripped.startswith("{-") and not stripped.startswith("{-#") and "-}" not in stripped:
            in_block_comment = True
            out_lines.append(ln)
            continue
        if not stripped or stripped.startswith("--") or stripped.startswith("{-#"):
            out_lines.append(ln)
            continue

        is_col0 = not ln[0].isspace()
        if is_col0:
            first_word = stripped.split()[0] if stripped.split() else ""
            if first_word in _HS_BLOCK_SKIP_KW:
                skip_decl_block = True
                cur_fn = ""
                out_lines.append(ln)
                continue
            if first_word in _HS_TOP_SKIP_KW:
                skip_decl_block = False
                cur_fn = ""
                out_lines.append(ln)
                continue
            skip_decl_block = False

            m_fn = _HS_IDENT_RE.match(ln)
            if not m_fn:
                cur_fn = ""
                out_lines.append(ln)
                continue
            fn_name = m_fn.group(1)
            # Type signature line `foo :: ...`
            rest_after_name = ln[m_fn.end() :].lstrip()
            if rest_after_name.startswith("::"):
                cur_fn = fn_name
                out_lines.append(ln)
                continue

            cur_fn = fn_name
            eq_idx = _find_hs_top_eq(ln)
            if eq_idx >= 0:
                lhs = ln[:eq_idx]
                rhs = ln[eq_idx + 1 :]
                # Skip inline `where` on same line (e.g., `f x = y where y = x`) to avoid precedence issues
                if not re.search(r"\bwhere\b", rhs.split("--")[0]):
                    lbl = _hs_escape(pref + fn_name)
                    # Determine whether this is a guard on the same line: `f x | cond = rhs`
                    if "|" in lhs and not lhs.rstrip().endswith("("):
                        cond = _compact_ws(lhs.split("|", 1)[1], 48)
                        blbl = _hs_escape(f"{pref}{fn_name}|{cond}")
                        ln = f'{lhs}= TinkerTrace.tBranch "{blbl}" ${rhs}'
                    else:
                        ln = f'{lhs}= TinkerTrace.tEnter "{lbl}" ${rhs}'
                    inserted_any = True
            out_lines.append(ln)
            continue

        # Indented line: check for top-level guarded equation `  | cond = rhs`
        if not skip_decl_block and cur_fn and stripped.startswith("|") and not stripped.startswith("||"):
            # Guard equations for cur_fn are typically indented 2 spaces (avoid local `where` guards or list comps)
            indent = len(ln) - len(ln.lstrip(" "))
            if indent <= 4:
                eq_idx = _find_hs_top_eq(ln)
                if eq_idx >= 0:
                    lhs = ln[:eq_idx]
                    rhs = ln[eq_idx + 1 :]
                    if "<-" not in lhs and not re.search(r"\bwhere\b", rhs.split("--")[0]):
                        cond = _compact_ws(lhs.lstrip()[1:], 48)
                        blbl = _hs_escape(f"{pref}{cur_fn}|{cond}")
                        ln = f'{lhs}= TinkerTrace.tBranch "{blbl}" ${rhs}'
                        inserted_any = True
        out_lines.append(ln)

    if not inserted_any:
        return source

    out_lines.insert(import_insert_line, "import qualified TinkerTrace\n")
    return "".join(out_lines)


# ---------------------------------------------------------------------------
# Causal Succinct Trace Renderer
# ---------------------------------------------------------------------------

_FORBIDDEN_TRACE_SUBSTRINGS = (
    "__TinkerTrace",
    "__tinker_trace",
    "__tinker_rt",
    "__tinker_tr_",
    "__tinker_tcl_tr",
    "__tinker_tcl_harness",
    "__tinker_awk_trace",
    "__tinker_lua_",
    "__tinker_jq_",
    "__tinker_zig_",
    "__tinker_racket_",
    "tinker-enter!",
    "tinker-branch!",
    "tinker-ev!",
    "__TinkerDriver",
    "__tinker_pv",
    "__TINKER_JQ_TR__",
    "__TINKER_TRACE_FILE",
    "__TinkerHarness",
    "__tinker_perl_harness",
    "Devel::TinkerTrace",
    "TinkerTrace",
    "TINKER_TRACE_FILE",
    "TINKER_TRACE_FD",
    "TINKER_HOST_",
)


def parse_trace_turns(
    raw_trace_text: str,
    *,
    num_turns: int,
    trace_format: str = "compact",
    max_lines_per_turn: int | None = None,
) -> list[list[str]]:
    """Parse raw JSONL trace events into causally partitioned succinct trace turns.

    `turn_split` markers partition events so turn `k` contains ONLY events that
    occurred strictly before external call `k` (and final turn contains events
    after the last external call).
    """
    if trace_format == "actions-only":
        return [[] for _ in range(num_turns)]

    limit = max_lines_per_turn if max_lines_per_turn is not None else (36 if trace_format == "compact" else 80)
    buckets: list[list[str]] = [[]]

    for raw_line in raw_trace_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        ev = obj.get("ev")
        if ev == "turn_split":
            buckets.append([])
            continue
        msg = str(obj.get("msg") or "").strip()
        if not msg or any(bad in msg for bad in _FORBIDDEN_TRACE_SUBSTRINGS):
            continue
        if ev == "enter":
            formatted = f"call {msg}"
        elif ev == "ret":
            formatted = f"return {msg}"
        elif ev == "regex":
            formatted = f"regex {msg}"
        elif ev == "ctor":
            formatted = f"ctor {msg}"
        elif ev == "dtor":
            formatted = f"dtor {msg}"
        elif ev == "branch":
            formatted = f"branch {msg}"
        elif ev == "loop":
            cnt = int(obj.get("count", 1))
            formatted = f"loop {msg} x{cnt}" if cnt > 1 else f"loop {msg}"
        elif ev == "catch":
            formatted = f"catch {msg}"
        elif ev == "try":
            formatted = "enter try"
        elif ev == "finally":
            formatted = "enter finally"
        elif ev == "cmd":
            formatted = f"cmd {msg}"
        elif ev == "rc":
            formatted = f"rc {msg}"
        elif ev == "io":
            formatted = f"io {msg}"
        elif ev == "state":
            formatted = f"state {msg}"
        elif ev == "stage":
            formatted = f"stage {msg}"
        elif ev == "panic":
            formatted = f"panic {msg}"
        else:
            formatted = f"{ev}: {msg}" if ev else msg

        cur = buckets[-1]
        # Collapse identical consecutive lines for succinctness
        if cur and cur[-1] == formatted:
            continue
        if len(cur) < limit:
            cur.append(formatted)

    # Align bucket count to exact num_turns
    while len(buckets) < num_turns:
        buckets.append([])
    if len(buckets) > num_turns:
        overflow: list[str] = []
        for extra in buckets[num_turns - 1 :]:
            overflow.extend(extra)
        buckets = buckets[: num_turns - 1] + [overflow[:limit]]

    return buckets


LEAN_TRACE_MODULE = r"""namespace TinkerTrace

private def escJson (s : String) : String :=
  s.foldl (fun acc c =>
    match c with
    | '\\' => acc ++ "\\\\"
    | '"'  => acc ++ "\\\""
    | '\n' => acc ++ "\\n"
    | '\r' => acc ++ "\\r"
    | '\t' => acc ++ "\\t"
    | _    => if c.toNat < 32 then acc ++ " " else acc.push c) ""

def emit (kind msg : String) : IO Unit := do
  match (← IO.getEnv "__TINKER_TRACE_FILE") with
  | some path =>
    if !path.isEmpty then
      try
        let h ← IO.FS.Handle.mk ⟨path⟩ IO.FS.Mode.append
        h.putStr s!"\{\"ev\":\"{escJson kind}\",\"msg\":\"{escJson msg}\"}\n"
        h.flush
      catch _ => pure ()
  | none => pure ()

end TinkerTrace
"""


def instrument_lean_source(source: str, *, module_prefix: str = "") -> str:
    """Instrument non-vendor Lean 4 `IO` `do` blocks with `TinkerTrace.emit` without touching pure defs/theorems."""
    lines = source.splitlines(keepends=True)
    if not lines:
        return source

    # Find insertion index for `import TinkerTrace` (right after last top-level import)
    last_import_idx = -1
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith(("import ", "public import ", "private import ")):
            last_import_idx = i
    if not any("import TinkerTrace" in ln for ln in lines):
        insert_at = last_import_idx + 1 if last_import_idx >= 0 else 0
        lines.insert(insert_at, "import TinkerTrace\n")

    out: list[str] = []
    fn_re = re.compile(r"^(?:private\s+|partial\s+)?def\s+([A-Za-z_][A-Za-z0-9_']*)\b.*:\s*IO\b.*:=\s*do\s*$")
    for ln in lines:
        out.append(ln)
        m = fn_re.match(ln.rstrip("\r\n"))
        if m:
            name = f"{module_prefix}.{m.group(1)}" if module_prefix else m.group(1)
            out.append(f'  TinkerTrace.emit "enter" "{name}"\n')
    return "".join(out)


DAFNY_TRACE_MODULE_DFY = r"""module {:extern "tinker_trace"} TinkerTrace {
  method {:extern} Emit(kind: string, msg: string)
}
"""

DAFNY_TRACE_EXT_PY = r"""import json
import os

_COUNT = 0


class default__:
    @staticmethod
    def Emit(kind, msg):
        global _COUNT
        path = os.environ.get("__TINKER_TRACE_FILE", "")
        if not path or _COUNT >= 2500:
            return
        _COUNT += 1
        k = kind.VerbatimString(False) if hasattr(kind, "VerbatimString") else str(kind)
        m = msg.VerbatimString(False) if hasattr(msg, "VerbatimString") else str(msg)
        try:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"ev": k, "msg": m}, ensure_ascii=False, separators=(",", ":")) + "\n")
        except Exception:
            pass
"""


def instrument_dafny_source(source: str, *, module_prefix: str = "", trace_include: str = "TinkerTrace.dfy") -> str:
    """Instrument top-level Dafny `method` bodies with `TinkerTrace.Emit` without altering pure functions/lemmas."""
    lines = source.splitlines(keepends=True)
    if not lines:
        return source
    inc_line = f'include "{trace_include}"\n'
    if not any("TinkerTrace.dfy" in ln for ln in lines):
        lines.insert(0, inc_line)

    out: list[str] = []
    meth_re = re.compile(r"^(\s*)method\s+(?:\{:[^{}]*\}\s*)*([A-Za-z_][A-Za-z0-9_']*)\b")
    in_meth_sig: str | None = None
    in_meth_indent = ""
    brace_depth = 0
    for ln in lines:
        out.append(ln)
        stripped = ln.strip()
        if in_meth_sig is None:
            m = meth_re.match(ln)
            if m and brace_depth == 0 and "{:extern" not in ln and not stripped.startswith("ghost "):
                in_meth_indent = m.group(1)
                in_meth_sig = f"{module_prefix}.{m.group(2)}" if module_prefix else m.group(2)
                if "{" in stripped and not stripped.endswith("}"):
                    out.append(f'{in_meth_indent}  TinkerTrace.Emit("enter", "{in_meth_sig}");\n')
                    in_meth_sig = None
        else:
            if stripped.startswith("{") and not stripped.endswith("}"):
                out.append(f'{in_meth_indent}  TinkerTrace.Emit("enter", "{in_meth_sig}");\n')
                in_meth_sig = None
            elif stripped.startswith(("method ", "function ", "predicate ", "lemma ", "module ")):
                in_meth_sig = None
        brace_depth = max(0, brace_depth + ln.count("{") - ln.count("}"))
    return "".join(out)


__all__ = [
    "AWK_TRACE_END",
    "AWK_TRACE_LIB",
    "BASH_TRACE_ENV_SCRIPT",
    "CPP_TRACE_HEADER",
    "C_TRACE_HEADER",
    "DAFNY_TRACE_EXT_PY",
    "DAFNY_TRACE_MODULE_DFY",
    "HASKELL_TRACE_MODULE",
    "JAVA_TRACE_HELPER_CLASS",
    "JQ_TRACE_HEADER",
    "JQ_TRACE_SENTINEL",
    "LEAN_TRACE_MODULE",
    "LUA_TRACE_MODULE",
    "PERL_TRACE_MODULE",
    "RACKET_TRACE_MODULE",
    "RUST_TRACE_MODULE",
    "TCL_TRACE_MODULE",
    "ZIG_TRACE_HELPER",
    "ZIG_TRACE_MODULE",
    "extract_jq_trace_and_stderr",
    "instrument_awk_source",
    "instrument_c_source",
    "instrument_cpp_source",
    "instrument_dafny_source",
    "instrument_haskell_source",
    "instrument_java_source",
    "instrument_jq_source",
    "instrument_lean_source",
    "instrument_racket_source",
    "instrument_rust_source",
    "instrument_zig_source",
    "parse_bash_raw_trace_to_jsonl",
    "parse_trace_turns",
]
