#!/usr/bin/env python3
"""Local-CPU privileged trace enrichment pipeline for Waves 30-39 and Wave 33 Bridge.

Produces:
  - runs/clean-slate-v1-bootstrap/privileged_traces.jsonl
  - runs/clean-slate-v1-bootstrap/privileged_traces_audit.json

WITHOUT modifying any frozen `runs/wave3*/train.jsonl` or `eval.jsonl` files.

Two complementary non-boilerplate sources:
  1. Source A (`native_exec_trace`): Real native runtime execution traces across
     Python, Ruby, Go (go/ast), PHP (token_get_all), Java, Rust, C, C++, JS/TS,
     SWI-Prolog (prolog_trace_interception/4), Erlang (dbg), Lua (debug.sethook),
     OCaml, Forth, Tcl, Bash, AWK, jq, SQLite, Verilog, Haskell, Make, Sed,
     Z3 SMT-LIB2, Clingo ASP, Lean, and Dafny.
  2. Source B (`verified_passing_cot`): Clean, non-boilerplate, non-truncated,
     non-repetitive `<thinking>` chains from verified passing trajectories under
     `runs/inkling-v15-stage*/*trajectories*.jsonl` matching train IDs only.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import concurrent.futures
import copy
import difflib
import glob
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from tinker_multilang import tracers as ml_tracers  # noqa: E402
from tinker_multilang.execution import (  # noqa: E402
    PHP_FUNCTION_HARNESS,
    RUBY_FUNCTION_HARNESS,
    _RealIoRunContext,
    _build_go_function_driver,
    _execute_java_native,
    _execute_rust_native,
    _infer_go_module_name,
    _safe_sandbox_rel_path,
    prepare_multilang_task,
)
from tinker_py.codec import encode_readable  # noqa: E402

# ---------------------------------------------------------------------------
# Environment & Constants
# ---------------------------------------------------------------------------

DEFAULT_OUTPUT = REPO_ROOT / "runs" / "clean-slate-v1-bootstrap" / "privileged_traces.jsonl"
DEFAULT_AUDIT = REPO_ROOT / "runs" / "clean-slate-v1-bootstrap" / "privileged_traces_audit.json"
MAX_TRACE_CHARS = 3500
DEFAULT_EXEC_TIMEOUT_S = 6.0
DEFAULT_COMPILE_TIMEOUT_S = 15.0
GO_INSTR_BIN = Path("/tmp/tinker_go_ast_instr_v3")
GOCACHE_DIR = Path("/tmp/tinker_enrich_gocache")
TSC_BIN = REPO_ROOT / "node_modules" / ".bin" / "tsc"
VENV_PYTHON = REPO_ROOT / ".venv-tinker" / "bin" / "python"
VENV_Z3 = REPO_ROOT / ".venv-tinker" / "bin" / "z3"

_BOILERPLATE_TRACE_PATTERNS = (
    re.compile(
        r"^\s*Let's trace the (?:real )?multi-file [A-Z0-9_+# -]+ (?:workspace|library|repo|repository)",
        re.IGNORECASE,
    ),
    re.compile(r"^\s*Tracing `[^`]+` \([^)]+\) execution:", re.IGNORECASE),
    re.compile(r"^\s*Step-by-step analysis of [^\n]+:\s*Files in workspace:", re.IGNORECASE),
)

_FORBIDDEN_TRACE_TOKENS = tuple(ml_tracers._FORBIDDEN_TRACE_SUBSTRINGS) + (
    "_tinker_trace",
    "_tinker_tr",
    "_tinkerTr",
    "__ttr",
    "_tinker_py_",
    "_tinker_rb_",
    "_tinker_pl_",
    "tinker_pl_",
    "_tinker_erl_",
    "tinker_erl_",
    "_tinker_php_",
    "_tinker_js_",
    "_tinker_lua_",
    "_tinker_forth_",
    "Tinker_trace",
    "tinker_trace",
    "tinker_trace_gen",
    "__wave30b_harness",
    "__tinker_py_fn_harness",
    "__tinker_ruby_harness",
    "__tinker_php_harness",
    "tinker_go_driver_gen",
)


def build_base_env() -> dict[str, str]:
    env = dict(os.environ)
    extra = [
        str(Path.home() / ".local" / "bin"),
        str(Path.home() / ".local" / "go" / "bin"),
        str(Path.home() / ".nix-profile" / "bin"),
        str(REPO_ROOT / "node_modules" / ".bin"),
        str(REPO_ROOT / ".venv-tinker" / "bin"),
    ]
    parts = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
    merged: list[str] = []
    for p in extra + parts:
        if p and p not in merged:
            merged.append(p)
    env["PATH"] = os.pathsep.join(merged)
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    env["TZ"] = "UTC"
    env["GOMAXPROCS"] = "1"
    env["CGO_ENABLED"] = "0"
    env["GOPROXY"] = "off"
    GOCACHE_DIR.mkdir(parents=True, exist_ok=True)
    env["GOCACHE"] = str(GOCACHE_DIR)
    return env


def run_cmd(
    cmd: Sequence[str] | str,
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout_s: float = DEFAULT_EXEC_TIMEOUT_S,
    stdin_text: str | None = None,
    shell: bool = False,
) -> tuple[int, str, str, bool]:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=dict(env),
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        shell=shell,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(input=stdin_text, timeout=timeout_s)
        return int(proc.returncode), out, err, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            out, err = proc.communicate(timeout=1.5)
        except Exception:
            out, err = "", ""
        return -9, out, err, True


# ---------------------------------------------------------------------------
# Quality, Boilerplate, Anti-Leakage, and Formatting Helpers
# ---------------------------------------------------------------------------

def is_boilerplate_thinking_stub(text: str) -> bool:
    s = str(text or "").strip()
    if not s:
        return True
    for pat in _BOILERPLATE_TRACE_PATTERNS:
        if pat.search(s):
            return True
    if len(s) < 120 and ("->" not in s and "=" not in s and "(" not in s):
        return True
    return False


def has_repetition_loop(text: str, threshold: int = 5) -> bool:
    counts: Counter[str] = Counter()
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        counts[s] += 1
        if counts[s] >= threshold:
            return True
    return False


def _clip_text(text: str, max_chars: int = MAX_TRACE_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    marker = "\n... [truncated] ...\n"
    keep = max(0, max_chars - len(marker))
    head = int(keep * 0.72)
    tail = keep - head
    return (text[:head].rstrip() + marker + text[-tail:].lstrip()) if tail > 0 else text[:max_chars]


def _extract_expected_leak_strings(row: Mapping[str, Any]) -> list[str]:
    """Collect expected final answer strings that MUST NEVER appear verbatim in the trace."""
    leaks: list[str] = []
    v = row.get("verifier") if isinstance(row.get("verifier"), Mapping) else {}
    for key in ("expectedOutput", "expected_output"):
        if key in v and v[key] is not None:
            try:
                s = json.dumps(v[key], separators=(",", ":"), ensure_ascii=False)
                if len(s) >= 24:
                    leaks.append(s)
                s2 = json.dumps(v[key], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                if len(s2) >= 24 and s2 != s:
                    leaks.append(s2)
            except Exception:
                pass
    t = row.get("task") if isinstance(row.get("task"), Mapping) else {}
    exp_cli = t.get("expectedCli") if isinstance(t.get("expectedCli"), Mapping) else {}
    out_s = str(exp_cli.get("stdout") or "").strip()
    if len(out_s) >= 28:
        leaks.append(out_s)
    # Also check last assistant visible text (gold JSON completion)
    msgs = row.get("messages") or []
    for m in reversed(msgs):
        if m.get("role") == "assistant":
            c = m.get("content", "")
            if isinstance(c, list):
                vis = "".join(str(p.get("text") or "") for p in c if isinstance(p, Mapping) and p.get("type") == "text").strip()
            else:
                vis = str(c or "").strip()
            # Strip markdown fence
            m_f = re.search(r"```(?:json)?\s*\n(.*?)```", vis, re.S)
            body = m_f.group(1).strip() if m_f else vis
            if len(body) >= 28:
                leaks.append(body)
            break
    return leaks


def scrub_and_format_events(
    raw_lines: Sequence[str],
    *,
    work_dir: Path | None = None,
    leak_strings: Sequence[str] = (),
    max_chars: int = MAX_TRACE_CHARS,
    max_lines: int = 90,
) -> tuple[str, int]:
    """Deduplicate consecutive lines, coalesce loop counts, strip temp paths & leaks."""
    wd_str = str(work_dir.resolve()) if work_dir is not None else ""
    wd_raw = str(work_dir) if work_dir is not None else ""

    cleaned: list[str] = []
    for ln in raw_lines:
        s = str(ln or "").strip()
        if not s:
            continue
        if wd_str:
            s = s.replace(wd_str + "/", "").replace(wd_str, ".")
        if wd_raw and wd_raw != wd_str:
            s = s.replace(wd_raw + "/", "").replace(wd_raw, ".")
        if any(bad in s for bad in _FORBIDDEN_TRACE_TOKENS):
            continue
        # Reject lines leaking the full expected final answer verbatim
        if any(lk in s for lk in leak_strings if len(lk) >= 28):
            continue
        if len(s) > 160:
            s = s[:157] + "..."
        cleaned.append(s)

    if not cleaned:
        return "", 0

    # Collapse consecutive identical events into `event xN`
    coalesced: list[str] = []
    prev = cleaned[0]
    run_len = 1
    for item in cleaned[1:]:
        if item == prev:
            run_len += 1
        else:
            coalesced.append(f"{prev} x{run_len}" if run_len > 1 else prev)
            prev = item
            run_len = 1
    coalesced.append(f"{prev} x{run_len}" if run_len > 1 else prev)

    # Also collapse short 2-line ping-pong loops (A, B, A, B, ...)
    deduped: list[str] = []
    i = 0
    n = len(coalesced)
    while i < n:
        if i + 3 < n and coalesced[i] == coalesced[i + 2] and coalesced[i + 1] == coalesced[i + 3]:
            a, b = coalesced[i], coalesced[i + 1]
            reps = 2
            j = i + 4
            while j + 1 < n and coalesced[j] == a and coalesced[j + 1] == b:
                reps += 1
                j += 2
            deduped.append(f"[{a} ; {b}] x{reps}")
            i = j
        else:
            deduped.append(coalesced[i])
            i += 1

    # Cap total occurrences of any single identical line to <= 4 to prevent repetition
    line_seen: Counter[str] = Counter()
    final_lines: list[str] = []
    for item in deduped:
        line_seen[item] += 1
        if line_seen[item] <= 4:
            final_lines.append(item)
        if len(final_lines) >= max_lines:
            break

    text = _clip_text("\n".join(final_lines), max_chars=max_chars).strip()
    # Reject degenerate single-event `call main()` stubs with no internal execution steps
    if len(cleaned) < 2 and len(text) < 40:
        return "", 0
    if not text or is_boilerplate_thinking_stub(text) or has_repetition_loop(text):
        return "", 0
    # Final verbatim leak guard on full text
    for lk in leak_strings:
        if len(lk) >= 32 and lk in text:
            text = text.replace(lk, "<output>")
    return text, len(cleaned)


def parse_jsonl_trace_lines(raw_jsonl: str) -> list[str]:
    """Convert Tinker JSONL trace events (`ev`, `msg`, optional `count`) to compact lines."""
    out: list[str] = []
    for raw in raw_jsonl.splitlines():
        s = raw.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        ev = str(obj.get("ev") or "").strip()
        if ev == "turn_split":
            continue
        msg = str(obj.get("msg") or "").strip()
        if not msg:
            continue
        if ev == "enter":
            # Ensure function-call syntax (`fn()`) so concise multi-step native traces
            # are clearly distinguishable from prose stubs.
            out.append(f"call {msg}" if "(" in msg else f"call {msg}()")
        elif ev == "ret":
            out.append(f"ret {msg}")
        elif ev == "branch":
            out.append(f"branch {msg}")
        elif ev == "loop":
            cnt = int(obj.get("count", 1) or 1)
            out.append(f"loop {msg} x{cnt}" if cnt > 1 else f"loop {msg}")
        elif ev in ("catch", "try", "finally", "cmd", "rc", "io", "state", "stage", "ctor", "dtor", "sql", "sig", "goal"):
            out.append(f"{ev} {msg}")
        else:
            out.append(f"{ev}: {msg}" if ev else msg)
    return out


# ---------------------------------------------------------------------------
# Prompt Workspace & Invocation Extractor (Fence-Aware)
# ---------------------------------------------------------------------------

_FILE_HDR_RE = re.compile(
    r"^(?:### File:|### Workspace file:|####)\s+`([^`\n]+)`\s*$"
    r"|^## Stateful Driver Script\s+\(`([^`\n]+)`\)\s*$"
)
_FENCE_OPEN_RE = re.compile(r"^(`{3,})([^\n`]*)$")
_STRUCTURAL_AFTER_FENCE = (
    "###",
    "####",
    "## ",
    "Output JSON",
    "Return ONLY",
    "Provide ",
    "Note:",
)


def extract_prompt_files_and_cmd(user_prompt: str) -> tuple[dict[str, str], str]:
    lines = user_prompt.splitlines(keepends=True)
    files: dict[str, str] = {}
    i, n = 0, len(lines)
    while i < n:
        m = _FILE_HDR_RE.match(lines[i].rstrip("\r\n"))
        if m:
            fpath = (m.group(1) or m.group(2) or "").strip()
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            if j < n:
                fm = _FENCE_OPEN_RE.match(lines[j].rstrip("\r\n"))
                if fm:
                    ticks = fm.group(1)
                    close_re = re.compile(r"^" + re.escape(ticks) + r"\s*$")
                    k = j + 1
                    body: list[str] = []
                    while k < n:
                        if close_re.match(lines[k].rstrip("\r\n")):
                            p = k + 1
                            while p < n and not lines[p].strip():
                                p += 1
                            if p >= n or lines[p].startswith(_STRUCTURAL_AFTER_FENCE):
                                break
                            # Guard against inner ``` inside markdown/doc files
                            if len(ticks) == 3 and (fpath.endswith(".md") or fpath.endswith(".rs")):
                                body.append(lines[k])
                                k += 1
                                continue
                            break
                        body.append(lines[k])
                        k += 1
                    files[fpath] = "".join(body)
                    i = k + 1
                    continue
        i += 1

    inv_cmd = ""
    m_inv = re.search(r"### Exact Invocation\s*```[a-zA-Z0-9_-]*\n(.*?)```", user_prompt, re.S)
    if m_inv:
        inv_cmd = m_inv.group(1).strip()
    return files, inv_cmd


def write_workspace(root: Path, files: Mapping[str, str]) -> None:
    root_resolved = root.resolve()
    for rel, content in files.items():
        clean = str(rel).lstrip("/")
        if not clean or ".." in Path(clean).parts:
            continue
        dest = (root / clean).resolve()
        if not str(dest).startswith(str(root_resolved) + os.sep) and dest != root_resolved:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Go AST Instrumentor (Compiled Once via Native `go/ast`)
# ---------------------------------------------------------------------------

_GO_INSTR_SOURCE = r'''package main

import (
	"bytes"
	"fmt"
	"go/ast"
	"go/parser"
	"go/printer"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

const runtimeTemplate = `package %s

import (
	"fmt"
	"os"
	"strings"
	"sync"
)

var (
	_tinkerTrMu      sync.Mutex
	_tinkerTrCount   int
	_tinkerTrLastLp  string
	_tinkerTrLastCnt int
	_tinkerTrFile    *os.File
	_tinkerTrInit    bool
	_                = _tinkerTrEnter
	_                = _tinkerTrBranch
	_                = _tinkerTrLoop
	_                = _tinkerTrFlush
)

func _tinkerTrEsc(s string) string {
	s = strings.ReplaceAll(s, "\\", "\\\\")
	s = strings.ReplaceAll(s, "\"", "\\\"")
	s = strings.ReplaceAll(s, "\n", "\\n")
	s = strings.ReplaceAll(s, "\r", "\\r")
	s = strings.ReplaceAll(s, "\t", "\\t")
	return s
}

func _tinkerTrOpenLocked() *os.File {
	if !_tinkerTrInit {
		_tinkerTrInit = true
		p := os.Getenv("TINKER_TRACE_FILE")
		if p != "" {
			f, err := os.OpenFile(p, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0644)
			if err == nil {
				_tinkerTrFile = f
			}
		}
	}
	return _tinkerTrFile
}

func _tinkerTrFlushLocked() {
	if _tinkerTrLastCnt > 0 && _tinkerTrLastLp != "" {
		f := _tinkerTrOpenLocked()
		if f != nil && _tinkerTrCount < 220 {
			_tinkerTrCount++
			fmt.Fprintf(f, "{\"ev\":\"loop\",\"msg\":\"%%s\",\"count\":%%d}\n", _tinkerTrEsc(_tinkerTrLastLp), _tinkerTrLastCnt)
		}
	}
	_tinkerTrLastLp = ""
	_tinkerTrLastCnt = 0
}

func _tinkerTrFlush() {
	_tinkerTrMu.Lock()
	defer _tinkerTrMu.Unlock()
	_tinkerTrFlushLocked()
	if _tinkerTrFile != nil {
		_tinkerTrFile.Sync()
	}
}

func _tinkerTrEmit(ev, msg string) {
	_tinkerTrMu.Lock()
	defer _tinkerTrMu.Unlock()
	_tinkerTrFlushLocked()
	f := _tinkerTrOpenLocked()
	if f == nil || _tinkerTrCount >= 220 {
		return
	}
	_tinkerTrCount++
	fmt.Fprintf(f, "{\"ev\":\"%%s\",\"msg\":\"%%s\"}\n", _tinkerTrEsc(ev), _tinkerTrEsc(msg))
}

func _tinkerTrEnter(fn string)  { _tinkerTrEmit("enter", fn) }
func _tinkerTrBranch(b string)  { _tinkerTrEmit("branch", b) }
func _tinkerTrLoop(hdr string) {
	_tinkerTrMu.Lock()
	defer _tinkerTrMu.Unlock()
	if _tinkerTrLastLp == hdr {
		_tinkerTrLastCnt++
		return
	}
	_tinkerTrFlushLocked()
	_tinkerTrLastLp = hdr
	_tinkerTrLastCnt = 1
}
`

func mkCall(fn, arg string) ast.Stmt {
	return &ast.ExprStmt{
		X: &ast.CallExpr{
			Fun: ast.NewIdent(fn),
			Args: []ast.Expr{
				&ast.BasicLit{Kind: token.STRING, Value: fmt.Sprintf("%q", arg)},
			},
		},
	}
}

func mkDeferFlush() ast.Stmt {
	return &ast.DeferStmt{
		Call: &ast.CallExpr{
			Fun: ast.NewIdent("_tinkerTrFlush"),
		},
	}
}

func recvTypeName(expr ast.Expr) string {
	switch t := expr.(type) {
	case *ast.Ident:
		return t.Name
	case *ast.StarExpr:
		return recvTypeName(t.X)
	case *ast.IndexExpr:
		return recvTypeName(t.X)
	case *ast.IndexListExpr:
		return recvTypeName(t.X)
	default:
		return ""
	}
}

func main() {
	if len(os.Args) < 2 {
		os.Exit(2)
	}
	root := os.Args[1]
	pkgByDir := map[string]string{}

	_ = filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		name := d.Name()
		if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") || name == "tinker_trace_gen.go" || name == "tinker_go_driver_gen.go" {
			return nil
		}
		fset := token.NewFileSet()
		file, err := parser.ParseFile(fset, path, nil, parser.ParseComments)
		if err != nil {
			return nil
		}
		dir := filepath.Dir(path)
		pkg := file.Name.Name
		if pkg == "" {
			return nil
		}
		pkgByDir[dir] = pkg
		rel, _ := filepath.Rel(root, path)
		rel = filepath.ToSlash(rel)

		for _, decl := range file.Decls {
			fd, ok := decl.(*ast.FuncDecl)
			if !ok || fd.Body == nil {
				continue
			}
			label := pkg + "." + fd.Name.Name
			if fd.Recv != nil && len(fd.Recv.List) > 0 {
				rn := recvTypeName(fd.Recv.List[0].Type)
				if rn != "" {
					label = pkg + "." + rn + "." + fd.Name.Name
				}
			}
			// Walk statements inside body for loops & branches
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				switch st := n.(type) {
				case *ast.ForStmt:
					if st.Body != nil {
						pos := fset.Position(st.Pos())
						st.Body.List = append([]ast.Stmt{mkCall("_tinkerTrLoop", fmt.Sprintf("%s:L%d", rel, pos.Line))}, st.Body.List...)
					}
				case *ast.RangeStmt:
					if st.Body != nil {
						pos := fset.Position(st.Pos())
						st.Body.List = append([]ast.Stmt{mkCall("_tinkerTrLoop", fmt.Sprintf("range %s:L%d", rel, pos.Line))}, st.Body.List...)
					}
				case *ast.IfStmt:
					if st.Body != nil {
						pos := fset.Position(st.Pos())
						st.Body.List = append([]ast.Stmt{mkCall("_tinkerTrBranch", fmt.Sprintf("if %s:L%d", rel, pos.Line))}, st.Body.List...)
					}
				}
				return true
			})

			prefix := []ast.Stmt{mkCall("_tinkerTrEnter", label)}
			if fd.Name.Name == "main" && fd.Recv == nil {
				prefix = append([]ast.Stmt{mkDeferFlush()}, prefix...)
			}
			fd.Body.List = append(prefix, fd.Body.List...)
		}

		var buf bytes.Buffer
		if err := printer.Fprint(&buf, fset, file); err == nil {
			_ = os.WriteFile(path, buf.Bytes(), 0644)
		}
		return nil
	})

	for dir, pkg := range pkgByDir {
		rtPath := filepath.Join(dir, "tinker_trace_gen.go")
		_ = os.WriteFile(rtPath, []byte(fmt.Sprintf(runtimeTemplate, pkg)), 0644)
	}
}
'''

_GO_INSTR_LOCK = threading.Lock()


def ensure_go_instrumentor(env: Mapping[str, str]) -> Path:
    with _GO_INSTR_LOCK:
        if GO_INSTR_BIN.is_file():
            return GO_INSTR_BIN
        with tempfile.TemporaryDirectory(prefix="tinker_go_instr_build_") as td:
            tdp = Path(td)
            (tdp / "go.mod").write_text("module tinkerinstr\n\ngo 1.24\n", encoding="utf-8")
            (tdp / "main.go").write_text(_GO_INSTR_SOURCE, encoding="utf-8")
            tmp_out = Path(f"/tmp/.tinker_go_ast_instr_{os.getpid()}")
            rc, out, err, _ = run_cmd(
                ["go", "build", "-o", str(tmp_out), "."],
                cwd=tdp,
                env=env,
                timeout_s=30.0,
            )
            if rc != 0 or not tmp_out.is_file():
                raise RuntimeError(f"Failed to compile go/ast instrumentor: {err or out}")
            tmp_out.replace(GO_INSTR_BIN)
        return GO_INSTR_BIN


# ---------------------------------------------------------------------------
# Language Runtime Tracer Scripts
# ---------------------------------------------------------------------------

_PY_TRACE_RUNNER = r'''
import json
import os
import runpy
import sys

WORK_DIR = os.path.realpath(os.getcwd())
TRACE_PATH = os.environ.get("TINKER_TRACE_FILE", "")
MAX_EVENTS = 220

_fh = open(TRACE_PATH, "a", encoding="utf-8") if TRACE_PATH else None
_events = 0
_stack = {}
_in_prof = False

def _fmt(v, depth=0):
    if depth > 2:
        return "..."
    if v is None or isinstance(v, bool):
        return repr(v)
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        s = v.replace("\n", "\\n")
        return repr(s[:32] + ("..." if len(s) > 32 else ""))
    if isinstance(v, (bytes, bytearray)):
        return f"bytes({len(v)})"
    if isinstance(v, (list, tuple)):
        inner = ", ".join(_fmt(x, depth + 1) for x in v[:4])
        if len(v) > 4:
            inner += f", ...+{len(v)-4}"
        return f"[{inner}]" if isinstance(v, list) else f"({inner})"
    if isinstance(v, dict):
        items = list(v.items())[:3]
        inner = ", ".join(f"{_fmt(k, depth+1)}:{_fmt(val, depth+1)}" for k, val in items)
        if len(v) > 3:
            inner += f", ...+{len(v)-3}"
        return "{" + inner + "}"
    return f"<{type(v).__name__}>"

def _emit(ev, msg):
    global _events
    if _fh is None or _events >= MAX_EVENTS:
        return
    _events += 1
    _fh.write(json.dumps({"ev": ev, "msg": msg}, ensure_ascii=False) + "\n")
    _fh.flush()

# Also hook sqlite3 queries if sqlite3 is used
try:
    import sqlite3 as _sq
    _orig_connect = _sq.connect
    def _traced_connect(*a, **kw):
        conn = _orig_connect(*a, **kw)
        def _sq_cb(sql):
            s = " ".join(str(sql).split())
            if len(s) > 100:
                s = s[:97] + "..."
            _emit("sql", s)
        try:
            conn.set_trace_callback(_sq_cb)
        except Exception:
            pass
        return conn
    _sq.connect = _traced_connect
except Exception:
    pass

def _profiler(frame, event, arg):
    global _in_prof
    if _in_prof or _events >= MAX_EVENTS:
        return
    _in_prof = True
    try:
        co = frame.f_code
        fn = co.co_name
        if fn in ("<module>", "<listcomp>", "<dictcomp>", "<setcomp>", "<genexpr>", "<lambda>"):
            return
        fname = co.co_filename
        if not fname or fname.startswith("<"):
            return
        rpath = os.path.realpath(fname)
        if not rpath.startswith(WORK_DIR + os.sep):
            return
        rel = os.path.relpath(rpath, WORK_DIR)
        if rel.startswith("_tinker_") or rel.startswith("__tinker_"):
            return
        if event == "call":
            nargs = co.co_argcount + co.co_kwonlyargcount
            vnames = co.co_varnames
            fl = frame.f_locals
            parts = []
            for idx in range(min(nargs, 4)):
                an = vnames[idx]
                if idx == 0 and an in ("self", "cls"):
                    continue
                if an in fl:
                    parts.append(f"{an}={_fmt(fl[an])}")
            label = f"{rel}:{fn}({', '.join(parts)})"
            _stack[id(frame)] = f"{rel}:{fn}"
            _emit("enter", label[:120])
        elif event == "return":
            key = _stack.pop(id(frame), None)
            if key is not None:
                _emit("ret", f"{key} -> {_fmt(arg)}"[:120])
    except Exception:
        pass
    finally:
        _in_prof = False

target = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, WORK_DIR)
for sub in ("src", "lib", "vendor"):
    sp = os.path.join(WORK_DIR, sub)
    if os.path.isdir(sp) and sp not in sys.path:
        sys.path.insert(0, sp)

sys.setprofile(_profiler)
try:
    runpy.run_path(target, run_name="__main__")
finally:
    sys.setprofile(None)
    if _fh is not None:
        _fh.close()
'''.strip() + "\n"


_RUBY_TRACE_PRELOAD = r'''
require "json"

module TinkerRbTrace
  WORK_DIR = File.realpath(Dir.pwd)
  TRACE_PATH = ENV["TINKER_TRACE_FILE"].to_s
  MAX_EVENTS = 220
  @count = 0
  @fh = TRACE_PATH.empty? ? nil : File.open(TRACE_PATH, "a:UTF-8")
  @in_hook = false

  def self.fmt(v, depth = 0)
    return "..." if depth > 1
    case v
    when NilClass then "nil"
    when TrueClass, FalseClass, Integer, Float then v.to_s
    when Symbol then ":#{v}"
    when String
      s = v.gsub("\n", "\\n")
      s.length > 28 ? "#{s[0, 25]}...".inspect : s.inspect
    when Array
      inner = v[0, 3].map { |x| fmt(x, depth + 1) }.join(", ")
      inner += ", ...+#{v.length - 3}" if v.length > 3
      "[#{inner}]"
    when Hash
      pairs = v.first(3).map { |k, val| "#{fmt(k, depth + 1)}=>#{fmt(val, depth + 1)}" }.join(", ")
      pairs += ", ...+#{v.length - 3}" if v.length > 3
      "{#{pairs}}"
    else
      "<#{v.class}>"
    end
  rescue Exception
    "<?>"
  end

  def self.emit(ev, msg)
    return if @fh.nil? || @count >= MAX_EVENTS
    @count += 1
    @fh.puts(JSON.generate({ "ev" => ev, "msg" => msg[0, 120] }))
    @fh.flush
  rescue Exception
  end

  def self.start!
    return if @fh.nil?
    @tp = TracePoint.new(:call, :return) do |tp|
      next if @in_hook || @count >= MAX_EVENTS
      path = tp.path
      next if path.nil? || path.start_with?("<")
      @in_hook = true
      begin
        rp = File.realpath(path) rescue path
        next unless rp.start_with?(WORK_DIR + File::SEPARATOR)
        rel = rp[(WORK_DIR.length + 1)..-1]
        next if rel.start_with?("_tinker_", "__wave30b_", "__tinker_")
        cls = tp.defined_class ? tp.defined_class.to_s.sub(/^#<Class:(.*)>$/, '\1') : ""
        mname = cls.empty? ? tp.method_id.to_s : "#{cls}##{tp.method_id}"
        if tp.event == :call
          args_s = []
          b = tp.binding
          tp.parameters.first(4).each do |_kind, pname|
            next if pname.nil?
            val = b.local_variable_get(pname) rescue next
            args_s << "#{pname}=#{fmt(val)}"
          end
          emit("enter", "#{mname}(#{args_s.join(', ')})")
        elsif tp.event == :return
          emit("ret", "#{mname} -> #{fmt(tp.return_value)}")
        end
      rescue Exception
      ensure
        @in_hook = false
      end
    end
    @tp.enable
    at_exit do
      @tp.disable if @tp
      @fh.close if @fh && !@fh.closed?
    end
  end
end

TinkerRbTrace.start!
'''.strip() + "\n"


_PHP_TRACE_PREPEND = r'''<?php
$GLOBALS['__tinker_tr_fh'] = null;
$GLOBALS['__tinker_tr_cnt'] = 0;
$GLOBALS['__tinker_tr_lk'] = '';
$GLOBALS['__tinker_tr_lc'] = 0;

function _tinker_tr_open() {
    if ($GLOBALS['__tinker_tr_fh'] !== null) {
        return $GLOBALS['__tinker_tr_fh'];
    }
    $p = getenv('TINKER_TRACE_FILE');
    if ($p !== false && $p !== '') {
        $fh = @fopen($p, 'a');
        if ($fh !== false) {
            $GLOBALS['__tinker_tr_fh'] = $fh;
        }
    }
    return $GLOBALS['__tinker_tr_fh'];
}

function _tinker_tr_flush() {
    if ($GLOBALS['__tinker_tr_lc'] > 0 && $GLOBALS['__tinker_tr_lk'] !== '') {
        $fh = _tinker_tr_open();
        if ($fh && $GLOBALS['__tinker_tr_cnt'] < 220) {
            $GLOBALS['__tinker_tr_cnt']++;
            @fwrite($fh, json_encode(['ev' => 'loop', 'msg' => $GLOBALS['__tinker_tr_lk'], 'count' => $GLOBALS['__tinker_tr_lc']], JSON_UNESCAPED_SLASHES) . "\n");
            @fflush($fh);
        }
    }
    $GLOBALS['__tinker_tr_lk'] = '';
    $GLOBALS['__tinker_tr_lc'] = 0;
}

function _tinker_tr($ev, $msg) {
    _tinker_tr_flush();
    $fh = _tinker_tr_open();
    if (!$fh || $GLOBALS['__tinker_tr_cnt'] >= 220) {
        return;
    }
    $GLOBALS['__tinker_tr_cnt']++;
    @fwrite($fh, json_encode(['ev' => $ev, 'msg' => substr((string)$msg, 0, 120)], JSON_UNESCAPED_SLASHES) . "\n");
    @fflush($fh);
}

function _tinker_tr_loop($hdr) {
    if ($GLOBALS['__tinker_tr_lk'] === $hdr) {
        $GLOBALS['__tinker_tr_lc']++;
        return;
    }
    _tinker_tr_flush();
    $GLOBALS['__tinker_tr_lk'] = $hdr;
    $GLOBALS['__tinker_tr_lc'] = 1;
}

register_shutdown_function('_tinker_tr_flush');
'''

_PHP_INSTR_SCRIPT = r'''<?php
$root = realpath($argv[1]);
$it = new RecursiveIteratorIterator(new RecursiveDirectoryIterator($root));
foreach ($it as $finfo) {
    if (!$finfo->isFile() || $finfo->getExtension() !== 'php') continue;
    $path = $finfo->getRealPath();
    $base = basename($path);
    if (strpos($base, '_tinker_') === 0 || strpos($base, '__wave30b_') === 0 || strpos($base, '__tinker_') === 0) continue;
    $rel = ltrim(substr($path, strlen($root)), DIRECTORY_SEPARATOR);
    $src = file_get_contents($path);
    $tokens = @token_get_all($src);
    if (!is_array($tokens)) continue;

    $out = '';
    $n = count($tokens);
    $curClass = '';
    $braceDepth = 0;
    $classDepth = -1;
    $pendingKind = null;
    $pendingLabel = '';
    $parenDepth = 0;
    $sawParen = false;

    for ($i = 0; $i < $n; $i++) {
        $tok = $tokens[$i];
        $isArr = is_array($tok);
        $id = $isArr ? $tok[0] : null;
        $text = $isArr ? $tok[1] : $tok;
        $line = $isArr ? $tok[2] : 0;

        if ($id === T_CLASS || $id === T_TRAIT) {
            // Find next T_STRING
            for ($j = $i + 1; $j < min($n, $i + 6); $j++) {
                if (is_array($tokens[$j]) && $tokens[$j][0] === T_STRING) {
                    $curClass = $tokens[$j][1];
                    $classDepth = $braceDepth + 1;
                    break;
                }
            }
        } elseif ($id === T_FUNCTION && $pendingKind === null) {
            $fname = '';
            for ($j = $i + 1; $j < min($n, $i + 6); $j++) {
                if (is_array($tokens[$j]) && $tokens[$j][0] === T_STRING) {
                    $fname = $tokens[$j][1];
                    break;
                }
                if ($tokens[$j] === '(') break;
            }
            if ($fname !== '') {
                $pendingKind = 'enter';
                $pendingLabel = ($curClass !== '' ? ($curClass . '::' . $fname) : $fname);
                $parenDepth = 0;
                $sawParen = false;
            }
        } elseif (($id === T_FOREACH || $id === T_FOR || $id === T_WHILE) && $pendingKind === null) {
            $pendingKind = 'loop';
            $pendingLabel = "$rel:L$line";
            $parenDepth = 0;
            $sawParen = false;
        } elseif (($id === T_IF || $id === T_ELSEIF) && $pendingKind === null) {
            $pendingKind = 'branch';
            $pendingLabel = "if $rel:L$line";
            $parenDepth = 0;
            $sawParen = false;
        }

        if ($pendingKind !== null) {
            if ($text === '(') {
                $parenDepth++;
                $sawParen = true;
            } elseif ($text === ')') {
                $parenDepth = max(0, $parenDepth - 1);
            } elseif ($text === ';' && $parenDepth === 0) {
                // Abstract method or single-statement if/for without braces
                $pendingKind = null;
            } elseif ($text === ':' && $parenDepth === 0 && $pendingKind !== 'enter') {
                // Alternative syntax if (...): ... endif;
                $pendingKind = null;
            } elseif ($text === '{' && $parenDepth === 0 && $sawParen) {
                $braceDepth++;
                $lbl = addslashes($pendingLabel);
                if ($pendingKind === 'enter') {
                    $out .= "{ \\_tinker_tr('enter', '$lbl');";
                } elseif ($pendingKind === 'loop') {
                    $out .= "{ \\_tinker_tr_loop('$lbl');";
                } elseif ($pendingKind === 'branch') {
                    $out .= "{ \\_tinker_tr('branch', '$lbl');";
                }
                $pendingKind = null;
                continue;
            }
        }

        if ($text === '{' || $id === T_CURLY_OPEN || $id === T_DOLLAR_OPEN_CURLY_BRACES) {
            $braceDepth++;
        } elseif ($text === '}') {
            if ($braceDepth === $classDepth) {
                $curClass = '';
                $classDepth = -1;
            }
            $braceDepth = max(0, $braceDepth - 1);
        }
        $out .= $text;
    }
    file_put_contents($path, $out);
}
'''


_LUA_TRACE_PRELOAD = r'''
local _trace_path = os.getenv("TINKER_TRACE_FILE")
if not _trace_path or _trace_path == "" then return end
local _fh = io.open(_trace_path, "a")
if not _fh then return end

local _events = 0
local _max_events = 220
local _in_hook = false
local _stack = {}

local function _jstr(s)
  s = tostring(s or "")
  if #s > 120 then s = s:sub(1, 117) .. "..." end
  s = s:gsub("\\", "\\\\"):gsub('"', '\\"'):gsub("\n", "\\n"):gsub("\r", "\\r"):gsub("\t", "\\t")
       :gsub("[%z\1-\31]", " ")
  return '"' .. s .. '"'
end

local function _emit(ev, msg)
  if _events >= _max_events then return end
  _events = _events + 1
  _fh:write('{"ev":' .. _jstr(ev) .. ',"msg":' .. _jstr(msg) .. '}\n')
  _fh:flush()
end

local function _fmt(v)
  local t = type(v)
  if t == "nil" then return "nil" end
  if t == "boolean" then return v and "true" or "false" end
  if t == "number" then return tostring(v) end
  if t == "string" then
    local s = v:gsub("\n", "\\n")
    if #s > 24 then s = s:sub(1, 21) .. "..." end
    return '"' .. s .. '"'
  end
  if t == "table" then return "tbl#" .. tostring(#v) end
  return t
end

local function _hook(ev)
  if _in_hook or _events >= _max_events then return end
  _in_hook = true
  local info = debug.getinfo(2, "nSur")
  if info then
    local src = info.short_src or ""
    if src ~= "[C]" and src:sub(1, 1) ~= "[" and not src:find("_tinker_lua_", 1, true) then
      local name = info.name or ("L" .. tostring(info.linedefined or 0))
      if name ~= "" and name ~= "?" then
        if ev == "call" then
          local args = {}
          local np = info.nparams or 0
          for i = 1, math.min(np, 4) do
            local ln, lv = debug.getlocal(2, i)
            if ln and ln ~= "self" then
              args[#args + 1] = ln .. "=" .. _fmt(lv)
            end
          end
          local label = src .. ":" .. name .. "(" .. table.concat(args, ", ") .. ")"
          _stack[#_stack + 1] = src .. ":" .. name
          _emit("enter", label)
        elseif ev == "return" then
          local key = table.remove(_stack)
          if key and info.ntransfer and info.ntransfer > 0 then
            local _, rv = debug.getlocal(2, info.ftransfer)
            _emit("ret", key .. " -> " .. _fmt(rv))
          end
        end
      end
    end
  end
  _in_hook = false
end

debug.sethook(_hook, "cr")
'''


_PROLOG_TRACE_PRELOAD = r'''
:- dynamic tinker_pl_stream/1.
:- dynamic tinker_pl_workdir/1.

tinker_pl_init :-
    working_directory(WD, WD),
    retractall(tinker_pl_workdir(_)),
    asserta(tinker_pl_workdir(WD)),
    nb_setval(tinker_pl_cnt, 0),
    ( getenv('TINKER_TRACE_FILE', Path), Path \== '' ->
        open(Path, append, S, [encoding(utf8)]),
        retractall(tinker_pl_stream(_)),
        asserta(tinker_pl_stream(S))
    ; true ).

tinker_pl_close :-
    ( retract(tinker_pl_stream(S)) -> catch(close(S), _, true) ; true ).

tinker_pl_is_user_goal(Goal) :-
    strip_module(Goal, Mod, Plain),
    \+ atom_concat('$', _, Mod),
    Mod \== system,
    Mod \== prolog,
    Mod \== prolog_stack,
    Mod \== lists,
    Mod \== apply,
    Mod \== option,
    Mod \== json,
    Mod \== http_json,
    functor(Plain, Name, _),
    \+ atom_concat('tinker_pl_', _, Name),
    \+ memberchk(Name, [main, halt, format, write, writeln, nl, json_write, json_write_dict, atom_json_dict, true, fail, ',', ';', '->', '\\+', call, catch, setup_call_cleanup, call_cleanup]),
    ( predicate_property(Goal, file(F)),
      tinker_pl_workdir(WD),
      sub_atom(F, 0, _, _, WD)
    -> true
    ; Mod == user, \+ predicate_property(Goal, built_in), \+ predicate_property(Goal, imported_from(_))
    ).

user:prolog_trace_interception(Port, Frame, _Choice, continue) :-
    ( Port == call ; Port == exit ; Port == fail ),
    tinker_pl_stream(S),
    nb_getval(tinker_pl_cnt, C),
    ( C >= 220 ->
        notrace
    ; prolog_frame_attribute(Frame, goal, Goal),
      tinker_pl_is_user_goal(Goal) ->
        C1 is C + 1,
        nb_setval(tinker_pl_cnt, C1),
        strip_module(Goal, Mod, Plain),
        catch((
            with_output_to(string(GS), write_term(Plain, [max_depth(4), quoted(true), numbervars(true)])),
            ( Mod == user -> Label = GS ; format(string(Label), '~w:~w', [Mod, GS]) ),
            string_length(Label, Len),
            ( Len > 110 -> sub_string(Label, 0, 107, _, Pre), string_concat(Pre, '...', Clipped) ; Clipped = Label ),
            format(S, '~w ~w~n', [Port, Clipped]),
            flush_output(S)
        ), _, true)
    ; true ),
    !.
user:prolog_trace_interception(_, _, _, continue).

tinker_pl_run(Goal) :-
    tinker_pl_init,
    leash(-all),
    call_cleanup((trace, call(Goal)), (notrace, tinker_pl_close)).
'''.strip() + "\n"


_ERLANG_TRACE_MODULE = r'''
-module(tinker_erl_trace).
-export([start/1, stop/0]).

start(Mods) ->
    Path = os:getenv("TINKER_TRACE_FILE"),
    case Path of
        false -> ok;
        "" -> ok;
        _ ->
            {ok, Fd} = file:open(Path, [append, {encoding, utf8}]),
            register(tinker_erl_tr_fd, spawn(fun() -> fd_loop(Fd) end)),
            Handler = fun(Msg, Cnt) ->
                if Cnt >= 150 ->
                    catch dbg:stop(),
                    Cnt;
                true ->
                    case format_msg(Msg) of
                        skip -> Cnt;
                        Line ->
                            catch (tinker_erl_tr_fd ! {write, Line}),
                            Cnt + 1
                    end
                end
            end,
            dbg:tracer(process, {Handler, 0}),
            dbg:p(all, [c]),
            lists:foreach(fun(M) ->
                catch code:ensure_loaded(M),
                catch dbg:tp(M, '_', [{'_', [], [{return_trace}]}])
            end, Mods),
            ok
    end.

stop() ->
    catch dbg:stop(),
    timer:sleep(15),
    case whereis(tinker_erl_tr_fd) of
        undefined -> ok;
        Pid ->
            Ref = make_ref(),
            Pid ! {flush, self(), Ref},
            receive {flushed, Ref} -> ok after 300 -> ok end
    end.

fd_loop(Fd) ->
    receive
        {write, Line} ->
            io:put_chars(Fd, Line),
            fd_loop(Fd);
        {flush, From, Ref} ->
            file:sync(Fd),
            file:close(Fd),
            From ! {flushed, Ref},
            ok
    end.

format_msg({trace, _, call, {M, F, Args}}) ->
    A = clip(lists:flatten(io_lib:format("~0P", [Args, 5])), 80),
    lists:flatten(io_lib:format("call ~p:~p(~s)~n", [M, F, A]));
format_msg({trace, _, return_from, {M, F, Arity}, Ret}) ->
    R = clip(lists:flatten(io_lib:format("~0P", [Ret, 5])), 72),
    lists:flatten(io_lib:format("ret ~p:~p/~p -> ~s~n", [M, F, Arity, R]));
format_msg(_) ->
    skip.

clip(S, Max) when length(S) > Max ->
    lists:sublist(S, Max - 3) ++ "...";
clip(S, _) ->
    S.
'''.strip() + "\n"


_JS_TRACE_PRELOAD = r'''
"use strict";
const fs = require("fs");
const tracePath = process.env.TINKER_TRACE_FILE || "";
let count = 0;
const MAX = 220;
let lastLoop = "";
let lastLoopCnt = 0;

function flushLoop() {
  if (lastLoop && lastLoopCnt > 0 && tracePath && count < MAX) {
    count++;
    try {
      fs.appendFileSync(tracePath, JSON.stringify({ ev: "loop", msg: lastLoop, count: lastLoopCnt }) + "\n");
    } catch (_) {}
  }
  lastLoop = "";
  lastLoopCnt = 0;
}

globalThis.__ttr = function(ev, msg) {
  flushLoop();
  if (!tracePath || count >= MAX) return;
  count++;
  try {
    fs.appendFileSync(tracePath, JSON.stringify({ ev: String(ev), msg: String(msg).slice(0, 120) }) + "\n");
  } catch (_) {}
};

globalThis.__ttr_loop = function(hdr) {
  if (lastLoop === hdr) {
    lastLoopCnt++;
    return;
  }
  flushLoop();
  lastLoop = hdr;
  lastLoopCnt = 1;
};

process.on("exit", flushLoop);
'''.strip() + "\n"


_OCAML_TRACE_ML = r'''
let _tr_cnt = ref 0
let _tr_ch =
  match Sys.getenv_opt "TINKER_TRACE_FILE" with
  | Some p when p <> "" ->
      (try Some (open_out_gen [Open_append; Open_creat; Open_text] 0o644 p) with _ -> None)
  | _ -> None

let enter name =
  if !_tr_cnt < 220 then begin
    incr _tr_cnt;
    match _tr_ch with
    | Some ch ->
        output_string ch ("call " ^ name ^ "\n");
        flush ch
    | None -> ()
  end
'''.strip() + "\n"


_FORTH_TRACE_FS = r'''
0 value __tr_fd
0 value __tr_cnt

: __tr_init ( -- )
  s" TINKER_TRACE_FILE" getenv dup 0> if
    w/o create-file 0= if to __tr_fd else drop then
  else
    2drop
  then ;

__tr_init

: __tr ( addr u -- )
  __tr_fd 0= if 2drop exit then
  __tr_cnt 220 >= if 2drop exit then
  __tr_cnt 1+ to __tr_cnt
  s" call " __tr_fd write-file drop
  __tr_fd write-file drop
  s"  [depth=" __tr_fd write-file drop
  depth s>d <# #s #> __tr_fd write-file drop
  depth 0> if
    s"  top=" __tr_fd write-file drop
    dup s>d tuck dabs <# #s rot sign #> __tr_fd write-file drop
  then
  s" ]" __tr_fd write-line drop
  __tr_fd flush-file drop ;
'''.strip() + "\n"


# ---------------------------------------------------------------------------
# Lightweight Lexical Instrumentors (JS, OCaml, Forth, Verilog)
# ---------------------------------------------------------------------------

_JS_NON_FN = frozenset({
    "if", "else", "for", "while", "switch", "catch", "try", "finally",
    "do", "return", "throw", "new", "typeof", "delete", "void", "await",
    "yield", "case", "default", "class", "extends", "import", "export",
})


def _scan_js_tokens(source: str) -> list[tuple[str, int, int]]:
    n = len(source)
    i = 0
    tokens: list[tuple[str, int, int]] = []
    prev_sig = ""
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    i += 2
                    break
                i += 1
            continue
        # Regex literal heuristic
        if ch == "/" and prev_sig in ("", "(", "[", "{", ",", "=", ":", ";", "!", "?", "&", "|", "return", "=>"):
            j = i + 1
            in_cls = False
            ok = False
            while j < n and source[j] != "\n":
                if source[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if source[j] == "[":
                    in_cls = True
                elif source[j] == "]":
                    in_cls = False
                elif source[j] == "/" and not in_cls:
                    j += 1
                    while j < n and source[j].isalpha():
                        j += 1
                    ok = True
                    break
                j += 1
            if ok:
                i = j
                prev_sig = "regex"
                continue
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if source[i] == q:
                    i += 1
                    break
                i += 1
            prev_sig = "str"
            continue
        if ch == "`":
            i += 1
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if source[i] == "`":
                    i += 1
                    break
                i += 1
            prev_sig = "str"
            continue
        if ch == "{":
            tokens.append(("brace_open", i, i + 1))
            prev_sig = "{"
            i += 1
            continue
        if ch == "}":
            tokens.append(("brace_close", i, i + 1))
            prev_sig = "}"
            i += 1
            continue
        if ch == "(":
            tokens.append(("paren_open", i, i + 1))
            prev_sig = "("
            i += 1
            continue
        if ch == ")":
            tokens.append(("paren_close", i, i + 1))
            prev_sig = ")"
            i += 1
            continue
        if ch == ";":
            tokens.append(("semi", i, i + 1))
            prev_sig = ";"
            i += 1
            continue
        if ch == "=" and nxt == ">":
            prev_sig = "=>"
            i += 2
            continue
        if ch.isalpha() or ch == "_" or ch == "$":
            j = i + 1
            while j < n and (source[j].isalnum() or source[j] in ("_", "$")):
                j += 1
            prev_sig = source[i:j]
            i = j
            continue
        if not ch.isspace():
            prev_sig = ch
        i += 1
    return tokens


def instrument_js_source(source: str, rel_path: str, *, include_branches: bool = True) -> str:
    tokens = _scan_js_tokens(source)
    insertions: list[tuple[int, str]] = []
    paren_depth = 0
    prev_delim = -1
    line_offsets = [0]
    for idx, ch in enumerate(source):
        if ch == "\n":
            line_offsets.append(idx + 1)

    def _lineno(pos: int) -> int:
        lo, hi = 0, len(line_offsets) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if line_offsets[mid] <= pos:
                lo = mid + 1
            else:
                hi = mid - 1
        return hi + 1

    for kind, start, end in tokens:
        if kind == "paren_open":
            paren_depth += 1
            continue
        if kind == "paren_close":
            paren_depth = max(0, paren_depth - 1)
            continue
        if kind == "brace_open":
            if paren_depth > 0:
                prev_delim = start
                continue
            hdr = ml_tracers._header_before_brace(source, start, prev_delim).strip()
            ln = _lineno(start)
            if not hdr or hdr.endswith(("=", ",", "(", "[", "?", ":", "return", "class")) or re.search(r"\bclass\b", hdr):
                prev_delim = start
                continue
            # Arrow function: `(...) => {` or `x => {`
            if hdr.endswith("=>"):
                m_var = re.search(r"(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=", hdr)
                if m_var:
                    insertions.append((end, f' globalThis.__ttr&&globalThis.__ttr("enter",{json.dumps(f"{rel_path}:{m_var.group(1)}")});'))
                prev_delim = start
                continue
            paren = ml_tracers._extract_balanced_parens_from_end(hdr)
            if paren is not None:
                before_p, inside_p = paren
                if include_branches and re.search(r"(?:^|\b)else\s+if\s*$", before_p):
                    insertions.append((end, f' globalThis.__ttr&&globalThis.__ttr("branch",{json.dumps(f"else if {rel_path}:L{ln}")});'))
                elif include_branches and re.search(r"(?:^|\b)if\s*$", before_p):
                    insertions.append((end, f' globalThis.__ttr&&globalThis.__ttr("branch",{json.dumps(f"if {rel_path}:L{ln}")});'))
                elif include_branches and re.search(r"(?:^|\b)(?:for|while)\s*$", before_p):
                    insertions.append((end, f' globalThis.__ttr_loop&&globalThis.__ttr_loop({json.dumps(f"{rel_path}:L{ln}")});'))
                elif re.search(r"(?:^|\b)function\*?\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*$", before_p):
                    m_fn = re.search(r"function\*?\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*$", before_p)
                    assert m_fn is not None
                    insertions.append((end, f' globalThis.__ttr&&globalThis.__ttr("enter",{json.dumps(f"{rel_path}:{m_fn.group(1)}")});'))
                elif re.search(r"([A-Za-z_$][A-Za-z0-9_$.]*)\s*=\s*(?:async\s+)?function\*?\s*$", before_p):
                    m_afn = re.search(r"([A-Za-z_$][A-Za-z0-9_$.]*)\s*=\s*(?:async\s+)?function\*?\s*$", before_p)
                    assert m_afn is not None
                    lbl = m_afn.group(1).split(".")[-1]
                    insertions.append((end, f' globalThis.__ttr&&globalThis.__ttr("enter",{json.dumps(f"{rel_path}:{lbl}")});'))
                elif re.search(r"([A-Za-z_$][A-Za-z0-9_$]*)\s*:\s*(?:async\s+)?function\*?\s*$", before_p):
                    m_pfn = re.search(r"([A-Za-z_$][A-Za-z0-9_$]*)\s*:\s*(?:async\s+)?function\*?\s*$", before_p)
                    assert m_pfn is not None
                    insertions.append((end, f' globalThis.__ttr&&globalThis.__ttr("enter",{json.dumps(f"{rel_path}:{m_pfn.group(1)}")});'))
                else:
                    # Class/object method: `foo(...) {` (skip constructors to avoid `super()` ordering issues!)
                    m_meth = re.search(r"(?:^|\s)([A-Za-z_$][A-Za-z0-9_$]*)\s*$", before_p)
                    if m_meth and m_meth.group(1) not in _JS_NON_FN and m_meth.group(1) != "constructor":
                        # Exclude `foo(x) {` inside control/switch/catch/try or `a.b(...)`
                        if not re.search(r"[.)\]]\s*$", before_p[: m_meth.start()]):
                            insertions.append((end, f' globalThis.__ttr&&globalThis.__ttr("enter",{json.dumps(f"{rel_path}:{m_meth.group(1)}")});'))
            prev_delim = start
        elif kind in ("brace_close", "semi"):
            if paren_depth == 0:
                prev_delim = start
    return ml_tracers._apply_insertions(source, insertions)


def instrument_ocaml_source(source: str, mod_name: str) -> str:
    """Instrument OCaml function definitions (top-level and inside modules/functors)."""
    out_lines: list[str] = []
    fn_re = re.compile(
        r"^(\s*let(?:\s+rec)?\s+([a-z_][A-Za-z0-9_']*)\s+([^=\n]+?)\s*=)(.*)$"
    )
    fn_match_re = re.compile(
        r"^(\s*let(?:\s+rec)?\s+([a-z_][A-Za-z0-9_']*)\s*)=\s*function\s*$"
    )
    in_comment = 0
    for line in source.splitlines():
        opens = line.count("(*")
        closes = line.count("*)")
        if in_comment > 0 or opens > closes:
            in_comment = max(0, in_comment + opens - closes)
            out_lines.append(line)
            continue
        m_fun = fn_match_re.match(line)
        if m_fun:
            fname = m_fun.group(2)
            label = f"{mod_name}.{fname}" if mod_name else fname
            out_lines.append(f'{m_fun.group(1)} __ttr_x = Tinker_trace.enter "{label}"; match __ttr_x with')
            continue
        m = fn_re.match(line)
        if m:
            lhs, fname, args_part, rhs = m.group(1), m.group(2), m.group(3).strip(), m.group(4)
            # Skip optional default args `?(x = ...)` (where the matched `=` is inside parens!),
            # type annotations `: t`, `let () =`, `in` expressions, module/functor defs.
            if (
                fname != "_"
                and "(" not in args_part
                and "?" not in args_part
                and not args_part.startswith(":")
                and not args_part.startswith("=")
                and "module" not in args_part
                and not re.search(r"\bin\b", rhs)
                and not rhs.strip().startswith(("struct", "functor", "{", "|", "function", "fun "))
            ):
                label = f"{mod_name}.{fname}" if mod_name else fname
                if rhs.strip():
                    out_lines.append(f'{lhs} (Tinker_trace.enter "{label}"; ({rhs.strip()}))')
                else:
                    out_lines.append(f'{lhs} Tinker_trace.enter "{label}";')
                continue
        out_lines.append(line)
    return "\n".join(out_lines) + "\n"


def instrument_forth_source(source: str) -> str:
    """Insert stack-neutral `s" word" __tr ` right after top-level `: word ` definitions."""
    out_lines: list[str] = []
    def_re = re.compile(r"^(\s*:\s+)([^\s\\\"()]+)(\s*)(.*)$")
    for line in source.splitlines():
        s = line.lstrip()
        if s.startswith("\\") or s.startswith("("):
            out_lines.append(line)
            continue
        m = def_re.match(line)
        if m:
            prefix, wname, sp, rest = m.group(1), m.group(2), m.group(3), m.group(4)
            if (
                '"' not in wname
                and "immediate" not in rest.lower()
                and "does>" not in rest.lower()
                and "[" not in rest
                and "create" not in rest.lower()
                and not wname.startswith("__tr")
            ):
                sep = sp if sp else " "
                m_sc = re.match(r"^(\([^)]*\)\s*)(.*)$", rest)
                if m_sc:
                    out_lines.append(f'{prefix}{wname}{sep}{m_sc.group(1)}s" {wname}" __tr {m_sc.group(2)}')
                else:
                    out_lines.append(f'{prefix}{wname}{sep}s" {wname}" __tr {rest}')
                continue
        out_lines.append(line)
    return "\n".join(out_lines) + "\n"


def instrument_verilog_tb(source: str) -> str:
    """Inject a lightweight cycle/checkpoint monitor into a Verilog testbench `tb.v`."""
    # Find clock signal name if present (clk / clock / i_clk / CLK)
    m_clk = re.search(r"\breg\s+(?:\[[^\]]+\]\s*)?(clk|clock|i_clk|CLK|sys_clk)\b", source)
    # Find scalar/vector reg/wire signals declared in testbench to sample (up to 4)
    sigs = re.findall(r"\b(?:reg|wire)\s+(?:\[[^\]]+\]\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*;", source)
    clk_name = m_clk.group(1) if m_clk else None
    sample_sigs = [s for s in sigs if s != clk_name and not s.startswith("__ttr")][:4]

    # Insert monitor block right before `endmodule` of the last module (testbench)
    idx = source.rfind("endmodule")
    if idx < 0:
        return source
    if clk_name and sample_sigs:
        fmt_parts = " ".join(f"{s}=%0h" for s in sample_sigs)
        arg_parts = ", ".join(sample_sigs)
        mon = (
            "\n  integer __ttr_fd, __ttr_cnt;\n"
            "  initial begin\n"
            "    __ttr_cnt = 0;\n"
            "    __ttr_fd = $fopen(\"__tinker_v_trace.log\", \"w\");\n"
            "  end\n"
            f"  always @(posedge {clk_name}) begin\n"
            "    if (__ttr_fd != 0 && __ttr_cnt < 120) begin\n"
            "      __ttr_cnt = __ttr_cnt + 1;\n"
            f"      $fdisplay(__ttr_fd, \"sig t=%0t {fmt_parts}\", $time, {arg_parts});\n"
            "    end\n"
            "  end\n"
        )
    elif sample_sigs:
        fmt_parts = " ".join(f"{s}=%0h" for s in sample_sigs)
        arg_parts = ", ".join(sample_sigs)
        mon = (
            "\n  integer __ttr_fd;\n"
            "  initial begin\n"
            "    __ttr_fd = $fopen(\"__tinker_v_trace.log\", \"w\");\n"
            f"    if (__ttr_fd != 0) $fmonitor(__ttr_fd, \"sig t=%0t {fmt_parts}\", $time, {arg_parts});\n"
            "  end\n"
        )
    else:
        return source
    return source[:idx] + mon + source[idx:]


# ---------------------------------------------------------------------------
# Wave 33 Bridge Side-Effect Tool Call Trace Helper
# ---------------------------------------------------------------------------

def extract_bridge_tool_trace(row: Mapping[str, Any]) -> list[str]:
    """Extract chronological side-effect tool call events from Wave 33 Bridge messages.

    Strictly excludes final completion JSON and bulky `code.load` contents.
    """
    lines: list[str] = []
    msgs = row.get("messages") or []
    tool_results: dict[str, str] = {}
    for m in msgs:
        if m.get("role") == "tool" and m.get("tool_call_id"):
            c = str(m.get("content") or "").strip()
            tool_results[str(m["tool_call_id"])] = c

    for m in msgs:
        if m.get("role") != "assistant":
            continue
        tcs = m.get("tool_calls") or []
        for tc in tcs:
            if not isinstance(tc, Mapping):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
            name = str(fn.get("name") or tc.get("name") or "")
            if not name or name == "code.load":
                continue
            args_raw = str(fn.get("arguments") or "")
            tcid = str(tc.get("id") or "")
            res_raw = tool_results.get(tcid, "")
            # Compact arguments & result
            try:
                ao = json.loads(args_raw)
                args_s = json.dumps(ao, separators=(",", ":"), ensure_ascii=False)
            except Exception:
                args_s = args_raw
            if len(args_s) > 72:
                args_s = args_s[:69] + "..."
            res_s = " ".join(res_raw.split())
            if len(res_s) > 56:
                res_s = res_s[:53] + "..."
            if res_s:
                lines.append(f"io {name}({args_s}) -> {res_s}")
            else:
                lines.append(f"io {name}({args_s})")
    return lines


# ---------------------------------------------------------------------------
# Per-Language Execution Tracers (Waves 30-39 `exec_json`)
# ---------------------------------------------------------------------------

def _detect_wave30_entry(lang: str, files: Mapping[str, str]) -> str:
    keys = sorted(files.keys())
    if lang == "python":
        for cand in ("driver.py", "main.py"):
            if cand in files:
                return cand
        return next((k for k in keys if k.endswith(".py") and "/" not in k), keys[0])
    if lang == "go":
        for k in keys:
            if k.endswith(".go") and "package main" in files[k]:
                return k
        return "main.go"
    if lang == "java":
        for k in keys:
            if k.endswith(".java") and "public static void main" in files[k]:
                return k
        return next((k for k in keys if k.endswith(".java")), "Main.java")
    if lang == "rust":
        if "src/main.rs" in files:
            return "src/main.rs"
        return next((k for k in keys if k.endswith("main.rs")), "main.rs")
    if lang == "cpp":
        if "main.cpp" in files:
            return "main.cpp"
        return next((k for k in keys if k.endswith(".cpp")), "main.cpp")
    if lang == "typescript":
        for cand in ("driver.ts", "main.ts"):
            if cand in files:
                return cand
        return next((k for k in keys if k.endswith(".ts") and not k.endswith(".d.ts")), "driver.ts")
    return ""


def _trace_python_workspace(
    wdir: Path,
    entry_script: str,
    args: Sequence[str],
    env: dict[str, str],
    timeout_s: float,
) -> list[str]:
    trace_file = wdir / "__tinker_trace.jsonl"
    runner = wdir / "_tinker_py_run.py"
    runner.write_text(_PY_TRACE_RUNNER, encoding="utf-8")
    renv = dict(env)
    renv["TINKER_TRACE_FILE"] = str(trace_file)
    run_cmd([sys.executable, "-B", str(runner), entry_script, *args], cwd=wdir, env=renv, timeout_s=timeout_s)
    if trace_file.is_file():
        return parse_jsonl_trace_lines(trace_file.read_text(encoding="utf-8", errors="replace"))
    return []


def _trace_ruby_workspace(
    wdir: Path,
    cmd_args: Sequence[str],
    env: dict[str, str],
    timeout_s: float,
    stdin_text: str | None = None,
) -> list[str]:
    trace_file = wdir / "__tinker_trace.jsonl"
    preload = wdir / "_tinker_rb_trace.rb"
    preload.write_text(_RUBY_TRACE_PRELOAD, encoding="utf-8")
    renv = dict(env)
    renv["TINKER_TRACE_FILE"] = str(trace_file)
    inc = [f"-I{wdir}"]
    for sub in ("lib", "src"):
        if (wdir / sub).is_dir():
            inc.append(f"-I{wdir / sub}")
    cmd = ["ruby", "-EUTF-8:UTF-8", *inc, "-r", str(preload), *cmd_args]
    run_cmd(cmd, cwd=wdir, env=renv, timeout_s=timeout_s, stdin_text=stdin_text)
    if trace_file.is_file():
        return parse_jsonl_trace_lines(trace_file.read_text(encoding="utf-8", errors="replace"))
    return []


def _trace_php_workspace(
    wdir: Path,
    cmd_args: Sequence[str],
    env: dict[str, str],
    timeout_s: float,
    stdin_text: str | None = None,
) -> list[str]:
    trace_file = wdir / "__tinker_trace.jsonl"
    prepend = wdir / "_tinker_php_rt.php"
    prepend.write_text(_PHP_TRACE_PREPEND, encoding="utf-8")
    instr = wdir / "_tinker_php_instr.php"
    instr.write_text(_PHP_INSTR_SCRIPT, encoding="utf-8")
    run_cmd(["php", str(instr), str(wdir)], cwd=wdir, env=env, timeout_s=4.0)
    renv = dict(env)
    renv["TINKER_TRACE_FILE"] = str(trace_file)
    inc_parts = [".", str(wdir)]
    for sub in ("src", "lib"):
        if (wdir / sub).is_dir():
            inc_parts.append(str(wdir / sub))
    cmd = [
        "php",
        "-d", "display_errors=stderr",
        "-d", f"include_path={':'.join(inc_parts)}",
        "-d", f"auto_prepend_file={prepend}",
        *cmd_args,
    ]
    run_cmd(cmd, cwd=wdir, env=renv, timeout_s=timeout_s, stdin_text=stdin_text)
    if trace_file.is_file():
        return parse_jsonl_trace_lines(trace_file.read_text(encoding="utf-8", errors="replace"))
    return []


def _trace_go_workspace(
    wdir: Path,
    build_target: str,
    run_args: Sequence[str],
    env: dict[str, str],
    timeout_s: float,
    stdin_text: str | None = None,
) -> list[str]:
    if not (wdir / "go.mod").is_file():
        files_map = {
            str(p.relative_to(wdir)): p.read_text(encoding="utf-8", errors="replace")
            for p in wdir.rglob("*.go")
        }
        mod_name = _infer_go_module_name(files_map) if files_map else "tinkerwork"
        (wdir / "go.mod").write_text(f"module {mod_name}\n\ngo 1.24\n", encoding="utf-8")
    instr_bin = ensure_go_instrumentor(env)
    run_cmd([str(instr_bin), str(wdir)], cwd=wdir, env=env, timeout_s=4.0)
    bin_path = wdir / "__tinker_go_bin"
    rc, _, _, _ = run_cmd(
        ["go", "build", "-o", str(bin_path), build_target],
        cwd=wdir,
        env=env,
        timeout_s=DEFAULT_COMPILE_TIMEOUT_S,
    )
    if rc != 0 or not bin_path.is_file():
        return []
    trace_file = wdir / "__tinker_trace.jsonl"
    renv = dict(env)
    renv["TINKER_TRACE_FILE"] = str(trace_file)
    run_cmd([str(bin_path), *run_args], cwd=wdir, env=renv, timeout_s=timeout_s, stdin_text=stdin_text)
    if trace_file.is_file():
        return parse_jsonl_trace_lines(trace_file.read_text(encoding="utf-8", errors="replace"))
    return []


_RUST_STD_MODS = frozenset({
    "std", "core", "alloc", "crate", "self", "super", "fmt", "io", "fs", "env",
    "ops", "cmp", "mem", "ptr", "str", "slice", "iter", "vec", "sync", "time",
    "path", "collections", "marker", "convert", "default", "clone", "hash",
    "num", "char", "cell", "rc", "boxed", "borrow", "any", "ffi", "net", "os",
    "process", "thread", "panic", "hint", "intrinsics", "arch", "task", "pin",
    "future", "ascii", "f32", "f64", "i8", "i16", "i32", "i64", "i128", "isize",
    "u8", "u16", "u32", "u64", "u128", "usize", "bool",
})


def _detect_rust_lib_and_crate(files: Mapping[str, str], main_rel: str) -> tuple[str | None, str]:
    """Detect separate Rust library crate root (`lib/lib.rs`, `src/lib.rs`, or `<crate>.rs`)."""
    main_src = files.get(main_rel, "")
    lib_rel: str | None = None
    if "lib/lib.rs" in files:
        lib_rel = "lib/lib.rs"
    elif "src/lib.rs" in files:
        lib_rel = "src/lib.rs"
    else:
        # Check single-dir `<crate>.rs` + `main.rs` where main.rs does NOT declare `mod <crate>;`
        top_rs = [k for k in sorted(files) if k.endswith(".rs") and k != main_rel and "/" not in k]
        for cand in top_rs:
            stem = Path(cand).stem
            if not re.search(rf"\bmod\s+{re.escape(stem)}\s*;", main_src):
                lib_rel = cand
                break
    if lib_rel is None:
        return None, ""
    # Infer crate name from `extern crate X`, `use X::`, or `X::` in main_src
    for pat in (
        r"\bextern\s+crate\s+([a-z][a-z0-9_]*)",
        r"\buse\s+([a-z][a-z0-9_]*)::",
        r"\b([a-z][a-z0-9_]*)::",
    ):
        for m in re.finditer(pat, main_src):
            cand = m.group(1)
            if cand not in _RUST_STD_MODS and not cand.startswith("__tinker"):
                return lib_rel, cand
    stem = Path(lib_rel).stem
    return lib_rel, (stem if stem != "lib" else "osslib")


def _trace_rust_workspace(
    wdir: Path,
    files: Mapping[str, str],
    inv_cmd: str,
    env: dict[str, str],
    timeout_s: float,
) -> list[str]:
    """Instrument and execute Rust workspace (supports Wave 30/34-39 single-file & lib+bin layouts)."""
    main_rel = "src/main.rs" if "src/main.rs" in files else next((k for k in sorted(files) if k.endswith("main.rs")), "main.rs")
    lib_rel, crate_name = _detect_rust_lib_and_crate(files, main_rel)

    def _instrument_rs_tree(root: Path, full: bool, *, skip_lib: bool = False) -> None:
        lib_dir_prefix = (lib_rel.rsplit("/", 1)[0] + "/") if (lib_rel and "/" in lib_rel) else ""
        rs_files = sorted(root.rglob("*.rs"))
        for p in rs_files:
            rel = p.relative_to(root).as_posix()
            is_lib_file = bool(lib_rel and (rel == lib_rel or (lib_dir_prefix and rel.startswith(lib_dir_prefix) and rel != main_rel)))
            if skip_lib and is_lib_file:
                continue
            src = p.read_text(encoding="utf-8", errors="replace")
            src = re.sub(r"#!\[\s*(?:forbid|deny)\s*\([^\]]*\)\s*\]", "", src)
            mod_prefix = rel.replace(".rs", "").replace("/", "::")
            inst = ml_tracers.instrument_rust_source(src, module_prefix=mod_prefix) if full else _instrument_rust_fn_only(src, mod_prefix)
            if rel == main_rel or rel == lib_rel:
                lines = inst.splitlines(keepends=True)
                idx = 0
                while idx < len(lines) and (lines[idx].lstrip().startswith("#![") or not lines[idx].strip() or lines[idx].lstrip().startswith("//")):
                    idx += 1
                inst = "".join(lines[:idx]) + "\n" + ml_tracers.RUST_TRACE_MODULE + "\n" + "".join(lines[idx:])
                if rel == main_rel:
                    inst = re.sub(
                        r"(\bfn\s+main\s*\(\s*\)[^{]*\{)",
                        r"\1 struct __TtrG; impl Drop for __TtrG { fn drop(&mut self) { crate::__tinker_trace::flush(); } } let __ttr_g = __TtrG;",
                        inst,
                        count=1,
                    )
            p.write_text(inst, encoding="utf-8")

    # Always try instrumenting BOTH lib & main first; fall back to fn-only or skip_lib (for strict no_std libs)
    attempts = [(True, False), (False, False)]
    if lib_rel is not None:
        attempts.extend([(True, True), (False, True)])

    for full_mode, skip_lib in attempts:
        write_workspace(wdir, files)
        _instrument_rs_tree(wdir, full=full_mode, skip_lib=skip_lib)
        trace_file = wdir / "__tinker_trace.jsonl"
        if trace_file.exists():
            trace_file.unlink()
        renv = dict(env)
        renv["TINKER_TRACE_FILE"] = str(trace_file)

        if inv_cmd and lib_rel is None:
            parts = inv_cmd.split("&&", 1)
            comp_cmd = parts[0].strip()
            run_part = parts[1].strip() if len(parts) > 1 else "./bin"
            if comp_cmd.startswith("rustc "):
                comp_cmd = "rustc --cap-lints=allow -C opt-level=0 " + comp_cmd[len("rustc "):]
            rc, _, _, _ = run_cmd(comp_cmd, cwd=wdir, env=renv, timeout_s=DEFAULT_COMPILE_TIMEOUT_S, shell=True)
            if rc != 0:
                continue
            run_cmd(run_part, cwd=wdir, env=renv, timeout_s=timeout_s, shell=True)
        else:
            extern_flags: list[str] = []
            if lib_rel is not None:
                lib_src = files[lib_rel]
                cfg_attempts: list[list[str]] = []
                if 'feature = "std"' in lib_src or 'feature="std"' in lib_src:
                    if not skip_lib:
                        cfg_attempts = [['--cfg', 'feature="std"'], []]
                    else:
                        cfg_attempts = [[], ['--cfg', 'feature="std"']]
                else:
                    cfg_attempts = [[]]
                rlib = wdir / f"lib{crate_name}.rlib"
                lib_ok = False
                for cfgs in cfg_attempts:
                    for ed in ("2021", "2018", "2015"):
                        rc, _, _, _ = run_cmd(
                            ["rustc", f"--edition={ed}", "--crate-type=lib", f"--crate-name={crate_name}", "--cap-lints=allow", "-C", "opt-level=0", *cfgs, str(wdir / lib_rel), "-o", str(rlib)],
                            cwd=wdir, env=renv, timeout_s=DEFAULT_COMPILE_TIMEOUT_S,
                        )
                        if rc == 0 and rlib.is_file():
                            lib_ok = True
                            break
                    if lib_ok:
                        break
                if not lib_ok:
                    continue
                extern_flags = ["--extern", f"{crate_name}={rlib}"]

            m_ed = re.search(r"--edition[=\s]+(\d+)", inv_cmd or "")
            main_ed = m_ed.group(1) if m_ed else "2021"
            bin_path = wdir / "__tinker_rs_bin"
            rc, _, _, _ = run_cmd(
                ["rustc", f"--edition={main_ed}", "--cap-lints=allow", "-C", "opt-level=0", *extern_flags, str(wdir / main_rel), "-o", str(bin_path)],
                cwd=wdir, env=renv, timeout_s=DEFAULT_COMPILE_TIMEOUT_S,
            )
            if rc != 0 or not bin_path.is_file():
                continue
            run_args: list[str] = []
            if inv_cmd and "&&" in inv_cmd:
                rp = shlex.split(inv_cmd.split("&&", 1)[1].strip())
                if len(rp) > 1:
                    run_args = rp[1:]
            run_cmd([str(bin_path), *run_args], cwd=wdir, env=renv, timeout_s=timeout_s)

        if trace_file.is_file() and trace_file.stat().st_size > 0:
            lines = parse_jsonl_trace_lines(trace_file.read_text(encoding="utf-8", errors="replace"))
            if len(lines) >= 2:
                return lines
    return []


def _instrument_rust_fn_only(source: str, mod_prefix: str) -> str:
    tokens = ml_tracers._scan_tokens(source, "rust")
    insertions: list[tuple[int, str]] = []
    prev_delim = -1
    brace_depth = 0
    fn_stack: list[int] = []
    for kind, start, end in tokens:
        if kind == "brace_open":
            hdr = ml_tracers._header_before_brace(source, start, prev_delim).strip()
            if not fn_stack and not ml_tracers._RUST_CONST_FN_RE.search(hdr):
                m_fn = ml_tracers._RUST_FN_RE.search(hdr)
                if m_fn and not re.search(r"\b(?:struct|enum|trait|mod|union)\b", hdr[: m_fn.start()]):
                    fn_name = m_fn.group(1)
                    label = f"{mod_prefix}::{fn_name}" if mod_prefix else fn_name
                    insertions.append((end, f' crate::__tinker_trace::enter("{ml_tracers._c_escape(label)}");'))
                    brace_depth += 1
                    fn_stack.append(brace_depth)
                    prev_delim = start
                    continue
            brace_depth += 1
            prev_delim = start
        elif kind == "brace_close":
            if fn_stack and brace_depth == fn_stack[-1]:
                fn_stack.pop()
            brace_depth = max(0, brace_depth - 1)
            prev_delim = start
        elif kind == "semi":
            prev_delim = start
    return ml_tracers._apply_insertions(source, insertions)


def _trace_java_workspace(
    wdir: Path,
    files: Mapping[str, str],
    env: dict[str, str],
    timeout_s: float,
) -> list[str]:
    rt_dir = wdir / "_tinker_rt"
    rt_dir.mkdir(parents=True, exist_ok=True)
    (rt_dir / "__TinkerTrace.java").write_text(ml_tracers.JAVA_TRACE_HELPER_CLASS, encoding="utf-8")

    main_cls = "Main"
    for rel, content in files.items():
        if not rel.endswith(".java"):
            continue
        p = wdir / rel
        p.write_text(ml_tracers.instrument_java_source(content), encoding="utf-8")
        if "public static void main" in content:
            m_pkg = re.search(r"^\s*package\s+([A-Za-z0-9_.]+)\s*;", content, re.M)
            cls_name = Path(rel).stem
            main_cls = f"{m_pkg.group(1)}.{cls_name}" if m_pkg else cls_name

    out_dir = wdir / "__classes"
    out_dir.mkdir(exist_ok=True)
    java_files = sorted(str(p) for p in wdir.rglob("*.java"))
    rc, _, _, _ = run_cmd(
        ["javac", "-Xlint:none", "-d", str(out_dir), *java_files],
        cwd=wdir, env=env, timeout_s=DEFAULT_COMPILE_TIMEOUT_S,
    )
    if rc != 0:
        return []
    trace_file = wdir / "__tinker_trace.jsonl"
    renv = dict(env)
    renv["TINKER_TRACE_FILE"] = str(trace_file)
    run_cmd(["java", "-cp", str(out_dir), main_cls], cwd=wdir, env=renv, timeout_s=timeout_s)
    if trace_file.is_file():
        return parse_jsonl_trace_lines(trace_file.read_text(encoding="utf-8", errors="replace"))
    return []


def _instrument_cpp_safe_loops_branches(source: str, rel_path: str) -> str:
    """Ultra-safe C++ header fallback: trace `if`/`for`/`while` blocks inside non-constexpr headers."""
    tokens = ml_tracers._scan_tokens(source, "cpp")
    insertions: list[tuple[int, str]] = []
    paren_depth = 0
    prev_delim = -1
    for kind, start, end in tokens:
        if kind == "paren_open":
            paren_depth += 1
        elif kind == "paren_close":
            paren_depth = max(0, paren_depth - 1)
        elif kind == "brace_open":
            if paren_depth == 0:
                hdr = ml_tracers._header_before_brace(source, start, prev_delim).strip()
                if "constexpr" not in hdr:
                    paren = ml_tracers._extract_balanced_parens_from_end(hdr)
                    if paren is not None:
                        bp, ip = paren
                        if re.search(r"(?:^|\b)if\s*$", bp):
                            c = ml_tracers._compact_ws(ip, 56)
                            insertions.append((end, f' if (!std::is_constant_evaluated()) __tinker_rt::ev("branch", "if ({ml_tracers._c_escape(c)})");'))
                        elif re.search(r"(?:^|\b)(?:for|while)\s*$", bp):
                            c = ml_tracers._compact_ws(ip, 56)
                            insertions.append((end, f' if (!std::is_constant_evaluated()) __tinker_rt::loop_iter("loop ({ml_tracers._c_escape(c)})");'))
            prev_delim = start
        elif kind in ("brace_close", "semi") and paren_depth == 0:
            prev_delim = start
    return '#include "__tinker_trace.hpp"\n' + ml_tracers._apply_insertions(source, insertions)


def _trace_c_cpp_workspace(
    wdir: Path,
    lang: str,
    files: Mapping[str, str],
    inv_cmd: str,
    env: dict[str, str],
    timeout_s: float,
) -> list[str]:
    is_cpp = lang == "cpp"
    hdr_name = "__tinker_trace.hpp" if is_cpp else "__tinker_trace.h"
    hdr_src = ml_tracers.CPP_TRACE_HEADER if is_cpp else ml_tracers.C_TRACE_HEADER

    # Collect all workspace subdirectories as -I paths (handles include/, src/, third_party/, etc.)
    inc_dirs = [str(wdir)]
    for sub in sorted(p for p in wdir.rglob("*") if p.is_dir()):
        inc_dirs.append(str(sub))
    inc_flags: list[str] = []
    for d in inc_dirs:
        inc_flags.extend(["-I", d])
    inc_shell = " ".join(f"-I {shlex.quote(d)}" for d in inc_dirs)

    src_exts = (".cpp", ".cc", ".cxx") if is_cpp else (".c",)
    hdr_exts = (".h", ".hpp", ".hh")
    modes = ("full_hdr", "safe_hdr", "src_only") if is_cpp else ("src_only",)

    for mode in modes:
        write_workspace(wdir, files)
        (wdir / hdr_name).write_text(hdr_src, encoding="utf-8")
        for rel, content in files.items():
            p = wdir / rel
            if rel.endswith(src_exts):
                inst = ml_tracers.instrument_cpp_source(content) if is_cpp else ml_tracers.instrument_c_source(content)
                p.write_text(inst, encoding="utf-8")
            elif is_cpp and rel.endswith(hdr_exts) and mode != "src_only":
                inst = (
                    ml_tracers.instrument_cpp_source(content)
                    if mode == "full_hdr"
                    else _instrument_cpp_safe_loops_branches(content, rel)
                )
                p.write_text(inst, encoding="utf-8")

        trace_file = wdir / "__tinker_trace.jsonl"
        if trace_file.exists():
            trace_file.unlink()
        renv = dict(env)
        renv["TINKER_TRACE_FILE"] = str(trace_file)

        if inv_cmd:
            parts = inv_cmd.split("&&", 1)
            comp = parts[0].strip()
            run_p = parts[1].strip() if len(parts) > 1 else "./bin"
            if comp.startswith(("gcc ", "g++ ")):
                tok0, rest = comp.split(" ", 1)
                comp = f"{tok0} {inc_shell} {rest}"
            rc, _, _, _ = run_cmd(comp, cwd=wdir, env=renv, timeout_s=DEFAULT_COMPILE_TIMEOUT_S, shell=True)
            if rc != 0:
                continue
            run_cmd(run_p, cwd=wdir, env=renv, timeout_s=timeout_s, shell=True)
        else:
            cpp_srcs = [str(wdir / k) for k in sorted(files) if k.endswith(src_exts)]
            bin_path = wdir / "__tinker_cpp_bin"
            rc, _, _, _ = run_cmd(
                ["g++", "-std=c++20", "-O0", *inc_flags, *cpp_srcs, "-lm", "-pthread", "-o", str(bin_path)],
                cwd=wdir, env=renv, timeout_s=DEFAULT_COMPILE_TIMEOUT_S,
            )
            if rc != 0:
                rc, _, _, _ = run_cmd(
                    ["g++", "-std=c++17", "-O0", *inc_flags, *cpp_srcs, "-lm", "-pthread", "-o", str(bin_path)],
                    cwd=wdir, env=renv, timeout_s=DEFAULT_COMPILE_TIMEOUT_S,
                )
            if rc != 0 or not bin_path.is_file():
                continue
            run_cmd([str(bin_path)], cwd=wdir, env=renv, timeout_s=timeout_s)

        if trace_file.is_file() and trace_file.stat().st_size > 0:
            return parse_jsonl_trace_lines(trace_file.read_text(encoding="utf-8", errors="replace"))
    return []


def _trace_js_ts_workspace(
    wdir: Path,
    lang: str,
    files: Mapping[str, str],
    inv_cmd: str,
    env: dict[str, str],
    timeout_s: float,
) -> list[str]:
    entry_js = "driver.js"
    if lang == "typescript":
        # Ensure ambient node decls if no tsconfig or Wave 30
        if not (wdir / "tsconfig.json").is_file():
            (wdir / "__node_ambient.d.ts").write_text(
                "declare var process: any;\n"
                "declare var global: any;\n"
                "declare var Bun: any;\n"
                "declare var Buffer: any;\n"
                "interface ErrorConstructor { captureStackTrace?(...a: any[]): void; }\n"
                "declare function require(id: string): any;\n"
                "declare module 'fs' { const x: any; export default x; export function readFileSync(...a: any[]): any; export function writeFileSync(...a: any[]): any; export function existsSync(...a: any[]): boolean; export function mkdirSync(...a: any[]): any; }\n"
                "declare module 'node:fs' { const x: any; export default x; export function readFileSync(...a: any[]): any; export function writeFileSync(...a: any[]): any; export function existsSync(...a: any[]): boolean; export function mkdirSync(...a: any[]): any; }\n"
                "declare module 'path' { const x: any; export default x; export function join(...a: any[]): string; export function resolve(...a: any[]): string; }\n"
                "declare module 'node:path' { const x: any; export default x; export function join(...a: any[]): string; export function resolve(...a: any[]): string; }\n"
                "declare module 'node:async_hooks' { export class AsyncLocalStorage<T = any> { getStore(): T | undefined; run<R>(store: T, cb: () => R): R; enterWith(store: T): void; } }\n",
                encoding="utf-8",
            )
            tsconfig = {
                "compilerOptions": {
                    "target": "ES2022",
                    "module": "CommonJS",
                    "moduleResolution": "node",
                    "outDir": "__dist",
                    "esModuleInterop": True,
                    "allowSyntheticDefaultImports": True,
                    "skipLibCheck": True,
                    "strict": False,
                    "noEmitOnError": False,
                    "resolveJsonModule": True,
                    "allowJs": True,
                },
                "include": ["**/*.ts"],
            }
            (wdir / "tsconfig.json").write_text(json.dumps(tsconfig), encoding="utf-8")
            run_cmd([str(TSC_BIN), "-p", str(wdir / "tsconfig.json")], cwd=wdir, env=env, timeout_s=DEFAULT_COMPILE_TIMEOUT_S)
            dist_driver = wdir / "__dist" / "driver.js"
            if dist_driver.is_file():
                entry_js = "__dist/driver.js"
            else:
                cands = sorted(wdir.glob("__dist/**/driver.js"))
                if cands:
                    entry_js = str(cands[0].relative_to(wdir))
                else:
                    return []
        else:
            run_cmd([str(TSC_BIN)], cwd=wdir, env=env, timeout_s=DEFAULT_COMPILE_TIMEOUT_S)
            if inv_cmd and "node " in inv_cmd:
                m_js = re.search(r"node\s+(\S+)", inv_cmd)
                if m_js:
                    entry_js = m_js.group(1)
    else:
        if inv_cmd and "node " in inv_cmd:
            m_js = re.search(r"node\s+(\S+)", inv_cmd)
            if m_js:
                entry_js = m_js.group(1)
        elif "driver.mjs" in files:
            entry_js = "driver.mjs"

    preload = wdir / "_tinker_js_trace.cjs"
    preload.write_text(_JS_TRACE_PRELOAD, encoding="utf-8")
    trace_file = wdir / "__tinker_trace.jsonl"
    renv = dict(env)
    renv["TINKER_TRACE_FILE"] = str(trace_file)

    js_files = [
        p for p in wdir.rglob("*")
        if p.is_file() and p.suffix in (".js", ".mjs", ".cjs") and not p.name.startswith("_tinker_")
    ]
    # Rewrite relative `.ts` extensions in compiled JS (`require("./cac.ts")` -> `require("./cac.js")`)
    originals: dict[Path, str] = {}
    for p in js_files:
        txt = p.read_text(encoding="utf-8", errors="replace")
        if lang == "typescript":
            txt = re.sub(r"""(require\(\s*['"]\.[^'"]+)\.ts(['"]\s*\))""", r"\1.js\2", txt)
            txt = re.sub(r"""(from\s+['"]\.[^'"]+)\.ts(['"])""", r"\1.js\2", txt)
        originals[p] = txt

    for include_branches in (True, False):
        if not include_branches:
            for p, orig in originals.items():
                p.write_text(orig, encoding="utf-8")
        for p, orig in originals.items():
            rel = p.relative_to(wdir).as_posix()
            p.write_text(instrument_js_source(orig, rel, include_branches=include_branches), encoding="utf-8")
        if trace_file.exists():
            trace_file.unlink()
        rc, _, _, _ = run_cmd(["node", "-r", str(preload), entry_js], cwd=wdir, env=renv, timeout_s=timeout_s)
        if trace_file.is_file() and trace_file.stat().st_size > 0:
            return parse_jsonl_trace_lines(trace_file.read_text(encoding="utf-8", errors="replace"))
        if rc == 0:
            break
    return []


def _trace_prolog_workspace(
    wdir: Path,
    inv_cmd: str,
    env: dict[str, str],
    timeout_s: float,
) -> list[str]:
    trace_file = wdir / "__tinker_trace.log"
    preload = wdir / "_tinker_pl_trace.pl"
    preload.write_text(_PROLOG_TRACE_PRELOAD, encoding="utf-8")
    renv = dict(env)
    renv["TINKER_TRACE_FILE"] = str(trace_file)
    trad = ["--traditional"] if "--traditional" in inv_cmd else []
    m_s = re.search(r"-s\s+(\S+)", inv_cmd)
    driver = m_s.group(1) if m_s else "driver.pl"
    cmd = [
        "swipl", "-q", "-f", "none", *trad,
        "-l", str(preload),
        "-s", driver,
        "-g", "(tinker_pl_run(main) -> halt(0) ; halt(1))",
        "-t", "halt(1)",
    ]
    run_cmd(cmd, cwd=wdir, env=renv, timeout_s=timeout_s)
    if trace_file.is_file():
        return [ln for ln in trace_file.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    return []


def _trace_erlang_workspace(
    wdir: Path,
    files: Mapping[str, str],
    inv_cmd: str,
    env: dict[str, str],
    timeout_s: float,
) -> list[str]:
    (wdir / "tinker_erl_trace.erl").write_text(_ERLANG_TRACE_MODULE, encoding="utf-8")
    parts = inv_cmd.split("&&", 1)
    comp = parts[0].strip()
    run_p = parts[1].strip() if len(parts) > 1 else "escript driver.escript"
    # Compile user modules + tracer module
    rc, _, _, _ = run_cmd(f"{comp} tinker_erl_trace.erl", cwd=wdir, env=env, timeout_s=DEFAULT_COMPILE_TIMEOUT_S, shell=True)
    if rc != 0:
        return []
    user_mods = sorted(
        p.stem for p in wdir.glob("*.beam") if p.stem != "tinker_erl_trace"
    )
    if not user_mods:
        return []
    m_es = re.search(r"escript\s+(\S+)", run_p)
    escript_name = m_es.group(1) if m_es else "driver.escript"
    es_path = wdir / escript_name
    if not es_path.is_file():
        return []
    es_src = es_path.read_text(encoding="utf-8", errors="replace")
    mods_erl = "[" + ", ".join(user_mods) + "]"
    # Inject start at top of main(...) -> and stop before halt / end
    patched = re.sub(
        r"(^main\s*\([^)]*\)\s*->)",
        rf"\1\n    tinker_erl_trace:start({mods_erl}),\n    try\n",
        es_src,
        count=1,
        flags=re.M,
    )
    # Close `try ... after tinker_erl_trace:stop() end.` before the final `.` of main/1
    if patched != es_src:
        lines = patched.splitlines()
        main_start = next((i for i, l in enumerate(lines) if l.startswith("main(")), 0)
        end_idx = None
        for idx in range(main_start + 1, len(lines)):
            s = lines[idx].rstrip()
            if s.endswith(".") and not s.lstrip().startswith("%"):
                end_idx = idx
                break
        if end_idx is not None:
            lines[end_idx] = lines[end_idx].rstrip()[:-1] + "\n    after\n        tinker_erl_trace:stop()\n    end."
            es_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        else:
            simple = re.sub(
                r"(^main\s*\([^)]*\)\s*->)",
                rf"\1\n    tinker_erl_trace:start({mods_erl}),",
                es_src,
                count=1,
                flags=re.M,
            )
            es_path.write_text(simple, encoding="utf-8")

    trace_file = wdir / "__tinker_trace.log"
    renv = dict(env)
    renv["TINKER_TRACE_FILE"] = str(trace_file)
    run_cmd(run_p, cwd=wdir, env=renv, timeout_s=timeout_s, shell=True)
    if trace_file.is_file():
        return [ln for ln in trace_file.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    return []


def _trace_lua_workspace(
    wdir: Path,
    inv_cmd: str,
    env: dict[str, str],
    timeout_s: float,
) -> list[str]:
    preload = wdir / "_tinker_lua_trace.lua"
    preload.write_text(_LUA_TRACE_PRELOAD, encoding="utf-8")
    trace_file = wdir / "__tinker_trace.jsonl"
    renv = dict(env)
    renv["TINKER_TRACE_FILE"] = str(trace_file)
    tokens = shlex.split(inv_cmd) if inv_cmd else ["lua", "driver.lua"]
    script_args = tokens[1:] if tokens and tokens[0] == "lua" else tokens
    run_cmd(["lua", "-l", "_tinker_lua_trace", *script_args], cwd=wdir, env=renv, timeout_s=timeout_s)
    if trace_file.is_file():
        return parse_jsonl_trace_lines(trace_file.read_text(encoding="utf-8", errors="replace"))
    return []


def _trace_ocaml_workspace(
    wdir: Path,
    files: Mapping[str, str],
    inv_cmd: str,
    env: dict[str, str],
    timeout_s: float,
) -> list[str]:
    (wdir / "tinker_trace.ml").write_text(_OCAML_TRACE_ML, encoding="utf-8")
    trace_file = wdir / "__tinker_trace.log"
    renv = dict(env)
    renv["TINKER_TRACE_FILE"] = str(trace_file)

    ml_files = [k for k in files if k.endswith(".ml")]
    if inv_cmd.startswith("ocamlc "):
        parts = inv_cmd.split("&&", 1)
        comp = parts[0].strip()
        run_p = parts[1].strip() if len(parts) > 1 else "./bin"
        # Try instrumenting all .ml files first; if compile fails, instrument only non-mli-paired or driver.ml
        for strategy in ("all", "no_mli", "driver_only"):
            write_workspace(wdir, files)
            (wdir / "tinker_trace.ml").write_text(_OCAML_TRACE_ML, encoding="utf-8")
            for rel in ml_files:
                if strategy == "no_mli" and (rel + "i") in files:
                    continue
                if strategy == "driver_only" and Path(rel).name != "driver.ml":
                    continue
                mod = Path(rel).stem
                (wdir / rel).write_text(instrument_ocaml_source(files[rel], mod), encoding="utf-8")
            # Insert tinker_trace.ml right after `ocamlc -w -a `
            patched_comp = re.sub(r"^(ocamlc\s+(?:-w\s+-a\s+)?)", r"\1tinker_trace.ml ", comp)
            rc, _, _, _ = run_cmd(patched_comp, cwd=wdir, env=renv, timeout_s=DEFAULT_COMPILE_TIMEOUT_S, shell=True)
            if rc == 0:
                run_cmd(run_p, cwd=wdir, env=renv, timeout_s=timeout_s, shell=True)
                if trace_file.is_file() and trace_file.stat().st_size > 0:
                    return [ln for ln in trace_file.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    else:
        # Script mode: `ocaml -w -a driver.ml`
        # Compile tinker_trace.cmo and `#load "tinker_trace.cmo";;` at top of driver.ml
        rc, _, _, _ = run_cmd(["ocamlc", "-c", "tinker_trace.ml"], cwd=wdir, env=renv, timeout_s=DEFAULT_COMPILE_TIMEOUT_S)
        if rc != 0:
            return []
        for strategy in ("all", "driver_only"):
            write_workspace(wdir, files)
            for rel in ml_files:
                if strategy == "driver_only" and Path(rel).name != "driver.ml":
                    continue
                mod = Path(rel).stem
                inst = instrument_ocaml_source(files[rel], mod)
                if Path(rel).name == "driver.ml":
                    inst = '#load "tinker_trace.cmo";;\n' + inst
                (wdir / rel).write_text(inst, encoding="utf-8")
            if trace_file.exists():
                trace_file.unlink()
            run_cmd(inv_cmd, cwd=wdir, env=renv, timeout_s=timeout_s, shell=True)
            if trace_file.is_file() and trace_file.stat().st_size > 0:
                return [ln for ln in trace_file.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    return []


def _trace_forth_workspace(
    wdir: Path,
    files: Mapping[str, str],
    inv_cmd: str,
    env: dict[str, str],
    timeout_s: float,
) -> list[str]:
    (wdir / "_tinker_forth_trace.fs").write_text(_FORTH_TRACE_FS, encoding="utf-8")
    trace_file = wdir / "__tinker_trace.log"
    renv = dict(env)
    renv["TINKER_TRACE_FILE"] = str(trace_file)
    tokens = shlex.split(inv_cmd) if inv_cmd else ["gforth", "driver.fs"]
    entry = tokens[-1]

    for mode in ("all", "entry_only"):
        write_workspace(wdir, files)
        (wdir / "_tinker_forth_trace.fs").write_text(_FORTH_TRACE_FS, encoding="utf-8")
        for rel, content in files.items():
            if not rel.endswith((".fs", ".fth", ".4th")):
                continue
            if mode == "entry_only" and rel != entry:
                continue
            (wdir / rel).write_text(instrument_forth_source(content), encoding="utf-8")
        if trace_file.exists():
            trace_file.unlink()
        cmd = ["gforth", str(wdir / "_tinker_forth_trace.fs"), entry]
        run_cmd(cmd, cwd=wdir, env=renv, timeout_s=timeout_s)
        if trace_file.is_file() and trace_file.stat().st_size > 0:
            return [ln for ln in trace_file.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    return []


def _trace_bash_workspace(wdir: Path, inv_cmd: str, env: dict[str, str], timeout_s: float) -> list[str]:
    env_script = wdir / "_tinker_bash_env.sh"
    env_script.write_text(ml_tracers.BASH_TRACE_ENV_SCRIPT, encoding="utf-8")
    raw_tsv = wdir / "__tinker_bash_trace.tsv"
    renv = dict(env)
    renv["BASH_ENV"] = str(env_script)
    renv["TINKER_TRACE_FD"] = "9"
    # Run bash script with FD 9 redirected to raw_tsv
    tokens = shlex.split(inv_cmd)
    script = tokens[1] if len(tokens) >= 2 and tokens[0] == "bash" else tokens[0]
    rest = " ".join(shlex.quote(a) for a in tokens[2:]) if len(tokens) > 2 else ""
    shell_cmd = f"exec 9>{shlex.quote(str(raw_tsv))}; bash {shlex.quote(script)} {rest}"
    run_cmd(shell_cmd, cwd=wdir, env=renv, timeout_s=timeout_s, shell=True)
    if raw_tsv.is_file():
        jsonl = ml_tracers.parse_bash_raw_trace_to_jsonl(raw_tsv.read_text(encoding="utf-8", errors="replace"))
        return parse_jsonl_trace_lines(jsonl)
    return []


def _trace_awk_workspace(wdir: Path, files: Mapping[str, str], inv_cmd: str, env: dict[str, str], timeout_s: float) -> list[str]:
    (wdir / "_tinker_awk_lib.awk").write_text(ml_tracers.AWK_TRACE_LIB, encoding="utf-8")
    (wdir / "_tinker_awk_end.awk").write_text(ml_tracers.AWK_TRACE_END, encoding="utf-8")
    for rel, content in files.items():
        if rel.endswith(".awk"):
            (wdir / rel).write_text(ml_tracers.instrument_awk_source(content), encoding="utf-8")
    trace_file = wdir / "__tinker_trace.jsonl"
    renv = dict(env)
    renv["TINKER_TRACE_FILE"] = str(trace_file)
    tokens = shlex.split(inv_cmd)
    # Insert `-v __tinker_tr_file=<trace_file>` + `-f _tinker_awk_lib.awk` before the existing `-f <script>`
    new_cmd: list[str] = []
    inserted = False
    i = 0
    while i < len(tokens):
        if tokens[i] == "-f" and i + 1 < len(tokens) and not inserted:
            new_cmd.extend([
                "-v", f"__tinker_tr_file={trace_file}",
                "-f", str(wdir / "_tinker_awk_lib.awk"),
                "-f", tokens[i + 1],
                "-f", str(wdir / "_tinker_awk_end.awk"),
            ])
            inserted = True
            i += 2
        else:
            new_cmd.append(tokens[i])
            i += 1
    run_cmd(new_cmd, cwd=wdir, env=renv, timeout_s=timeout_s)
    if trace_file.is_file():
        return parse_jsonl_trace_lines(trace_file.read_text(encoding="utf-8", errors="replace"))
    return []


def _trace_jq_workspace(wdir: Path, files: Mapping[str, str], inv_cmd: str, env: dict[str, str], timeout_s: float) -> list[str]:
    for rel, content in files.items():
        if rel.endswith(".jq"):
            is_lib = Path(rel).name != "driver.jq"
            try:
                inst = ml_tracers.instrument_jq_source(content, is_library=is_lib)
                (wdir / rel).write_text(inst, encoding="utf-8")
            except Exception:
                pass
    rc, _, stderr, _ = run_cmd(inv_cmd, cwd=wdir, env=env, timeout_s=timeout_s, shell=True)
    if stderr:
        raw_trace, _clean_err = ml_tracers.extract_jq_trace_and_stderr(stderr)
        if raw_trace.strip():
            return parse_jsonl_trace_lines(raw_trace)
    return []


def _trace_tcl_workspace(wdir: Path, files: Mapping[str, str], inv_cmd: str, env: dict[str, str], timeout_s: float) -> list[str]:
    tr_mod = wdir / "_tinker_tcl_tr.tcl"
    # Replace `puts $ch` with `chan puts $ch` so user scripts overriding `proc puts` never silence tracing!
    tcl_mod_src = ml_tracers.TCL_TRACE_MODULE.replace("puts $ch ", "chan puts $ch ")
    tr_mod.write_text(tcl_mod_src, encoding="utf-8")
    # Instrument `proc` / `method` / `self method` definitions in workspace .tcl files
    tcl_def_re = re.compile(r"^(\s*(?:self\s+)?(?:proc|method)\s+([^\s{]+)\s+(?:\{[^}]*\}|\S+)\s*\{)\s*$")
    for rel, content in files.items():
        if not rel.endswith(".tcl"):
            continue
        out_lns = []
        for ln in content.splitlines():
            m = tcl_def_re.match(ln)
            if m and not m.group(2).startswith("::__tinker_"):
                nm = m.group(2).replace('"', "")
                out_lns.append(m.group(1))
                out_lns.append(f'    catch {{ ::__tinker_tcl_tr::emit enter "{rel}:{nm}" }}')
            else:
                out_lns.append(ln)
        (wdir / rel).write_text("\n".join(out_lns) + "\n", encoding="utf-8")
    tokens = shlex.split(inv_cmd)
    entry = tokens[1] if len(tokens) >= 2 and tokens[0] == "tclsh" else tokens[0]
    wrapper = wdir / "_tinker_tcl_run.tcl"
    wrapper.write_text(
        f'source "{tr_mod}"\n'
        "::__tinker_tcl_tr::init\n"
        f'source "{wdir / entry}"\n'
        "::__tinker_tcl_tr::flush_loop\n",
        encoding="utf-8",
    )
    trace_file = wdir / "__tinker_trace.jsonl"
    renv = dict(env)
    renv["TINKER_TRACE_FILE"] = str(trace_file)
    run_cmd(["tclsh", str(wrapper)], cwd=wdir, env=renv, timeout_s=timeout_s)
    if trace_file.is_file():
        return parse_jsonl_trace_lines(trace_file.read_text(encoding="utf-8", errors="replace"))
    return []


def _trace_sqlite_workspace(wdir: Path, files: Mapping[str, str], inv_cmd: str, env: dict[str, str], timeout_s: float) -> list[str]:
    if inv_cmd.startswith("python3 "):
        tokens = shlex.split(inv_cmd)
        return _trace_python_workspace(wdir, tokens[1], tokens[2:], env, timeout_s)
    # Direct SQL script (`sqlite3 -bail :memory: '.read solve.sql'`)
    sql_file = wdir / "solve.sql"
    if not sql_file.is_file():
        cands = list(wdir.glob("*.sql"))
        if not cands:
            return []
        sql_file = cands[0]
    py_runner = wdir / "_tinker_sql_trace.py"
    py_runner.write_text(
        r'''
import json, os, sqlite3, sys
sql_path = sys.argv[1]
trace_path = os.environ["TINKER_TRACE_FILE"]
text = open(sql_path, encoding="utf-8").read()
# Split SQL statements cleanly using sqlite3.complete_statement
stmts = []
buf = []
for line in text.splitlines(keepends=True):
    s = line.strip()
    if s.startswith("."):
        continue
    buf.append(line)
    joined = "".join(buf)
    if sqlite3.complete_statement(joined):
        st = joined.strip()
        if st:
            stmts.append(st)
        buf = []
conn = sqlite3.connect(":memory:")
fh = open(trace_path, "w", encoding="utf-8")
cnt = 0
for st in stmts:
    if cnt >= 180:
        break
    compact = " ".join(st.split())
    try:
        if compact.upper().startswith(("SELECT", "WITH")):
            for row in conn.execute("EXPLAIN QUERY PLAN " + st):
                if cnt < 180:
                    fh.write(f"plan {row[-1]}\n")
                    cnt += 1
        cur = conn.execute(st)
        if compact.upper().startswith(("SELECT", "WITH")):
            rows = cur.fetchall()
            fh.write(f"sql {compact[:90]} -> rows={len(rows)}\n")
        else:
            fh.write(f"sql {compact[:90]} -> changes={cur.rowcount}\n")
        cnt += 1
    except Exception as exc:
        fh.write(f"sql_err {compact[:60]} -> {type(exc).__name__}\n")
        cnt += 1
fh.close()
'''.strip() + "\n",
        encoding="utf-8",
    )
    trace_file = wdir / "__tinker_trace.log"
    renv = dict(env)
    renv["TINKER_TRACE_FILE"] = str(trace_file)
    run_cmd([sys.executable, "-B", str(py_runner), str(sql_file)], cwd=wdir, env=renv, timeout_s=timeout_s)
    if trace_file.is_file():
        return [ln for ln in trace_file.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    return []


def _trace_verilog_workspace(wdir: Path, files: Mapping[str, str], inv_cmd: str, env: dict[str, str], timeout_s: float) -> list[str]:
    tb_rel = next((k for k in files if Path(k).name == "tb.v"), None)
    if tb_rel is None:
        tb_rel = next((k for k in files if k.endswith(".v") and "tb" in k.lower()), None)
    if tb_rel is None:
        return []
    (wdir / tb_rel).write_text(instrument_verilog_tb(files[tb_rel]), encoding="utf-8")
    parts = inv_cmd.split("&&", 1)
    comp = parts[0].strip()
    run_p = parts[1].strip() if len(parts) > 1 else "vvp sim.vvp"
    rc, _, _, _ = run_cmd(comp, cwd=wdir, env=env, timeout_s=DEFAULT_COMPILE_TIMEOUT_S, shell=True)
    if rc != 0:
        return []
    run_cmd(run_p, cwd=wdir, env=env, timeout_s=timeout_s, shell=True)
    log_p = wdir / "__tinker_v_trace.log"
    if log_p.is_file():
        return [ln for ln in log_p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    return []


def _trace_haskell_workspace(wdir: Path, files: Mapping[str, str], inv_cmd: str, env: dict[str, str], timeout_s: float) -> list[str]:
    (wdir / "TinkerTrace.hs").write_text(ml_tracers.HASKELL_TRACE_MODULE, encoding="utf-8")
    for rel, content in files.items():
        if rel.endswith(".hs"):
            mod = Path(rel).stem
            try:
                (wdir / rel).write_text(ml_tracers.instrument_haskell_source(content, module_prefix=mod), encoding="utf-8")
            except Exception:
                pass
    trace_file = wdir / "__tinker_trace.jsonl"
    renv = dict(env)
    renv["TINKER_TRACE_FILE"] = str(trace_file)
    renv["__TINKER_TRACE_FILE"] = str(trace_file)
    entry = "Driver.hs" if "Driver.hs" in files else "Main.hs"
    entry_src = files.get(entry, "")
    main_mod = Path(entry).stem
    has_named_mod = bool(re.search(rf"^\s*module\s+{re.escape(main_mod)}\b", entry_src, re.M))
    m_io = re.search(r"^\s*([a-z][A-Za-z0-9_']*)\s*::\s*IO\s*\(\s*\)", entry_src, re.M)
    entry_fn = m_io.group(1) if m_io else "main"
    expr = f"{main_mod}.{entry_fn}" if has_named_mod else entry_fn
    rc, _, _, _ = run_cmd(["ghc", "-v0", "-i.", "-e", expr, entry], cwd=wdir, env=renv, timeout_s=DEFAULT_COMPILE_TIMEOUT_S)
    if rc != 0 or not trace_file.is_file():
        run_cmd(inv_cmd, cwd=wdir, env=renv, timeout_s=DEFAULT_COMPILE_TIMEOUT_S, shell=True)
    if trace_file.is_file():
        return parse_jsonl_trace_lines(trace_file.read_text(encoding="utf-8", errors="replace"))
    return []


def _trace_sed_workspace(wdir: Path, inv_cmd: str, env: dict[str, str], timeout_s: float) -> list[str]:
    tokens = shlex.split(inv_cmd)
    if not tokens or tokens[0] != "sed":
        return []
    cmd = ["sed", "--debug", *tokens[1:]]
    rc, out, _err, _ = run_cmd(cmd, cwd=wdir, env=env, timeout_s=timeout_s)
    if not out:
        return []
    events: list[str] = []
    cur_line = ""
    for ln in out.splitlines():
        if ln.startswith("INPUT:"):
            cur_line = ln.strip()
            events.append(cur_line)
        elif ln.startswith(("COMMAND:", "PATTERN:", "HOLD:", "MATCHED REGEX")):
            events.append(ln.strip())
        if len(events) >= 180:
            break
    return events


def _trace_make_workspace(wdir: Path, inv_cmd: str, env: dict[str, str], timeout_s: float) -> list[str]:
    tokens = shlex.split(inv_cmd)
    if not tokens or tokens[0] != "make":
        return []
    # Run `make -p -n` / `make --trace` to capture target, prerequisite, and recipe steps
    cmd = ["make", "--trace", *tokens[1:]]
    rc, out, err, _ = run_cmd(cmd, cwd=wdir, env=env, timeout_s=timeout_s)
    events: list[str] = []
    for ln in (out + "\n" + err).splitlines():
        s = ln.strip()
        if not s:
            continue
        # Skip final JSON line emitted by inspect target
        if s.startswith("{") and s.endswith("}"):
            continue
        if any(tok in s for tok in (": update target", "due to:", "Makefile", ".mk:", "export ", "eval ", "echo ")):
            events.append(f"cmd {s[:110]}")
        elif len(events) < 80 and not s.startswith(("{", "[")):
            events.append(f"step {s[:110]}")
    return events


def _trace_smt2_workspace(wdir: Path, inv_cmd: str, env: dict[str, str], timeout_s: float) -> list[str]:
    tokens = shlex.split(inv_cmd)
    smt_file = tokens[-1] if tokens else ""
    z3_bin = str(VENV_Z3) if VENV_Z3.is_file() else "z3"
    rc, out, err, _ = run_cmd([z3_bin, "-st", "-v:1", smt_file], cwd=wdir, env=env, timeout_s=timeout_s)
    events: list[str] = []
    # Parse assertions/declarations structure + Z3 solver stats/verbose stages (non-leaky!)
    if (wdir / smt_file).is_file():
        src = (wdir / smt_file).read_text(encoding="utf-8", errors="replace")
        decls = re.findall(r"\(declare-(?:const|fun|sort)\s+([^\s()]+)", src)
        n_asserts = len(re.findall(r"\(assert\b", src))
        n_checks = len(re.findall(r"\(check-sat\b", src))
        events.append(f"stage smt2 decls={len(decls)} ({','.join(decls[:6])}) asserts={n_asserts} check_sat={n_checks}")
    for ln in (err + "\n" + out).splitlines():
        s = ln.strip()
        if not s or s in ("sat", "unsat", "unknown"):
            continue
        if s.startswith("(") or s.startswith(":") or s.startswith("(simplifier") or s.startswith("(smt.") or s.startswith("(tactic"):
            if ":memory" in s or ":total-time" in s or ":max-memory" in s:
                continue
            events.append(f"solver {s[:110]}")
    return events


def _trace_clingo_workspace(wdir: Path, inv_cmd: str, env: dict[str, str], timeout_s: float) -> list[str]:
    tokens = shlex.split(inv_cmd)
    # Remove `--outf=2` and add `--stats=2` to inspect grounding/CDNL search stats (never dumping final JSON!)
    args = [t for t in tokens[1:] if not t.startswith("--outf")]
    py_bin = str(VENV_PYTHON) if VENV_PYTHON.is_file() else sys.executable
    rc, out, err, _ = run_cmd([py_bin, "-m", "clingo", "--stats=2", "--quiet=1", *args], cwd=wdir, env=env, timeout_s=timeout_s)
    events: list[str] = []
    keep_prefixes = (
        "Solving...", "Choices", "Conflicts", "Restarts", "Rules", "Atoms",
        "Bodies", "Variables", "Constraints", "Tight", "Equivalences", "Backjumps",
    )
    for ln in out.splitlines():
        s = ln.strip()
        if any(s.startswith(p) for p in keep_prefixes):
            events.append(f"solver {s[:110]}")
    return events


def _trace_lean_workspace(wdir: Path, files: Mapping[str, str], inv_cmd: str, env: dict[str, str], timeout_s: float) -> list[str]:
    tokens = shlex.split(inv_cmd)
    driver = tokens[-1] if tokens else "Driver.lean"
    renv = dict(env)
    renv["LEAN_PATH"] = str(wdir) + (os.pathsep + env["LEAN_PATH"] if env.get("LEAN_PATH") else "")
    # Pre-compile non-driver .lean modules into .olean so `import <Mod>` resolves!
    events: list[str] = []
    for rel, content in sorted(files.items()):
        if rel.endswith(".lean") and rel != driver:
            mod_stem = Path(rel).stem
            run_cmd(["lean", "-o", f"{mod_stem}.olean", rel], cwd=wdir, env=renv, timeout_s=max(timeout_s, 12.0))
            decls = re.findall(r"^\s*(?:def|theorem|lemma|structure|inductive)\s+([A-Za-z_][A-Za-z0-9_']*)", content, re.M)
            if decls:
                events.append(f"decl {rel}: {', '.join(decls[:8])}")
    rc, out, err, _ = run_cmd(["lean", "--profile", driver], cwd=wdir, env=renv, timeout_s=max(timeout_s, 12.0))
    for ln in (err + "\n" + out).splitlines():
        s = ln.strip()
        if not s or (s.startswith("{") and s.endswith("}")):
            continue
        if any(k in s for k in ("elaboration", "type checking", "parsing", "interpretation", "import", "ms", "cumulative", "initialization")):
            events.append(f"stage {s[:110]}")
    return events


def _trace_dafny_workspace(wdir: Path, files: Mapping[str, str], inv_cmd: str, env: dict[str, str], timeout_s: float) -> list[str]:
    tokens = shlex.split(inv_cmd)
    driver = tokens[-1] if tokens else "Driver.dfy"
    # Run `dafny verify --log-format:text` / `--show-snippets:false` to capture verification condition outcomes
    rc, out, err, _ = run_cmd(
        ["dafny", "verify", "--cores:1", "--verification-time-limit:4", driver],
        cwd=wdir, env=env, timeout_s=max(timeout_s, 12.0),
    )
    events: list[str] = []
    # Also list verified methods/functions/lemmas from workspace .dfy files
    for rel, content in sorted(files.items()):
        if rel.endswith(".dfy"):
            decls = re.findall(r"\b(method|function|lemma|predicate)\s+([A-Za-z_][A-Za-z0-9_]*)", content)
            for dk, dn in decls[:8]:
                events.append(f"decl {rel}:{dk} {dn}")
    for ln in (out + "\n" + err).splitlines():
        s = ln.strip()
        if not s or (s.startswith("{") and s.endswith("}")):
            continue
        if any(k in s.lower() for k in ("verified", "error", "warning", "dafny program verifier")):
            events.append(f"verify {s[:110]}")
    return events


# ---------------------------------------------------------------------------
# Wave 33 Bridge Native Execution Tracer (6 Languages)
# ---------------------------------------------------------------------------

def trace_wave33_bridge_row(row: Mapping[str, Any], env: dict[str, str], timeout_s: float) -> tuple[str, int]:
    task = row.get("task")
    if not isinstance(task, Mapping):
        return "", 0
    lang = str(task.get("language") or "")
    exec_kind = str(task.get("executionKind") or "cli")
    files = dict(task.get("files") or {})
    entry_file = str(task.get("entryFile") or "")
    if not files and task.get("source"):
        entry_file = entry_file or f"main.{lang}"
        files = {entry_file: str(task["source"])}
    leak_strings = _extract_expected_leak_strings(row)
    tool_lines = extract_bridge_tool_trace(row)
    native_lines: list[str] = []

    try:
        if lang in ("java", "rust"):
            # Reuse battle-tested `tinker_multilang.execution` native instrumented runners directly!
            t_in = copy.deepcopy(dict(task))
            t_in["timeoutMs"] = int(max(timeout_s, 8.0) * 1000)
            prepared = prepare_multilang_task(t_in, trace_format="compact")
            res = (
                _execute_java_native(prepared, instrument=True, runs=1)
                if lang == "java"
                else _execute_rust_native(prepared, instrument=True, runs=1)
            )
            raw_trace = str(res.get("rawTrace") or "")
            native_lines = parse_jsonl_trace_lines(raw_trace)
        else:
            # py, ruby, php, go: run inside `_RealIoRunContext` so initialWorld + httpFixtures work!
            pseudo = {
                "language": lang,
                "worldMode": "stateful",
                "executionKind": exec_kind,
                "files": files,
                "entryFile": entry_file,
                "source": files.get(entry_file, ""),
                "argv": list(task.get("argv") or []),
                "stdin": str(task.get("stdin") or ""),
                "initialWorld": copy.deepcopy(task.get("initialWorld") or {}),
                "httpFixtures": copy.deepcopy(task.get("httpFixtures")) if task.get("httpFixtures") else None,
                "httpCanonicalOrigin": str(task.get("httpCanonicalOrigin", "http://api.local")).rstrip("/"),
                "httpBaseUrlEnv": ["API_BASE_URL"],
                "declaredTools": list(task.get("declaredTools") or []),
            }
            stdin_text = str(task.get("stdin") or "")
            argv = list(task.get("argv") or [])

            with tempfile.TemporaryDirectory(prefix=f"w33_tr_{lang}_") as td:
                root_dir = Path(td)
                meta_dir = root_dir / "meta"
                meta_dir.mkdir(parents=True, exist_ok=True)
                extra_env = build_base_env()
                with _RealIoRunContext(
                    pseudo,
                    root_dir=root_dir,
                    run_idx=0,
                    extra_env=extra_env,
                    trace_file=None,
                    instrument=False,
                ) as io_ctx:
                    sdir = io_ctx.sandbox_dir
                    write_workspace(sdir, files)
                    run_env = dict(extra_env)
                    run_env.update(io_ctx.run_env)

                    if lang == "py":
                        entry_rel = _safe_sandbox_rel_path(entry_file)
                        if exec_kind == "function":
                            h_path = sdir / "__tinker_py_fn_harness.py"
                            h_path.write_text(
                                "import importlib.util, json, os\n"
                                "args = json.load(open(os.environ['TINKER_PY_ARGS_FILE']))\n"
                                "spec = importlib.util.spec_from_file_location('__m', os.environ['TINKER_PY_ENTRY_FILE'])\n"
                                "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
                                "getattr(mod, os.environ['TINKER_PY_ENTRY_FN'])(*args)\n",
                                encoding="utf-8",
                            )
                            args_f = meta_dir / "args.json"
                            args_f.write_text(json.dumps(encode_readable(list(task.get("args") or []))), encoding="utf-8")
                            run_env["TINKER_PY_ENTRY_FILE"] = str(sdir / entry_rel)
                            run_env["TINKER_PY_ENTRY_FN"] = str(task.get("entry") or "run")
                            run_env["TINKER_PY_ARGS_FILE"] = str(args_f)
                            native_lines = _trace_python_workspace(sdir, str(h_path), [], run_env, timeout_s)
                        else:
                            cli_args = list(argv)
                            if cli_args and cli_args[0] in ("python", "python3"):
                                cli_args = cli_args[1:]
                            if cli_args and cli_args[0] == entry_rel:
                                cli_args = cli_args[1:]
                            native_lines = _trace_python_workspace(sdir, entry_rel, cli_args, run_env, timeout_s)

                    elif lang == "ruby":
                        entry_rel = _safe_sandbox_rel_path(entry_file)
                        if exec_kind == "function":
                            h_path = meta_dir / "__tinker_ruby_harness.rb"
                            h_path.write_text(RUBY_FUNCTION_HARNESS, encoding="utf-8")
                            args_f = meta_dir / "args.json"
                            res_f = meta_dir / "res.json"
                            args_f.write_text(json.dumps(encode_readable(list(task.get("args") or []))), encoding="utf-8")
                            run_env["TINKER_RUBY_ENTRY_FILE"] = str(sdir / entry_rel)
                            run_env["TINKER_RUBY_ENTRY_FN"] = str(task.get("entry") or "run")
                            run_env["TINKER_RUBY_ARGS_FILE"] = str(args_f)
                            run_env["TINKER_RUBY_RESULT_FILE"] = str(res_f)
                            native_lines = _trace_ruby_workspace(sdir, [str(h_path)], run_env, timeout_s, stdin_text)
                        else:
                            native_lines = _trace_ruby_workspace(sdir, [entry_rel, *argv], run_env, timeout_s, stdin_text)

                    elif lang == "php":
                        entry_rel = _safe_sandbox_rel_path(entry_file)
                        if exec_kind == "function":
                            h_path = meta_dir / "__tinker_php_harness.php"
                            h_path.write_text(PHP_FUNCTION_HARNESS, encoding="utf-8")
                            args_f = meta_dir / "args.json"
                            res_f = meta_dir / "res.json"
                            args_f.write_text(json.dumps(encode_readable(list(task.get("args") or []))), encoding="utf-8")
                            run_env["TINKER_PHP_ENTRY_FILE"] = str(sdir / entry_rel)
                            run_env["TINKER_PHP_ENTRY_FN"] = str(task.get("entry") or "run")
                            run_env["TINKER_PHP_ARGS_FILE"] = str(args_f)
                            run_env["TINKER_PHP_RESULT_FILE"] = str(res_f)
                            native_lines = _trace_php_workspace(sdir, [str(h_path)], run_env, timeout_s, stdin_text)
                        else:
                            native_lines = _trace_php_workspace(sdir, [entry_rel, *argv], run_env, timeout_s, stdin_text)

                    elif lang == "go":
                        entry_rel = _safe_sandbox_rel_path(entry_file)
                        build_dir = root_dir / "go_build"
                        build_dir.mkdir(parents=True, exist_ok=True)
                        file_map = {_safe_sandbox_rel_path(k): v for k, v in files.items()}
                        if "go.mod" not in file_map:
                            file_map["go.mod"] = f"module {_infer_go_module_name(file_map)}\n\ngo 1.24\n"
                        m_mod = re.search(r"^\s*module\s+(\S+)", file_map["go.mod"], re.M)
                        mod_name = m_mod.group(1) if m_mod else "tinkerapp"
                        entry_dir_rel = entry_rel.rsplit("/", 1)[0] if "/" in entry_rel else ""
                        entry_src = file_map[entry_rel]
                        m_epkg = re.search(r"^\s*package\s+([A-Za-z_][A-Za-z0-9_]*)\b", entry_src, re.M)
                        entry_pkg = m_epkg.group(1) if m_epkg else "main"
                        if exec_kind == "function":
                            entry_sym = str(task.get("entry") or "run").strip().rsplit(".", 1)[-1]
                            if entry_pkg == "main":
                                file_map[entry_rel] = re.sub(
                                    r"^(\s*func\s+)main(\s*\()", r"\1__tinker_orig_main\2",
                                    entry_src, count=1, flags=re.M,
                                )
                                drv_rel = f"{entry_dir_rel}/tinker_go_driver_gen.go" if entry_dir_rel else "tinker_go_driver_gen.go"
                                file_map[drv_rel] = _build_go_function_driver(entry_sym)
                                build_target = f"./{entry_dir_rel}" if entry_dir_rel else "."
                            else:
                                imp = f"{mod_name}/{entry_dir_rel}" if entry_dir_rel else mod_name
                                file_map["tinker_driver_cmd/main.go"] = _build_go_function_driver(f"__tinker_entry.{entry_sym}", import_path=imp)
                                build_target = "./tinker_driver_cmd"
                            args_f = meta_dir / "args.json"
                            res_f = meta_dir / "res.json"
                            args_f.write_text(json.dumps(encode_readable(list(task.get("args") or []))), encoding="utf-8")
                            run_env["TINKER_GO_ARGS_FILE"] = str(args_f)
                            run_env["TINKER_GO_RESULT_FILE"] = str(res_f)
                            run_args: list[str] = []
                        else:
                            build_target = f"./{entry_dir_rel}" if entry_dir_rel else "."
                            run_args = list(argv)

                        write_workspace(build_dir, file_map)
                        instr_bin = ensure_go_instrumentor(run_env)
                        run_cmd([str(instr_bin), str(build_dir)], cwd=build_dir, env=run_env, timeout_s=4.0)
                        bin_path = build_dir / "prog"
                        rc, _, _, _ = run_cmd(
                            ["go", "build", "-o", str(bin_path), build_target],
                            cwd=build_dir, env=run_env, timeout_s=DEFAULT_COMPILE_TIMEOUT_S,
                        )
                        if rc == 0 and bin_path.is_file():
                            trace_file = meta_dir / "trace.jsonl"
                            run_env["TINKER_TRACE_FILE"] = str(trace_file)
                            run_cmd([str(bin_path), *run_args], cwd=sdir, env=run_env, timeout_s=timeout_s, stdin_text=stdin_text)
                            if trace_file.is_file():
                                native_lines = parse_jsonl_trace_lines(trace_file.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        native_lines = []

    # Combine native runtime trace with chronological Bridge side-effect call trace
    combined = list(native_lines)
    if tool_lines:
        if combined:
            combined.append("--- side-effect calls ---")
        combined.extend(tool_lines)
    if not combined:
        return "", 0
    return scrub_and_format_events(combined, leak_strings=leak_strings)


# ---------------------------------------------------------------------------
# Unified Single-Row Native Execution Dispatcher (`exec_json` + Bridge)
# ---------------------------------------------------------------------------

def trace_single_row_native(row: Mapping[str, Any], timeout_s: float = DEFAULT_EXEC_TIMEOUT_S) -> tuple[str, int, str]:
    """Return `(trace_text, event_count, error_note)` for a single train row."""
    env = build_base_env()
    v = row.get("verifier") if isinstance(row.get("verifier"), Mapping) else {}
    t = row.get("task") if isinstance(row.get("task"), Mapping) else {}
    kind = str(v.get("kind") or ("bridge" if t else ""))
    lang = str(v.get("language") or t.get("language") or row.get("language") or "").lower()

    if kind == "bridge":
        txt, cnt = trace_wave33_bridge_row(row, env, timeout_s)
        return txt, cnt, ("" if txt else f"bridge_{lang}_empty")

    # exec_json row across Waves 30, 30B, 31, 32, 34-39
    umsg = ""
    for m in row.get("messages") or []:
        if m.get("role") == "user":
            c = m.get("content", "")
            umsg = "".join(str(p.get("text") or "") for p in c if isinstance(p, Mapping)) if isinstance(c, list) else str(c)
    files, inv_cmd = extract_prompt_files_and_cmd(umsg)
    if not files:
        return "", 0, "no_files_extracted"
    leak_strings = _extract_expected_leak_strings(row)

    try:
        with tempfile.TemporaryDirectory(prefix=f"tr_{lang}_") as td:
            wdir = Path(td)
            write_workspace(wdir, files)
            raw_lines: list[str] = []

            if kind == "wave30b_exec_json":
                driver_path = str(t.get("driverPath") or "")
                if not driver_path:
                    driver_path = next((k for k in files if "driver" in k), "")
                if lang == "ruby":
                    hp = wdir / "__wave30b_harness.rb"
                    hp.write_text(
                        f"require 'json'\nrequire_relative {json.dumps(driver_path)}\nrun_task('work')\n",
                        encoding="utf-8",
                    )
                    raw_lines = _trace_ruby_workspace(wdir, [str(hp)], env, timeout_s)
                elif lang == "php":
                    hp = wdir / "__wave30b_harness.php"
                    hp.write_text(
                        f"<?php\ndeclare(strict_types=1);\nrequire_once __DIR__ . '/' . {json.dumps(driver_path)};\nrun_task('work');\n",
                        encoding="utf-8",
                    )
                    raw_lines = _trace_php_workspace(wdir, [str(hp)], env, timeout_s)

            elif lang == "python":
                if inv_cmd:
                    toks = shlex.split(inv_cmd)
                    entry = toks[1] if len(toks) >= 2 and toks[0].startswith("python") else toks[0]
                    args = toks[2:] if len(toks) > 2 else []
                else:
                    entry = _detect_wave30_entry("python", files)
                    args = []
                raw_lines = _trace_python_workspace(wdir, entry, args, env, timeout_s)

            elif lang == "ruby":
                toks = shlex.split(inv_cmd) if inv_cmd else ["ruby", "-I.", "driver.rb"]
                args = toks[1:] if toks and toks[0] == "ruby" else toks
                raw_lines = _trace_ruby_workspace(wdir, args, env, timeout_s)

            elif lang == "php":
                toks = shlex.split(inv_cmd) if inv_cmd else ["php", "driver.php"]
                args = toks[1:] if toks and toks[0] == "php" else toks
                raw_lines = _trace_php_workspace(wdir, args, env, timeout_s)

            elif lang == "go":
                if inv_cmd:
                    toks = shlex.split(inv_cmd)
                    # `go run .` / `go run ./cmd` / `go run main.go`
                    target = toks[2] if len(toks) >= 3 and toks[0] == "go" and toks[1] == "run" else "."
                    run_args = toks[3:] if len(toks) > 3 else []
                    if target.endswith(".go"):
                        target = "."
                else:
                    entry = _detect_wave30_entry("go", files)
                    target = f"./{entry.rsplit('/', 1)[0]}" if "/" in entry else "."
                    run_args = []
                raw_lines = _trace_go_workspace(wdir, target, run_args, env, timeout_s)

            elif lang == "rust":
                raw_lines = _trace_rust_workspace(wdir, files, inv_cmd, env, timeout_s)

            elif lang == "java":
                raw_lines = _trace_java_workspace(wdir, files, env, timeout_s)

            elif lang in ("c", "cpp"):
                raw_lines = _trace_c_cpp_workspace(wdir, lang, files, inv_cmd, env, timeout_s)

            elif lang in ("javascript", "typescript"):
                raw_lines = _trace_js_ts_workspace(wdir, lang, files, inv_cmd, env, timeout_s)

            elif lang == "prolog":
                raw_lines = _trace_prolog_workspace(wdir, inv_cmd, env, timeout_s)

            elif lang == "erlang":
                raw_lines = _trace_erlang_workspace(wdir, files, inv_cmd, env, timeout_s)

            elif lang == "lua":
                raw_lines = _trace_lua_workspace(wdir, inv_cmd, env, timeout_s)

            elif lang == "ocaml":
                raw_lines = _trace_ocaml_workspace(wdir, files, inv_cmd, env, timeout_s)

            elif lang == "forth":
                raw_lines = _trace_forth_workspace(wdir, files, inv_cmd, env, timeout_s)

            elif lang == "bash":
                raw_lines = _trace_bash_workspace(wdir, inv_cmd, env, timeout_s)

            elif lang == "awk":
                raw_lines = _trace_awk_workspace(wdir, files, inv_cmd, env, timeout_s)

            elif lang == "jq":
                raw_lines = _trace_jq_workspace(wdir, files, inv_cmd, env, timeout_s)

            elif lang == "tcl":
                raw_lines = _trace_tcl_workspace(wdir, files, inv_cmd, env, timeout_s)

            elif lang == "sqlite":
                raw_lines = _trace_sqlite_workspace(wdir, files, inv_cmd, env, timeout_s)

            elif lang == "verilog":
                raw_lines = _trace_verilog_workspace(wdir, files, inv_cmd, env, timeout_s)

            elif lang == "haskell":
                raw_lines = _trace_haskell_workspace(wdir, files, inv_cmd, env, timeout_s)

            elif lang == "sed":
                raw_lines = _trace_sed_workspace(wdir, inv_cmd, env, timeout_s)

            elif lang == "make":
                raw_lines = _trace_make_workspace(wdir, inv_cmd, env, timeout_s)

            elif lang == "smt2":
                raw_lines = _trace_smt2_workspace(wdir, inv_cmd, env, timeout_s)

            elif lang == "clingo":
                raw_lines = _trace_clingo_workspace(wdir, inv_cmd, env, timeout_s)

            elif lang == "lean":
                raw_lines = _trace_lean_workspace(wdir, files, inv_cmd, env, timeout_s)

            elif lang == "dafny":
                raw_lines = _trace_dafny_workspace(wdir, files, inv_cmd, env, timeout_s)

            else:
                return "", 0, f"unsupported_lang:{lang}"

            txt, cnt = scrub_and_format_events(raw_lines, work_dir=wdir, leak_strings=leak_strings)
            return txt, cnt, ("" if txt else f"empty_trace:{lang}")
    except Exception as exc:
        return "", 0, f"exc:{lang}:{type(exc).__name__}:{str(exc)[:120]}"


# ---------------------------------------------------------------------------
# Source B: Verified Passing Clean Reasoning Traces Already on Disk
# ---------------------------------------------------------------------------

def _extract_thinking_only(messages: Sequence[Mapping[str, Any]]) -> str:
    parts: list[str] = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        c = m.get("content", "")
        if isinstance(c, list):
            for p in c:
                if isinstance(p, Mapping) and p.get("type") == "thinking":
                    th = str(p.get("thinking") or "").strip()
                    if th:
                        parts.append(th)
        elif isinstance(c, str) and "<think>" in c and "</think>" in c:
            for mt in re.findall(r"<think>(.*?)</think>", c, re.S):
                th = mt.strip()
                if th:
                    parts.append(th)
    return "\n---\n".join(parts).strip()


def load_verified_passing_cots(
    train_ids: set[str],
    eval_ids: set[str],
) -> dict[str, str]:
    """Scan `runs/inkling-v15-stage*/*trajectories*.jsonl` for clean passing train CoTs."""
    best: dict[str, str] = {}
    patterns = (
        str(REPO_ROOT / "runs" / "inkling-v15-stage*" / "distill_trajectories.jsonl"),
        str(REPO_ROOT / "runs" / "inkling-v15-stage*" / "rollout_trajectories.jsonl"),
    )
    paths: list[str] = []
    for pat in patterns:
        paths.extend(sorted(glob.glob(pat)))

    for fp in paths:
        try:
            with open(fp, "r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except Exception:
                        continue
                    tid = str(rec.get("task_id") or rec.get("id") or "")
                    if not tid or tid in eval_ids or tid not in train_ids:
                        continue
                    if rec.get("passed") is not True or rec.get("truncated") is True:
                        continue
                    th = _extract_thinking_only(rec.get("messages") or [])
                    if not th:
                        continue
                    if len(th) < 200 or len(th) > 5000:
                        continue
                    if is_boilerplate_thinking_stub(th):
                        continue
                    if has_repetition_loop(th, threshold=5):
                        continue
                    clipped = _clip_text(th, max_chars=MAX_TRACE_CHARS)
                    # Prefer concise mid-length clean reasoning (closer to 1200 chars)
                    prev = best.get(tid)
                    if prev is None or abs(len(clipped) - 1400) < abs(len(prev) - 1400):
                        best[tid] = clipped
        except Exception:
            continue
    return best


# ---------------------------------------------------------------------------
# Native Bugfix `<root_cause_diff>` Coverage Audit (Read-Only Mirror)
# ---------------------------------------------------------------------------

def _audit_bugfix_row(row: Mapping[str, Any]) -> tuple[bool, bool]:
    """Return `(matched_by_current_opsd_loader, matched_with_wave30b_alias)`."""
    v = row.get("verifier") if isinstance(row.get("verifier"), Mapping) else {}
    gold_vis = ""
    for m in reversed(row.get("messages") or []):
        if m.get("role") == "assistant":
            c = m.get("content", "")
            if isinstance(c, list):
                gold_vis = "".join(str(p.get("text") or "") for p in c if isinstance(p, Mapping) and p.get("type") == "text").strip()
            else:
                gold_vis = str(c or "").strip()
            if gold_vis:
                break

    def _has_diff(ws: Mapping[str, Any], exp: Mapping[str, Any], bug_file: str) -> bool:
        if not ws:
            return False
        if exp:
            cands = [bug_file] if (bug_file and bug_file in exp) else sorted(exp.keys())
            for fn in cands:
                if str(ws.get(fn, "")) != str(exp.get(fn, "")):
                    return True
            return False
        if bug_file and bug_file in ws and gold_vis:
            before = str(ws.get(bug_file, ""))
            m_f = re.search(r"```([A-Za-z0-9_+#-]*)\n(.*?)```", gold_vis, re.S)
            raw_body = m_f.group(2) if m_f else gold_vis
            if '"edits"' in raw_body:
                try:
                    obj = json.loads(raw_body.strip())
                    if isinstance(obj, dict) and isinstance(obj.get("edits"), list):
                        cur = before
                        changed = False
                        for ed in obj["edits"]:
                            if not isinstance(ed, Mapping):
                                continue
                            old_s = str(ed.get("old") or "")
                            new_s = str(ed.get("new") or "")
                            if old_s and old_s in cur:
                                cur = cur.replace(old_s, new_s, 1)
                                changed = True
                        return changed and cur != before
                except Exception:
                    pass
            if m_f and raw_body.strip() and raw_body != before:
                return True
        return False

    ws = v.get("workspace_files") if isinstance(v.get("workspace_files"), Mapping) else {}
    exp = v.get("expected_final_files") if isinstance(v.get("expected_final_files"), Mapping) else {}
    bug_file = str(v.get("bug_file") or "").strip()
    cur_ok = _has_diff(ws, exp, bug_file)
    if cur_ok:
        return True, True
    # Check wave30b alias (`buggy_files` + `target_file`)
    ws2 = v.get("buggy_files") if isinstance(v.get("buggy_files"), Mapping) else {}
    bf2 = str(v.get("target_file") or "").strip()
    alias_ok = _has_diff(ws2, exp, bf2)
    return False, alias_ok


# ---------------------------------------------------------------------------
# Main Parallel Enrichment Pipeline
# ---------------------------------------------------------------------------

def _worker_task(payload: tuple[str, dict[str, Any], float]) -> dict[str, Any]:
    wname, row, timeout_s = payload
    rid = str(row["id"])
    v = row.get("verifier") if isinstance(row.get("verifier"), Mapping) else {}
    t = row.get("task") if isinstance(row.get("task"), Mapping) else {}
    kind = str(v.get("kind") or ("bridge" if t else "unknown"))
    lang = str(v.get("language") or t.get("language") or row.get("language") or "unknown").lower()

    trace_text, event_count, err_note = trace_single_row_native(row, timeout_s=timeout_s)
    return {
        "id": rid,
        "wave": wname,
        "kind": kind,
        "language": lang,
        "native_trace": trace_text,
        "event_count": event_count,
        "error": err_note,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Enrich Waves 30-39 & Wave 33 Bridge with real native runtime traces.")
    ap.add_argument("--workers", type=int, default=8, help="Parallel worker processes (default: 8).")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on target rows processed (0 = all).")
    ap.add_argument("--timeout", type=float, default=DEFAULT_EXEC_TIMEOUT_S, help="Per-task exec timeout in seconds (default: 6.0).")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output sidecar JSONL path.")
    ap.add_argument("--audit", type=Path, default=DEFAULT_AUDIT, help="Output audit JSON path.")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    env = build_base_env()
    # Pre-compile Go AST instrumentor once before fanning out workers
    try:
        ensure_go_instrumentor(env)
    except Exception as exc:
        print(f"[warn] go/ast instrumentor build failed: {exc}", file=sys.stderr)

    # 1. Load ALL Wave 30-39 eval IDs (strict contamination firewall!)
    eval_ids: set[str] = set()
    for epath in sorted(glob.glob(str(REPO_ROOT / "runs" / "wave3*" / "eval.jsonl"))):
        with open(epath, "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    eval_ids.add(str(json.loads(s)["id"]))

    # 2. Load ALL Wave 30-39 train rows (NEVER touch eval.jsonl!)
    target_rows: list[tuple[str, dict[str, Any]]] = []
    all_train_ids: set[str] = set()
    bugfix_total = 0
    bugfix_cur_diff = 0
    bugfix_alias_diff = 0
    bugfix_by_wave: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "current_root_cause_diff": 0, "with_wave30b_alias": 0})

    for tpath in sorted(glob.glob(str(REPO_ROOT / "runs" / "wave3*" / "train.jsonl"))):
        wname = Path(tpath).parent.name
        with open(tpath, "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                rid = str(row["id"])
                if rid in eval_ids:
                    continue
                all_train_ids.add(rid)
                v = row.get("verifier") if isinstance(row.get("verifier"), Mapping) else {}
                t = row.get("task") if isinstance(row.get("task"), Mapping) else {}
                kind = str(v.get("kind") or ("bridge" if t else "unknown"))
                if "bugfix" in kind:
                    bugfix_total += 1
                    cur_ok, alias_ok = _audit_bugfix_row(row)
                    bugfix_by_wave[wname]["total"] += 1
                    if cur_ok:
                        bugfix_cur_diff += 1
                        bugfix_by_wave[wname]["current_root_cause_diff"] += 1
                    if alias_ok:
                        bugfix_alias_diff += 1
                        bugfix_by_wave[wname]["with_wave30b_alias"] += 1
                else:
                    target_rows.append((wname, row))

    if args.limit > 0:
        target_rows = target_rows[: args.limit]

    print(
        f"[enrich] Loaded {len(target_rows)} target rows (exec_json + Wave 33 Bridge), "
        f"{bugfix_total} bugfix rows, {len(eval_ids)} eval firewall IDs. Workers={args.workers}",
        flush=True,
    )

    # 3. Load Source B verified passing clean CoTs
    verified_cots = load_verified_passing_cots(all_train_ids, eval_ids)
    print(f"[enrich] Source B verified passing clean CoTs available: {len(verified_cots)}", flush=True)

    # 4. Run Source A native execution tracers in parallel across local CPUs
    work_items = [(wname, row, float(args.timeout)) for wname, row in target_rows]
    results: list[dict[str, Any]] = []
    if args.workers <= 1:
        for idx, item in enumerate(work_items, 1):
            results.append(_worker_task(item))
            if idx % 100 == 0:
                print(f"[enrich] Progress {idx}/{len(work_items)} ({time.monotonic() - t0:.1f}s)", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_worker_task, item) for item in work_items]
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                done += 1
                try:
                    results.append(fut.result())
                except Exception as exc:
                    results.append({
                        "id": "",
                        "wave": "unknown",
                        "kind": "unknown",
                        "language": "unknown",
                        "native_trace": "",
                        "event_count": 0,
                        "error": f"worker_crash:{exc}",
                    })
                if done % 100 == 0 or done == len(work_items):
                    print(f"[enrich] Progress {done}/{len(work_items)} ({time.monotonic() - t0:.1f}s)", flush=True)

    # Sort deterministically by original order
    order_map = {str(r["id"]): idx for idx, (_, r) in enumerate(target_rows)}
    results.sort(key=lambda x: order_map.get(x["id"], 10**9))

    # 5. Merge Source A (preferred) + Source B fallback, enforce hygiene invariants
    out_records: list[dict[str, Any]] = []
    by_wave: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "covered": 0, "native_exec_trace": 0, "verified_passing_cot": 0, "tool_call_fallback": 0})
    by_lang: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "covered": 0, "native_exec_trace": 0, "verified_passing_cot": 0, "tool_call_fallback": 0})
    failures: Counter[str] = Counter()
    trace_lengths: list[int] = []
    boilerplate_count = 0
    eval_contamination_count = 0

    for res in results:
        rid = res["id"]
        if not rid:
            continue
        wname = res["wave"]
        lang = res["language"]
        kind = res["kind"]
        by_wave[wname]["total"] += 1
        by_lang[lang]["total"] += 1

        trace_text = ""
        source = ""
        ev_cnt = 0
        if res["native_trace"]:
            trace_text = res["native_trace"]
            tr_lines = [ln.strip() for ln in trace_text.splitlines() if ln.strip()]
            is_tool_only = bool(tr_lines) and all(ln.startswith("io ") for ln in tr_lines)
            source = "tool_call_fallback" if is_tool_only else "native_exec_trace"
            ev_cnt = int(res["event_count"])
        elif rid in verified_cots:
            trace_text = verified_cots[rid]
            source = "verified_passing_cot"
            ev_cnt = len(trace_text.splitlines())

        if not trace_text:
            failures[res["error"] or f"missing:{lang}"] += 1
            continue

        # Strict hygiene checks
        if rid in eval_ids:
            eval_contamination_count += 1
            continue
        if is_boilerplate_thinking_stub(trace_text):
            boilerplate_count += 1
            continue

        rec = {
            "id": rid,
            "wave": wname,
            "kind": kind,
            "language": lang,
            "source": source,
            "trace": trace_text,
            "trace_chars": len(trace_text),
            "event_count": ev_cnt,
        }
        out_records.append(rec)
        trace_lengths.append(len(trace_text))
        by_wave[wname]["covered"] += 1
        by_wave[wname][source] += 1
        by_lang[lang]["covered"] += 1
        by_lang[lang][source] += 1

    assert eval_contamination_count == 0, f"Eval contamination detected: {eval_contamination_count}"
    assert boilerplate_count == 0, f"Boilerplate stubs leaked: {boilerplate_count}"

    # 6. Write outputs atomically
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.output.with_suffix(".jsonl.tmp")
    with open(tmp_out, "w", encoding="utf-8") as fh:
        for rec in out_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_out.replace(args.output)

    total_targets = len(target_rows)
    total_covered = len(out_records)
    native_cnt = sum(1 for r in out_records if r["source"] == "native_exec_trace")
    cot_cnt = sum(1 for r in out_records if r["source"] == "verified_passing_cot")

    audit = {
        "schema": "lm.exe/privileged-traces-audit/v1",
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "output_path": str(args.output),
        "target_rows_total": total_targets,
        "covered_total": total_covered,
        "coverage_pct": round(100.0 * total_covered / max(1, total_targets), 2),
        "source_counts": {
            "native_exec_trace": native_cnt,
            "verified_passing_cot": cot_cnt,
        },
        "trace_chars_stats": {
            "median": int(statistics.median(trace_lengths)) if trace_lengths else 0,
            "mean": round(statistics.mean(trace_lengths), 1) if trace_lengths else 0.0,
            "min": min(trace_lengths) if trace_lengths else 0,
            "max": max(trace_lengths) if trace_lengths else 0,
        },
        "hygiene": {
            "boilerplate_stubs": boilerplate_count,
            "eval_ids_checked": len(eval_ids),
            "eval_contamination_count": eval_contamination_count,
        },
        "by_wave": {
            w: {
                **d,
                "coverage_pct": round(100.0 * d["covered"] / max(1, d["total"]), 2),
            }
            for w, d in sorted(by_wave.items())
        },
        "by_language": {
            l: {
                **d,
                "coverage_pct": round(100.0 * d["covered"] / max(1, d["total"]), 2),
            }
            for l, d in sorted(by_lang.items(), key=lambda kv: (-kv[1]["total"], kv[0]))
        },
        "native_bugfix_root_cause_diff_audit": {
            "total_bugfix_rows": bugfix_total,
            "current_opsd_loader_covered": bugfix_cur_diff,
            "current_opsd_loader_pct": round(100.0 * bugfix_cur_diff / max(1, bugfix_total), 2),
            "with_wave30b_buggy_files_alias": bugfix_alias_diff,
            "with_wave30b_alias_pct": round(100.0 * bugfix_alias_diff / max(1, bugfix_total), 2),
            "by_wave": dict(sorted(bugfix_by_wave.items())),
        },
        "top_failures": dict(failures.most_common(25)),
    }

    args.audit.parent.mkdir(parents=True, exist_ok=True)
    tmp_audit = args.audit.with_suffix(".json.tmp")
    tmp_audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_audit.replace(args.audit)

    print(
        f"[enrich] DONE in {audit['elapsed_seconds']}s: "
        f"{total_covered}/{total_targets} ({audit['coverage_pct']}%) covered "
        f"[native={native_cnt}, verified_cot={cot_cnt}], "
        f"median={audit['trace_chars_stats']['median']} chars, "
        f"boilerplate={boilerplate_count}, eval_leak={eval_contamination_count}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
