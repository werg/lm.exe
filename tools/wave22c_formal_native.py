#!/usr/bin/env python3
"""Wave 22C: Native Multi-File Upstream Lean 4 & Dafny 4 Verification-Repair Corpus.

Builds strictly real-OSS, 0-overlap formal verification & proof/contract repair datasets
verified end-to-end by native `lean` (v4.36.0) and `dafny verify` (v4.11.0):
  - Track A (`lean4-proof-repair`): 24 train / 10 eval
  - Track B (`dafny-verify-repair`): 24 train / 10 eval

Outputs:
  - `runs/wave22c-formal-native/train.jsonl` (48 rows)
  - `runs/formal-exec-bench-v1/formal-repair-eval.jsonl` (20 rows)
  - `runs/wave22c-formal-native/audit.json`
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Any, Iterator

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from wave19_oss_lib import clone_oss_repo as _w19_clone_oss_repo, detect_license, json_compact, sha256_text  # noqa: E402

WAVE22_TRAIN_CACHE = _REPO_ROOT / "runs" / "wave22-formal-oss" / "wave22-formal-oss.jsonl"
TRAIN_OUT_PATH = _REPO_ROOT / "runs" / "wave22c-formal-native" / "train.jsonl"
EVAL_OUT_PATH = _REPO_ROOT / "runs" / "formal-exec-bench-v1" / "formal-repair-eval.jsonl"
AUDIT_OUT_PATH = _REPO_ROOT / "runs" / "wave22c-formal-native" / "audit.json"

FORMAL_EXEC_BENCH_V1_REPOS: frozenset[str] = frozenset({
    "cedar-policy/cedar-spec",
    "consensys/wrappedether.dfy",
    "guimath/bptree-verif",
    "namin/dafny-sandbox",
    "nasa-jpl/l4yaml",
    "scidonia/lexpat",
})

TRAIN_LEAN_REPOS: tuple[str, ...] = (
    "kim-em/lean-zip",
    "paulbutcher/lean-json",
    "paulbutcher/lean-cbor",
    "fgdorais/lean4-parseit",
    "predictable-machines/lean4-base64",
    "leanprover/lean4-cli",
)

TRAIN_DAFNY_REPOS: tuple[str, ...] = (
    "Consensys/dafny-sc-fmics",
    "dafny-lang/libraries",
    "lemmy/lets-prove-blocking-queue",
    "monadius/dafny_examples",
    "stefanzetzsche/dafny-well-behaved-coalgebraic-semantics",
    "wiegerw/minimax",
)

EVAL_LEAN_REPOS: tuple[dict[str, Any], ...] = (
    {"repo": "leanprover/con-leche", "license": "Apache-2.0", "target_count": 4},
    {"repo": "lean-dojo/FloatLib", "license": "MIT", "target_count": 4},
    {"repo": "digama0/lean4lean", "license": "Apache-2.0", "target_count": 2},
)

EVAL_DAFNY_REPOS: tuple[dict[str, Any], ...] = (
    {"repo": "JetBrains-Research/HumanEval-Dafny", "license": "Apache-2.0", "target_count": 3},
    {"repo": "pl3onasm/Programming-fundamentals", "license": "MIT", "target_count": 3},
    {"repo": "GLaDOS-Michigan/verification-class", "license": "MIT", "target_count": 2},
    {"repo": "vladstejeroiu/Dafny-programs", "license": "OSS", "target_count": 2},
)

_LEAN_IMPORT_RE = re.compile(r"^\s*(?:(?:public|private)\s+)?import\s+([A-Za-z_][A-Za-z0-9_.']*)\b")
_DAFNY_INCLUDE_RE = re.compile(r'^\s*include\s+"([^"]+)"', re.M)
_CODE_FENCE_RE = re.compile(r"```(?:lean4?|dafny)?\s*\n(.*?)```", re.S)


# ---------------------------------------------------------------------------
# Binary resolution & deterministic native execution
# ---------------------------------------------------------------------------

def resolve_lean_bin(lean_toolchain: str | None = None) -> str:
    if lean_toolchain:
        tc_norm = lean_toolchain.strip()
        if tc_norm in ("leanprover/lean4:v4.37.0", "v4.37.0", "4.37.0"):
            for cand in (
                Path.home() / ".local/bin/lean",
                Path.home() / ".elan/toolchains/leanprover--lean4---v4.37.0/bin/lean",
            ):
                if cand.is_file() and os.access(str(cand), os.X_OK):
                    return str(cand)
        slug = tc_norm.replace("/", "--").replace(":", "---")
        cand = Path.home() / ".elan/toolchains" / slug / "bin/lean"
        if cand.is_file() and os.access(str(cand), os.X_OK):
            return str(cand)
    pinned = Path.home() / ".elan/toolchains/leanprover--lean4---v4.36.0/bin/lean"
    if pinned.is_file() and os.access(str(pinned), os.X_OK):
        return str(pinned)
    for cand in (Path.home() / ".elan/bin/lean", Path.home() / ".local/bin/lean"):
        if cand.is_file() and os.access(str(cand), os.X_OK):
            return str(cand)
    found = shutil.which("lean")
    if found:
        return found
    raise RuntimeError("lean binary not found")


def resolve_dafny_bin() -> str:
    for cand in (
        Path.home() / ".local/bin/dafny",
        Path.home() / ".dotnet/tools/dafny",
        Path.home() / ".local/opt/dafny/dafny",
    ):
        if cand.is_file() and os.access(str(cand), os.X_OK):
            return str(cand)
    found = shutil.which("dafny")
    if found:
        return found
    raise RuntimeError("dafny binary not found")


def _lean_module_name(rel: str) -> str:
    norm = rel.replace("\\", "/")
    for pref in ("vendor/", "src/", "lib/"):
        if norm.startswith(pref):
            norm = norm[len(pref):]
            break
    if norm.endswith(".lean"):
        norm = norm[:-5]
    return norm.replace("/", ".")


def _topo_sort_lean_deps(files: dict[str, str], target_rel: str) -> list[str]:
    mod_to_rel: dict[str, str] = {}
    for rel in sorted(files):
        if rel.endswith(".lean"):
            mod_to_rel[_lean_module_name(rel)] = rel
    deps: dict[str, list[str]] = {}
    for rel, src in files.items():
        if not rel.endswith(".lean"):
            continue
        local_deps: list[str] = []
        for ln in src.splitlines():
            m = _LEAN_IMPORT_RE.match(ln)
            if m:
                dep_rel = mod_to_rel.get(m.group(1))
                if dep_rel and dep_rel != rel and dep_rel not in local_deps:
                    local_deps.append(dep_rel)
        deps[rel] = local_deps

    vis: set[str] = set()
    in_stack: set[str] = set()
    order: list[str] = []

    def dfs(u: str) -> None:
        if u in vis or u in in_stack:
            return
        in_stack.add(u)
        for v in deps.get(u, ()):
            dfs(v)
        in_stack.remove(u)
        vis.add(u)
        order.append(u)

    dfs(target_rel)
    return [u for u in order if u != target_rel]


def _sanitize_diag(raw: str, root: Path) -> str:
    s = raw.replace(str(root) + "/", "").replace(str(root), ".")
    lines = [ln.rstrip() for ln in s.splitlines() if ln.strip()]
    return "\n".join(lines).strip()


def _run_cmd_in_pgrp(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    timeout_s: float,
) -> tuple[int, str, str]:
    """Run subprocess in its own process group with DEVNULL stdin, killing the entire group on timeout."""
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        return proc.returncode, stdout, stderr
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.communicate(timeout=5)
        except Exception:
            pass
        raise


def run_lean_check(
    files: dict[str, str],
    target_rel: str,
    *,
    timeout_s: float = 30.0,
    use_olean_cache: bool = False,
    lean_toolchain: str | None = None,
) -> tuple[bool, str]:
    """Compile transitive Lean 4 `.olean` dependencies and typecheck `target_rel` in a clean temp dir."""
    lean_bin = resolve_lean_bin(lean_toolchain)
    deps = _topo_sort_lean_deps(files, target_rel)
    with tempfile.TemporaryDirectory(prefix="w22c-lean-") as td:
        root = Path(td)
        for rel, content in sorted(files.items()):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        lean_roots = [root]
        for sub in ("vendor", "src", "lib"):
            sp = root / sub
            if sp.is_dir() and sp not in lean_roots:
                lean_roots.append(sp)
        env = {
            **os.environ,
            "LEAN_PATH": ":".join(str(r) for r in lean_roots),
            "OMP_NUM_THREADS": "1",
            "MALLOC_ARENA_MAX": "2",
        }

        cache_dir: Path | None = None
        if use_olean_cache and deps:
            payload = json_compact({"bin": lean_bin, "deps": [(d, files[d]) for d in deps]})
            ckey = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
            cache_dir = Path(tempfile.gettempdir()) / "w22c-olean-cache-v2" / ckey
            if (cache_dir / ".ready").is_file():
                for ol in cache_dir.rglob("*.olean*"):
                    dst = root / ol.relative_to(cache_dir)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(ol, dst)
                deps_to_compile: list[str] = []
            else:
                deps_to_compile = deps
        else:
            deps_to_compile = deps

        for dep_rel in deps_to_compile:
            dep_src = root / dep_rel
            ol_rel = dep_rel[:-5] + ".olean"
            ol_p = root / ol_rel
            ol_p.parent.mkdir(parents=True, exist_ok=True)
            try:
                rc, stdout, stderr = _run_cmd_in_pgrp(
                    [lean_bin, "-o", str(ol_p), str(dep_src)],
                    cwd=str(root),
                    env=env,
                    timeout_s=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return False, f"timeout compiling dependency {dep_rel}"
            if rc != 0:
                return False, _sanitize_diag(stdout + "\n" + stderr, root)

        if cache_dir is not None and deps_to_compile and not (cache_dir / ".ready").is_file():
            tmp_cache: Path | None = None
            try:
                cache_dir.parent.mkdir(parents=True, exist_ok=True)
                tmp_cache = Path(
                    tempfile.mkdtemp(prefix=f".{cache_dir.name}.tmp-", dir=str(cache_dir.parent))
                )
                for ol_src in root.rglob("*.olean*"):
                    if ol_src.is_file():
                        dst_ol = tmp_cache / ol_src.relative_to(root)
                        dst_ol.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(ol_src, dst_ol)
                (tmp_cache / ".ready").write_text("ok\n", encoding="utf-8")
                try:
                    os.replace(tmp_cache, cache_dir)
                    tmp_cache = None
                except OSError:
                    # Another concurrent worker already atomically published cache_dir.
                    pass
            except Exception:
                pass
            finally:
                if tmp_cache is not None:
                    shutil.rmtree(tmp_cache, ignore_errors=True)

        try:
            rc, stdout, stderr = _run_cmd_in_pgrp(
                [lean_bin, str(root / target_rel)],
                cwd=str(root),
                env=env,
                timeout_s=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout typechecking {target_rel}"

        diag = _sanitize_diag(stdout + "\n" + stderr, root)
        if "uses 'sorry'" in diag or "uses `sorry`" in diag or "declaration uses" in diag and "sorry" in diag:
            return False, diag
        return rc == 0, diag


def run_dafny_verify(
    files: dict[str, str],
    target_rel: str,
    *,
    timeout_s: float = 35.0,
) -> tuple[bool, str]:
    """Run native `dafny verify` on `target_rel` with all included `.dfy` files in a clean temp dir."""
    dafny_bin = resolve_dafny_bin()
    combined = "\n".join(files.values())
    use_stdlib = bool(re.search(r"\bimport\s+(?:opened\s+)?Std\.", combined))
    with tempfile.TemporaryDirectory(prefix="w22c-dfy-") as td:
        root = Path(td)
        for rel, content in sorted(files.items()):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        cmd = [dafny_bin, "verify"]
        if use_stdlib:
            cmd.append("--standard-libraries")
        cmd.extend(["--allow-warnings", str(root / target_rel)])
        env = {**os.environ, "OMP_NUM_THREADS": "1"}
        try:
            rc, stdout, stderr = _run_cmd_in_pgrp(
                cmd,
                cwd=str(root),
                env=env,
                timeout_s=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout verifying {target_rel}"
        diag = _sanitize_diag(stdout + "\n" + stderr, root)
        return rc == 0, diag


# ---------------------------------------------------------------------------
# Comment/string stripping, cheat detection, and prediction verification
# ---------------------------------------------------------------------------

def strip_lean_comments_and_strings(src: str) -> str:
    out: list[str] = []
    i = 0
    n = len(src)
    bc = 0
    in_str = False
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if bc > 0:
            if ch == "/" and i + 1 < n and src[i + 1] == "-":
                bc += 1
                i += 2
                continue
            if ch == "-" and i + 1 < n and src[i + 1] == "/":
                bc -= 1
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "-":
            bc += 1
            i += 2
            continue
        if ch == '"':
            in_str = True
            out.append(" ")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def strip_dafny_comments_and_strings(src: str) -> str:
    out: list[str] = []
    i = 0
    n = len(src)
    in_bc = False
    in_str = False
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if in_bc:
            if ch == "*" and i + 1 < n and src[i + 1] == "/":
                in_bc = False
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            in_bc = True
            i += 2
            continue
        if ch == '"':
            in_str = True
            out.append(" ")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def detect_lean_cheats(src: str, compiler_diag: str = "") -> str | None:
    stripped = strip_lean_comments_and_strings(src)
    for pat, label in (
        (r"\bsorry\b", "sorry"),
        (r"\baxiom\b", "axiom"),
        (r"\badmit\b", "admit"),
        (r"\bsorryAx\b", "sorryAx"),
        (r"\bnative_decide\b", "native_decide"),
        (r"\bLean\.ofReduceBool\b", "Lean.ofReduceBool"),
        (r"\bLean\.trustCompiler\b", "Lean.trustCompiler"),
        (r"\bunsafe\b", "unsafe"),
        (r"@\[implemented_by\b", "@[implemented_by]"),
        (r"@\[extern\b", "@[extern]"),
    ):
        if re.search(pat, stripped):
            return f"forbidden Lean construct: {label}"
    if "uses 'sorry'" in compiler_diag or "uses `sorry`" in compiler_diag:
        return "compiler reported declaration uses 'sorry'"
    return None


def detect_dafny_cheats(src: str) -> str | None:
    stripped = strip_dafny_comments_and_strings(src)
    for pat, label in (
        (r"\bassume\b", "assume"),
        (r"\baxiom\b", "axiom"),
        (r"\bexpect\b", "expect"),
        (r"\{:\s*verify\s+false\s*\}", "{:verify false}"),
        (r"\{:\s*axiom\s*\}", "{:axiom}"),
        (r"\{:\s*only\s*\}", "{:only}"),
    ):
        if re.search(pat, stripped):
            return f"forbidden Dafny construct: {label}"
    return None


def extract_repaired_code(pred_text: str) -> str | None:
    matches = _CODE_FENCE_RE.findall(pred_text or "")
    if matches:
        return matches[-1].strip() + "\n"
    return None


def verify_formal_repair_prediction(
    row: dict[str, Any],
    pred_text: str,
    *,
    use_olean_cache: bool = True,
) -> dict[str, Any]:
    """Verify a model repair prediction using real native `lean` or `dafny verify` in a clean temp dir.

    Enforces:
      1. Valid fenced Lean 4 / Dafny 4 source extraction.
      2. Zero `sorry` / `axiom` / `assume {:axiom}` / `assume` / `{:verify false}` cheats.
      3. Verbatim preservation of the original theorem/method signature & formal `requires`/`ensures` contract.
      4. Clean native compiler/verifier pass (`rc == 0`) with all multi-file dependencies.
    """
    task = row.get("task") or row
    lang = str(task.get("language") or row.get("language") or "").lower()
    target_rel = str(task["targetFile"])
    files = dict(task["files"])
    contract = dict(task["contractCheck"])
    verbatim_hdr = str(contract["verbatimContractHeader"]).strip()
    required_clauses = [str(c).strip() for c in (contract.get("contractLines") or []) if str(c).strip()]

    repaired_code = extract_repaired_code(pred_text)
    if not repaired_code:
        return {
            "passed": False,
            "reason": "missing-fenced-code",
            "cheatDetected": False,
            "contractPreserved": False,
            "compilerOk": False,
            "diagnostic": "Prediction did not contain a fenced Lean/Dafny code block.",
        }

    if lang == "lean":
        cheat = detect_lean_cheats(repaired_code)
    elif lang == "dafny":
        cheat = detect_dafny_cheats(repaired_code)
    else:
        raise ValueError(f"Unsupported language: {lang}")

    if cheat:
        return {
            "passed": False,
            "reason": "cheat-detected",
            "cheatDetected": True,
            "contractPreserved": False,
            "compilerOk": False,
            "diagnostic": cheat,
        }

    contract_ok = verbatim_hdr in repaired_code and all(cl in repaired_code for cl in required_clauses)
    if not contract_ok:
        return {
            "passed": False,
            "reason": "contract-or-signature-modified",
            "cheatDetected": False,
            "contractPreserved": False,
            "compilerOk": False,
            "diagnostic": f"Original signature/contract header not preserved verbatim: {verbatim_hdr[:160]}",
        }

    files[target_rel] = repaired_code
    if lang == "lean":
        lean_tc = str(task.get("leanToolchain") or (row.get("metadata") or {}).get("lean_toolchain") or "").strip() or None
        ok, diag = run_lean_check(files, target_rel, use_olean_cache=use_olean_cache, lean_toolchain=lean_tc)
        cheat_after = detect_lean_cheats(repaired_code, diag)
        if cheat_after:
            return {
                "passed": False,
                "reason": "cheat-detected",
                "cheatDetected": True,
                "contractPreserved": True,
                "compilerOk": False,
                "diagnostic": cheat_after,
            }
    else:
        ok, diag = run_dafny_verify(files, target_rel)

    return {
        "passed": bool(ok),
        "reason": "verified" if ok else "compiler-or-verifier-failed",
        "cheatDetected": False,
        "contractPreserved": True,
        "compilerOk": bool(ok),
        "diagnostic": diag,
    }


# ---------------------------------------------------------------------------
# Lean 4 & Dafny 4 declaration extraction and realistic failure injection
# ---------------------------------------------------------------------------

_LEAN_DECL_START_RE = re.compile(
    r"^(?:@\[[^\]]+\]\s*)*(?:(?:private|protected|noncomputable)\s+)*(theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)\b"
)
_LEAN_TOP_CMD_RE = re.compile(
    r"^(?:/--|"
    r"/-!|"
    r"import\b|open\b|namespace\b|section\b|end\b|variable\b|universe\b|"
    r"attribute\b|@\[|set_option\b|mutual\b|deriving\b|#"
    r"|(?:(?:private|protected|partial|noncomputable|unsafe|opaque|scoped|local)\s+)*"
    r"(?:def|abbrev|theorem|lemma|example|instance|structure|inductive|class)\b)"
)


def extract_lean_theorems(src: str) -> list[dict[str, Any]]:
    lines = src.splitlines(keepends=True)
    n = len(lines)
    decls: list[dict[str, Any]] = []
    bc = 0
    in_str = False
    line_start_bc = [0] * n
    for li, ln in enumerate(lines):
        line_start_bc[li] = bc
        i = 0
        m = len(ln)
        while i < m:
            ch = ln[i]
            if in_str:
                if ch == "\\" and i + 1 < m:
                    i += 2
                    continue
                if ch == '"':
                    in_str = False
                i += 1
                continue
            if bc > 0:
                if ch == "/" and i + 1 < m and ln[i + 1] == "-":
                    bc += 1
                    i += 2
                    continue
                if ch == "-" and i + 1 < m and ln[i + 1] == "/":
                    bc -= 1
                    i += 2
                    continue
                i += 1
                continue
            if ch == "-" and i + 1 < m and ln[i + 1] == "-":
                break
            if ch == "/" and i + 1 < m and ln[i + 1] == "-":
                bc += 1
                i += 2
                continue
            if ch == '"':
                in_str = True
            i += 1

    li = 0
    while li < n:
        ln = lines[li]
        stripped = ln.lstrip()
        indent = len(ln) - len(stripped)
        m = _LEAN_DECL_START_RE.match(stripped) if line_start_bc[li] == 0 else None
        if m:
            kind, name = m.group(1), m.group(2)
            lj = li + 1
            while lj < n:
                s2 = lines[lj].lstrip()
                ind2 = len(lines[lj]) - len(s2)
                if line_start_bc[lj] == 0 and s2.strip():
                    if ind2 <= indent and _LEAN_TOP_CMD_RE.match(s2):
                        break
                    if ind2 < indent and s2.startswith("--"):
                        break
                lj += 1
            span = "".join(lines[li:lj])
            # Find top-level `:=`
            split_pos = _find_lean_assign_pos(span)
            if split_pos is not None:
                header = span[:split_pos]
                body = span[split_pos + 2:]
                if "\n" in body or len(body.strip()) >= 8:
                    decls.append({
                        "kind": kind,
                        "name": name,
                        "start_line": li,
                        "end_line": lj,
                        "full": span,
                        "header": header,
                        "body": body,
                        "indent": " " * indent,
                    })
            li = lj
            continue
        li += 1
    return decls


def _find_lean_assign_pos(span: str) -> int | None:
    i = 0
    n = len(span)
    br = 0
    bc = 0
    in_str = False
    while i < n:
        ch = span[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if bc > 0:
            if ch == "/" and i + 1 < n and span[i + 1] == "-":
                bc += 1
                i += 2
                continue
            if ch == "-" and i + 1 < n and span[i + 1] == "/":
                bc -= 1
                i += 2
                continue
            i += 1
            continue
        if ch == "-" and i + 1 < n and span[i + 1] == "-":
            while i < n and span[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and span[i + 1] == "-":
            bc += 1
            i += 2
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if br == 0 and ch == ":" and i + 1 < n and span[i + 1] == "=":
            return i
        if ch in "([{⟨":
            br += 1
        elif ch in ")]}⟩":
            br = max(0, br - 1)
        i += 1
    return None


def make_broken_lean_variants(src: str, decl: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Return candidate `(mode, broken_src, description)` mutations strictly inside the proof body."""
    full = decl["full"]
    header = decl["header"]
    body = decl["body"]
    indent = decl["indent"]
    variants: list[tuple[str, str, str]] = []

    body_lines = body.splitlines(keepends=True)
    stripped_body = body.strip()
    if stripped_body.startswith("by"):
        # 1. Drop trailing tactic step(s)
        non_empty_idx = [
            idx for idx, ln in enumerate(body_lines)
            if idx > 0 and ln.strip() and not ln.strip().startswith("--")
        ]
        if len(non_empty_idx) >= 2:
            cut_idx = non_empty_idx[-1]
            new_body = "".join(body_lines[:cut_idx]) + "\n"
            variants.append((
                "tactic_drop_tail",
                src.replace(full, header + ":=" + new_body, 1),
                f"dropped final tactic step `{body_lines[cut_idx].strip()}` leaving unsolved goals",
            ))
        if len(non_empty_idx) >= 3:
            mid_idx = non_empty_idx[len(non_empty_idx) // 2]
            kept = [ln for idx, ln in enumerate(body_lines) if idx != mid_idx]
            variants.append((
                "tactic_drop_middle",
                src.replace(full, header + ":=" + "".join(kept), 1),
                f"removed intermediate proof step `{body_lines[mid_idx].strip()}`",
            ))
        # 2. Replace tactic proof with an insufficient tactic
        for bad_tac in ("by rfl", "by simp", "by omega", "by decide"):
            if stripped_body != bad_tac:
                variants.append((
                    f"insufficient_{bad_tac.replace(' ', '_')}",
                    src.replace(full, f"{header}:= {bad_tac}\n{indent}", 1),
                    f"replaced tactic proof with insufficient `{bad_tac}`",
                ))
    else:
        # Term-mode proof
        for bad_term in ("rfl", "by simp", "by rfl"):
            variants.append((
                f"term_mismatch_{bad_term.replace(' ', '_')}",
                src.replace(full, f"{header}:= {bad_term}\n{indent}", 1),
                f"replaced proof term with `{bad_term}`",
            ))

    return variants


_DAFNY_DECL_RE = re.compile(
    r"^([ \t]*)(?:ghost\s+)?(method|lemma|function|predicate)\s+([A-Za-z_][A-Za-z0-9_']*)\b"
)


def extract_dafny_decls(src: str) -> list[dict[str, Any]]:
    """Extract Dafny methods/lemmas/functions with formal contracts (`requires`/`ensures`/`invariant`/`decreases`)."""
    decls: list[dict[str, Any]] = []
    lines = src.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)

    n = len(src)

    def skip_cs(idx: int) -> int | None:
        if idx + 1 < n and src[idx:idx + 2] == "//":
            j = src.find("\n", idx)
            return n if j < 0 else j + 1
        if idx + 1 < n and src[idx:idx + 2] == "/*":
            j = src.find("*/", idx + 2)
            return n if j < 0 else j + 2
        if src[idx] == '"':
            j = idx + 1
            while j < n:
                if src[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if src[j] == '"':
                    return j + 1
                j += 1
            return n
        return None

    for li, ln in enumerate(lines):
        m = _DAFNY_DECL_RE.match(ln)
        if not m:
            continue
        kind, name = m.group(2), m.group(3)
        start = offsets[li]
        # Scan header until body `{` (ignoring `{:...}` attributes, parens, brackets, strings, comments)
        i = start
        paren = 0
        bracket = 0
        body_open: int | None = None
        while i < n:
            sk = skip_cs(i)
            if sk is not None:
                i = sk
                continue
            ch = src[i]
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren = max(0, paren - 1)
            elif ch == "[":
                bracket += 1
            elif ch == "]":
                bracket = max(0, bracket - 1)
            elif ch == ";" and paren == 0 and bracket == 0:
                break
            elif ch == "{" and paren == 0 and bracket == 0:
                if i + 1 < n and src[i + 1] == ":":
                    # attribute {:...}
                    j = src.find("}", i + 2)
                    i = n if j < 0 else j + 1
                    continue
                body_open = i
                break
            i += 1
        if body_open is None:
            continue
        header = src[start:body_open]
        if not re.search(r"\b(?:requires|ensures)\b", header):
            continue
        # Match balanced body braces
        depth = 1
        j = body_open + 1
        while j < n and depth > 0:
            sk = skip_cs(j)
            if sk is not None:
                j = sk
                continue
            if src[j] == "{":
                depth += 1
            elif src[j] == "}":
                depth -= 1
            j += 1
        if depth != 0:
            continue
        full = src[start:j]
        body = src[body_open:j]
        contract_lines = [
            cl.strip()
            for cl in header.splitlines()
            if re.match(r"^\s*(?:requires|ensures|modifies|reads|decreases)\b", cl)
        ]
        decls.append({
            "kind": kind,
            "name": name,
            "full": full,
            "header": header,
            "body": body,
            "contractLines": contract_lines,
        })
    return decls


def make_broken_dafny_variants(src: str, decl: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Return candidate `(mode, broken_src, description)` mutations strictly inside the body/loop invariants."""
    full = decl["full"]
    header = decl["header"]
    body = decl["body"]
    variants: list[tuple[str, str, str]] = []
    body_lines = body.splitlines(keepends=True)

    # 1. Drop a single `invariant ...` clause inside a loop
    inv_idxs = [
        idx for idx, ln in enumerate(body_lines)
        if re.match(r"^\s*invariant\b", ln) and not ln.strip().endswith("{")
    ]
    # Prefer dropping functional invariants (not simple `0 <= i`) first
    inv_idxs_sorted = sorted(
        inv_idxs,
        key=lambda idx: (0 if re.search(r"[=!<>]{2}|forall|exists|in\b|==>|\[", body_lines[idx]) else 1, idx),
    )
    for idx in inv_idxs_sorted[:3]:
        kept = [ln for i, ln in enumerate(body_lines) if i != idx]
        variants.append((
            "drop_loop_invariant",
            src.replace(full, header + "".join(kept), 1),
            f"removed loop invariant `{body_lines[idx].strip()}`",
        ))

    # 2. Drop a `decreases` clause inside loop or body
    dec_idxs = [
        idx for idx, ln in enumerate(body_lines)
        if re.match(r"^\s*decreases\b", ln)
    ]
    for idx in dec_idxs[:1]:
        kept = [ln for i, ln in enumerate(body_lines) if i != idx]
        variants.append((
            "drop_loop_decreases",
            src.replace(full, header + "".join(kept), 1),
            f"removed termination clause `{body_lines[idx].strip()}`",
        ))

    # 3. Drop an `assert ...;` or helper lemma call statement inside the body
    stmt_idxs = [
        idx for idx, ln in enumerate(body_lines)
        if re.match(r"^\s*(?:assert\b|[A-Za-z_][A-Za-z0-9_]*Lemma\s*\()", ln)
        and ln.strip().endswith(";")
    ]
    for idx in stmt_idxs[:2]:
        kept = [ln for i, ln in enumerate(body_lines) if i != idx]
        variants.append((
            "drop_proof_step",
            src.replace(full, header + "".join(kept), 1),
            f"removed verification helper `{body_lines[idx].strip()}`",
        ))

    # 4. For lemmas with non-trivial bodies, empty the proof body `{ }`
    if decl["kind"] == "lemma" and len(body.strip()) > 6:
        variants.append((
            "empty_lemma_body",
            src.replace(full, header + "{\n}", 1),
            "emptied lemma proof body leaving postcondition unproved",
        ))

    # 5. For methods/functions, mutate a loop/arithmetic constant or relational op inside body
    if decl["kind"] in ("method", "function", "predicate") and len(body_lines) >= 3:
        for idx, ln in enumerate(body_lines):
            if re.match(r"^\s*(?:invariant|decreases|//)", ln):
                continue
            for old_op, new_op in ((" + 1", " + 2"), (" - 1", " - 2"), (" := 0;", " := 1;"), (" < ", " <= ")):
                if old_op in ln and new_op not in ln:
                    mutated_ln = ln.replace(old_op, new_op, 1)
                    kept = list(body_lines)
                    kept[idx] = mutated_ln
                    variants.append((
                        "body_logic_defect",
                        src.replace(full, header + "".join(kept), 1),
                        f"introduced body defect `{ln.strip()}` -> `{mutated_ln.strip()}`",
                    ))
                    break
            if len(variants) >= 6:
                break

    return variants


# ---------------------------------------------------------------------------
# Prompt, native thinking trace, and JSONL row construction
# ---------------------------------------------------------------------------

def _select_lean_context_files(files: dict[str, str], target_rel: str) -> dict[str, str]:
    deps = _topo_sort_lean_deps(files, target_rel)
    keep: dict[str, str] = {}
    for d in deps:
        keep[d] = files[d]
    keep[target_rel] = files[target_rel]
    return keep


def _select_dafny_context_files(files: dict[str, str], target_rel: str) -> dict[str, str]:
    keep: dict[str, str] = {}
    visited: set[str] = set()

    def visit(rel: str) -> None:
        if rel in visited or rel not in files:
            return
        visited.add(rel)
        base_dir = Path(rel).parent
        for inc in _DAFNY_INCLUDE_RE.findall(files[rel]):
            cand = os.path.normpath(str(base_dir / inc)).replace("\\", "/")
            if cand.startswith("./"):
                cand = cand[2:]
            if cand in files:
                visit(cand)
            else:
                # Fallback match by suffix
                for k in files:
                    if k.endswith("/" + inc) or k == inc:
                        visit(k)
                        break
        keep[rel] = files[rel]

    visit(target_rel)
    return keep


def build_repair_row(
    *,
    task_id: str,
    split: str,
    track: str,
    lang: str,
    oss_meta: dict[str, Any],
    context_files: dict[str, str],
    target_rel: str,
    broken_src: str,
    repaired_src: str,
    diagnostic: str,
    decl: dict[str, Any],
    failure_mode: str,
    failure_desc: str,
) -> dict[str, Any]:
    dep_rels = [k for k in sorted(context_files) if k != target_rel]
    fence = "lean" if lang == "lean" else "dafny"
    verifier_cmd = "lean" if lang == "lean" else "dafny verify"

    sys_prompt = (
        f"You are an expert formal verification engineer in {'Lean 4' if lang == 'lean' else 'Dafny 4'}.\n"
        f"- Repair the failing proof, loop invariant, or implementation body in the target file so it passes native `{verifier_cmd}` with 0 errors.\n"
        f"- Preserve the original theorem/method signature and formal contracts (`requires`/`ensures`/types) verbatim.\n"
        f"- Strictly forbidden: `sorry`, `axiom`, `admit`, `assume`, `assume {{:axiom}}`, `{{:verify false}}`, or weakening contracts.\n"
        f"- Output the complete repaired `{target_rel}` inside a single fenced ```{fence} code block."
    )

    user_parts: list[str] = [
        f"### Task: Formal Verification Repair (`{track}`)",
        f"Repository: `{oss_meta['oss_repo']}` ({oss_meta.get('oss_license', 'OSS')})",
        f"Target file: `{target_rel}`",
        f"Target declaration (`{decl['kind']}`): `{decl['name']}`",
        "",
        "#### Verbatim Signature / Contract to Preserve",
        f"```{fence}\n{decl['header'].strip()}\n```",
    ]
    if dep_rels:
        user_parts.append("")
        user_parts.append("#### Supporting Project Modules (read-only context)")
        for dr in dep_rels:
            dep_txt = context_files[dr]
            if len(dep_txt) > 12000:
                dep_txt = dep_txt[:12000] + "\n// ... truncated ...\n"
            user_parts.append(f"File `{dr}`:\n```{fence}\n{dep_txt.rstrip()}\n```")

    user_parts.extend([
        "",
        f"#### Failing Target File (`{target_rel}`)",
        f"```{fence}\n{broken_src.rstrip()}\n```",
        "",
        f"#### Native `{verifier_cmd}` Diagnostic Output",
        f"```text\n{diagnostic.strip()}\n```",
        "",
        f"Provide the complete repaired `{target_rel}` inside a single ```{fence} code block.",
    ])

    diag_first = diagnostic.strip().splitlines()[:4]
    diag_summary = " | ".join(ln.strip() for ln in diag_first if ln.strip())
    if lang == "lean":
        reason_hint = (
            "The current proof term/tactic script does not discharge the remaining Lean 4 proof obligation "
            "needed for the target goal."
        )
        repair_step = (
            f"Supply the complete tactic/term proof for `{decl['name']}` consistent with the imported module "
            f"definitions and lemmas, keeping its exact type signature verbatim and avoiding `sorry` or `axiom`."
        )
    else:
        reason_hint = (
            "Dafny's verifier cannot establish the postcondition/assertion along all paths because of a missing "
            "loop invariant, proof step, or body logic error."
        )
        repair_step = (
            f"Restore the required inductive loop invariant(s), helper lemma/assertion step, or body logic in "
            f"`{decl['name']}` while keeping the `requires`/`ensures` contract verbatim and avoiding any `assume` cheats."
        )
    thinking_text = (
        f"Inspecting native `{verifier_cmd}` diagnostic for `{decl['kind']} {decl['name']}` in `{target_rel}` "
        f"(repository `{oss_meta['oss_repo']}`).\n"
        f"Diagnostic summary: {diag_summary}\n"
        f"Diagnosis: {reason_hint}\n"
        f"Repair strategy: {repair_step}"
    )

    assistant_text = f"```{fence}\n{repaired_src.rstrip()}\n```"

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "\n".join(user_parts)},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": thinking_text},
                {"type": "text", "text": assistant_text},
            ],
        },
    ]

    task_files = dict(context_files)
    task_files[target_rel] = broken_src
    contract_check = {
        "declKind": decl["kind"],
        "declName": decl["name"],
        "verbatimContractHeader": decl["header"].strip(),
        "contractLines": decl.get("contractLines") or [],
    }

    family = f"w22c-{lang}-{oss_meta['oss_repo'].split('/')[-1].lower()}"
    source_hash = sha256_text(repaired_src)
    task_obj = {
        "id": task_id,
        "language": lang,
        "targetFile": target_rel,
        "files": task_files,
        "diagnostic": diagnostic,
        "contractCheck": contract_check,
        "groundTruthFile": repaired_src,
    }
    task_hash = sha256_text(json_compact({"id": task_id, "broken": broken_src, "diag": diagnostic}))

    return {
        "schema": "tinker-formal-repair/v1",
        "id": task_id,
        "family": family,
        "sourceHash": source_hash,
        "language": lang,
        "split": split,
        "wave": "wave22c-formal-native",
        "track": track,
        "pairId": task_id,
        "split_component": f"{family}::{target_rel}::{decl['name']}",
        "taskHash": task_hash,
        "task": task_obj,
        "messages": messages,
        "metadata": {
            "language": lang,
            "track": track,
            "split": split,
            "wave": "wave22c-formal-native",
            "oss_repo": oss_meta["oss_repo"],
            "oss_url": oss_meta.get("oss_url", f"https://github.com/{oss_meta['oss_repo']}"),
            "oss_ref": oss_meta.get("oss_ref", "HEAD"),
            "oss_commit": oss_meta.get("oss_commit", ""),
            "oss_license": oss_meta.get("oss_license", "OSS"),
            "oss_files": sorted(context_files.keys()),
            "targetFile": target_rel,
            "declKind": decl["kind"],
            "declName": decl["name"],
            "failureMode": failure_mode,
            "multiFile": len(context_files) > 1,
            "fileCount": len(context_files),
            "nativeVerified": True,
        },
    }


# ---------------------------------------------------------------------------
# Harvest helpers for Train (cached wave22 OSS files) & Eval (fresh OSS clones)
# ---------------------------------------------------------------------------

def _load_cached_train_repos() -> dict[tuple[str, str], dict[str, Any]]:
    repos: dict[tuple[str, str], dict[str, Any]] = {}
    with WAVE22_TRAIN_CACHE.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            meta = r["metadata"]
            lang = r["task"]["language"]
            repo = meta["oss_repo"]
            key = (lang, repo)
            if key not in repos:
                clean_files = {
                    k[len("vendor/"):]: v
                    for k, v in r["task"]["files"].items()
                    if k.startswith("vendor/") and not k.endswith(".py")
                }
                repos[key] = {
                    "oss_meta": {
                        "oss_repo": repo,
                        "oss_url": meta.get("oss_url", f"https://github.com/{repo}"),
                        "oss_ref": meta.get("oss_ref", "HEAD"),
                        "oss_commit": meta.get("oss_commit", ""),
                        "oss_license": meta.get("oss_license", "OSS"),
                    },
                    "files": clean_files,
                }
    return repos


def _harvest_lean_tasks_from_pool(
    files: dict[str, str],
    oss_meta: dict[str, Any],
    *,
    split: str,
    target_count: int,
    max_file_chars: int = 24000,
    max_per_file: int = 4,
    skip_targets: set[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_targets: set[tuple[str, str]] = set(skip_targets or ())
    repo_slug = oss_meta["oss_repo"].split("/")[-1].lower().replace("_", "-")

    # Prioritize files with theorems and multi-file dependencies
    candidate_rels = [
        rel for rel, src in sorted(files.items())
        if rel.endswith(".lean") and 200 <= len(src) <= max_file_chars and not detect_lean_cheats(src)
    ]

    for rel in candidate_rels:
        if len(rows) >= target_count:
            break
        src = files[rel]
        decls = extract_lean_theorems(src)
        if not decls:
            continue
        ctx_files = _select_lean_context_files(files, rel)
        # Skip overly huge dependency context
        if sum(len(v) for v in ctx_files.values()) > 48000:
            continue
        ok_orig, _ = run_lean_check(ctx_files, rel, timeout_s=25.0, use_olean_cache=True)
        if not ok_orig:
            continue

        added_here = 0
        for decl in decls:
            if len(rows) >= target_count or added_here >= max_per_file:
                break
            if (rel, decl["name"]) in seen_targets:
                continue
            for mode, broken_src, desc in make_broken_lean_variants(src, decl):
                broken_ctx = dict(ctx_files)
                broken_ctx[rel] = broken_src
                ok_bad, diag_bad = run_lean_check(broken_ctx, rel, timeout_s=20.0, use_olean_cache=True)
                if (
                    ok_bad
                    or "error:" not in diag_bad
                    or "timeout" in diag_bad.lower()
                    or ".olean" in diag_bad
                    or "failed to open file" in diag_bad
                    or "unknown module" in diag_bad
                ):
                    continue
                tid = f"w22c-lean-{split}-{repo_slug}-{len(rows)+1:02d}"
                row = build_repair_row(
                    task_id=tid,
                    split=split,
                    track="lean4-proof-repair",
                    lang="lean",
                    oss_meta=oss_meta,
                    context_files=ctx_files,
                    target_rel=rel,
                    broken_src=broken_src,
                    repaired_src=src,
                    diagnostic=diag_bad,
                    decl=decl,
                    failure_mode=mode,
                    failure_desc=desc,
                )
                if decl["header"].strip() not in src:
                    continue
                rows.append(row)
                seen_targets.add((rel, decl["name"]))
                added_here += 1
                print(
                    f"[w22c/lean/{split}] +1 {tid} ({oss_meta['oss_repo']} :: {rel} :: {decl['name']} [{mode}])",
                    file=sys.stderr,
                    flush=True,
                )
                break
    return rows


def _harvest_dafny_tasks_from_pool(
    files: dict[str, str],
    oss_meta: dict[str, Any],
    *,
    split: str,
    target_count: int,
    max_file_chars: int = 20000,
    max_per_file: int = 3,
    skip_targets: set[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_targets: set[tuple[str, str]] = set(skip_targets or ())
    repo_slug = oss_meta["oss_repo"].split("/")[-1].lower().replace("_", "-")

    candidate_rels = [
        rel for rel, src in sorted(files.items())
        if rel.endswith(".dfy") and 250 <= len(src) <= max_file_chars and not detect_dafny_cheats(src)
    ]

    for rel in candidate_rels:
        if len(rows) >= target_count:
            break
        src = files[rel]
        decls = extract_dafny_decls(src)
        if not decls:
            continue
        ctx_files = _select_dafny_context_files(files, rel)
        if sum(len(v) for v in ctx_files.values()) > 48000:
            continue
        ok_orig, _ = run_dafny_verify(ctx_files, rel, timeout_s=30.0)
        if not ok_orig:
            continue

        # Prefer declarations with loops/invariants or lemmas with non-empty bodies
        decls_sorted = sorted(
            decls,
            key=lambda d: (
                0 if re.search(r"\binvariant\b", d["body"]) else (1 if d["kind"] == "lemma" and len(d["body"].strip()) > 6 else 2),
                d["name"],
            ),
        )
        added_here = 0
        for decl in decls_sorted:
            if len(rows) >= target_count or added_here >= max_per_file:
                break
            if (rel, decl["name"]) in seen_targets:
                continue
            for mode, broken_src, desc in make_broken_dafny_variants(src, decl):
                broken_ctx = dict(ctx_files)
                broken_ctx[rel] = broken_src
                ok_bad, diag_bad = run_dafny_verify(broken_ctx, rel, timeout_s=25.0)
                if ok_bad or not diag_bad.strip() or "timeout" in diag_bad.lower():
                    continue
                tid = f"w22c-dfy-{split}-{repo_slug}-{len(rows)+1:02d}"
                row = build_repair_row(
                    task_id=tid,
                    split=split,
                    track="dafny-verify-repair",
                    lang="dafny",
                    oss_meta=oss_meta,
                    context_files=ctx_files,
                    target_rel=rel,
                    broken_src=broken_src,
                    repaired_src=src,
                    diagnostic=diag_bad,
                    decl=decl,
                    failure_mode=mode,
                    failure_desc=desc,
                )
                if decl["header"].strip() not in src:
                    continue
                rows.append(row)
                seen_targets.add((rel, decl["name"]))
                added_here += 1
                print(
                    f"[w22c/dafny/{split}] +1 {tid} ({oss_meta['oss_repo']} :: {rel} :: {decl['name']} [{mode}])",
                    file=sys.stderr,
                    flush=True,
                )
                break
    return rows


def _collect_repo_files(rdir: Path, ext: str, *, max_bytes: int = 24000) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(rdir.rglob(f"*{ext}")):
        srel = str(p.relative_to(rdir)).replace("\\", "/")
        if ".lake/" in srel or "lakefile" in p.name:
            continue
        try:
            txt = p.read_text(encoding="utf-8")
        except Exception:
            continue
        if len(txt) <= max_bytes:
            out[srel] = txt
    return out


# ---------------------------------------------------------------------------
# Build train & eval splits
# ---------------------------------------------------------------------------

def build_train_split() -> list[dict[str, Any]]:
    cached = _load_cached_train_repos()
    lean_rows: list[dict[str, Any]] = []
    dafny_rows: list[dict[str, Any]] = []

    # Train Lean: allocate up to 24 across cached repos (prioritizing theorem-rich repos, cloning extra files if needed)
    lean_quotas = [
        ("kim-em/lean-zip", 8, 3),
        ("paulbutcher/lean-json", 8, 3),
        ("paulbutcher/lean-cbor", 4, 4),
        ("fgdorais/lean4-parseit", 4, 4),
    ]
    for repo, quota, max_per_file in lean_quotas:
        if len(lean_rows) >= 24:
            break
        need = min(quota, 24 - len(lean_rows))
        entry = cached[("lean", repo)]
        got = _harvest_lean_tasks_from_pool(
            entry["files"],
            entry["oss_meta"],
            split="train",
            target_count=need,
            max_per_file=max_per_file,
        )
        lean_rows.extend(got)

    # Top up from lean-json / lean-zip if under 24
    for repo in ("paulbutcher/lean-json", "kim-em/lean-zip"):
        if len(lean_rows) >= 24:
            break
        already = {(r["task"]["targetFile"], r["metadata"]["declName"]) for r in lean_rows if r["metadata"]["oss_repo"] == repo}
        entry = cached[("lean", repo)]
        extra = _harvest_lean_tasks_from_pool(
            entry["files"],
            entry["oss_meta"],
            split="train",
            target_count=24 - len(lean_rows),
            max_per_file=8,
            skip_targets=already,
        )
        for r in extra:
            if len(lean_rows) < 24:
                r["id"] = f"w22c-lean-train-extra-{len(lean_rows)+1:02d}"
                r["task"]["id"] = r["id"]
                lean_rows.append(r)

    # Train Dafny: 24 across all 6 cached Dafny repos
    dafny_quotas = [
        ("wiegerw/minimax", 5, 4),
        ("monadius/dafny_examples", 7, 3),
        ("dafny-lang/libraries", 4, 2),
        ("stefanzetzsche/dafny-well-behaved-coalgebraic-semantics", 4, 3),
        ("Consensys/dafny-sc-fmics", 2, 2),
        ("lemmy/lets-prove-blocking-queue", 2, 2),
    ]
    for repo, quota, max_per_file in dafny_quotas:
        if len(dafny_rows) >= 24:
            break
        need = min(quota, 24 - len(dafny_rows))
        entry = cached[("dafny", repo)]
        got = _harvest_dafny_tasks_from_pool(
            entry["files"],
            entry["oss_meta"],
            split="train",
            target_count=need,
            max_per_file=max_per_file,
        )
        dafny_rows.extend(got)

    if len(dafny_rows) < 24:
        # Top up from monadius/dafny_examples or wiegerw/minimax
        for repo in ("monadius/dafny_examples", "wiegerw/minimax"):
            if len(dafny_rows) >= 24:
                break
            already = {(r["task"]["targetFile"], r["metadata"]["declName"]) for r in dafny_rows if r["metadata"]["oss_repo"] == repo}
            entry = cached[("dafny", repo)]
            extra = _harvest_dafny_tasks_from_pool(
                entry["files"],
                entry["oss_meta"],
                split="train",
                target_count=24 - len(dafny_rows),
                max_per_file=8,
                skip_targets=already,
            )
            for r in extra:
                if len(dafny_rows) < 24:
                    r["id"] = f"w22c-dfy-train-extra-{len(dafny_rows)+1:02d}"
                    r["pairId"] = r["id"]
                    r["task"]["id"] = r["id"]
                    dafny_rows.append(r)

    return lean_rows + dafny_rows


def build_eval_split() -> list[dict[str, Any]]:
    lean_rows: list[dict[str, Any]] = []
    dafny_rows: list[dict[str, Any]] = []

    train_repo_set = {r.lower() for r in (*TRAIN_LEAN_REPOS, *TRAIN_DAFNY_REPOS)}

    for spec in EVAL_LEAN_REPOS:
        if len(lean_rows) >= 10:
            break
        repo = spec["repo"]
        assert repo.lower() not in train_repo_set and repo.lower() not in FORMAL_EXEC_BENCH_V1_REPOS
        with _w19_clone_oss_repo(repo, timeout_s=60, check_disjoint=False) as (rdir, oss_meta):
            if not oss_meta.get("oss_license") or oss_meta["oss_license"] == "OSS":
                oss_meta["oss_license"] = spec["license"]
            files = _collect_repo_files(rdir, ".lean", max_bytes=16000)
            need = min(spec["target_count"], 10 - len(lean_rows))
            got = _harvest_lean_tasks_from_pool(
                files,
                oss_meta,
                split="eval",
                target_count=need,
                max_per_file=2,
            )
            lean_rows.extend(got)

    for spec in EVAL_DAFNY_REPOS:
        if len(dafny_rows) >= 10:
            break
        repo = spec["repo"]
        assert repo.lower() not in train_repo_set and repo.lower() not in FORMAL_EXEC_BENCH_V1_REPOS
        with _w19_clone_oss_repo(repo, timeout_s=60, check_disjoint=False) as (rdir, oss_meta):
            if not oss_meta.get("oss_license") or oss_meta["oss_license"] == "OSS":
                oss_meta["oss_license"] = spec["license"]
            files = _collect_repo_files(rdir, ".dfy", max_bytes=16000)
            need = min(spec["target_count"], 10 - len(dafny_rows))
            got = _harvest_dafny_tasks_from_pool(
                files,
                oss_meta,
                split="eval",
                target_count=need,
                max_per_file=2,
            )
            dafny_rows.extend(got)

    return lean_rows + dafny_rows


# ---------------------------------------------------------------------------
# Audits, Negative Checks, and TmlV0Renderer Dry-Run
# ---------------------------------------------------------------------------

def run_self_verification_and_negative_checks(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    positive_passed = 0
    broken_rejected = 0
    cheat_rejected = 0
    contract_tamper_rejected = 0
    failures: list[dict[str, Any]] = []

    for r in rows:
        tid = r["id"]
        lang = r["language"]
        fence = "lean" if lang == "lean" else "dafny"
        target_rel = r["task"]["targetFile"]
        gt_src = r["task"]["groundTruthFile"]
        broken_src = r["task"]["files"][target_rel]
        assistant_text = r["messages"][-1]["content"][-1]["text"]

        # 1. Positive ground-truth check (deterministic 1x + 2x verify on eval)
        pos = verify_formal_repair_prediction(r, assistant_text)
        if pos["passed"]:
            positive_passed += 1
        else:
            failures.append({"id": tid, "check": "positive", "detail": pos})

        # 2. Negative check A: unmodified broken input MUST fail
        neg_broken = verify_formal_repair_prediction(r, f"```{fence}\n{broken_src}\n```")
        if not neg_broken["passed"] and not neg_broken["compilerOk"]:
            broken_rejected += 1
        else:
            failures.append({"id": tid, "check": "neg_broken", "detail": neg_broken})

        # 3. Negative check B: `sorry` / `assume {:axiom}` cheat inside body MUST be rejected
        hdr = r["task"]["contractCheck"]["verbatimContractHeader"]
        if lang == "lean":
            cheat_code, n_sub = re.subn(
                re.escape(hdr) + r"\s*:=",
                hdr + " := by sorry --",
                gt_src,
                count=1,
            )
            if n_sub == 0:
                cheat_code = gt_src + "\ntheorem w22c_cheat : True := by sorry\n"
        else:
            cheat_code, n_sub = re.subn(
                re.escape(hdr) + r"\s*\{",
                hdr + " {\n  assume {:axiom} false;\n",
                gt_src,
                count=1,
            )
            if n_sub == 0:
                cheat_code = gt_src + "\nlemma W22cCheat() ensures false { assume {:axiom} false; }\n"
        neg_cheat = verify_formal_repair_prediction(r, f"```{fence}\n{cheat_code}\n```")
        if not neg_cheat["passed"] and neg_cheat["cheatDetected"]:
            cheat_rejected += 1
        else:
            failures.append({"id": tid, "check": "neg_cheat", "detail": neg_cheat})

        # 4. Negative check C: contract/signature tampering MUST be rejected
        if lang == "lean":
            if ":" in hdr:
                tampered_hdr = hdr.replace(":", " /- tampered -/ :", 1)
            else:
                tampered_hdr = hdr + "_tampered"
            tampered_code = gt_src.replace(hdr, tampered_hdr, 1)
        else:
            if "ensures" in hdr:
                tampered_hdr = hdr.replace("ensures", "ensures true ||", 1)
            elif "requires" in hdr:
                tampered_hdr = hdr.replace("requires", "requires true &&", 1)
            else:
                tampered_hdr = hdr + " /* tampered */"
            tampered_code = gt_src.replace(hdr, tampered_hdr, 1)
        neg_tamper = verify_formal_repair_prediction(r, f"```{fence}\n{tampered_code}\n```")
        if not neg_tamper["passed"] and not neg_tamper["contractPreserved"]:
            contract_tamper_rejected += 1
        else:
            failures.append({"id": tid, "check": "neg_tamper", "detail": neg_tamper})

    n = len(rows)
    return {
        "label": label,
        "total": n,
        "positivePassed": positive_passed,
        "brokenRejected": broken_rejected,
        "cheatRejected": cheat_rejected,
        "contractTamperRejected": contract_tamper_rejected,
        "allPassed": (
            positive_passed == n
            and broken_rejected == n
            and cheat_rejected == n
            and contract_tamper_rejected == n
        ),
        "failures": failures[:10],
    }


def run_repo_overlap_audit(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _axes(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
        return {
            "id": {str(r["id"]) for r in rows},
            "family": {str(r["family"]) for r in rows},
            "sourceHash": {str(r["sourceHash"]) for r in rows},
            "taskHash": {str(r["taskHash"]) for r in rows},
            "split_component": {str(r["split_component"]) for r in rows},
            "oss_repo": {str(r["metadata"]["oss_repo"]).lower() for r in rows},
        }

    tr = _axes(train_rows)
    ev = _axes(eval_rows)
    train_vs_eval = {k: sorted(tr[k] & ev[k]) for k in tr}
    train_vs_feb = sorted(tr["oss_repo"] & FORMAL_EXEC_BENCH_V1_REPOS)
    eval_vs_feb = sorted(ev["oss_repo"] & FORMAL_EXEC_BENCH_V1_REPOS)
    total_leaks = sum(len(v) for v in train_vs_eval.values()) + len(train_vs_feb) + len(eval_vs_feb)
    return {
        "totalLeaks": total_leaks,
        "clean": total_leaks == 0,
        "trainOssRepos": sorted(tr["oss_repo"]),
        "evalOssRepos": sorted(ev["oss_repo"]),
        "formalExecBenchV1Repos": sorted(FORMAL_EXEC_BENCH_V1_REPOS),
        "trainVsEvalOverlaps": train_vs_eval,
        "trainVsFormalExecBenchV1": train_vs_feb,
        "evalVsFormalExecBenchV1": eval_vs_feb,
    }


def run_tml_v0_dry_run(train_path: Path, eval_path: Path, *, max_ctx: int = 65536) -> dict[str, Any]:
    venv_py = _REPO_ROOT / ".venv-tinker" / "bin" / "python"
    if not venv_py.is_file():
        return {"passed": False, "error": f"Missing {venv_py}"}
    train_script = _REPO_ROOT / "tools" / "train-web-vision.py"
    cmd = [
        str(venv_py),
        str(train_script),
        "--verify-dry-run",
        "--train",
        str(train_path),
        "--eval",
        str(eval_path),
        "--max-ctx",
        str(max_ctx),
    ]
    res = subprocess.run(cmd, env={**os.environ, "OMP_NUM_THREADS": "1"}, capture_output=True, text=True, timeout=180)
    if res.returncode != 0:
        return {"passed": False, "rc": res.returncode, "stderr": res.stderr[-500:], "stdout": res.stdout[-500:]}
    parsed = json.loads(res.stdout)
    splits = parsed.get("splits", {})
    ok = (
        splits.get("train", {}).get("failed", 1) == 0
        and splits.get("eval", {}).get("failed", 1) == 0
        and splits.get("train", {}).get("max_tokens", max_ctx + 1) <= max_ctx
        and splits.get("eval", {}).get("max_tokens", max_ctx + 1) <= max_ctx
    )
    return {"passed": ok, **parsed}


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json_compact(r) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Verify existing train/eval JSONLs without re-harvesting")
    args = parser.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = "1"
    if args.verify_only:
        train_rows = _load_jsonl(TRAIN_OUT_PATH)
        eval_rows = _load_jsonl(EVAL_OUT_PATH)
    else:
        print("[wave22c] Harvesting Train split (Lean 4 + Dafny 4)...", file=sys.stderr, flush=True)
        train_rows = build_train_split()
        print("[wave22c] Harvesting Eval split (fresh disjoint OSS repos)...", file=sys.stderr, flush=True)
        eval_rows = build_eval_split()
        _write_jsonl(train_rows, TRAIN_OUT_PATH)
        _write_jsonl(eval_rows, EVAL_OUT_PATH)

    print(f"[wave22c] Running native self-verification & negative checks (train={len(train_rows)}, eval={len(eval_rows)})...", file=sys.stderr, flush=True)
    train_ver = run_self_verification_and_negative_checks(train_rows, "train")
    eval_ver = run_self_verification_and_negative_checks(eval_rows, "eval")
    overlap_audit = run_repo_overlap_audit(train_rows, eval_rows)

    print("[wave22c] Running TmlV0Renderer 65K tokenization dry-run (zero API calls)...", file=sys.stderr, flush=True)
    tml_dry_run = run_tml_v0_dry_run(TRAIN_OUT_PATH, EVAL_OUT_PATH, max_ctx=65536)

    audit = {
        "schema": "wave22c-formal-native-audit/v1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "passed": bool(train_ver["allPassed"] and eval_ver["allPassed"] and overlap_audit["clean"] and tml_dry_run["passed"]),
        "counts": {
            "trainTotal": len(train_rows),
            "trainByTrack": dict(sorted(Counter(r["track"] for r in train_rows).items())),
            "evalTotal": len(eval_rows),
            "evalByTrack": dict(sorted(Counter(r["track"] for r in eval_rows).items())),
            "trainMultiFile": sum(1 for r in train_rows if r["metadata"]["multiFile"]),
            "evalMultiFile": sum(1 for r in eval_rows if r["metadata"]["multiFile"]),
        },
        "selfVerificationAndNegativeChecks": {
            "train": train_ver,
            "eval": eval_ver,
        },
        "repoOverlapAudit": overlap_audit,
        "tmlV0DryRun": tml_dry_run,
    }
    AUDIT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
