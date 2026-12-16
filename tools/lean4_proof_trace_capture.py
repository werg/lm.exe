#!/usr/bin/env python3
"""Native Lean 4.37.0 Tactic-State Execution Tracer (`lean4_proof_trace_capture.py`).

Uses real local Lean 4.37.0 (`/home/werg/.local/bin/lean`) with native `trace` +
`trace_state` instrumentation to capture:
  1. Exact step-by-step `(goal_state_before, tactic, goal_state_after | closed)`
     transitions for any self-contained Lean 4 theorem with a `by ...` proof.
  2. Exact candidate tactic branch execution (1-3 tactics from any verified prefix)
     returning authoritative semantic JSON:
       `{"status": "closed" | "goals" | "error", "goal_count": int,
         "target_conclusion": str | null, "error_kind": str | null}`
  3. Exact real native tactic perturbation / error-repair traces:
       `(goal_state_before, bad_tactic) -> exact_elaborator_error + remaining_goals`.

Strictly enforces `OMP_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`, explicit subprocess
timeouts, `stdin=DEVNULL`, and host `MemAvailable >= 3000 MiB` guardrails.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any


SNAP_OPEN_RE = re.compile(r"^<<<W19_SNAP (\d+)>>>\s*$")
SNAP_CLOSE_RE = re.compile(r"^<<<W19_END (\d+)>>>\s*$")
ERROR_LINE_RE = re.compile(r":(\d+):(\d+):\s*error:\s*(.*)")
WARNING_SORRY_RE = re.compile(r"declaration uses [`']sorry[`']|uses 'sorry'")


def resolve_lean437_bin() -> str:
    """Resolve the native Lean 4.37.0 binary (`/home/werg/.local/bin/lean`)."""
    for cand in (
        Path.home() / ".local/bin/lean",
        Path.home() / ".elan/toolchains/leanprover--lean4---v4.37.0/bin/lean",
        Path.home() / ".elan/bin/lean",
    ):
        if cand.is_file() and os.access(str(cand), os.X_OK):
            return str(cand)
    found = shutil.which("lean")
    if found:
        return found
    raise RuntimeError("Lean 4.37.0 binary not found")


def get_lean_version(lean_bin: str | None = None) -> str:
    bin_path = lean_bin or resolve_lean437_bin()
    cp = subprocess.run(
        [bin_path, "--version"],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=10,
    )
    return (cp.stdout or cp.stderr).strip().splitlines()[0] if (cp.stdout or cp.stderr).strip() else "unknown"


def get_mem_available_mb() -> float:
    try:
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ln.startswith("MemAvailable:"):
                kb = int(ln.split()[1])
                return kb / 1024.0
    except Exception:
        pass
    return 99999.0


def wait_for_ram(min_avail_mb: float = 3000.0, max_wait_s: float = 120.0) -> float:
    """Wait cooperatively if host MemAvailable dips below `min_avail_mb`."""
    t0 = time.monotonic()
    while True:
        avail = get_mem_available_mb()
        if avail >= min_avail_mb:
            return avail
        if time.monotonic() - t0 >= max_wait_s:
            return avail
        time.sleep(2.0)


def _strip_line_comment(line: str) -> str:
    """Remove `-- ...` outside string literals."""
    in_str = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "-" and i + 1 < n and line[i + 1] == "-":
            return line[:i]
        i += 1
    return line


def _split_top_level_semicolons(tactic: str) -> list[str]:
    """Split `tac1; tac2` on top-level `;` (ignoring `<;>` and brackets/strings)."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_str = False
    i = 0
    n = len(tactic)
    while i < n:
        ch = tactic[i]
        if in_str:
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                buf.append(tactic[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            buf.append(ch)
            i += 1
            continue
        if ch in "([{⟨":
            depth += 1
            buf.append(ch)
            i += 1
            continue
        if ch in ")]}⟩":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
            continue
        # Do not split `<;>` combinator
        if depth == 0 and ch == ";" and not (i > 0 and tactic[i - 1] == "<" and i + 1 < n and tactic[i + 1] == ">"):
            seg = "".join(buf).strip()
            if seg:
                parts.append(seg)
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def parse_tactic_steps(by_body: str) -> list[str]:
    """Parse a Lean 4 `by ...` proof body into ordered top-level tactic steps.

    Preserves multi-line compound tactics (`induction ... with`, `cases ... with`,
    `match ... with`, `calc ...`, `· ...` bullet subblocks, indented continuations)
    as atomic steps while splitting sequential steps cleanly.
    """
    text = by_body.strip()
    if text.startswith("by"):
        rest = text[2:]
        if not rest or rest[0] in " \t\r\n":
            text = rest
    raw_lines = text.splitlines()
    # Clean pure comment / blank lines while keeping indentation
    cleaned: list[tuple[int, str]] = []
    in_block_comment = 0
    for ln in raw_lines:
        s = ln.strip()
        if in_block_comment > 0:
            in_block_comment += s.count("/-") - s.count("-/")
            continue
        if s.startswith("/-"):
            in_block_comment += s.count("/-") - s.count("-/")
            continue
        no_cmt = _strip_line_comment(ln).rstrip()
        if not no_cmt.strip():
            continue
        indent = len(no_cmt) - len(no_cmt.lstrip(" "))
        cleaned.append((indent, no_cmt))

    if not cleaned:
        return []

    # Single-line proof after `by`: e.g. `by rw [Nat.add_zero]; rw [Nat.add_comm]`
    if len(cleaned) == 1:
        single = cleaned[0][1].strip()
        return _split_top_level_semicolons(single)

    min_indent = min(ind for ind, _ in cleaned)
    blocks: list[list[str]] = []
    for ind, line in cleaned:
        stripped = line.lstrip(" ")
        is_continuation = (
            ind > min_indent
            or stripped.startswith("|")
            or stripped.startswith("=>")
            or stripped.startswith("where")
            or stripped.startswith("else")
            or stripped.startswith(")")
            or stripped.startswith("]")
            or stripped.startswith("}")
        )
        if not blocks or not is_continuation:
            blocks.append([line[min_indent:] if len(line) >= min_indent else stripped])
        else:
            blocks[-1].append(line[min_indent:] if len(line) >= min_indent else line)

    steps: list[str] = []
    for blk in blocks:
        joined = "\n".join(blk).rstrip()
        if "\n" not in joined:
            steps.extend(_split_top_level_semicolons(joined))
        else:
            steps.append(joined)
    return [s for s in steps if s.strip()]


def _normalize_expr(expr: str) -> str:
    return re.sub(r"\s+", " ", expr.strip())


def parse_trace_state_block(raw_state: str) -> dict[str, Any]:
    """Parse native Lean 4.37.0 `trace_state` output into structured goal-state JSON."""
    text = raw_state.strip()
    if not text or "no goals" in text.lower() or "⊢" not in text:
        return {
            "status": "closed",
            "goal_count": 0,
            "goals": [],
            "target_conclusion": None,
            "raw": "",
        }

    # Split into individual goals: each goal ends with `⊢ <conclusion>` (possibly wrapped lines)
    lines = text.splitlines()
    goals: list[dict[str, Any]] = []
    cur_case: str | None = None
    cur_hyps: list[str] = []
    cur_target_lines: list[str] = []
    cur_raw: list[str] = []
    in_target = False

    def flush_goal() -> None:
        nonlocal cur_case, cur_hyps, cur_target_lines, cur_raw, in_target
        if cur_target_lines:
            tgt = _normalize_expr(" ".join(cur_target_lines))
            goals.append({
                "case": cur_case,
                "hypotheses": list(cur_hyps),
                "target": tgt,
                "raw": "\n".join(cur_raw).strip(),
            })
        cur_case = None
        cur_hyps = []
        cur_target_lines = []
        cur_raw = []
        in_target = False

    for ln in lines:
        s = ln.strip()
        if not s:
            if in_target:
                flush_goal()
            continue
        if s.startswith("case ") and in_target:
            flush_goal()
        if s.startswith("case ") and not cur_target_lines and not cur_hyps:
            cur_case = s[len("case "):].strip()
            cur_raw.append(ln)
            continue
        if s.startswith("⊢"):
            if in_target:
                flush_goal()
            in_target = True
            cur_target_lines.append(s[1:].strip())
            cur_raw.append(ln)
            continue
        if in_target:
            # Multi-line wrapped goal conclusion is indented; a non-indented new hypothesis starts next goal
            if ln.startswith("  "):
                cur_target_lines.append(s)
                cur_raw.append(ln)
            else:
                flush_goal()
                cur_hyps.append(s)
                cur_raw.append(ln)
        else:
            cur_hyps.append(s)
            cur_raw.append(ln)
    flush_goal()

    if not goals:
        return {
            "status": "closed",
            "goal_count": 0,
            "goals": [],
            "target_conclusion": None,
            "raw": "",
        }
    return {
        "status": "goals",
        "goal_count": len(goals),
        "goals": goals,
        "target_conclusion": goals[0]["target"],
        "raw": text,
    }


def classify_lean_error(diag: str) -> str:
    """Map native Lean 4.37.0 elaborator error text to a canonical semantic error kind."""
    low = (diag or "").lower()
    if (
        "tactic 'rewrite' failed" in low
        or "invalid rewrite argument" in low
        or "did not find instance of the pattern" in low
    ):
        return "rewrite_failed"
    if "simp made no progress" in low:
        return "simp_no_progress"
    if "omega could not prove the goal" in low or "tactic 'omega' failed" in low:
        return "omega_failed"
    if "tactic 'decide' failed" in low or "failed to synthesize" in low and "decidable" in low:
        return "decide_failed"
    if "tactic 'rfl' failed" in low or "is not definitionally equal" in low:
        return "rfl_failed"
    if "type mismatch" in low or "application type mismatch" in low:
        return "type_mismatch"
    if (
        "unknown identifier" in low
        or "unknown constant" in low
        or "unknown tactic" in low
        or "unknown free variable" in low
    ):
        return "unknown_identifier"
    if "unsolved goals" in low:
        return "unsolved_goals"
    if "unexpected token" in low or "expected token" in low or "invalid syntax" in low:
        return "syntax_error"
    if "no goals to be solved" in low:
        return "no_goals"
    return "tactic_failed"


def _indent_tactic(tactic: str, base_indent: str = "  ") -> str:
    lines = tactic.splitlines()
    return "\n".join(f"{base_indent}{ln}" if ln.strip() else "" for ln in lines)


def _extract_snapshots(stdout_stderr: str) -> dict[int, dict[str, Any]]:
    """Extract all `<<<W19_SNAP k>>> ... <<<W19_END k>>>` blocks from Lean output."""
    snaps: dict[int, dict[str, Any]] = {}
    cur_idx: int | None = None
    buf: list[str] = []
    for ln in stdout_stderr.splitlines():
        m_open = SNAP_OPEN_RE.match(ln.strip())
        if m_open:
            cur_idx = int(m_open.group(1))
            buf = []
            continue
        m_close = SNAP_CLOSE_RE.match(ln.strip())
        if m_close and cur_idx is not None:
            idx = int(m_close.group(1))
            if idx == cur_idx:
                snaps[idx] = parse_trace_state_block("\n".join(buf))
            cur_idx = None
            buf = []
            continue
        if cur_idx is not None:
            # Skip compiler error/warning lines that might interleave
            if ERROR_LINE_RE.search(ln) or ": warning:" in ln:
                continue
            buf.append(ln)
    return snaps


def _extract_errors(stdout_stderr: str, tmp_name: str = "trace.lean") -> list[dict[str, Any]]:
    """Extract structured error messages (with multi-line continuations) from Lean 4 output."""
    lines = stdout_stderr.splitlines()
    errors: list[dict[str, Any]] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        m = ERROR_LINE_RE.search(ln)
        if m:
            line_no = int(m.group(1))
            col_no = int(m.group(2))
            msg_lines = [m.group(3).strip()]
            i += 1
            while i < len(lines):
                nxt = lines[i]
                if (
                    SNAP_OPEN_RE.match(nxt.strip())
                    or SNAP_CLOSE_RE.match(nxt.strip())
                    or ERROR_LINE_RE.search(nxt)
                    or ": warning:" in nxt
                    or ": info:" in nxt
                ):
                    break
                msg_lines.append(nxt.rstrip())
                i += 1
            errors.append({
                "line": line_no,
                "col": col_no,
                "message": "\n".join(msg_lines).strip(),
            })
            continue
        i += 1
    return errors


def _run_lean_source(
    src: str,
    *,
    lean_bin: str | None = None,
    timeout_s: float = 25.0,
    extra_files: dict[str, str] | None = None,
) -> tuple[int, str, float]:
    wait_for_ram(3000.0, max_wait_s=60.0)
    bin_path = lean_bin or resolve_lean437_bin()
    with tempfile.TemporaryDirectory(prefix="w19_lean_trace_") as td:
        root = Path(td)
        if extra_files:
            for rel, content in sorted(extra_files.items()):
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
        target = root / "TraceTarget.lean"
        target.write_text(src, encoding="utf-8")
        env = {
            **os.environ,
            "LEAN_PATH": str(root),
            "OMP_NUM_THREADS": "1",
            "MALLOC_ARENA_MAX": "2",
        }
        t0 = time.monotonic()
        try:
            cp = subprocess.run(
                [bin_path, str(target)],
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=timeout_s,
            )
            elapsed = time.monotonic() - t0
            out = (cp.stdout + "\n" + cp.stderr).replace(str(root) + "/", "").replace(str(root), ".")
            return cp.returncode, out, elapsed
        except subprocess.TimeoutExpired:
            return -1, "timeout executing lean 4.37.0", time.monotonic() - t0


def capture_theorem_trace(
    prefix_src: str,
    theorem_header: str,
    tactics: list[str],
    *,
    lean_bin: str | None = None,
    timeout_s: float = 25.0,
    extra_files: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Capture exact native Lean 4.37.0 `(goal_state_before, tactic, goal_state_after)` transitions."""
    if not tactics:
        raise ValueError("tactics must be non-empty")

    body_lines: list[str] = []
    for idx, tac in enumerate(tactics):
        body_lines.append(f'  trace "<<<W19_SNAP {idx}>>>"')
        body_lines.append("  trace_state")
        body_lines.append(f'  trace "<<<W19_END {idx}>>>"')
        body_lines.append(_indent_tactic(tac, "  "))
    end_idx = len(tactics)
    body_lines.append(f'  trace "<<<W19_SNAP {end_idx}>>>"')
    body_lines.append("  trace_state")
    body_lines.append(f'  trace "<<<W19_END {end_idx}>>>"')

    hdr = theorem_header.rstrip()
    if hdr.endswith(":="):
        hdr = hdr[:-2].rstrip()
    full_src = f"{prefix_src.rstrip()}\n\n{hdr} := by\n" + "\n".join(body_lines) + "\n"

    rc, out, elapsed = _run_lean_source(full_src, lean_bin=lean_bin, timeout_s=timeout_s, extra_files=extra_files)
    snaps = _extract_snapshots(out)
    errors = _extract_errors(out)
    has_sorry = bool(WARNING_SORRY_RE.search(out))

    transitions: list[dict[str, Any]] = []
    for idx, tac in enumerate(tactics):
        before = snaps.get(idx)
        after = snaps.get(idx + 1)
        if before is not None and after is not None:
            transitions.append({
                "step": idx,
                "tactic": tac,
                "goal_state_before": before,
                "goal_state_after": after,
            })

    ok = (
        rc == 0
        and not errors
        and not has_sorry
        and len(transitions) == len(tactics)
        and snaps.get(end_idx, {}).get("status") == "closed"
    )
    return {
        "ok": ok,
        "returncode": rc,
        "elapsed_s": round(elapsed, 4),
        "tactic_count": len(tactics),
        "initial_state": snaps.get(0),
        "final_state": snaps.get(end_idx),
        "transitions": transitions,
        "errors": errors,
        "raw_output": out.strip(),
    }


def execute_tactic_branch(
    prefix_src: str,
    theorem_header: str,
    prefix_tactics: list[str],
    candidate_tactics: list[str],
    *,
    lean_bin: str | None = None,
    timeout_s: float = 25.0,
    extra_files: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute 1-3 candidate tactics from an exact intermediate goal state via native Lean 4.37.0.

    Returns both rich diagnostics AND the authoritative semantic JSON target:
      `{"status": "closed" | "goals" | "error",
        "goal_count": int,
        "target_conclusion": str | null,
        "error_kind": str | null}`
    """
    if not candidate_tactics:
        raise ValueError("candidate_tactics must be non-empty")

    body_lines: list[str] = []
    for ptac in prefix_tactics:
        body_lines.append(_indent_tactic(ptac, "  "))

    # Snapshot 0 = exact goal_state_before candidate_tactics
    body_lines.append('  trace "<<<W19_SNAP 0>>>"')
    body_lines.append("  trace_state")
    body_lines.append('  trace "<<<W19_END 0>>>"')

    cand_start_marker_idx = len(body_lines)
    for ci, ctac in enumerate(candidate_tactics, start=1):
        body_lines.append(_indent_tactic(ctac, "  "))
        body_lines.append(f'  trace "<<<W19_SNAP {ci}>>>"')
        body_lines.append("  trace_state")
        body_lines.append(f'  trace "<<<W19_END {ci}>>>"')

    # Suppress `unsolved goals` error on valid non-closing tactic sequences;
    # if candidate_tactics already closed all goals, `all_goals sorry` is a no-op with 0 warnings.
    body_lines.append("  all_goals sorry")

    hdr = theorem_header.rstrip()
    if hdr.endswith(":="):
        hdr = hdr[:-2].rstrip()
    prefix_clean = prefix_src.rstrip()
    prefix_lines = (prefix_clean + "\n\n" + hdr + " := by").splitlines()
    cand_first_line = len(prefix_lines) + cand_start_marker_idx + 1
    full_src = f"{prefix_clean}\n\n{hdr} := by\n" + "\n".join(body_lines) + "\n"

    rc, out, elapsed = _run_lean_source(full_src, lean_bin=lean_bin, timeout_s=timeout_s, extra_files=extra_files)
    snaps = _extract_snapshots(out)
    errors = _extract_errors(out)
    before = snaps.get(0)

    # Check if prefix itself errored (invalid setup!)
    prefix_errors = [e for e in errors if e["line"] < cand_first_line]
    cand_errors = [e for e in errors if e["line"] >= cand_first_line]

    if before is None or prefix_errors:
        return {
            "valid_setup": False,
            "elapsed_s": round(elapsed, 4),
            "prefix_errors": prefix_errors,
            "errors": errors,
            "raw_output": out.strip(),
        }

    # Latest captured snapshot before/after candidate tactics
    last_snap = before
    for ci in range(1, len(candidate_tactics) + 1):
        if ci in snaps:
            last_snap = snaps[ci]

    if cand_errors:
        first_err = cand_errors[0]
        err_kind = classify_lean_error(first_err["message"])
        semantic = {
            "status": "error",
            "goal_count": int(last_snap["goal_count"]),
            "target_conclusion": last_snap["target_conclusion"],
            "error_kind": err_kind,
        }
        return {
            "valid_setup": True,
            "elapsed_s": round(elapsed, 4),
            "goal_state_before": before,
            "remaining_goals": last_snap,
            "error_message": first_err["message"],
            "error_kind": err_kind,
            "errors": cand_errors,
            "semantic_json": semantic,
            "raw_output": out.strip(),
        }

    final_snap = snaps.get(len(candidate_tactics), last_snap)
    if final_snap["status"] == "closed":
        semantic = {
            "status": "closed",
            "goal_count": 0,
            "target_conclusion": None,
            "error_kind": None,
        }
    else:
        semantic = {
            "status": "goals",
            "goal_count": int(final_snap["goal_count"]),
            "target_conclusion": final_snap["target_conclusion"],
            "error_kind": None,
        }
    return {
        "valid_setup": True,
        "elapsed_s": round(elapsed, 4),
        "goal_state_before": before,
        "goal_state_after": final_snap,
        "remaining_goals": final_snap,
        "error_message": None,
        "error_kind": None,
        "errors": [],
        "semantic_json": semantic,
        "raw_output": out.strip(),
    }


def generate_tactic_perturbations(tactics: list[str], step_idx: int) -> list[tuple[str, list[str]]]:
    """Generate realistic candidate tactic perturbations at `step_idx` to probe via native Lean 4."""
    cur = tactics[step_idx].strip()
    cands: list[tuple[str, list[str]]] = []

    # 1. Flip rewrite direction (`rw [foo]` <-> `rw [← foo]`)
    m_rw = re.match(r"^rw\s*\[\s*(←\s*)?([^\],]+)\s*\]$", cur)
    if m_rw:
        has_arrow = bool(m_rw.group(1))
        lemma = m_rw.group(2).strip()
        flipped = f"rw [{lemma}]" if has_arrow else f"rw [← {lemma}]"
        cands.append(("flip_rw_dir", [flipped]))

    # 2. Skip current step and apply next tactic directly (step-skip failure)
    if step_idx + 1 < len(tactics) and "\n" not in tactics[step_idx + 1]:
        cands.append(("skip_step", [tactics[step_idx + 1].strip()]))

    # 3. Premature/wrong closing tactics
    for label, bad in (
        ("wrong_rfl", "rfl"),
        ("wrong_exact_trivial", "exact trivial"),
        ("wrong_decide", "decide"),
        ("wrong_omega", "omega"),
        ("wrong_assumption", "assumption"),
        ("wrong_contradiction", "contradiction"),
        ("wrong_simp_empty", "simp only []"),
    ):
        if bad != cur:
            cands.append((label, [bad]))

    return cands


def capture_perturbation_error(
    prefix_src: str,
    theorem_header: str,
    tactics: list[str],
    step_idx: int,
    *,
    lean_bin: str | None = None,
    timeout_s: float = 20.0,
    extra_files: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Execute real perturbations via native Lean 4.37.0 until one yields a genuine elaborator error."""
    prefix_tacs = tactics[:step_idx]
    for kind, bad_tacs in generate_tactic_perturbations(tactics, step_idx):
        res = execute_tactic_branch(
            prefix_src,
            theorem_header,
            prefix_tacs,
            bad_tacs,
            lean_bin=lean_bin,
            timeout_s=timeout_s,
            extra_files=extra_files,
        )
        if res.get("valid_setup") and res.get("semantic_json", {}).get("status") == "error":
            res["perturbation_kind"] = kind
            res["candidate_tactics"] = bad_tacs
            return res
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Capture native Lean 4.37.0 tactic-state execution traces.")
    ap.add_argument("--file", type=Path, help="Self-contained Lean 4 file to trace")
    ap.add_argument("--theorem", type=str, help="Theorem name to trace inside --file")
    ap.add_argument("--perturb", action="store_true", help="Also capture a native tactic perturbation error")
    args = ap.parse_args()

    if not args.file:
        # Built-in self-check demo using real native lean 4.37.0
        prefix = "import Std"
        hdr = "theorem demo_add_comm_zero (a b : Nat) : a + 0 + b = b + a"
        tacs = ["rw [Nat.add_zero]", "rw [Nat.add_comm]"]
        tr = capture_theorem_trace(prefix, hdr, tacs)
        pert = capture_perturbation_error(prefix, hdr, tacs, 0)
        print(json.dumps({"lean_version": get_lean_version(), "trace": tr, "perturbation": pert}, indent=2))
        return 0 if tr["ok"] and pert else 1

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import wave22c_formal_native as w22c

    src = args.file.read_text(encoding="utf-8")
    decls = w22c.extract_lean_theorems(src)
    if args.theorem:
        decls = [d for d in decls if d["name"] == args.theorem]
    if not decls:
        print(json.dumps({"ok": False, "error": "no matching theorem found"}))
        return 1
    d = decls[0]
    lines = src.splitlines(keepends=True)
    prefix_src = "".join(lines[: d["start_line"]])
    tacs = parse_tactic_steps(d["body"])
    tr = capture_theorem_trace(prefix_src, d["header"], tacs)
    out: dict[str, Any] = {"theorem": d["name"], "lean_version": get_lean_version(), "trace": tr}
    if args.perturb and tacs:
        out["perturbation"] = capture_perturbation_error(prefix_src, d["header"], tacs, 0)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if tr["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
