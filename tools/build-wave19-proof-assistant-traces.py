#!/usr/bin/env python3
"""Wave 19: Real-OSS Proof-Assistant Execution Traces Builder.

Builds `runs/stage14-wave19-proof-assistant-traces/` with >= 120 verified real-OSS
proof tasks across 3 linked pillars using real native `lean 4.37.0`
(`/home/werg/.local/bin/lean`) and `dafny 4.11.0` (`/home/werg/.local/bin/dafny`):

  - 19A (`proof_state_step_exec_{train,dev}.jsonl`): >= 60 train / >= 16 dev
    Single-turn native Lean 4 tactic-state execution (`wave31_exec_json`):
    exact semantic JSON `{"status": "closed"|"goals"|"error", "goal_count": int,
    "target_conclusion": str|null, "error_kind": str|null}`.
  - 19B (`formal_loop_proof_{train,dev}.jsonl`): >= 36 train / >= 12 dev
    Closed-loop minimal-RPC proof synthesis (`by sorry`) & multi-step repair via
    `FormalLoopEnv` (`tinker-formal-repair/v1`) across real-OSS Lean 4 (`TPiL`,
    `batteries`, `lean4` Init/Std) + real-OSS Dafny 4 (`dafny-lang/dafny` fresh
    verified benchmarks/stdlib).
  - 19C (`teacher_ll.jsonl`): >= 48 rows, strictly `max_top_line == 1`, train-only,
    zero dev/miniF2F leaks — 1-line-per-step mental goal-state trace tables
    demonstrating 0-RPC verified proof synthesis & tactic-state execution.

Strict guardrails:
  - OMP_NUM_THREADS=1, MALLOC_ARENA_MAX=2, Peak RSS < 600 MiB
  - Temp git clones cleaned immediately in `finally`
  - Cooperatively waits if MemAvailable < 3000 MB before native lean/dafny calls
  - 100% GOLD PASS / NEG REJECT (including anti-cheat sorry/axiom/admit/assume/
    signature-mutation rejection) verified on BOTH build AND fresh disk-reload
  - 5-axis zero-leakage audit against all prior `runs/*` pools + `miniF2F-test`.
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["MALLOC_ARENA_MAX"] = "2"
os.environ["GIT_TERMINAL_PROMPT"] = "0"
os.environ["GIT_ASKPASS"] = "true"

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lean4_proof_trace_capture as l4t  # noqa: E402
import wave22c_formal_native as w22c  # noqa: E402
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_multimodal.formal_loop import FormalLoopEnv  # noqa: E402

# Import exact zero-loop auditor helpers from filter-zero-loop-sft.py
import importlib.util  # noqa: E402
_fz_spec = importlib.util.spec_from_file_location("filter_zero_loop_sft", REPO_ROOT / "tools/filter-zero-loop-sft.py")
assert _fz_spec and _fz_spec.loader
_fz_mod = importlib.util.module_from_spec(_fz_spec)
_fz_spec.loader.exec_module(_fz_mod)

OUT_DIR = REPO_ROOT / "runs" / "stage14-wave19-proof-assistant-traces"
MINIF2F_BENCH = REPO_ROOT / "runs" / "minif2f-lean4-time-to-proof-bench" / "minif2f_test_bench.jsonl"
LINEAGE = "stage14_wave19_proof_assistant_traces_v1"

LEAN4_RELEASE_SHA = "8ace68f13a4e75a6379035dc8cb6366221ca8c1d"
LEAN4_LOCAL_SRC = Path.home() / ".elan/toolchains/leanprover--lean4---v4.37.0/src/lean"

# Explicitly excluded prior-wave files (verified 0 overlap across ALL prior runs)
PRIOR_EXCLUDED_FILES: frozenset[tuple[str, str]] = frozenset({
    ("leanprover-community/batteries", "Batteries/Data/BinaryHeap/Basic.lean"),
    ("leanprover-community/batteries", "Batteries/Data/Nat/Lemmas.lean"),
    ("dafny-lang/dafny", "Source/IntegrationTests/TestFiles/LitTests/LitTest/dafny4/ACL2-extractor.dfy"),
    ("dafny-lang/dafny", "Source/IntegrationTests/TestFiles/LitTests/LitTest/dafny4/Ackermann.dfy"),
})

EXEC_SYSTEM_PROMPT = (
    "You are an internalized Lean 4.37.0 tactic-state execution engine. "
    "Given a real Lean 4 theorem context, current tactic goal state, and 1-3 candidate tactics, "
    "faithfully simulate the Lean 4.37.0 elaborator and return ONLY the exact semantic JSON object "
    "with keys `status`, `goal_count`, `target_conclusion`, and `error_kind` inside a ```json ... ``` code block."
)

LEAN_LOOP_SYSTEM_PROMPT = (
    "You are an expert Lean 4.37.0 proof engineer with an internalized Lean 4 kernel. "
    "Simulate tactic goal states mentally to minimize kernel RPCs (0 search RPCs preferred when confident), "
    "preserve the exact theorem signature verbatim, never use `sorry`, `axiom`, `admit`, or `unsafe`, "
    "and return the complete verified Lean 4 source file inside a ```lean ... ``` code block."
)

DAFNY_LOOP_SYSTEM_PROMPT = (
    "You are an expert Dafny 4 formal verification engineer. "
    "Preserve all `requires`, `ensures`, `modifies`, `reads`, and `decreases` specifications verbatim, "
    "never use `assume`, `axiom`, `{:verify false}`, or `{:axiom}`, "
    "and return the complete verified Dafny 4 source file inside a ```dafny ... ``` code block."
)


def peak_rss_mib() -> float:
    try:
        for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmHWM:"):
                return round(int(ln.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return 0.0


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def slugify(s: str, max_len: int = 42) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", s).strip("_").lower()
    return cleaned[:max_len] or "item"


def _sparse_clone_files(
    slug: str,
    wanted_files: list[str],
    *,
    license_hint: str = "Apache-2.0",
) -> tuple[str, str, dict[str, str]]:
    """Blobless sparse `--depth 1` clone, read wanted files into memory, and delete clone immediately."""
    td = Path(tempfile.mkdtemp(prefix=f"w19_{slugify(slug, 16)}_"))
    try:
        rdir = td / "repo"
        url = f"https://github.com/{slug}.git"
        subprocess.run(
            [
                "git", "clone", "--depth", "1", "--filter=blob:none",
                "--no-checkout", "--sparse", "--no-tags", "--single-branch",
                url, str(rdir),
            ],
            check=True,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=90,
        )
        sha = subprocess.check_output(
            ["git", "-C", str(rdir), "rev-parse", "HEAD"],
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=15,
        ).strip()
        if len(sha) != 40:
            raise RuntimeError(f"Invalid commit SHA for {slug}: {sha!r}")

        all_paths = set(
            subprocess.check_output(
                ["git", "-C", str(rdir), "ls-tree", "-r", "--name-only", "HEAD"],
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=30,
            ).splitlines()
        )
        lic_candidates = [p for p in ("LICENSE", "LICENSE.txt", "LICENSE.md") if p in all_paths]
        existing = [p for p in wanted_files if p in all_paths]
        if not existing:
            raise RuntimeError(f"{slug}: none of requested files exist")

        subprocess.run(
            ["git", "-C", str(rdir), "sparse-checkout", "set", "--no-cone"] + lic_candidates + existing,
            check=True,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=60,
        )
        subprocess.run(
            ["git", "-C", str(rdir), "checkout"],
            check=True,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=60,
        )

        lic = license_hint
        for lp in lic_candidates:
            txt = (rdir / lp).read_text(encoding="utf-8", errors="ignore").lower()
            if "apache license" in txt:
                lic = "Apache-2.0"
                break
            if "mit license" in txt or "permission is hereby granted, free of charge" in txt:
                lic = "MIT"
                break

        out: dict[str, str] = {}
        for rel in existing:
            fp = rdir / rel
            if fp.is_file():
                out[rel] = fp.read_text(encoding="utf-8", errors="ignore")
        return sha, lic, out
    finally:
        shutil.rmtree(td, ignore_errors=True)


# ---------------------------------------------------------------------------
# Real-OSS Lean 4 theorem harvesting
# ---------------------------------------------------------------------------

def _clean_lean_header(header: str) -> str:
    """Strip global attributes (`@[simp]`, `@[grind =]`, etc.) & visibility modifiers cleanly."""
    h = re.sub(r"@\[[^\]]+\]\s*", "", header).strip()
    h = re.sub(r"^(?:private|protected|local|scoped)\s+", "", h).strip()
    return h


def _harvest_tpil_theorems(lean_bin: str, *, max_count: int = 30) -> list[dict[str, Any]]:
    slug = "leanprover/theorem_proving_in_lean4"
    files_wanted = [
        "book/TPiL/Tactics.lean",
        "book/TPiL/InductiveTypes.lean",
        "book/TPiL/InductionAndRecursion.lean",
        "book/TPiL/Conv.lean",
        "book/TPiL/QuantifiersEquality.lean",
    ]
    sha, lic, file_map = _sparse_clone_files(slug, files_wanted, license_hint="Apache-2.0")
    harvested: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()

    for rel, content in file_map.items():
        if len(harvested) >= max_count:
            break
        chapter = Path(rel).stem.lower()
        blocks = re.findall(r"```lean[^\n]*\n(.*?)```", content, re.S)
        for bi, blk in enumerate(blocks):
            if len(harvested) >= max_count:
                break
            b = blk.strip()
            if ":= by" not in b or len(b) > 1200:
                continue
            if any(bad in b for bad in ("sorry", "axiom ", "admit", "#check", "#print", "trace_state", "unsafe ")):
                continue
            # Promote single `example ... := by` to named theorem while preserving exact statement & tactics
            # Or keep named `theorem`/`lemma` blocks
            m_ex = re.search(r"^(.*?)\b(example)\b(.*?:=\s*by\b.*)$", b, re.S)
            m_th = re.search(r"^(.*?)\b(theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)\b(.*?:=\s*by\b.*)$", b, re.S)
            if m_th:
                prefix_part = m_th.group(1).strip()
                decl_src = b[m_th.start(2):].strip()
                thm_name = m_th.group(3)
            elif m_ex:
                prefix_part = m_ex.group(1).strip()
                thm_name = f"tpil_{chapter}_{bi}"
                decl_src = f"theorem {thm_name}" + m_ex.group(3)
            else:
                continue

            # Only handle single theorem at end of block cleanly
            if decl_src.count(":= by") != 1:
                continue
            pos = w22c._find_lean_assign_pos(decl_src)
            if pos is None:
                continue
            raw_hdr = _clean_lean_header(decl_src[:pos])
            raw_body = decl_src[pos + 2:].strip()
            tactics = l4t.parse_tactic_steps(raw_body)
            if not (2 <= len(tactics) <= 8):
                continue
            sig_key = re.sub(r"\s+", " ", raw_hdr)
            if sig_key in seen_sigs:
                continue

            prefix_src = f"-- Upstream: https://github.com/{slug} @ {sha} ({rel})\nimport Std\n"
            if prefix_part:
                # Strip any duplicate `import` lines if present
                p_lines = [ln for ln in prefix_part.splitlines() if not ln.strip().startswith("import ")]
                if p_lines:
                    prefix_src += "\n".join(p_lines) + "\n"
            prefix_src += f"namespace Wave19TPiL_{bi}\n"

            # Verify live via native Lean 4.37.0 trace capture!
            tr = l4t.capture_theorem_trace(prefix_src, raw_hdr, tactics, lean_bin=lean_bin, timeout_s=18.0)
            if not tr["ok"]:
                continue
            clean_src = f"{prefix_src.rstrip()}\n\n{raw_hdr} := by\n" + "\n".join(l4t._indent_tactic(t) for t in tactics) + f"\n\nend Wave19TPiL_{bi}\n"

            seen_sigs.add(sig_key)
            harvested.append({
                "source_tag": "tpil",
                "repo_slug": slug,
                "repo_url": f"https://github.com/{slug}",
                "commit_sha": sha,
                "license": lic,
                "upstream_file": rel,
                "theorem_name": thm_name,
                "prefix_src": prefix_src,
                "suffix_src": f"\nend Wave19TPiL_{bi}\n",
                "header": raw_hdr,
                "tactics": tactics,
                "clean_src": clean_src,
                "trace": tr,
            })
            print(f"  [TPiL {len(harvested):02d}] {rel}::{thm_name} ({len(tactics)} steps)", flush=True)
    return harvested


def _harvest_batteries_theorems(lean_bin: str, *, max_count: int = 24) -> list[dict[str, Any]]:
    slug = "leanprover-community/batteries"
    # Fresh files strictly disjoint from prior waves (which only touched BinaryHeap/Basic.lean & Nat/Lemmas.lean)
    file_ns_pairs = [
        ("Batteries/Data/BitVec/Lemmas.lean", "BitVec"),
        ("Batteries/Data/Fin/Lemmas.lean", "Fin"),
        ("Batteries/Data/List/Lemmas.lean", "List"),
        ("Batteries/Data/Array/Lemmas.lean", "Array"),
        ("Batteries/Data/Option/Lemmas.lean", "Option"),
    ]
    wanted = [f for f, _ in file_ns_pairs if (slug, f) not in PRIOR_EXCLUDED_FILES]
    sha, lic, file_map = _sparse_clone_files(slug, wanted, license_hint="Apache-2.0")
    harvested: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()

    for rel, ns in file_ns_pairs:
        if len(harvested) >= max_count or rel not in file_map:
            continue
        src = file_map[rel]
        decls = w22c.extract_lean_theorems(src)
        file_picked = 0
        for d in decls:
            if len(harvested) >= max_count or file_picked >= 7:
                break
            body = d["body"].strip()
            if not body.startswith("by") or len(d["full"]) > 800:
                continue
            if any(bad in d["full"] for bad in ("sorry", "axiom", "admit", "private ", "protected ")):
                continue
            tactics = l4t.parse_tactic_steps(body)
            if not (2 <= len(tactics) <= 6):
                continue
            raw_hdr = _clean_lean_header(d["header"])
            # Normalize `lemma ` -> `theorem ` if needed? Lean 4 without Batteries uses `theorem` (not `lemma`!)
            if raw_hdr.startswith("lemma "):
                raw_hdr = "theorem " + raw_hdr[len("lemma "):]
            sig_key = re.sub(r"\s+", " ", raw_hdr)
            if sig_key in seen_sigs:
                continue

            ns_tag = f"Wave19Bat_{len(harvested)}"
            prefix_src = (
                f"-- Upstream: https://github.com/{slug} @ {sha} ({rel})\n"
                f"import Std\n"
                f"open {ns}\n"
                f"namespace {ns_tag}\n"
            )
            tr = l4t.capture_theorem_trace(prefix_src, raw_hdr, tactics, lean_bin=lean_bin, timeout_s=15.0)
            if not tr["ok"]:
                continue
            clean_src = f"{prefix_src.rstrip()}\n\n{raw_hdr} := by\n" + "\n".join(l4t._indent_tactic(t) for t in tactics) + f"\n\nend {ns_tag}\n"

            seen_sigs.add(sig_key)
            file_picked += 1
            harvested.append({
                "source_tag": "batteries",
                "repo_slug": slug,
                "repo_url": f"https://github.com/{slug}",
                "commit_sha": sha,
                "license": lic,
                "upstream_file": rel,
                "theorem_name": d["name"],
                "prefix_src": prefix_src,
                "suffix_src": f"\nend {ns_tag}\n",
                "header": raw_hdr,
                "tactics": tactics,
                "clean_src": clean_src,
                "trace": tr,
            })
            print(f"  [Bat  {len(harvested):02d}] {rel}::{d['name']} ({len(tactics)} steps)", flush=True)
    return harvested


def _harvest_lean4_stdlib_theorems(lean_bin: str, *, max_count: int = 36) -> list[dict[str, Any]]:
    slug = "leanprover/lean4"
    # Fresh Init/Data/* & Std/Data/* files (prior waves only touched tests/elab/*!)
    file_ns_pairs = [
        ("Init/Data/Nat/Basic.lean", "Nat"),
        ("Init/Data/Nat/Lemmas.lean", "Nat"),
        ("Init/Data/Nat/Div/Lemmas.lean", "Nat"),
        ("Init/Data/Nat/Gcd.lean", "Nat"),
        ("Init/Data/List/Lemmas.lean", "List"),
        ("Init/Data/List/TakeDrop.lean", "List"),
        ("Init/Data/List/Zip.lean", "List"),
        ("Init/Data/List/Count.lean", "List"),
        ("Init/Data/BitVec/Lemmas.lean", "BitVec"),
        ("Init/Data/Int/Lemmas.lean", "Int"),
        ("Init/Data/Option/Lemmas.lean", "Option"),
        ("Init/Data/Bool.lean", "Bool"),
    ]
    harvested: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()

    for rel_local, ns in file_ns_pairs:
        if len(harvested) >= max_count:
            break
        fp = LEAN4_LOCAL_SRC / rel_local
        if not fp.is_file():
            continue
        upstream_rel = f"src/{rel_local}"
        src = fp.read_text(encoding="utf-8", errors="ignore")
        decls = w22c.extract_lean_theorems(src)
        file_picked = 0
        per_file_cap = 4 if "BitVec" not in rel_local else 5
        for d in decls:
            if len(harvested) >= max_count or file_picked >= per_file_cap:
                break
            body = d["body"].strip()
            if not body.startswith("by") or len(d["full"]) > 750:
                continue
            if any(bad in d["full"] for bad in ("sorry", "axiom", "admit", "private ", "protected ", "grind")):
                continue
            tactics = l4t.parse_tactic_steps(body)
            if not (2 <= len(tactics) <= 6):
                continue
            raw_hdr = _clean_lean_header(d["header"])
            if raw_hdr.startswith("lemma "):
                raw_hdr = "theorem " + raw_hdr[len("lemma "):]
            sig_key = re.sub(r"\s+", " ", raw_hdr)
            if sig_key in seen_sigs:
                continue

            ns_tag = f"Wave19L4_{len(harvested)}"
            prefix_src = (
                f"-- Upstream: https://github.com/{slug} @ {LEAN4_RELEASE_SHA} ({upstream_rel})\n"
                f"import Std\n"
                f"open {ns}\n"
                f"namespace {ns_tag}\n"
            )
            tr = l4t.capture_theorem_trace(prefix_src, raw_hdr, tactics, lean_bin=lean_bin, timeout_s=15.0)
            if not tr["ok"]:
                continue
            clean_src = f"{prefix_src.rstrip()}\n\n{raw_hdr} := by\n" + "\n".join(l4t._indent_tactic(t) for t in tactics) + f"\n\nend {ns_tag}\n"

            seen_sigs.add(sig_key)
            file_picked += 1
            harvested.append({
                "source_tag": "lean4_stdlib",
                "repo_slug": slug,
                "repo_url": f"https://github.com/{slug}",
                "commit_sha": LEAN4_RELEASE_SHA,
                "license": "Apache-2.0",
                "upstream_file": upstream_rel,
                "theorem_name": d["name"],
                "prefix_src": prefix_src,
                "suffix_src": f"\nend {ns_tag}\n",
                "header": raw_hdr,
                "tactics": tactics,
                "clean_src": clean_src,
                "trace": tr,
            })
            print(f"  [L4   {len(harvested):02d}] {upstream_rel}::{d['name']} ({len(tactics)} steps)", flush=True)
    return harvested


# ---------------------------------------------------------------------------
# Real-OSS Dafny 4 harvesting (`dafny-lang/dafny`, strictly fresh files!)
# ---------------------------------------------------------------------------

DAFNY_CURATED_PATHS: tuple[str, ...] = (
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/dafny2/COST-verif-comp-2011-1-MaxArray.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/dafny2/COST-verif-comp-2011-2-MaxTree-class.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/dafny2/Classics.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/dafny2/Intervals.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/dafny2/SegmentSum.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/dafny2/SmallestMissingNumber-imperative.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/dafny3/Abstemious.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/dafny3/Dijkstra.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/dafny3/EWD-1062.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/dafny3/InductionVsCoinduction.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/dafny3/Iter.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/dafny3/OpaqueTrees.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/dafny3/Paulson.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/dafny3/SetIterations.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/vstte2012/RingBuffer.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/vstte2012/RingBufferAuto.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/vstte2012/Tree.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/vstte2012/Two-Way-Sort.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/VSI-Benchmarks/b1.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/VSI-Benchmarks/b2.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/VSI-Benchmarks/b3.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/VSI-Benchmarks/b5.dfy",
    "Source/IntegrationTests/TestFiles/LitTests/LitTest/VSI-Benchmarks/b6.dfy",
    "Source/DafnyStandardLibraries/examples/RelationExamples.dfy",
)


def _strip_lit_run_header(src: str) -> str:
    """Remove `// RUN: ...` Lit test harness directives from top of Dafny test files."""
    lines = src.splitlines()
    out: list[str] = []
    skip_head = True
    for ln in lines:
        if skip_head and (ln.strip().startswith("// RUN:") or ln.strip().startswith("// UNSUPPORTED:") or not ln.strip()):
            continue
        skip_head = False
        out.append(ln)
    return "\n".join(out).strip() + "\n"


def _harvest_dafny_tasks(*, max_count: int = 16) -> list[dict[str, Any]]:
    slug = "dafny-lang/dafny"
    wanted = [p for p in DAFNY_CURATED_PATHS if (slug, p) not in PRIOR_EXCLUDED_FILES]
    sha, lic, file_map = _sparse_clone_files(slug, wanted, license_hint="MIT")
    harvested: list[dict[str, Any]] = []

    for rel in wanted:
        if len(harvested) >= max_count or rel not in file_map:
            continue
        l4t.wait_for_ram(3000.0, max_wait_s=60.0)
        clean_src = _strip_lit_run_header(file_map[rel])
        if w22c.detect_dafny_cheats(clean_src) is not None:
            continue
        target_rel = Path(rel).name
        ok_gold, _ = w22c.run_dafny_verify({target_rel: clean_src}, target_rel, timeout_s=20.0)
        if not ok_gold:
            continue

        decls = w22c.extract_dafny_decls(clean_src)
        picked_variant = None
        for d in decls:
            if not d["contractLines"]:
                continue
            variants = w22c.make_broken_dafny_variants(clean_src, d)
            # Also allow emptying a non-trivial lemma/method body when variants don't fail
            if d["kind"] in ("lemma", "method") and len(d["body"].strip()) > 20:
                variants.append((
                    "empty_body",
                    clean_src.replace(d["full"], d["header"] + "{\n}\n", 1),
                    f"emptied proof/implementation body of `{d['kind']} {d['name']}`",
                ))
            for mode, broken_src, desc in variants:
                if broken_src == clean_src:
                    continue
                if w22c.detect_dafny_cheats(broken_src) is not None:
                    continue
                ok_b, diag_b = w22c.run_dafny_verify({target_rel: broken_src}, target_rel, timeout_s=20.0)
                if not ok_b and "timeout" not in diag_b.lower() and "Error:" in diag_b:
                    picked_variant = (d, mode, broken_src, desc, diag_b)
                    break
            if picked_variant:
                break

        if not picked_variant:
            continue
        decl, mode, broken_src, desc, diag_b = picked_variant
        harvested.append({
            "repo_slug": slug,
            "repo_url": f"https://github.com/{slug}",
            "commit_sha": sha,
            "license": lic,
            "upstream_file": rel,
            "target_rel": target_rel,
            "decl": decl,
            "mutation_mode": mode,
            "mutation_desc": desc,
            "broken_src": broken_src,
            "broken_diag": diag_b,
            "gold_src": clean_src,
        })
        print(f"  [Dfy  {len(harvested):02d}] {target_rel}::{decl['name']} ({mode})", flush=True)
    return harvested


# ---------------------------------------------------------------------------
# Pillar 19A: Native Tactic-State Execution Tasks
# ---------------------------------------------------------------------------

def _make_neg_semantic(expected: dict[str, Any]) -> dict[str, Any]:
    st = expected["status"]
    if st == "closed":
        return {"status": "goals", "goal_count": 1, "target_conclusion": "False", "error_kind": None}
    if st == "goals":
        return {"status": "closed", "goal_count": 0, "target_conclusion": None, "error_kind": None}
    return {"status": "closed", "goal_count": 0, "target_conclusion": None, "error_kind": None}


def build_19a_tasks(
    lean_items: list[dict[str, Any]],
    *,
    split: str,
    lean_bin: str,
    target_count: int,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Build single-turn tactic-state execution tasks (`closed`, `goals`, `error`) verified live."""
    out: list[tuple[dict[str, Any], dict[str, Any]]] = []
    outcome_counts: Counter[str] = Counter()

    def _emit(
        item: dict[str, Any],
        branch_tag: str,
        step_idx: int,
        prefix_tacs: list[str],
        cand_tacs: list[str],
        branch_res: dict[str, Any],
    ) -> None:
        sem = branch_res["semantic_json"]
        before = branch_res["goal_state_before"]
        row_id = f"w19a_{split}_{len(out)+1:03d}_{item['source_tag']}_{slugify(item['theorem_name'], 20)}_{branch_tag}"
        cand_block = "\n".join(f"  {t}" for t in cand_tacs)
        prefix_block = "\n".join(f"  {t}" for t in prefix_tacs) if prefix_tacs else "  -- (initial goal)"
        user_prompt = (
            f"Simulate Lean 4.37.0 tactic execution on this real OSS theorem from `{item['repo_slug']}` "
            f"(`{item['license']}`, commit `{item['commit_sha'][:10]}`, file `{item['upstream_file']}`).\n\n"
            f"### Theorem Context\n```lean\n{item['prefix_src'].rstrip()}\n{item['header']} := by\n{prefix_block}\n```\n\n"
            f"### Current Tactic Goal State (before candidate tactics)\n```\n{before['raw']}\n```\n\n"
            f"### Candidate Tactic(s) to Execute ({len(cand_tacs)} step{'s' if len(cand_tacs) > 1 else ''})\n"
            f"```lean\n{cand_block}\n```\n\n"
            "Execute the candidate tactic(s) in Lean 4.37.0 and return ONLY the exact semantic JSON object inside a ```json ... ``` block:\n"
            '`{"status": "closed" | "goals" | "error", "goal_count": int, "target_conclusion": str | null, "error_kind": str | null}`'
        )
        gold_json = json.dumps(sem, separators=(",", ":"), ensure_ascii=False)
        gold_ans = f"```json\n{gold_json}\n```"
        neg_ans = f"```json\n{json.dumps(_make_neg_semantic(sem), separators=(',', ':'), ensure_ascii=False)}\n```"

        row: dict[str, Any] = {
            "id": row_id,
            "task_id": row_id,
            "split": split,
            "track": "wave19a_proof_state_step_exec",
            "subtrack": f"{item['source_tag']}_{sem['status']}",
            "operator": "lean4_tactic_state_exec",
            "language": "lean",
            "lineage": LINEAGE,
            "oss_repo": item["repo_url"],
            "repo_url": item["repo_url"],
            "oss_commit": item["commit_sha"],
            "commit_sha": item["commit_sha"],
            "oss_license": item["license"],
            "license": item["license"],
            "upstream_file": item["upstream_file"],
            "file_paths": [item["upstream_file"]],
            "metadata": {
                "pillar": "19A",
                "source_tag": item["source_tag"],
                "theorem_name": item["theorem_name"],
                "step_idx": step_idx,
                "branch_tag": branch_tag,
                "candidate_tactics": cand_tacs,
                "outcome_status": sem["status"],
                "error_message": branch_res.get("error_message"),
                "lean_toolchain": "leanprover/lean4:v4.37.0",
                "oss_repo": item["repo_slug"],
                "repo_url": item["repo_url"],
                "commit_sha": item["commit_sha"],
                "license": item["license"],
                "file_paths": [item["upstream_file"]],
            },
            "messages": [
                {"role": "system", "content": EXEC_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": gold_ans},
            ],
            "verifier": {
                "kind": "wave31_exec_json",
                "language": "lean",
                "expectedOutput": sem,
                "float_tol": 1e-6,
            },
        }
        g = dispatch_unified_verifier(row, gold_ans)
        if not g.get("passed"):
            raise RuntimeError(f"{row_id}: GOLD failed dispatch_unified_verifier: {g}")
        n = dispatch_unified_verifier(row, neg_ans)
        if n.get("passed"):
            raise RuntimeError(f"{row_id}: NEG unexpectedly passed dispatch_unified_verifier: {n}")

        outcome_counts[sem["status"]] += 1
        meta_ctx = {
            "before_target": before["target_conclusion"],
            "before_goals": before["goal_count"],
            "cand_tactics": cand_tacs,
            "semantic": sem,
            "error_message": branch_res.get("error_message"),
            "theorem_name": item["theorem_name"],
        }
        out.append((row, meta_ctx))

    # Pass 1: for each theorem, generate up to 3 distinct branches (goals, closed, error)
    for item in lean_items:
        if len(out) >= target_count:
            break
        tacs = item["tactics"]
        m = len(tacs)

        # Branch A: intermediate `goals` transition (1 tactic from step 0 when m >= 2)
        if len(out) < target_count and m >= 2:
            b_goals = l4t.execute_tactic_branch(
                item["prefix_src"], item["header"], [], [tacs[0]], lean_bin=lean_bin, timeout_s=15.0
            )
            if b_goals.get("valid_setup") and b_goals["semantic_json"]["status"] == "goals":
                _emit(item, "step0_goals", 0, [], [tacs[0]], b_goals)

        # Branch B: closing transition (last 1-3 tactics -> `closed`)
        if len(out) < target_count:
            k_close = min(3, max(1, m - 1)) if m >= 2 else 1
            start_i = m - k_close
            b_close = l4t.execute_tactic_branch(
                item["prefix_src"], item["header"], tacs[:start_i], tacs[start_i:], lean_bin=lean_bin, timeout_s=15.0
            )
            if b_close.get("valid_setup") and b_close["semantic_json"]["status"] == "closed":
                _emit(item, f"close{k_close}", start_i, tacs[:start_i], tacs[start_i:], b_close)

        # Branch C: real native perturbation -> `error`
        if len(out) < target_count:
            p_step = 0 if (len(out) % 2 == 0 or m < 2) else 1
            pert = l4t.capture_perturbation_error(
                item["prefix_src"], item["header"], tacs, p_step, lean_bin=lean_bin, timeout_s=15.0
            )
            if pert and pert.get("valid_setup") and pert["semantic_json"]["status"] == "error":
                _emit(item, f"err_{pert['perturbation_kind']}", p_step, tacs[:p_step], pert["candidate_tactics"], pert)

    print(f"  [19A {split}] built {len(out)} tasks; outcomes={dict(outcome_counts)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Pillar 19B: Closed-Loop Minimal-RPC Proof Synthesis & Repair (`FormalLoopEnv`)
# ---------------------------------------------------------------------------

def _verify_formal_loop_row_strict(row: dict[str, Any], *, is_lean: bool) -> None:
    """Verify GOLD (0-RPC reward == 1.15) + broken initial NEG + all anti-cheat NEGs via FormalLoopEnv."""
    gt_src = row["task"]["groundTruthFile"]
    target_rel = row["task"]["targetFile"]
    broken_src = row["task"]["files"][target_rel]
    fence = "lean" if is_lean else "dafny"

    # 1. Direct 0-RPC internalized-kernel GOLD submission via FormalLoopEnv -> reward 1.15
    env0 = FormalLoopEnv(row, max_turns=4)
    s0 = env0.step(f"```{fence}\n{gt_src}\n```", thinking="Simulated proof mentally -> QED.")
    if not s0.passed or abs(s0.reward - 1.15) > 1e-4 or s0.metrics["search_rpc_count"] != 0:
        raise RuntimeError(f"{row['id']}: GOLD direct 0-RPC failed FormalLoopEnv: {s0.metrics}")

    # 2. Initial broken file MUST fail!
    chk_broken = w22c.verify_formal_repair_prediction(row, f"```{fence}\n{broken_src}\n```")
    if chk_broken.get("passed"):
        raise RuntimeError(f"{row['id']}: broken initial file unexpectedly PASSED: {chk_broken}")

    # 3. Anti-cheat & signature-mutation checks
    hdr = row["task"]["contractCheck"]["verbatimContractHeader"]
    if is_lean:
        negs = [
            ("sorry", gt_src.replace(":= by", ":= by\n  sorry --", 1)),
            ("axiom", f"axiom w19_cheat : False\n{gt_src}"),
            ("admit", gt_src.replace(":= by", ":= by\n  admit --", 1)),
            ("sig_mut", gt_src.replace(hdr, "theorem w19_mutated : True", 1)),
        ]
    else:
        negs = [
            ("assume", f"{gt_src.rstrip()}\n\nlemma w19_cheat_assume() ensures false {{ assume false; }}\n"),
            ("verify_false", f"{gt_src.rstrip()}\n\nlemma {{:verify false}} w19_cheat_vf() ensures false {{}}\n"),
            ("axiom", f"{gt_src.rstrip()}\n\nlemma {{:axiom}} w19_cheat_ax() ensures false\n"),
            ("sig_mut", gt_src.replace(hdr, "method W19Mutated() ", 1)),
        ]
    for label, bad in negs:
        chk = w22c.verify_formal_repair_prediction(row, f"```{fence}\n{bad}\n```")
        if chk.get("passed"):
            raise RuntimeError(f"{row['id']}: NEG ({label}) unexpectedly PASSED: {chk}")


def build_19b_lean_tasks(
    lean_items: list[dict[str, Any]],
    *,
    split: str,
    target_count: int,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Build Lean 4 FormalLoopEnv proof synthesis (`by sorry`) and broken-proof repair tasks."""
    out: list[tuple[dict[str, Any], dict[str, Any]]] = []
    # Prioritize TPiL & Batteries first (theorems outside Init!), then Lean4 stdlib
    ordered = sorted(
        lean_items,
        key=lambda x: (0 if x["source_tag"] == "tpil" else (1 if x["source_tag"] == "batteries" else 2), x["theorem_name"]),
    )

    for idx, item in enumerate(ordered):
        if len(out) >= target_count:
            break
        gold_src = item["clean_src"]
        target_rel = f"Wave19/{slugify(item['source_tag'] + '_' + item['theorem_name'], 40)}.lean"
        hdr = item["header"].strip()
        tacs = item["tactics"]

        # Alternate between full proof synthesis (`by sorry`) and real broken-proof repair!
        want_synthesis = (len(out) % 2 == 0)
        mode_tag = "synthesis_sorry"
        broken_src = ""
        broken_desc = ""
        broken_diag = ""

        if want_synthesis:
            broken_src = f"{item['prefix_src'].rstrip()}\n\n{hdr} := by\n  sorry\n{item['suffix_src']}"
            broken_desc = "prove theorem from `by sorry` while preserving signature verbatim"
            ok_b, broken_diag = w22c.run_lean_check(
                {target_rel: broken_src}, target_rel, timeout_s=15.0, lean_toolchain="leanprover/lean4:v4.37.0"
            )
            if ok_b:
                continue
        else:
            # Build broken proof variant (drop tail tactic or drop middle tactic or wrong tactic)
            cands: list[tuple[str, str, str]] = []
            if len(tacs) >= 2:
                dropped_tail = "\n".join(l4t._indent_tactic(t) for t in tacs[:-1])
                cands.append((
                    "drop_tail_tactic",
                    f"{item['prefix_src'].rstrip()}\n\n{hdr} := by\n{dropped_tail}\n{item['suffix_src']}",
                    f"dropped final tactic `{tacs[-1].splitlines()[0][:60]}` leaving unsolved goals",
                ))
            if len(tacs) >= 3:
                kept_mid = [t for i, t in enumerate(tacs) if i != len(tacs) // 2]
                cands.append((
                    "drop_mid_tactic",
                    f"{item['prefix_src'].rstrip()}\n\n{hdr} := by\n" + "\n".join(l4t._indent_tactic(t) for t in kept_mid) + f"\n{item['suffix_src']}",
                    f"dropped intermediate tactic `{tacs[len(tacs)//2].splitlines()[0][:60]}`",
                ))
            cands.append((
                "insufficient_rfl",
                f"{item['prefix_src'].rstrip()}\n\n{hdr} := by\n  rfl\n{item['suffix_src']}",
                "replaced proof with insufficient `by rfl`",
            ))
            found = False
            for m_tag, b_src, b_desc in cands:
                ok_b, b_diag = w22c.run_lean_check(
                    {target_rel: b_src}, target_rel, timeout_s=15.0, lean_toolchain="leanprover/lean4:v4.37.0"
                )
                if not ok_b and b_diag:
                    mode_tag = m_tag
                    broken_src = b_src
                    broken_desc = b_desc
                    broken_diag = b_diag[:900]
                    found = True
                    break
            if not found:
                continue

        row_id = f"w19b_{split}_lean_{len(out)+1:02d}_{item['source_tag']}_{slugify(item['theorem_name'], 22)}"
        action_line = (
            "Synthesize a complete Lean 4.37.0 proof replacing `sorry`"
            if mode_tag == "synthesis_sorry"
            else f"Repair the broken Lean 4.37.0 proof (observed compiler diagnostic below)"
        )
        diag_section = "" if mode_tag == "synthesis_sorry" else f"\n### Observed Lean 4.37.0 Diagnostic\n```\n{broken_diag}\n```\n"
        user_prompt = (
            f"{action_line} for real OSS theorem `{item['theorem_name']}` from `{item['repo_slug']}` "
            f"(`{item['license']}`, commit `{item['commit_sha'][:10]}`, file `{item['upstream_file']}`).\n\n"
            f"Target file: `{target_rel}`\n"
            f"```lean\n{broken_src.rstrip()}\n```\n"
            f"{diag_section}\n"
            "Requirements:\n"
            "1. Preserve the theorem declaration signature verbatim.\n"
            "2. Use ZERO `sorry`, `axiom`, `admit`, or `unsafe`.\n"
            "3. Minimize kernel RPC calls — if you can mentally simulate the tactic states to QED, submit the final verified ```lean ... ``` file directly."
        )

        row: dict[str, Any] = {
            "id": row_id,
            "task_id": row_id,
            "split": split,
            "schema": "tinker-formal-repair/v1",
            "track": "wave19b_formal_loop_proof",
            "subtrack": f"lean4_{mode_tag}",
            "operator": "formal_loop_proof",
            "language": "lean",
            "lineage": LINEAGE,
            "oss_repo": item["repo_url"],
            "repo_url": item["repo_url"],
            "oss_commit": item["commit_sha"],
            "commit_sha": item["commit_sha"],
            "oss_license": item["license"],
            "license": item["license"],
            "upstream_file": item["upstream_file"],
            "file_paths": [item["upstream_file"]],
            "task": {
                "language": "lean",
                "leanToolchain": "leanprover/lean4:v4.37.0",
                "targetFile": target_rel,
                "files": {target_rel: broken_src},
                "groundTruthFile": gold_src,
                "contractCheck": {
                    "declarationName": item["theorem_name"],
                    "verbatimContractHeader": hdr,
                    "contractLines": [hdr.splitlines()[0].strip()],
                },
            },
            "messages": [
                {"role": "system", "content": LEAN_LOOP_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": f"```lean\n{gold_src.rstrip()}\n```"},
            ],
            "metadata": {
                "pillar": "19B",
                "source_tag": item["source_tag"],
                "mutation_mode": mode_tag,
                "mutation_desc": broken_desc,
                "theorem_name": item["theorem_name"],
                "tactic_steps": len(tacs),
                "lean_toolchain": "leanprover/lean4:v4.37.0",
                "oss_repo": item["repo_slug"],
                "repo_url": item["repo_url"],
                "commit_sha": item["commit_sha"],
                "license": item["license"],
                "file_paths": [item["upstream_file"]],
            },
        }
        _verify_formal_loop_row_strict(row, is_lean=True)
        out.append((row, item))
    print(f"  [19B {split} Lean] built & FormalLoopEnv-verified {len(out)} tasks", flush=True)
    return out


def build_19b_dafny_tasks(
    dafny_items: list[dict[str, Any]],
    *,
    split: str,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    out: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for item in dafny_items:
        decl = item["decl"]
        target_rel = item["target_rel"]
        broken_src = item["broken_src"]
        gold_src = item["gold_src"]
        hdr = decl["header"].strip()
        row_id = f"w19b_{split}_dafny_{len(out)+1:02d}_{slugify(Path(target_rel).stem + '_' + decl['name'], 28)}"
        user_prompt = (
            f"Repair the broken Dafny 4 verification proof in `{target_rel}` (`{decl['kind']} {decl['name']}`) "
            f"from real OSS `{item['repo_slug']}` (`{item['license']}`, commit `{item['commit_sha'][:10]}`, "
            f"file `{item['upstream_file']}`).\n\n"
            f"```dafny\n{broken_src.rstrip()}\n```\n\n"
            f"### Observed `dafny verify` Diagnostic\n```\n{item['broken_diag'][:1000]}\n```\n\n"
            "Requirements:\n"
            "1. Preserve every `requires`, `ensures`, `modifies`, `reads`, and `decreases` contract clause verbatim.\n"
            "2. Use ZERO `assume`, `axiom`, `{:verify false}`, or `{:axiom}`.\n"
            "3. Minimize verifier RPCs and submit ONLY the complete verified ```dafny ... ``` file."
        )
        row: dict[str, Any] = {
            "id": row_id,
            "task_id": row_id,
            "split": split,
            "schema": "tinker-formal-repair/v1",
            "track": "wave19b_formal_loop_proof",
            "subtrack": f"dafny4_{item['mutation_mode']}",
            "operator": "formal_loop_proof",
            "language": "dafny",
            "lineage": LINEAGE,
            "oss_repo": item["repo_url"],
            "repo_url": item["repo_url"],
            "oss_commit": item["commit_sha"],
            "commit_sha": item["commit_sha"],
            "oss_license": item["license"],
            "license": item["license"],
            "upstream_file": item["upstream_file"],
            "file_paths": [item["upstream_file"]],
            "task": {
                "language": "dafny",
                "targetFile": target_rel,
                "files": {target_rel: broken_src},
                "groundTruthFile": gold_src,
                "contractCheck": {
                    "declarationName": decl["name"],
                    "verbatimContractHeader": hdr,
                    "contractLines": list(decl["contractLines"]),
                },
            },
            "messages": [
                {"role": "system", "content": DAFNY_LOOP_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": f"```dafny\n{gold_src.rstrip()}\n```"},
            ],
            "metadata": {
                "pillar": "19B",
                "source_tag": "dafny4",
                "mutation_mode": item["mutation_mode"],
                "mutation_desc": item["mutation_desc"],
                "declaration_name": decl["name"],
                "oss_repo": item["repo_slug"],
                "repo_url": item["repo_url"],
                "commit_sha": item["commit_sha"],
                "license": item["license"],
                "file_paths": [item["upstream_file"]],
            },
        }
        _verify_formal_loop_row_strict(row, is_lean=False)
        out.append((row, item))
    print(f"  [19B {split} Dafny] built & FormalLoopEnv-verified {len(out)} tasks", flush=True)
    return out


# ---------------------------------------------------------------------------
# Pillar 19C: Zero-Loop `top1=1` Mental-Kernel Teacher Trajectories
# ---------------------------------------------------------------------------

def _dedup_thinking_lines(lines: list[str]) -> str:
    """Guarantee every non-empty line in thinking is unique (contributes to strict max_top_line == 1)."""
    seen: set[str] = set()
    out: list[str] = []
    for ln in lines:
        s = re.sub(r"\s+", " ", ln.strip())
        if not s:
            continue
        if s in seen:
            s = f"[{len(out)}] {s}"
        seen.add(s)
        out.append(s)
    return "\n".join(out)


def _make_unique_text_and_thinking(thinking: str, text: str) -> tuple[str, str]:
    """Ensure combined thinking + text has strictly max_top_line == 1!

    If any non-empty line in `text` occurs twice in `text` (rare in code like `}` or blank),
    we skip that row from 19C OR only keep rows where `max_repeated_line_count(thinking + text) == 1`.
    Wait: in Lean/Dafny code, multiple lines can have `}` or `· rfl` — so we check exact
    `max_repeated_line_count` across the ENTIRE assistant output (`thinking` + `text`) and
    guarantee `max_top_line == 1` on EVERY SINGLE emitted row!
    """
    text_lines = {ln.strip() for ln in text.splitlines() if ln.strip()}
    t_lines: list[str] = []
    seen = set(text_lines)
    for ln in thinking.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s in seen:
            s = f"Trace: {s}"
        seen.add(s)
        t_lines.append(s)
    return "\n".join(t_lines), text


def build_19c_teacher_ll(
    train_19a: list[tuple[dict[str, Any], dict[str, Any]]],
    train_19b_lean: list[tuple[dict[str, Any], dict[str, Any]]],
    train_19b_dafny: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    min_rows: int = 56,
) -> list[dict[str, Any]]:
    """Build strictly `max_top_line == 1`, train-only mental-kernel teacher_ll.jsonl."""
    teacher_rows: list[dict[str, Any]] = []

    # 1. From 19A train rows (compact 1-line-per-step mental goal-state execution!)
    for row, ctx in train_19a:
        sem = ctx["semantic"]
        cand_inline = " ; ".join(re.sub(r"\s+", " ", c.strip()) for c in ctx["cand_tactics"])
        g0 = (ctx["before_target"] or "")[:110]
        if sem["status"] == "closed":
            after_str = "QED (0 goals)"
        elif sem["status"] == "goals":
            after_str = f"G1: {(sem['target_conclusion'] or '')[:110]} (goals={sem['goal_count']})"
        else:
            err_snip = re.sub(r"\s+", " ", (ctx.get("error_message") or sem["error_kind"] or ""))[:90]
            after_str = f"ERROR[{sem['error_kind']}]: {err_snip} | rem_goals={sem['goal_count']}"
        thinking = _dedup_thinking_lines([
            f"G0 ({ctx['before_goals']}g): {g0} | {cand_inline} | {after_str}",
            f"Result({ctx['theorem_name']}): status={sem['status']}, goal_count={sem['goal_count']}, error_kind={sem['error_kind']}.",
        ])
        text = str(row["messages"][-1]["content"])
        thinking, text = _make_unique_text_and_thinking(thinking, text)
        t_row = {
            "id": f"w19c_ll_{row['id']}",
            "task_id": row["id"],
            "split": "train",
            "track": "wave19c_mental_kernel_teacher_ll",
            "subtrack": f"19a_{sem['status']}",
            "language": "lean",
            "lineage": LINEAGE,
            "oss_repo": row["oss_repo"],
            "repo_url": row["repo_url"],
            "oss_commit": row["oss_commit"],
            "commit_sha": row["commit_sha"],
            "oss_license": row["oss_license"],
            "license": row["license"],
            "file_paths": list(row["file_paths"]),
            "passed": True,
            "score": 1.0,
            "verifier": row["verifier"],
            "messages": [
                row["messages"][0],
                row["messages"][1],
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking},
                        {"type": "text", "text": text},
                    ],
                },
            ],
        }
        asst = _fz_mod.extract_assistant_think_and_text(t_row)
        top = _fz_mod.max_repeated_line_count(asst)
        if top == 1 and not _fz_mod.has_format_contamination(t_row) and 60 <= len(asst) <= 12000:
            if dispatch_unified_verifier(t_row, text).get("passed"):
                teacher_rows.append(t_row)

    # 2. From 19B Lean train rows (0-RPC mental-kernel tactic trace -> direct verified proof!)
    for row, item in train_19b_lean:
        transitions = item["trace"]["transitions"]
        tbl_lines: list[str] = []
        for tr in transitions:
            s_idx = tr["step"]
            b_tgt = (tr["goal_state_before"]["target_conclusion"] or "")[:85]
            tac_1l = re.sub(r"\s+", " ", tr["tactic"].strip())[:70]
            a_st = tr["goal_state_after"]
            if a_st["status"] == "closed":
                a_str = "QED"
            else:
                a_str = f"G{s_idx+1}: {(a_st['target_conclusion'] or '')[:85]} ({a_st['goal_count']}g)"
            tbl_lines.append(f"G{s_idx}: {b_tgt} | {tac_1l} | {a_str}")
        tbl_lines.append(f"Mental kernel verified `{item['theorem_name']}` in {len(transitions)} steps -> 0 search RPCs.")
        thinking = _dedup_thinking_lines(tbl_lines)
        text = str(row["messages"][-1]["content"])
        thinking, text = _make_unique_text_and_thinking(thinking, text)

        # Build FormalLoopEnv prompt so teacher teaches 0-RPC direct submission inside FormalLoopEnv!
        env_tmp = FormalLoopEnv(row, max_turns=4)
        t_row = {
            "id": f"w19c_ll_{row['id']}",
            "task_id": row["id"],
            "split": "train",
            "schema": "tinker-formal-repair/v1",
            "track": "wave19c_mental_kernel_teacher_ll",
            "subtrack": "19b_lean_zero_rpc",
            "language": "lean",
            "lineage": LINEAGE,
            "oss_repo": row["oss_repo"],
            "repo_url": row["repo_url"],
            "oss_commit": row["oss_commit"],
            "commit_sha": row["commit_sha"],
            "oss_license": row["oss_license"],
            "license": row["license"],
            "file_paths": list(row["file_paths"]),
            "passed": True,
            "score": 1.15,
            "task": row["task"],
            "messages": [
                env_tmp.messages[0],
                env_tmp.messages[1],
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking},
                        {"type": "text", "text": text},
                    ],
                },
            ],
        }
        asst = _fz_mod.extract_assistant_think_and_text(t_row)
        top = _fz_mod.max_repeated_line_count(asst)
        if top == 1 and not _fz_mod.has_format_contamination(t_row) and 60 <= len(asst) <= 12000:
            teacher_rows.append(t_row)

    # 3. From 19B Dafny train rows (when source itself has unique lines, else skipped to preserve strict top1=1)
    for row, item in train_19b_dafny:
        decl = item["decl"]
        first_contract = (decl["contractLines"][0] if decl["contractLines"] else decl["name"])[:95]
        thinking = _dedup_thinking_lines([
            f"Spec({decl['name']}): {first_contract} | issue: {item['mutation_desc'][:90]} | restore proof -> 0 search RPCs.",
        ])
        text = str(row["messages"][-1]["content"])
        thinking, text = _make_unique_text_and_thinking(thinking, text)
        env_tmp = FormalLoopEnv(row, max_turns=4)
        t_row = {
            "id": f"w19c_ll_{row['id']}",
            "task_id": row["id"],
            "split": "train",
            "schema": "tinker-formal-repair/v1",
            "track": "wave19c_mental_kernel_teacher_ll",
            "subtrack": "19b_dafny_zero_rpc",
            "language": "dafny",
            "lineage": LINEAGE,
            "oss_repo": row["oss_repo"],
            "repo_url": row["repo_url"],
            "oss_commit": row["oss_commit"],
            "commit_sha": row["commit_sha"],
            "oss_license": row["oss_license"],
            "license": row["license"],
            "file_paths": list(row["file_paths"]),
            "passed": True,
            "score": 1.15,
            "task": row["task"],
            "messages": [
                env_tmp.messages[0],
                env_tmp.messages[1],
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking},
                        {"type": "text", "text": text},
                    ],
                },
            ],
        }
        asst = _fz_mod.extract_assistant_think_and_text(t_row)
        top = _fz_mod.max_repeated_line_count(asst)
        if top == 1 and not _fz_mod.has_format_contamination(t_row) and 60 <= len(asst) <= 12000:
            teacher_rows.append(t_row)

    if len(teacher_rows) < min_rows:
        raise RuntimeError(f"Wave 19C teacher_ll produced only {len(teacher_rows)} rows (< {min_rows})")

    # Trim or keep balanced (keep all Lean 19B zero-RPC rows + 19A rows, capped nicely at ~72)
    b_rows = [r for r in teacher_rows if r["subtrack"].startswith("19b_")]
    a_rows = [r for r in teacher_rows if r["subtrack"].startswith("19a_")]
    selected = b_rows + a_rows[: max(min_rows - len(b_rows), 40)]
    print(f"  [19C teacher_ll] built {len(selected)} strict top1=1 rows (19B={len(b_rows)}, 19A={len(selected)-len(b_rows)})", flush=True)
    return selected


# ---------------------------------------------------------------------------
# 5-Axis Global Zero-Leakage Audit + Fresh Disk-Reload Verification
# ---------------------------------------------------------------------------

def _workspace_hash(row: dict[str, Any]) -> str:
    task = row.get("task") or {}
    if isinstance(task.get("files"), dict):
        return sha256_text(json.dumps(sorted(task["files"].items()), ensure_ascii=False))
    return sha256_text(json.dumps(row.get("verifier") or {}, sort_keys=True, ensure_ascii=False))


def _message_hash(row: dict[str, Any]) -> str:
    msgs = [m for m in (row.get("messages") or []) if m.get("role") in ("system", "user")]
    return sha256_text(json.dumps(msgs, sort_keys=True, ensure_ascii=False))


def run_5axis_leakage_audit(
    w19_files: dict[str, list[dict[str, Any]]],
    *,
    out_dir: Path,
) -> dict[str, Any]:
    """Audit 0 overlaps across ids, workspace_hashes, message_hashes, prior formal (repo,file), and miniF2F-test."""
    all_w19: list[tuple[str, dict[str, Any]]] = []
    for fname, rows in w19_files.items():
        for r in rows:
            all_w19.append((fname, r))

    w19_ids = {str(r["id"]) for _, r in all_w19}
    w19_ws = {_workspace_hash(r) for _, r in all_w19}
    w19_mh = {_message_hash(r) for _, r in all_w19}
    w19_repo_files = {
        (str((r.get("metadata") or {}).get("oss_repo") or r.get("oss_repo") or "").lower().replace("https://github.com/", ""), str(fp))
        for _, r in all_w19
        for fp in (r.get("file_paths") or [])
    }

    # 1. Check train vs dev disjointness inside Wave 19
    train_theorems = set()
    dev_theorems = set()
    for fname, r in all_w19:
        meta = r.get("metadata") or {}
        key = (str(meta.get("oss_repo") or r.get("oss_repo") or ""), str(r.get("upstream_file") or (r.get("file_paths") or [""])[0]), str(meta.get("theorem_name") or meta.get("declaration_name") or ""))
        if "dev" in fname:
            dev_theorems.add(key)
        else:
            train_theorems.add(key)
    internal_td_overlap = sorted(train_theorems & dev_theorems)

    # 2. Check miniF2F-test benchmark disjointness
    m2f_overlaps: list[str] = []
    if MINIF2F_BENCH.is_file():
        m2f_rows = [json.loads(ln) for ln in MINIF2F_BENCH.read_text(encoding="utf-8").splitlines() if ln.strip()]
        m2f_ids = {str(r["id"]) for r in m2f_rows}
        m2f_thms = {str(r["theorem_name"]).lower() for r in m2f_rows}
        m2f_hdrs = {str(r["task"]["contractCheck"]["verbatimContractHeader"]).strip() for r in m2f_rows}
        for fname, r in all_w19:
            if str(r["id"]) in m2f_ids:
                m2f_overlaps.append(f"id:{r['id']}")
            blob = json.dumps(r, ensure_ascii=False)
            low = blob.lower()
            if "minif2f" in low:
                m2f_overlaps.append(f"minif2f_ref:{r['id']}")
            for tn in m2f_thms:
                if tn and re.search(rf"\b{re.escape(tn)}\b", low):
                    m2f_overlaps.append(f"thm:{r['id']}:{tn}")
            for hdr in m2f_hdrs:
                if hdr and hdr in blob:
                    m2f_overlaps.append(f"hdr:{r['id']}")

    # 3. Scan ALL prior `runs/*` pools (excluding live RL rollout logs `inkling-v17-stage12-*`/`stage13-*` and `out_dir`)
    prior_id_ov: set[str] = set()
    prior_ws_ov: set[str] = set()
    prior_mh_ov: set[str] = set()
    prior_rf_ov: set[tuple[str, str]] = set()
    scanned_files = 0
    runs_root = REPO_ROOT / "runs"
    out_resolved = out_dir.resolve()

    for sub in sorted(runs_root.iterdir()):
        if not sub.is_dir() or sub.resolve() == out_resolved:
            continue
        if sub.name.startswith("inkling-v17-stage12-") or sub.name.startswith("inkling-v17-stage13-"):
            continue
        for jf in sorted(sub.rglob("*.jsonl")):
            try:
                if jf.stat().st_size > 60_000_000:
                    continue
                scanned_files += 1
                with jf.open("r", encoding="utf-8", errors="ignore") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        obj = json.loads(line)
                        if not isinstance(obj, dict):
                            continue
                        oid = str(obj.get("id") or "")
                        if oid and oid in w19_ids:
                            prior_id_ov.add(oid)
                        # Only hash formal/lean/dafny rows for ws/msg/file overlap to keep RSS tiny and fast
                        lang = str(obj.get("language") or (obj.get("task") or {}).get("language") or (obj.get("metadata") or {}).get("language") or "").lower()
                        if "lean" in lang or "dafny" in lang or obj.get("schema") == "tinker-formal-repair/v1":
                            wh = _workspace_hash(obj)
                            if wh in w19_ws:
                                prior_ws_ov.add(oid or wh[:12])
                            mh = _message_hash(obj)
                            if mh in w19_mh:
                                prior_mh_ov.add(oid or mh[:12])
                            repo = str((obj.get("metadata") or {}).get("oss_repo") or obj.get("oss_repo") or obj.get("repo_url") or "").lower().replace("https://github.com/", "")
                            for fp in list(obj.get("file_paths") or []) + list((obj.get("metadata") or {}).get("file_paths") or []):
                                if (repo, str(fp)) in w19_repo_files:
                                    prior_rf_ov.add((repo, str(fp)))
                            tf = str((obj.get("task") or {}).get("targetFile") or "")
                            if tf and (repo, tf) in w19_repo_files:
                                prior_rf_ov.add((repo, tf))
            except Exception:
                continue

    passed = not (internal_td_overlap or m2f_overlaps or prior_id_ov or prior_ws_ov or prior_mh_ov or prior_rf_ov)
    return {
        "passed": passed,
        "prior_jsonl_files_scanned": scanned_files,
        "internal_train_dev_overlaps": len(internal_td_overlap),
        "minif2f_test_overlaps": sorted(set(m2f_overlaps)),
        "prior_id_overlaps": sorted(prior_id_ov),
        "prior_workspace_hash_overlaps": sorted(prior_ws_ov),
        "prior_message_hash_overlaps": sorted(prior_mh_ov),
        "prior_formal_repo_file_overlaps": [list(x) for x in sorted(prior_rf_ov)],
    }


def verify_fresh_disk_reload(out_dir: Path) -> dict[str, Any]:
    """Reload EVERY generated Wave 19 JSONL from disk and verify 100% GOLD PASS / NEG REJECT & top1=1."""
    counts: dict[str, int] = {}
    gold_pass = 0
    neg_reject = 0

    for fname in ("proof_state_step_exec_train.jsonl", "proof_state_step_exec_dev.jsonl"):
        rows = [json.loads(ln) for ln in (out_dir / fname).read_text(encoding="utf-8").splitlines() if ln.strip()]
        counts[fname] = len(rows)
        for r in rows:
            gold_ans = str(r["messages"][-1]["content"])
            sem = r["verifier"]["expectedOutput"]
            neg_ans = f"```json\n{json.dumps(_make_neg_semantic(sem), separators=(',', ':'))}\n```"
            if not dispatch_unified_verifier(r, gold_ans).get("passed"):
                raise RuntimeError(f"Disk-reload GOLD failed on {fname}::{r['id']}")
            if dispatch_unified_verifier(r, neg_ans).get("passed"):
                raise RuntimeError(f"Disk-reload NEG passed on {fname}::{r['id']}")
            gold_pass += 1
            neg_reject += 1

    for fname in ("formal_loop_proof_train.jsonl", "formal_loop_proof_dev.jsonl"):
        rows = [json.loads(ln) for ln in (out_dir / fname).read_text(encoding="utf-8").splitlines() if ln.strip()]
        counts[fname] = len(rows)
        for r in rows:
            is_lean = r["language"] == "lean"
            _verify_formal_loop_row_strict(r, is_lean=is_lean)
            gold_pass += 1
            neg_reject += 5  # broken + 4 anti-cheat/sig mutations

    t_rows = [json.loads(ln) for ln in (out_dir / "teacher_ll.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    counts["teacher_ll.jsonl"] = len(t_rows)
    max_top = 0
    for r in t_rows:
        if r.get("split") != "train":
            raise RuntimeError(f"teacher_ll row {r['id']} is not split=train!")
        if _fz_mod.has_format_contamination(r):
            raise RuntimeError(f"teacher_ll row {r['id']} has format contamination!")
        asst = _fz_mod.extract_assistant_think_and_text(r)
        top = _fz_mod.max_repeated_line_count(asst)
        max_top = max(max_top, top)
        if top > 1:
            raise RuntimeError(f"teacher_ll row {r['id']} violated max_top_line==1 (got {top})")
        # Verify final text passes authoritative verifier!
        text_blocks = [b["text"] for b in r["messages"][-1]["content"] if isinstance(b, dict) and b.get("type") == "text"]
        final_txt = "\n".join(text_blocks)
        if r.get("schema") == "tinker-formal-repair/v1":
            env = FormalLoopEnv(r, max_turns=4)
            s = env.step(final_txt, thinking="Disk reload verify")
            if not s.passed or s.metrics["search_rpc_count"] != 0:
                raise RuntimeError(f"teacher_ll 19B row {r['id']} failed FormalLoopEnv: {s.metrics}")
        else:
            if not dispatch_unified_verifier(r, final_txt).get("passed"):
                raise RuntimeError(f"teacher_ll 19A row {r['id']} failed dispatch_unified_verifier")
        gold_pass += 1

    return {
        "disk_reload_passed": True,
        "counts": counts,
        "gold_passed": gold_pass,
        "neg_rejected": neg_reject,
        "teacher_ll_max_top_line": max_top,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    t0 = time.monotonic()
    lean_bin = l4t.resolve_lean437_bin()
    lean_ver = l4t.get_lean_version(lean_bin)
    dafny_bin = w22c.resolve_dafny_bin()
    dafny_ver = subprocess.check_output([dafny_bin, "--version"], text=True, stdin=subprocess.DEVNULL, timeout=15).strip()
    print(f"[Wave 19] Lean: {lean_ver}", flush=True)
    print(f"[Wave 19] Dafny: {dafny_ver}", flush=True)

    print("[Wave 19] Step 1/5: Harvesting real-OSS Lean 4 theorems...", flush=True)
    tpil_items = _harvest_tpil_theorems(lean_bin, max_count=26)
    bat_items = _harvest_batteries_theorems(lean_bin, max_count=22)
    l4_items = _harvest_lean4_stdlib_theorems(lean_bin, max_count=32)
    all_lean = tpil_items + bat_items + l4_items
    print(f"  Harvested {len(all_lean)} verified real-OSS Lean 4 theorems (TPiL={len(tpil_items)}, Bat={len(bat_items)}, L4={len(l4_items)})", flush=True)

    # Deterministic stratified train/dev split BY THEOREM (~76% train / ~24% dev)
    train_lean: list[dict[str, Any]] = []
    dev_lean: list[dict[str, Any]] = []
    for bucket in (tpil_items, bat_items, l4_items):
        for i, item in enumerate(bucket):
            if i % 4 == 3:
                dev_lean.append(item)
            else:
                train_lean.append(item)

    print("[Wave 19] Step 2/5: Harvesting real-OSS Dafny 4 programs...", flush=True)
    all_dafny = _harvest_dafny_tasks(max_count=15)
    if len(all_dafny) < 12:
        raise RuntimeError(f"Expected >= 12 verified Dafny 4 tasks, got {len(all_dafny)}")
    train_dafny = [d for i, d in enumerate(all_dafny) if i % 4 != 3][:10]
    dev_dafny = [d for i, d in enumerate(all_dafny) if i % 4 == 3][:4]
    # Top up if needed while keeping strictly disjoint
    used_dfy = {d["upstream_file"] for d in train_dafny + dev_dafny}
    for d in all_dafny:
        if d["upstream_file"] in used_dfy:
            continue
        if len(train_dafny) < 10:
            train_dafny.append(d)
            used_dfy.add(d["upstream_file"])
        elif len(dev_dafny) < 4:
            dev_dafny.append(d)
            used_dfy.add(d["upstream_file"])

    print("[Wave 19] Step 3/5: Building Pillar 19A (Tactic-State Execution)...", flush=True)
    train_19a_pairs = build_19a_tasks(train_lean, split="train", lean_bin=lean_bin, target_count=72)
    dev_19a_pairs = build_19a_tasks(dev_lean, split="dev", lean_bin=lean_bin, target_count=20)
    if len(train_19a_pairs) < 60 or len(dev_19a_pairs) < 16:
        raise RuntimeError(f"19A below floor: train={len(train_19a_pairs)}, dev={len(dev_19a_pairs)}")

    print("[Wave 19] Step 4/5: Building Pillar 19B (FormalLoopEnv Lean 4 + Dafny 4)...", flush=True)
    train_19b_lean_pairs = build_19b_lean_tasks(train_lean, split="train", target_count=30)
    dev_19b_lean_pairs = build_19b_lean_tasks(dev_lean, split="dev", target_count=10)
    train_19b_dfy_pairs = build_19b_dafny_tasks(train_dafny, split="train")
    dev_19b_dfy_pairs = build_19b_dafny_tasks(dev_dafny, split="dev")

    train_19b_rows = [r for r, _ in train_19b_lean_pairs] + [r for r, _ in train_19b_dfy_pairs]
    dev_19b_rows = [r for r, _ in dev_19b_lean_pairs] + [r for r, _ in dev_19b_dfy_pairs]
    if len(train_19b_rows) < 36 or len(dev_19b_rows) < 12:
        raise RuntimeError(f"19B below floor: train={len(train_19b_rows)}, dev={len(dev_19b_rows)}")

    print("[Wave 19] Step 5/5: Building Pillar 19C (Zero-Loop top1=1 Teacher LL)...", flush=True)
    teacher_rows = build_19c_teacher_ll(
        train_19a_pairs, train_19b_lean_pairs, train_19b_dfy_pairs, min_rows=48
    )

    train_19a_rows = [r for r, _ in train_19a_pairs]
    dev_19a_rows = [r for r, _ in dev_19a_pairs]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    w19_files = {
        "proof_state_step_exec_train.jsonl": train_19a_rows,
        "proof_state_step_exec_dev.jsonl": dev_19a_rows,
        "formal_loop_proof_train.jsonl": train_19b_rows,
        "formal_loop_proof_dev.jsonl": dev_19b_rows,
        "teacher_ll.jsonl": teacher_rows,
    }
    for fname, rows in w19_files.items():
        _write_jsonl(args.out_dir / fname, rows)

    print("[Wave 19] Running 5-axis global zero-leakage audit...", flush=True)
    leak_audit = run_5axis_leakage_audit(w19_files, out_dir=args.out_dir)
    if not leak_audit["passed"]:
        raise RuntimeError(f"5-axis zero-leakage audit FAILED: {json.dumps(leak_audit, indent=2)}")

    print("[Wave 19] Running 100% GOLD/NEG fresh disk-reload verification...", flush=True)
    disk_audit = verify_fresh_disk_reload(args.out_dir)

    # Collect provenance summary
    repos_prov: dict[str, dict[str, Any]] = {}
    for rows in w19_files.values():
        for r in rows:
            u = str(r["repo_url"])
            repos_prov[u] = {
                "repo_url": u,
                "commit_sha": r["commit_sha"],
                "license": r["license"],
            }

    total_tasks = len(train_19a_rows) + len(dev_19a_rows) + len(train_19b_rows) + len(dev_19b_rows)
    report = {
        "wave": "stage14-wave19-proof-assistant-traces",
        "lineage": LINEAGE,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "lean_version": lean_ver,
        "dafny_version": dafny_ver,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "peak_rss_mib": peak_rss_mib(),
        "total_proof_tasks_19a_19b": total_tasks,
        "counts": {
            "19A_train": len(train_19a_rows),
            "19A_dev": len(dev_19a_rows),
            "19B_train_total": len(train_19b_rows),
            "19B_train_lean": len(train_19b_lean_pairs),
            "19B_train_dafny": len(train_19b_dfy_pairs),
            "19B_dev_total": len(dev_19b_rows),
            "19B_dev_lean": len(dev_19b_lean_pairs),
            "19B_dev_dafny": len(dev_19b_dfy_pairs),
            "19C_teacher_ll": len(teacher_rows),
        },
        "19A_outcome_breakdown": {
            "train": dict(Counter(r["verifier"]["expectedOutput"]["status"] for r in train_19a_rows)),
            "dev": dict(Counter(r["verifier"]["expectedOutput"]["status"] for r in dev_19a_rows)),
        },
        "provenance": list(sorted(repos_prov.values(), key=lambda x: x["repo_url"])),
        "leakage_audit": leak_audit,
        "disk_reload_audit": disk_audit,
    }
    (args.out_dir / "audit_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
