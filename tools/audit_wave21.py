#!/usr/bin/env python3
"""Global Assembler + Zero-Contamination, Freshness, Multi-Turn Integrity & Disk Auditor for Wave 21 (Stage 18)."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import shutil
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from brb2_common import check_prompt_neutrality, dir_size_mib  # noqa: E402
from tinker_multilang.reactive import ReactiveSession  # noqa: E402
from tinker_multimodal.free_pseudo_spec_env import audit_description_to_pseudo_row  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env  # noqa: E402
from wave21_common import (  # noqa: E402
    LEDGER_CACHE,
    OUT_DIR,
    WORK_ROOT,
    _extract_row_fields,
    check_text_max_repeated_line,
    load_all_prior_waves_ledger,
    load_heldout_ledger,
    norm_repo,
    write_jsonl,
)

EXPECTED_CORE_FILES: tuple[str, ...] = (
    "wave21a_lean4_vloop.jsonl",
    "wave21a_lean4_single.jsonl",
    "wave21a_lean4_repair_ll.jsonl",
    "wave21b_bold_patch_vloop.jsonl",
    "wave21b_bold_patch_ll.jsonl",
    "wave21c_psb_vloop.jsonl",
    "wave21c_psb_bridge.jsonl",
    "wave21c_psb_ll.jsonl",
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _count_assistant_turns(msgs: list[dict[str, Any]]) -> int:
    return sum(1 for m in msgs if m.get("role") == "assistant")


def _assistant_texts(msgs: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for m in msgs:
        if m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, str):
                out.append(c)
            elif isinstance(c, list):
                out.append("\n".join(str(p.get("text") or "") for p in c if isinstance(p, dict)))
    return out


def audit_wave21() -> dict[str, Any]:
    if WORK_ROOT.exists():
        shutil.rmtree(WORK_ROOT, ignore_errors=True)

    loaded: dict[str, list[dict[str, Any]]] = {}
    for fname in EXPECTED_CORE_FILES:
        p = OUT_DIR / fname
        if not p.is_file():
            raise RuntimeError(f"Missing expected Wave 21 file: {p}")
        loaded[fname] = _load_jsonl(p)

    # Assemble combined verified wave21_rl_pool.jsonl (all RL tasks across 21A vloop/single, 21B vloop, 21C vloop/bridge)
    combined_rl: list[dict[str, Any]] = []
    for src_name in (
        "wave21a_lean4_vloop.jsonl",
        "wave21a_lean4_single.jsonl",
        "wave21b_bold_patch_vloop.jsonl",
        "wave21c_psb_vloop.jsonl",
        "wave21c_psb_bridge.jsonl",
    ):
        for r in loaded[src_name]:
            row_copy = dict(r)
            row_copy["_pool_source"] = src_name
            combined_rl.append(row_copy)
    write_jsonl(OUT_DIR / "wave21_rl_pool.jsonl", combined_rl)
    loaded["wave21_rl_pool.jsonl"] = combined_rl

    # Collect Wave 21 fingerprint sets across all core files
    w21_bucket: dict[str, set[str]] = {
        "ids": set(),
        "repos": set(),
        "commits": set(),
        "theorems": set(),
        "lean_stmts": set(),
        "packages": set(),
    }
    for fname in EXPECTED_CORE_FILES:
        for r in loaded[fname]:
            assert r.get("split") == "train", f"{fname}: non-train split in {r.get('id')}"
            _extract_row_fields(r, w21_bucket)

    # 1. Exhaustive per-benchmark held-out contamination check (ALL 22 held-out benchmarks)
    by_bench = load_heldout_ledger()
    bench_overlaps: dict[str, dict[str, int]] = {}
    total_heldout_collisions = 0
    for brel, bset in by_bench.items():
        ov = {ax: len(w21_bucket[ax] & bset[ax]) for ax in w21_bucket}
        bench_overlaps[brel] = ov
        tot = sum(ov.values())
        if tot > 0:
            total_heldout_collisions += tot
            details = {ax: sorted(w21_bucket[ax] & bset[ax])[:5] for ax in w21_bucket if w21_bucket[ax] & bset[ax]}
            raise RuntimeError(f"HELD-OUT CONTAMINATION vs {brel}: {details}")

    # 2. Exhaustive Waves 1-20 & prior stage pools freshness check (fresh scan, no stale cache)
    prior = load_all_prior_waves_ledger(use_cache=False)
    prior_ov = {ax: len(w21_bucket[ax] & prior[ax]) for ax in ("ids", "repos", "theorems", "lean_stmts", "packages")}
    if any(prior_ov.values()):
        details = {ax: sorted(w21_bucket[ax] & prior[ax])[:5] for ax in prior_ov if prior_ov[ax]}
        raise RuntimeError(f"PRIOR WAVE (1-20) CONTAMINATION: {prior_ov} -> {details}")

    # 3. Pillar 21A verification (multi-turn Lean 4.37.1 compiler-error repair)
    w21a_v = loaded["wave21a_lean4_vloop.jsonl"]
    w21a_s = loaded["wave21a_lean4_single.jsonl"]
    w21a_ll = loaded["wave21a_lean4_repair_ll.jsonl"]
    assert len(w21a_v) >= 48 and len(w21a_ll) == len(w21a_v)
    w21a_turns = Counter()
    for r in w21a_v:
        assert classify_interactive_env(r) == "formal_loop"
        assert r["task"]["leanToolchain"] == "leanprover/lean4:v4.37.1"
        assert "sorry" not in r["task"]["groundTruthFile"]
        assert "axiom" not in r["task"]["groundTruthFile"]
        assert "admit" not in r["task"]["groundTruthFile"]
    for r in w21a_ll:
        n_t = _count_assistant_turns(r["messages"])
        assert n_t in (2, 3), f"21A expected 2-3 turns, got {n_t} in {r['id']}"
        w21a_turns[n_t] += 1
        tool_msgs = [m for m in r["messages"] if m.get("role") == "tool"]
        assert len(tool_msgs) >= 1, f"21A missing tool observation in {r['id']}"
        t1_obs = json.loads(tool_msgs[0]["content"])
        assert t1_obs.get("passed") is False, f"21A Turn 1 did not fail in {r['id']}"
        assert str(t1_obs.get("diagnostic") or "").strip(), f"21A Turn 1 missing diagnostic in {r['id']}"
        asst = _assistant_texts(r["messages"])
        assert "check_lean" in asst[0], f"21A Turn 1 missing check_lean call in {r['id']}"
        assert "```lean4" in asst[-1] and "sorry" not in asst[-1], f"21A final proof invalid in {r['id']}"

    # 4. Pillar 21B verification (Bold multi-file exec_and_patch, ZERO direct_exec, ZERO Family E)
    w21b_v = loaded["wave21b_bold_patch_vloop.jsonl"]
    w21b_ll = loaded["wave21b_bold_patch_ll.jsonl"]
    assert len(w21b_v) >= 36 and len(w21b_ll) == len(w21b_v)
    w21b_fams = Counter(r.get("bug_family") for r in w21b_v)
    w21b_langs = Counter(r.get("language") for r in w21b_v)
    w21b_modes = Counter(r["verifier"]["kind"] for r in w21b_v)
    w21b_repos = {norm_repo(r["repo_slug"]) for r in w21b_v}
    assert w21b_fams.get("unhinted_adversarial_no_overheal", 0) == 0, "Family E forbidden!"
    assert w21b_modes.get("large_repo_direct_exec", 0) == 0, "direct_exec shortcuts forbidden in Wave 21B!"
    assert w21b_modes.get("large_repo_bugfix", 0) == len(w21b_v), "All 21B tasks must be large_repo_bugfix!"
    assert len(w21b_repos) == len(w21b_v), "Duplicate repos in Wave 21B!"
    for r in w21b_v:
        assert classify_interactive_env(r) == "large_repo_loop"
        assert r.get("classical_native_pass") is False
        tar_p = REPO_ROOT / r["verifier"]["workspace_tar_gz"]
        assert tar_p.is_file(), f"Missing workspace tar: {tar_p}"
        assert not check_prompt_neutrality(r["prompt"]), f"Prompt neutrality leak in {r['id']}"
    w21b_turns = Counter()
    for r in w21b_ll:
        n_t = _count_assistant_turns(r["messages"])
        assert 3 <= n_t <= 6, f"21B expected 3-6 turns, got {n_t} in {r['id']}"
        w21b_turns[n_t] += 1
        asst = _assistant_texts(r["messages"])
        joined = "\n".join(asst)
        assert joined.count("repo.read") >= 2, f"21B must call repo.read >=2 times across files: {r['id']}"
        assert "repo.edit" in joined, f"21B missing repo.edit patch: {r['id']}"
        assert "```json" in asst[-1], f"21B missing final JSON submission: {r['id']}"

    # 5. Pillar 21C verification (PSB multi-turn 17A + 17C_bridge + 17D)
    w21c_v = loaded["wave21c_psb_vloop.jsonl"]
    w21c_b = loaded["wave21c_psb_bridge.jsonl"]
    w21c_ll = loaded["wave21c_psb_ll.jsonl"]
    assert len(w21c_ll) >= 24
    w21c_repos = {norm_repo(r["repo_url"]) for r in w21c_v}
    assert len(w21c_repos & w21b_repos) == 0, "Wave 21B/21C repo overlap!"
    for r in w21c_v:
        assert classify_interactive_env(r) == "large_repo_loop"
        fpc = r["verifier"]["free_pseudo_contract"]
        assert float(fpc["max_compression_ratio"]) <= 0.75
        assert int(fpc["min_procedures"]) >= 2
        if r.get("frontier_s2_mode") == "description_to_pseudo_to_exec":
            leak = audit_description_to_pseudo_row(r)
            assert leak["passed"], f"17D leak in {r['id']}: {leak}"
    for r in w21c_b:
        sess = ReactiveSession(r["task"])
        try:
            assert sess.messages
        finally:
            sess.close()
    w21c_turns = Counter()
    for r in w21c_ll:
        n_t = _count_assistant_turns(r["messages"])
        assert n_t >= 3, f"21C expected >=3 turns, got {n_t} in {r['id']}"
        w21c_turns[n_t] += 1

    # Check zero line repetition across ALL teacher LL rows
    for fname in ("wave21a_lean4_repair_ll.jsonl", "wave21b_bold_patch_ll.jsonl", "wave21c_psb_ll.jsonl"):
        for r in loaded[fname]:
            for m in r["messages"]:
                if m.get("role") == "assistant":
                    c = m.get("content")
                    if isinstance(c, list):
                        for part in c:
                            txt = part.get("thinking") or part.get("text") or ""
                            assert check_text_max_repeated_line(txt) <= 1, f"{fname}:{r['id']} repeated line"

    if LEDGER_CACHE.is_file():
        LEDGER_CACHE.unlink(missing_ok=True)

    disk_mib = round(dir_size_mib(OUT_DIR), 2)
    counts = {fname: len(rows) for fname, rows in loaded.items()}
    report = {
        "passed": True,
        "wave": "stage18-wave21-multiturn-stretch",
        "output_dir": str(OUT_DIR),
        "disk_mib": disk_mib,
        "file_counts": counts,
        "summary": {
            "wave21a_lean4_theorems": len(w21a_v),
            "wave21a_repair_ll_rows": len(w21a_ll),
            "wave21a_turns_dist": dict(sorted(w21a_turns.items())),
            "wave21b_bold_patch_tasks": len(w21b_v),
            "wave21b_bold_patch_ll_rows": len(w21b_ll),
            "wave21b_unique_repos": len(w21b_repos),
            "wave21b_by_family": dict(sorted(w21b_fams.items())),
            "wave21b_by_language": dict(sorted(w21b_langs.items())),
            "wave21b_by_verifier": dict(sorted(w21b_modes.items())),
            "wave21b_turns_dist": dict(sorted(w21b_turns.items())),
            "wave21b_family_e_count": 0,
            "wave21b_direct_exec_count": 0,
            "wave21c_vloop_tasks": len(w21c_v),
            "wave21c_bridge_tasks": len(w21c_b),
            "wave21c_psb_ll_rows": len(w21c_ll),
            "wave21c_unique_packages": len(w21c_repos),
            "wave21c_turns_dist": dict(sorted(w21c_turns.items())),
            "combined_rl_pool_rows": len(combined_rl),
            "total_teacher_ll_rows": len(w21a_ll) + len(w21b_ll) + len(w21c_ll),
            "total_unique_oss_repos": len(w21b_repos) + len(w21c_repos),
            "total_heldout_benchmarks_checked": len(bench_overlaps),
            "total_heldout_collisions": total_heldout_collisions,
            "prior_waves_1_to_20_overlap": prior_ov,
        },
        "heldout_overlaps_by_benchmark": bench_overlaps,
    }
    (OUT_DIR / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "wave": "stage18-wave21-multiturn-stretch",
        "split": "train",
        "files": counts,
        "wave21a_theorems": [r["theorem_name"] for r in w21a_v],
        "wave21b_repos": sorted(w21b_repos),
        "wave21c_repos": sorted(w21c_repos),
        "disk_mib": disk_mib,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), flush=True)
    return report


if __name__ == "__main__":
    audit_wave21()
