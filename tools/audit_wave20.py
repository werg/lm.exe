#!/usr/bin/env python3
"""Global Zero-Contamination, Freshness, Schema, and Disk Auditor for Wave 20 (Stage 17 Frontier Stretch)."""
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
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_multilang.reactive import ReactiveSession  # noqa: E402
from tinker_multimodal.free_pseudo_spec_env import audit_description_to_pseudo_row  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env  # noqa: E402
from wave20_common import (  # noqa: E402
    OUT_DIR,
    WORK_ROOT,
    _extract_row_fields,
    load_heldout_ledger,
    load_prior_train_ledger,
    norm_repo,
)

EXPECTED_FILES: tuple[str, ...] = (
    "wave20a_lean4_vloop.jsonl",
    "wave20a_lean4_single.jsonl",
    "wave20a_lean4_teacher_ll.jsonl",
    "wave20b_bold_healing_vloop.jsonl",
    "wave20b_bold_healing_teacher_ll.jsonl",
    "wave20c_futamura_vloop.jsonl",
    "wave20c_futamura_bridge.jsonl",
    "wave20c_futamura_single.jsonl",
    "wave20c_futamura_opsd_ll.jsonl",
    "wave20c_futamura_fast_distill_ll.jsonl",
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def audit_wave20() -> dict[str, Any]:
    # Clean temporary clone workspace first
    if WORK_ROOT.exists():
        shutil.rmtree(WORK_ROOT, ignore_errors=True)

    loaded: dict[str, list[dict[str, Any]]] = {}
    for fname in EXPECTED_FILES:
        p = OUT_DIR / fname
        if not p.is_file():
            raise RuntimeError(f"Missing expected Wave 20 output file: {p}")
        loaded[fname] = _load_jsonl(p)

    # Collect Wave 20 global fingerprint sets
    w20_bucket: dict[str, set[str]] = {
        "ids": set(),
        "repos": set(),
        "commits": set(),
        "theorems": set(),
        "lean_stmts": set(),
        "packages": set(),
    }
    all_rows: list[dict[str, Any]] = []
    for fname, rows in loaded.items():
        for r in rows:
            assert r.get("split") == "train", f"{fname}: non-train split in {r.get('id')}"
            _extract_row_fields(r, w20_bucket)
            all_rows.append(r)

    # 1. Exhaustive per-benchmark held-out contamination check
    by_bench = load_heldout_ledger()
    bench_overlaps: dict[str, dict[str, int]] = {}
    total_heldout_collisions = 0
    for brel, bset in by_bench.items():
        ov = {ax: len(w20_bucket[ax] & bset[ax]) for ax in w20_bucket}
        bench_overlaps[brel] = ov
        tot = sum(ov.values())
        if tot > 0:
            total_heldout_collisions += tot
            details = {ax: sorted(w20_bucket[ax] & bset[ax])[:5] for ax in w20_bucket if w20_bucket[ax] & bset[ax]}
            raise RuntimeError(f"HELD-OUT CONTAMINATION vs {brel}: {details}")

    # 2. Prior training wave freshness check
    prior = load_prior_train_ledger()
    prior_ov = {ax: len(w20_bucket[ax] & prior[ax]) for ax in ("ids", "repos", "theorems", "packages")}
    if any(prior_ov.values()):
        raise RuntimeError(f"Prior training wave overlap: {prior_ov}")

    # 3. Pillar 20A checks
    w20a_v = loaded["wave20a_lean4_vloop.jsonl"]
    w20a_s = loaded["wave20a_lean4_single.jsonl"]
    w20a_l = loaded["wave20a_lean4_teacher_ll.jsonl"]
    for r in w20a_v:
        assert classify_interactive_env(r) == "formal_loop"
        assert r["task"]["leanToolchain"] == "leanprover/lean4:v4.37.1"
        assert "sorry" not in r["task"]["groundTruthFile"]
        assert "```lean4" in r["messages"][-1]["content"]

    # 4. Pillar 20B checks
    w20b_v = loaded["wave20b_bold_healing_vloop.jsonl"]
    w20b_l = loaded["wave20b_bold_healing_teacher_ll.jsonl"]
    w20b_fams = Counter(r.get("bug_family") for r in w20b_v)
    w20b_modes = Counter(r["verifier"]["kind"] for r in w20b_v)
    w20b_repos = {norm_repo(r["repo_slug"]) for r in w20b_v}
    assert w20b_fams.get("unhinted_adversarial_no_overheal", 0) == 0, "Family E forbidden!"
    assert len(w20b_repos) == len(w20b_v), "Duplicate repos in Wave 20B"
    for r in w20b_v:
        assert classify_interactive_env(r) == "large_repo_loop"
        assert r.get("classical_native_pass") is False
        tar_p = REPO_ROOT / r["verifier"]["workspace_tar_gz"]
        assert tar_p.is_file(), f"Missing workspace tar: {tar_p}"
        assert not check_prompt_neutrality(r["prompt"]), f"Prompt leak in {r['id']}"

    # 5. Pillar 20C checks
    w20c_v = loaded["wave20c_futamura_vloop.jsonl"]
    w20c_b = loaded["wave20c_futamura_bridge.jsonl"]
    w20c_s = loaded["wave20c_futamura_single.jsonl"]
    w20c_o = loaded["wave20c_futamura_opsd_ll.jsonl"]
    w20c_f = loaded["wave20c_futamura_fast_distill_ll.jsonl"]
    w20c_repos = {norm_repo(r["repo_url"]) for r in w20c_v}
    assert len(w20c_repos & w20b_repos) == 0, "Wave 20B/20C repo overlap!"
    for r in w20c_v:
        assert classify_interactive_env(r) == "large_repo_loop"
        fpc = r["verifier"]["free_pseudo_contract"]
        assert float(fpc["max_compression_ratio"]) <= 0.75
        assert int(fpc["min_procedures"]) >= 2
        if r.get("frontier_s2_mode") == "description_to_pseudo_to_exec":
            leak = audit_description_to_pseudo_row(r)
            assert leak["passed"], f"17D leak in {r['id']}: {leak}"
    for r in w20c_b:
        sess = ReactiveSession(r["task"])
        try:
            assert sess.messages
        finally:
            sess.close()
    for r in w20c_s:
        gold = str(r["messages"][-1]["content"])
        assert dispatch_unified_verifier(r, gold).get("passed") is True

    disk_mib = round(dir_size_mib(OUT_DIR), 2)
    counts = {fname: len(rows) for fname, rows in loaded.items()}
    report = {
        "passed": True,
        "output_dir": str(OUT_DIR),
        "disk_mib": disk_mib,
        "file_counts": counts,
        "summary": {
            "wave20a_lean4_theorems": len(w20a_v),
            "wave20b_bold_healing_tasks": len(w20b_v),
            "wave20b_unique_repos": len(w20b_repos),
            "wave20b_by_family": dict(sorted(w20b_fams.items())),
            "wave20b_by_verifier": dict(sorted(w20b_modes.items())),
            "wave20b_family_e_count": 0,
            "wave20c_rl_tasks": len(w20c_v) + len(w20c_b) + len(w20c_s),
            "wave20c_vloop_tasks": len(w20c_v),
            "wave20c_bridge_tasks": len(w20c_b),
            "wave20c_single_tasks": len(w20c_s),
            "wave20c_opsd_ll_rows": len(w20c_o),
            "wave20c_fast_distill_ll_rows": len(w20c_f),
            "wave20c_unique_packages": len(w20c_repos),
            "total_unique_oss_repos": len(w20b_repos) + len(w20c_repos),
            "total_heldout_benchmarks_checked": len(bench_overlaps),
            "total_heldout_collisions": total_heldout_collisions,
            "prior_train_overlap": prior_ov,
        },
        "heldout_overlaps_by_benchmark": bench_overlaps,
    }
    (OUT_DIR / "audit_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "wave": "stage17-wave20-frontier-stretch",
        "split": "train",
        "files": counts,
        "wave20a_theorems": [r["theorem_name"] for r in w20a_v],
        "wave20b_repos": sorted(w20b_repos),
        "wave20c_repos": sorted(w20c_repos),
        "disk_mib": disk_mib,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), flush=True)
    return report


if __name__ == "__main__":
    audit_wave20()
