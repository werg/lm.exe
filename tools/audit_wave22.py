#!/usr/bin/env python3
"""Global Zero-Contamination, Freshness, Schema, Live-Oracle & Disk Auditor for Wave 22 (Stage 20)."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from brb2_common import check_prompt_neutrality, dir_size_mib  # noqa: E402
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_multilang.reactive import ReactiveSession  # noqa: E402
from tinker_multimodal import free_pseudo  # noqa: E402
from tinker_multimodal.free_pseudo_spec_env import (  # noqa: E402
    FreePseudoSpecEnv,
    audit_description_to_pseudo_row,
)
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env  # noqa: E402
from wave22_common import (  # noqa: E402
    LEDGER_CACHE,
    OUT_DIR,
    WORK_ROOT,
    _extract_row_fields,
    check_text_max_repeated_line,
    load_all_prior_waves_ledger,
    load_wave22_heldout_ledger,
    norm_repo,
)

EXPECTED_FILES: tuple[str, ...] = (
    "wave22a_psb_pseudo_rl.jsonl",
    "wave22a_psb_single_rl.jsonl",
    "wave22a_psb_bridge_rl.jsonl",
    "wave22a_psb_teacher_ll.jsonl",
    "wave22b_bold_inline_heal_rl.jsonl",
    "wave22b_bold_inline_heal_ll.jsonl",
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _prompt_hash(row: dict[str, Any]) -> str:
    txt = str(row.get("prompt") or "").strip()
    if not txt and isinstance(row.get("task"), dict):
        txt = str(row["task"].get("prompt") or "").strip()
    if not txt and isinstance(row.get("messages"), list):
        user_msgs = [str(m.get("content") or "") for m in row["messages"] if isinstance(m, dict) and m.get("role") == "user"]
        txt = "\n".join(user_msgs).strip()
    if not txt:
        txt = str(row.get("id") or "")
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def audit_wave22() -> dict[str, Any]:
    if WORK_ROOT.exists():
        shutil.rmtree(WORK_ROOT, ignore_errors=True)

    loaded: dict[str, list[dict[str, Any]]] = {}
    for fname in EXPECTED_FILES:
        p = OUT_DIR / fname
        if not p.is_file():
            raise RuntimeError(f"Missing expected Wave 22 output file: {p}")
        loaded[fname] = _load_jsonl(p)

    # Collect Wave 22 global fingerprint sets
    w22_bucket: dict[str, set[str]] = {
        "ids": set(),
        "repos": set(),
        "commits": set(),
        "theorems": set(),
        "lean_stmts": set(),
        "packages": set(),
    }
    w22_hashes: set[str] = set()
    for fname, rows in loaded.items():
        for r in rows:
            assert r.get("split") == "train", f"{fname}: non-train split in {r.get('id')}"
            _extract_row_fields(r, w22_bucket)
            w22_hashes.add(_prompt_hash(r))

    # 1. Exhaustive per-benchmark held-out contamination check (ALL held-out suites in runs/)
    by_bench = load_wave22_heldout_ledger()
    bench_overlaps: dict[str, dict[str, int]] = {}
    total_heldout_collisions = 0
    for brel, bset in by_bench.items():
        ov = {ax: len(w22_bucket[ax] & bset[ax]) for ax in w22_bucket}
        # Also verify zero prompt-hash overlap against held-out benchmark file
        bp = REPO_ROOT / brel
        b_hashes: set[str] = set()
        if bp.is_file():
            for ln in bp.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    b_hashes.add(_prompt_hash(json.loads(ln)))
                except Exception:
                    continue
        ov["prompt_hashes"] = len(w22_hashes & b_hashes)
        bench_overlaps[brel] = ov
        tot = sum(ov.values())
        if tot > 0:
            total_heldout_collisions += tot
            details = {ax: sorted(w22_bucket[ax] & bset[ax])[:5] for ax in w22_bucket if w22_bucket[ax] & bset[ax]}
            raise RuntimeError(f"HELD-OUT CONTAMINATION vs {brel}: {ov} -> {details}")

    # 2. Exhaustive prior training wave freshness check (Waves 1–21 + curriculum-v17)
    prior = load_all_prior_waves_ledger(use_cache=False)
    prior_ov = {ax: len(w22_bucket[ax] & prior[ax]) for ax in ("ids", "repos", "packages")}
    if any(prior_ov.values()):
        details = {ax: sorted(w22_bucket[ax] & prior[ax])[:5] for ax in prior_ov if prior_ov[ax]}
        raise RuntimeError(f"PRIOR WAVE (1-21) OVERLAP: {prior_ov} -> {details}")

    # 3. Pillar 22A verification (`wave22a_psb_pseudo_rl.jsonl` + companions)
    w22a_rl = loaded["wave22a_psb_pseudo_rl.jsonl"]
    w22a_s = loaded["wave22a_psb_single_rl.jsonl"]
    w22a_b = loaded["wave22a_psb_bridge_rl.jsonl"]
    w22a_ll = loaded["wave22a_psb_teacher_ll.jsonl"]
    assert len(w22a_rl) >= 40, f"Expected >= 40 rows in wave22a_psb_pseudo_rl.jsonl, got {len(w22a_rl)}"

    w22a_repos = {norm_repo(r["repo_url"]) for r in w22a_rl}
    w22a_views = Counter(r.get("view") for r in w22a_rl)
    w22a_langs = Counter(r.get("source_language") for r in w22a_rl)

    # Check stage17b_unified_rl.py compatibility for EVERY 22A vloop row
    for r in w22a_rl:
        assert classify_interactive_env(r) == "large_repo_loop", f"22A env mismatch: {r['id']}"
        mode = r.get("frontier_s2_mode") or r.get("verifier", {}).get("frontier_s2_mode")
        assert mode in ("codebase_to_free_pseudo", "description_to_pseudo_to_exec"), f"22A bad mode: {r['id']}"
        # Must NEVER trigger stage17b_unified_rl.py's `free_rows` encoder_sources error!
        triggers_free_rows = (
            r.get("verifier", {}).get("target_contract", {}).get("language") == free_pseudo.LANGUAGE
            and mode != "description_to_pseudo_to_exec"
        )
        assert not triggers_free_rows, f"22A row triggers encoder_sources error: {r['id']}"
        fpc = r["verifier"]["free_pseudo_contract"]
        assert float(fpc["max_compression_ratio"]) <= 0.75
        assert int(fpc["min_procedures"]) >= 2
        assert int(fpc["min_behavior_clauses"]) >= 6
        if r.get("view") == "17A":
            se = str(r.get("source_entry") or "").lower()
            assert not any(bad in se for bad in ("license", "copying", ".github", ".editorconfig", ".travis", "readme")), (
                f"22A 17A bad source_entry={r.get('source_entry')} in {r['id']}"
            )
        if r.get("view") == "17D":
            leak = audit_description_to_pseudo_row(r)
            assert leak["passed"], f"22A 17D source leak in {r['id']}: {leak}"
        with tempfile.TemporaryDirectory(prefix="w22a_aud_") as td:
            env = create_interactive_env(r, artifact_dir=Path(td), max_turns=8, obs_role="tool")
            assert isinstance(env, FreePseudoSpecEnv), f"22A wrong env class: {type(env)}"
            with env:
                assert env.messages and env.messages[-1].get("content")

    for r in w22a_s:
        gold = str(r["messages"][-1]["content"])
        assert dispatch_unified_verifier(r, gold).get("passed") is True, f"22A single GOLD fail: {r['id']}"
        assert dispatch_unified_verifier(r, '{"results":[{"__wrong__":true}]}').get("passed") is False

    for r in w22a_b:
        sess = ReactiveSession(r["task"])
        try:
            assert sess.messages
        finally:
            sess.close()

    # 4. Pillar 22B verification (`wave22b_bold_inline_heal_rl.jsonl` + `ll`)
    w22b_rl = loaded["wave22b_bold_inline_heal_rl.jsonl"]
    w22b_ll = loaded["wave22b_bold_inline_heal_ll.jsonl"]
    assert len(w22b_rl) >= 40, f"Expected >= 40 rows in wave22b_bold_inline_heal_rl.jsonl, got {len(w22b_rl)}"
    assert len(w22b_ll) == len(w22b_rl)

    w22b_repos = {norm_repo(r["repo_slug"]) for r in w22b_rl}
    w22b_fams = Counter(r.get("bug_family") for r in w22b_rl)
    w22b_modes = Counter(r["verifier"]["kind"] for r in w22b_rl)
    w22b_langs = Counter(r.get("language") for r in w22b_rl)

    assert len(w22b_repos) == len(w22b_rl), "Duplicate repos in Wave 22B!"
    assert len(w22a_repos & w22b_repos) == 0, f"Wave 22A/22B repo overlap: {w22a_repos & w22b_repos}"
    assert w22b_fams.get("unhinted_adversarial_no_overheal", 0) == 0, "Family E forbidden!"

    for r in w22b_rl:
        assert classify_interactive_env(r) == "large_repo_loop"
        assert r.get("classical_native_pass") is False
        tar_p = REPO_ROOT / r["verifier"]["workspace_tar_gz"]
        assert tar_p.is_file(), f"Missing workspace tar: {tar_p}"
        assert not check_prompt_neutrality(r["prompt"]), f"Prompt leak in {r['id']}"
        for m in r["messages"]:
            assert "repo.edit" not in str(m.get("content") or ""), f"repo.edit found in 22B prompt: {r['id']}"

        # Live oracle smoke test in LargeRepoExecLoopEnv on EVERY SINGLE 22B row!
        with create_interactive_env(r, max_turns=6, obs_role="tool") as env:
            assert isinstance(env, LargeRepoExecLoopEnv)
            assert "repo.edit" not in str(env.messages[-1]["content"]), f"env injected repo.edit in {r['id']}"
            v = r["verifier"]
            if v["kind"] == "large_repo_direct_exec":
                gold_s = json.dumps(v["expected_direct_output"], separators=(",", ":"), sort_keys=True)
                res_ok = env.step(f"```json\n{gold_s}\n```")
                assert res_ok.done and res_ok.passed, f"22B direct_exec GOLD failed: {r['id']} -> {res_ok}"
                env.reset()
                neg_s = json.dumps(v["neg_direct_output"], separators=(",", ":"), sort_keys=True)
                res_bad = env.step(f"```json\n{neg_s}\n```")
                assert res_bad.done and not res_bad.passed, f"22B direct_exec NEG passed: {r['id']}"
            else:
                gold_s = json.dumps({"edits": v["gold_edits"], "output": v["expected_direct_output"]}, sort_keys=True)
                res_ok = env.step(f"```json\n{gold_s}\n```")
                assert res_ok.done and res_ok.passed, f"22B inline bugfix GOLD failed: {r['id']} -> {res_ok}"
                env.reset()
                empty_s = json.dumps({"edits": [], "output": v["expected_direct_output"]}, sort_keys=True)
                res_empty = env.step(f"```json\n{empty_s}\n```")
                assert res_empty.done and not res_empty.passed, f"22B empty patch passed: {r['id']}"

    # 5. Teacher LL integrity (ZERO repo.edit in 22B, top1 <= 1 across all LL rows)
    for r in w22b_ll:
        for m in r["messages"]:
            assert "repo.edit" not in json.dumps(m), f"22B LL contains repo.edit: {r['id']}"

    for fname in ("wave22a_psb_teacher_ll.jsonl", "wave22b_bold_inline_heal_ll.jsonl"):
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
        "wave": "stage20-wave22-psb-and-bold-inline",
        "output_dir": str(OUT_DIR),
        "disk_mib": disk_mib,
        "file_counts": counts,
        "summary": {
            "wave22a_psb_pseudo_rl_rows": len(w22a_rl),
            "wave22a_by_view": dict(sorted(w22a_views.items())),
            "wave22a_by_language": dict(sorted(w22a_langs.items())),
            "wave22a_unique_repos": len(w22a_repos),
            "wave22a_psb_single_rl_rows": len(w22a_s),
            "wave22a_psb_bridge_rl_rows": len(w22a_b),
            "wave22a_psb_teacher_ll_rows": len(w22a_ll),
            "wave22b_bold_inline_heal_rl_rows": len(w22b_rl),
            "wave22b_bold_inline_heal_ll_rows": len(w22b_ll),
            "wave22b_unique_repos": len(w22b_repos),
            "wave22b_by_family": dict(sorted(w22b_fams.items())),
            "wave22b_by_verifier": dict(sorted(w22b_modes.items())),
            "wave22b_by_language": dict(sorted(w22b_langs.items())),
            "wave22b_family_e_count": 0,
            "wave22b_repo_edit_count": 0,
            "total_unique_oss_repos": len(w22a_repos) + len(w22b_repos),
            "total_heldout_benchmarks_checked": len(bench_overlaps),
            "total_heldout_collisions": total_heldout_collisions,
            "prior_waves_1_to_21_overlap": prior_ov,
        },
        "heldout_overlaps_by_benchmark": bench_overlaps,
    }
    (OUT_DIR / "audit_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "wave": "stage20-wave22-psb-and-bold-inline",
        "split": "train",
        "files": counts,
        "wave22a_repos": sorted(w22a_repos),
        "wave22b_repos": sorted(w22b_repos),
        "disk_mib": disk_mib,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), flush=True)
    return report


if __name__ == "__main__":
    audit_wave22()
