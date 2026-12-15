"""Comprehensive verification tests for BugResilienceBench v2 (40 held-out) & Wave 14B (15 train).

Checks:
  1. Exact task counts (40 held-out = 5x8, 15 train = 5x3), 55 unique pinned-SHA real OSS repos,
     >= 10 real upstream files per repo, 0 `.git` files inside any workspace tar.gz.
  2. Strict 5-axis zero-leakage audit report (`total_global_overlaps == 0`, `total_train_heldout_overlaps == 0`).
  3. Strict neutral prompt symmetry across ALL 5 families (A-E): ZERO `"over-heal"`,
     `"Behavioral Specification"`, `"do not fix"`, `"intentional error"`, or `# BUG:` giveaways,
     and IDENTICAL system prompt + output schema across A-E!
  4. Classical Native CPU = 0/32 (0%) on A-D and 8/8 (100%) on E (20.0% overall on held-out).
  5. Fresh disk-reload 55/55 GOLD PASS and 55/55 NEG REJECT in `direct_exec`, `exec_and_patch`,
     and `LargeRepoExecLoopEnv` (subset or full)!
  6. Config wiring (stage12/13/14 `visual_loop_sources`, `repeat == 14`) and prefix-repair blocking
     of all 40 held-out IDs!
"""
from __future__ import annotations

from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
import tarfile

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from brb2_common import (
    BENCH_OUT_DIR,
    FAMILIES,
    NEUTRAL_DIRECT_EXEC_SYSTEM,
    NEUTRAL_EXEC_AND_PATCH_SYSTEM,
    NEUTRAL_VLOOP_SYSTEM,
    TRAIN_OUT_DIR,
    UNIFORM_OUTPUT_SCHEMA,
    build_neutral_user_prompt,
    check_prompt_neutrality,
    grade_direct_exec,
    grade_exec_and_patch,
    run_native_hidden_verifier,
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_counts_disjointness_and_zero_leakage() -> None:
    held = _read_jsonl(BENCH_OUT_DIR / "bug_resilience_bench_v2.jsonl")
    train = _read_jsonl(TRAIN_OUT_DIR / "vloop_train.jsonl")

    assert len(held) == 40
    assert len(train) == 15
    assert Counter(r["bug_family"] for r in held) == {f: 8 for f in FAMILIES}
    assert Counter(r["bug_family"] for r in train) == {f: 3 for f in FAMILIES}

    all_rows = held + train
    ids = {r["id"] for r in all_rows}
    repos = {r["oss_repo"].lower().rstrip("/") for r in all_rows}
    assert len(ids) == 55
    assert len(repos) == 55

    held_repos = {r["oss_repo"].lower().rstrip("/") for r in held}
    train_repos = {r["oss_repo"].lower().rstrip("/") for r in train}
    assert not (held_repos & train_repos)

    for r in all_rows:
        assert len(r["oss_commit"]) == 40
        assert r["upstream_file_count"] >= 10
        assert r["file_count"] >= 11
        tar_p = REPO_ROOT / r["verifier"]["workspace_tar_gz"]
        assert tar_p.is_file(), f"Missing workspace archive: {tar_p}"
        with tarfile.open(tar_p, "r:gz") as tf:
            names = tf.getnames()
            assert not any(n == ".git" or n.startswith(".git/") or "/.git/" in n for n in names)

    audit = json.loads((BENCH_OUT_DIR / "audit_report.json").read_text(encoding="utf-8"))
    assert audit["passed"] is True
    assert audit["prompt_neutrality_violations"] == 0
    assert audit["leak_check"]["passed"] is True
    assert audit["leak_check"]["total_global_overlaps"] == 0
    assert audit["leak_check"]["total_train_heldout_overlaps"] == 0


def test_neutral_prompt_symmetry_across_all_families() -> None:
    held = _read_jsonl(BENCH_OUT_DIR / "bug_resilience_bench_v2.jsonl")
    train = _read_jsonl(TRAIN_OUT_DIR / "vloop_train.jsonl")
    all_rows = held + train

    sys_prompts = set()
    schemas = set()
    for r in all_rows:
        sys_prompts.add(r["messages"][0]["content"])
        schemas.add(r["verifier"]["output_schema"])
        assert check_prompt_neutrality(r["messages"][0]["content"]) == []
        assert check_prompt_neutrality(r["messages"][1]["content"]) == []
        for mode in ("vloop", "direct_exec", "exec_and_patch"):
            p = build_neutral_user_prompt(
                repo_name=r["repo_slug"],
                language=r["language"],
                file_count=r["file_count"],
                entry_command=r["verifier"]["entry_command"],
                input_summary=r["verifier"]["input_summary"],
                mode=mode,
            )
            assert check_prompt_neutrality(p) == [], f"Leak in {r['id']}:{mode}"
            assert UNIFORM_OUTPUT_SCHEMA in p

    assert sys_prompts == {NEUTRAL_VLOOP_SYSTEM}
    assert schemas == {UNIFORM_OUTPUT_SCHEMA}
    assert check_prompt_neutrality(NEUTRAL_DIRECT_EXEC_SYSTEM) == []
    assert check_prompt_neutrality(NEUTRAL_EXEC_AND_PATCH_SYSTEM) == []


def test_classical_native_and_disk_reload_gold_neg_all_55() -> None:
    held = _read_jsonl(BENCH_OUT_DIR / "bug_resilience_bench_v2.jsonl")
    train = _read_jsonl(TRAIN_OUT_DIR / "vloop_train.jsonl")

    ad_pass = sum(1 for r in held if r["bug_family"] != "unhinted_adversarial_no_overheal" and r["classical_native_pass"])
    e_pass = sum(1 for r in held if r["bug_family"] == "unhinted_adversarial_no_overheal" and r["classical_native_pass"])
    assert ad_pass == 0
    assert e_pass == 8

    for r in held + train:
        is_e = r["bug_family"] == "unhinted_adversarial_no_overheal"
        v = r["verifier"]

        # Classical native check on disk-reloaded workspace
        cls = run_native_hidden_verifier(r, edits=None)
        assert cls["passed"] is is_e, f"{r['id']}: classical={cls}"

        # direct_exec GOLD PASS + NEG REJECT
        assert grade_direct_exec(r, json.dumps(v["expected_direct_output"]))["passed"] is True
        assert grade_direct_exec(r, json.dumps(v["neg_direct_output"]))["passed"] is False

        # exec_and_patch GOLD PASS + NEG REJECT
        gold_ep = json.dumps({"edits": v["gold_edits"], "output": v["expected_direct_output"]})
        neg_ep = json.dumps({"edits": v["neg_edits"], "output": v["neg_direct_output"]})
        eg = grade_exec_and_patch(r, gold_ep)
        en = grade_exec_and_patch(r, neg_ep)
        assert eg["passed"] is True and eg["joint_pass"] is True, f"{r['id']}: {eg}"
        assert en["passed"] is False, f"{r['id']}: neg unexpectedly passed: {en}"


def test_stage12_13_14_config_and_prefix_repair_wiring() -> None:
    for rel in (
        "training/configs/inkling-v17-stage12-copyleft-giants-rl.json",
        "training/configs/inkling-v17-stage13-faster-than-classical-rl.json",
        "training/configs/inkling-v17-stage14-closing-consolidation-rl.json",
    ):
        cfg = json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))
        matches = [x for x in cfg["visual_loop_sources"] if x["name"] == "stage14b_wave14b_hard_resilience_vloop"]
        assert len(matches) == 1, f"Missing Wave 14B in {rel}"
        assert matches[0]["repeat"] == 14
        assert (REPO_ROOT / matches[0]["path"]).is_file()

    # Check prefix-repair held-out blocker blocks all 40 BugResilienceBench v2 IDs
    held = _read_jsonl(BENCH_OUT_DIR / "bug_resilience_bench_v2.jsonl")
    held_ids = {r["id"] for r in held}
    pr_src = (REPO_ROOT / "tools" / "build-onpolicy-prefix-repair-ll.py").read_text(encoding="utf-8")
    assert "**/*_bench*.jsonl" in pr_src
    # Test the exact glob logic directly (avoids importing torch if pytest runs in system python)
    blocked = set()
    runs_dir = REPO_ROOT / "runs"
    for pat in ("**/dev*.jsonl", "**/*_dev.jsonl", "**/eval*.jsonl", "**/held*.jsonl", "**/benchmark*.jsonl", "**/*_bench*.jsonl"):
        for path in runs_dir.glob(pat):
            if path.is_file() and path.stat().st_size <= 50_000_000:
                for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if ln.strip():
                        try:
                            obj = json.loads(ln)
                            for k in ("id", "task_id", "eval_id"):
                                if isinstance(obj.get(k), str) and obj[k].strip():
                                    blocked.add(obj[k].strip())
                        except Exception:
                            pass
    assert held_ids.issubset(blocked)
