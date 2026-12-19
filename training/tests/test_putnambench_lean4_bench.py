"""Unit tests for staged PutnamBench-Lean4 stretch benchmark & offline evaluator."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "runs" / "putnambench-lean4-bench"
BENCH_FILE = BENCH_DIR / "putnambench_lean4_bench.jsonl"
MANIFEST_FILE = BENCH_DIR / "manifest.json"
EVAL_SCRIPT = REPO_ROOT / "scripts" / "eval_putnambench_lean4.py"


def _load_eval_module() -> Any:
    spec = importlib.util.spec_from_file_location("_eval_putnambench_test", EVAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_putnambench_manifest_and_schema() -> None:
    assert MANIFEST_FILE.is_file(), "Missing runs/putnambench-lean4-bench/manifest.json"
    assert BENCH_FILE.is_file(), "Missing runs/putnambench-lean4-bench/putnambench_lean4_bench.jsonl"
    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    assert manifest["benchmark"] == "putnambench-lean4"
    assert manifest["repo_slug"] == "trishullab/PutnamBench"
    assert len(manifest["commit_sha"]) == 40
    assert 40 <= manifest["total_theorems"] <= 60
    assert manifest["statement_elaboration_verified"] is True
    assert manifest["anticheat_rejections_verified"] == 4 * manifest["total_theorems"]
    assert manifest["zero_contamination_audit"]["passed"] is True
    assert manifest["zero_contamination_audit"]["overlaps"] == []

    rows = [json.loads(ln) for ln in BENCH_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == manifest["total_theorems"]
    seen_ids: set[str] = set()
    for row in rows:
        rid = row["id"]
        assert rid.startswith("putnambench_putnam_")
        assert rid not in seen_ids
        seen_ids.add(rid)
        assert row["split"] == "test"
        assert row["language"] == "lean"
        assert "PutnamStdPrelude.lean" in row["task"]["files"]
        assert row["task"]["targetFile"] in row["task"]["files"]
        assert row["task"]["contractCheck"]["verbatimContractHeader"]


def test_putnambench_zero_contamination_and_sample_dry_run() -> None:
    mod = _load_eval_module()
    rows = mod.load_bench_rows(BENCH_FILE)
    assert len(rows) >= 40
    leak = mod.audit_zero_contamination(rows)
    assert leak["passed"] is True
    assert leak["overlaps"] == []
    assert leak["minif2f_rows_scanned"] > 0
    assert leak["wave19_rows_scanned"] > 0

    # Fast sample dry-run (3 theorems) verifying prelude compilation, elaboration, 4x anti-cheat & FormalLoopEnv
    rep = mod.dry_run_verify_bench(rows[:3])
    assert rep["passed"] is True
    assert rep["statement_elaboration_ok"] == 3
    assert rep["anticheat_rejections_verified"] == 12
