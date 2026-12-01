"""Unit and integration tests for AlienLangBench v1 (`tools/build-alien-lang-bench.py` + `tools/eval-alien-lang-bench.py`)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_PATH = REPO_ROOT / "runs" / "alien-lang-bench-v1" / "benchmark.jsonl"
AUDIT_PATH = REPO_ROOT / "runs" / "alien-lang-bench-v1" / "audit.json"


def _load_module(mod_name: str, rel_path: str) -> Any:
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def builder_mod() -> Any:
    return _load_module("build_alien_lang_bench", "tools/build-alien-lang-bench.py")


@pytest.fixture(scope="module")
def eval_mod() -> Any:
    return _load_module("eval_alien_lang_bench", "tools/eval-alien-lang-bench.py")


@pytest.fixture(scope="module")
def bench_rows() -> list[dict[str, Any]]:
    assert BENCH_PATH.is_file(), f"Missing {BENCH_PATH}"
    return [json.loads(ln) for ln in BENCH_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]


# -----------------------------------------------------------------------------
# 1. Benchmark & Audit Integrity
# -----------------------------------------------------------------------------


def test_benchmark_counts_and_audit(bench_rows: list[dict[str, Any]]) -> None:
    assert len(bench_rows) == 86
    ids = [r["id"] for r in bench_rows]
    assert len(set(ids)) == 86

    by_pillar: dict[str, int] = {}
    by_lang: dict[str, int] = {}
    by_mode: dict[str, int] = {}
    for r in bench_rows:
        by_pillar[r["pillar"]] = by_pillar.get(r["pillar"], 0) + 1
        by_lang[r["language"]] = by_lang.get(r["language"], 0) + 1
        by_mode[r["task_mode"]] = by_mode.get(r["task_mode"], 0) + 1

    assert by_pillar == {"esoteric_oss": 50, "novel_spec": 36}
    assert by_mode == {"execute": 43, "repair_or_synth": 43}
    assert by_lang == {
        "uxntal": 10,
        "uiua": 10,
        "icon": 10,
        "rexx": 10,
        "snobol4": 10,
        "stackflux": 12,
        "termrule": 12,
        "gridflow": 12,
    }

    assert AUDIT_PATH.is_file()
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    assert audit["passed"] is True
    assert audit["verificationAndNegativeChecks"]["goldPassed"] == 86
    assert audit["verificationAndNegativeChecks"]["allNegativesRejected"] == 86
    assert audit["repoOverlapAudit"]["clean"] is True
    assert audit["repoOverlapAudit"]["allRunsRepoOverlap"] == []
    assert audit["tmlV0DryRun"]["passed"] is True
    assert audit["tmlV0DryRun"]["benchmark"]["ok"] == 86


# -----------------------------------------------------------------------------
# 2. Strict Semantic JSON, Exact Int/Bool Equality, NaN/Infinity Rejection
# -----------------------------------------------------------------------------


def test_strict_semantic_json_and_nan_rejection(builder_mod: Any, bench_rows: list[dict[str, Any]]) -> None:
    eq = builder_mod.strict_semantic_json_equal
    assert eq({"a": 1, "b": True}, {"a": 1, "b": True}) is True
    assert eq({"a": 1}, {"a": True}) is False
    assert eq({"a": 0}, {"a": False}) is False
    assert eq({"a": 1}, {"a": 1.0}) is False
    assert eq({"a": float("nan")}, {"a": float("nan")}) is False
    assert eq({"a": float("inf")}, {"a": float("inf")}) is False

    ok, _, _ = builder_mod.extract_strict_json('```json\n{"x": NaN}\n```')
    assert ok is False
    ok, _, _ = builder_mod.extract_strict_json('```json\n{"x": Infinity}\n```')
    assert ok is False
    ok, _, _ = builder_mod.extract_strict_json('```json\n{"x": -Infinity}\n```')
    assert ok is False

    exec_row = next(r for r in bench_rows if r["task_mode"] == "execute")
    assert builder_mod.verify_alien_lang_prediction(exec_row)["passed"] is True
    assert builder_mod.verify_alien_lang_prediction(exec_row, '```json\n{"exit_code": NaN}\n```')["passed"] is False
    assert builder_mod.verify_alien_lang_prediction(exec_row, '```json\n{"exit_code": false, "stdout": ""}\n```')["passed"] is False


# -----------------------------------------------------------------------------
# 3. Pillar B Reference Interpreters (StackFlux, TermRule, GridFlow)
# -----------------------------------------------------------------------------


def test_stackflux_interpreter_effects(builder_mod: Any) -> None:
    prog = "\n".join([
        "READ", "RPUT", "ROT_R", "READ", "RPUT",
        "KPUT tmp", "KDEL tmp",
        "RGET", "FAPPEND log",
        "ROT_R", "ROT_R", "ROT_R", "RGET", "FAPPEND log",
        "FLEN log", "EMIT",
        "HALT",
    ])
    res = builder_mod.run_stackflux(prog, stdin=[10, 20], main_init=[99])
    assert res["stdout"] == [2]
    assert res["files"] == {"log": [20, 10]}
    assert res["ledger"] == {}
    assert res["ring"] == [10, 0, 0, 20]

    with pytest.raises(builder_mod.StackFluxError):
        builder_mod.run_stackflux("loop:\n  JMP loop\nHALT", max_steps=50)


def test_termrule_leftmost_outermost_and_effects(builder_mod: Any) -> None:
    rules = "\n".join([
        "bump: Bump($k) when is_atom($k) => Num($(get(c) + 1)) | set(c, get(c) + 1); log($k)",
        "add: Add($a, $b) when is_int($a) and is_int($b) => $($a + $b)",
    ])
    res = builder_mod.run_termrule(rules, "Pair(Bump(first), Bump(second))", store_init={"c": 0})
    assert res["normal_form"] == "Pair(Num(1), Num(2))"
    assert res["log"] == ["first", "second"]
    assert res["store"] == {"c": 2}
    assert res["steps"] == 2

    with pytest.raises(builder_mod.TermRuleError):
        builder_mod.run_termrule("inf: A() => A()", "A()", max_steps=20)


def test_gridflow_mirrors_portals_tape_and_bounds(builder_mod: Any) -> None:
    grid = "\n".join([
        ",[),[,A....",
        "...........",
        "A](]+:#!@..",
    ])
    res = builder_mod.run_gridflow(grid, stdin=[3, 4])
    assert res["tape"] == {"0": 3, "1": 4}
    assert res["stdout"] == [7]
    assert res["audit"] == [7]

    with pytest.raises(builder_mod.GridFlowError):
        builder_mod.run_gridflow("12+", stdin=[])  # walks off right edge (out_of_bounds)
    with pytest.raises(builder_mod.GridFlowError):
        builder_mod.run_gridflow("A@", stdin=[])  # unpaired portal


# -----------------------------------------------------------------------------
# 4. All 8 Languages Live Gold Pass & Negative / Buggy Rejection
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lang",
    ["uxntal", "uiua", "icon", "rexx", "snobol4", "stackflux", "termrule", "gridflow"],
)
def test_all_languages_gold_and_negatives(
    builder_mod: Any, bench_rows: list[dict[str, Any]], lang: str
) -> None:
    lang_rows = [r for r in bench_rows if r["language"] == lang]
    assert len(lang_rows) in (10, 12)
    saw_buggy = False
    for row in lang_rows:
        gold_res = builder_mod.verify_alien_lang_prediction(row)
        assert gold_res["passed"] is True, f"Gold failed for {row['id']}: {gold_res}"
        assert builder_mod.verify_alien_lang_prediction(row, "")["passed"] is False
        for neg_name, neg_payload in (row["metadata"].get("neg_samples") or {}).items():
            if neg_name == "original_buggy":
                saw_buggy = True
            nres = builder_mod.verify_alien_lang_prediction(row, neg_payload)
            assert nres["passed"] is False, f"Negative {neg_name} unexpectedly passed for {row['id']}"
    assert saw_buggy, f"Expected at least one original_buggy repair task for {lang}"


# -----------------------------------------------------------------------------
# 5. Evaluator Gold Smoke & Protocol-Locked Resume
# -----------------------------------------------------------------------------


def test_eval_gold_smoke_and_protocol_locked_resume(eval_mod: Any, tmp_path: Path) -> None:
    out_dir = tmp_path / "smoke_sub"
    summary = eval_mod.evaluate_alien_lang_bench(
        model=eval_mod.DEFAULT_MODEL,
        benchmark_path=BENCH_PATH,
        output_dir=out_dir,
        label="pytest-smoke",
        languages=["uxntal", "stackflux"],
        gold_smoke=True,
    )
    assert summary["overall"]["count"] == 22
    assert summary["overall"]["passed"] == 22
    assert summary["overall"]["accuracy"] == 1.0
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "results.jsonl").is_file()
    assert (out_dir / "scoreboard.md").is_file()
    assert (out_dir / "run_config.json").is_file()

    # Exact protocol match resumes cleanly from cache
    summary2 = eval_mod.evaluate_alien_lang_bench(
        model=eval_mod.DEFAULT_MODEL,
        benchmark_path=BENCH_PATH,
        output_dir=out_dir,
        label="pytest-smoke",
        languages=["uxntal", "stackflux"],
        resume=True,
        gold_smoke=True,
    )
    assert summary2["overall"]["passed"] == 22

    # Protocol mismatch on effort MUST fail loudly
    with pytest.raises(ValueError, match="protocol mismatch on effort"):
        eval_mod.evaluate_alien_lang_bench(
            model=eval_mod.DEFAULT_MODEL,
            benchmark_path=BENCH_PATH,
            output_dir=out_dir,
            effort=0.9,
            languages=["uxntal", "stackflux"],
            resume=True,
            gold_smoke=True,
        )

    # Protocol mismatch on languages MUST fail loudly
    with pytest.raises(ValueError, match="protocol mismatch on languages"):
        eval_mod.evaluate_alien_lang_bench(
            model=eval_mod.DEFAULT_MODEL,
            benchmark_path=BENCH_PATH,
            output_dir=out_dir,
            languages=["uiua"],
            resume=True,
            gold_smoke=True,
        )

    # Missing run_config.json MUST fail loudly
    (out_dir / "run_config.json").unlink()
    with pytest.raises(ValueError, match="missing run_config.json"):
        eval_mod.evaluate_alien_lang_bench(
            model=eval_mod.DEFAULT_MODEL,
            benchmark_path=BENCH_PATH,
            output_dir=out_dir,
            languages=["uxntal", "stackflux"],
            resume=True,
            gold_smoke=True,
        )
