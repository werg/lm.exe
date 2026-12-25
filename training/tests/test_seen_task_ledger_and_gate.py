"""Unit tests for Anti-Overfitting Safeguard #3:
  1. `training/tinker_js/seen_task_ledger.py` (bootstrap, update, prompt-hash matching, config audit)
  2. `training/tinker_js/stage17b_unified_rl.py` (strict single-epoch RL exclusion, replay/LL exposure cap, step commit, CLI/JSON parsing)
  3. `tools/eval-external-promotion-gate.py` (9/9 Canary + External 450 + miniF2F + BugResilienceBench v2 + AlienLangBench OOD promotion gate)
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js import seen_task_ledger as stl
from tinker_js.stage17b_unified_rl import (
    Stage17BRLConfig,
    apply_seen_task_ledger_filters,
    commit_step_to_seen_ledger,
    main as rl_main,
)


def _load_promotion_gate_module() -> Any:
    path = REPO_ROOT / "tools" / "eval-external-promotion-gate.py"
    spec = importlib.util.spec_from_file_location("eval_external_promotion_gate_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------------------
# 1. Seen-Task Ledger: bootstrap, prompt hashing, update, and config audit
# ---------------------------------------------------------------------------


def test_ledger_bootstrap_populates_rl_and_ll_exposures_without_group_double_count(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    run1 = runs_dir / "inkling-v17-stage20-test-rl"
    run2 = runs_dir / "inkling-v17-stage21-test-rl"
    run1.mkdir(parents=True)
    run2.mkdir(parents=True)

    # Run 1: task_a rolled out with group_size=4 at step 1 (must count as 1 rl_exposure, NOT 4!)
    # and task_b rolled out at step 1 AND step 2 (must count as 2 rl_exposures).
    traj_run1 = [
        {
            "schema": "lm-exe-rl-trajectory/v1",
            "step": 1,
            "source": "visual_loop",
            "id": f"step0001_vloop_task_a_g{g}",
            "task_id": "task_a",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Solve task A cleanly.\n"},
                {"role": "assistant", "content": f"attempt {g}"},
                {"role": "user", "content": "[Context Handover #1] ignore later user msg"},
            ],
        }
        for g in range(4)
    ] + [
        {
            "schema": "lm-exe-rl-trajectory/v1",
            "step": 1,
            "source": "bridge",
            "id": "step0001_bridge_task_b_g0",
            "task_id": "task_b",
            "messages": [{"role": "user", "content": "Solve task B"}],
        },
        {
            "schema": "lm-exe-rl-trajectory/v1",
            "step": 2,
            "source": "bridge",
            "id": "step0002_bridge_task_b_g0",
            "task_id": "task_b",
            "messages": [{"role": "user", "content": "Solve task B"}],
        },
    ]
    _write_jsonl(run1 / "rollout_trajectories.jsonl", traj_run1)
    # state.json includes task_a (already in traj -> must NOT double count) + ll_only_task (not in traj -> ll_exposures=1)
    (run1 / "state.json").write_text(
        json.dumps({
            "completed_step": 2,
            "completed": True,
            "difficulty_sampler": {
                "task_stats": {
                    "task_a": {"n": 1.0, "ema_pass": 0.5, "ema_var": 1.0},
                    "ll_only_task": {"n": 2.0, "ema_pass": 1.0, "ema_var": 0.0},
                }
            },
        }),
        encoding="utf-8",
    )
    (run1 / "summary.json").write_text(json.dumps({"rl_steps": 2, "sampler_checkpoint": "tinker://run1"}), encoding="utf-8")

    # Run 2: task_a trained again in single_turn (total rl_exposures across runs = 2)
    _write_jsonl(
        run2 / "rollout_trajectories.jsonl",
        [
            {
                "schema": "lm-exe-rl-trajectory/v1",
                "step": 1,
                "source": "single_turn",
                "id": "step0001_single_task_a_g0",
                "task_id": "task_a",
                "messages": [{"role": "user", "content": "Solve task A cleanly.   \r\n"}],
            }
        ],
    )

    ledger, stats = stl.bootstrap_ledger(runs_dir=runs_dir, run_glob="inkling-v17-*", repo_root=tmp_path)
    assert stats["runs_scanned"] == 2
    assert stats["runs_with_exposures"] == 2
    assert ledger["tasks"]["task_a"]["rl_exposures"] == 2
    assert ledger["tasks"]["task_a"]["ll_exposures"] == 0
    assert ledger["tasks"]["task_b"]["rl_exposures"] == 2
    assert ledger["tasks"]["ll_only_task"]["rl_exposures"] == 0
    assert ledger["tasks"]["ll_only_task"]["ll_exposures"] == 1

    # Normalized prompt hash catches renamed task IDs with identical normalized first user prompt
    renamed_row = {"id": "renamed_copy_of_a", "prompt": "Solve task A cleanly."}
    exp = stl.get_row_exposures(renamed_row, ledger)
    assert exp["rl_exposures"] == 2
    assert exp["matched_by"] == "prompt_hash"

    # Both matching (task_id + prompt_hash) uses max, never double-counting to 4
    exact_row = {"id": "task_a", "prompt": "Solve task A cleanly."}
    exp_both = stl.get_row_exposures(exact_row, ledger)
    assert exp_both["rl_exposures"] == 2
    assert exp_both["matched_by"] == "both"

    # Round-trip save & load
    ledger_file = tmp_path / "seen_task_ledger.json"
    stl.save_ledger(ledger, ledger_file)
    reloaded = stl.load_ledger(ledger_file)
    assert reloaded["tasks"]["task_a"]["rl_exposures"] == 2
    assert reloaded["tasks"]["ll_only_task"]["ll_exposures"] == 1


def test_ledger_audit_cli_reports_exact_fresh_vs_seen_and_fail_on_repeat(tmp_path: Path) -> None:
    ledger = stl.empty_ledger()
    stl.record_row_exposures(
        ledger,
        [
            {"id": "v_seen_1", "prompt": "vloop seen prompt"},
            {"id": "b_seen_1", "prompt": "bridge seen prompt"},
        ],
        kind="rl",
        stream="visual_loop",
        run_name="prior_run",
    )
    stl.record_row_exposures(
        ledger,
        [{"id": "rep_1", "prompt": "replay prompt 1"}],
        kind="replay",
        stream="replay",
        run_name="prior_run",
    )
    ledger_path = tmp_path / "ledger.json"
    stl.save_ledger(ledger, ledger_path)

    vloop_f = tmp_path / "vloop.jsonl"
    bridge_f = tmp_path / "bridge.jsonl"
    single_f = tmp_path / "single.jsonl"
    ll_f = tmp_path / "ll.jsonl"
    replay_f = tmp_path / "replay.jsonl"

    _write_jsonl(vloop_f, [
        {"id": "v_seen_1", "prompt": "vloop seen prompt"},
        {"id": "v_fresh_1", "prompt": "vloop fresh prompt"},
    ])
    _write_jsonl(bridge_f, [
        {"id": "b_renamed", "prompt": "bridge seen prompt"},  # caught by prompt_hash!
        {"id": "b_fresh_1", "prompt": "bridge fresh prompt"},
    ])
    _write_jsonl(single_f, [
        {"id": "s_fresh_1", "prompt": "single fresh prompt"},
    ])
    _write_jsonl(ll_f, [
        {"id": "ll_fresh_1", "prompt": "ll fresh prompt"},
    ])
    _write_jsonl(replay_f, [
        {"id": "rep_1", "prompt": "replay prompt 1"},
        {"id": "rep_fresh", "prompt": "replay fresh prompt"},
    ])

    cfg_path = tmp_path / "cand_cfg.json"
    cfg_path.write_text(
        json.dumps({
            "visual_loop_sources": [{"name": "vl_src", "path": str(vloop_f), "repeat": 2}],
            "bridge_sources": [{"name": "br_src", "path": str(bridge_f), "repeat": 1}],
            "single_turn_sources": [{"name": "sg_src", "path": str(single_f), "repeat": 1}],
            "likelihood_rl_sources": [{"name": "ll_src", "path": str(ll_f), "repeat": 1}],
            "replay_sources": [{"name": "rep_src", "path": str(replay_f), "repeat": 1}],
        }),
        encoding="utf-8",
    )

    rep = stl.audit_config(cfg_path, ledger, repo_root=tmp_path, max_rl_exposures=1)
    assert rep["single_epoch_compliant"] is False
    assert rep["rl_combined"]["unique_tasks"] == 5
    assert rep["rl_combined"]["fresh_tasks"] == 3
    assert rep["rl_combined"]["already_seen_tasks"] == 2
    assert rep["rl_combined"]["repeat_violations"] == 2
    assert rep["pools"]["bridge_sources"]["already_seen_tasks"] == 1
    assert rep["pools"]["single_turn_sources"]["fresh_tasks"] == 1
    assert rep["pools"]["replay_sources"]["replay_seen_tasks"] == 1

    # CLI with --fail-on-repeat must exit 1 on repeats
    rc_fail = stl.main([
        "--ledger", str(ledger_path),
        "audit", str(cfg_path),
        "--fail-on-repeat",
        "--max-rl-exposures", "1",
    ])
    assert rc_fail == 1

    # Clean config (only fresh RL sources) must exit 0
    clean_cfg = tmp_path / "clean_cfg.json"
    clean_cfg.write_text(
        json.dumps({
            "visual_loop_sources": [],
            "bridge_sources": [],
            "single_turn_sources": [{"name": "sg_src", "path": str(single_f), "repeat": 1}],
            "likelihood_rl_sources": [{"name": "ll_src", "path": str(ll_f), "repeat": 1}],
            "replay_sources": [{"name": "rep_src", "path": str(replay_f), "repeat": 1}],
        }),
        encoding="utf-8",
    )
    rc_ok = stl.main([
        "--ledger", str(ledger_path),
        "audit", str(clean_cfg),
        "--fail-on-repeat",
        "--max-rl-exposures", "1",
    ])
    assert rc_ok == 0


# ---------------------------------------------------------------------------
# 2. Stage 17B RL Integration: single-epoch exclusion, replay cap, step commit
# ---------------------------------------------------------------------------


def test_stage17b_strict_single_epoch_and_replay_exposure_cap(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ledger = stl.empty_ledger()
    stl.record_row_exposures(
        ledger,
        [
            {"id": "b1", "prompt": "bridge task 1"},
            {"id": "s1", "prompt": "single task 1"},
            {"id": "v1", "prompt": "vloop task 1"},
        ],
        kind="rl",
        stream="prior",
        run_name="stage23f",
    )
    # Replay row `rep_hot` trained twice already (1 replay + 1 ll = 2 combined exposures)
    stl.record_row_exposures(ledger, [{"id": "rep_hot", "prompt": "wave30b hot"}], kind="replay", run_name="s1")
    stl.record_row_exposures(ledger, [{"id": "rep_hot", "prompt": "wave30b hot"}], kind="ll", run_name="s2")
    # Replay row `rep_warm` trained once already (1 exposure < cap of 2)
    stl.record_row_exposures(ledger, [{"id": "rep_warm", "prompt": "wave30b warm"}], kind="replay", run_name="s1")

    bridge_pool = [{"id": "b1", "prompt": "bridge task 1"}, {"id": "b2", "prompt": "bridge task 2"}]
    single_pool = [{"id": "s1", "prompt": "single task 1"}, {"id": "s2", "prompt": "single task 2"}]
    vloop_pool = [
        {"id": "v1_alias", "prompt": "vloop task 1"},  # caught by prompt_hash!
        {"id": "v2", "prompt": "vloop task 2"},
    ]
    ll_pool = [{"id": "rep_hot", "prompt": "wave30b hot"}, {"id": "ll_fresh", "prompt": "ll fresh"}]
    replay_pool = [
        {"id": "rep_hot", "prompt": "wave30b hot"},
        {"id": "rep_warm", "prompt": "wave30b warm"},
        {"id": "rep_fresh", "prompt": "replay fresh"},
    ]

    fb, fs, fv, fll, frep, stats = apply_seen_task_ledger_filters(
        bridge_pool=bridge_pool,
        single_pool=single_pool,
        vloop_pool=vloop_pool,
        likelihood_rl_pool=ll_pool,
        replay_pool=replay_pool,
        ledger=ledger,
        strict_single_epoch_rl=True,
        max_replay_task_exposures=2,
        verbose=True,
    )
    captured_out = capsys.readouterr().out
    assert "[single-epoch] excluded 1/2 previously trained RL tasks from bridge" in captured_out
    assert "[single-epoch] excluded 1/2 previously trained RL tasks from single" in captured_out
    assert "[single-epoch] excluded 1/2 previously trained RL tasks from vloop" in captured_out
    assert "[replay-cap] excluded 1/3 capped tasks (max_exposures=2) from replay" in captured_out

    assert [r["id"] for r in fb] == ["b2"]
    assert [r["id"] for r in fs] == ["s2"]
    assert [r["id"] for r in fv] == ["v2"]
    assert [r["id"] for r in fll] == ["ll_fresh"]
    assert [r["id"] for r in frep] == ["rep_warm", "rep_fresh"]
    assert stats["streams"]["bridge"]["excluded_unique"] == 1
    assert stats["streams"]["replay"]["excluded_unique"] == 1

    # Step commit persists updated exposures and immediately blocks re-sampling on next step!
    ledger_path = tmp_path / "runs" / "seen_task_ledger.json"
    cstats = commit_step_to_seen_ledger(
        ledger,
        ledger_path=ledger_path,
        run_name="stage25-fresh",
        rl_rows_by_stream={"bridge": fb, "single_turn": fs, "visual_loop": fv},
        ll_rows=fll,
        replay_rows=[{"id": "rep_warm", "prompt": "wave30b warm"}],
    )
    assert ledger_path.is_file()
    assert cstats["rl_recorded"] == 3
    assert cstats["ll_recorded"] == 1
    assert cstats["replay_recorded"] == 1

    # Re-loading ledger and re-filtering: b2/s2/v2 are now excluded (rl_exposures=1),
    # and rep_warm just hit 2 exposures so it is now capped out!
    reloaded = stl.load_ledger(ledger_path)
    fb2, fs2, fv2, fll2, frep2, _ = apply_seen_task_ledger_filters(
        bridge_pool=bridge_pool,
        single_pool=single_pool,
        vloop_pool=vloop_pool,
        likelihood_rl_pool=ll_pool,
        replay_pool=replay_pool,
        ledger=reloaded,
        strict_single_epoch_rl=True,
        max_replay_task_exposures=2,
        verbose=False,
    )
    assert fb2 == []
    assert fs2 == []
    assert fv2 == []
    assert [r["id"] for r in fll2] == ["ll_fresh"]  # ll_fresh has 1 < 2
    assert [r["id"] for r in frep2] == ["rep_fresh"]  # rep_warm now has 2 >= 2


def test_stage17b_config_defaults_and_cli_parsing_for_seen_ledger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    c_def = Stage17BRLConfig()
    assert c_def.seen_task_ledger_path is None
    assert c_def.strict_single_epoch_rl is False
    assert c_def.max_replay_task_exposures == 0

    import tinker_js.stage17b_unified_rl as rl_mod

    captured: list[Stage17BRLConfig] = []

    def _fake_run(cfg: Stage17BRLConfig, *, dry_run: bool = False, resume: bool = False) -> dict[str, Any]:
        captured.append(cfg)
        return {"ok": True}

    monkeypatch.setattr(rl_mod, "run_stage17b_unified_rl", _fake_run)

    cfg_path = tmp_path / "cfg_ledger.json"
    cfg_path.write_text(
        json.dumps({
            "output_dir": str(tmp_path / "out"),
            "rl_steps": 1,
            "seen_task_ledger_path": "runs/seen_task_ledger.json",
            "strict_single_epoch_rl": True,
            "max_replay_task_exposures": 3,
        }),
        encoding="utf-8",
    )
    assert rl_main(["--config", str(cfg_path), "--dry-run"]) == 0
    assert captured[-1].seen_task_ledger_path == "runs/seen_task_ledger.json"
    assert captured[-1].strict_single_epoch_rl is True
    assert captured[-1].max_replay_task_exposures == 3

    # CLI overrides take precedence
    assert rl_main([
        "--config", str(cfg_path),
        "--dry-run",
        "--seen-task-ledger-path", str(tmp_path / "custom.json"),
        "--max-replay-task-exposures", "5",
    ]) == 0
    assert captured[-1].seen_task_ledger_path == str(tmp_path / "custom.json")
    assert captured[-1].max_replay_task_exposures == 5


# ---------------------------------------------------------------------------
# 3. External Generalization Promotion Gate (tools/eval-external-promotion-gate.py)
# ---------------------------------------------------------------------------


def _write_synthetic_benchmark_bundle(
    root: Path,
    *,
    label: str,
    checkpoint: str,
    canary_polyglot_passed: int = 10,
    canary_reported_passed: bool = True,
    alien_passed: int = 17,
    ext450_suite_passed: dict[str, int] | None = None,
    minif2f_solved: tuple[int, int, int] = (22, 25, 28),
    bugres_counts: tuple[int, int, int] = (19, 20, 14),
    minif2f_checkpoint: str | None = None,
) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    canary_p = root / "canary_gate.json"
    ext_p = root / "external450_summary.json"
    mf_p = root / "minif2f_summary.json"
    br_p = root / "bugres_summary.json"
    al_p = root / "alien_summary.json"

    canary_p.write_text(
        json.dumps({
            "label": label,
            "model": "thinkingmachines/Inkling-2-Mini:peft:65536:free",
            "checkpoint": checkpoint,
            "phase": "rl",
            "passed": canary_reported_passed,
            "metrics": {
                "polyglot_passed": canary_polyglot_passed,
                "polyglot_total": 16,
                "base_retention_passed": 22,
                "base_retention_total": 24,
                "wave31_passed": 8,
                "wave31_total": 12,
                "alien_oss_passed": alien_passed,
                "alien_oss_total": 50,
                "num_subtracks_beat_zero": 14,
                "num_subtracks_total": 21,
                "stage6_canary_passed": 6,
                "stage6_canary_total": 12,
                "stage7_8a_canary_passed": 5,
                "stage7_8a_canary_total": 12,
                "cot_health": {
                    "total_tasks": 36,
                    "telemetry_tasks": 36,
                    "empty_think_pct": 0.0,
                    "cap_trunc_pct": 0.0556,
                    "loop_rep_pct": 0.0556,
                },
            },
        }),
        encoding="utf-8",
    )

    suites_default = {
        "cruxeval_o": (93, 100),
        "cruxeval_i": (93, 100),
        "lcb_exec": (45, 50),
        "humaneval_plus": (43, 50),
        "mbpp_plus": (41, 50),
        "math500": (49, 50),
        "mmlu_pro": (39, 50),
    }
    overrides = ext450_suite_passed or {}
    suites_obj = {}
    for k, (pa, tot) in suites_default.items():
        p_use = overrides.get(k, pa)
        suites_obj[k] = {"evaluated": tot, "passed": p_use, "accuracy": p_use / tot}
    ext_p.write_text(
        json.dumps({
            "label": label,
            "checkpoint": checkpoint,
            "total_evaluated": sum(tot for _p, tot in suites_default.values()),
            "suites": suites_obj,
        }),
        encoding="utf-8",
    )

    d1, fl, bpk = minif2f_solved
    mf_p.write_text(
        json.dumps({
            "label": label,
            "checkpoint": minif2f_checkpoint or checkpoint,
            "total_theorems": 58,
            "modes": {
                "direct_1shot": {"total": 58, "solved": d1, "pass@1": d1 / 58, "pass@k": d1 / 58},
                "formal_loop": {"total": 58, "solved": fl, "pass@1": fl / 58, "pass@k": fl / 58},
                "blind_pass_k": {"total": 58, "solved": bpk, "pass@1": d1 / 58, "pass@k": bpk / 58},
            },
        }),
        encoding="utf-8",
    )

    de, nat, jnt = bugres_counts
    br_p.write_text(
        json.dumps({
            "label": label,
            "checkpoint": checkpoint,
            "modes": {
                "direct_exec": {"overall": {"count": 40, "passed": de, "pass_rate": 100.0 * de / 40}},
                "exec_and_patch": {
                    "overall": {
                        "count": 40,
                        "passed": nat,
                        "pass_rate": 100.0 * nat / 40,
                        "joint_passed": jnt,
                        "joint_rate": 100.0 * jnt / 40,
                    }
                },
            },
        }),
        encoding="utf-8",
    )

    al_p.write_text(
        json.dumps({
            "label": label,
            "checkpoint": checkpoint,
            "overall": {"count": 50, "passed": alien_passed, "accuracy": alien_passed / 50},
        }),
        encoding="utf-8",
    )

    return {
        "canary": canary_p,
        "external450": ext_p,
        "minif2f": mf_p,
        "bugres": br_p,
        "alien": al_p,
    }


def test_external_promotion_gate_promote_and_all_reject_modes(tmp_path: Path) -> None:
    gate = _load_promotion_gate_module()

    champ_paths = _write_synthetic_benchmark_bundle(
        tmp_path / "champ",
        label="stage23f-champ",
        checkpoint="tinker://cae132d7:train:0/sampler_weights/final-000002",
    )
    champ = gate.load_benchmark_bundle(
        label="stage23f-champ",
        canary_path=champ_paths["canary"],
        external450_path=champ_paths["external450"],
        minif2f_path=champ_paths["minif2f"],
        bugres_path=champ_paths["bugres"],
        alien_path=champ_paths["alien"],
    )

    # Case 1: Genuine improvement across external benchmarks with 0 regressions & 9/9 Canary -> PROMOTE
    good_paths = _write_synthetic_benchmark_bundle(
        tmp_path / "cand_good",
        label="stage25-good",
        checkpoint="tinker://candgood:train:0/sampler_weights/final-000002",
        ext450_suite_passed={"lcb_exec": 47, "mmlu_pro": 41},  # +4/450 = +0.89 pp
        minif2f_solved=(24, 27, 30),  # +3.45 pp across all 3 modes
        bugres_counts=(20, 21, 16),  # +2.5/+2.5/+5.0 pp
        alien_passed=18,  # +2.0 pp
    )
    out_dir = tmp_path / "gate_out"
    rc = gate.main([
        "--candidate-label", "stage25-good",
        "--candidate-canary", str(good_paths["canary"]),
        "--candidate-external450", str(good_paths["external450"]),
        "--candidate-minif2f", str(good_paths["minif2f"]),
        "--candidate-bugres", str(good_paths["bugres"]),
        # Omit --candidate-alien intentionally to verify Canary pillar3 fallback!
        "--champion-canary", str(champ_paths["canary"]),
        "--champion-external450", str(champ_paths["external450"]),
        "--champion-minif2f", str(champ_paths["minif2f"]),
        "--champion-bugres", str(champ_paths["bugres"]),
        "--champion-alien", str(champ_paths["alien"]),
        "--output-dir", str(out_dir),
    ])
    assert rc == 0
    verdict_json = json.loads((out_dir / "promotion_gate.json").read_text(encoding="utf-8"))
    verdict_md = (out_dir / "promotion_gate.md").read_text(encoding="utf-8")
    assert verdict_json["verdict"] == "PROMOTE"
    assert verdict_json["promote"] is True
    assert verdict_json["summary"]["net_external_family_gain_pp"] > 1.5
    assert "External Generalization Promotion Gate: **PROMOTE**" in verdict_md

    # Case 2: Canary-only winner's curse (higher Canary, flat 0.0 pp on ALL external) -> REJECT
    flat_paths = _write_synthetic_benchmark_bundle(
        tmp_path / "cand_flat",
        label="stage25-canary-only",
        checkpoint="tinker://candflat:train:0/sampler_weights/final-000002",
        canary_polyglot_passed=14,  # +25 pp on Canary polyglot, but 0 pp on external!
    )
    flat_bundle = gate.load_benchmark_bundle(
        label="stage25-canary-only",
        canary_path=flat_paths["canary"],
        external450_path=flat_paths["external450"],
        minif2f_path=flat_paths["minif2f"],
        bugres_path=flat_paths["bugres"],
    )
    res_flat = gate.evaluate_external_promotion_gate(flat_bundle, champ)
    assert res_flat["verdict"] == "REJECT"
    assert any("insufficient_net_external_gain" in r for r in res_flat["failure_reasons"])

    # Case 3: Single >2.0 pp regression on External 450 (despite big miniF2F/BugRes gains) -> REJECT
    reg_paths = _write_synthetic_benchmark_bundle(
        tmp_path / "cand_reg",
        label="stage25-reg",
        checkpoint="tinker://candreg:train:0/sampler_weights/final-000002",
        ext450_suite_passed={"cruxeval_o": 80},  # -13/450 = -2.89 pp > 2.0 pp drop!
        minif2f_solved=(28, 30, 32),
        bugres_counts=(25, 25, 20),
        alien_passed=20,
    )
    reg_bundle = gate.load_benchmark_bundle(
        label="stage25-reg",
        canary_path=reg_paths["canary"],
        external450_path=reg_paths["external450"],
        minif2f_path=reg_paths["minif2f"],
        bugres_path=reg_paths["bugres"],
        alien_path=reg_paths["alien"],
    )
    res_reg = gate.evaluate_external_promotion_gate(reg_bundle, champ)
    assert res_reg["verdict"] == "REJECT"
    assert any("external450_overall" in r for r in res_reg["failure_reasons"])

    # Case 4: Spoofed Canary `"passed": true` when polyglot is 6/16 (< 50% threshold) -> REJECT
    bad_canary_paths = _write_synthetic_benchmark_bundle(
        tmp_path / "cand_bad_canary",
        label="stage25-bad-canary",
        checkpoint="tinker://candbadc:train:0/sampler_weights/final-000002",
        canary_polyglot_passed=6,  # 37.5% < 50% hard threshold
        canary_reported_passed=True,  # spoofed!
        minif2f_solved=(28, 30, 32),
        bugres_counts=(24, 24, 18),
    )
    bad_c_bundle = gate.load_benchmark_bundle(
        label="stage25-bad-canary",
        canary_path=bad_canary_paths["canary"],
        external450_path=bad_canary_paths["external450"],
        minif2f_path=bad_canary_paths["minif2f"],
        bugres_path=bad_canary_paths["bugres"],
    )
    res_bad_c = gate.evaluate_external_promotion_gate(bad_c_bundle, champ)
    assert res_bad_c["verdict"] == "REJECT"
    assert res_bad_c["summary"]["canary_passed_9_of_9"] is False

    # Case 5: Missing external benchmark (anti-cherry-picking) -> REJECT
    miss_bundle = gate.load_benchmark_bundle(
        label="stage25-missing",
        canary_path=good_paths["canary"],
        external450_path=good_paths["external450"],
        minif2f_path=tmp_path / "does_not_exist.json",
        bugres_path=good_paths["bugres"],
    )
    res_miss = gate.evaluate_external_promotion_gate(miss_bundle, champ)
    assert res_miss["verdict"] == "REJECT"
    assert any("missing_or_invalid_benchmarks" in r for r in res_miss["failure_reasons"])

    # Case 6: Mixed candidate checkpoints (cherry-picking scores across runs) -> REJECT
    mixed_paths = _write_synthetic_benchmark_bundle(
        tmp_path / "cand_mixed",
        label="stage25-mixed",
        checkpoint="tinker://candA:train:0/sampler_weights/final-000002",
        minif2f_checkpoint="tinker://candB:train:0/sampler_weights/final-000002",
        minif2f_solved=(28, 30, 32),
    )
    mixed_bundle = gate.load_benchmark_bundle(
        label="stage25-mixed",
        canary_path=mixed_paths["canary"],
        external450_path=mixed_paths["external450"],
        minif2f_path=mixed_paths["minif2f"],
        bugres_path=mixed_paths["bugres"],
    )
    res_mixed = gate.evaluate_external_promotion_gate(mixed_bundle, champ)
    assert res_mixed["verdict"] == "REJECT"
    assert any("mixed_candidate_checkpoints" in r for r in res_mixed["failure_reasons"])


def test_external_promotion_gate_parses_live_stage23f_champion_artifacts() -> None:
    gate = _load_promotion_gate_module()
    if not all(p.is_file() for p in gate.DEFAULT_CHAMPION_PATHS.values()):
        pytest.skip("Live Stage 23f champion artifacts not present on disk")

    champ = gate.load_benchmark_bundle(
        label=gate.DEFAULT_CHAMPION_LABEL,
        canary_path=gate.DEFAULT_CHAMPION_PATHS["canary"],
        external450_path=gate.DEFAULT_CHAMPION_PATHS["external450"],
        minif2f_path=gate.DEFAULT_CHAMPION_PATHS["minif2f"],
        bugres_path=gate.DEFAULT_CHAMPION_PATHS["bugres"],
        alien_path=gate.DEFAULT_CHAMPION_PATHS["alien"],
    )
    assert champ["canary"]["passed_9_of_9"] is True
    assert champ["canary"]["hard_passed"] == 9
    assert champ["metrics_pp"]["external450_overall"] == pytest.approx(403 / 450 * 100.0, abs=1e-2)
    assert champ["metrics_pp"]["minif2f_direct_1shot"] == pytest.approx(22 / 58 * 100.0, abs=1e-2)
    assert champ["metrics_pp"]["bugres_exec_and_patch_joint"] == pytest.approx(35.0, abs=1e-2)
    assert champ["metrics_pp"]["alien_lang_pillar3_ood"] == pytest.approx(34.0, abs=1e-2)

    # Self-comparison must REJECT due to 0.00 pp net external gain (cannot unseat champion with zero gain)
    self_res = gate.evaluate_external_promotion_gate(champ, champ)
    assert self_res["verdict"] == "REJECT"
    assert self_res["summary"]["worst_external_delta_pp"] == pytest.approx(0.0)
    assert self_res["summary"]["net_external_family_gain_pp"] == pytest.approx(0.0)


def test_external_promotion_gate_tradeoff_tier_and_catastrophe_floor(tmp_path: Path) -> None:
    gate = _load_promotion_gate_module()
    champ_paths = _write_synthetic_benchmark_bundle(
        tmp_path / "champ",
        label="champ",
        checkpoint="tinker://champ:train:0/sampler_weights/final-000002",
        minif2f_solved=(22, 25, 28),
        bugres_counts=(19, 20, 14),
        alien_passed=17,
    )
    champ = gate.load_benchmark_bundle(
        label="champ",
        canary_path=champ_paths["canary"],
        external450_path=champ_paths["external450"],
        minif2f_path=champ_paths["minif2f"],
        bugres_path=champ_paths["bugres"],
        alien_path=champ_paths["alien"],
    )

    # Slight -4.0 pp undulation on 50-task AlienLang OOD + strong net external advance (+5+ pp) -> PROMOTE
    tradeoff_paths = _write_synthetic_benchmark_bundle(
        tmp_path / "cand_tradeoff",
        label="cand-tradeoff",
        checkpoint="tinker://tradeoff:train:0/sampler_weights/final-000002",
        ext450_suite_passed={"lcb_exec": 48},
        minif2f_solved=(24, 32, 31),
        bugres_counts=(22, 23, 18),
        alien_passed=15,  # -4.0 pp (within -6.0 pp tradeoff floor)
    )
    tradeoff_bundle = gate.load_benchmark_bundle(
        label="cand-tradeoff",
        canary_path=tradeoff_paths["canary"],
        external450_path=tradeoff_paths["external450"],
        minif2f_path=tradeoff_paths["minif2f"],
        bugres_path=tradeoff_paths["bugres"],
        alien_path=tradeoff_paths["alien"],
    )
    res_ok = gate.evaluate_external_promotion_gate(tradeoff_bundle, champ)
    assert res_ok["verdict"] == "PROMOTE", res_ok["failure_reasons"]

    # Catastrophic -14.0 pp drop on AlienLang OOD despite positive net gain -> REJECT
    catast_paths = _write_synthetic_benchmark_bundle(
        tmp_path / "cand_catast",
        label="cand-catast",
        checkpoint="tinker://catast:train:0/sampler_weights/final-000002",
        ext450_suite_passed={"lcb_exec": 49},
        minif2f_solved=(28, 35, 34),
        bugres_counts=(25, 26, 20),
        alien_passed=10,  # -14.0 pp > -6.0 pp catastrophe floor -> REJECT
    )
    catast_bundle = gate.load_benchmark_bundle(
        label="cand-catast",
        canary_path=catast_paths["canary"],
        external450_path=catast_paths["external450"],
        minif2f_path=catast_paths["minif2f"],
        bugres_path=catast_paths["bugres"],
        alien_path=catast_paths["alien"],
    )
    res_bad = gate.evaluate_external_promotion_gate(catast_bundle, champ)
    assert res_bad["verdict"] == "REJECT"
    assert any("alien_lang_pillar3_ood" in r for r in res_bad["failure_reasons"])
