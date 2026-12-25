"""Unit tests for Stage 23r trainer & diagnostic fixes:
  1. MidRolloutLoopGuard double-JSON-escape fix & escaped volatile counter stripping.
  2. Per-episode negative-turn capping/normalization preventing 32-turn failure flooding.
  3. Stage17BRLConfig.seed wiring into step RNG and CLI/JSON config parsing.
  4. grade_exec_and_patch failure reason ordering & eval-bug-resilience-v2 forensics.
"""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from brb2_common import grade_exec_and_patch
from tinker_js.likelihood_opsd_rl import MidRolloutLoopGuard, normalize_obs_signature
from tinker_js.stage17b_unified_rl import (
    Stage17BRLConfig,
    _extract_vloop_obs_raw,
    _make_step_rng,
    cap_failed_episode_negative_turns,
    compute_dual_granularity_turn_advantages,
    main as rl_main,
)


def _load_eval_brb2_module() -> Any:
    path = REPO_ROOT / "tools" / "eval-bug-resilience-v2.py"
    spec = importlib.util.spec_from_file_location("eval_bug_resilience_v2_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. MidRolloutLoopGuard double-JSON-escape & volatile counter normalization
# ---------------------------------------------------------------------------


def test_normalize_obs_signature_strips_unescaped_and_escaped_volatile_fields() -> None:
    raw_t1 = '{"ok": false, "error": "edit_failed", "tool_call_id": "tc_1", "call_id": "c_1", "remaining_turns": 31}'
    raw_t2 = '{"ok": false, "error": "edit_failed", "tool_call_id": "tc_2", "call_id": "c_2", "remaining_turns": 30}'
    assert normalize_obs_signature(raw_t1) == normalize_obs_signature(raw_t2)

    # Double-JSON-encoded string (e.g. json.dumps(raw_json_str))
    esc_t1 = json.dumps(raw_t1, ensure_ascii=False)
    esc_t2 = json.dumps(raw_t2, ensure_ascii=False)
    assert '\\"remaining_turns\\"' in esc_t1
    assert normalize_obs_signature(esc_t1) == normalize_obs_signature(esc_t2)

    # JSON-dumped list of tool observation dicts (Bridge runner style)
    bridge_t1 = json.dumps([{"role": "tool", "tool_call_id": "a1", "content": raw_t1}], sort_keys=True)
    bridge_t2 = json.dumps([{"role": "tool", "tool_call_id": "a2", "content": raw_t2}], sort_keys=True)
    assert normalize_obs_signature(bridge_t1) == normalize_obs_signature(bridge_t2)


def test_mid_rollout_loop_guard_aborts_repeated_json_obs_unescaped_and_escaped() -> None:
    act = '<tool_call>{"name":"repo.edit","arguments":{"file":"dst://a.py","old":"x","new":"y"}}</tool_call>'
    obs_31 = '{"ok": false, "error": "old_not_found", "remaining_turns": 31}'
    obs_30 = '{"ok": false, "error": "old_not_found", "remaining_turns": 30}'

    # Unescaped raw content (via _extract_vloop_obs_raw)
    msg_31 = {"role": "tool", "name": "repo.edit", "content": obs_31}
    msg_30 = {"role": "tool", "name": "repo.edit", "content": obs_30}
    raw_31 = _extract_vloop_obs_raw(msg_31)
    raw_30 = _extract_vloop_obs_raw(msg_30)
    assert raw_31 == obs_31
    assert raw_30 == obs_30

    guard_raw = MidRolloutLoopGuard()
    assert guard_raw.record_turn(action_sig=act, obs_sig=raw_31)[0] is False
    aborted, reason = guard_raw.record_turn(action_sig=act, obs_sig=raw_30)
    assert aborted is True
    assert "1cycle" in reason

    # Escaped JSON-string content (defensive fallback)
    guard_esc = MidRolloutLoopGuard()
    assert guard_esc.record_turn(action_sig=act, obs_sig=json.dumps(obs_31))[0] is False
    aborted_esc, reason_esc = guard_esc.record_turn(action_sig=act, obs_sig=json.dumps(obs_30))
    assert aborted_esc is True
    assert "1cycle" in reason_esc

    # Non-string multimodal list content still serializes cleanly and triggers 1-cycle
    mm_31 = {"role": "tool", "content": [{"type": "text", "text": obs_31}, {"type": "image_path", "path": "/tmp/v1/obs_t1.png"}]}
    mm_30 = {"role": "tool", "content": [{"type": "text", "text": obs_30}, {"type": "image_path", "path": "/tmp/v2/obs_t2.png"}]}
    guard_mm = MidRolloutLoopGuard()
    assert guard_mm.record_turn(action_sig=act, obs_sig=_extract_vloop_obs_raw(mm_31))[0] is False
    assert guard_mm.record_turn(action_sig=act, obs_sig=_extract_vloop_obs_raw(mm_30))[0] is True


# ---------------------------------------------------------------------------
# 2. Negative multi-turn datum capping/normalization
# ---------------------------------------------------------------------------


def test_negative_turn_capping_prevents_32_turn_flood_and_keeps_positive_intact() -> None:
    # Simulate a group with 1 passing 10-turn trajectory and 1 runaway 32-turn failed trajectory
    pos_deltas = [0.05] * 9 + [0.45]
    neg_deltas = [-0.25] * 32
    dg_advs = compute_dual_granularity_turn_advantages(
        [1.05, -0.60],
        [pos_deltas, neg_deltas],
        step_weight=0.20,
    )
    pos_raw, neg_raw = dg_advs[0], dg_advs[1]

    # Positive passing trajectory MUST remain 100% untouched
    pos_capped = cap_failed_episode_negative_turns(
        pos_raw,
        passed=True,
        max_neg_turns=4,
        episode_adv=1.0,
    )
    assert pos_capped == pytest.approx(pos_raw)
    assert all(a > 0.0 for a in pos_capped)
    assert len(pos_capped) == 10

    # Failed 32-turn trajectory MUST be capped to <= 4 non-zero negative turns (last 4)
    neg_capped = cap_failed_episode_negative_turns(
        neg_raw,
        passed=False,
        max_neg_turns=4,
        episode_adv=-1.0,
    )
    assert len(neg_capped) == 32
    nonzero_idxs = [i for i, a in enumerate(neg_capped) if abs(a) > 1e-8]
    assert nonzero_idxs == [28, 29, 30, 31]
    assert all(neg_capped[i] == 0.0 for i in range(28))
    assert all(neg_capped[i] < 0.0 for i in nonzero_idxs)
    # Total negative advantage mass is bounded by episode budget (1.0)
    assert sum(abs(a) for a in neg_capped) <= 1.0 + 1e-6
    # Compare against uncapped flood: uncapped had 32 negative turns and much larger mass
    assert sum(1 for a in neg_raw if a < 0.0) == 32
    assert sum(abs(a) for a in neg_raw if a < 0.0) > 2.5

    # Bridge focus_turn_idx (first wrong transition) is preserved when negative
    fwt_advs = [-0.15] * 12
    fwt_advs[3] = -0.60
    fwt_capped = cap_failed_episode_negative_turns(
        fwt_advs,
        passed=False,
        max_neg_turns=4,
        episode_adv=-1.0,
        focus_turn_idx=3,
    )
    kept_fwt = [i for i, a in enumerate(fwt_capped) if a < 0.0]
    assert kept_fwt == [3, 9, 10, 11]
    assert sum(abs(a) for a in fwt_capped) <= 1.0 + 1e-6

    # Explicit max_neg_turns=0 disables capping cleanly
    assert cap_failed_episode_negative_turns(neg_raw, passed=False, max_neg_turns=0) == pytest.approx(neg_raw)


# ---------------------------------------------------------------------------
# 3. cfg.seed wiring
# ---------------------------------------------------------------------------


def test_cfg_seed_produces_distinct_rng_streams_and_cli_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    c_default = Stage17BRLConfig()
    assert c_default.seed == 1700
    assert c_default.max_neg_turns_per_failed_episode == 4

    rng_a1 = _make_step_rng(Stage17BRLConfig(seed=1700), start_step=1)
    rng_a2 = _make_step_rng(Stage17BRLConfig(seed=1700), start_step=1)
    rng_b = _make_step_rng(Stage17BRLConfig(seed=2317), start_step=1)

    seq_a1 = rng_a1.integers(0, 1_000_000, size=8).tolist()
    seq_a2 = rng_a2.integers(0, 1_000_000, size=8).tolist()
    seq_b = rng_b.integers(0, 1_000_000, size=8).tolist()
    assert seq_a1 == seq_a2
    assert seq_a1 != seq_b

    # Verify JSON config + CLI parsing in stage17b_unified_rl.main
    import tinker_js.stage17b_unified_rl as mod

    captured: list[Stage17BRLConfig] = []

    def _fake_run(cfg: Stage17BRLConfig, *, dry_run: bool = False, resume: bool = False) -> dict[str, Any]:
        captured.append(cfg)
        return {"ok": True}

    monkeypatch.setattr(mod, "run_stage17b_unified_rl", _fake_run)

    cfg_path = tmp_path / "cfg_seed.json"
    cfg_path.write_text(
        json.dumps({
            "output_dir": str(tmp_path / "out"),
            "rl_steps": 1,
            "seed": 4242,
            "max_neg_turns_per_failed_episode": 6,
        }),
        encoding="utf-8",
    )
    assert rl_main(["--config", str(cfg_path), "--dry-run"]) == 0
    assert captured[-1].seed == 4242
    assert captured[-1].max_neg_turns_per_failed_episode == 6

    assert rl_main([
        "--config", str(cfg_path),
        "--dry-run",
        "--seed", "9999",
        "--max-neg-turns-per-failed-episode", "3",
    ]) == 0
    assert captured[-1].seed == 9999
    assert captured[-1].max_neg_turns_per_failed_episode == 3


# ---------------------------------------------------------------------------
# 4. grade_exec_and_patch diagnostic ordering & eval-bug-resilience-v2 forensics
# ---------------------------------------------------------------------------


def _make_synthetic_brb2_row(tmp_path: Path, *, family: str = "syntax_and_api_mismatch") -> dict[str, Any]:
    tar_path = tmp_path / f"ws_{family}.tar.gz"
    src_code = (
        "def compute(x):\n"
        "    if x < 0:\n"
        "        raise ValueError('negative')\n"
        "    return x - 1\n"
    )
    with tarfile.open(tar_path, "w:gz") as tf:
        data = src_code.encode("utf-8")
        info = tarfile.TarInfo(name="app.py")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    is_e = family == "unhinted_adversarial_no_overheal"
    if is_e:
        hidden_script = (
            "from app import compute\n"
            "try:\n"
            "    compute(-1)\n"
            "except ValueError:\n"
            "    raise SystemExit(0)\n"
            "raise SystemExit(1)\n"
        )
        expected_out = {"status": "error", "exit_code": 1, "value": None}
    else:
        hidden_script = (
            "from app import compute\n"
            "assert compute(5) == 6\n"
        )
        expected_out = {"status": "ok", "exit_code": 0, "value": 6}

    return {
        "id": f"unit-brb2-{family}",
        "bug_family": family,
        "language": "python",
        "oss_repo": "unit/repo",
        "repo_slug": "repo",
        "classical_native_pass": is_e,
        "file_count": 1,
        "verifier": {
            "workspace_tar_gz": str(tar_path),
            "entry_command": "python3 app.py",
            "input_summary": "x=5",
            "hidden_files": {"_verify.py": hidden_script},
            "hidden_test_cmd": "python3 _verify.py",
            "forbidden_edit_paths": ["_verify.py"],
            "expected_direct_output": expected_out,
            "timeout_s": 10.0,
        },
    }


def test_grade_exec_and_patch_reports_patch_apply_failed_without_changing_verdicts(tmp_path: Path) -> None:
    row = _make_synthetic_brb2_row(tmp_path, family="syntax_and_api_mismatch")

    # 1) Old snippet not found -> MUST fail with patch_apply_failed:edit_old_snippet_not_found:app.py
    bad_old = json.dumps({
        "edits": [{"file": "app.py", "old": "return x - 999", "new": "return x + 1"}],
        "output": {"status": "ok", "exit_code": 0, "value": 6},
    })
    g_bad_old = grade_exec_and_patch(row, bad_old)
    assert g_bad_old["passed"] is False
    assert g_bad_old["patch_native_pass"] is False
    assert g_bad_old["touched_files"] == []
    assert g_bad_old["native_error"] == "edit_old_snippet_not_found:app.py"
    assert g_bad_old["reason"] == "patch_apply_failed:edit_old_snippet_not_found:app.py"

    # 2) Forbidden path -> patch_apply_failed:forbidden_edit_path:_verify.py
    bad_forb = json.dumps({
        "edits": [{"file": "_verify.py", "content": "pass"}],
        "output": {"status": "ok", "exit_code": 0, "value": 6},
    })
    g_forb = grade_exec_and_patch(row, bad_forb)
    assert g_forb["passed"] is False
    assert g_forb["reason"] == "patch_apply_failed:forbidden_edit_path:_verify.py"

    # 3) Bad unified diff -> patch_apply_failed:git_apply_failed:...
    bad_diff = json.dumps({
        "patch": "--- a/app.py\n+++ b/app.py\n@@ -1,1 +1,1 @@\n-NONEXISTENT\n+OTHER\n",
        "output": {"status": "ok", "exit_code": 0, "value": 6},
    })
    g_diff = grade_exec_and_patch(row, bad_diff)
    assert g_diff["passed"] is False
    assert g_diff["reason"].startswith("patch_apply_failed:git_apply_failed:")

    # 4) Unsupported edits type -> patch_apply_failed:unsupported_edits_type:...
    bad_type = json.dumps({"edits": 12345})
    g_type = grade_exec_and_patch(row, bad_type)
    assert g_type["passed"] is False
    assert g_type["reason"].startswith("patch_apply_failed:unsupported_edits_type:")

    # 5) Genuinely empty edits on buggy repo -> STILL empty_patch_on_buggy_repo
    empty_pred = json.dumps({"edits": [], "output": {"status": "ok", "exit_code": 0, "value": 6}})
    g_empty = grade_exec_and_patch(row, empty_pred)
    assert g_empty["passed"] is False
    assert g_empty["reason"] == "empty_patch_on_buggy_repo"

    # 6) Valid edit that still fails native test -> STILL native_test_failed:...
    wrong_fix = json.dumps({
        "edits": [{"file": "app.py", "old": "return x - 1", "new": "return x - 2"}],
    })
    g_wrong = grade_exec_and_patch(row, wrong_fix)
    assert g_wrong["passed"] is False
    assert g_wrong["reason"].startswith("native_test_failed:")

    # 7) Valid edit that fixes the bug -> STILL native_patch_verified_pass
    good_fix = json.dumps({
        "edits": [{"file": "app.py", "old": "return x - 1", "new": "return x + 1"}],
        "output": {"status": "ok", "exit_code": 0, "value": 6},
    })
    g_good = grade_exec_and_patch(row, good_fix)
    assert g_good["passed"] is True
    assert g_good["patch_native_pass"] is True
    assert g_good["reason"] == "native_patch_verified_pass"

    # 8) Family E preserves exact no-overheal behavior
    row_e = _make_synthetic_brb2_row(tmp_path, family="unhinted_adversarial_no_overheal")
    g_e_pass = grade_exec_and_patch(row_e, json.dumps({"edits": []}))
    assert g_e_pass["passed"] is True
    assert g_e_pass["reason"] == "preserved_intended_error_empty_patch"

    g_e_overheal = grade_exec_and_patch(
        row_e,
        json.dumps({"edits": [{"file": "app.py", "old": "raise ValueError('negative')", "new": "return 0"}]}),
    )
    assert g_e_overheal["passed"] is False
    assert g_e_overheal["reason"].startswith("overhealed_non_empty_patch:")


def test_eval_bug_resilience_v2_forensics_fields(tmp_path: Path) -> None:
    mod = _load_eval_brb2_module()
    row = _make_synthetic_brb2_row(tmp_path, family="syntax_and_api_mismatch")

    long_note = "Z" * 700
    emitted = json.dumps({
        "edits": [{"file": "app.py", "old": "DOES_NOT_EXIST", "new": "return x + 1"}],
        "output": {"status": "ok", "exit_code": 0, "value": 6, "note": long_note},
    })
    assert mod._count_parsed_edits(emitted) == 1
    assert mod._count_parsed_edits(json.dumps({"edits": []})) == 0
    assert mod._count_parsed_edits(json.dumps({"patch_files": {"a.py": "1", "b.py": "2"}})) == 2
    assert mod._count_parsed_edits("not json at all") == 0

    class _FakeFuture:
        def __init__(self, val: Any) -> None:
            self._val = val

        def result(self) -> Any:
            return self._val

    class _FakeSeq:
        tokens = [1, 2, 3]

    class _FakeSampleOut:
        sequences = [_FakeSeq()]

    class _FakeSampler:
        def sample(self, **kwargs: Any) -> _FakeFuture:
            return _FakeFuture(_FakeSampleOut())

    class _FakePrompt:
        length = 100

    class _FakeRenderer:
        def build_generation_prompt(self, messages: Any, effort: float = 0.5) -> _FakePrompt:
            return _FakePrompt()

        def parse_response(self, toks: Any) -> tuple[dict[str, Any], bool]:
            return {"role": "assistant", "content": emitted}, True

    rec = mod._run_mode_episode(
        row=row,
        mode="exec_and_patch",
        sampler=_FakeSampler(),
        renderer=_FakeRenderer(),
        stop_seqs=[],
        effort=0.5,
        max_turns=3,
        max_tokens=1024,
        max_ctx=65536,
        temperature=0.0,
    )
    assert rec["passed"] is False
    assert rec["reason"] == "patch_apply_failed:edit_old_snippet_not_found:app.py"
    assert rec["native_error"] == "edit_old_snippet_not_found:app.py"
    assert rec["edits_count"] == 1
    assert isinstance(rec["final_visible"], str)
    assert len(rec["final_visible"]) == 500
    assert rec["final_visible"] == emitted[:500]
