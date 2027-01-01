from tinker_js.stage17b_unified_rl import (
    compute_bugres_grounded_read_delta,
    compute_visual_loop_reward,
    is_multifile_bugres_row,
)


def test_is_multifile_bugres_row_detects_bugres_sources():
    assert is_multifile_bugres_row({"_source_name": "wave31a_bugres_patch_vloop"})
    assert is_multifile_bugres_row({"track": "wave30a_bugres_patch_vloop"})
    assert is_multifile_bugres_row({"_source_name": "stage14_wave14_meta_resilience_vloop"})
    assert is_multifile_bugres_row({"verifier": {"kind": "bugres_repo"}})
    assert is_multifile_bugres_row({"verifier": {"kind": "large_repo_bugfix"}})
    assert is_multifile_bugres_row({"verifier": {"kind": "large_repo_direct_exec"}})
    assert not is_multifile_bugres_row({"_source_name": "wave31c_mathlib4_vloop", "track": "lean4"})


def test_bugres_grounded_read_delta_penalizes_blind_turn2_patch_failure():
    # Failing blind Turn-2 edit_old_snippet_not_found (eval) & LargeRepoExecLoopEnv strings -> penalized
    for metrics in (
        {"reason": "patch_apply_failed:edit_old_snippet_not_found:app.py"},
        {"reason": "final_patch_failed:old_string_not_found"},
        {"error": "old_string_not_found in foo.py"},
        {"final_patch_result": {"ok": False, "error": "file_not_found: src/a.py"}},
    ):
        assert (
            compute_bugres_grounded_read_delta(
                is_bugres=True,
                final_passed=False,
                tool_turns=1,
                step_metrics=metrics,
            )
            == -0.25
        )
    # Multi-file grounded read (tool_turns >= 2) -> no blind-patch penalty
    assert (
        compute_bugres_grounded_read_delta(
            is_bugres=True,
            final_passed=False,
            tool_turns=2,
            step_metrics={"reason": "final_patch_failed:old_string_not_found"},
        )
        == 0.0
    )
    # Blind single-tool pass discounted so grounded multi-turn pass strictly outscores shortcuts
    assert (
        compute_bugres_grounded_read_delta(
            is_bugres=True,
            final_passed=True,
            tool_turns=1,
            step_metrics={"reason": "ok"},
        )
        == -0.20
    )
    assert (
        compute_bugres_grounded_read_delta(
            is_bugres=True,
            final_passed=True,
            tool_turns=2,
            step_metrics={"reason": "ok"},
        )
        == 0.0
    )


def test_bugres_concise_bonus_disabled_gives_equal_reward_to_thorough_reads():
    short_rew = compute_visual_loop_reward(
        final_passed=True,
        final_score=1.0,
        turn1_score=0.0,
        any_truncated=False,
        used_tool=True,
        total_gen_tokens=300,
        max_total_tokens=16384,
        direct_pass_bonus=0.0,
        concise_bonus=0.0,
    )
    thorough_rew = compute_visual_loop_reward(
        final_passed=True,
        final_score=1.0,
        turn1_score=0.0,
        any_truncated=False,
        used_tool=True,
        total_gen_tokens=2400,
        max_total_tokens=16384,
        direct_pass_bonus=0.0,
        concise_bonus=0.0,
    )
    assert short_rew == thorough_rew == 1.0
