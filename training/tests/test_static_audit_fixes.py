"""Targeted unit tests for static audit fixes across Engine, Harness, and Eval tools."""
from __future__ import annotations

import base64
import importlib.util
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_multimodal.pseudo_notation import module_document, restore_module
from tinker_multimodal.transform_env import TransformRepoEnv, _validate_dst_json_content
from tinker_multimodal.numerical_opt_loop_env import (
    NumericalOptLoopEnv,
    compute_numerical_opt_reward,
    render_numerical_diagnostic_png,
)
from tinker_multilang.reactive import world_matches


def _load_tool_module(name: str, rel_path: str) -> Any:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. pseudo_notation + transform_env JSON/IR validation & progress score
# ---------------------------------------------------------------------------


def test_pseudo_notation_entry_and_shared_positional() -> None:
    doc_pos = {
        "format": "lm.pseudo/1",
        "notation": "positional",
        "entry": "main",
        "body": [["return", ["literal", 42]]],
    }
    restored = restore_module(doc_pos)
    assert restored == {
        "format": "lm.pseudo/1",
        "entry": "main",
        "body": [{"op": "return", "value": {"op": "literal", "value": 42}}],
    }
    assert module_document(restored)["entry"] == "main"

    doc_shared = {
        "format": "lm.pseudo/1",
        "notation": "shared positional",
        "entry": "run",
        "table": [
            ["literal", 7],
            ["binary", "+", {"@": 0}, {"json": [1, 2, 3]}],
        ],
        "body": [["return", {"@": 1}]],
    }
    restored_shared = restore_module(doc_shared)
    assert restored_shared["entry"] == "run"
    assert restored_shared["body"] == [
        {
            "op": "return",
            "value": {
                "op": "binary",
                "operator": "+",
                "left": {"op": "literal", "value": 7},
                "right": {"op": "jsonData", "json": "[1,2,3]"},
            },
        }
    ]
    assert _validate_dst_json_content("dst/prog.ir.json", json.dumps(doc_shared)) is None

    # Strict validation rejects forward/out-of-range/bool indices, non-string entry, and unknown keys
    with pytest.raises(ValueError):
        restore_module({
            "format": "lm.pseudo/1",
            "notation": "shared positional",
            "table": [["literal", {"@": 0}]],
            "body": [],
        })
    with pytest.raises(ValueError):
        restore_module({
            "format": "lm.pseudo/1",
            "notation": "shared positional",
            "table": [["literal", 1]],
            "body": [{"@": True}],
        })
    with pytest.raises(ValueError):
        restore_module({
            "format": "lm.pseudo/1",
            "notation": "positional",
            "entry": 123,
            "body": [],
        })


def test_transform_env_validates_all_edit_modes_and_progress_reasons(tmp_path: Path) -> None:
    good_ir = json.dumps({"format": "lm.pseudo/1", "notation": "positional", "body": [["return", ["literal", 1]]]})
    case = {
        "argv": [],
        "stdin": "",
        "expected": {"exit": 0, "stdout": base64.b64encode(b"1\n").decode(), "stderr": ""},
    }
    row = {
        "id": "audit-transform-val",
        "prompt": "Implement dst://mod.ir.json.",
        "source_cmd": {"language": "javascript", "entry": "driver.mjs", "build_cmd": [], "run_interface": {"kind": "cli"}},
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": {"driver.mjs": "console.log(1);\n"},
            "target_starter_files": {
                "driver.mjs": "console.log(1);\n",
                "mod.ir.json": good_ir,
            },
            "target_edit_files": ["mod.ir.json"],
            "target_contract": {"language": "javascript", "entry": "driver.mjs", "build_cmd": [], "run_interface": {"kind": "cli"}},
            "public_cases": [case],
            "private_cases": [case],
        },
    }
    with TransformRepoEnv(row, artifact_dir=tmp_path / "art", repo_store=tmp_path / "store", max_turns=4) as env:
        # 1) Starter prompt points to target_edit_files (`mod.ir.json`), NOT read-only `driver.mjs`
        assert 'path="dst://mod.ir.json"' in env.messages[0]["content"]
        assert 'path="dst://driver.mjs"' not in env.messages[0]["content"]

        # 2) `replace` breaking JSON must fail atomically
        bad_rep = env._apply_edits_atomic({
            "edits": [{"file": "dst://mod.ir.json", "old": '"literal", 1', "new": '"literal", '}]
        })
        assert bad_rep["ok"] is False
        assert "invalid_json" in bad_rep["error"]
        assert (env.workspace_dir / "dst" / "mod.ir.json").read_text(encoding="utf-8") == good_ir

        # 3) `replace` producing bad IR arity must fail atomically
        bad_arity = env._apply_edits_atomic({
            "edits": [{"file": "dst://mod.ir.json", "old": '["literal", 1]', "new": '["literal", 1, 2]'}]
        })
        assert bad_arity["ok"] is False
        assert "invalid_ir" in bad_arity["error"]

        # 4) `content_base64` writing invalid JSON must fail atomically
        bad_b64 = env._apply_edits_atomic({
            "edits": [{"file": "dst://mod.ir.json", "content_base64": base64.b64encode(b"{not-json").decode()}]
        })
        assert bad_b64["ok"] is False
        assert "invalid_json" in bad_b64["error"]

        # 5) Progress score includes package_semantic_mismatch and advance_mismatch
        s_pkg = TransformRepoEnv._grade_progress_score(
            {"passed": False, "reason": "package_semantic_mismatch", "case_index": 2},
            total_cases=4,
            applied_valid_edit=True,
            public_count=1,
        )
        s_adv = TransformRepoEnv._grade_progress_score(
            {"passed": False, "reason": "advance_mismatch", "case_index": 2},
            total_cases=4,
            applied_valid_edit=True,
            public_count=1,
        )
        assert s_pkg > 0.10
        assert s_adv == s_pkg


# ---------------------------------------------------------------------------
# 2. target_edit_files steering & final-turn parse_err auto-grade
# ---------------------------------------------------------------------------


def test_required_write_targets_and_final_turn_parse_err_autograde(tmp_path: Path) -> None:
    case = {
        "argv": [],
        "stdin": "",
        "expected": {"exit": 0, "stdout": base64.b64encode(b"ok\n").decode(), "stderr": ""},
    }
    row = {
        "id": "audit-targets-autograde",
        "prompt": "Write dst://impl.js.",
        "source_cmd": {"language": "javascript", "entry": "driver.mjs", "build_cmd": [], "run_interface": {"kind": "cli"}},
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": {"driver.mjs": "console.log('ok');\n"},
            "target_starter_files": {"driver.mjs": "console.log('ok');\n"},
            "target_edit_files": ["impl.js"],
            "target_contract": {"language": "javascript", "entry": "driver.mjs", "build_cmd": [], "run_interface": {"kind": "cli"}},
            "public_cases": [case],
            "private_cases": [case],
        },
    }
    with TransformRepoEnv(row, artifact_dir=tmp_path / "art", repo_store=tmp_path / "store", max_turns=3) as env:
        # Turn 1: model tries to submit text before writing `impl.js` -> reminds `dst://impl.js`, NOT `dst://driver.mjs`
        r1 = env.step("I am done.")
        assert r1.tool_result["ok"] is False
        assert 'path="dst://impl.js"' in r1.tool_result["error"]
        assert "dst://driver.mjs" not in r1.tool_result["error"]

        # Turn 2: write valid `dst://impl.js`
        r2 = env.step('<write_file path="dst://impl.js">\nexport const x = 1;\n</write_file>')
        assert r2.tool_result["ok"] is True

        # Turn 3 (final turn): malformed `<tool_call>` -> parse_err, but MUST auto-grade since `_applied_valid_edit` is True!
        env._run_final_verification = lambda _txt: {  # type: ignore[method-assign]
            "passed": True,
            "score": 1.0,
            "reason": "ok",
            "submitted_final": True,
        }
        r3 = env.step("<tool_call>\n{bad json\n</tool_call>")
        assert r3.done is True
        assert r3.passed is True
        assert r3.reward == 1.0
        assert r3.metrics.get("auto_graded_on_turn_limit") is True
        assert "tool_call_parse_error" in str(r3.metrics.get("parse_error", ""))


# ---------------------------------------------------------------------------
# 3. numerical_opt_loop_env strictness & heatmap NaN fix
# ---------------------------------------------------------------------------


def test_numerical_opt_reward_strict_checks_and_heatmap(tmp_path: Path) -> None:
    # Non-finite scalar error or max_ulp fails immediately even if accuracy_passed=True
    r_nan = compute_numerical_opt_reward({"rel_residual": float("nan"), "accuracy_passed": True})
    assert r_nan["accuracy_passed"] is False and r_nan["passed"] is False and r_nan["score"] == 0.0

    r_inf_ulp = compute_numerical_opt_reward({"max_ulp": float("inf"), "max_ulp_tol": 4.0, "rel_residual": 0.0})
    assert r_inf_ulp["accuracy_passed"] is False and r_inf_ulp["passed"] is False and r_inf_ulp["score"] == 0.0

    # Both ULP and scalar tolerances must pass when both are present
    r_both_fail_scalar = compute_numerical_opt_reward(
        {"max_ulp": 1.0, "max_ulp_tol": 4.0, "rel_residual": 1e-2},
        target_tol=1e-6,
    )
    assert r_both_fail_scalar["accuracy_passed"] is False
    r_both_fail_ulp = compute_numerical_opt_reward(
        {"max_ulp": 8.0, "max_ulp_tol": 4.0, "rel_residual": 1e-9},
        target_tol=1e-6,
    )
    assert r_both_fail_ulp["accuracy_passed"] is False
    r_both_pass = compute_numerical_opt_reward(
        {"max_ulp": 2.0, "max_ulp_tol": 4.0, "rel_residual": 1e-9},
        target_tol=1e-6,
    )
    assert r_both_pass["accuracy_passed"] is True and r_both_pass["passed"] is True

    # min_speedup > 1.0 fails with explicit speedup_gate_failed when speedup is None or < min_speedup
    r_missing_sp = compute_numerical_opt_reward(
        {"rel_residual": 1e-9},
        mode="numerical_f1_specializer",
        target_tol=1e-6,
        min_speedup=2.0,
    )
    assert r_missing_sp["passed"] is False
    assert r_missing_sp["reason"] == "speedup_gate_failed"

    r_slow_sp = compute_numerical_opt_reward(
        {"rel_residual": 1e-9, "speedup": 1.2},
        mode="preconditioner_warmstart",
        target_tol=1e-6,
        min_speedup=1.5,
    )
    assert r_slow_sp["passed"] is False
    assert r_slow_sp["reason"] == "speedup_gate_failed"

    # Early-return in _apply_numerical_scoring on source_changed or missing required notice
    dummy_env = object.__new__(NumericalOptLoopEnv)
    dummy_env.numerical_mode = "visual_residual_debug"
    dummy_env.target_tol = 1e-6
    dummy_env.baseline_iters = None
    dummy_env.baseline_ulp = None
    dummy_env.min_speedup = 1.0
    dummy_env.artifact_dir = None

    src_changed = {"passed": False, "reason": "source_changed", "numeric_metrics": {"rel_residual": 0.0}}
    assert dummy_env._apply_numerical_scoring(src_changed, is_public=False) is src_changed

    missing_notice = {
        "passed": False,
        "code_passed": True,
        "reason": "dst://LICENSE missing",
        "numeric_metrics": {"rel_residual": 0.0},
    }
    assert dummy_env._apply_numerical_scoring(missing_notice, is_public=False) is missing_notice

    # Heatmap NaN/Inf renders hot red instead of being clamped to 1.0
    out_png = tmp_path / "nan_grid.png"
    rendered = render_numerical_diagnostic_png(
        {"error_grid": [[0.0, 0.0], [0.0, float("nan")]]},
        out_png,
        title="NaN test",
    )
    assert rendered == out_png and out_png.is_file()
    with Image.open(out_png) as im:
        arr = np.asarray(im)
        # Bottom-right quadrant of heatmap contains hot red (R > 200, B < 60)
        assert bool(((arr[:, :, 0] > 200) & (arr[:, :, 2] < 60)).any())


# ---------------------------------------------------------------------------
# 4. tinker_num eval_compare TrackG/H dispatch & heterogeneous metric averaging
# ---------------------------------------------------------------------------


def test_tinker_num_track_gh_dispatch_and_heterogeneous_metrics() -> None:
    from tinker_num.eval_compare import evaluate_text_baseline_response
    from tinker_num.track_gh_faster_than_classical import generate_track_g_tasks, generate_track_h_tasks

    g_tasks = generate_track_g_tasks(num_per_subtrack=1, seed=11)
    h_tasks = generate_track_h_tasks(num_per_subtrack=1, seed=11)
    assert g_tasks and h_tasks

    gt = g_tasks[0]
    g_resp = json.dumps([0.0] * gt.readout_spec.effective_dim)
    g_res = evaluate_text_baseline_response(gt, g_resp, generated_tokens=10)
    assert g_res["parsed"] is True and math.isfinite(g_res["loss"])

    ht = h_tasks[0]
    h_resp = json.dumps([0.0] * ht.readout_spec.effective_dim)
    h_res = evaluate_text_baseline_response(ht, h_resp, generated_tokens=10)
    assert h_res["parsed"] is True and math.isfinite(h_res["loss"])

    eval_num = _load_tool_module("eval_tinker_num_mod", "tools/eval-tinker-num.py")
    agg = eval_num._aggregate_metric_rows([
        {"loss": 0.4, "a_only": 1.0},
        {"loss": 0.6, "b_only": 2.0, "a_only": float("nan")},
    ])
    assert agg["count"] == 2
    assert agg["loss"] == 0.5
    assert agg["a_only"] == 1.0
    assert agg["b_only"] == 2.0


# ---------------------------------------------------------------------------
# 5. reactive.py base64 JSON matching & eval-stage5-operators handover obs
# ---------------------------------------------------------------------------


def test_reactive_world_matches_base64_json_and_handover_messages() -> None:
    b64_a = base64.b64encode(b'{"b": 2, "a": 1}\n').decode()
    b64_b = base64.b64encode(b'{"a":1,"b":2}').decode()
    b64_c = base64.b64encode(b'{"a":1,"b":3}').decode()
    assert world_matches({"browser": {}, "fs": {"out.json": b64_a}}, {"browser": {}, "fs": {"out.json": b64_b}}) is True
    assert world_matches({"browser": {}, "fs": {"out.json": b64_a}}, {"browser": {}, "fs": {"out.json": b64_c}}) is False

    s5 = _load_tool_module("eval_stage5_ops_mod", "tools/eval-stage5-operators.py")
    compacted = [
        {"role": "system", "content": "sys"},
        {"role": "tool_declare", "content": "[]"},
        {"role": "user", "content": "goal\n\n[Context Handover #1]\n{}"},
    ]
    step_out = {
        "compacted": True,
        "compactedMessages": compacted,
        "messages": [
            {"role": "tool", "name": "fs.writeText", "content": '{"ok":true}'},
            {"role": "tool", "name": "context.handover", "content": '{"compacted":true}'},
        ],
    }
    new_msgs = s5._apply_bridge_step_messages([], step_out)
    assert all(m["role"] != "tool" for m in new_msgs)
    assert new_msgs[-1]["role"] == "user"
    assert "[Parallel Tool Observations]" in new_msgs[-1]["content"]
    assert "fs.writeText" in new_msgs[-1]["content"]
    assert "context.handover" not in new_msgs[-1]["content"]


# ---------------------------------------------------------------------------
# 6. BRB-v2 truncation recovery, prefix stripping, auto-grade, edit hint, Family E
# ---------------------------------------------------------------------------


def _make_brb2_row(tmp_path: Path, *, family: str = "deep_crossfile_crash") -> dict[str, Any]:
    tar_p = tmp_path / "repo.tar.gz"
    with tarfile.open(tar_p, "w:gz") as tf:
        data = b"x = 1\n"
        ti = tarfile.TarInfo("app.py")
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    rel_tar = tar_p.relative_to(REPO_ROOT) if tar_p.is_relative_to(REPO_ROOT) else tar_p
    return {
        "id": "brb2-unit-test",
        "repo_slug": "unit/repo",
        "oss_repo": "unit/repo",
        "language": "python",
        "file_count": 1,
        "bug_family": family,
        "classical_native_pass": family == "unhinted_adversarial_no_overheal",
        "verifier": {
            "workspace_tar_gz": str(rel_tar),
            "entry_command": "python3 app.py",
            "input_summary": "none",
            "forbidden_edit_paths": [],
            "hidden_files": {},
            "hidden_test_cmd": "python3 -c \"import app; assert app.x == 2\"" if family != "unhinted_adversarial_no_overheal" else "python3 -c \"import app; assert app.x == 1\"",
            "expected_direct_output": {
                "status": "error" if family == "unhinted_adversarial_no_overheal" else "ok",
                "exit_code": 1 if family == "unhinted_adversarial_no_overheal" else 0,
                "error_type": "ValueError" if family == "unhinted_adversarial_no_overheal" else None,
                "payload": {"msg": "err"} if family == "unhinted_adversarial_no_overheal" else {"x": 2},
            },
        },
    }


def test_brb2_prefixes_edit_hint_and_family_e_classification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    brb2_common = _load_tool_module("brb2_common_audit_mod", "tools/brb2_common.py")
    brb2_eval = _load_tool_module("eval_brb2_audit_mod", "tools/eval-bug-resilience-v2.py")

    # Strip src:// and dst:// in apply_edits_to_workspace while rejecting absolute/traversal
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "app.py").write_text("x = 1\n", encoding="utf-8")
    ok, touched, err = brb2_common.apply_edits_to_workspace(
        ws,
        [{"file": "dst://app.py", "old": "x = 1", "new": "x = 2"}],
        forbidden_files=set(),
    )
    assert ok is True and touched == ["app.py"] and err is None
    ok_abs, _, err_abs = brb2_common.apply_edits_to_workspace(
        ws,
        [{"file": "src:///etc/passwd", "old": "a", "new": "b"}],
        forbidden_files=set(),
    )
    assert ok_abs is False and "forbidden_edit_path" in str(err_abs)

    # Family E non-empty failed edit -> overhealed_patch_apply_failed
    row_e = _make_brb2_row(tmp_path, family="unhinted_adversarial_no_overheal")
    monkeypatch.setattr(brb2_common, "REPO_ROOT", Path("/"))
    row_e["verifier"]["workspace_tar_gz"] = str(tmp_path / "repo.tar.gz").lstrip("/")
    grade_e = brb2_common.grade_exec_and_patch(
        row_e,
        json.dumps({"edits": [{"file": "dst://app.py", "old": "NONEXISTENT", "new": "x = 9"}], "output": row_e["verifier"]["expected_direct_output"]}),
    )
    assert grade_e["passed"] is False
    assert grade_e["reason"].startswith("overhealed_patch_apply_failed:")

    # ReadOnlyRepoSession: _safe_path strips src:// & dst://, repeated failing edit emits hint
    monkeypatch.setattr(brb2_eval, "REPO_ROOT", Path("/"))
    row_a = _make_brb2_row(tmp_path, family="deep_crossfile_crash")
    row_a["verifier"]["workspace_tar_gz"] = str(tmp_path / "repo.tar.gz").lstrip("/")
    with brb2_eval.ReadOnlyRepoSession(row_a, mode="exec_and_patch", max_turns=4) as sess:
        fp, perr = sess._safe_path("src://app.py")
        assert perr is None and fp is not None and fp.name == "app.py"
        fp2, perr2 = sess._safe_path("dst:///etc/passwd")
        assert fp2 is None and perr2 is not None
        e1 = sess._tool_edit({"edits": [{"file": "dst://app.py", "old": "NOPE", "new": "x = 2"}]})
        assert e1["ok"] is False and "hint" not in e1
        e2 = sess._tool_edit({"edits": [{"file": "dst://app.py", "old": "NOPE", "new": "x = 2"}]})
        assert e2["ok"] is False and "Repeated identical failing repo.edit" in e2.get("hint", "")


def test_brb2_truncation_recovery_and_max_turn_autograde(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    brb2_eval = _load_tool_module("eval_brb2_audit_mod2", "tools/eval-bug-resilience-v2.py")
    monkeypatch.setattr(brb2_eval, "REPO_ROOT", Path("/"))
    import brb2_common as bc
    monkeypatch.setattr(bc, "REPO_ROOT", Path("/"))

    row = _make_brb2_row(tmp_path, family="deep_crossfile_crash")
    row["verifier"]["workspace_tar_gz"] = str(tmp_path / "repo.tar.gz").lstrip("/")

    # Turn 1: mid-thinking truncation (empty visible, stop_reason="length") -> recovery prompt, NOT premature submit!
    # Turn 2: valid repo.edit -> max_turns=2 expires -> auto-grades sess.edited_snapshots -> PASS!
    responses = [
        SimpleNamespace(
            tokens=[1, 2, 3],
            stop_reason="length",
            parsed={"role": "assistant", "content": [{"type": "thinking", "thinking": "long thought..."}]},
        ),
        SimpleNamespace(
            tokens=[4, 5],
            stop_reason="stop",
            parsed={
                "role": "assistant",
                "content": '<tool_call>\n{"name": "repo.edit", "arguments": {"edits": [{"file": "dst://app.py", "old": "x = 1", "new": "x = 2"}]}}\n</tool_call>',
            },
        ),
    ]
    call_idx = {"i": 0}

    class FakeRenderer:
        def build_generation_prompt(self, messages, effort=0.5):
            return SimpleNamespace(length=100)

        def parse_response(self, toks):
            return responses[call_idx["i"] - 1].parsed, True

    class FakeSampler:
        def sample(self, prompt, num_samples, sampling_params):
            seq = responses[call_idx["i"]]
            call_idx["i"] += 1
            return SimpleNamespace(result=lambda: SimpleNamespace(sequences=[seq]))

    rec = brb2_eval._run_mode_episode(
        row=row,
        mode="exec_and_patch",
        sampler=FakeSampler(),
        renderer=FakeRenderer(),
        stop_seqs=[],
        effort=0.5,
        max_turns=2,
        max_tokens=1024,
        max_ctx=8192,
        temperature=0.0,
    )
    assert rec["turns_trace"][0]["tool"] == "truncation_recovery"
    assert rec["auto_graded_on_turn_limit"] is True
    assert rec["passed"] is True


# ---------------------------------------------------------------------------
# 7. miniF2F native tool_calls / truncation recovery / max_ctx & wave22c cheats
# ---------------------------------------------------------------------------


def test_minif2f_native_tool_calls_clamping_and_wave22c_anticheat() -> None:
    m2f = _load_tool_module("eval_minif2f_audit_mod", "tools/eval-minif2f-time-to-proof.py")
    w22c = _load_tool_module("wave22c_audit_mod", "tools/wave22c_formal_native.py")

    # Native tool call extraction & coercion
    native_msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"function": {"name": "check_lean", "arguments": json.dumps({"lean_code": "theorem t : True := by trivial"})}}
        ],
    }
    extracted = m2f._extract_native_formal_tool_calls(native_msg)
    assert len(extracted) == 1 and extracted[0][0] == "check_lean"
    xml = m2f._coerce_native_formal_tool_call(extracted, expected_tool_name="check_lean")
    assert xml is not None and "check_lean" in xml and "<tool_call>" in xml

    # Clamping max_tokens against max_ctx - prompt_input.length - 16
    seen_max_tokens: list[int] = []

    class ClampRenderer:
        def build_generation_prompt(self, messages, effort=0.5):
            return SimpleNamespace(length=1000)

        def parse_response(self, toks):
            return {"role": "assistant", "content": "ok"}, True

    class ClampSampler:
        def sample(self, prompt, num_samples, sampling_params):
            seen_max_tokens.append(int(sampling_params.max_tokens))
            seq = SimpleNamespace(tokens=[1, 2], stop_reason="stop")
            return SimpleNamespace(result=lambda: SimpleNamespace(sequences=[seq]))

    _th, vis, _inf, meta = m2f._sample_once(
        ClampSampler(),
        ClampRenderer(),
        [],
        [{"role": "user", "content": "hi"}],
        max_tokens=4096,
        temperature=0.0,
        effort=0.5,
        max_ctx=1200,
    )
    assert vis == "ok" and seen_max_tokens == [184] and meta["context_exhausted"] is False

    # Tightened anti-cheat regexes
    assert w22c.detect_lean_cheats("theorem t : 1 = 1 := by native_decide") is not None
    assert w22c.detect_lean_cheats("def x := Lean.trustCompiler") is not None
    assert w22c.detect_dafny_cheats("method {:only} M() { }") is not None
    assert w22c.detect_dafny_cheats("method M(x: int) { expect x > 0; }") is not None

    # Process-group timeout kill helper
    with pytest.raises(subprocess.TimeoutExpired):
        w22c._run_cmd_in_pgrp(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            cwd=".",
            env={},
            timeout_s=0.1,
        )


# ---------------------------------------------------------------------------
# 8. AlienLang resume error skip & External Promotion Gate strictness
# ---------------------------------------------------------------------------


def test_external_promotion_gate_strict_counts_and_checkpoint(tmp_path: Path) -> None:
    gate = _load_tool_module("eval_gate_audit_mod", "tools/eval-external-promotion-gate.py")

    def _bundle(root: Path, *, ckpt: str | None, mf_total: int = 58, br_total: int = 40, al_total: int = 50):
        root.mkdir(parents=True, exist_ok=True)
        c_p = root / "canary.json"
        e_p = root / "ext.json"
        m_p = root / "mf.json"
        b_p = root / "br.json"
        a_p = root / "al.json"
        c_p.write_text(json.dumps({
            "label": "cand",
            "checkpoint": ckpt,
            "phase": "rl",
            "passed": True,
            "metrics": {
                "polyglot_passed": 10, "polyglot_total": 16,
                "base_retention_passed": 22, "base_retention_total": 24,
                "wave31_passed": 8, "wave31_total": 12,
                "alien_oss_passed": 18, "alien_oss_total": 50,
                "num_subtracks_beat_zero": 14, "num_subtracks_total": 21,
                "stage6_canary_passed": 6, "stage6_canary_total": 12,
                "stage7_8a_canary_passed": 5, "stage7_8a_canary_total": 12,
                "cot_health": {"total_tasks": 36, "telemetry_tasks": 36, "empty_think_pct": 0.0, "cap_trunc_pct": 0.05, "loop_rep_pct": 0.05},
            },
        }), encoding="utf-8")
        suites = {
            "cruxeval_o": {"evaluated": 100, "passed": 94},
            "cruxeval_i": {"evaluated": 100, "passed": 94},
            "lcb_exec": {"evaluated": 50, "passed": 46},
            "humaneval_plus": {"evaluated": 50, "passed": 44},
            "mbpp_plus": {"evaluated": 50, "passed": 42},
            "math500": {"evaluated": 50, "passed": 49},
            "mmlu_pro": {"evaluated": 50, "passed": 40},
        }
        e_p.write_text(json.dumps({"label": "cand", "checkpoint": ckpt, "suites": suites}), encoding="utf-8")
        m_p.write_text(json.dumps({
            "label": "cand",
            "checkpoint": ckpt,
            "modes": {
                "direct_1shot": {"total": mf_total, "solved": min(24, mf_total)},
                "formal_loop": {"total": mf_total, "solved": min(26, mf_total)},
                "blind_pass_k": {"total": mf_total, "solved": min(30, mf_total)},
            },
        }), encoding="utf-8")
        b_p.write_text(json.dumps({
            "label": "cand",
            "checkpoint": ckpt,
            "modes": {
                "direct_exec": {"overall": {"count": br_total, "passed": min(20, br_total)}},
                "exec_and_patch": {"overall": {"count": br_total, "passed": min(21, br_total), "joint_passed": min(15, br_total)}},
            },
        }), encoding="utf-8")
        a_p.write_text(json.dumps({
            "label": "cand",
            "checkpoint": ckpt,
            "overall": {"count": al_total, "passed": min(18, al_total)},
        }), encoding="utf-8")
        return gate.load_benchmark_bundle(
            label="b", canary_path=c_p, external450_path=e_p, minif2f_path=m_p, bugres_path=b_p, alien_path=a_p,
        )

    champ = _bundle(tmp_path / "champ", ckpt="tinker://champ")
    # Missing checkpoint rejected unless allow_base=True
    cand_base = _bundle(tmp_path / "cand_base", ckpt=None)
    res_no_base = gate.evaluate_external_promotion_gate(cand_base, champ, min_net_gain_pp=-1.0)
    assert res_no_base["verdict"] == "REJECT"
    assert any("missing_candidate_checkpoints" in r for r in res_no_base["failure_reasons"])

    res_allow_base = gate.evaluate_external_promotion_gate(cand_base, champ, min_net_gain_pp=-1.0, allow_base=True)
    assert res_allow_base["verdict"] == "PROMOTE"

    # Partial task counts rejected (<58 miniF2F, <40 BugRes, <50 AlienLang)
    assert _bundle(tmp_path / "bad_mf", ckpt="tinker://c", mf_total=10)["minif2f"]["valid"] is False
    assert _bundle(tmp_path / "bad_br", ckpt="tinker://c", br_total=20)["bugres"]["valid"] is False
    assert _bundle(tmp_path / "bad_al", ckpt="tinker://c", al_total=25)["alien"]["valid"] is False

    # Size-aware noise tolerance: -2.5 pp (1/40) tolerated on 40-task BugRes, rejected on 58-task miniF2F
    assert gate._metric_max_drop_pp("bugres_direct_exec", 2.0) == 2.5
    assert gate._metric_max_drop_pp("minif2f_direct_1shot", 2.0) == 2.0
    assert gate._metric_max_drop_pp("psb_overall", 2.0) == 3.0
    assert gate._metric_max_drop_pp("engine1_specialize", 2.0) == 2.0

    # Optional tracked PSB (36) and Engine 1 / specialize (77) catch silent drift
    psb_champ = tmp_path / "psb_champ.json"
    psb_cand = tmp_path / "psb_cand.json"
    eng_champ = tmp_path / "eng_champ.json"
    eng_cand = tmp_path / "eng_cand.json"
    psb_champ.write_text(json.dumps({"checkpoint": "tinker://champ", "total": 36, "passed": 15}), encoding="utf-8")
    psb_cand.write_text(json.dumps({"checkpoint": "tinker://cand", "total": 36, "passed": 13}), encoding="utf-8")  # -5.56 pp!
    eng_champ.write_text(json.dumps({"checkpoint": "tinker://champ", "total": 77, "passed": 50}), encoding="utf-8")
    eng_cand.write_text(json.dumps({"checkpoint": "tinker://cand", "total": 77, "passed": 52}), encoding="utf-8")

    champ_opt = gate.load_benchmark_bundle(
        label="champ",
        canary_path=tmp_path / "champ" / "canary.json",
        external450_path=tmp_path / "champ" / "ext.json",
        minif2f_path=tmp_path / "champ" / "mf.json",
        bugres_path=tmp_path / "champ" / "br.json",
        alien_path=tmp_path / "champ" / "al.json",
        psb_path=psb_champ,
        engine1_path=eng_champ,
    )
    cand_opt_paths = _bundle(tmp_path / "cand_opt", ckpt="tinker://cand")
    assert cand_opt_paths["canary"]["valid"]
    cand_opt = gate.load_benchmark_bundle(
        label="cand",
        canary_path=tmp_path / "cand_opt" / "canary.json",
        external450_path=tmp_path / "cand_opt" / "ext.json",
        minif2f_path=tmp_path / "cand_opt" / "mf.json",
        bugres_path=tmp_path / "cand_opt" / "br.json",
        alien_path=tmp_path / "cand_opt" / "al.json",
        psb_path=psb_cand,
        engine1_path=eng_cand,
    )
    res_opt = gate.evaluate_external_promotion_gate(cand_opt, champ_opt, min_net_gain_pp=-10.0)
    assert res_opt["verdict"] == "REJECT"
    assert any("psb_overall" in r for r in res_opt["failure_reasons"])


def test_formal_loop_auto_diag_and_immediate_tool_accept(monkeypatch: pytest.MonkeyPatch) -> None:
    from tinker_multimodal.formal_loop import FormalLoopEnv, format_tool_call

    row = {
        "id": "formal-unit",
        "language": "lean",
        "messages": [{"role": "user", "content": "Prove t."}],
        "task": {
            "language": "lean",
            "targetFile": "T.lean",
            "files": {"T.lean": "theorem t : True := by sorry\n"},
            "contractCheck": {"verbatimContractHeader": "theorem t : True", "contractLines": []},
        },
    }
    env = FormalLoopEnv(row, max_turns=3)

    def _fake_verify(_row, pred, use_olean_cache=True):
        if "trivial" in pred:
            return {"passed": True, "reason": "verified", "contractPreserved": True, "cheatDetected": False, "compilerOk": True, "diagnostic": ""}
        return {"passed": False, "reason": "compiler-or-verifier-failed", "contractPreserved": True, "cheatDetected": False, "compilerOk": False, "diagnostic": "T.lean:1:20: error: unsolved goals"}

    import wave22c_formal_native as w22c
    monkeypatch.setattr(w22c, "verify_formal_repair_prediction", _fake_verify)

    # Turn 1 direct submission fails -> auto-returns diagnostic without ending episode
    r1 = env.step("```lean\ntheorem t : True := by simp\n```")
    assert r1.done is False
    assert r1.passed is False
    assert r1.metrics["auto_diagnostic_feedback"] is True
    assert "unsolved goals" in r1.tool_result["diagnostic"]

    # Turn 2 check_lean passes -> immediately accepted (done=True, submitted_final=True, reward=1.0)
    r2 = env.step(format_tool_call("check_lean", {"lean_code": "theorem t : True := by trivial"}))
    assert r2.done is True
    assert r2.passed is True
    assert r2.reward == 1.0
    assert r2.metrics["submitted_final"] is True


def test_wasm_handover_and_polyglot_pressure_injection() -> None:
    import shutil
    if shutil.which("node") and shutil.which("wat2wasm"):
        script = r"""
import {prepareWasmTask, createWasmSession} from './src/training/tinker-wasm.js';
const wat = '(module (func (export "run") (param i32) (result i32) local.get 0 i32.const 1 i32.add))';
const prepared = await prepareWasmTask({
  id: 'wasm-ho-test',
  family: 'unit',
  language: 'wasm',
  format: 'flat-wat',
  wat,
  entry: 'run',
  args: [41],
  handoverPressureTokens: 2048,
});
const sess = createWasmSession(prepared);
const td = sess.messages.find(m => m.role === 'tool_declare');
if (!td || !td.content.includes('context.handover')) throw new Error('missing context.handover declaration');
const r1 = await sess.step({
  role: 'assistant',
  content: '',
  tool_calls: [{type: 'function', id: 'ho1', function: {name: 'context.handover', arguments: JSON.stringify({state: 'param0=41; next=add 1'})}}],
});
if (!r1.compacted || r1.handoverCount !== 1 || !Array.isArray(r1.compactedMessages)) throw new Error('handover did not compact');
const r2 = await sess.step('{"type":"complete","kind":"return","value":42}', 10);
if (!r2.done || !r2.grade.success || r2.grade.handoverCount !== 1) throw new Error('final completion failed: ' + JSON.stringify(r2.grade));
console.log('WASM_HANDOVER_OK');
"""
        cp = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert cp.returncode == 0, cp.stderr
        assert "WASM_HANDOVER_OK" in cp.stdout

    # polyglot_bench injects handoverPressureTokens into task before bridge.request("start", ...)
    from tinker_js.polyglot_bench import _execute_one_polyglot_task

    seen_start_tasks: list[dict[str, Any]] = []

    class FakeBridge:
        def request(self, op, **kwargs):
            if op == "start":
                seen_start_tasks.append(kwargs["task"])
                return {
                    "sessionId": "s1",
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "run"},
                    ],
                }
            if op == "step":
                return {"done": True, "messages": [], "grade": {"success": True, "reward": 1.0, "reason": "ok"}}
            return {}

    class FakeAdapter:
        def sample(self, messages, max_tokens=64, seed=0):
            return {
                "token_ids": [1, 2],
                "message": {"role": "assistant", "content": '{"type":"complete","kind":"return","value":1}'},
                "complete": True,
                "stop_reason": "stop",
            }

    row = {"id": "p1", "language": "wasm", "task": {"id": "p1", "language": "wasm"}}
    _execute_one_polyglot_task(
        FakeBridge(),
        FakeAdapter(),
        row,
        max_tokens=64,
        max_generated_tokens=256,
        max_turns=2,
        temperature=0.0,
        seed=0,
        handover_pressure_tokens=4096,
    )
    assert seen_start_tasks and seen_start_tasks[0].get("handoverPressureTokens") == 4096
    assert "handoverPressureTokens" not in row["task"]  # original row not mutated


def test_numerical_case_timeout_config_and_clamping() -> None:
    case = {"argv": [], "stdin": "", "expected": {"exit": 0, "stdout": "", "stderr": ""}}
    row = {
        "id": "num-timeout-cfg",
        "prompt": "p",
        "source_cmd": {"language": "python", "entry": "a.py", "build_cmd": [], "run_interface": {"kind": "cli"}},
        "verifier": {
            "kind": "numerical_opt_loop",
            "numerical_opt": {"mode": "visual_residual_debug", "case_timeout_s": 18.0},
            "workspace_files": {"a.py": "print(1)\n"},
            "target_contract": {"language": "python", "entry": "a.py", "build_cmd": [], "run_interface": {"kind": "cli"}},
            "public_cases": [case],
            "private_cases": [case],
        },
    }
    env = NumericalOptLoopEnv(row)
    try:
        assert env.case_timeout_s == 18.0
    finally:
        env.close()

    row["verifier"]["numerical_opt"]["case_timeout_s"] = 999.0
    env2 = NumericalOptLoopEnv(row)
    try:
        assert env2.case_timeout_s == 20.0
    finally:
        env2.close()

