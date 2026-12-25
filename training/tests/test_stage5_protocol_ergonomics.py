"""Unit tests for Stage 5 protocol ergonomics upgrades:
1. Auto-staging `required_source_copies` into `dst://` on `TransformRepoEnv.reset()`
   while still failing if altered or deleted.
2. Auto-grading materialized `dst://` artifacts on turn-budget expiry when valid edits
   were applied (and still failing with `submitted_final=False` when unedited).
3. Bridge `recoverable_truncation_turns` recovery on `stop_reason == "length"`.
"""
from __future__ import annotations

import base64
from pathlib import Path

from tinker_js.runner import rollout
from tinker_multimodal import repo_snapshot
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env


def _make_python_transform_row(tmp_path: Path, *, required_copies: dict[str, str] | None = None):
    empty = tmp_path / "_empty_world"
    empty.mkdir(exist_ok=True)
    empty_sha = repo_snapshot.snapshot(empty)
    return {
        "id": "ergonomics_unit_task",
        "prompt": "Print hello from dst://main.py.",
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": {
                "LICENSE": "MIT License Copyright Test\n",
                "src_main.py": "print('hello')\n",
            },
            "required_source_copies": dict(required_copies or {}),
            "target_contract": {
                "language": "python",
                "entry": "main.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [
                {
                    "stdin": "",
                    "expected": {
                        "exit": 0,
                        "stdout": base64.b64encode(b"hello\n").decode(),
                        "stderr": "",
                        "world_sha256": empty_sha,
                    },
                },
            ],
            "private_cases": [
                {
                    "stdin": "",
                    "expected": {
                        "exit": 0,
                        "stdout": base64.b64encode(b"hello\n").decode(),
                        "stderr": "",
                        "world_sha256": empty_sha,
                    },
                },
            ],
        },
    }


def test_auto_stages_required_source_copies_and_catches_tampering(tmp_path: Path):
    row = _make_python_transform_row(tmp_path, required_copies={"source-notices/LICENSE": "LICENSE"})
    with create_interactive_env(row, artifact_dir=tmp_path / "a1", repo_store=tmp_path / "store", max_turns=4) as env:
        staged = env.workspace_dir / "dst" / "source-notices" / "LICENSE"
        assert staged.is_file()
        assert staged.read_bytes() == b"MIT License Copyright Test\n"
        # Writing ONLY main.py (without manually copying LICENSE) should pass!
        r1 = env.step(format_tool_call("repo.edit", {"edits": [{"file": "dst://main.py", "content": "print('hello')\n"}]}))
        assert r1.tool_result["ok"]
        rt = env.step(format_tool_call("repo.run_test", {}))
        assert rt.tool_result["passed"]
        r2 = env.step("Done.")
        assert r2.done and r2.passed, f"Expected pass with auto-staged LICENSE, got {r2.metrics}"

    # Tampering with the pre-staged notice must still be caught!
    with create_interactive_env(row, artifact_dir=tmp_path / "a2", repo_store=tmp_path / "store", max_turns=4) as env2:
        env2.step(format_tool_call("repo.edit", {"edits": [
            {"file": "dst://main.py", "content": "print('hello')\n"},
            {"file": "dst://source-notices/LICENSE", "content": "tampered"},
        ]}))
        env2.step(format_tool_call("repo.run_test", {}))
        r_bad = env2.step("Done.")
        assert not r_bad.passed
        assert "source-notices/LICENSE" in str(r_bad.metrics.get("reason", ""))


def test_auto_grades_dst_on_turn_limit_only_when_edited(tmp_path: Path):
    row = _make_python_transform_row(tmp_path, required_copies={"LICENSE": "LICENSE"})
    # Case 1: Model edits dst://main.py on Turn 1, then calls repo.run_test on Turn 2 (max_turns=2).
    with create_interactive_env(row, artifact_dir=tmp_path / "t1", repo_store=tmp_path / "store", max_turns=2) as env:
        r1 = env.step(format_tool_call("repo.edit", {"edits": [{"file": "dst://main.py", "content": "print('hello')\n"}]}))
        assert not r1.done
        r2 = env.step(format_tool_call("repo.run_test", {}))
        assert r2.done
        assert r2.passed, f"Expected auto-grade pass on turn limit, got {r2.metrics}"
        assert r2.metrics.get("submitted_final") is True
        assert r2.metrics.get("auto_graded_on_turn_limit") is True

    # Case 2: Model NEVER edits dst:// (only calls repo.list) -> must NOT pass!
    with create_interactive_env(row, artifact_dir=tmp_path / "t2", repo_store=tmp_path / "store", max_turns=2) as env2:
        env2.step(format_tool_call("repo.list", {}))
        r_end = env2.step(format_tool_call("repo.list", {}))
        assert r_end.done
        assert not r_end.passed
        assert r_end.metrics.get("submitted_final") is False


def test_bridge_recoverable_truncation_turns():
    class _FakeBridge:
        def request(self, method: str, **kwargs):
            if method == "start":
                return {"sessionId": "s1", "messages": [{"role": "user", "content": "compute 1+1"}]}
            if method == "step":
                return {"done": True, "messages": [], "grade": {"success": True, "reward": 1.0, "reason": "ok"}}
            if method == "grade":
                return {"success": False, "reward": 0.0, "reason": "unfinished"}
            raise AssertionError(method)

    class _FakeAdapter:
        def __init__(self):
            self.calls = 0

        def sample(self, messages, max_tokens=512, seed=0, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return {
                    "token_ids": [1, 2, 3],
                    "logprobs": [-0.1, -0.1, -0.1],
                    "complete": False,
                    "stop_reason": "length",
                    "message": {"role": "assistant", "content": [{"type": "thinking", "thinking": "long..."}]},
                    "text": "",
                }
            return {
                "token_ids": [4, 5],
                "logprobs": [-0.1, -0.1],
                "complete": True,
                "stop_reason": "stop",
                "message": {"role": "assistant", "content": '{"result": 2}'},
                "text": '{"result": 2}',
            }

    base_cfg = {
        "max_turns": 6,
        "max_tokens": 512,
        "max_generated_tokens": 1000,
        "temperature": 0.0,
        "length_penalty": 0.0,
        "length_scale_tokens": 1000,
    }

    # With recoverable_truncation_turns=2: Turn 1 recovers -> Turn 2 passes!
    ad_ok = _FakeAdapter()
    res_ok = rollout(
        _FakeBridge(),
        ad_ok,
        {"id": "t1"},
        {**base_cfg, "recoverable_truncation_turns": 2},
        0,
    )
    assert res_ok["grade"]["success"] is True
    assert res_ok["grade"]["truncationRecoveries"] == 1
    assert ad_ok.calls == 2

    # With default (0): strict immediate truncated_sample!
    ad_strict = _FakeAdapter()
    res_strict = rollout(_FakeBridge(), ad_strict, {"id": "t1"}, base_cfg, 0)
    assert res_strict["grade"]["success"] is False
    assert res_strict["grade"]["reason"] == "truncated_sample"
    assert ad_strict.calls == 1


def test_dst_json_write_rejects_broken_json_with_actionable_tip(tmp_path: Path):
    row = _make_python_transform_row(tmp_path)
    with create_interactive_env(row, artifact_dir=tmp_path / "j1", repo_store=tmp_path / "store", max_turns=4) as env:
        bad = env.step(
            format_tool_call(
                "repo.edit",
                {"edits": [{"file": "dst://index.ir.json", "content": '{"format":"lm.pseudo/1" "broken":1}'}]},
            )
        )
        assert not bad.tool_result["ok"]
        err = bad.tool_result["error"]
        assert "invalid_json_in_dst://index.ir.json" in err
        assert "json_content" in err
        # Structured json_content succeeds cleanly
        ok = env.step(
            format_tool_call(
                "repo.edit",
                {"edits": [{"file": "dst://index.ir.json", "json_content": {"format": "lm.pseudo/1", "body": []}}]},
            )
        )
        assert ok.tool_result["ok"]


def test_write_file_zero_escape_blocks_and_utf8_previews_and_full_stderr(tmp_path: Path):
    row = _make_python_transform_row(tmp_path, required_copies={"LICENSE": "LICENSE"})
    with create_interactive_env(row, artifact_dir=tmp_path / "wf1", repo_store=tmp_path / "store", max_turns=6) as env:
        # 1. Initial prompt decodes readable UTF-8 stdout preview ("hello\n") instead of raw base64
        prompt_txt = env.messages[0]["content"]
        assert "hello\\n" in prompt_txt
        assert "stdout_prefix_b64" not in prompt_txt

        # 2. Multi-file <write_file> block writes unescaped quotes/backslashes/newlines directly!
        bad_turn = (
            '<write_file path="dst://main.py">\n'
            'import helper\n'
            'raise RuntimeError("UNIQUE_TRACEBACK_SENTINEL_LINE_42")\n'
            '</write_file>\n'
            '<write_file path="dst://helper.py">\n'
            'MSG = "hello"\n'
            '</write_file>'
        )
        r1 = env.step(bad_turn)
        assert r1.tool_result["ok"]
        assert r1.tool_result["edits_applied"] == 2

        # 3. repo.run_test exposes the full Python exception tail in stderr (not truncated at 60 bytes!)
        r_test = env.step(format_tool_call("repo.run_test", {}))
        assert not r_test.tool_result["passed"]
        stderr_diff = r_test.tool_result["public_diff"]["stderr"]
        assert "UNIQUE_TRACEBACK_SENTINEL_LINE_42" in stderr_diff["actual_tail"]

        # 4. Fix via <write_file>, verify with repo.run_test, and pass cleanly!
        r_fix = env.step('<write_file path="dst://main.py">\nimport helper\nprint(helper.MSG)\n</write_file>')
        assert r_fix.tool_result["ok"]
        r_retest = env.step(format_tool_call("repo.run_test", {}))
        assert r_retest.tool_result["passed"]
        r_done = env.step("Done.")
        assert r_done.done and r_done.passed, r_done.metrics

        # 5. Broken <tool_call> JSON gives snippet + <write_file> tip
    with create_interactive_env(row, artifact_dir=tmp_path / "wf2", repo_store=tmp_path / "store", max_turns=4) as env2:
        r_err = env2.step('<tool_call>\n{"name": "repo.edit", "arguments": {"edits": [{"file": "dst://a.py" "content": "x"}]}}\n</tool_call>')
        assert not r_err.tool_result["ok"]
        assert "<write_file" in r_err.tool_result["error"]


def test_write_file_combined_with_run_test_in_same_turn(tmp_path: Path):
    """Regression: <write_file> + <tool_call>repo.run_test in one turn must apply edits BEFORE running tests."""
    row = _make_python_transform_row(tmp_path, required_copies={"LICENSE": "LICENSE"})
    with create_interactive_env(row, artifact_dir=tmp_path / "wf_combo", repo_store=tmp_path / "store", max_turns=4) as env:
        combined_turn = (
            '<write_file path="dst://helper.py">\n'
            'MSG = "hello"\n'
            '</write_file>\n'
            '<write_file path="dst://main.py">\n'
            'import helper\n'
            'print(helper.MSG)\n'
            '</write_file>\n\n'
            + format_tool_call("repo.run_test", {})
        )
        r1 = env.step(combined_turn)
        assert r1.tool_name == "repo.run_test"
        assert r1.tool_result["ok"] is True, r1.tool_result
        assert r1.tool_result["passed"] is True, r1.tool_result
        assert set(r1.tool_result.get("write_file_applied") or []) == {"dst/helper.py", "dst/main.py"}
        r_done = env.step("All tests passed.")
        assert r_done.done and r_done.passed, r_done.metrics
