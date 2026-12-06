"""Unit tests for NoCrutchTransformEnv (training/tinker_multimodal/no_crutch_env.py)."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from tinker_multimodal import repo_snapshot
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.no_crutch_env import (
    KIND,
    NoCrutchTransformEnv,
    create_no_crutch_env,
)


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _make_row(tmp_path: Path, *, include_public: bool = False) -> dict:
    empty_dir = tmp_path / "_empty_world"
    empty_dir.mkdir(exist_ok=True)
    empty_sha = repo_snapshot.snapshot(empty_dir)

    src_py = (
        "import json, sys\n"
        "def run(data):\n"
        "    xs = data['values']\n"
        "    return {'sum': sum(xs), 'max': max(xs) if xs else None, 'count': len(xs)}\n"
        "if __name__ == '__main__':\n"
        "    obj = json.loads(sys.stdin.read())\n"
        "    print(json.dumps(run(obj), sort_keys=True))\n"
    )

    pub_cases = []
    if include_public:
        pub_cases = [
            {
                "argv": [],
                "stdin": _b64('{"values":[101, 202, 303]}\n'),
                "stdout_codec": "json",
                "expected": {
                    "exit": 0,
                    "stdout": _b64('{"count":3,"max":303,"sum":606}\n'),
                    "stderr": "",
                    "world_sha256": empty_sha,
                },
            }
        ]

    priv_cases = [
        {
            "argv": [],
            "stdin": _b64('{"values":[1, 5, -2]}\n'),
            "stdout_codec": "json",
            "expected": {
                "exit": 0,
                "stdout": _b64('{"count":3,"max":5,"sum":4}\n'),
                "stderr": "",
                "world_sha256": empty_sha,
            },
        },
        {
            "argv": [],
            "stdin": _b64('{"values":[]}\n'),
            "stdout_codec": "json",
            "expected": {
                "exit": 0,
                "stdout": _b64('{"count":0,"max":null,"sum":0}\n'),
                "stderr": "",
                "world_sha256": empty_sha,
            },
        },
        {
            "argv": [],
            "stdin": _b64('{"values":[-10, -3, -7]}\n'),
            "stdout_codec": "json",
            "expected": {
                "exit": 0,
                "stdout": _b64('{"count":3,"max":-3,"sum":-20}\n'),
                "stderr": "",
                "world_sha256": empty_sha,
            },
        },
    ]

    return {
        "id": "no_crutch_unit_stats",
        "prompt": (
            "Re-implement the JSON statistics CLI from src://ref.py into dst://main.py. "
            "Read one JSON object with key 'values' (list of ints) from stdin and print JSON "
            "with keys 'sum', 'max' (or null for empty list), and 'count'."
        ),
        "verifier": {
            "kind": KIND,
            "expose_public_cli_worlds": include_public,
            "workspace_files": {
                "LICENSE": "MIT License\n",
                "ref.py": src_py,
            },
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "python",
                "entry": "main.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": pub_cases,
            "private_cases": priv_cases,
        },
    }


def test_withholds_public_and_private_cases_from_prompt(tmp_path: Path):
    row = _make_row(tmp_path, include_public=True)
    with create_no_crutch_env(row, artifact_dir=tmp_path / "a1", repo_store=tmp_path / "store", max_turns=8) as env:
        prompt = env.messages[0]["content"]
        assert "Public examples" not in prompt
        assert "303" not in prompt
        assert "606" not in prompt
        assert "-10" not in prompt
        assert not (env.workspace_dir / "public").exists()
        assert "repo.run_self_test" in prompt
        assert "scratch://self_test.py" in prompt


def test_self_test_catches_bug_then_fix_passes_hidden_private_cases(tmp_path: Path):
    row = _make_row(tmp_path, include_public=False)
    with NoCrutchTransformEnv(row, artifact_dir=tmp_path / "a2", repo_store=tmp_path / "store", max_turns=10) as env:
        # Step 1: Write buggy dst://main.py (crashes on empty list!) using zero-escape <write_file>
        buggy_code = (
            "import json, sys\n"
            "obj = json.loads(sys.stdin.read())\n"
            "xs = obj['values']\n"
            "print(json.dumps({'sum': sum(xs), 'max': max(xs), 'count': len(xs)}))\n"
        )
        r1 = env.step(f'<write_file path="dst://main.py">\n{buggy_code}</write_file>')
        assert r1.tool_result["ok"]

        # Step 2: Author a genuine differential self-test script in scratch://self_test.py
        self_test_code = (
            "import json, os, subprocess, sys\n"
            "src_p = os.path.join(os.environ['SRC_DIR'], 'ref.py')\n"
            "dst_p = os.path.join(os.environ['DST_DIR'], 'main.py')\n"
            "for payload in [{'values': [1, 2, 3]}, {'values': []}, {'values': [-9, -1]}]:\n"
            "    raw = json.dumps(payload)\n"
            "    p_ref = subprocess.run([sys.executable, src_p], input=raw, text=True, capture_output=True, check=True)\n"
            "    p_dst = subprocess.run([sys.executable, dst_p], input=raw, text=True, capture_output=True)\n"
            "    assert p_dst.returncode == 0, f'dst crashed on {payload}: {p_dst.stderr}'\n"
            "    assert json.loads(p_ref.stdout) == json.loads(p_dst.stdout), f'mismatch on {payload}'\n"
            "print('ALL_DIFF_TESTS_PASSED')\n"
        )
        r2 = env.step(f'<write_file path="scratch://self_test.py">\n{self_test_code}</write_file>')
        assert r2.tool_result["ok"]

        # Step 3: Run repo.run_self_test -> catches the empty-list bug!
        r3 = env.step(format_tool_call("repo.run_self_test", {"script": "scratch://self_test.py"}))
        assert r3.tool_result["ok"]
        assert r3.tool_result["self_test_passed"] is False
        assert r3.tool_result["exit_code"] != 0
        assert "ValueError" in r3.tool_result["stderr"] or "dst crashed" in r3.tool_result["stderr"]

        # Step 4: Fix dst://main.py
        fixed_code = (
            "import json, sys\n"
            "obj = json.loads(sys.stdin.read())\n"
            "xs = obj['values']\n"
            "print(json.dumps({'sum': sum(xs), 'max': max(xs) if xs else None, 'count': len(xs)}))\n"
        )
        r4 = env.step(f'<write_file path="dst://main.py">\n{fixed_code}</write_file>')
        assert r4.tool_result["ok"]

        # Step 5: Re-run via repo.run_test alias (auto-detects scratch://self_test.py) -> passes!
        r5 = env.step(format_tool_call("repo.run_test", {}))
        assert r5.tool_result["ok"]
        assert r5.tool_result["self_test_passed"] is True
        assert "ALL_DIFF_TESTS_PASSED" in r5.tool_result["stdout"]
        assert "PUBLIC TESTS PASSED" not in str(r5.tool_result.get("hint", ""))

        # Step 6: Final submission grades strictly against hidden private_cases
        r6 = env.step("Fixed empty-list max handling and verified differentially against src://ref.py.")
        assert r6.done and r6.passed
        assert r6.metrics["self_test_runs"] == 2
        assert r6.metrics["self_test_failed_runs"] == 1
        assert r6.metrics["self_test_passed_runs"] == 1
        assert r6.metrics["self_test_before_final"] is True


def test_negative_control_fails_hidden_cases_even_with_trivial_self_test(tmp_path: Path):
    row = _make_row(tmp_path, include_public=False)
    with NoCrutchTransformEnv(row, artifact_dir=tmp_path / "a3", repo_store=tmp_path / "store", max_turns=6) as env:
        buggy_code = (
            "import json, sys\n"
            "obj = json.loads(sys.stdin.read())\n"
            "xs = obj['values']\n"
            "print(json.dumps({'sum': sum(xs), 'max': 0, 'count': len(xs)}))\n"
        )
        env.step(f'<write_file path="dst://main.py">\n{buggy_code}</write_file>')
        env.step('<write_file path="scratch://self_test.py">\nprint("ok")\n</write_file>')
        st = env.step(format_tool_call("repo.run_self_test", {}))
        assert st.tool_result["self_test_passed"] is True
        fin = env.step("Submitted.")
        assert fin.done
        assert not fin.passed


def test_bwrap_mounts_src_dst_scratch_readonly_and_blocks_traversal(tmp_path: Path):
    row = _make_row(tmp_path, include_public=False)
    with NoCrutchTransformEnv(row, artifact_dir=tmp_path / "a4", repo_store=tmp_path / "store", max_turns=8) as env:
        # Reject running scripts outside scratch://
        bad1 = env.step(format_tool_call("repo.run_self_test", {"script": "src://ref.py"}))
        assert bad1.tool_result["ok"] is False
        assert "self_test_must_be_in_scratch" in bad1.tool_result["error"]

        bad2 = env.step(format_tool_call("repo.run_self_test", {"script": "scratch://../src/ref.py"}))
        assert bad2.tool_result["ok"] is False

        # Verify inside Bubblewrap that /workspace/src, /workspace/dst, /workspace/scratch are read-only while /tmp is writable
        ro_probe = (
            "import os\n"
            "for target in ('/workspace/src/pwn', '/workspace/dst/pwn', '/workspace/scratch/pwn'):\n"
            "    try:\n"
            "        with open(target, 'w') as fh:\n"
            "            fh.write('x')\n"
            "        raise SystemExit(f'WRITABLE:{target}')\n"
            "    except OSError:\n"
            "        pass\n"
            "with open('/tmp/ok.txt', 'w') as fh:\n"
            "    fh.write('writable')\n"
            "print('RO_VERIFIED')\n"
        )
        env.step(f'<write_file path="scratch://check_ro.py">\n{ro_probe}</write_file>')
        r_ro = env.step(format_tool_call("repo.run_self_test", {"script": "scratch://check_ro.py"}))
        assert r_ro.tool_result["ok"] and r_ro.tool_result["self_test_passed"]
        assert "RO_VERIFIED" in r_ro.tool_result["stdout"]


def test_shell_self_test_and_handover_checkpoint_persistence(tmp_path: Path):
    row = _make_row(tmp_path, include_public=False)
    with NoCrutchTransformEnv(row, artifact_dir=tmp_path / "a5", repo_store=tmp_path / "store", max_turns=10) as env:
        fixed_code = (
            "import json, sys\n"
            "obj = json.loads(sys.stdin.read())\n"
            "xs = obj['values']\n"
            "print(json.dumps({'sum': sum(xs), 'max': max(xs) if xs else None, 'count': len(xs)}))\n"
        )
        env.step(f'<write_file path="dst://main.py">\n{fixed_code}</write_file>')
        sh_test = (
            "#!/bin/sh\n"
            "set -eu\n"
            "out=$(printf '{\"values\":[4,9]}' | python3 \"$DST_DIR/main.py\")\n"
            "echo \"$out\" | grep -q '\"sum\": 13'\n"
            "echo 'SH_OK'\n"
        )
        env.step(f'<write_file path="scratch://self_test.sh">\n{sh_test}</write_file>')
        r_sh = env.step(format_tool_call("repo.run_self_test", {"script": "scratch://self_test.sh"}))
        assert r_sh.tool_result["self_test_passed"] is True
        assert "SH_OK" in r_sh.tool_result["stdout"]

        ckpt = env.save_checkpoint()
        r_ho = env.step(format_tool_call("context.handover", {"state": "Phase 1 self-test passed; ready to submit."}))
        assert r_ho.tool_result["ok"]
        assert r_ho.tool_result["self_verify_progress"]["self_test_runs"] == 1

        fin = env.step("Verified via scratch://self_test.sh.")
        assert fin.done and fin.passed

    # Restore checkpoint in a fresh episode and confirm telemetry & files restored cleanly
    with NoCrutchTransformEnv(row, artifact_dir=tmp_path / "a5", repo_store=tmp_path / "store", max_turns=10) as env2:
        env2.restore_checkpoint(ckpt)
        assert env2.self_verify_telemetry()["self_test_runs"] == 1
        assert env2.self_verify_telemetry()["self_test_scripts_used"] == ["scratch://self_test.sh"]
        fin2 = env2.step("Restored from checkpoint and submitting.")
        assert fin2.done and fin2.passed


def test_requires_private_cases(tmp_path: Path):
    row = _make_row(tmp_path, include_public=False)
    row["verifier"]["private_cases"] = []
    with pytest.raises(ValueError, match="private_cases"):
        with NoCrutchTransformEnv(row, artifact_dir=tmp_path / "a6", repo_store=tmp_path / "store"):
            pass
