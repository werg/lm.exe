"""Unit tests for `training/tinker_multimodal/free_pseudo_spec_env.py`."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import tempfile

import pytest

from tinker_multimodal.encoder_downstream import ExecutorReply
from tinker_multimodal.free_pseudo_spec_env import (
    FreePseudoRoundTripEvaluator,
    FreePseudoSpecEnv,
    audit_free_pseudo_artifact,
    audit_pair_spec_invariance,
    audit_pseudocode_patch_delta,
    audit_spec_bridge_row,
    compute_source_fingerprints,
)
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.repo_snapshot import snapshot


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _empty_world_sha() -> str:
    with tempfile.TemporaryDirectory() as td:
        return snapshot(Path(td))


SAMPLE_MULTI_FILE_SRC = {
    "lib/parser.py": (
        "def parse_header_directives(raw_header_value):\n"
        "    directives = {}\n"
        "    if not raw_header_value:\n"
        "        return directives\n"
        "    for segment in raw_header_value.split(','):\n"
        "        cleaned = segment.strip()\n"
        "        if not cleaned:\n"
        "            continue\n"
        "        if '=' in cleaned:\n"
        "            key, value = cleaned.split('=', 1)\n"
        "            directives[key.strip().lower()] = value.strip().strip('\"')\n"
        "        else:\n"
        "            directives[cleaned.lower()] = True\n"
        "    return directives\n"
    ),
    "lib/validator.py": (
        "from .parser import parse_header_directives\n\n"
        "def is_response_fresh(request_headers, response_headers):\n"
        "    req_cc = parse_header_directives(request_headers.get('cache-control', ''))\n"
        "    if req_cc.get('no-cache'):\n"
        "        return False\n"
        "    inm = request_headers.get('if-none-match')\n"
        "    etag = response_headers.get('etag')\n"
        "    if inm and etag:\n"
        "        if inm.strip() == '*':\n"
        "            return True\n"
        "        candidates = [tag.strip() for tag in inm.split(',') if tag.strip()]\n"
        "        norm_etag = etag.strip().removeprefix('W/')\n"
        "        return any(c.removeprefix('W/') == norm_etag for c in candidates)\n"
        "    return False\n"
    ),
    "LICENSE": "MIT License\nPermission is hereby granted, free of charge.\n",
}

CONCISE_FREE_PSEUDO = """MODULE: http_freshness_validator
CONTRACT:
- Inputs: request_headers map, response_headers map (lowercase keys).
- Output: boolean freshness decision per RFC 7232 / 7234 subset.
- Invariant: request Cache-Control `no-cache` always forces stale (False).

PROCEDURE parse_directives(raw):
  SPLIT raw on comma; trim each token; lowercase keys.
  IF token contains '=': map key -> unquoted value; ELSE map key -> True.
  RETURN directive table.

PROCEDURE check_fresh(req, res):
  IF parse_directives(req['cache-control']) has 'no-cache': RETURN False.
  WHEN req has 'if-none-match' AND res has 'etag':
    IF if-none-match == '*': RETURN True.
    NORMALIZE weak prefix 'W/' on both sides; RETURN True IF any candidate matches res etag.
  RETURN False.

EDGE_CASES:
- Empty headers or missing ETag -> False.
"""


def test_audit_free_pseudo_accepts_compressed_and_rejects_verbatim_copy():
    fp = compute_source_fingerprints(SAMPLE_MULTI_FILE_SRC)
    good = audit_free_pseudo_artifact(CONCISE_FREE_PSEUDO, fp)
    assert good["passed"], good
    assert good["compression_ratio"] < 0.80
    assert good["line_copy_ratio"] <= 0.25
    assert good["compression_bonus"] > 0.0

    # Verbatim source copy must be REJECTED
    verbatim = (
        "MODULE: verbatim\nCONTRACT: copy\nPROCEDURE is_response_fresh:\n"
        + SAMPLE_MULTI_FILE_SRC["lib/parser.py"]
        + "\n"
        + SAMPLE_MULTI_FILE_SRC["lib/validator.py"]
    )
    bad_copy = audit_free_pseudo_artifact(verbatim, fp)
    assert not bad_copy["passed"]
    assert any(
        r.startswith(("insufficient_compression", "verbatim_line_copy", "verbatim_shingle_copy"))
        for r in bad_copy["reasons"]
    )

    # Raw code fence dump must be REJECTED
    fenced = CONCISE_FREE_PSEUDO + "\n```python\ndef foo(): return 1\n```\n"
    bad_fence = audit_free_pseudo_artifact(fenced, fp)
    assert not bad_fence["passed"]
    assert "raw_source_code_fence_detected" in bad_fence["reasons"]

    # Missing CONTRACT/PROCEDURE must be REJECTED
    stub = "MODULE: tiny\nJust a short sentence with no contract or procedure."
    bad_stub = audit_free_pseudo_artifact(stub, fp)
    assert not bad_stub["passed"]
    assert "missing_section:contract" in bad_stub["reasons"]


def test_audit_pseudocode_patch_delta():
    fp = compute_source_fingerprints(SAMPLE_MULTI_FILE_SRC)
    good_delta = """ROOT_CAUSE:
- Weak ETag comparison fails when whitespace surrounds the W/ prefix in comma-separated If-None-Match entries.

DELTA:
- In check_fresh, trim each candidate token BEFORE removing leading 'W/' and compare against trimmed normalized response ETag.
- IF If-None-Match is '*', MUST return True regardless of ETag quoting.

INVARIANTS:
- Cache-Control 'no-cache' MUST still short-circuit to False before ETag evaluation.
- Existing strong ETag matches MUST remain unchanged.
"""
    res = audit_pseudocode_patch_delta(good_delta, fp)
    assert res["passed"], res

    bad_delta = "Just change line 12 to fix the bug."
    res_bad = audit_pseudocode_patch_delta(bad_delta, fp)
    assert not res_bad["passed"]
    assert "missing_section:root_cause" in res_bad["reasons"]


def test_free_pseudo_roundtrip_neural_apply_hook():
    row = {
        "id": "test-neural-apply-hook",
        "source_entry": "lib/validator.py",
        "verifier": {
            "workspace_files": SAMPLE_MULTI_FILE_SRC,
            "neural_apply_cases": [
                {
                    "fixture": {
                        "world": [],
                        "calls": [{"export": "is_response_fresh", "args": [{"if-none-match": '"abc"'}, {"etag": '"abc"'}]}],
                    },
                    "observable": {"calls": [{"return": True}], "world": [], "root_mode": 448},
                }
            ],
        },
    }
    expected_json = json.dumps({"calls": [{"return": True}], "world": [], "root_mode": 448}, separators=(",", ":"))

    def good_exec(prompt_text: str) -> ExecutorReply:
        # Shorter output on lm.pseudo/free than on source-language
        out_toks = 12 if "lm.pseudo/free" in prompt_text else 30
        return ExecutorReply(expected_json, input_tokens=100, output_tokens=out_toks, status="ok")

    def good_anchor(_prompt_text: str) -> ExecutorReply:
        return ExecutorReply(expected_json, input_tokens=100, output_tokens=14, status="ok")

    def bad_anchor(_prompt_text: str) -> ExecutorReply:
        wrong = json.dumps({"calls": [{"return": False}], "world": [], "root_mode": 448})
        return ExecutorReply(wrong, input_tokens=100, output_tokens=14, status="ok")

    ev_ok = FreePseudoRoundTripEvaluator(row, executor=("exec-v1", good_exec), anchor=("anchor-v1", good_anchor))
    res_ok = ev_ok.run_neural_apply({"spec.pseudo": CONCISE_FREE_PSEUDO})
    assert res_ok["status"] == "evaluated"
    assert res_ok["passed"] is True
    assert res_ok["performance"]["bonus"] > 0.0

    ev_bad = FreePseudoRoundTripEvaluator(row, executor=("exec-v1", good_exec), anchor=("anchor-v1", bad_anchor))
    res_bad = ev_bad.run_neural_apply({"spec.pseudo": CONCISE_FREE_PSEUDO})
    assert res_bad["status"] == "evaluated"
    assert res_bad["passed"] is False

    ev_same = FreePseudoRoundTripEvaluator(row, executor=("same", good_exec), anchor=("same", good_anchor))
    with pytest.raises(ValueError, match="independent frozen executor identities"):
        ev_same.run_neural_apply({"spec.pseudo": CONCISE_FREE_PSEUDO})


def test_free_pseudo_spec_env_mode_distill_and_patch_live_bubblewrap():
    empty_sha = _empty_world_sha()

    # 1. Mode: codebase_to_free_pseudo
    driver_py = (
        "import json, sys\n"
        "from roundtrip import check_fresh\n"
        "data = json.loads(sys.stdin.read())\n"
        "print(json.dumps({'fresh': check_fresh(data['req'], data['res'])}))\n"
    )
    roundtrip_good = (
        "def check_fresh(req, res):\n"
        "    cc = req.get('cache-control', '')\n"
        "    if 'no-cache' in cc.lower(): return False\n"
        "    inm, etag = req.get('if-none-match', ''), res.get('etag', '')\n"
        "    if not inm or not etag: return False\n"
        "    if inm.strip() == '*': return True\n"
        "    norm = etag.strip().removeprefix('W/')\n"
        "    return any(x.strip().removeprefix('W/') == norm for x in inm.split(','))\n"
    )
    pub_case = {
        "argv": [],
        "stdin": _b64(json.dumps({"req": {"if-none-match": 'W/"v1"'}, "res": {"etag": '"v1"'}})),
        "stdout_codec": "json",
        "expected": {"exit": 0, "stdout": _b64('{"fresh":true}\n'), "stderr": "", "world_sha256": empty_sha},
    }
    priv_case = {
        "argv": [],
        "stdin": _b64(json.dumps({"req": {"cache-control": "no-cache", "if-none-match": "*"}, "res": {"etag": '"v1"'}})),
        "stdout_codec": "json",
        "expected": {"exit": 0, "stdout": _b64('{"fresh":false}\n'), "stderr": "", "world_sha256": empty_sha},
    }
    row_distill = {
        "id": "unit-distill-1",
        "frontier_s2_mode": "codebase_to_free_pseudo",
        "prompt": "Distill src:// into concise dst://spec.pseudo and dst://roundtrip.py.",
        "verifier": {
            "kind": "repo_transform_cli",
            "frontier_s2_mode": "codebase_to_free_pseudo",
            "workspace_files": SAMPLE_MULTI_FILE_SRC,
            "target_starter_files": {"driver.py": driver_py},
            "target_edit_files": ["spec.pseudo", "roundtrip.py", "LICENSE"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "python",
                "entry": "driver.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["cli"]},
            },
            "public_cases": [pub_case],
            "private_cases": [priv_case],
        },
    }

    with tempfile.TemporaryDirectory() as td:
        with FreePseudoSpecEnv(row_distill, artifact_dir=Path(td), max_turns=10) as env:
            env.step(format_tool_call("repo.edit", {"edits": [
                {"file": "dst://LICENSE", "copy_from": "src://LICENSE"},
                {"file": "dst://spec.pseudo", "content": CONCISE_FREE_PSEUDO},
                {"file": "dst://roundtrip.py", "content": roundtrip_good},
            ]}))
            t_res = env.step(format_tool_call("repo.run_test", {}))
            assert t_res.tool_result["passed"] is True
            assert t_res.tool_result["free_pseudo_audit"]["passed"] is True
            f_res = env.step("Submit verified distillation.")
            assert f_res.passed is True
            assert f_res.reward > 1.0  # includes compression bonus

        # Negative: verbatim copy in dst://spec.pseudo must FAIL even if roundtrip.py works!
        with FreePseudoSpecEnv(row_distill, artifact_dir=Path(td), max_turns=10) as env_neg:
            verbatim = (
                "MODULE: copy\nCONTRACT: copy\nPROCEDURE x:\n"
                + SAMPLE_MULTI_FILE_SRC["lib/parser.py"]
                + SAMPLE_MULTI_FILE_SRC["lib/validator.py"]
            )
            env_neg.step(format_tool_call("repo.edit", {"edits": [
                {"file": "dst://LICENSE", "copy_from": "src://LICENSE"},
                {"file": "dst://spec.pseudo", "content": verbatim},
                {"file": "dst://roundtrip.py", "content": roundtrip_good},
            ]}))
            env_neg.step(format_tool_call("repo.run_test", {}))
            f_neg = env_neg.step("Submit verbatim copy.")
            assert f_neg.passed is False
            assert "free_pseudo_audit_failed" in str(f_neg.metrics.get("reason"))

    # 2. Mode: pseudocode_first_patch
    row_patch = {
        "id": "unit-patch-1",
        "frontier_s2_mode": "pseudocode_first_patch",
        "prompt": "Write scratch://fix.pseudo first, then patch dst://roundtrip.py.",
        "verifier": {
            "kind": "repo_transform_cli",
            "frontier_s2_mode": "pseudocode_first_patch",
            "workspace_files": SAMPLE_MULTI_FILE_SRC,
            "target_starter_files": {"driver.py": driver_py},
            "target_edit_files": ["roundtrip.py", "LICENSE"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "python",
                "entry": "driver.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["cli"]},
            },
            "public_cases": [pub_case],
            "private_cases": [priv_case],
        },
    }
    good_delta = (
        "ROOT_CAUSE:\n- Missing weak ETag prefix stripping before comparison.\n\n"
        "DELTA:\n- Strip 'W/' from trimmed candidate and response ETag; IF 'no-cache' RETURN False.\n\n"
        "INVARIANTS:\n- Strong ETags and '*' wildcard MUST continue to match.\n"
    )
    with tempfile.TemporaryDirectory() as td:
        # Gold: scratch://fix.pseudo BEFORE dst://roundtrip.py -> PASS
        with FreePseudoSpecEnv(row_patch, artifact_dir=Path(td), max_turns=10) as env:
            env.step(format_tool_call("repo.edit", {"edits": [
                {"file": "scratch://fix.pseudo", "content": good_delta},
            ]}))
            env.step(format_tool_call("repo.read", {"path": "scratch://fix.pseudo", "mode": "file"}))
            env.step(format_tool_call("repo.edit", {"edits": [
                {"file": "dst://LICENSE", "copy_from": "src://LICENSE"},
                {"file": "dst://roundtrip.py", "content": roundtrip_good},
            ]}))
            env.step(format_tool_call("repo.run_test", {}))
            f_res = env.step("Submit verified patch.")
            assert f_res.passed is True
            assert f_res.metrics["scratch_writes"] >= 1
            assert f_res.metrics["scratch_reads"] >= 1

        # Negative: editing dst:// BEFORE scratch://fix.pseudo -> REJECT
        with FreePseudoSpecEnv(row_patch, artifact_dir=Path(td), max_turns=10) as env_late:
            env_late.step(format_tool_call("repo.edit", {"edits": [
                {"file": "dst://LICENSE", "copy_from": "src://LICENSE"},
                {"file": "dst://roundtrip.py", "content": roundtrip_good},
            ]}))
            env_late.step(format_tool_call("repo.edit", {"edits": [
                {"file": "scratch://fix.pseudo", "content": good_delta},
            ]}))
            env_late.step(format_tool_call("repo.run_test", {}))
            f_late = env_late.step("Submit late scratch.")
            assert f_late.passed is False
            assert f_late.metrics.get("reason") == "pseudocode_not_written_before_dst_patch"


def test_audit_spec_bridge_row_and_pair_invariance():
    spec_text = (
        "### Task Specification\n"
        "Read the INI configuration file at /work/app.ini, check environment variable APP_ENV, "
        "fetch /v1/config from the API endpoint, and write the merged summary JSON to /work/out.json.\n"
    )
    row_a = {
        "id": "spec-bridge-a",
        "language": "c",
        "task": {
            "language": "c",
            "source": "int main(int argc, char **argv) { FILE *fp = fopen(\"/work/app.ini\", \"r\"); return 0; }\n",
            "expectedCli": {"exitCode": 0, "stdout": "ok-a\n", "stderr": ""},
            "expectedFinalWorld": {"fs": {"/work/out.json": "{\"a\":1}"}},
            "fixture": {"calls": [{"operation": "fs.writeText", "arguments": ["/work/out.json", "{\"a\":1}"]}]},
        },
        "metadata": {"specHash": "abc123"},
        "messages": [
            {"role": "system", "content": "Execute the specification directly."},
            {"role": "tool_declare", "content": json.dumps([{"type": "function", "function": {"name": "fs.writeText"}}])},
            {"role": "user", "content": spec_text},
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "Write output."}],
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "fs.writeText", "arguments": "{}"}}],
            },
        ],
    }
    row_b = {
        **row_a,
        "id": "spec-bridge-b",
        "task": {
            **row_a["task"],
            "expectedCli": {"exitCode": 0, "stdout": "ok-b\n", "stderr": ""},
            "expectedFinalWorld": {"fs": {"/work/out.json": "{\"a\":2}"}},
            "fixture": {"calls": [{"operation": "fs.writeText", "arguments": ["/work/out.json", "{\"a\":2}"]}]},
        },
    }
    assert audit_spec_bridge_row(row_a)["passed"] is True
    inv = audit_pair_spec_invariance(row_a, row_b)
    assert inv["passed"] is True

    # Declaring code.load must fail audit
    bad_row = {
        **row_a,
        "messages": [
            row_a["messages"][0],
            {"role": "tool_declare", "content": json.dumps([{"type": "function", "function": {"name": "code.load"}}])},
            row_a["messages"][2],
            row_a["messages"][3],
        ],
    }
    bad_res = audit_spec_bridge_row(bad_row)
    assert not bad_res["passed"]
    assert any("code_browse_tools_declared" in r for r in bad_res["reasons"])


def test_free_pseudo_reset_export_hint_and_public_neural_diff():
    from tinker_multimodal.encoder_downstream import ExecutorReply

    row = {
        "id": "unit-distill-neural-hint",
        "frontier_s2_mode": "codebase_to_free_pseudo",
        "prompt": "Distill src:// into dst://spec.pseudo and dst://roundtrip.py.",
        "verifier": {
            "kind": "repo_transform_cli",
            "frontier_s2_mode": "codebase_to_free_pseudo",
            "workspace_files": SAMPLE_MULTI_FILE_SRC,
            "target_starter_files": {"driver.py": "print('{}')\n"},
            "target_edit_files": ["spec.pseudo", "roundtrip.py", "LICENSE"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "python",
                "entry": "driver.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["cli"]},
            },
            "public_cases": [{"argv": [], "stdin": "", "expected": {"exit": 0, "stdout": "{}\n", "stderr": "", "world_sha256": ""}}],
            "private_cases": [{"argv": [], "stdin": "", "expected": {"exit": 0, "stdout": "{}\n", "stderr": "", "world_sha256": ""}}],
            "neural_apply_cases": [
                {
                    "fixture": {"world": [], "calls": [{"export": "run_case", "args": [{"op": "count"}]}]},
                    "observable": {"calls": [{"return": {"count": 6}}], "world": [], "root_mode": 448},
                },
                {
                    "fixture": {"world": [], "calls": [{"export": "run_case", "args": [{"op": "num_chars"}]}]},
                    "observable": {"calls": [{"return": {"count": 8}}], "world": [], "root_mode": 448},
                },
            ],
        },
    }

    calls_seen = {"n": 0}

    def _wrong_exec(_prompt: str):
        calls_seen["n"] += 1
        return ExecutorReply(text='{"calls":[{"return":6}],"world":[]}', input_tokens=10, output_tokens=5, status="ok")

    with tempfile.TemporaryDirectory() as td:
        with FreePseudoSpecEnv(
            row,
            artifact_dir=Path(td),
            max_turns=8,
            neural_executor=("exec-a", _wrong_exec),
            neural_anchor=("exec-b", _wrong_exec),
        ) as env:
            obs = env.reset()
            obs_text = obs[-1]["content"] if isinstance(obs, list) else obs
            assert "['run_case']" in obs_text
            assert "PROCEDURE run_case" in obs_text
            assert "[Execution Budget Guidance]" in obs_text

            # Failing audit skips neural_apply completely (saves sampler calls)
            env.step(format_tool_call("repo.edit", {"edits": [{"file": "dst://spec.pseudo", "content": "too short"}]}))
            r_bad = env.step(format_tool_call("repo.run_test", {}))
            assert r_bad.tool_result["neural_apply"]["status"] == "skipped_audit_failed"
            assert calls_seen["n"] == 0

            # Passing audit with public_feedback=True returns public_diff; private omits public_diff
            ev = env.roundtrip_evaluator
            pub = ev.run_neural_apply({"spec.pseudo": CONCISE_FREE_PSEUDO}, public_feedback=True)
            assert pub["passed"] is False
            assert pub["public_diff"]["invoked_calls"][0]["export"] == "run_case"
            assert pub["public_diff"]["expected_calls"] == [{"return": {"count": 6}}]
            priv = ev.run_neural_apply({"spec.pseudo": CONCISE_FREE_PSEUDO}, public_feedback=False)
            assert priv["passed"] is False
            assert "public_diff" not in priv
