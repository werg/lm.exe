"""Comprehensive unit & disk-reload integration tests for Wave 17 (`4-Stage Promptable Software Stack`)
and Held-Out `PromptableSoftwareBench`.

Covers:
  1. `FreePseudoSpecEnv` `description_to_pseudo_to_exec` routing, strict zero-source-leakage audit,
     OPSD `<hidden_source>` teacher message construction (including `likelihood_opsd_rl` dispatch),
     and dual-arm `FreeEvaluator` reward scoring (offline deterministic + dual-arm neural).
  2. 100% disk-reload GOLD PASS & NEG REJECT across all 48 real-OSS packages / all 4 linked views
     (`17A`, `17B`, `17C-single`, `17C-bridge` + `context.handover`, `17D`).
  3. 5-axis global zero-leakage audit & 0 train/held-out overlap across all 48 packages.
  4. `max_top_line <= 2` and `< 6,500` chars on every row of `opsd_desc_to_pseudo_train.jsonl`.
  5. Stage 12–14 config wiring, `eval-stage5-operators.py`, `eval-promptable-software-bench.py`,
     and `_collect_held_out_ids()` blocking all 12 held-out `PromptableSoftwareBench` packages!
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.likelihood_opsd_rl import build_privileged_hint_text  # noqa: E402
from tinker_multimodal.encoder_downstream import ExecutorReply, package_inputs  # noqa: E402
from tinker_multimodal.free_pseudo_spec_env import (  # noqa: E402
    FREE_PSEUDO_LANGUAGE,
    FRONTIER_S2_MODES,
    FreePseudoSpecEnv,
    audit_description_no_source_leakage,
    audit_description_to_pseudo_row,
    build_description_to_pseudo_opsd_teacher_messages,
    compute_source_fingerprints,
    is_description_to_pseudo_opsd_row,
)
from tinker_multimodal.large_repo_env import format_tool_call  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env  # noqa: E402


TRAIN_DIR = REPO_ROOT / "runs/stage12-wave17-promptable-software"
BENCH_DIR = REPO_ROOT / "runs/promptable-software-bench"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


# ---------------------------------------------------------------------------
# 1. Unit tests for Part 1 harness & OPSD teacher support
# ---------------------------------------------------------------------------

def test_description_to_pseudo_to_exec_routing_leak_guard_and_dual_arm_scoring(tmp_path):
    assert "description_to_pseudo_to_exec" in FRONTIER_S2_MODES

    hidden_src = {
        "src/limiter.py": (
            "class TokenBucket:\n"
            "    def __init__(self, cap, refill):\n"
            "        self.cap = cap\n"
            "        self.tokens = cap\n"
            "        self.refill = refill\n"
            "    def allow(self, cost):\n"
            "        if self.tokens >= cost:\n"
            "            self.tokens -= cost\n"
            "            return True\n"
            "        return False\n"
        )
    }
    fp = compute_source_fingerprints(hidden_src)
    desc = (
        "# Token Bucket Rate Limiter\n\n"
        "Maintain a bucket starting at full capacity `cap`. On each request of weight `cost`, "
        "deduct `cost` and allow if sufficient tokens remain; otherwise reject without deducting.\n"
    )
    pseudo_ok = (
        "MODULE: token_bucket_limiter\n"
        "CONTRACT:\n"
        "- Inputs: {cap: int, costs: list[int]}.\n"
        "- Output: list[bool] allow decisions.\n"
        "PROCEDURE evaluate_requests(cap, costs):\n"
        "  SET avail = cap; SET out = [].\n"
        "  FOR each c IN costs:\n"
        "    IF avail >= c: DECREMENT avail BY c; APPEND true TO out.\n"
        "    ELSE: APPEND false TO out.\n"
        "  RETURN out.\n"
        "EDGE_CASES:\n"
        "- Rejected requests leave remaining balance unchanged.\n"
    )
    pub_case = {
        "fixture": {"world": [], "calls": [{"export": "run_case", "args": [{"cap": 5, "costs": [3, 3, 2]}]}]},
        "observable": {"calls": [{"return": [True, False, True]}], "world": [], "root_mode": 448},
    }
    priv_case = {
        "fixture": {"world": [], "calls": [{"export": "run_case", "args": [{"cap": 2, "costs": [2, 1]}]}]},
        "observable": {"calls": [{"return": [True, False]}], "world": [], "root_mode": 448},
    }
    row = {
        "id": "unit-desc-to-pseudo-e2e",
        "frontier_s2_mode": "description_to_pseudo_to_exec",
        "hidden_source_files": hidden_src,
        "prompt": "Read src://SPEC.md and write concise lm.pseudo/free to dst://spec.pseudo.",
        "verifier": {
            "kind": "repo_transform_cli",
            "frontier_s2_mode": "description_to_pseudo_to_exec",
            "workspace_files": {"SPEC.md": desc, "LICENSE": "MIT\n"},
            "target_edit_files": ["LICENSE", "spec.pseudo"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "source_fingerprints": fp,
            "free_pseudo_contract": {
                "pseudo_entry": "spec.pseudo",
                "max_compression_ratio": 2.5,
                "min_bytes": 160,
                "require_edge_cases": True,
                "required_contract_terms": ["evaluate_requests", "avail", "cap"],
            },
            "target_contract": {
                "language": FREE_PSEUDO_LANGUAGE,
                "entry": "spec.pseudo",
                "build_cmd": [],
                "run_interface": {"kind": "pseudo_apply", "exports": ["commonjs"]},
            },
            "public_cases": [pub_case],
            "private_cases": [priv_case],
        },
    }

    assert classify_interactive_env(row) == "large_repo_loop"
    assert audit_description_no_source_leakage(desc, fp)["passed"] is True
    assert audit_description_to_pseudo_row(row)["passed"] is True
    assert is_description_to_pseudo_opsd_row(row) is True

    # Source leakage in workspace_files MUST raise on reset() and fail audit
    leaked_row = json.loads(json.dumps(row))
    leaked_row["verifier"]["workspace_files"]["src/limiter.py"] = hidden_src["src/limiter.py"]
    assert audit_description_to_pseudo_row(leaked_row)["passed"] is False
    with pytest.raises(ValueError, match="forbids source code in src://"):
        FreePseudoSpecEnv(leaked_row, repo_store=tmp_path / "store")

    # OPSD teacher messages receive <hidden_source> while student messages stay clean
    student_msgs = [{"role": "user", "content": desc}]
    teacher_msgs = build_description_to_pseudo_opsd_teacher_messages(student_msgs, row)
    assert "<hidden_source>" in teacher_msgs[0]["content"]
    assert "class TokenBucket:" in teacher_msgs[0]["content"]
    assert "<hidden_source>" not in student_msgs[0]["content"]
    hint_txt = build_privileged_hint_text(student_msgs, turn_msg_index=0, row=row)
    assert "<hidden_source>" in hint_txt and "class TokenBucket:" in hint_txt

    # Routing via create_interactive_env -> FreePseudoSpecEnv + dual-arm neural scoring
    obs_map = {
        json.dumps(package_inputs(c["fixture"]), ensure_ascii=True, separators=(",", ":")): json.dumps(
            c["observable"], separators=(",", ":")
        )
        for c in (pub_case, priv_case)
    }

    def _mk_arm(ident: str, *, wrong: bool = False):
        def _fn(prompt_text: str) -> ExecutorReply:
            if wrong:
                return ExecutorReply(
                    json.dumps({"calls": [{"return": [False]}], "world": [], "root_mode": 448}),
                    input_tokens=80,
                    output_tokens=15,
                    status="ok",
                )
            for k, v in obs_map.items():
                if k in prompt_text:
                    toks = 12 if FREE_PSEUDO_LANGUAGE in prompt_text else 28
                    return ExecutorReply(v, input_tokens=80, output_tokens=toks, status="ok")
            return ExecutorReply("{}", input_tokens=80, output_tokens=10, status="ok")
        return (ident, _fn)

    env = create_interactive_env(
        row,
        repo_store=tmp_path / "store",
        neural_executor=_mk_arm("futamura-exec-a"),
        neural_anchor=_mk_arm("futamura-anchor-b"),
    )
    assert type(env) is FreePseudoSpecEnv
    with env:
        env.reset()
        r1 = env.step(format_tool_call("repo.edit", {"edits": [{"file": "dst://spec.pseudo", "content": pseudo_ok}]}))
        assert not r1.done and r1.tool_result["ok"]
        r2 = env.step("Submit spec.pseudo")
        assert r2.done and r2.passed
        assert r2.metrics["verification_mode"] == "neural_e2e"
        assert r2.metrics["verified_cases"] == 2
        assert r2.metrics["score"] >= 1.0

    # Anchor semantic mismatch MUST fail
    with FreePseudoSpecEnv(
        row,
        repo_store=tmp_path / "store",
        neural_executor=_mk_arm("futamura-exec-a"),
        neural_anchor=_mk_arm("futamura-anchor-b", wrong=True),
    ) as bad_arm_env:
        bad_arm_env.reset()
        bad_arm_env.step(format_tool_call("repo.edit", {"edits": [{"file": "dst://spec.pseudo", "content": pseudo_ok}]}))
        r_bad = bad_arm_env.step("Submit")
        assert r_bad.done and not r_bad.passed


# ---------------------------------------------------------------------------
# 2. Disk-reload verification of all 48 real-OSS packages / all 4 views
# ---------------------------------------------------------------------------

def test_wave17_and_promptable_software_bench_disk_reload_100pct():
    assert (TRAIN_DIR / "warmup_codebase_to_pseudo_train.jsonl").is_file()
    assert (TRAIN_DIR / "opsd_desc_to_pseudo_train.jsonl").is_file()
    assert (TRAIN_DIR / "pseudo_codebase_exec_single_train.jsonl").is_file()
    assert (TRAIN_DIR / "pseudo_codebase_exec_bridge_train.jsonl").is_file()
    assert (TRAIN_DIR / "e2e_desc_to_pseudo_exec_train.jsonl").is_file()
    assert (BENCH_DIR / "promptable_software_bench.jsonl").is_file()

    # Load build script's verify_disk_reload directly for full 48-pkg 4-view + 5-axis global leak audit
    spec = importlib.util.spec_from_file_location(
        "build_wave17", REPO_ROOT / "tools/build-wave17-promptable-software.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    from stage17_wave17_common import load_wave17_leakage_index

    global_index = load_wave17_leakage_index()
    report = mod.verify_disk_reload(TRAIN_DIR, BENCH_DIR, global_index)
    assert report["passed"] is True
    assert report["global_5axis_zero_leakage"]["passed"] is True
    assert report["train_bench_overlap"] == {
        "package_overlap": 0,
        "repo_overlap": 0,
        "commit_sha_overlap": 0,
        "task_id_overlap": 0,
    }
    assert report["opsd_hygiene"]["max_top_line"] <= 2
    assert report["opsd_hygiene"]["max_assistant_chars"] < 6500
    assert report["gold_pass_counts"] == {
        "17A_train": 36,
        "17B_train": 36,
        "17C_bridge_train": 12,
        "17C_single_train": 24,
        "17D_train": 36,
        "bench_17A": 12,
        "bench_17C_bridge": 4,
        "bench_17C_single": 8,
        "bench_17D": 12,
    }
    assert report["neg_reject_counts"] == report["gold_pass_counts"]


# ---------------------------------------------------------------------------
# 3. Config wiring, Eval Panel, Bench Evaluator & Prefix-Repair Holdout Guard
# ---------------------------------------------------------------------------

def test_wave17_wired_into_stages_12_to_14_eval_and_prefix_repair():
    cfg_specs = [
        ("training/configs/inkling-v17-stage12-copyleft-giants-rl.json", 14, 16, 14, 14, None),
        ("training/configs/inkling-v17-stage13-faster-than-classical-rl.json", 10, 14, 14, 14, 14),
        ("training/configs/inkling-v17-stage14-closing-consolidation-rl.json", 8, 12, 14, 14, 16),
    ]
    for rel, rep_17a, rep_17b, rep_17cs, rep_17cb, rep_17d in cfg_specs:
        cfg = json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))
        vloop = {s["name"]: s for s in cfg["visual_loop_sources"]}
        ll = {s["name"]: s for s in cfg["likelihood_rl_sources"]}
        single = {s["name"]: s for s in cfg["single_turn_sources"]}
        bridge = {s["name"]: s for s in cfg["bridge_sources"]}

        assert vloop["stage17_wave17a_warmup_codebase_to_pseudo"]["repeat"] == rep_17a
        assert ll["stage17_wave17b_opsd_desc_to_pseudo"]["repeat"] == rep_17b
        assert single["stage17_wave17c_pseudo_codebase_exec_single"]["repeat"] == rep_17cs
        assert bridge["stage17_wave17c_pseudo_codebase_exec_bridge"]["repeat"] == rep_17cb
        assert bridge["wave27b_spec_to_exec"]["repeat"] == 4
        assert bridge["wave21_spec_to_exec"]["repeat"] == 4
        assert ll["wave27b_spec_to_exec_ll"]["repeat"] == 4
        assert ll["wave21_spec_to_exec_ll"]["repeat"] == 4
        if rep_17d is None:
            assert "stage17_wave17d_e2e_desc_to_pseudo_exec" not in vloop
        else:
            assert vloop["stage17_wave17d_e2e_desc_to_pseudo_exec"]["repeat"] == rep_17d
        # Every referenced Wave 17 & spec-to-exec path exists on disk!
        for src_name, src_obj in (
            *vloop.items(), *ll.items(), *single.items(), *bridge.items()
        ):
            if "wave17" in src_name or "spec_to_exec" in src_name:
                assert (REPO_ROOT / src_obj["path"]).is_file(), f"Missing {src_obj['path']} in {rel}"

    # Verify eval-stage5-operators.py has stage17_wave17_promptable_software
    ev_spec = importlib.util.spec_from_file_location("eval_s5", REPO_ROOT / "tools/eval-stage5-operators.py")
    assert ev_spec and ev_spec.loader
    ev_mod = importlib.util.module_from_spec(ev_spec)
    ev_spec.loader.exec_module(ev_mod)
    assert "stage17_wave17_promptable_software" in ev_mod.STAGE5_HELD_PANEL
    assert "stage17_wave17_promptable_software" in ev_mod.STAGE5_HELD_PANEL_EXPANDED

    # Verify eval-promptable-software-bench.py dry-run passes 100%
    psb_spec = importlib.util.spec_from_file_location("eval_psb", REPO_ROOT / "tools/eval-promptable-software-bench.py")
    assert psb_spec and psb_spec.loader
    psb_mod = importlib.util.module_from_spec(psb_spec)
    psb_spec.loader.exec_module(psb_mod)
    bench_rows = psb_mod.load_bench_rows()
    dry = psb_mod.dry_run_verify_bench(bench_rows)
    assert dry["passed"] is True
    assert dry["total_tasks"] == 36
    assert dry["disjointness"]["bench_packages"] == 12
    assert dry["disjointness"]["train_package_overlap"] == 0

    # Verify build-onpolicy-prefix-repair-ll.py blocks ALL 12 held-out package IDs & 36 bench task IDs
    pr_spec = importlib.util.spec_from_file_location("build_pr", REPO_ROOT / "tools/build-onpolicy-prefix-repair-ll.py")
    assert pr_spec and pr_spec.loader
    pr_mod = importlib.util.module_from_spec(pr_spec)
    pr_spec.loader.exec_module(pr_mod)
    cont_names = {name for name, _ in pr_mod.CONTINUATION_SOURCES}
    assert "stage17_wave17b_opsd_desc_to_pseudo" in cont_names
    assert "stage17_wave17c_bridge_train" in cont_names
    blocked = pr_mod._collect_held_out_ids()
    for r in bench_rows:
        assert r["id"] in blocked, f"Bench task ID {r['id']} NOT blocked by _collect_held_out_ids()"
        assert r["package_id"] in blocked, f"Bench package_id {r['package_id']} NOT blocked by _collect_held_out_ids()"
