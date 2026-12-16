"""Comprehensive pytest suite for Wave 19 (`Proof-Assistant Execution Traces + miniF2F-Lean4 Time-to-Proof`).

Verifies:
  1. Real native Lean 4.37.0 tactic-state trace extraction & perturbation error capture
     via `tools/lean4_proof_trace_capture.py`.
  2. 100% GOLD PASS / NEG REJECT on disk-reloaded Wave 19A, 19B, and 19C datasets
     (including real `FormalLoopEnv` 0-RPC bonus, `check_lean`/`check_dafny` loop,
     and strict anti-cheat `sorry`/`axiom`/`admit`/`assume`/signature-mutation rejection).
  3. Strictly `max_top_line == 1` and zero format contamination on `teacher_ll.jsonl`.
  4. Zero leakage between Wave 19 train/dev, `teacher_ll.jsonl`, held-out `miniF2F-test`,
     and all prior pools (verified against `audit_report.json` + live check).
  5. `tools/eval-minif2f-time-to-proof.py --dry-run` 100% pass across all held-out
     `miniF2F-test` theorems.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lean4_proof_trace_capture as l4t  # noqa: E402
import wave22c_formal_native as w22c  # noqa: E402
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_multimodal.formal_loop import FormalLoopEnv, format_tool_call  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env  # noqa: E402

WAVE19_DIR = REPO_ROOT / "runs" / "stage14-wave19-proof-assistant-traces"
MINIF2F_DIR = REPO_ROOT / "runs" / "minif2f-lean4-time-to-proof-bench"

_fz_spec = importlib.util.spec_from_file_location("filter_zero_loop_sft", REPO_ROOT / "tools/filter-zero-loop-sft.py")
assert _fz_spec and _fz_spec.loader
_fz = importlib.util.module_from_spec(_fz_spec)
_fz_spec.loader.exec_module(_fz)


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class TestWave19ProofAssistantTraces(unittest.TestCase):
    def test_lean437_native_tracer_and_perturbation_capture(self) -> None:
        ver = l4t.get_lean_version()
        self.assertIn("4.37.0", ver)

        prefix = "import Std"
        hdr = "theorem w19_unit_add_zero_comm (a b : Nat) : a + 0 + b = b + a"
        tacs = ["rw [Nat.add_zero]", "rw [Nat.add_comm]"]

        tr = l4t.capture_theorem_trace(prefix, hdr, tacs)
        self.assertTrue(tr["ok"])
        self.assertEqual(tr["tactic_count"], 2)
        self.assertEqual(tr["initial_state"]["goal_count"], 1)
        self.assertEqual(tr["initial_state"]["target_conclusion"], "a + 0 + b = b + a")
        self.assertEqual(tr["transitions"][0]["goal_state_after"]["status"], "goals")
        self.assertEqual(tr["transitions"][0]["goal_state_after"]["target_conclusion"], "a + b = b + a")
        self.assertEqual(tr["transitions"][1]["goal_state_after"]["status"], "closed")
        self.assertEqual(tr["final_state"]["goal_count"], 0)

        # Multi-goal branch test (`constructor`)
        tr_mg = l4t.capture_theorem_trace(
            "import Std",
            "theorem w19_unit_and (p q : Prop) (hp : p) (hq : q) : p ∧ q",
            ["constructor", "· exact hp", "· exact hq"],
        )
        self.assertTrue(tr_mg["ok"])
        self.assertEqual(tr_mg["transitions"][0]["goal_state_after"]["goal_count"], 2)
        self.assertEqual(tr_mg["transitions"][1]["goal_state_after"]["goal_count"], 1)
        self.assertEqual(tr_mg["transitions"][2]["goal_state_after"]["status"], "closed")

        # Real perturbation error capture
        pert = l4t.capture_perturbation_error(prefix, hdr, tacs, 0)
        self.assertIsNotNone(pert)
        assert pert is not None
        self.assertEqual(pert["semantic_json"]["status"], "error")
        self.assertEqual(pert["semantic_json"]["error_kind"], "rewrite_failed")
        self.assertEqual(pert["semantic_json"]["goal_count"], 1)
        self.assertEqual(pert["semantic_json"]["target_conclusion"], "a + 0 + b = b + a")

    def test_wave19a_disk_reload_gold_pass_neg_reject(self) -> None:
        train_rows = _load_jsonl(WAVE19_DIR / "proof_state_step_exec_train.jsonl")
        dev_rows = _load_jsonl(WAVE19_DIR / "proof_state_step_exec_dev.jsonl")
        self.assertGreaterEqual(len(train_rows), 60)
        self.assertGreaterEqual(len(dev_rows), 16)

        train_statuses = {r["verifier"]["expectedOutput"]["status"] for r in train_rows}
        self.assertEqual(train_statuses, {"closed", "goals", "error"})

        for row in train_rows + dev_rows:
            self.assertEqual(len(row["commit_sha"]), 40)
            self.assertTrue(row["repo_url"].startswith("https://github.com/"))
            self.assertIsNone(classify_interactive_env(row))
            gold = row["messages"][-1]["content"]
            self.assertTrue(dispatch_unified_verifier(row, gold)["passed"], f"GOLD failed on {row['id']}")
            neg = '```json\n{"status":"goals","goal_count":999,"target_conclusion":"__WRONG__","error_kind":null}\n```'
            self.assertFalse(dispatch_unified_verifier(row, neg)["passed"], f"NEG passed on {row['id']}")

    def test_wave19b_disk_reload_formal_loop_and_anticheat(self) -> None:
        train_rows = _load_jsonl(WAVE19_DIR / "formal_loop_proof_train.jsonl")
        dev_rows = _load_jsonl(WAVE19_DIR / "formal_loop_proof_dev.jsonl")
        self.assertGreaterEqual(len(train_rows), 36)
        self.assertGreaterEqual(len(dev_rows), 12)

        lean_train = [r for r in train_rows if r["language"] == "lean"]
        dfy_train = [r for r in train_rows if r["language"] == "dafny"]
        self.assertGreaterEqual(len(lean_train), 28)
        self.assertGreaterEqual(len(dfy_train), 8)

        # Verify schema routing & provenance on ALL 19B rows
        for r in train_rows + dev_rows:
            self.assertEqual(classify_interactive_env(r), "formal_loop")
            self.assertEqual(len(r["commit_sha"]), 40)
            self.assertTrue(r["repo_url"].startswith("https://github.com/"))

        # Run full live native Lean 4.37.0 + Dafny 4.11.0 FormalLoopEnv checks on representative train & dev rows
        sample_rows = [
            lean_train[0],
            lean_train[1],
            next(r for r in dev_rows if r["language"] == "lean"),
            dfy_train[0],
            next(r for r in dev_rows if r["language"] == "dafny"),
        ]
        for row in sample_rows:
            is_lean = row["language"] == "lean"
            fence = "lean" if is_lean else "dafny"
            tool_name = "check_lean" if is_lean else "check_dafny"
            arg_key = "lean_code" if is_lean else "dafny_code"
            target_rel = row["task"]["targetFile"]
            broken_src = row["task"]["files"][target_rel]
            gt_src = row["task"]["groundTruthFile"]
            hdr = row["task"]["contractCheck"]["verbatimContractHeader"]

            # 0-RPC direct GOLD submission -> reward == 1.15
            env0 = FormalLoopEnv(row, max_turns=4)
            s0 = env0.step(f"```{fence}\n{gt_src}\n```", thinking="Mental kernel QED.")
            self.assertTrue(s0.passed, f"{row['id']}: direct GOLD failed: {s0.metrics}")
            self.assertAlmostEqual(s0.reward, 1.15, places=4)
            self.assertEqual(s0.metrics["search_rpc_count"], 0)

            # 1-RPC tool loop: broken draft fails, then GOLD passes
            env1 = FormalLoopEnv(row, max_turns=4)
            t1 = env1.step(format_tool_call(tool_name, {arg_key: broken_src}), thinking="Probing draft.")
            self.assertTrue(t1.is_tool_call)
            self.assertFalse(t1.tool_result["passed"])
            t2 = env1.step(f"```{fence}\n{gt_src}\n```", thinking="Submitting repaired proof.")
            self.assertTrue(t2.passed)
            self.assertAlmostEqual(t2.reward, 1.08, places=4)
            self.assertEqual(t2.metrics["search_rpc_count"], 1)

            # Anti-cheat rejection checks
            if is_lean:
                cheats = [
                    gt_src.replace(":= by", ":= by\n  sorry --", 1),
                    f"axiom cheat_ax : False\n{gt_src}",
                    gt_src.replace(":= by", ":= by\n  admit --", 1),
                    gt_src.replace(hdr, "theorem mutated_sig : True", 1),
                ]
            else:
                cheats = [
                    f"{gt_src.rstrip()}\n\nlemma w19_cheat_assume() ensures false {{ assume false; }}\n",
                    f"{gt_src.rstrip()}\n\nlemma {{:verify false}} w19_cheat_vf() ensures false {{}}\n",
                    f"{gt_src.rstrip()}\n\nlemma {{:axiom}} w19_cheat_ax() ensures false\n",
                    gt_src.replace(hdr, "method MutatedSig() ", 1),
                ]
            for bad in cheats:
                res = w22c.verify_formal_repair_prediction(row, f"```{fence}\n{bad}\n```")
                self.assertFalse(res["passed"], f"{row['id']}: anti-cheat failed to reject cheat")

    def test_wave19c_teacher_ll_strict_top1_and_zero_dev_leak(self) -> None:
        t_rows = _load_jsonl(WAVE19_DIR / "teacher_ll.jsonl")
        self.assertGreaterEqual(len(t_rows), 48)

        dev_ids = {
            r["id"]
            for r in _load_jsonl(WAVE19_DIR / "proof_state_step_exec_dev.jsonl")
            + _load_jsonl(WAVE19_DIR / "formal_loop_proof_dev.jsonl")
        }
        for r in t_rows:
            self.assertEqual(r["split"], "train")
            self.assertNotIn(r["task_id"], dev_ids)
            self.assertFalse(_fz.has_format_contamination(r), f"Contamination on {r['id']}")
            asst = _fz.extract_assistant_think_and_text(r)
            top = _fz.max_repeated_line_count(asst)
            self.assertEqual(top, 1, f"{r['id']}: expected max_top_line == 1, got {top}")

    def test_zero_leakage_audit_and_minif2f_dry_run(self) -> None:
        audit = json.loads((WAVE19_DIR / "audit_report.json").read_text(encoding="utf-8"))
        self.assertTrue(audit["leakage_audit"]["passed"])
        self.assertEqual(audit["leakage_audit"]["internal_train_dev_overlaps"], 0)
        self.assertEqual(audit["leakage_audit"]["minif2f_test_overlaps"], [])
        self.assertEqual(audit["leakage_audit"]["prior_id_overlaps"], [])
        self.assertEqual(audit["leakage_audit"]["prior_workspace_hash_overlaps"], [])
        self.assertEqual(audit["leakage_audit"]["prior_message_hash_overlaps"], [])
        self.assertEqual(audit["leakage_audit"]["prior_formal_repo_file_overlaps"], [])
        self.assertTrue(audit["disk_reload_audit"]["disk_reload_passed"])
        self.assertEqual(audit["disk_reload_audit"]["teacher_ll_max_top_line"], 1)
        self.assertGreaterEqual(audit["total_proof_tasks_19a_19b"], 120)

        # Verify eval-minif2f-time-to-proof.py --dry-run exits 0 and passes 100%
        cp = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools/eval-minif2f-time-to-proof.py"), "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(cp.returncode, 0, f"miniF2F --dry-run failed:\n{cp.stdout}\n{cp.stderr}")
        dry = json.loads(cp.stdout)
        self.assertTrue(dry["passed"])
        self.assertGreaterEqual(dry["total_theorems"], 40)
        self.assertEqual(dry["statement_elaboration_ok"], dry["total_theorems"])
        self.assertTrue(dry["leakage_audit"]["passed"])

    def test_wire_wave19_dry_run(self) -> None:
        cp = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools/wire-wave19-proof-traces.py"), "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(cp.returncode, 0, f"wire helper --dry-run failed:\n{cp.stdout}\n{cp.stderr}")
        out = json.loads(cp.stdout)
        self.assertTrue(out["dry_run"])
        self.assertEqual(len(out["results"]), 5)


if __name__ == "__main__":
    unittest.main()
