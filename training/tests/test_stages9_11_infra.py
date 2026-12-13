"""Regression tests for Stages 9-11 infrastructure:
  1. Nested multi-level CoroutineHost (`coro.spawn`, `coro.fork`, `coro.resume`, `coro.list`, ancestor resolution, kbFamily).
  2. Strict 9/9 Canary Gate v2 & HF README URI-order guards in `tools/publish-champion-release.py`.
  3. Stage 8B-Polish through Stage 11 config schemas, zero legacy `stage4c` contamination, and `prepare-next-stage.py` runners.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from tinker_multilang.coro_host import CoroutineHost


def _load_tool(rel_path: str, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, REPO_ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestNestedCoroutineHost(unittest.TestCase):
    def test_multilevel_fork_ancestor_lineage_and_list(self) -> None:
        host = CoroutineHost(
            {
                "scripts": {
                    "root_planner": [
                        {"output": {"step": "plan_0"}, "done": False},
                        {"output": {"step": "plan_1"}, "done": False},
                        {"output": {"step": "plan_2"}, "done": True},
                    ],
                    "kb_sql": [
                        {"output": {"rows": 42}, "done": True},
                    ],
                }
            }
        )
        r0 = host.call("coro.spawn", {"coroId": "root_planner", "role": "planner"})
        self.assertEqual(r0["depth"], 0)
        res0 = host.call("coro.resume", {"coroId": "root_planner", "message": "init"})
        self.assertEqual(res0["output"], {"step": "plan_0"})
        self.assertEqual(res0["turnIndex"], 1)

        # Fork child (depth 1), then grandchild (depth 2) -> must still resolve root_planner script!
        f1 = host.call("coro.fork", {"coroId": "root_planner", "newCoroId": "branch_a"})
        self.assertEqual(f1["depth"], 1)
        f2 = host.call("coro.fork", {"coroId": "branch_a", "newCoroId": "branch_a_sub"})
        self.assertEqual(f2["depth"], 2)

        g_res = host.call("coro.resume", {"coroId": "branch_a_sub", "message": "probe"})
        self.assertEqual(g_res["output"], {"step": "plan_1"})
        self.assertEqual(g_res["turnIndex"], 2)

        # Spawn child with kbFamily fallback & parentId tracking
        kb_child = host.call(
            "coro.spawn",
            {"coroId": "sql_worker", "role": "worker", "kbFamily": "kb_sql", "parentId": "root_planner"},
        )
        self.assertEqual(kb_child["depth"], 1)
        kb_res = host.call("coro.resume", {"coroId": "sql_worker", "message": "query"})
        self.assertEqual(kb_res["output"], {"rows": 42})
        self.assertEqual(kb_res["status"], "done")

        # coro.list filters closed frames cleanly
        host.call("coro.close", {"coroId": "branch_a"})
        listed_open = host.call("coro.list", {})
        open_ids = {f["coroId"] for f in listed_open["frames"]}
        self.assertEqual(open_ids, {"root_planner", "branch_a_sub", "sql_worker"})
        listed_all = host.call("coro.list", {"includeClosed": True})
        self.assertEqual(listed_all["count"], 4)


class TestPublishChampionReleaseGuards(unittest.TestCase):
    def test_real_stage8a_canary_gate_passes_and_rejects_failures(self) -> None:
        pub = _load_tool("tools/publish-champion-release.py", "publish_champion_release")
        real_gate = REPO_ROOT / "runs/eval-v17-stage8a-champion-polish-canary-gate/canary_gate.json"
        if real_gate.is_file():
            ok, errs, _ = pub.validate_canary_gate(real_gate)
            self.assertTrue(ok, f"Expected real 8A gate to pass, got errors: {errs}")

        with tempfile.TemporaryDirectory() as td:
            bad_gate = Path(td) / "bad_gate.json"
            bad_gate.write_text(
                json.dumps(
                    {
                        "passed": True,
                        "checks": [
                            {"check": f"g{i}", "passed": i != 3, "diagnostic": False}
                            for i in range(9)
                        ],
                    }
                ),
                encoding="utf-8",
            )
            ok, errs, _ = pub.validate_canary_gate(bad_gate)
            self.assertFalse(ok)
            self.assertTrue(any("g3" in e for e in errs))

    def test_hf_readme_uri_ordering_check(self) -> None:
        pub = _load_tool("tools/publish-champion-release.py", "publish_champion_release")
        w_uri = "tinker://abc:train:0/weights/stage17-final-000006"
        s_uri = "tinker://abc:train:0/sampler_weights/stage17-final-000006"
        with tempfile.TemporaryDirectory() as td:
            good = Path(td) / "good.md"
            good.write_text(f"Weights: `{w_uri}`\nSampler: `{s_uri}`\n", encoding="utf-8")
            ok, errs = pub.validate_hf_readme_uri_order(good, w_uri, s_uri)
            self.assertTrue(ok, f"Expected valid ordering, got: {errs}")

            swapped = Path(td) / "swapped.md"
            swapped.write_text(f"Sampler: `{s_uri}`\nWeights: `{w_uri}`\n", encoding="utf-8")
            ok2, errs2 = pub.validate_hf_readme_uri_order(swapped, w_uri, s_uri)
            self.assertFalse(ok2)
            self.assertTrue(any("first tinker:// URI" in e for e in errs2))


class TestStages9To11ConfigsAndPrep(unittest.TestCase):
    def test_all_stage_configs_valid_and_clean(self) -> None:
        cfg_names = [
            "inkling-v17-stage8b-champion-polish.json",
            "inkling-v17-stage9-hard-frontier-rl.json",
            "inkling-v17-stage9-champion-polish.json",
            "inkling-v17-stage10-compositional-coro-rl.json",
            "inkling-v17-stage10-champion-polish.json",
            "inkling-v17-stage11-extreme-stretch-rl.json",
            "inkling-v17-stage11-champion-polish.json",
            "inkling-v17-stage12-copyleft-giants-rl.json",
            "inkling-v17-stage12-champion-polish.json",
        ]
        for name in cfg_names:
            p = REPO_ROOT / "training/configs" / name
            self.assertTrue(p.is_file(), f"Missing config {name}")
            raw = p.read_text(encoding="utf-8")
            self.assertNotIn("stage4c_clean_antiloop_sft", raw, f"Stale stage4c leaked into {name}")
            cfg = json.loads(raw)
            if name.endswith("-rl.json"):
                self.assertGreaterEqual(cfg["concurrency"], 1, f"concurrency must be >=1 in {name}")
                self.assertLessEqual(cfg["concurrency"], 24, f"concurrency must stay <=24 in {name}")
                self.assertEqual(cfg["checkpoint_every"], 1, f"checkpoint_every must be 1 in {name}")
                self.assertTrue(cfg["single_allow_state_note"])
                self.assertGreaterEqual(cfg["loop_penalty"], 0.85)
            else:
                self.assertTrue(cfg["num_scaled_corpus"])
                self.assertLessEqual(cfg["lr"], 2.0e-6)

    def test_prepare_next_stage_renderers_have_oom_guardrails(self) -> None:
        prep = _load_tool("tools/prepare-next-stage.py", "prepare_next_stage")
        p_sh = prep.render_polish_runner_script(
            "stage9",
            "training/configs/inkling-v17-stage9-champion-polish.json",
            "runs/inkling-v17-stage9-champion-polish",
            "runs/eval-v17-stage9-champion-polish-canary-gate",
        )
        self.assertIn("MALLOC_ARENA_MAX=2", p_sh)
        self.assertIn("oom_score_adj", p_sh)
        self.assertIn("tools/eval-canary-gate.py", p_sh)

        rl_sh = prep.render_rl_runner_script(
            "stage10",
            "training/configs/inkling-v17-stage10-compositional-coro-rl.json",
            "runs/inkling-v17-stage10-compositional-coro-rl",
            "runs/eval-v17-stage10-compositional-coro-rl-canary-gate",
        )
        self.assertIn("stage17b_unified_rl", rl_sh)
        self.assertIn("--resume", rl_sh)
        self.assertIn("MALLOC_ARENA_MAX=2", rl_sh)
        self.assertEqual(prep.STAGE_SPEC["stage11"]["next_stage"], "stage12")
        self.assertIn("stage12", prep.STAGE_SPEC)

    def test_prune_tinker_checkpoints_allowlist_and_public_policy(self) -> None:
        pruner = _load_tool("tools/prune-tinker-checkpoints.py", "prune_tinker_checkpoints")
        ckpts = [
            {"tinker_path": "tinker://anchor/sampler_weights/stage17-final-000024", "public": False, "size_bytes": 100},
            {"tinker_path": "tinker://old-pub/sampler_weights/stage17-final-000006", "public": True, "size_bytes": 100},
            {"tinker_path": "tinker://old-inter/weights/stage17b-rl-step-000001", "public": False, "size_bytes": 300},
            {"tinker_path": "tinker://new-champ/weights/stage17-final-000012", "public": False, "size_bytes": 300},
            {"tinker_path": "tinker://new-champ/sampler_weights/stage17-final-000012", "public": True, "size_bytes": 100},
            {"tinker_path": "tinker://other-proj/weights/smeagol-26b-sft-v41-dual-000040", "public": False, "size_bytes": 300},
        ]
        keep = {
            "tinker://anchor/sampler_weights/stage17-final-000024",
            "tinker://new-champ/weights/stage17-final-000012",
            "tinker://new-champ/sampler_weights/stage17-final-000012",
        }
        kept, pruned = pruner.select_checkpoints_to_prune(ckpts, keep_uris=keep, prune_superseded_public=False)
        self.assertEqual([c["tinker_path"] for c in pruned], ["tinker://old-inter/weights/stage17b-rl-step-000001"])
        self.assertEqual(len(kept), 5)

        kept2, pruned2 = pruner.select_checkpoints_to_prune(ckpts, keep_uris=keep, prune_superseded_public=True)
        self.assertEqual(
            [c["tinker_path"] for c in pruned2],
            [
                "tinker://old-pub/sampler_weights/stage17-final-000006",
                "tinker://old-inter/weights/stage17b-rl-step-000001",
            ],
        )
        self.assertEqual(len(kept2), 4)
        self.assertIn(
            "tinker://other-proj/weights/smeagol-26b-sft-v41-dual-000040",
            [c["tinker_path"] for c in kept2],
        )


if __name__ == "__main__":
    unittest.main()
