"""Verification tests for Stage 14 Wave 14 (Meta-Computation + Bug Resilience) and BugResilienceBench."""
from __future__ import annotations

from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.multimodal_stage17 import dispatch_unified_verifier
from tinker_multilang.reactive import ReactiveSession


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_wave14_and_brb_counts_and_disjointness() -> None:
    w14 = REPO_ROOT / "runs" / "stage14-wave14-meta-and-resilience"
    brb_dir = REPO_ROOT / "runs" / "bug-resilience-bench"

    btr = _read_jsonl(w14 / "bridge_train.jsonl")
    bdv = _read_jsonl(w14 / "bridge_dev.jsonl")
    str_ = _read_jsonl(w14 / "single_train.jsonl")
    sdv = _read_jsonl(w14 / "single_dev.jsonl")
    vtr = _read_jsonl(w14 / "vloop_train.jsonl")
    vdv = _read_jsonl(w14 / "vloop_dev.jsonl")
    brb = _read_jsonl(brb_dir / "bug_resilience_bench.jsonl")

    assert (len(btr), len(bdv)) == (4, 2)
    assert (len(str_), len(sdv)) == (6, 4)
    assert (len(vtr), len(vdv)) == (10, 4)
    assert len(brb) == 20

    all_rows = btr + bdv + str_ + sdv + vtr + vdv + brb
    assert len(all_rows) == 50
    repos = {r["oss_repo"].lower() for r in all_rows}
    shas = {r["oss_commit"] for r in all_rows}
    ids = {r["id"] for r in all_rows}
    assert len(repos) == 50
    assert len(shas) == 50
    assert len(ids) == 50
    for r in all_rows:
        assert len(r["oss_commit"]) == 40
        assert str(r["language"]).lower() not in {"uxntal", "uiua", "icon", "rexx", "snobol4"}

    w14_audit = json.loads((w14 / "audit_report.json").read_text(encoding="utf-8"))
    assert w14_audit["passed"] is True
    assert w14_audit["leak_check"]["passed"] is True
    assert w14_audit["leak_check"]["total_global_overlaps"] == 0
    assert w14_audit["leak_check"]["total_train_dev_overlaps"] == 0


def test_bug_resilience_bench_classical_and_live_verifiers() -> None:
    brb = _read_jsonl(REPO_ROOT / "runs" / "bug-resilience-bench" / "bug_resilience_bench.jsonl")
    fam_counts = Counter(r["bug_family"] for r in brb)
    assert fam_counts == {
        "crash_recovery": 4,
        "logic_boundary": 4,
        "draft_syntax": 4,
        "host_fault_resilience": 4,
        "adversarial_no_overheal": 4,
    }

    for r in brb:
        fam = r["bug_family"]
        if fam == "adversarial_no_overheal":
            assert r["classical_native_pass"] is True
        else:
            assert r["classical_native_pass"] is False

        if isinstance(r.get("task"), dict) and r["task"].get("worldMode") == "reactive":
            sess = ReactiveSession(r["task"])
            try:
                fin = None
                for m in r["messages"]:
                    if m.get("role") == "assistant":
                        fin = sess.step(m)
                assert fin and fin["done"] and fin["grade"]["success"]
            finally:
                sess.close()
        else:
            gold_pred = str(r["messages"][-1]["content"])
            assert dispatch_unified_verifier(r, gold_pred)["passed"] is True
            assert dispatch_unified_verifier(r, '{"__bad__": 1}')["passed"] is False


def test_wave14_config_eval_and_prefix_repair_wiring() -> None:
    cfg = json.loads((REPO_ROOT / "training/configs/inkling-v17-stage12-copyleft-giants-rl.json").read_text())
    for sec in ("likelihood_rl_sources", "bridge_sources", "single_turn_sources", "visual_loop_sources"):
        matches = [x for x in cfg[sec] if "stage14_wave14" in x["name"]]
        assert len(matches) == 1
        assert matches[0]["repeat"] == 12
        assert (REPO_ROOT / matches[0]["path"]).is_file()

    spec = importlib.util.spec_from_file_location("eval_s5", REPO_ROOT / "tools/eval-stage5-operators.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    w14_tasks, w14_leaks, _ = mod.load_held_panel(["stage14_wave14_meta_and_resilience"])
    brb_tasks, brb_leaks, _ = mod.load_held_panel(["bug_resilience_bench"])
    assert len(w14_tasks) == 10 and w14_leaks == 0
    assert len(brb_tasks) == 20 and brb_leaks == 0

    spec2 = importlib.util.spec_from_file_location("pr_ll", REPO_ROOT / "tools/build-onpolicy-prefix-repair-ll.py")
    mod2 = importlib.util.module_from_spec(spec2)
    assert spec2 and spec2.loader
    spec2.loader.exec_module(mod2)
    blocked = mod2._collect_held_out_ids()
    assert {t["id"] for t in brb_tasks}.issubset(blocked)
    assert {t["id"] for t in w14_tasks}.issubset(blocked)
