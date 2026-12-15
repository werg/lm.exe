"""Verification tests for Wave 15: Faster-Than-Classical 7-Domain Pack + Fresh 1-Epoch Browser & Stack/Array VM Upkeep."""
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

from stage15_wave15_common import (  # noqa: E402
    ALL_TRACK_NAMES,
    FORBIDDEN_EVAL_LANGS,
    TRACK15A_NAME,
    TRACK15B_NAME,
    TRACK15C_NAME,
    TRACK15D_NAME,
    TRACK15E_NAME,
    TRACK15F_NAME,
    WAVE15_OSS_LICENSES,
    file_sha256,
    has_bug_comment,
    has_unhinted_leak,
    make_gold_and_neg_plans,
    run_live_plan_episode,
    slug_id,
)
from stage15_wave15_tracks_ce import ALL_15C_SPECS, ALL_15E_SPECS  # noqa: E402
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_js.runner import _messages_declare_tool  # noqa: E402
from tinker_multilang.reactive import ReactiveSession  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env  # noqa: E402

W15_DIR = REPO_ROOT / "runs" / "stage13-wave15-faster-than-classical"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_wave15_counts_schema_provenance_and_zero_leakage() -> None:
    btr = _read_jsonl(W15_DIR / "bridge_train.jsonl")
    bdv = _read_jsonl(W15_DIR / "bridge_dev.jsonl")
    str_ = _read_jsonl(W15_DIR / "single_train.jsonl")
    sdv = _read_jsonl(W15_DIR / "single_dev.jsonl")
    vtr = _read_jsonl(W15_DIR / "vloop_train.jsonl")
    vdv = _read_jsonl(W15_DIR / "vloop_dev.jsonl")

    assert (len(btr), len(bdv)) == (5, 2)
    assert (len(str_), len(sdv)) == (13, 4)
    assert (len(vtr), len(vdv)) == (8, 4)

    train_rows = btr + str_ + vtr
    dev_rows = bdv + sdv + vdv
    all_rows = train_rows + dev_rows
    assert (len(train_rows), len(dev_rows), len(all_rows)) == (26, 10, 36)

    # 36 unique real-OSS repos, 36 unique 40-char commit SHAs, 36 unique task IDs
    repos = {r["repo_url"].lower() for r in all_rows}
    shas = {r["commit_sha"] for r in all_rows}
    ids = {r["id"] for r in all_rows}
    assert len(repos) == 36
    assert len(shas) == 36
    assert len(ids) == 36

    # Strict train/dev disjointness
    assert {r["repo_url"].lower() for r in train_rows}.isdisjoint({r["repo_url"].lower() for r in dev_rows})
    assert {r["id"] for r in train_rows}.isdisjoint({r["id"] for r in dev_rows})

    # Per-track exact counts: 15A..15E are 4 train / 2 dev; 15F is 6 train / 0 dev
    by_track_split = Counter((r["track"], r["split"]) for r in all_rows)
    for tname in (TRACK15A_NAME, TRACK15B_NAME, TRACK15C_NAME, TRACK15D_NAME, TRACK15E_NAME):
        assert by_track_split[(tname, "train")] == 4, f"Expected 4 train in {tname}"
        assert by_track_split[(tname, "dev")] == 2, f"Expected 2 dev in {tname}"
    assert by_track_split[(TRACK15F_NAME, "train")] == 6
    assert by_track_split[(TRACK15F_NAME, "dev")] == 0

    for r in all_rows:
        assert r["repo_url"].startswith("https://github.com/")
        assert len(r["commit_sha"]) == 40 and r["oss_commit"] == r["commit_sha"]
        assert r["license"] in WAVE15_OSS_LICENSES
        assert isinstance(r.get("file_paths"), list) and len(r["file_paths"]) >= 2
        assert str(r["language"]).lower() not in FORBIDDEN_EVAL_LANGS
        assert not has_bug_comment(str(r.get("prompt") or ""))
        if r["track"] == TRACK15E_NAME:
            assert not has_unhinted_leak(str(r.get("prompt") or "")), f"{r['id']} leaked hints"

    # Manifest & audit report invariants
    manifest = json.loads((W15_DIR / "manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((W15_DIR / "audit_report.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["total_tasks"] == 36
    assert manifest["counts"]["train_total"] == 26
    assert manifest["counts"]["dev_total"] == 10
    assert set(manifest["counts"]["by_track"].keys()) == set(ALL_TRACK_NAMES)
    assert audit["passed"] is True
    assert audit["leak_check"]["passed"] is True
    assert audit["leak_check"]["total_global_overlaps"] == 0
    assert audit["leak_check"]["total_train_dev_overlaps"] == 0
    assert audit["alienlangbench_disjoint"] is True
    assert audit["bug_comment_audit"]["passed"] is True
    assert audit["unhinted_15e_audit"]["passed"] is True
    assert audit["peak_rss_mib"] < 1200.0


def test_wave15_disk_reload_single_and_bridge_gold_and_neg() -> None:
    single_rows = _read_jsonl(W15_DIR / "single_train.jsonl") + _read_jsonl(W15_DIR / "single_dev.jsonl")
    bridge_rows = _read_jsonl(W15_DIR / "bridge_train.jsonl") + _read_jsonl(W15_DIR / "bridge_dev.jsonl")
    assert len(single_rows) == 17
    assert len(bridge_rows) == 7

    for r in single_rows:
        for m in r["messages"]:
            assert m.get("role") != "tool_declare" and not m.get("tool_calls")
        gold_pred = str(r["messages"][-1]["content"])
        assert dispatch_unified_verifier(r, gold_pred)["passed"] is True, f"{r['id']} GOLD failed"
        assert dispatch_unified_verifier(r, '{"__wrong__": 999999}')["passed"] is False, f"{r['id']} NEG passed"

    for r in bridge_rows:
        assert "context.handover" in r["task"]["declaredTools"]
        assert _messages_declare_tool(r["messages"], "context.handover")
        assert "context.handover" in json.loads(r["messages"][2]["content"]).get("operations", [])
        # Canonical dom.commit check for 15F browser tasks (children list, no raw 'text' key mismatch)
        if r["track"] == TRACK15F_NAME:
            dom_effs = [e for e in r["task"]["expectedEffects"] if e["operation"] == "dom.commit"]
            assert len(dom_effs) >= 2
            for eff in dom_effs:
                arg = eff["arguments"][0]
                assert "eventId" in arg and "state" in arg
                for child in arg["state"]["body"]["children"]:
                    assert "children" in child and "text" not in child

        sess = ReactiveSession(r["task"])
        try:
            fin = None
            for m in r["messages"]:
                if m.get("role") == "assistant":
                    fin = sess.step(m)
            assert fin and fin["done"] and fin["grade"]["success"], f"{r['id']} bridge GOLD failed"
        finally:
            sess.close()

        nsess = ReactiveSession(r["task"])
        try:
            nres = nsess.step({
                "role": "assistant",
                "content": json.dumps({"type": "complete", "kind": "return", "value": {"__wrong__": True}}),
            })
            assert nres["done"] and not nres["grade"]["success"], f"{r['id']} bridge NEG passed"
        finally:
            nsess.close()


def test_wave15_disk_reload_vloop_gold_and_neg() -> None:
    vloop_rows = _read_jsonl(W15_DIR / "vloop_train.jsonl") + _read_jsonl(W15_DIR / "vloop_dev.jsonl")
    assert len(vloop_rows) == 12

    spec_by_tid: dict[str, dict] = {}
    for fn in ALL_15C_SPECS:
        sp = fn()
        spec_by_tid[f"s15-w15-t15c-{sp['idx']:02d}-{sp['lang']}-{slug_id(sp['slug']).replace('_', '-')}"] = sp
    for fn in ALL_15E_SPECS:
        sp = fn()
        spec_by_tid[f"s15-w15-t15e-{sp['idx']:02d}-{sp['lang']}-{slug_id(sp['slug']).replace('_', '-')}"] = sp

    for row in vloop_rows:
        tid = row["id"]
        assert classify_interactive_env(row) == "large_repo_loop"
        ws_tar = REPO_ROOT / row["verifier"]["workspace_tar_gz"]
        assert ws_tar.is_file()
        assert file_sha256(ws_tar) == row["workspace_tar_sha256"]

        sp = spec_by_tid[tid]
        starter_full = {**sp["starter"], **sp["locked_driver"]}
        gold_full = {**sp["gold"], **sp["locked_driver"]}
        read_files = [f"dst://{k}" for k in starter_full.keys()]
        changed_gold = {f"dst://{k}": val for k, val in gold_full.items() if starter_full.get(k) != val}
        gold_plan, neg_plan = make_gold_and_neg_plans(
            read_files=read_files,
            gold_files=changed_gold,
            think_inspect=f"Inspect {tid}.",
            think_design=sp["think_design"],
            think_verify="Run public tests.",
            summary=sp["summary"],
        )
        gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=W15_DIR, max_turns=12)
        nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=W15_DIR, max_turns=6)
        assert gr["passed"] and gr["score"] >= 1.15
        assert not nr["passed"]


def test_wave15_eval_prefix_repair_and_stage13_config_wiring() -> None:
    spec = importlib.util.spec_from_file_location("eval_s5", REPO_ROOT / "tools/eval-stage5-operators.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    w15_tasks, w15_leaks, _ = mod.load_held_panel(["stage15_wave15_faster_than_classical"])
    assert len(w15_tasks) == 10 and w15_leaks == 0
    w15_exp, w15_exp_leaks, _ = mod.load_held_panel(["stage15_wave15_faster_than_classical"], expanded=True)
    assert len(w15_exp) == 10 and w15_exp_leaks == 0

    spec2 = importlib.util.spec_from_file_location("pr_ll", REPO_ROOT / "tools/build-onpolicy-prefix-repair-ll.py")
    mod2 = importlib.util.module_from_spec(spec2)
    assert spec2 and spec2.loader
    spec2.loader.exec_module(mod2)
    blocked = mod2._collect_held_out_ids()
    assert {t["id"] for t in w15_tasks}.issubset(blocked)
    cont_names = {name for name, _ in mod2.CONTINUATION_SOURCES}
    assert "stage15_wave15_bridge_train" in cont_names

    # Verify Stage 13 config references resolve to real Wave 15 train files
    cfg_path = REPO_ROOT / "training/configs/inkling-v17-stage13-faster-than-classical-rl.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        for sec in ("likelihood_rl_sources", "bridge_sources", "single_turn_sources", "visual_loop_sources"):
            matches = [x for x in cfg[sec] if "stage15_wave15" in x["name"]]
            assert len(matches) == 1
            assert (REPO_ROOT / matches[0]["path"]).is_file()
