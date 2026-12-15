"""Comprehensive verification tests for Wave 16: Targeted 3-Pillar Breakthrough Pack
(`runs/stage12-wave16-breakthrough-3pillar/`, 54 unique pinned-SHA real-OSS repos: 42 train / 12 dev).
"""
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

from stage16_wave16_common import (  # noqa: E402
    ALL_PILLAR_TRACKS,
    FORBIDDEN_EVAL_LANGS,
    NEUTRAL_DIRECT_EXEC_SYSTEM,
    PILLAR_A_TRACK,
    PILLAR_B_TRACK,
    PILLAR_C_TRACK,
    WAVE16_OSS_LICENSES,
    audit_teacher_ll_row,
    check_prompt_neutrality,
    file_sha256,
    grade_direct_exec,
    grade_exec_and_patch,
    has_bug_comment,
    make_gold_and_neg_plans,
    run_live_plan_episode,
    slug_id,
)
from stage16_wave16_pillar_b_stateful_meta import (  # noqa: E402
    FREE_PSEUDO_B2_SPECS,
    FUTAMURA_B3_SPECS,
    HVAR_B2_SPECS,
)
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_js.runner import _messages_declare_tool  # noqa: E402
from tinker_multilang.reactive import ReactiveSession  # noqa: E402
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env  # noqa: E402

W16_DIR = REPO_ROOT / "runs" / "stage12-wave16-breakthrough-3pillar"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_wave16_counts_provenance_neutrality_and_zero_leakage() -> None:
    vtr = _read_jsonl(W16_DIR / "vloop_train.jsonl")
    vdv = _read_jsonl(W16_DIR / "vloop_dev.jsonl")
    btr = _read_jsonl(W16_DIR / "bridge_train.jsonl")
    bdv = _read_jsonl(W16_DIR / "bridge_dev.jsonl")
    str_ = _read_jsonl(W16_DIR / "single_train.jsonl")
    sdv = _read_jsonl(W16_DIR / "single_dev.jsonl")
    tll = _read_jsonl(W16_DIR / "teacher_ll.jsonl")

    assert (len(vtr), len(vdv)) == (21, 6)
    assert (len(btr), len(bdv)) == (7, 2)
    assert (len(str_), len(sdv)) == (14, 4)
    assert len(tll) == 42

    train_rows = vtr + btr + str_
    dev_rows = vdv + bdv + sdv
    all_rows = train_rows + dev_rows
    assert (len(train_rows), len(dev_rows), len(all_rows)) == (42, 12, 54)

    # 54 unique real-OSS repos, 54 unique 40-char commit SHAs, 54 unique task IDs
    repos = {r["repo_url"].lower() for r in all_rows}
    shas = {r["commit_sha"] for r in all_rows}
    ids = {r["id"] for r in all_rows}
    assert len(repos) == 54
    assert len(shas) == 54
    assert len(ids) == 54

    # Strict train/dev disjointness
    assert {r["repo_url"].lower() for r in train_rows}.isdisjoint({r["repo_url"].lower() for r in dev_rows})
    assert {r["commit_sha"] for r in train_rows}.isdisjoint({r["commit_sha"] for r in dev_rows})
    assert {r["id"] for r in train_rows}.isdisjoint({r["id"] for r in dev_rows})

    # Per-pillar exact counts: 14 train / 4 dev for each of Pillars A, B, C
    by_track_split = Counter((r["track"], r["split"]) for r in all_rows)
    for tname in ALL_PILLAR_TRACKS:
        assert by_track_split[(tname, "train")] == 14, f"Expected 14 train in {tname}"
        assert by_track_split[(tname, "dev")] == 4, f"Expected 4 dev in {tname}"

    # Provenance, AlienLangBench disjointness, Pillar A neutral prompt symmetry
    pillar_a_sys_prompts = set()
    for r in all_rows:
        assert r["repo_url"].startswith("https://github.com/")
        assert len(r["commit_sha"]) == 40 and r["oss_commit"] == r["commit_sha"]
        assert r["license"] in WAVE16_OSS_LICENSES
        assert isinstance(r.get("file_paths"), list) and len(r["file_paths"]) >= 2
        assert str(r["language"]).lower() not in FORBIDDEN_EVAL_LANGS
        assert not has_bug_comment(str(r.get("prompt") or ""))
        if r["track"] == PILLAR_A_TRACK:
            assert int(r["upstream_file_count"]) >= 10
            sys_c = str(r["messages"][0]["content"])
            usr_c = str(r["messages"][1]["content"])
            pillar_a_sys_prompts.add(sys_c)
            assert sys_c == NEUTRAL_DIRECT_EXEC_SYSTEM
            assert not check_prompt_neutrality(sys_c + "\n" + usr_c), f"{r['id']} failed neutrality check"
    assert len(pillar_a_sys_prompts) == 1

    # teacher_ll.jsonl strict zero-loop, length, and zero-dev-leak audit
    dev_ids = {r["id"] for r in dev_rows}
    for tr in tll:
        assert tr["split"] == "train"
        assert tr["id"] not in dev_ids
        cap = 4500 if tr["track"] == PILLAR_C_TRACK else 6500
        st = audit_teacher_ll_row(tr, max_chars=cap, max_top_line=2)
        assert st["max_top_line"] <= 2
        if tr["track"] == PILLAR_B_TRACK and tr["operator"] in ("codebase_to_free_pseudo", "native_hvar_specialization"):
            assert st["assistant_chars"] <= 6000

    # Manifest & audit_report invariants
    manifest = json.loads((W16_DIR / "manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((W16_DIR / "audit_report.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["total_tasks"] == 54
    assert manifest["counts"]["train_total"] == 42
    assert manifest["counts"]["dev_total"] == 12
    assert manifest["counts"]["teacher_ll_rows"] == 42
    assert audit["passed"] is True
    assert audit["leak_check"]["passed"] is True
    assert audit["leak_check"]["total_global_overlaps"] == 0
    assert audit["leak_check"]["total_train_dev_overlaps"] == 0
    assert audit["alienlangbench_disjoint"] is True
    assert audit["teacher_ll_max_top_line"] <= 2
    assert audit["peak_rss_mib"] < 1000.0


def test_wave16_disk_reload_single_and_bridge_gold_and_neg() -> None:
    single_rows = _read_jsonl(W16_DIR / "single_train.jsonl") + _read_jsonl(W16_DIR / "single_dev.jsonl")
    bridge_rows = _read_jsonl(W16_DIR / "bridge_train.jsonl") + _read_jsonl(W16_DIR / "bridge_dev.jsonl")
    assert len(single_rows) == 18
    assert len(bridge_rows) == 9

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
        if r.get("operator") == "reactive_browser_counterfactual":
            dom_effs = [e for e in r["task"]["expectedEffects"] if e["operation"] == "dom.commit"]
            assert len(dom_effs) >= 3
            for eff in dom_effs:
                arg = eff["arguments"][0]
                assert "eventId" in arg and "state" in arg
                for ch in arg["state"]["body"]["children"]:
                    assert "children" in ch and "text" not in ch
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
            nr = nsess.step({"role": "assistant", "content": json.dumps({"type": "complete", "kind": "return", "value": {"__wrong__": True}})})
            assert nr["done"] and not nr["grade"]["success"], f"{r['id']} bridge NEG passed"
        finally:
            nsess.close()


def test_wave16_disk_reload_vloop_gold_and_neg() -> None:
    vloop_rows = _read_jsonl(W16_DIR / "vloop_train.jsonl") + _read_jsonl(W16_DIR / "vloop_dev.jsonl")
    assert len(vloop_rows) == 27

    b_gold_map: dict[str, tuple[list[str], dict[str, str]]] = {}
    for sp in FREE_PSEUDO_B2_SPECS:
        tid = f"s16-w16b-b2-{sp['idx']:02d}-pseudo-{slug_id(sp['slug']).replace('_', '-')}"
        b_gold_map[tid] = (["dst://roundtrip.py"], {"dst://spec.pseudo": sp["spec_pseudo"].strip() + "\n", "dst://roundtrip.py": sp["roundtrip_py"]})
    for sp in HVAR_B2_SPECS:
        tid = f"s16-w16b-b2-{sp['idx']:02d}-hvar-{slug_id(sp['slug']).replace('_', '-')}"
        b_gold_map[tid] = (["src://hvar_spec.txt", "dst://main.py"], {"dst://main.py": sp["gold_py"]})
    for sp in FUTAMURA_B3_SPECS:
        tid = f"s16-w16b-b3-{sp['idx']:02d}-{sp['proj'].lower()}-{slug_id(sp['slug']).replace('_', '-')}"
        if sp["lang"] == "go":
            b_gold_map[tid] = (["src://interpreter_spec.txt", "dst://main.go"], {"dst://main.go": sp["gold_go"]})
        else:
            b_gold_map[tid] = (["src://interpreter_spec.txt", "dst://main.py"], {"dst://main.py": sp["gold_py"]})

    for row in vloop_rows:
        tid = row["id"]
        assert classify_interactive_env(row) == "large_repo_loop"
        ws_tar = Path(row["verifier"]["workspace_tar_gz"])
        if not ws_tar.is_absolute():
            ws_tar = REPO_ROOT / row["verifier"]["workspace_tar_gz"]
            if not ws_tar.is_file():
                ws_tar = W16_DIR / row["verifier"]["workspace_tar_gz"]
        assert ws_tar.is_file() and file_sha256(ws_tar) == row["workspace_tar_sha256"]

        if row["track"] == PILLAR_A_TRACK:
            v = row["verifier"]
            gold_json = json.dumps(v["expected_direct_output"], separators=(",", ":"))
            neg_json = json.dumps(v["neg_direct_output"], separators=(",", ":"))
            assert grade_direct_exec(row, f"```json\n{gold_json}\n```")["passed"] is True
            assert grade_direct_exec(row, f"```json\n{neg_json}\n```")["passed"] is False
            eg = grade_exec_and_patch(row, json.dumps({"edits": v["gold_edits"], "output": v["expected_direct_output"]}))
            en = grade_exec_and_patch(row, json.dumps({"edits": v["neg_edits"], "output": v["neg_direct_output"]}))
            assert eg["passed"] and eg["joint_pass"] and not en["passed"]
            with LargeRepoExecLoopEnv(row, max_turns=4) as env:
                env.reset()
                r1 = env.step('<tool_call>\n' + json.dumps({"name": "repo.read", "arguments": {"path": v["entry_file"], "start_line": 1, "end_line": 80}}) + '\n</tool_call>')
                assert not r1.done and r1.tool_result.get("ok")
                r2 = env.step(f"```json\n{gold_json}\n```")
                assert r2.done and r2.passed
            with LargeRepoExecLoopEnv(row, max_turns=4) as nenv:
                nenv.reset()
                nr = nenv.step(f"```json\n{neg_json}\n```")
                assert nr.done and not nr.passed
        else:
            read_files, write_map = b_gold_map[tid]
            gold_plan, neg_plan = make_gold_and_neg_plans(
                read_files=read_files, gold_files=write_map,
                think_inspect=f"Inspect {tid}.", think_design=f"Implement {tid}.",
                think_verify="Run tests.", summary=f"Done {tid}.",
            )
            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=W16_DIR, max_turns=10)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=W16_DIR, max_turns=6)
            assert gr["passed"] and not nr["passed"]


def test_wave16_configs_eval_and_prefix_repair_wiring() -> None:
    expected_repeats = {
        "training/configs/inkling-v17-stage12-copyleft-giants-rl.json": 16,
        "training/configs/inkling-v17-stage13-faster-than-classical-rl.json": 16,
        "training/configs/inkling-v17-stage14-closing-consolidation-rl.json": 14,
    }
    for rel_cfg, exp_rep in expected_repeats.items():
        cfg = json.loads((REPO_ROOT / rel_cfg).read_text(encoding="utf-8"))
        for sec in ("likelihood_rl_sources", "bridge_sources", "single_turn_sources", "visual_loop_sources"):
            matches = [x for x in cfg[sec] if "stage16_wave16" in x["name"]]
            assert len(matches) >= 1, f"{rel_cfg} missing Wave 16 in {sec}"
            for m in matches:
                assert m["repeat"] == exp_rep, f"{rel_cfg} {sec} repeat {m['repeat']} != {exp_rep}"
                assert (REPO_ROOT / m["path"]).is_file(), f"Missing file: {m['path']}"

    spec = importlib.util.spec_from_file_location("eval_s5", REPO_ROOT / "tools/eval-stage5-operators.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    w16_tasks, w16_leaks, _ = mod.load_held_panel(["stage16_wave16_breakthrough_3pillar"])
    assert len(w16_tasks) == 12 and w16_leaks == 0
    w16_exp, w16_exp_leaks, _ = mod.load_held_panel(["stage16_wave16_breakthrough_3pillar"], expanded=True)
    assert len(w16_exp) == 12 and w16_exp_leaks == 0

    spec2 = importlib.util.spec_from_file_location("pr_ll", REPO_ROOT / "tools/build-onpolicy-prefix-repair-ll.py")
    mod2 = importlib.util.module_from_spec(spec2)
    assert spec2 and spec2.loader
    spec2.loader.exec_module(mod2)
    blocked = mod2._collect_held_out_ids()
    assert {t["id"] for t in w16_tasks}.issubset(blocked)
    cont_names = {name for name, _ in mod2.CONTINUATION_SOURCES}
    assert "stage16_wave16_bridge_train" in cont_names
    assert "stage16_wave16_teacher_ll" in cont_names
