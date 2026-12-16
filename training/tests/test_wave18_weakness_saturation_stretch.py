"""Comprehensive verification tests for Wave 18: Weakness-Killer & Saturation-Stretch Pack
(`runs/stage14-wave18-weakness-saturation-stretch/`, 48 unique pinned-SHA real-OSS repos:
 36 train / 12 dev + 36 strict `max_top_line == 1` teacher_ll rows).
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

from stage18_wave18_common import (  # noqa: E402
    FORBIDDEN_EVAL_LANGS,
    NEUTRAL_DIRECT_EXEC_SYSTEM,
    PILLAR_A_TRACK,
    PILLAR_B_TRACK,
    PILLAR_C_TRACK,
    WAVE18_OSS_LICENSES,
    audit_teacher_ll_row,
    check_prompt_neutrality,
    file_sha256,
    grade_direct_exec,
    grade_exec_and_patch,
    has_bug_comment,
    make_gold_and_neg_plans,
    run_live_plan_episode,
)
from stage18_wave18_pillar_c import (  # noqa: E402
    FREE_PSEUDO_18C4_SPECS,
    HVAR_18C4_SPEC,
)
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_js.runner import _messages_declare_tool  # noqa: E402
from tinker_multilang.reactive import ReactiveSession  # noqa: E402
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env  # noqa: E402

W18_DIR = REPO_ROOT / "runs" / "stage14-wave18-weakness-saturation-stretch"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_wave18_counts_provenance_neutrality_strict_top1_and_zero_leakage() -> None:
    vtr = _read_jsonl(W18_DIR / "vloop_train.jsonl")
    vdv = _read_jsonl(W18_DIR / "vloop_dev.jsonl")
    btr = _read_jsonl(W18_DIR / "bridge_train.jsonl")
    bdv = _read_jsonl(W18_DIR / "bridge_dev.jsonl")
    str_ = _read_jsonl(W18_DIR / "single_train.jsonl")
    sdv = _read_jsonl(W18_DIR / "single_dev.jsonl")
    tll = _read_jsonl(W18_DIR / "teacher_ll.jsonl")

    assert (len(vtr), len(vdv)) == (14, 5)
    assert (len(btr), len(bdv)) == (13, 4)
    assert (len(str_), len(sdv)) == (9, 3)
    assert len(tll) == 36

    train_rows = vtr + btr + str_
    dev_rows = vdv + bdv + sdv
    all_rows = train_rows + dev_rows
    assert (len(train_rows), len(dev_rows), len(all_rows)) == (36, 12, 48)

    # 48 unique real-OSS repos, 48 unique 40-char commit SHAs, 48 unique task IDs
    repos = {r["repo_url"].lower() for r in all_rows}
    shas = {r["commit_sha"] for r in all_rows}
    ids = {r["id"] for r in all_rows}
    assert len(repos) == 48
    assert len(shas) == 48
    assert len(ids) == 48

    # Strict train/dev disjointness
    assert {r["repo_url"].lower() for r in train_rows}.isdisjoint({r["repo_url"].lower() for r in dev_rows})
    assert {r["commit_sha"] for r in train_rows}.isdisjoint({r["commit_sha"] for r in dev_rows})
    assert {r["id"] for r in train_rows}.isdisjoint({r["id"] for r in dev_rows})

    # Per-pillar exact counts: 18A=12/4, 18B=9/3, 18C=15/5
    by_track_split = Counter((r["track"], r["split"]) for r in all_rows)
    assert by_track_split[(PILLAR_A_TRACK, "train")] == 12
    assert by_track_split[(PILLAR_A_TRACK, "dev")] == 4
    assert by_track_split[(PILLAR_B_TRACK, "train")] == 9
    assert by_track_split[(PILLAR_B_TRACK, "dev")] == 3
    assert by_track_split[(PILLAR_C_TRACK, "train")] == 15
    assert by_track_split[(PILLAR_C_TRACK, "dev")] == 5

    # Pillar 18A family counts: 6/2 crash, 4/1 host_fault, 2/1 no_overheal
    p18a = [r for r in all_rows if r["track"] == PILLAR_A_TRACK]
    fam_split = Counter((r["bug_family"], r["split"]) for r in p18a)
    assert fam_split[("deep_crossfile_crash", "train")] == 6
    assert fam_split[("deep_crossfile_crash", "dev")] == 2
    assert fam_split[("stateful_host_fault_world", "train")] == 4
    assert fam_split[("stateful_host_fault_world", "dev")] == 1
    assert fam_split[("unhinted_adversarial_no_overheal", "train")] == 2
    assert fam_split[("unhinted_adversarial_no_overheal", "dev")] == 1

    # Provenance, AlienLangBench disjointness, Pillar 18A neutral prompt symmetry
    pillar_a_sys_prompts = set()
    for r in all_rows:
        assert r["repo_url"].startswith("https://github.com/")
        assert len(r["commit_sha"]) == 40 and r["oss_commit"] == r["commit_sha"]
        assert r["license"] in WAVE18_OSS_LICENSES
        assert isinstance(r.get("file_paths"), list) and len(r["file_paths"]) >= 1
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

    # teacher_ll.jsonl STRICT max_top_line == 1, length, and zero-dev-leak audit
    dev_ids = {r["id"] for r in dev_rows}
    for tr in tll:
        assert tr["split"] == "train"
        assert tr["id"] not in dev_ids
        cap = 4500 if tr["track"] == PILLAR_B_TRACK else 6500
        st = audit_teacher_ll_row(tr, max_chars=cap, max_top_line=1)
        assert st["max_top_line"] == 1

    # Manifest & audit_report invariants
    manifest = json.loads((W18_DIR / "manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((W18_DIR / "audit_report.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["total_tasks"] == 48
    assert manifest["counts"]["train_total"] == 36
    assert manifest["counts"]["dev_total"] == 12
    assert manifest["counts"]["teacher_ll_rows"] == 36
    assert audit["passed"] is True
    assert audit["leak_check"]["passed"] is True
    assert audit["leak_check"]["total_global_overlaps"] == 0
    assert audit["leak_check"]["total_train_dev_overlaps"] == 0
    assert audit["alienlangbench_disjoint"] is True
    assert audit["teacher_ll_max_top_line"] == 1
    assert audit["peak_rss_mib"] < 600.0


def test_wave18_disk_reload_single_and_bridge_gold_and_neg() -> None:
    single_rows = _read_jsonl(W18_DIR / "single_train.jsonl") + _read_jsonl(W18_DIR / "single_dev.jsonl")
    bridge_rows = _read_jsonl(W18_DIR / "bridge_train.jsonl") + _read_jsonl(W18_DIR / "bridge_dev.jsonl")
    assert len(single_rows) == 12
    assert len(bridge_rows) == 17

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


def test_wave18_disk_reload_vloop_gold_and_neg() -> None:
    vloop_rows = _read_jsonl(W18_DIR / "vloop_train.jsonl") + _read_jsonl(W18_DIR / "vloop_dev.jsonl")
    assert len(vloop_rows) == 19

    c_gold_map: dict[str, tuple[list[str], dict[str, str]]] = {}
    for sp in FREE_PSEUDO_18C4_SPECS:
        c_gold_map[sp["id"]] = (
            ["dst://roundtrip.py"],
            {"dst://spec.pseudo": sp["spec_pseudo"].strip() + "\n", "dst://roundtrip.py": sp["roundtrip_py"]},
        )
    c_gold_map[HVAR_18C4_SPEC["id"]] = (["src://hvar_spec.txt", "dst://main.py"], {"dst://main.py": HVAR_18C4_SPEC["gold_py"]})

    for row in vloop_rows:
        tid = row["id"]
        assert classify_interactive_env(row) == "large_repo_loop"
        ws_tar = Path(row["verifier"]["workspace_tar_gz"])
        if not ws_tar.is_absolute():
            ws_tar = REPO_ROOT / row["verifier"]["workspace_tar_gz"]
            if not ws_tar.is_file():
                ws_tar = W18_DIR / row["verifier"]["workspace_tar_gz"]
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
                r1 = env.step("<tool_call>" + json.dumps({"name": "repo.read", "arguments": {"path": v["entry_file"], "start_line": 1, "end_line": 80}}) + "</tool_call>")
                assert not r1.done and r1.tool_result.get("ok")
                r2 = env.step(f"```json\n{gold_json}\n```")
                assert r2.done and r2.passed
            with LargeRepoExecLoopEnv(row, max_turns=4) as nenv:
                nenv.reset()
                nr = nenv.step(f"```json\n{neg_json}\n```")
                assert nr.done and not nr.passed
        else:
            read_files, write_map = c_gold_map[tid]
            gold_plan, neg_plan = make_gold_and_neg_plans(
                read_files=read_files, gold_files=write_map,
                think_inspect=f"Inspect {tid}.", think_design=f"Implement {tid}.",
                think_verify="Run tests.", summary=f"Done {tid}.",
            )
            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=W18_DIR, max_turns=10)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=W18_DIR, max_turns=6)
            assert gr["passed"] and not nr["passed"]


def test_wave18_configs_eval_and_prefix_repair_wiring() -> None:
    s14_rl = json.loads((REPO_ROOT / "training/configs/inkling-v17-stage14-closing-consolidation-rl.json").read_text(encoding="utf-8"))
    for sec in ("likelihood_rl_sources", "bridge_sources", "single_turn_sources", "visual_loop_sources"):
        matches = [x for x in s14_rl[sec] if "stage18_wave18" in x["name"]]
        assert len(matches) == 1, f"Stage 14 RL missing Wave 18 in {sec}"
        assert (REPO_ROOT / matches[0]["path"]).is_file(), f"Missing file: {matches[0]['path']}"

    for rel_sft in (
        "training/configs/inkling-v17-stage14-champion-polish.json",
        "training/configs/inkling-v17-stage15-rank128-full-consolidation.json",
    ):
        cfg = json.loads((REPO_ROOT / rel_sft).read_text(encoding="utf-8"))
        matches = [x for x in cfg["sft_sources"] if "stage14-wave18-weakness-saturation-stretch/teacher_ll.jsonl" in x["path"]]
        assert len(matches) == 1, f"{rel_sft} missing Wave 18 teacher_ll.jsonl"
        assert matches[0]["repeat"] == 3
        assert (REPO_ROOT / matches[0]["path"]).is_file()

    spec = importlib.util.spec_from_file_location("eval_s5", REPO_ROOT / "tools/eval-stage5-operators.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    w18_tasks, w18_leaks, _ = mod.load_held_panel(["stage18_wave18_weakness_saturation_stretch"])
    assert len(w18_tasks) == 12 and w18_leaks == 0
    w18_exp, w18_exp_leaks, _ = mod.load_held_panel(["stage18_wave18_weakness_saturation_stretch"], expanded=True)
    assert len(w18_exp) == 12 and w18_exp_leaks == 0

    spec2 = importlib.util.spec_from_file_location("pr_ll", REPO_ROOT / "tools/build-onpolicy-prefix-repair-ll.py")
    mod2 = importlib.util.module_from_spec(spec2)
    assert spec2 and spec2.loader
    spec2.loader.exec_module(mod2)
    blocked = mod2._collect_held_out_ids()
    assert {t["id"] for t in w18_tasks}.issubset(blocked)
    cont_names = {name for name, _ in mod2.CONTINUATION_SOURCES}
    assert "stage18_wave18_bridge_train" in cont_names
    assert "stage18_wave18_teacher_ll" in cont_names
