"""Tests for lm.exe Specialist Registry, Router, Stacked-LoRA Composer, and Recipe Integrity."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch

from training.tinker_js.specialist_registry import (
    FROZEN_GENERALIST_SAMPLER,
    extract_eval_headline,
    format_leaderboard_markdown,
    scan_and_update_registry,
)
from training.tinker_js.specialist_router import SpecialistRouter

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_tool(name: str):
    path = REPO_ROOT / "tools" / name
    spec = importlib.util.spec_from_file_location(name.replace("-", "_").replace(".py", ""), path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod.__name__] = mod
    spec.loader.exec_module(mod)
    return mod


def test_specialist_recipes_match_real_polyglot_tracks() -> None:
    run_spec = _load_tool("run-specialist-lora.py")
    bench_path = REPO_ROOT / "runs" / "real-polyglot-bench-v2" / "benchmark_full_15lang.jsonl"
    if not bench_path.is_file():
        return
    valid_tracks = {
        json.loads(line)["track"]
        for line in bench_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    for fam, rec in run_spec.SPECIALIST_RECIPES.items():
        cmd = rec.get("eval_cmd")
        if not cmd or "eval-polyglot-bench.py" not in cmd[0]:
            continue
        if "--tracks" in cmd:
            tracks = [t.strip() for t in cmd[cmd.index("--tracks") + 1].split(",") if t.strip()]
            for t in tracks:
                assert t in valid_tracks, f"Recipe {fam} references nonexistent polyglot track {t!r}"


def test_build_specialist_config_enables_single_epoch_and_skip_all_fail(tmp_path: Path) -> None:
    run_spec = _load_tool("run-specialist-lora.py")
    pool = tmp_path / "pool"
    pool.mkdir()
    (pool / "lang_rust_single.jsonl").write_text(
        "\n".join(json.dumps({"id": f"r{i}", "prompt": "hi"}) for i in range(12)) + "\n",
        encoding="utf-8",
    )
    cfg = run_spec.build_specialist_config(
        "lang_rust",
        oss_pool_dir=pool,
        output_dir=tmp_path / "out",
    )
    assert cfg["strict_single_epoch_rl"] is True
    assert cfg["skip_all_fail_neg_groups"] is True
    assert cfg["rl_steps"] == 2


def test_stack_and_compose_specialist_residuals_exact_equivalence() -> None:
    merge_mod = _load_tool("merge-lora-adapters.py")
    torch.manual_seed(7)
    # Test 2D dense and 3D MoE (shared_a and shared_b) exact equivalence:
    # (B_cat @ A_cat) x == (B_gen @ A_gen + alpha * B_res @ A_res) x
    a_gen = torch.randn(8, 16)
    b_gen = torch.randn(12, 8)
    a_res = torch.randn(4, 16)
    b_res = torch.randn(12, 4)

    a_cat, b_cat = merge_mod.stack_lora_pair_exact(a_gen, b_gen, [(a_res, b_res, 0.75)])
    assert a_cat.shape == (12, 16) and b_cat.shape == (12, 12)
    x = torch.randn(5, 16)
    y_exact = (x @ a_gen.T) @ b_gen.T + 0.75 * ((x @ a_res.T) @ b_res.T)
    y_cat = (x @ a_cat.T) @ b_cat.T
    torch.testing.assert_close(y_cat, y_exact, atol=1e-5, rtol=1e-5)

    # 3D MoE shared_a: A=[1, r, d_in], B=[E, d_out, r]
    a_moea_g = torch.randn(1, 8, 16)
    b_moea_g = torch.randn(3, 12, 8)
    a_moea_r = torch.randn(1, 4, 16)
    b_moea_r = torch.randn(3, 12, 4)
    ac3, bc3 = merge_mod.stack_lora_pair_exact(a_moea_g, b_moea_g, [(a_moea_r, b_moea_r, 1.0)])
    assert ac3.shape == (1, 12, 16) and bc3.shape == (3, 12, 12)
    for e in range(3):
        torch.testing.assert_close(
            bc3[e] @ ac3[0],
            b_moea_g[e] @ a_moea_g[0] + b_moea_r[e] @ a_moea_r[0],
            atol=1e-5,
            rtol=1e-5,
        )

    gen_sd = {"model.layers.0.self_attn.q_proj.lora_A.weight": a_gen, "model.layers.0.self_attn.q_proj.lora_B.weight": b_gen}
    res_sd = {"model.layers.0.self_attn.q_proj.lora_A.weight": a_res, "model.layers.0.self_attn.q_proj.lora_B.weight": b_res}
    comp_sd, rep = merge_mod.compose_specialist_residuals_state_dict(gen_sd, [(res_sd, 0.5)], target_rank=None)
    assert rep["output_ranks"] == [12]
    torch.testing.assert_close(
        comp_sd["model.layers.0.self_attn.q_proj.lora_B.weight"] @ comp_sd["model.layers.0.self_attn.q_proj.lora_A.weight"],
        b_gen @ a_gen + 0.5 * (b_res @ a_res),
        atol=1e-5,
        rtol=1e-5,
    )


def test_specialist_registry_scan_and_router(tmp_path: Path) -> None:
    d_rust = tmp_path / "spec-lang_rust-v1"
    (d_rust / "train").mkdir(parents=True)
    (d_rust / "eval-polyglot").mkdir(parents=True)
    (d_rust / "train" / "summary.json").write_text(
        json.dumps({"rl_steps": 5, "sampler_checkpoint": "tinker://rust-sampler", "training_checkpoint": "tinker://rust-state"}),
        encoding="utf-8",
    )
    (d_rust / "eval-polyglot" / "summary.json").write_text(
        json.dumps({"overall": {"successes": 4, "executions": 10, "task_accuracy": 0.4}}),
        encoding="utf-8",
    )
    (d_rust / "spec_lang_rust_v1_residual_r16.safetensors").write_bytes(b"0" * 1024)
    (d_rust / "residual_r16_report.json").write_text(
        json.dumps({"target_rank": 16, "mean_energy_retained_by_rank": {"16": 0.812}, "pruned_spec_ckpt": True}),
        encoding="utf-8",
    )

    reg = scan_and_update_registry(tmp_path)
    assert "spec-lang_rust-v1" in reg["specialists"]
    assert reg["specialists"]["spec-lang_rust-v1"]["eval"]["passed"] == 4
    assert "4/10 (40.0%)" in format_leaderboard_markdown(reg)
    assert extract_eval_headline(d_rust)["score"] == 0.4

    router = SpecialistRouter(reg)
    dec_rust = router.route(file_paths=["src/main.rs"])
    assert dec_rust.specialist_id == "spec-lang_rust-v1"
    assert dec_rust.sampler_checkpoint == "tinker://rust-sampler"
    assert dec_rust.residual_file is not None

    dec_unknown = router.route(language="zig")
    assert dec_unknown.specialist_id is None
    assert dec_unknown.sampler_checkpoint == FROZEN_GENERALIST_SAMPLER
