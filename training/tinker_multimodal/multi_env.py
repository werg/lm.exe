"""Unified Multi-Turn Interactive Environment Dispatcher for Stage 19+ RL & Eval.

Provides a single clean factory `create_interactive_env(row, ...)` routing any row
to its real local interactive environment:
  - `FormalLoopEnv`  (`tinker-formal-repair/v1`: live `lean` v4.36 + `dafny verify` v4.11)
  - `WebRepoEnv`     (`multifile_web_stateful`: workspace `list/read/write/patch` + live Chromium)
  - `MeshCadEnv`     (`native_trimesh_boolean_csg` / `native_mesh_repair_export` / `native_svg_shapely_extrude`:
                      live `trimesh`/`manifold3d`/`shapely` inspection + execution)
  - `VisualLoopEnv`  (SVG, HTML, 3D CSG/SDF, 3D Pose: live side-by-side `TARGET | CANDIDATE | 3x DIFF`
                      + spatial/color diagnostics)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .causal_concurrency_env import KIND as CAUSAL_CONCURRENCY_KIND, CausalConcurrencyEnv
from .comp_env import CompositionalLoopEnv
from .formal_loop import FormalLoopEnv
from .inspect_env import InspectLoopEnv
from .large_repo_env import LARGE_REPO_EXEC_LOOP_KINDS, LargeRepoExecLoopEnv
from .mesh_cad_env import MeshCadEnv
from .polyglot_exec_loop import POLYGLOT_EXEC_LOOP_KINDS, PolyglotExecLoopEnv
from .rtl_loop import RtlLoopEnv
from .solver_loop import SolverLoopEnv
from .language_probe_env import KIND as PROBE_KIND, LanguageProbeEnv
from .free_pseudo_spec_env import FreePseudoSpecEnv
from .frontier_s1_env import FrontierS1Env
from .grammar_env import KIND as GRAMMAR_KIND, GrammarEnv
from .no_crutch_env import KIND as NO_CRUTCH_KIND, NoCrutchTransformEnv
from .numerical_opt_loop_env import KIND as NUMERICAL_OPT_KIND, NumericalOptLoopEnv
from .streaming_scratch_env import KIND as STREAMING_KIND, StreamingScratchEnv
from .transform_env import KIND as TRANSFORM_KIND, TransformRepoEnv
from .transform_effects_env import KIND as TRANSFORM_EFFECTS_KIND, TransformEffectsEnv
from .ui_interaction_env import (
    BROWSER_UI_LOOP_KINDS,
    DESKTOP_UI_LOOP_KINDS,
    BrowserUiLoopEnv,
    DesktopUiLoopEnv,
)
from .visual_loop import VisualLoopEnv
from .web_repo_env import WebRepoEnv


_NATIVE_3D_KINDS = frozenset({
    "native_trimesh_boolean_csg",
    "native_mesh_repair_export",
    "native_svg_shapely_extrude",
})

_SOLVER_LOOP_KINDS = frozenset({
    "smt2_encoding_repair",
    "clingo_asp_modeling",
    "solver_loop_smt2_repair",
    "solver_loop_asp_repair",
})

_RTL_LOOP_KINDS = frozenset({
    "rtl_vcd_simulation",
    "wave28e_verilog_rtl",
    "verilog_rtl_bugfix",
    "verilog_rtl_synthesize",
    "rtl_loop_waveform_debug",
})

_SHADER_LOOP_KINDS = frozenset({
    "glsl_shader_render",
    "glsl_sim_debug",
    "glsl_vloop_refine",
})

_DSP_LOOP_KINDS = frozenset({
    "dsp_spectral_filter",
    "ffmpeg_filtergraph",
    "dsp_vloop_spectral",
})

_COMP_LOOP_KINDS = frozenset({
    "comp_pose_closed_loop",
    "comp_shader_closed_loop",
    "comp_dsp_closed_loop",
})

_COMP_SINGLE_TURN_KINDS = frozenset({
    "comp_db_browser_reload",
    "comp_midrun_fs_cli",
    "comp_midrun_gdb_x86",
    "comp_midrun_iverilog_vcd",
    "wave30_exec_json",
    "wave30b_exec_json",
    "wave31_exec_json",
    "wave32_exec_json",
    "wave34_exec_json",
    "wave35_exec_json",
    "wave36_exec_json",
    "wave37_exec_json",
    "wave38_exec_json",
    "wave39_exec_json",
})


def classify_interactive_env(row: dict[str, Any]) -> str | None:
    """Return the canonical interactive environment key for a dataset row, or `None` if single-turn only."""
    if row.get("schema") == "tinker-formal-repair/v1":
        return "formal_loop"
    if row.get("schema") == "wave28e-verilog-rtl/v1":
        return "rtl_loop"
    if row.get("schema") == "wave29b-active-inspection/v1":
        return "inspect_loop"
    v = row.get("verifier") or {}
    kind = str(v.get("kind") or "")
    if kind in _COMP_LOOP_KINDS:
        return "comp_loop"
    if kind == CAUSAL_CONCURRENCY_KIND:
        return "causal_concurrency"
    if kind in ("neural_interpreter_apply", "neural_guest_apply", "neural_package_apply") or kind in _COMP_SINGLE_TURN_KINDS or row.get("schema") == "wave29c-compositional-workflows/v1":
        return None
    if kind in (TRANSFORM_KIND, TRANSFORM_EFFECTS_KIND, GRAMMAR_KIND, PROBE_KIND, STREAMING_KIND, NO_CRUTCH_KIND, NUMERICAL_OPT_KIND) or kind in LARGE_REPO_EXEC_LOOP_KINDS or row.get("schema") == "lm-exe-large-repo/v1":
        return "large_repo_loop"
    if kind in BROWSER_UI_LOOP_KINDS or row.get("schema") == "lm-exe-browser-ui/v1":
        return "browser_ui_loop"
    if kind in DESKTOP_UI_LOOP_KINDS or row.get("schema") == "lm-exe-desktop-ui/v1":
        return "desktop_ui_loop"
    if kind in POLYGLOT_EXEC_LOOP_KINDS:
        return "polyglot_exec_loop"
    if kind.startswith("active_inspect"):
        return "inspect_loop"
    if kind in ("formal_loop_repair", "wave26c_formal_multi_lemma"):
        return "formal_loop"
    if kind in _RTL_LOOP_KINDS:
        return "rtl_loop"
    if kind in _SOLVER_LOOP_KINDS or row.get("schema") == "wave28c-constraints-logic/v1":
        return "solver_loop"
    if kind in _SHADER_LOOP_KINDS:
        return "shader_loop"
    if kind in _DSP_LOOP_KINDS:
        return "dsp_loop"
    if kind == "multifile_web_stateful":
        return "web_repo"
    if kind in _NATIVE_3D_KINDS:
        return "mesh_cad"
    return "visual_loop"


def create_interactive_env(
    row: dict[str, Any],
    *,
    artifact_dir: Path | None = None,
    max_turns: int | None = None,
    obs_role: str = "tool",
    file_prefix: str | None = None,
    repo_context: str = "stored",
    repo_store: Path | None = None,
    neural_executor: Any = None,
    neural_anchor: Any = None,
) -> Any:
    """Instantiate the matching live multi-turn environment for `row`."""
    env_kind = classify_interactive_env(row)
    if env_kind is None:
        vkind = str((row.get("verifier") or {}).get("kind") or "")
        raise ValueError(
            f"Row id={row.get('id')!r} (verifier.kind={vkind!r}) is single-turn only and has no interactive environment"
        )
    if env_kind == "causal_concurrency":
        return CausalConcurrencyEnv(row, max_turns=max_turns or 12, obs_role=obs_role)
    if env_kind == "comp_loop":
        return CompositionalLoopEnv(
            row,
            artifact_dir=artifact_dir,
            max_turns=max_turns or 5,
            obs_role=obs_role,
            file_prefix=file_prefix,
        )
    if env_kind == "large_repo_loop":
        v = row.get("verifier") or {}
        vkind = v.get("kind")
        if vkind == PROBE_KIND:
            return LanguageProbeEnv(row,artifact_dir=artifact_dir,max_turns=max_turns or 10,obs_role=obs_role,
                                    repo_context=repo_context,repo_store=repo_store)
        if vkind == GRAMMAR_KIND:
            return GrammarEnv(row, artifact_dir=artifact_dir, max_turns=max_turns or 8, obs_role=obs_role, repo_context=repo_context)
        if vkind == TRANSFORM_EFFECTS_KIND:
            return TransformEffectsEnv(row, artifact_dir=artifact_dir, max_turns=max_turns or 8, obs_role=obs_role,
                                       repo_context=repo_context, repo_store=repo_store)
        if vkind == NUMERICAL_OPT_KIND or (vkind == TRANSFORM_KIND and v.get("numerical_opt")):
            return NumericalOptLoopEnv(
                row,
                artifact_dir=artifact_dir,
                max_turns=max_turns or 12,
                obs_role=obs_role,
                repo_context=repo_context,
                repo_store=repo_store,
            )
        if vkind == NO_CRUTCH_KIND:
            return NoCrutchTransformEnv(row, artifact_dir=artifact_dir, max_turns=max_turns or 12, obs_role=obs_role,
                                        repo_context=repo_context, repo_store=repo_store)
        if vkind == STREAMING_KIND or v.get("streaming_config") is not None:
            return StreamingScratchEnv(row, artifact_dir=artifact_dir, max_turns=max_turns or 10, obs_role=obs_role,
                                       repo_context=repo_context, repo_store=repo_store)
        if vkind == TRANSFORM_KIND and (v.get("frontier_s2_mode") or row.get("frontier_s2_mode")):
            return FreePseudoSpecEnv(
                row,
                artifact_dir=artifact_dir,
                max_turns=max_turns or 8,
                obs_role=obs_role,
                repo_context=repo_context,
                repo_store=repo_store,
                neural_executor=neural_executor,
                neural_anchor=neural_anchor,
            )
        if vkind == TRANSFORM_KIND and v.get("frontier_s1"):
            return FrontierS1Env(row, artifact_dir=artifact_dir, max_turns=max_turns or 8, obs_role=obs_role,
                                 repo_context=repo_context, repo_store=repo_store)
        if vkind == TRANSFORM_KIND:
            return TransformRepoEnv(row, artifact_dir=artifact_dir, max_turns=max_turns or 8, obs_role=obs_role,
                                    repo_context=repo_context, repo_store=repo_store)
        return LargeRepoExecLoopEnv(row, artifact_dir=artifact_dir, max_turns=max_turns or 8, obs_role=obs_role, repo_context=repo_context)
    if env_kind == "browser_ui_loop":
        return BrowserUiLoopEnv(
            row,
            artifact_dir=artifact_dir,
            max_turns=max_turns or 8,
            obs_role=obs_role,
            file_prefix=file_prefix,
            image_part_type="image_path",
        )
    if env_kind == "desktop_ui_loop":
        return DesktopUiLoopEnv(
            row,
            artifact_dir=artifact_dir,
            max_turns=max_turns or 8,
            obs_role=obs_role,
            file_prefix=file_prefix,
            image_part_type="image_path",
        )
    if env_kind == "polyglot_exec_loop":
        return PolyglotExecLoopEnv(row, max_turns=max_turns or 4, obs_role=obs_role)
    if env_kind == "formal_loop":
        return FormalLoopEnv(row, max_turns=max_turns or 4, obs_role=obs_role)
    if env_kind == "rtl_loop":
        return RtlLoopEnv(row, max_turns=max_turns or 4, obs_role=obs_role)
    if env_kind == "solver_loop":
        return SolverLoopEnv(row, max_turns=max_turns or 4, obs_role=obs_role)
    if env_kind == "inspect_loop":
        return InspectLoopEnv(row, max_turns=max_turns or 5, obs_role=obs_role)
    if env_kind == "shader_loop":
        import importlib
        mod = importlib.import_module("wave28b_glsl_shaders")
        return mod.ShaderLoopEnv(
            row,
            artifact_dir=artifact_dir,
            max_turns=max_turns or 4,
            obs_role=obs_role,
            file_prefix=file_prefix,
        )
    if env_kind == "dsp_loop":
        import importlib
        mod = importlib.import_module("wave28f_dsp_ffmpeg")
        return mod.DspLoopEnv(
            row,
            artifact_dir=artifact_dir,
            max_turns=max_turns or 4,
            obs_role=obs_role,
            file_prefix=file_prefix,
        )
    if env_kind == "web_repo":
        return WebRepoEnv(
            row,
            artifact_dir=artifact_dir,
            max_turns=max_turns or 8,
            obs_role=obs_role,
            file_prefix=file_prefix,
        )
    if env_kind == "mesh_cad":
        return MeshCadEnv(
            row,
            artifact_dir=artifact_dir,
            max_turns=max_turns or 4,
            obs_role=obs_role,
            file_prefix=file_prefix,
        )
    return VisualLoopEnv(
        row,
        artifact_dir=artifact_dir,
        max_turns=max_turns or 4,
        obs_role=obs_role,
        file_prefix=file_prefix,
    )


__all__ = [
    "CausalConcurrencyEnv",
    "CompositionalLoopEnv",
    "FormalLoopEnv",
    "FreePseudoSpecEnv",
    "FrontierS1Env",
    "InspectLoopEnv",
    "MeshCadEnv",
    "NoCrutchTransformEnv",
    "NumericalOptLoopEnv",
    "RtlLoopEnv",
    "SolverLoopEnv",
    "StreamingScratchEnv",
    "VisualLoopEnv",
    "WebRepoEnv",
    "classify_interactive_env",
    "create_interactive_env",
]
