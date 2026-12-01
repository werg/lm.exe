"""Multi-Turn Interactive Native 3D CAD & Mesh Processing Environment (`MeshCadEnv`).

Upgrades Wave 24B (`native-trimesh-boolean-csg`, `native-mesh-repair-export`,
`native-svg-shapely-extrude`) from blind one-shot Python scripts into a genuine
engineering inspect-run-verify loop backed by real `trimesh`, `manifold3d`, and `shapely`:
  - `inspect_mesh()`      - Inspect topological/geometric properties of the raw input mesh
                            (`num_vertices`, `num_faces`, `is_watertight`, `is_winding_consistent`,
                            `signed_volume`, `surface_area`, `bounds`, `centroid`, `extents`,
                            `degenerate_faces`, `duplicate_faces`, `euler_number`).
  - `run_cad(python_code)` - Execute candidate `trimesh`/`manifold3d`/`shapely` script in the
                             Wave 24B sandbox, run exact invariant + visual checks, and return
                             exact error/metric diagnostics (`vol_ok`, `area_ok`, `wt_ok`,
                             `inertia_ok`, `chamfer_3d`, `mean_ssim`, `mean_iou`, `passed`).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import io
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOLS_DIR = str(REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import wave24_3d_lib as w24  # noqa: E402
import wave24b_native_3d as w24b  # noqa: E402
from .visual_loop import (  # noqa: E402
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    _to_repo_rel_or_abs,
    compute_visual_diagnostics,
    format_tool_call,
    make_comparison_png,
    parse_tool_call,
)


def format_mesh_cad_contract(*, has_input_mesh: bool, max_turns: int = 4) -> str:
    tools = []
    if has_input_mesh:
        tools.append(
            "- `inspect_mesh()` — inspect the raw input `trimesh.Trimesh` (`num_vertices`, `num_faces`, "
            "`is_watertight`, `is_winding_consistent`, `signed_volume`, `surface_area`, `bounds`, `extents`, "
            "`degenerate_faces`, `duplicate_faces`, `boundary_edges`, `defect_summary`)."
        )
    tools.append(
        "- `run_cad(python_code)` — execute your candidate Python script in the native `trimesh`/`manifold3d`/"
        "`shapely` sandbox, render `TARGET | CANDIDATE | 3x DIFF` (ISO + FRONT) when a mesh is produced, and return "
        "exact verification metrics/errors (`passed`, `reason`, `vol_ok`, `area_ok`, `wt_ok`, `inertia_ok`, "
        "`chamfer_3d`, `mean_ssim`, `mean_iou`, `diagnostics`)."
    )
    return (
        f"Native 3D CAD inspection tools available (up to {max_turns - 1} tool calls before final answer):\n"
        + "\n".join(tools)
        + "\nTo invoke a tool, emit ONLY:\n"
        f"{TOOL_CALL_OPEN}\n"
        '{"name": "<tool_name>", "arguments": {...}}\n'
        f"{TOOL_CALL_CLOSE}\n"
        "Inspect the returned diagnostics and render diff, iterate until `passed` is `true`, then emit ONLY the final Python code."
    )


def inspect_trimesh_file(mesh_path: Path) -> dict[str, Any]:
    """Return deterministic topological & geometric diagnostics for any real mesh file (.obj/.stl/.glb/.ply/.off)."""
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    n_verts = int(len(mesh.vertices))
    n_faces = int(len(mesh.faces))
    n_nondeg = int(np.sum(mesh.nondegenerate_faces())) if n_faces > 0 else 0
    n_unique = int(np.sum(mesh.unique_faces())) if n_faces > 0 else 0
    deg_faces = max(0, n_faces - n_nondeg)
    dup_faces = max(0, n_faces - n_unique)
    ref_verts = int(len(np.unique(mesh.faces))) if n_faces > 0 else 0
    unref_verts = max(0, n_verts - ref_verts)

    boundary_edges = 0
    non_manifold_edges = 0
    if n_faces > 0:
        edges = np.sort(mesh.edges, axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        boundary_edges = int(np.sum(counts == 1))
        non_manifold_edges = int(np.sum(counts > 2))

    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    ext = bounds[1] - bounds[0]
    signed_vol = float(mesh.volume)
    is_wt = bool(mesh.is_watertight)
    is_wind = bool(mesh.is_winding_consistent)

    defects: list[str] = []
    if not is_wt:
        defects.append("non_watertight")
    if not is_wind:
        defects.append("inconsistent_winding")
    if signed_vol < 0.0:
        defects.append("negative_signed_volume")
    if deg_faces > 0:
        defects.append(f"degenerate_faces:{deg_faces}")
    if dup_faces > 0:
        defects.append(f"duplicate_faces:{dup_faces}")
    if unref_verts > 0:
        defects.append(f"unreferenced_vertices:{unref_verts}")
    if boundary_edges > 0:
        defects.append(f"open_boundary_edges:{boundary_edges}")
    if non_manifold_edges > 0:
        defects.append(f"non_manifold_edges:{non_manifold_edges}")

    return {
        "file_format": mesh_path.suffix.lower().lstrip("."),
        "num_vertices": n_verts,
        "num_faces": n_faces,
        "degenerate_faces": deg_faces,
        "duplicate_faces": dup_faces,
        "unreferenced_vertices": unref_verts,
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "is_watertight": is_wt,
        "is_winding_consistent": is_wind,
        "is_volume": bool(mesh.is_volume),
        "has_inverted_winding": bool(signed_vol < 0.0),
        "signed_volume": round(signed_vol, 6),
        "surface_area": round(float(mesh.area), 6),
        "bounds_min": [round(float(x), 5) for x in bounds[0]],
        "bounds_max": [round(float(x), 5) for x in bounds[1]],
        "extents": [round(float(x), 5) for x in ext],
        "centroid": [round(float(x), 5) for x in mesh.centroid],
        "euler_number": int(mesh.euler_number),
        "defect_summary": defects,
    }


@dataclass
class MeshCadStepResult:
    turn: int
    is_tool_call: bool
    done: bool
    passed: bool
    reward: float
    tool_name: str | None = None
    tool_result: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    observation_message: dict[str, Any] | None = None


class MeshCadEnv:
    """Multi-turn interactive native `trimesh`/`manifold3d`/`shapely` CAD environment."""

    def __init__(
        self,
        row: dict[str, Any],
        *,
        artifact_dir: Path | None = None,
        max_turns: int = 4,
        obs_role: str = "tool",
        file_prefix: str | None = None,
        render_diff: bool = True,
    ) -> None:
        self.row = copy.deepcopy(row)
        self.max_turns = max(1, int(max_turns))
        self.obs_role = obs_role
        self.file_prefix = file_prefix or str(row.get("id") or "meshcad")
        self.render_diff = bool(render_diff)
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if artifact_dir is None:
            self.artifact_dir: Path | None = None
        else:
            self.artifact_dir = Path(artifact_dir)
            self.artifact_dir.mkdir(parents=True, exist_ok=True)
        v = self.row.get("verifier") or {}
        self.mesh_rel: str | None = (
            v.get("messy_mesh_obj")
            or v.get("mesh_obj")
            or v.get("messy_mesh_path")
            or v.get("mesh_path")
        )
        self.turn = 0
        self.done = False
        self.last_code: str = ""
        self.messages: list[dict[str, Any]] = []
        self.history: list[MeshCadStepResult] = []
        self.reset()

    def close(self) -> None:
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def __enter__(self) -> "MeshCadEnv":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def reset(self) -> list[dict[str, Any]]:
        self.turn = 0
        self.done = False
        self.last_code = ""
        self.history = []
        raw_msgs = list(self.row.get("messages") or [])
        if raw_msgs and raw_msgs[-1].get("role") == "assistant":
            raw_msgs = raw_msgs[:-1]
        base_msgs = copy.deepcopy(raw_msgs)
        contract = format_mesh_cad_contract(has_input_mesh=bool(self.mesh_rel), max_turns=self.max_turns)
        for m in reversed(base_msgs):
            if m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str):
                    if "run_cad(" not in c:
                        m["content"] = f"{c.rstrip()}\n\n{contract}"
                elif isinstance(c, list):
                    joined = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
                    if "run_cad(" not in joined:
                        c.append({"type": "text", "text": f"\n\n{contract}"})
                break
        self.messages = base_msgs
        return self.messages

    def _extract_candidate_mesh_and_diag(self, code: str) -> tuple[trimesh.Trimesh | None, dict[str, Any]]:
        """Execute candidate code safely to obtain its output Trimesh for visual diff & geometry diagnostics."""
        v = self.row.get("verifier") or {}
        kind = str(v.get("kind") or "")
        diag_info: dict[str, Any] = {}
        try:
            ns = w24b.eval_native_3d_script(code)
            cand_mesh: trimesh.Trimesh | None = None
            if kind == "native_trimesh_boolean_csg" and callable(ns.get("build_cad_assembly")) and self.mesh_rel:
                in_mesh = w24b._load_clean_watertight(w24.resolve_repo_path(self.mesh_rel))
                res = ns["build_cad_assembly"](in_mesh.copy())
                if isinstance(res, trimesh.Trimesh) and len(res.faces) > 0:
                    cand_mesh = res
            elif kind == "native_mesh_repair_export" and callable(ns.get("repair_and_export")) and self.mesh_rel:
                messy = trimesh.load(w24.resolve_repo_path(self.mesh_rel), force="mesh", process=False)
                res = ns["repair_and_export"](messy.copy())
                if isinstance(res, dict) and isinstance(res.get("data"), (bytes, bytearray)) and len(res["data"]) >= 64:
                    fmt = str(res.get("format") or v.get("expected_format") or "stl")
                    reloaded = trimesh.load(io.BytesIO(bytes(res["data"])), file_type=fmt, force="mesh")
                    if isinstance(reloaded, trimesh.Trimesh) and len(reloaded.faces) > 0:
                        cand_mesh = reloaded
            elif kind == "native_svg_shapely_extrude" and callable(ns.get("build_extruded_stl")):
                res = ns["build_extruded_stl"]()
                if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], trimesh.Trimesh) and len(res[0].faces) > 0:
                    cand_mesh = res[0]

            if cand_mesh is not None and np.isfinite(cand_mesh.vertices).all():
                diag_info = {
                    "pred_watertight": bool(cand_mesh.is_watertight),
                    "pred_winding_consistent": bool(cand_mesh.is_winding_consistent),
                    "pred_signed_volume": round(float(cand_mesh.volume), 6),
                    "pred_surface_area": round(float(cand_mesh.area), 6),
                    "pred_num_vertices": int(len(cand_mesh.vertices)),
                    "pred_num_faces": int(len(cand_mesh.faces)),
                }
                if "gt_volume" in v:
                    diag_info["target_volume"] = round(float(v["gt_volume"]), 6)
                elif isinstance(v.get("expected_metrics"), dict) and "volume" in v["expected_metrics"]:
                    diag_info["target_volume"] = round(float(v["expected_metrics"]["volume"]), 6)
                return cand_mesh, diag_info
        except Exception:
            pass
        return None, diag_info

    def _ensure_artifact_dir(self) -> Path:
        if self.artifact_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="mesh_cad_env_")
            self.artifact_dir = Path(self._temp_dir.name)
        return self.artifact_dir

    def _render_cad_diff(self, cand_mesh: trimesh.Trimesh) -> tuple[str | None, dict[str, Any] | None]:
        """Render candidate ISO+FRONT sheet and compose TARGET | CANDIDATE | 3x DIFF comparison PNG."""
        img_paths = list(self.row.get("image_paths") or [])
        if not img_paths:
            return None, None
        target_png = w24.resolve_repo_path(img_paths[-1])
        if not target_png.is_file():
            return None, None

        v = self.row.get("verifier") or {}
        kind = str(v.get("kind") or "")
        if kind == "native_trimesh_boolean_csg":
            shown_views = [("iso", 42.0, 26.0, 3.1), ("front", 0.0, 8.0, 3.1)]
            base_color = tuple(float(c) for c in v.get("base_color", [0.30, 0.58, 0.78]))
        elif kind == "native_mesh_repair_export":
            shown_views = [("iso", 42.0, 26.0, 3.1), ("front", 0.0, 8.0, 3.1)]
            base_color = (0.36, 0.62, 0.58)
        else:
            shown_views = [("iso", 38.0, 26.0, 2.95), ("front", 0.0, 5.0, 2.95)]
            base_color = tuple(float(c) for c in v.get("base_color", [0.72, 0.46, 0.32]))

        try:
            cand_views = w24b._render_trimesh_views(cand_mesh, shown_views, size=256, base_color=base_color)
            cand_sheet = w24.make_multiview_sheet(cand_views, ["iso", "front"], grid=(1, 2))
            art_dir = self._ensure_artifact_dir()
            out_png = art_dir / f"{self.file_prefix}_t{self.turn}_cad_obs.png"
            diag = compute_visual_diagnostics(target_png, cand_sheet, include_palette=False)
            make_comparison_png(target_png, cand_sheet, out_png, max_panel_dim=320)
            return _to_repo_rel_or_abs(out_png), diag
        except Exception:
            return None, None

    def _append_assistant(self, text: str, thinking: str | None = None) -> None:
        if thinking and thinking.strip():
            self.messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking.strip()},
                        {"type": "text", "text": text},
                    ],
                }
            )
        else:
            self.messages.append({"role": "assistant", "content": text})

    def step(self, assistant_text: str, *, thinking: str | None = None) -> MeshCadStepResult:
        if self.done:
            raise RuntimeError("MeshCadEnv episode is already done")
        self.turn += 1
        self._append_assistant(assistant_text, thinking=thinking)

        parsed_call: tuple[str, dict[str, Any]] | None = None
        parse_err: str | None = None
        try:
            parsed_call = parse_tool_call(assistant_text)
        except Exception as exc:
            parse_err = f"tool_call_parse_error:{exc}"

        if parse_err is not None:
            payload = {"ok": False, "error": parse_err, "remaining_turns": max(0, self.max_turns - self.turn)}
            obs = {"role": self.obs_role, "name": "mesh_cad", "content": json.dumps(payload)}
            self.messages.append(obs)
            self.done = self.turn >= self.max_turns
            res = MeshCadStepResult(
                turn=self.turn, is_tool_call=True, done=self.done, passed=False, reward=0.0,
                tool_name="mesh_cad", tool_result=payload, metrics={"passed": False, "score": 0.0},
                observation_message=obs,
            )
            self.history.append(res)
            return res

        if parsed_call is not None:
            name, args = parsed_call
            rem = max(0, self.max_turns - self.turn)
            passed = False
            score = 0.0
            img_path: str | None = None
            if name == "inspect_mesh":
                if not self.mesh_rel:
                    payload = {"ok": False, "error": "no_input_mesh_for_track", "remaining_turns": rem}
                else:
                    info = inspect_trimesh_file(w24.resolve_repo_path(self.mesh_rel))
                    payload = {"ok": True, **info, "remaining_turns": rem}
            elif name == "run_cad":
                code = str(args.get("python_code") or args.get("code") or "")
                self.last_code = code
                ver = w24b.verify_native_3d_prediction(self.row, pred_text=code)
                payload = {**ver, "remaining_turns": rem}
                cand_mesh, extra_diag = self._extract_candidate_mesh_and_diag(code)
                if extra_diag:
                    payload.update(extra_diag)
                if self.render_diff and cand_mesh is not None:
                    img_path, vis_diag = self._render_cad_diff(cand_mesh)
                    if vis_diag is not None:
                        payload["diagnostics"] = vis_diag
                    if img_path is not None:
                        payload["image_path"] = img_path
                passed = bool(ver.get("passed"))
                score = float(ver.get("score", 0.0))
                if passed:
                    payload["hint"] = "CAD verification PASSED! Emit ONLY the final verified Python code with no `<tool_call>`."
            else:
                payload = {"ok": False, "error": f"unknown_tool:{name}", "remaining_turns": rem}

            if img_path is not None:
                obs_content: Any = [
                    {"type": "image_path", "path": img_path},
                    {"type": "text", "text": json.dumps(payload, ensure_ascii=False)},
                ]
            else:
                obs_content = json.dumps(payload, ensure_ascii=False)
            obs = {"role": self.obs_role, "name": name, "content": obs_content}
            self.messages.append(obs)
            self.done = self.turn >= self.max_turns
            res = MeshCadStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=self.done,
                passed=passed if self.done else False,
                reward=score if self.done else 0.0,
                tool_name=name,
                tool_result=payload,
                metrics={"passed": passed, "score": score},
                observation_message=obs,
            )
            self.history.append(res)
            return res

        # Final submission
        ver = w24b.verify_native_3d_prediction(self.row, pred_text=assistant_text)
        passed = bool(ver.get("passed"))
        score = float(ver.get("score", 1.0 if passed else 0.0))
        self.done = True
        res = MeshCadStepResult(
            turn=self.turn, is_tool_call=False, done=True, passed=passed, reward=score, metrics=ver
        )
        self.history.append(res)
        return res


__all__ = ["MeshCadEnv", "MeshCadStepResult", "format_mesh_cad_contract", "format_tool_call", "inspect_trimesh_file"]
