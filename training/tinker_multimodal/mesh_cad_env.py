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
import json
from pathlib import Path
import sys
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
    format_tool_call,
    parse_tool_call,
)


def format_mesh_cad_contract(*, has_input_mesh: bool, max_turns: int = 4) -> str:
    tools = []
    if has_input_mesh:
        tools.append(
            "- `inspect_mesh()` — inspect the raw input `trimesh.Trimesh` (`num_vertices`, `num_faces`, "
            "`is_watertight`, `is_winding_consistent`, `signed_volume`, `surface_area`, `bounds`, `extents`, "
            "`degenerate_faces`, `duplicate_faces`)."
        )
    tools.append(
        "- `run_cad(python_code)` — execute your candidate Python script in the native `trimesh`/`manifold3d`/"
        "`shapely` sandbox and return exact verification metrics/errors (`passed`, `reason`, `vol_ok`, `area_ok`, "
        "`wt_ok`, `inertia_ok`, `chamfer_3d`, `mean_ssim`, `mean_iou`)."
    )
    return (
        f"Native 3D CAD inspection tools available (up to {max_turns - 1} tool calls before final answer):\n"
        + "\n".join(tools)
        + "\nTo invoke a tool, emit ONLY:\n"
        f"{TOOL_CALL_OPEN}\n"
        '{"name": "<tool_name>", "arguments": {...}}\n'
        f"{TOOL_CALL_CLOSE}\n"
        "Inspect the returned diagnostics and iterate until `passed` is `true`, then emit ONLY the final Python code."
    )


def inspect_trimesh_file(mesh_path: Path) -> dict[str, Any]:
    """Return deterministic topological & geometric diagnostics for a raw mesh file."""
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    n_faces = int(len(mesh.faces))
    n_nondeg = int(np.sum(mesh.nondegenerate_faces())) if n_faces > 0 else 0
    n_unique = int(np.sum(mesh.unique_faces())) if n_faces > 0 else 0
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    ext = bounds[1] - bounds[0]
    return {
        "num_vertices": int(len(mesh.vertices)),
        "num_faces": n_faces,
        "degenerate_faces": max(0, n_faces - n_nondeg),
        "duplicate_faces": max(0, n_faces - n_unique),
        "is_watertight": bool(mesh.is_watertight),
        "is_winding_consistent": bool(mesh.is_winding_consistent),
        "is_volume": bool(mesh.is_volume),
        "signed_volume": round(float(mesh.volume), 6),
        "surface_area": round(float(mesh.area), 6),
        "bounds_min": [round(float(x), 5) for x in bounds[0]],
        "bounds_max": [round(float(x), 5) for x in bounds[1]],
        "extents": [round(float(x), 5) for x in ext],
        "centroid": [round(float(x), 5) for x in mesh.centroid],
        "euler_number": int(mesh.euler_number),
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
        max_turns: int = 4,
        obs_role: str = "tool",
    ) -> None:
        self.row = copy.deepcopy(row)
        self.max_turns = max(1, int(max_turns))
        self.obs_role = obs_role
        v = self.row.get("verifier") or {}
        self.mesh_rel: str | None = v.get("messy_mesh_obj") or v.get("mesh_obj")
        self.turn = 0
        self.done = False
        self.last_code: str = ""
        self.messages: list[dict[str, Any]] = []
        self.history: list[MeshCadStepResult] = []
        self.reset()

    def reset(self) -> list[dict[str, Any]]:
        self.turn = 0
        self.done = False
        self.last_code = ""
        self.history = []
        base_msgs = copy.deepcopy(list(self.row["messages"][:-1]))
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
                passed = bool(ver.get("passed"))
                score = float(ver.get("score", 0.0))
                if passed:
                    payload["hint"] = "CAD verification PASSED! Emit ONLY the final verified Python code with no `<tool_call>`."
            else:
                payload = {"ok": False, "error": f"unknown_tool:{name}", "remaining_turns": rem}

            obs = {"role": self.obs_role, "name": name, "content": json.dumps(payload, ensure_ascii=False)}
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
