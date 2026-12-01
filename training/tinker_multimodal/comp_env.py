"""Multi-Turn Interactive Compositional Closed-Loop Environment (`CompositionalLoopEnv`).

Implements live multi-turn closed-loop numerical + visual/spectral refinement for Wave 29C Track 1:
  - `comp_pose_closed_loop`   -> `render_pose(theta, q10_theta)`
  - `comp_shader_closed_loop` -> `render_shader(theta, q10_theta)`
  - `comp_dsp_closed_loop`    -> `render_dsp(theta, q10_theta)`

Reuses the exact native rendering, comparison-image, and scoring primitives in
`tools/wave29c_compositional_workflows.py` (never duplicating rendering math).
Every tool call saves a real rendered feedback PNG in `artifact_dir` and appends a multimodal
observation message (`image_path` + exact JSON metrics) so the model visually sees its own render
and refines `delta_theta` on subsequent turns.

Strict final submission rule:
  - Non-tool-call answers are verified strictly via `verify_wave29c_prediction(row, visible)`.
  - Ending on `<tool_call>` at `max_turns` NEVER passes (`passed=False`, `reward=0.0`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOLS_DIR = str(REPO_ROOT / "tools")
_TRAINING_DIR = str(REPO_ROOT / "training")
for _p in (str(REPO_ROOT), _TOOLS_DIR, _TRAINING_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave23_web_vision_lib as w23  # noqa: E402
import wave28f_dsp_ffmpeg as w28f  # noqa: E402
import wave29c_compositional_workflows as w29c  # noqa: E402
from tinker_num.scalar_token_codec import decode_floats_q10  # noqa: E402

from . import visual_loop as vl  # noqa: E402


COMP_LOOP_KIND_TO_TOOL: dict[str, str] = {
    "comp_pose_closed_loop": "render_pose",
    "comp_shader_closed_loop": "render_shader",
    "comp_dsp_closed_loop": "render_dsp",
}

COMP_LOOP_KINDS: frozenset[str] = frozenset(COMP_LOOP_KIND_TO_TOOL.keys())


def comp_tool_name_for_row(row: dict[str, Any]) -> str:
    """Return the expected Wave 29C Track 1 tool name for `row`."""
    kind = str((row.get("verifier") or {}).get("kind") or "")
    if kind not in COMP_LOOP_KIND_TO_TOOL:
        raise ValueError(
            f"Unsupported verifier kind for CompositionalLoopEnv: {kind!r}; "
            f"expected one of {sorted(COMP_LOOP_KINDS)}"
        )
    return COMP_LOOP_KIND_TO_TOOL[kind]


def _extract_text_from_message_or_str(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, list):
        parts = [
            str(blk.get("text", ""))
            for blk in item
            if isinstance(blk, dict) and blk.get("type") == "text"
        ]
        return "\n".join(parts)
    if isinstance(item, dict):
        if "content" in item:
            return _extract_text_from_message_or_str(item["content"])
        if "text" in item:
            return str(item["text"])
    return str(item)


def _parse_comp_tool_call(tool_call_or_final: Any) -> tuple[str, dict[str, Any]] | None:
    """Parse either `<tool_call>{...}</tool_call>` blocks or native tool-call dicts/messages.

    Rejects `NaN` / `Infinity` / `-Infinity` inside tool-call JSON payloads.
    """
    if isinstance(tool_call_or_final, dict):
        # Native assistant message carrying `tool_calls` (from TmlV0Renderer or OpenAI-style)
        native_calls = tool_call_or_final.get("tool_calls")
        if isinstance(native_calls, list) and native_calls:
            tc0 = native_calls[0]
            if isinstance(tc0, dict):
                fn = tc0.get("function") if isinstance(tc0.get("function"), dict) else tc0
                name = str(fn.get("name") or "").strip()
                raw_args = fn.get("arguments", fn.get("args", {}))
                if isinstance(raw_args, str):
                    args = w29c.strict_json_loads(raw_args)
                elif isinstance(raw_args, dict):
                    args = dict(raw_args)
                else:
                    raise ValueError("Tool call 'arguments' must be a JSON object")
                if not name:
                    raise ValueError("Native tool call missing 'name'")
                if not isinstance(args, dict):
                    raise ValueError("Tool call 'arguments' must be a JSON object")
                if w29c._has_nonfinite(args):
                    raise ValueError("Non-finite float rejected in tool call arguments")
                return name, args

        # Direct dict tool-call payload: {"name": "...", "arguments": {...}}
        if ("name" in tool_call_or_final or "tool" in tool_call_or_final) and (
            "arguments" in tool_call_or_final or "args" in tool_call_or_final
        ):
            name = str(tool_call_or_final.get("name") or tool_call_or_final.get("tool") or "").strip()
            raw_args = tool_call_or_final.get("arguments", tool_call_or_final.get("args", {}))
            if isinstance(raw_args, str):
                args = w29c.strict_json_loads(raw_args)
            elif isinstance(raw_args, dict):
                args = dict(raw_args)
            else:
                raise ValueError("Tool call 'arguments' must be a JSON object")
            if not name:
                raise ValueError("Tool call missing 'name'")
            if not isinstance(args, dict):
                raise ValueError("Tool call 'arguments' must be a JSON object")
            if w29c._has_nonfinite(args):
                raise ValueError("Non-finite float rejected in tool call arguments")
            return name, args

    text = _extract_text_from_message_or_str(tool_call_or_final)
    m = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.S | re.I)
    if not m:
        m = re.search(r"<tool_call>\s*(\{.*\})\s*$", text, flags=re.S | re.I)
    if not m:
        return None

    raw = m.group(1).strip()
    raw = re.sub(r"^```(?:json)?\s*\n?", "", raw)
    raw = re.sub(r"\n?```\s*$", "", raw).strip()
    parsed = w29c.strict_json_loads(raw)
    if not isinstance(parsed, dict) or "name" not in parsed:
        raise ValueError("Tool call JSON must be an object with a 'name' field")
    name = str(parsed["name"]).strip()
    raw_args = parsed.get("arguments", parsed.get("args", {}))
    if isinstance(raw_args, str):
        args = w29c.strict_json_loads(raw_args)
    elif isinstance(raw_args, dict):
        args = dict(raw_args)
    else:
        raise ValueError("Tool call 'arguments' must be a JSON object")
    if not isinstance(args, dict):
        raise ValueError("Tool call 'arguments' must be a JSON object")
    if w29c._has_nonfinite(args):
        raise ValueError("Non-finite float rejected in tool call arguments")
    return name, args


def _decode_q10_to_theta(
    q10_str: str,
    param_order: list[str],
    param_bounds: dict[str, tuple[float, float]],
) -> dict[str, float]:
    """Decode `q10(...)` normalized `[0, 1]` vector back into physical parameter units."""
    arr, _meta = decode_floats_q10(str(q10_str))
    if int(arr.size) != len(param_order):
        raise ValueError(f"q10_theta length {int(arr.size)} != expected {len(param_order)}")
    theta: dict[str, float] = {}
    for idx, key in enumerate(param_order):
        lo, hi = param_bounds[key]
        u = float(arr[idx])
        if not math.isfinite(u):
            raise ValueError(f"Non-finite decoded q10 value for {key!r}")
        theta[key] = round(lo + u * (hi - lo), 6)
    return theta


@dataclass
class CompositionalStepResult:
    """Step result returned by `CompositionalLoopEnv.step(...)`."""

    done: bool
    reward: float
    score: float
    passed: bool
    turn: int
    is_tool_call: bool
    tool_name: str | None = None
    tool_result: dict[str, Any] = field(default_factory=dict)
    observation_message: dict[str, Any] | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    messages: list[dict[str, Any]] = field(default_factory=list)


class CompositionalLoopEnv:
    """Multi-turn closed-loop numerical + visual/spectral refinement environment for Wave 29C Track 1."""

    def __init__(
        self,
        row: dict[str, Any],
        *,
        artifact_dir: Path | str | None = None,
        max_turns: int = 5,
        obs_role: str = "tool",
        file_prefix: str | None = None,
    ) -> None:
        if max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {max_turns}")
        self.row = row
        self.verifier: dict[str, Any] = dict(row["verifier"])
        self.verifier_kind = str(self.verifier.get("kind") or "")
        self.expected_tool = comp_tool_name_for_row(row)
        self.param_order: list[str] = list(
            self.verifier.get("param_order") or self.verifier["param_names"]
        )
        self.param_bounds: dict[str, tuple[float, float]] = {
            str(k): (float(b[0]), float(b[1])) for k, b in self.verifier["param_bounds"].items()
        }
        self.max_turns = int(max_turns)
        self.obs_role = str(obs_role)
        self.file_prefix = file_prefix or re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(row.get("id", "comp")))

        self._temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
        if artifact_dir is None:
            self._temp_dir_obj = tempfile.TemporaryDirectory(prefix="comp_loop_")
            self.artifact_dir = Path(self._temp_dir_obj.name)
        else:
            self.artifact_dir = Path(artifact_dir)
            self.artifact_dir.mkdir(parents=True, exist_ok=True)

        # Lazily loaded & cached per-episode target assets
        self._target_rgb: np.ndarray | None = None
        self._dsp_x: np.ndarray | None = None
        self._dsp_y_target: np.ndarray | None = None

        self.turn: int = 0
        self.done: bool = False
        self.messages: list[dict[str, Any]] = []
        self.history: list[CompositionalStepResult] = []
        self.theta_history: list[dict[str, Any]] = []
        self.theta_0: dict[str, float] | None = None
        self.last_theta: dict[str, float] | None = None
        self.reset()

    def close(self) -> None:
        if self._temp_dir_obj is not None:
            self._temp_dir_obj.cleanup()
            self._temp_dir_obj = None

    def __enter__(self) -> CompositionalLoopEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def reset(self) -> list[dict[str, Any]]:
        """Reset episode state and return initial prompt messages (all pre-assistant messages)."""
        self.turn = 0
        self.done = False
        self.history = []
        self.theta_history = []
        self.theta_0 = None
        self.last_theta = None

        init_msgs: list[dict[str, Any]] = []
        for msg in self.row.get("messages") or []:
            if msg.get("role") == "assistant":
                break
            init_msgs.append(dict(msg))
        self.messages = init_msgs
        return list(self.messages)

    def _next_obs_path(self, tool_name: str) -> Path:
        return self.artifact_dir / f"{self.file_prefix}__t{self.turn}_{tool_name}.png"

    def _get_target_rgb(self) -> np.ndarray:
        if self._target_rgb is None:
            tgt_path = w23.resolve_repo_path(self.verifier["target_png"])
            with Image.open(tgt_path) as im:
                self._target_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        return self._target_rgb

    def _get_dsp_signals(self) -> tuple[np.ndarray, np.ndarray, float, str]:
        fs = float(self.verifier["fs"])
        dsp_mode = str(self.verifier["dsp_mode"])
        if self._dsp_x is None or self._dsp_y_target is None:
            inp_path = w23.resolve_repo_path(self.verifier["input_npy"])
            self._dsp_x = np.load(inp_path).astype(np.float32)
            self._dsp_y_target = w29c._apply_dsp_chain(
                self._dsp_x, fs, self.verifier["gt_theta"], dsp_mode
            )
        return self._dsp_x, self._dsp_y_target, fs, dsp_mode

    def _extract_candidate_theta(
        self, arguments: dict[str, Any]
    ) -> tuple[dict[str, float], dict[str, float] | None, str | None]:
        """Extract validated `theta` (from dict or positional list `theta`, `delta_theta` + previous `theta`, or `q10_theta`)."""
        raw_theta = arguments.get("theta")
        raw_delta = arguments.get("delta_theta")
        raw_q10 = arguments.get("q10_theta")

        delta_dict: dict[str, float] | None = None
        if isinstance(raw_delta, str) and raw_delta.strip():
            raw_delta = w29c.strict_json_loads(raw_delta)
        if isinstance(raw_delta, dict):
            delta_dict = {}
            for k in self.param_order:
                if k in raw_delta:
                    val = raw_delta[k]
                    if not w29c._is_finite_num(val):
                        raise ValueError(f"Non-finite delta_theta.{k}")
                    delta_dict[k] = float(val)
        elif isinstance(raw_delta, (list, tuple)):
            ok_d, parsed_d, err_d = w29c._coerce_theta_mapping(
                raw_delta, self.param_order, field_name="delta_theta"
            )
            if not ok_d or parsed_d is None:
                raise ValueError(err_d)
            delta_dict = parsed_d
        elif raw_delta is not None:
            raise ValueError("`delta_theta` must be a JSON object or positional numeric list")

        theta_src: dict[str, Any] | None = None
        if isinstance(raw_theta, str) and raw_theta.strip():
            parsed_t = w29c.strict_json_loads(raw_theta)
            if isinstance(parsed_t, (dict, list)):
                ok_t, coerced_t, err_t = w29c._coerce_theta_mapping(
                    parsed_t, self.param_order, field_name="theta"
                )
                if not ok_t or coerced_t is None:
                    raise ValueError(err_t)
                theta_src = coerced_t
            else:
                raise ValueError("`theta` JSON string must decode to an object or numeric list")
        elif isinstance(raw_theta, (list, tuple)):
            ok_t, coerced_t, err_t = w29c._coerce_theta_mapping(
                raw_theta, self.param_order, field_name="theta"
            )
            if not ok_t or coerced_t is None:
                raise ValueError(err_t)
            theta_src = coerced_t
        elif isinstance(raw_theta, dict) and raw_theta:
            theta_src = raw_theta
        elif raw_theta is not None:
            raise ValueError("`theta` must be a JSON object or positional numeric list")
        elif all(k in arguments for k in self.param_order):
            theta_src = {k: arguments[k] for k in self.param_order}
        elif delta_dict is not None and len(delta_dict) == len(self.param_order) and self.last_theta is not None:
            theta_src = {k: self.last_theta[k] + delta_dict[k] for k in self.param_order}
        elif isinstance(raw_q10, str) and raw_q10.strip():
            theta_src = _decode_q10_to_theta(raw_q10, self.param_order, self.param_bounds)
        else:
            raise ValueError(
                f"Missing `theta` (or valid `q10_theta`) for {self.expected_tool}; "
                f"expected params {self.param_order}"
            )

        theta: dict[str, float] = {}
        for k in self.param_order:
            if k not in theta_src or not w29c._is_finite_num(theta_src[k]):
                raise ValueError(f"Missing or non-finite parameter `theta.{k}`")
            theta[k] = float(theta_src[k])

        if self.verifier_kind == "comp_pose_closed_loop" and theta.get("scale", 1.0) <= 0.0:
            raise ValueError(f"Pose `scale` must be > 0, got {theta.get('scale')}")

        # Compute effective delta from previous turn if not explicitly supplied
        if delta_dict is None and self.last_theta is not None:
            delta_dict = {k: round(theta[k] - self.last_theta[k], 6) for k in self.param_order}

        return theta, delta_dict, (str(raw_q10) if isinstance(raw_q10, str) and raw_q10.strip() else None)

    def render_pose(
        self, theta: dict[str, float], *, out_path: Path | None = None
    ) -> dict[str, Any]:
        """Execute Wave 29C Track 1A 3D pose renderer & exact metrics."""
        target_out = out_path or self._next_obs_path("render_pose")
        mesh_path = w23.resolve_repo_path(self.verifier["mesh_obj"])
        target_rgb = self._get_target_rgb()
        cand_rgb, metrics = w29c._eval_pose_candidate(
            mesh_path,
            target_rgb,
            theta,
            self.verifier["camera"],
            self.verifier["base_color"],
            int(self.verifier.get("render_size", 256)),
            float(self.verifier["min_ssim"]),
            float(self.verifier["min_iou"]),
        )
        vl.make_comparison_png(target_rgb, cand_rgb, target_out)
        return {"image_path": vl._to_repo_rel_or_abs(target_out), **metrics}

    def render_shader(
        self, theta: dict[str, float], *, out_path: Path | None = None
    ) -> dict[str, Any]:
        """Execute Wave 29C Track 1B WebGL2 GLSL shader renderer & exact metrics."""
        target_out = out_path or self._next_obs_path("render_shader")
        target_rgb = self._get_target_rgb()
        worker = w29c._get_glsl_worker()
        cand_rgb, metrics = w29c._eval_shader_candidate(
            worker,
            str(self.verifier["glsl_template"]),
            str(self.verifier["input_scene"]),
            target_rgb,
            theta,
            float(self.verifier["min_ssim"]),
            float(self.verifier["max_l1"]),
        )
        vl.make_comparison_png(target_rgb, cand_rgb, target_out)
        return {"image_path": vl._to_repo_rel_or_abs(target_out), **metrics}

    def render_dsp(
        self, theta: dict[str, float], *, out_path: Path | None = None
    ) -> dict[str, Any]:
        """Execute Wave 29C Track 1C scipy.signal DSP chain renderer & exact metrics."""
        target_out = out_path or self._next_obs_path("render_dsp")
        x, y_target, fs, dsp_mode = self._get_dsp_signals()
        y_cand, metrics = w29c._eval_dsp_candidate(
            x,
            y_target,
            fs,
            theta,
            dsp_mode,
            float(self.verifier["min_snr_db"]),
            float(self.verifier["max_fft_l2"]),
        )
        w28f.render_spectrum_comparison_png(y_target, y_cand, fs, target_out)
        return {"image_path": vl._to_repo_rel_or_abs(target_out), **metrics}

    def _dispatch_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool_name != self.expected_tool:
            return {
                "image_path": None,
                "passed": False,
                "score": 0.0,
                "error": f"wrong_tool_for_task:{tool_name}; expected {self.expected_tool}",
            }

        try:
            theta, delta_theta, raw_q10 = self._extract_candidate_theta(arguments)
        except Exception as exc:
            return {
                "image_path": None,
                "passed": False,
                "score": 0.0,
                "error": f"invalid_theta:{exc}",
            }

        try:
            if tool_name == "render_pose":
                result = self.render_pose(theta)
            elif tool_name == "render_shader":
                result = self.render_shader(theta)
            elif tool_name == "render_dsp":
                result = self.render_dsp(theta)
            else:
                raise AssertionError(f"Unhandled tool: {tool_name}")
        except Exception as exc:
            return {
                "image_path": None,
                "passed": False,
                "score": 0.0,
                "error": f"render_error:{type(exc).__name__}:{exc}",
            }

        # Record theta refinement trajectory
        if self.theta_0 is None:
            self.theta_0 = dict(theta)
        self.last_theta = dict(theta)
        self.theta_history.append(
            {
                "turn": self.turn,
                "tool": tool_name,
                "theta": dict(theta),
                "delta_theta": dict(delta_theta) if delta_theta is not None else None,
                "q10_theta": raw_q10,
                "score": float(result.get("score", 0.0)),
                "passed": bool(result.get("passed", False)),
            }
        )
        return result

    def _build_assistant_message(self, tool_call_or_final: Any, thinking: str | None) -> dict[str, Any]:
        if isinstance(tool_call_or_final, dict) and tool_call_or_final.get("role") == "assistant":
            return dict(tool_call_or_final)
        if isinstance(tool_call_or_final, dict) and (
            "name" in tool_call_or_final or "tool" in tool_call_or_final
        ):
            tname = str(tool_call_or_final.get("name") or tool_call_or_final.get("tool"))
            targs = tool_call_or_final.get("arguments", tool_call_or_final.get("args", {}))
            text = vl.format_tool_call(tname, dict(targs or {}))
        elif isinstance(tool_call_or_final, list):
            return {"role": "assistant", "content": list(tool_call_or_final)}
        else:
            text = str(tool_call_or_final)

        if thinking is not None:
            return {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking.strip()},
                    {"type": "text", "text": text},
                ],
            }
        return {"role": "assistant", "content": text}

    def _build_observation_message(self, tool_name: str, result: dict[str, Any]) -> dict[str, Any]:
        parts: list[dict[str, Any]] = []
        img_path = result.get("image_path")
        if img_path:
            parts.append({"type": "image_path", "path": str(img_path)})
        payload = {
            "tool": tool_name,
            "turn": self.turn,
            **{k: v for k, v in result.items() if k != "image_path"},
        }
        parts.append({"type": "text", "text": json.dumps(payload, ensure_ascii=False)})
        return {"role": self.obs_role, "content": parts}

    def step(
        self,
        tool_call_or_final: str | dict[str, Any] | list[dict[str, Any]],
        *,
        thinking: str | None = None,
    ) -> CompositionalStepResult:
        """Advance the closed-loop environment by one assistant turn."""
        if self.done:
            raise RuntimeError("CompositionalLoopEnv episode is already done; call reset() before stepping again.")

        self.turn += 1
        asst_msg = self._build_assistant_message(tool_call_or_final, thinking)
        self.messages.append(asst_msg)

        parsed_call: tuple[str, dict[str, Any]] | None = None
        parse_error: str | None = None
        try:
            parsed_call = _parse_comp_tool_call(tool_call_or_final)
        except Exception as exc:
            parse_error = f"malformed_tool_call:{exc}"

        if parse_error is not None:
            tool_res = {"image_path": None, "passed": False, "score": 0.0, "error": parse_error}
            obs_msg = self._build_observation_message(self.expected_tool, tool_res)
            self.messages.append(obs_msg)
            self.done = self.turn >= self.max_turns
            step_metrics = dict(tool_res)
            if self.done:
                step_metrics["reason"] = "no_final_submission_at_max_turns"
            step_res = CompositionalStepResult(
                done=self.done,
                reward=0.0,
                score=0.0,
                passed=False,
                turn=self.turn,
                is_tool_call=True,
                tool_name=None,
                tool_result=tool_res,
                observation_message=obs_msg,
                metrics=step_metrics,
                messages=list(self.messages),
            )
            self.history.append(step_res)
            return step_res

        if parsed_call is not None:
            tool_name, arguments = parsed_call
            tool_res = self._dispatch_tool(tool_name, arguments)
            obs_msg = self._build_observation_message(tool_name, tool_res)
            self.messages.append(obs_msg)
            self.done = self.turn >= self.max_turns
            tool_passed = bool(tool_res.get("passed"))
            tool_score = float(tool_res.get("score", 0.0))

            # STRICT final submission rule: ending on `<tool_call>` at max_turns NEVER passes!
            if self.done:
                step_passed = False
                step_score = 0.0
                step_reward = 0.0
                step_metrics = {
                    **tool_res,
                    "tool_passed": tool_passed,
                    "tool_score": tool_score,
                    "passed": False,
                    "score": 0.0,
                    "reason": "no_final_submission_at_max_turns",
                }
            else:
                step_passed = tool_passed
                step_score = tool_score
                step_reward = 0.0
                step_metrics = dict(tool_res)

            step_res = CompositionalStepResult(
                done=self.done,
                reward=step_reward,
                score=step_score,
                passed=step_passed,
                turn=self.turn,
                is_tool_call=True,
                tool_name=tool_name,
                tool_result=tool_res,
                observation_message=obs_msg,
                metrics=step_metrics,
                messages=list(self.messages),
            )
            self.history.append(step_res)
            return step_res

        # Final non-tool-call submission -> strict Wave 29C deterministic verification!
        final_text = _extract_text_from_message_or_str(asst_msg)
        ver = w29c.verify_wave29c_prediction(self.row, pred_text=final_text)
        passed = bool(ver.get("passed"))
        score = float(ver.get("score", 0.0))
        self.done = True
        step_res = CompositionalStepResult(
            done=True,
            reward=score,
            score=score,
            passed=passed,
            turn=self.turn,
            is_tool_call=False,
            tool_name=None,
            tool_result={},
            observation_message=None,
            metrics=ver,
            messages=list(self.messages),
        )
        self.history.append(step_res)
        return step_res


__all__ = [
    "COMP_LOOP_KINDS",
    "COMP_LOOP_KIND_TO_TOOL",
    "CompositionalLoopEnv",
    "CompositionalStepResult",
    "comp_tool_name_for_row",
]
