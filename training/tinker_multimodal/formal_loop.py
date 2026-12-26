"""Multi-Turn Interactive Formal Verification Loop (`FormalLoopEnv`) for Lean 4 & Dafny 4.

Upgrades single-shot Wave 22C proof/contract repair (`tinker-formal-repair/v1`) into a
genuine multi-turn compiler/verifier feedback loop using real local `lean` (v4.36.0) and
`dafny verify` (v4.11.0):
  - Tools: `check_lean(code)` / `check_dafny(code)`
  - Returns exact structured compiler/verifier diagnostics (tactic goal states, line
    numbers, type mismatches, Dafny verification counterexamples, anti-cheat & contract
    preservation flags) across up to `max_turns` turns.
  - Uses the same `<tool_call>...</tool_call>` wire format as `VisualLoopEnv` so one
    unified RL trainer & distillation recorder can run both seamlessly.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOLS_DIR = str(REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import wave22c_formal_native as w22c  # noqa: E402
from .visual_loop import (  # noqa: E402
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    format_tool_call,
    parse_tool_call,
)


FORMAL_TOOL_SPECS: dict[str, dict[str, str]] = {
    "lean": {
        "name": "check_lean",
        "arg_key": "lean_code",
        "fence": "lean",
        "description": (
            "Run real native `lean` on your candidate Lean 4 source file (with all repo "
            "dependencies and verbatim signature/anti-cheat checks) and return `passed`, "
            "`reason`, `contractPreserved`, `cheatDetected`, and exact compiler/tactic diagnostics."
        ),
    },
    "dafny": {
        "name": "check_dafny",
        "arg_key": "dafny_code",
        "fence": "dafny",
        "description": (
            "Run real native `dafny verify` on your candidate Dafny 4 source file (with all repo "
            "dependencies and verbatim contract/anti-cheat checks) and return `passed`, "
            "`reason`, `contractPreserved`, `cheatDetected`, and exact verifier diagnostics."
        ),
    },
}


def formal_tool_spec_for_row(row: dict[str, Any]) -> dict[str, str]:
    task = row.get("task") or row
    lang = str(task.get("language") or row.get("language") or "").lower()
    if lang not in FORMAL_TOOL_SPECS:
        raise ValueError(f"Unsupported formal language for FormalLoopEnv: {lang!r}")
    return FORMAL_TOOL_SPECS[lang]


def format_formal_tool_contract(lang: str, *, max_turns: int = 4) -> str:
    spec = FORMAL_TOOL_SPECS[lang.lower()]
    name = spec["name"]
    arg_key = spec["arg_key"]
    return (
        f"Formal compiler/verifier tool available (up to {max_turns - 1} verification checks before your final answer):\n"
        f"- `{name}({arg_key})`: {spec['description']}\n"
        "To verify a candidate repair, emit ONLY a tool call block:\n"
        f"{TOOL_CALL_OPEN}\n"
        f'{{"name": "{name}", "arguments": {{"{arg_key}": "..."}}}}\n'
        f"{TOOL_CALL_CLOSE}\n"
        "Inspect the returned compiler/verifier diagnostics and refine until `passed` is `true`, "
        f"then submit ONLY the final verified ```{spec['fence']} ... ``` file without `<tool_call>`."
    )


def _clip_diagnostic(text: str, max_chars: int = 2400) -> str:
    s = str(text or "").strip()
    if len(s) <= max_chars:
        return s
    head = s[: int(max_chars * 0.65)].rstrip()
    tail = s[-int(max_chars * 0.30) :].lstrip()
    return f"{head}\n... [truncated {len(s) - max_chars} chars] ...\n{tail}"


def parse_formal_diagnostics(lang: str, diag: str) -> dict[str, Any]:
    """Extract structured error line numbers, categories, and headline from Lean 4 / Dafny 4 output."""
    text = str(diag or "").strip()
    lines: list[int] = []
    first_err = ""
    if lang == "lean":
        for m in re.finditer(r":(\d+):\d+:\s*error:\s*(.*)", text):
            ln = int(m.group(1))
            if ln not in lines:
                lines.append(ln)
            if not first_err:
                first_err = f"line {ln}: {m.group(2).strip()[:180]}"
    else:
        for m in re.finditer(r"\((\d+),\d+\):\s*Error:\s*(.*)", text):
            ln = int(m.group(1))
            if ln not in lines:
                lines.append(ln)
            if not first_err:
                first_err = f"line {ln}: {m.group(2).strip()[:180]}"
    if not first_err and text:
        first_err = text.splitlines()[0].strip()[:180]

    low = text.lower()
    cats: list[str] = []
    for pat, label in (
        ("unsolved goals", "unsolved_goals"),
        ("type mismatch", "type_mismatch"),
        ("tactic '", "tactic_failed"),
        ("unknown identifier", "unknown_identifier"),
        ("unknown constant", "unknown_constant"),
        ("postcondition could not be proved", "postcondition_not_proved"),
        ("postcondition might not hold", "postcondition_not_proved"),
        ("assertion could not be proved", "assertion_not_proved"),
        ("assertion might not hold", "assertion_not_proved"),
        ("loop invariant", "loop_invariant_failure"),
        ("decreases", "termination_failure"),
        ("precondition", "precondition_failure"),
        ("unexpected token", "syntax_error"),
        ("invalid expression", "syntax_error"),
    ):
        if pat in low and label not in cats:
            cats.append(label)

    return {
        "error_lines": lines[:8],
        "error_categories": cats[:6],
        "first_error": first_err,
    }


@dataclass
class FormalStepResult:
    turn: int
    is_tool_call: bool
    done: bool
    passed: bool
    reward: float
    tool_name: str | None = None
    tool_result: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    observation_message: dict[str, Any] | None = None


class FormalLoopEnv:
    """Multi-turn interactive Lean 4 / Dafny 4 verification-feedback environment."""

    def __init__(
        self,
        row: dict[str, Any],
        *,
        max_turns: int = 4,
        obs_role: str = "tool",
        max_diag_chars: int = 2400,
    ) -> None:
        self.row = copy.deepcopy(row)
        self.spec = formal_tool_spec_for_row(self.row)
        self.tool_name = self.spec["name"]
        self.arg_key = self.spec["arg_key"]
        self.fence = self.spec["fence"]
        self.max_turns = max(1, int(max_turns))
        self.obs_role = obs_role
        self.max_diag_chars = max(256, int(max_diag_chars))
        self.turn = 0
        self.done = False
        self.kernel_rpc_count = 0
        self.kernel_seconds = 0.0
        self.messages: list[dict[str, Any]] = []
        self.history: list[FormalStepResult] = []
        self.reset()

    def reset(self) -> list[dict[str, Any]]:
        self.turn = 0
        self.done = False
        self.kernel_rpc_count = 0
        self.kernel_seconds = 0.0
        self.history = []
        raw_msgs = list(self.row.get("messages") or [])
        if raw_msgs and raw_msgs[-1].get("role") == "assistant":
            raw_msgs = raw_msgs[:-1]
        base_msgs = copy.deepcopy(raw_msgs)
        contract = format_formal_tool_contract(self.fence, max_turns=self.max_turns)
        # Append tool contract to final user prompt if not already present
        for m in reversed(base_msgs):
            if m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str):
                    if self.tool_name not in c:
                        m["content"] = f"{c.rstrip()}\n\n{contract}"
                elif isinstance(c, list):
                    joined = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
                    if self.tool_name not in joined:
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

    def _run_verifier(self, raw_code: str) -> dict[str, Any]:
        code_str = str(raw_code or "").strip()
        if w22c.extract_repaired_code(code_str) is None:
            fenced = f"```{self.fence}\n{code_str}\n```"
        else:
            fenced = code_str
        t0 = time.monotonic()
        res = w22c.verify_formal_repair_prediction(self.row, fenced, use_olean_cache=True)
        elapsed_k = time.monotonic() - t0
        self.kernel_rpc_count += 1
        self.kernel_seconds += elapsed_k
        out = dict(res)
        out["kernel_elapsed_s"] = round(elapsed_k, 4)
        clipped = _clip_diagnostic(str(res.get("diagnostic") or ""), max_chars=self.max_diag_chars)
        out["diagnostic"] = clipped
        if not out.get("passed"):
            out.update(parse_formal_diagnostics(self.fence, clipped))
        return out

    def step(self, assistant_text: str, *, thinking: str | None = None) -> FormalStepResult:
        if self.done:
            raise RuntimeError("FormalLoopEnv episode is already done")
        self.turn += 1
        self._append_assistant(assistant_text, thinking=thinking)

        parsed_call: tuple[str, dict[str, Any]] | None = None
        parse_err: str | None = None
        try:
            parsed_call = parse_tool_call(assistant_text)
        except Exception as exc:
            parse_err = f"tool_call_parse_error:{exc}"

        if parse_err is not None:
            obs_payload = {
                "ok": False,
                "error": parse_err,
                "remaining_turns": max(0, self.max_turns - self.turn),
            }
            obs_msg = {"role": self.obs_role, "name": self.tool_name, "content": json.dumps(obs_payload)}
            self.messages.append(obs_msg)
            done = self.turn >= self.max_turns
            self.done = done
            res = FormalStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=done,
                passed=False,
                reward=0.0,
                tool_name=self.tool_name,
                tool_result=obs_payload,
                metrics={"passed": False, "score": 0.0, "reason": parse_err},
                observation_message=obs_msg,
            )
            self.history.append(res)
            return res

        if parsed_call is not None:
            call_name, call_args = parsed_call
            if call_name != self.tool_name:
                obs_payload = {
                    "ok": False,
                    "error": f"Unknown tool {call_name!r}; expected {self.tool_name!r}",
                    "remaining_turns": max(0, self.max_turns - self.turn),
                }
                obs_msg = {"role": self.obs_role, "name": self.tool_name, "content": json.dumps(obs_payload)}
                self.messages.append(obs_msg)
                done = self.turn >= self.max_turns
                self.done = done
                res = FormalStepResult(
                    turn=self.turn,
                    is_tool_call=True,
                    done=done,
                    passed=False,
                    reward=0.0,
                    tool_name=call_name,
                    tool_result=obs_payload,
                    metrics={"passed": False, "score": 0.0, "reason": "wrong_tool"},
                    observation_message=obs_msg,
                )
                self.history.append(res)
                return res

            cand_code = str(call_args.get(self.arg_key) or call_args.get("code") or "")
            ver = self._run_verifier(cand_code)
            passed = bool(ver.get("passed"))
            rem = max(0, self.max_turns - self.turn)
            obs_payload = {
                "passed": passed,
                "reason": ver.get("reason"),
                "contractPreserved": bool(ver.get("contractPreserved")),
                "cheatDetected": bool(ver.get("cheatDetected")),
                "compilerOk": bool(ver.get("compilerOk")),
                "diagnostic": ver.get("diagnostic", ""),
                "remaining_turns": rem,
            }
            if not passed:
                if ver.get("error_lines"):
                    obs_payload["error_lines"] = ver["error_lines"]
                if ver.get("error_categories"):
                    obs_payload["error_categories"] = ver["error_categories"]
                if ver.get("first_error"):
                    obs_payload["first_error"] = ver["first_error"]
            if passed:
                obs_payload["hint"] = (
                    f"Verification SUCCEEDED! Accepted verified ```{self.fence} ... ``` proof."
                )
            elif rem == 1:
                obs_payload["hint"] = (
                    f"FINAL TURN NEXT (1 turn left — DO NOT emit `<tool_call>`!): emit ONLY your best "
                    f"```{self.fence} ... ``` file now. Calling a tool on the final turn scores 0.0."
                )
            obs_msg = {
                "role": self.obs_role,
                "name": self.tool_name,
                "content": json.dumps(obs_payload, ensure_ascii=False),
            }
            self.messages.append(obs_msg)
            if passed:
                # Immediately accept a kernel-verified proof on ANY turn so models never
                # waste extra turns or lose credit for ending on a passing tool call.
                self.done = True
                search_rpcs = max(0, self.kernel_rpc_count - 1)
                res = FormalStepResult(
                    turn=self.turn,
                    is_tool_call=True,
                    done=True,
                    passed=True,
                    reward=1.0,
                    tool_name=self.tool_name,
                    tool_result=obs_payload,
                    metrics={
                        **ver,
                        "passed": True,
                        "submitted_final": True,
                        "score": 1.0,
                        "search_rpc_count": search_rpcs,
                        "kernel_rpc_count": self.kernel_rpc_count,
                        "kernel_seconds": round(self.kernel_seconds, 4),
                        "rpc_efficiency_bonus": 0.0,
                    },
                    observation_message=obs_msg,
                )
                self.history.append(res)
                return res

            done = self.turn >= self.max_turns
            self.done = done
            # Calling a tool on the final turn without passing scores 0.0, matching Turn N-1's
            # explicit warning and preventing reward inversion against failed direct submissions.
            score = 0.0 if done else (0.25 if ver.get("contractPreserved") and not ver.get("cheatDetected") else 0.0)
            res = FormalStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=done,
                passed=False,
                reward=0.0,
                tool_name=self.tool_name,
                tool_result=obs_payload,
                metrics={
                    **ver,
                    "passed": False,
                    "submitted_final": False,
                    "score": score,
                    "reason": ver.get("reason"),
                },
                observation_message=obs_msg,
            )
            self.history.append(res)
            return res

        # Direct submission (no `<tool_call>`) -> run authoritative native verifier
        search_rpcs = self.kernel_rpc_count
        ver = self._run_verifier(assistant_text)
        passed = bool(ver.get("passed"))
        rem = max(0, self.max_turns - self.turn)
        if not passed and rem > 0:
            # Auto-return the Lean/Dafny kernel error diagnostic on failed Turn 1..max_turns-1
            # direct submissions instead of terminating early.
            obs_payload = {
                "passed": False,
                "reason": ver.get("reason"),
                "contractPreserved": bool(ver.get("contractPreserved")),
                "cheatDetected": bool(ver.get("cheatDetected")),
                "compilerOk": bool(ver.get("compilerOk")),
                "diagnostic": ver.get("diagnostic", ""),
                "remaining_turns": rem,
            }
            if ver.get("error_lines"):
                obs_payload["error_lines"] = ver["error_lines"]
            if ver.get("error_categories"):
                obs_payload["error_categories"] = ver["error_categories"]
            if ver.get("first_error"):
                obs_payload["first_error"] = ver["first_error"]
            obs_payload["hint"] = (
                f"Verification FAILED ({rem} turn{'s' if rem != 1 else ''} remaining). "
                f"Inspect the compiler/verifier diagnostic above and emit a corrected "
                f"fenced ```{self.fence} ... ``` file"
                + (" (or call `" + self.tool_name + "`)." if rem > 1 else " (FINAL TURN NEXT).")
            )
            obs_msg = {
                "role": self.obs_role,
                "name": self.tool_name,
                "content": json.dumps(obs_payload, ensure_ascii=False),
            }
            self.messages.append(obs_msg)
            res = FormalStepResult(
                turn=self.turn,
                is_tool_call=False,
                done=False,
                passed=False,
                reward=0.0,
                tool_name=self.tool_name,
                tool_result=obs_payload,
                metrics={
                    **ver,
                    "passed": False,
                    "submitted_final": False,
                    "auto_diagnostic_feedback": True,
                    "score": 0.0,
                    "search_rpc_count": search_rpcs,
                    "kernel_rpc_count": self.kernel_rpc_count,
                    "kernel_seconds": round(self.kernel_seconds, 4),
                },
                observation_message=obs_msg,
            )
            self.history.append(res)
            return res

        # RPC-efficiency bonus strictly on verified proofs to incentivize internalized-kernel search:
        # 0 search RPCs (direct 1-shot QED) = +0.15, 1 search RPC = +0.08, 2 search RPCs = +0.03
        rpc_bonus = 0.0
        if passed:
            if search_rpcs == 0:
                rpc_bonus = 0.15
            elif search_rpcs == 1:
                rpc_bonus = 0.08
            elif search_rpcs == 2:
                rpc_bonus = 0.03
        score = round(1.0 + rpc_bonus, 4) if passed else 0.0
        self.done = True
        res = FormalStepResult(
            turn=self.turn,
            is_tool_call=False,
            done=True,
            passed=passed,
            reward=score,
            metrics={
                **ver,
                "passed": passed,
                "submitted_final": True,
                "score": score,
                "search_rpc_count": search_rpcs,
                "kernel_rpc_count": self.kernel_rpc_count,
                "kernel_seconds": round(self.kernel_seconds, 4),
                "rpc_efficiency_bonus": rpc_bonus,
            },
        )
        self.history.append(res)
        return res


__all__ = [
    "FORMAL_TOOL_SPECS",
    "FormalLoopEnv",
    "FormalStepResult",
    "formal_tool_spec_for_row",
    "format_formal_tool_contract",
    "format_tool_call",
    "parse_formal_diagnostics",
]
