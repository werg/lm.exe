"""Multi-Turn Interactive Polyglot Compile-Test-Repair Loop (`PolyglotExecLoopEnv`).

Upgrades real-OSS native bugfix tasks across Waves 30, 30B, 31, and 32 (Go, Java, Rust,
TypeScript, C++, Python, Ruby, PHP, SWI-Prolog, OCaml, Erlang, Forth, SQLite, jq, awk,
sed, Tcl, Lua, Make) into a genuine multi-turn compile/run/test interactive feedback loop:
  - Tool: `run_native_tests(code)`
  - Executes the candidate fix in the real native toolchain sandbox via
    `dispatch_unified_verifier(row, candidate)` and returns structured compiler/runtime/test
    diagnostics (`passed`, `score`, `error`, `language`, `remaining_turns`).
  - Uses the exact same `<tool_call>...</tool_call>` protocol and step-result interface as
    `FormalLoopEnv`, `RtlLoopEnv`, and `SolverLoopEnv` so `stage17b_unified_rl.py` can train
    on it seamlessly!
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOLS_DIR = str(REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from .visual_loop import (  # noqa: E402
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    format_tool_call,
    parse_tool_call,
)

POLYGLOT_EXEC_LOOP_KINDS: frozenset[str] = frozenset({
    "wave30_native_bugfix",
    "wave30b_native_bugfix",
    "wave31_native_bugfix",
    "wave32_native_bugfix",
    "wave34_native_bugfix",
    "wave35_native_bugfix",
    "wave36_native_bugfix",
    "wave37_native_bugfix",
    "wave38_native_bugfix",
    "wave39_native_bugfix",
})

_LANG_FENCE: dict[str, str] = {
    "go": "go",
    "java": "java",
    "rust": "rust",
    "ts": "typescript",
    "typescript": "typescript",
    "js": "javascript",
    "javascript": "javascript",
    "c": "c",
    "cpp": "cpp",
    "c++": "cpp",
    "python": "python",
    "py": "python",
    "ruby": "ruby",
    "php": "php",
    "prolog": "prolog",
    "swipl": "prolog",
    "ocaml": "ocaml",
    "erlang": "erlang",
    "forth": "forth",
    "sql": "sql",
    "sqlite": "sql",
    "jq": "jq",
    "awk": "awk",
    "sed": "sed",
    "tcl": "tcl",
    "lua": "lua",
    "bash": "bash",
    "make": "makefile",
    "verilog": "verilog",
    "haskell": "haskell",
    "lean": "lean",
    "lean4": "lean",
    "dafny": "dafny",
    "smt2": "smt2",
    "z3": "smt2",
    "clingo": "prolog",
}


def _row_language(row: dict[str, Any]) -> str:
    task = row.get("task") if isinstance(row.get("task"), dict) else {}
    v = row.get("verifier") if isinstance(row.get("verifier"), dict) else {}
    raw = str(row.get("language") or v.get("language") or task.get("language") or "code").strip().lower()
    return raw or "code"


def _fence_for_language(lang: str) -> str:
    return _LANG_FENCE.get(lang.lower(), lang.lower() or "text")


def format_polyglot_tool_contract(lang: str, *, max_turns: int = 4) -> str:
    return (
        f"Native compiler/test sandbox tool available (up to {max_turns - 1} test runs before your final answer):\n"
        f"- `run_native_tests(code)`: Compile/execute your candidate `{lang}` fix (either repaired source "
        'or JSON `{"edits": [...]}` patch, matching the task output format above) against the real '
        "native test harness and return `passed`, `score`, and exact compiler/runtime/test failure diagnostics.\n"
        "To test a candidate fix, emit ONLY a tool call block:\n"
        f"{TOOL_CALL_OPEN}\n"
        '{"name": "run_native_tests", "arguments": {"code": "..."}}\n'
        f"{TOOL_CALL_CLOSE}\n"
        "Inspect any compiler/runtime/test error and iterate until `passed` is `true`, "
        "then submit ONLY the final verified answer in the required output format without `<tool_call>`."
    )


def _clip_diag(text: str, max_chars: int = 2400) -> str:
    s = str(text or "").strip()
    if len(s) <= max_chars:
        return s
    head = s[: int(max_chars * 0.65)].rstrip()
    tail = s[-int(max_chars * 0.30) :].lstrip()
    return f"{head}\n... [truncated {len(s) - max_chars} chars] ...\n{tail}"


def _ensure_fenced(code_str: str, fence: str) -> str:
    s = str(code_str or "").strip()
    if not s:
        return s
    if "```" in s:
        return s
    if s.startswith("{") and s.endswith("}"):
        return f"```json\n{s}\n```"
    return f"```{fence}\n{s}\n```"


@dataclass
class PolyglotStepResult:
    turn: int
    is_tool_call: bool
    done: bool
    passed: bool
    reward: float
    tool_name: str | None = None
    tool_result: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    observation_message: dict[str, Any] | None = None


class PolyglotExecLoopEnv:
    """Multi-turn interactive native compile/run/test loop for polyglot OSS bugfix rows."""

    tool_name: str = "run_native_tests"

    def __init__(
        self,
        row: dict[str, Any],
        *,
        max_turns: int = 4,
        obs_role: str = "tool",
        max_diag_chars: int = 2400,
    ) -> None:
        self.row = copy.deepcopy(row)
        self.language = _row_language(self.row)
        self.fence = _fence_for_language(self.language)
        self.max_turns = max(1, int(max_turns))
        self.obs_role = obs_role
        self.max_diag_chars = max(256, int(max_diag_chars))
        self.turn = 0
        self.done = False
        self.messages: list[dict[str, Any]] = []
        self.history: list[PolyglotStepResult] = []
        self.reset()

    def reset(self) -> list[dict[str, Any]]:
        self.turn = 0
        self.done = False
        self.history = []
        raw_msgs = list(self.row.get("messages") or [])
        if raw_msgs and raw_msgs[-1].get("role") == "assistant":
            raw_msgs = raw_msgs[:-1]
        base_msgs = copy.deepcopy(raw_msgs)
        contract = format_polyglot_tool_contract(self.language, max_turns=self.max_turns)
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

    def _run_verifier(self, raw_pred: str) -> dict[str, Any]:
        from tinker_js.multimodal_stage17 import dispatch_unified_verifier

        candidate = _ensure_fenced(raw_pred, self.fence)
        res = dispatch_unified_verifier(self.row, candidate)
        out = dict(res) if isinstance(res, dict) else {"passed": False, "score": 0.0, "error": str(res)}
        err_parts: list[str] = []
        for key in ("error", "reason", "stderr", "stdout", "diagnostic", "details"):
            val = out.get(key)
            if isinstance(val, str) and val.strip():
                if val.strip() not in err_parts:
                    err_parts.append(val.strip())
        out["diagnostic"] = _clip_diag("\n".join(err_parts), max_chars=self.max_diag_chars)
        return out

    def step(self, assistant_text: str, *, thinking: str | None = None) -> PolyglotStepResult:
        if self.done:
            raise RuntimeError("PolyglotExecLoopEnv episode is already done")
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
            res = PolyglotStepResult(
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
                res = PolyglotStepResult(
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

            cand_code = str(
                call_args.get("code")
                or call_args.get("patch")
                or call_args.get("source")
                or call_args.get("content")
                or call_args.get(f"{self.language}_code")
                or ""
            )
            if not cand_code and isinstance(call_args.get("edits"), list):
                cand_code = json.dumps({"edits": call_args["edits"]}, ensure_ascii=False)
            elif not cand_code and isinstance(call_args.get("files"), dict):
                cand_code = json.dumps(call_args["files"], ensure_ascii=False)
            ver = self._run_verifier(cand_code)
            passed = bool(ver.get("passed"))
            score = float(ver.get("score", 1.0 if passed else 0.0))
            rem = max(0, self.max_turns - self.turn)
            obs_payload: dict[str, Any] = {
                "passed": passed,
                "score": round(score, 4),
                "language": self.language,
                "diagnostic": ver.get("diagnostic", ""),
                "remaining_turns": rem,
            }
            if passed:
                obs_payload["hint"] = (
                    f"All native `{self.language}` tests PASSED! Emit ONLY the final verified "
                    f"```{self.fence} ... ``` code as your final answer with no `<tool_call>`."
                )
            elif rem == 1:
                obs_payload["hint"] = (
                    f"FINAL TURN NEXT (1 turn left — DO NOT emit `<tool_call>`!): emit ONLY your best "
                    f"```{self.fence} ... ``` code now. Calling a tool on the final turn scores 0.0."
                )
            obs_msg = {
                "role": self.obs_role,
                "name": self.tool_name,
                "content": json.dumps(obs_payload, ensure_ascii=False),
            }
            self.messages.append(obs_msg)
            done = self.turn >= self.max_turns
            self.done = done
            res = PolyglotStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=done,
                passed=passed if done else False,
                reward=score if done else 0.0,
                tool_name=self.tool_name,
                tool_result=obs_payload,
                metrics={"passed": passed, "score": score, "language": self.language},
                observation_message=obs_msg,
            )
            self.history.append(res)
            return res

        # Final submission (no `<tool_call>`) -> run authoritative native verifier and close episode
        ver = self._run_verifier(assistant_text)
        passed = bool(ver.get("passed"))
        score = float(ver.get("score", 1.0 if passed else 0.0))
        self.done = True
        res = PolyglotStepResult(
            turn=self.turn,
            is_tool_call=False,
            done=True,
            passed=passed,
            reward=score,
            metrics={**ver, "score": score, "language": self.language},
        )
        self.history.append(res)
        return res


__all__ = [
    "POLYGLOT_EXEC_LOOP_KINDS",
    "PolyglotExecLoopEnv",
    "PolyglotStepResult",
    "format_polyglot_tool_contract",
    "format_tool_call",
]
