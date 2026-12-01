"""Multi-Turn Interactive Multi-File Web Repository Environment (`WebRepoEnv`).

Replaces single-shot 25KB JSON blob dumps on Wave 23C (`multifile-web-build` and
`multifile-web-bugfix`) with a realistic multi-turn front-end engineering loop:
  - `list_files()`                 - Inspect current files and sizes in the 4-file workspace
  - `read_file(path)`              - Read one workspace file (`index.html`, `styles.css`, `api.js`, `app.js`)
  - `write_file(path, content)`    - Create or overwrite ONE file cleanly
  - `patch_file(path, old, new)`   - Surgical search-and-replace edit on ONE file
  - `browser_check()`              - Serve workspace over ephemeral HTTP, render in real headless
                                     Chromium, run 2-pass `fetch`/hash-router/`localStorage` DOM
                                     tests, and return `TARGET | CANDIDATE | 3x DIFF` PNG +
                                     spatial/color diagnostics + exact per-assertion pass/fail map!
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOLS_DIR = str(REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import wave23_web_vision_lib as w23  # noqa: E402
import wave23c_multifile_web as w23c  # noqa: E402
from .visual_loop import (  # noqa: E402
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    _to_repo_rel_or_abs,
    compute_visual_diagnostics,
    format_tool_call,
    make_comparison_png,
    parse_tool_call,
)


ALLOWED_WEB_FILES: tuple[str, ...] = ("index.html", "styles.css", "api.js", "app.js")


def format_web_repo_contract(*, max_turns: int = 8, allowed_files: tuple[str, ...] = ALLOWED_WEB_FILES) -> str:
    files_str = ", ".join(f"`{f}`" for f in allowed_files)
    return (
        f"Multi-file web workspace tools available (up to {max_turns - 1} tool calls before submitting):\n"
        f"- `list_files()` — list workspace files ({files_str}) and sizes.\n"
        "- `read_file(path)` — read a workspace file.\n"
        "- `write_file(path, content)` — write or replace a single file (no need to dump all files at once).\n"
        "- `patch_file(path, old_str, new_str)` — replace exact substring `old_str` with `new_str` in `path`.\n"
        "- `browser_check()` — serve the workspace in headless Chromium, run visual + 2-pass DOM/state/reload "
        "checks, and return `TARGET | CANDIDATE | 3x DIFF` PNG + `ssim`, `text_f1`, `checks`, `failed_checks`, "
        "`console_errors`, and `diagnostics`.\n"
        "Call tools with ONLY:\n"
        f"{TOOL_CALL_OPEN}\n"
        '{"name": "<tool_name>", "arguments": {...}}\n'
        f"{TOOL_CALL_CLOSE}\n"
        "Once `browser_check()` reports `passed: true`, reply with a brief confirmation (no `<tool_call>`) to submit the workspace."
    )


@dataclass
class WebRepoStepResult:
    turn: int
    is_tool_call: bool
    done: bool
    passed: bool
    reward: float
    tool_name: str | None = None
    tool_result: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    observation_message: dict[str, Any] | None = None


class WebRepoEnv:
    """Stateful multi-turn workspace + real headless Chromium environment for Wave 23C."""

    def __init__(
        self,
        row: dict[str, Any],
        *,
        artifact_dir: Path | None = None,
        max_turns: int = 8,
        obs_role: str = "tool",
        file_prefix: str | None = None,
    ) -> None:
        self.row = copy.deepcopy(row)
        self.max_turns = max(1, int(max_turns))
        self.obs_role = obs_role
        self.file_prefix = file_prefix or str(row.get("id") or "webrepo")
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if artifact_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="web_repo_env_")
            self.artifact_dir = Path(self._temp_dir.name)
        else:
            self.artifact_dir = Path(artifact_dir)
            self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.files: dict[str, str] = {}
        v = self.row.get("verifier") or {}
        self.allowed_files: tuple[str, ...] = tuple(v.get("allowed_files") or ALLOWED_WEB_FILES)
        self.turn = 0
        self.done = False
        self.messages: list[dict[str, Any]] = []
        self.history: list[WebRepoStepResult] = []
        self.reset()

    def close(self) -> None:
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def __enter__(self) -> "WebRepoEnv":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def reset(self) -> list[dict[str, Any]]:
        self.turn = 0
        self.done = False
        self.history = []
        v = self.row.get("verifier") or {}
        base = v.get("base_files")
        self.files = {k: str(base[k]) for k in self.allowed_files if isinstance(base, dict) and k in base}

        raw_msgs = list(self.row.get("messages") or [])
        if raw_msgs and raw_msgs[-1].get("role") == "assistant":
            raw_msgs = raw_msgs[:-1]
        base_msgs = copy.deepcopy(raw_msgs)
        contract = format_web_repo_contract(max_turns=self.max_turns, allowed_files=self.allowed_files)
        for m in reversed(base_msgs):
            if m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str):
                    if "browser_check()" not in c:
                        m["content"] = f"{c.rstrip()}\n\n{contract}"
                elif isinstance(c, list):
                    joined = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
                    if "browser_check()" not in joined:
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

    def _run_browser_check(self) -> tuple[dict[str, Any], str | None]:
        pred_json = json.dumps({"files": self.files}, ensure_ascii=False)
        ver = w23c.verify_multifile_web_prediction(self.row, pred_text=pred_json)
        img_path_str: str | None = None
        diag: dict[str, Any] | None = None

        # Render side-by-side TARGET | CANDIDATE | 3x DIFF when index.html is present
        if self.files.get("index.html"):
            v = self.row["verifier"]
            w, h = int(v["width"]), int(v["height"])
            target_png = w23.resolve_repo_path(v["target_png"])
            vendor_css = str(v.get("vendor_css") or "")
            out_png = self.artifact_dir / f"{self.file_prefix}_t{self.turn}_obs.png"
            try:
                with tempfile.TemporaryDirectory(prefix="webrepo_png_") as td:
                    app_dir = Path(td) / "app"
                    app_dir.mkdir(parents=True, exist_ok=True)
                    if vendor_css:
                        (app_dir / "vendor.css").write_text(vendor_css, encoding="utf-8")
                    for fname, content in self.files.items():
                        (app_dir / fname).write_text(content, encoding="utf-8")
                    cand_png = Path(td) / "cand.png"
                    w23c.render_multifile_dir_to_png(app_dir, cand_png, width=w, height=h)
                    diag = compute_visual_diagnostics(target_png, cand_png, include_palette=True)
                    make_comparison_png(target_png, cand_png, out_png, max_panel_dim=320)
                    img_path_str = _to_repo_rel_or_abs(out_png)
            except Exception:
                img_path_str = None

        out = dict(ver)
        out.setdefault("console_errors", [])
        out.setdefault("failed_checks", [k for k, ok in (out.get("checks") or {}).items() if not bool(ok)])
        if diag is not None:
            out["diagnostics"] = diag
        if img_path_str is not None:
            out["image_path"] = img_path_str
        if out.get("passed"):
            out["hint"] = "Browser verification PASSED! Reply with a brief confirmation (no `<tool_call>`) to submit."
        return out, img_path_str

    def step(self, assistant_text: str, *, thinking: str | None = None) -> WebRepoStepResult:
        if self.done:
            raise RuntimeError("WebRepoEnv episode is already done")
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
            obs = {"role": self.obs_role, "name": "web_repo", "content": json.dumps(payload)}
            self.messages.append(obs)
            self.done = self.turn >= self.max_turns
            res = WebRepoStepResult(
                turn=self.turn, is_tool_call=True, done=self.done, passed=False, reward=0.0,
                tool_name="web_repo", tool_result=payload, metrics={"passed": False, "score": 0.0},
                observation_message=obs,
            )
            self.history.append(res)
            return res

        if parsed_call is not None:
            name, args = parsed_call
            rem = max(0, self.max_turns - self.turn)
            img_path: str | None = None
            passed = False
            score = 0.0

            if name == "list_files":
                payload = {
                    "ok": True,
                    "files": {k: len(v) for k, v in sorted(self.files.items())},
                    "allowed_files": list(self.allowed_files),
                    "remaining_turns": rem,
                }
            elif name == "read_file":
                fpath = str(args.get("path") or "").lstrip("./")
                if fpath not in self.files:
                    payload = {"ok": False, "error": f"file_not_found:{fpath}", "remaining_turns": rem}
                else:
                    payload = {"ok": True, "path": fpath, "content": self.files[fpath], "remaining_turns": rem}
            elif name == "write_file":
                fpath = str(args.get("path") or "").lstrip("./")
                content = args.get("content")
                if fpath not in self.allowed_files or not isinstance(content, str):
                    payload = {
                        "ok": False,
                        "error": f"invalid_write_target:{fpath} (allowed: {self.allowed_files})",
                        "remaining_turns": rem,
                    }
                else:
                    self.files[fpath] = content
                    payload = {"ok": True, "path": fpath, "bytes": len(content), "remaining_turns": rem}
            elif name == "patch_file":
                fpath = str(args.get("path") or "").lstrip("./")
                old_s = args.get("old_str")
                new_s = args.get("new_str")
                if fpath not in self.files:
                    payload = {"ok": False, "error": f"file_not_found:{fpath}", "remaining_turns": rem}
                elif not isinstance(old_s, str) or not isinstance(new_s, str) or old_s not in self.files[fpath]:
                    payload = {"ok": False, "error": "old_str_not_found", "path": fpath, "remaining_turns": rem}
                else:
                    self.files[fpath] = self.files[fpath].replace(old_s, new_s, 1)
                    payload = {"ok": True, "path": fpath, "bytes": len(self.files[fpath]), "remaining_turns": rem}
            elif name == "browser_check":
                payload, img_path = self._run_browser_check()
                payload["remaining_turns"] = rem
                passed = bool(payload.get("passed"))
                score = float(payload.get("score", 0.0))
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
            res = WebRepoStepResult(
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

        # Final submission: allow optional JSON patch in final message, then verify full workspace!
        try:
            maybe_json = w23.extract_json_payload(assistant_text)
            if isinstance(maybe_json, dict) and isinstance(maybe_json.get("files"), dict):
                for k, val in maybe_json["files"].items():
                    if k in self.allowed_files and isinstance(val, str):
                        self.files[k] = val
        except Exception:
            pass
        pred_json = json.dumps({"files": self.files}, ensure_ascii=False)
        ver = w23c.verify_multifile_web_prediction(self.row, pred_text=pred_json)
        passed = bool(ver.get("passed"))
        score = float(ver.get("score", 1.0 if passed else 0.0))
        self.done = True
        res = WebRepoStepResult(
            turn=self.turn, is_tool_call=False, done=True, passed=passed, reward=score, metrics=ver
        )
        self.history.append(res)
        return res


__all__ = ["ALLOWED_WEB_FILES", "WebRepoEnv", "WebRepoStepResult", "format_tool_call", "format_web_repo_contract"]
