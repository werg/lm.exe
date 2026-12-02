#!/usr/bin/env python3
"""Wave 42 Harvester & Verifier: Real-OSS Browser & Desktop UI Interaction + Visual-Functional Repair.

Harvests verified multi-turn multimodal UI trajectories across 26 strictly disjoint,
100% permissive real OSS web & desktop repositories using:
  - Track A (`wave42-browser-ui-drive` & `wave42-browser-ui-debug`):
      15 real permissive OSS interactive web applications driven live in headless Chrome CDP
      (`BrowserUiLoopEnv` + `record_browser_ui_episode` + `build_ui_debug_counterfactual`).
  - Track B (`wave42-desktop-ui-drive` & `wave42-desktop-ui-debug`):
      11 real permissive OSS Python `tkinter`/`ttk` desktop applications driven live in
      isolated `Xvfb` + `xdotool` + `ffmpeg -f x11grab` + `strace`
      (`DesktopUiLoopEnv` + `record_desktop_ui_episode` + `build_ui_debug_counterfactual`).

Exports `verify_wave42_prediction(row, pred_text=None)` for authoritative live Chrome/`Xvfb`
verification of both gold replays and candidate/negative predictions.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(TRAINING_DIR), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_multimodal.ui_capture import (  # noqa: E402
    BROWSER_UI_SCHEMA,
    DESKTOP_UI_SCHEMA,
    build_ui_debug_counterfactual,
    record_browser_ui_episode,
    record_desktop_ui_episode,
    replay_ui_episode,
)
from tinker_multimodal.ui_interaction_env import format_tool_call  # noqa: E402

WAVE_NAME = "wave42-browser-desktop-ui"
OUT_DIR = REPO_ROOT / "runs" / WAVE_NAME
TRAIN_PATH = OUT_DIR / "train.jsonl"
EVAL_PATH = OUT_DIR / "eval.jsonl"
AUDIT_PATH = OUT_DIR / "audit.json"
SCREENSHOTS_DIR = OUT_DIR / "screenshots"
CLONE_ROOT = Path("/tmp/wave42_clones")

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX_TOKENS = 65536

TRACK_BROWSER_DRIVE = "wave42-browser-ui-drive"
TRACK_BROWSER_DEBUG = "wave42-browser-ui-debug"
TRACK_DESKTOP_DRIVE = "wave42-desktop-ui-drive"
TRACK_DESKTOP_DEBUG = "wave42-desktop-ui-debug"
ALL_TRACKS = (
    TRACK_BROWSER_DRIVE,
    TRACK_BROWSER_DEBUG,
    TRACK_DESKTOP_DRIVE,
    TRACK_DESKTOP_DEBUG,
)

PERMISSIVE_LICENSES: frozenset[str] = frozenset({
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Unlicense",
})

# Read-only Tkinter A11y/Widget-Tree observer bootstrap (runs unmodified real OSS scripts while
# periodically writing `.tk_a11y.json` for semantic desktop widget grading; dotfile is ignored by
# workspace_delta and strace_fs_events).
TK_A11Y_OBSERVER_BOOTSTRAP = r"""
import base64, json, pathlib, runpy, sys, tkinter as tk
from tkinter import ttk

for _b64 in sorted(pathlib.Path(".").rglob("*.bin.b64")):
    _dst = _b64.with_name(_b64.name[:-8])
    if not _dst.exists():
        _dst.write_bytes(base64.b64decode(_b64.read_text(encoding="ascii")))

_orig_mainloop = tk.Misc.mainloop

def _dump_tree(root):
    items = []
    def walk(w):
        try:
            cls = w.winfo_class()
            if w.winfo_ismapped():
                x, y, ww, hh = w.winfo_rootx(), w.winfo_rooty(), w.winfo_width(), w.winfo_height()
                entry = {"class": cls, "bbox": [x, y, ww, hh], "center": [x + ww // 2, y + hh // 2]}
                if not isinstance(w, (tk.Entry, ttk.Entry, ttk.Combobox, tk.Text)):
                    try:
                        t = w.cget("text")
                        if t:
                            entry["text"] = str(t)[:160]
                    except Exception:
                        pass
                if isinstance(w, (tk.Entry, ttk.Entry, ttk.Combobox)):
                    try:
                        entry["value"] = str(w.get())[:240]
                    except Exception:
                        pass
                elif isinstance(w, tk.Text):
                    try:
                        entry["value"] = str(w.get("1.0", "end-1c"))[:600]
                    except Exception:
                        pass
                elif isinstance(w, tk.Listbox):
                    try:
                        entry["items"] = [str(v)[:120] for v in w.get(0, "end")][:40]
                    except Exception:
                        pass
                elif isinstance(w, ttk.Treeview):
                    try:
                        rows = []
                        def _collect_tv(parent):
                            for iid in w.get_children(parent)[:40]:
                                rows.append({
                                    "text": str(w.item(iid, "text")),
                                    "values": [str(v) for v in (w.item(iid, "values") or [])],
                                })
                                _collect_tv(iid)
                        _collect_tv("")
                        entry["rows"] = rows[:60]
                    except Exception:
                        pass
                if any(k in entry for k in ("text", "value", "items", "rows")) or cls in (
                    "Entry", "TEntry", "Text", "Button", "TButton", "Listbox", "Treeview", "TCombobox"
                ):
                    items.append(entry)
        except Exception:
            pass
        try:
            for ch in w.winfo_children():
                walk(ch)
        except Exception:
            pass
    walk(root)
    payload = {"title": root.title(), "widgets": items}
    p = pathlib.Path(".tk_a11y.json")
    tmp = pathlib.Path(".tk_a11y.json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)

def _patched_mainloop(self, n=0):
    def _tick():
        try:
            _dump_tree(self)
        except Exception:
            pass
        try:
            self.after(120, _tick)
        except Exception:
            pass
    try:
        self.update_idletasks()
        _dump_tree(self)
        self.after(120, _tick)
    except Exception:
        pass
    return _orig_mainloop(self, n)

tk.Misc.mainloop = _patched_mainloop
mode = sys.argv[1]
target = sys.argv[2]
sys.argv = [target] + sys.argv[3:]
if mode == "-m":
    runpy.run_module(target, run_name="__main__", alter_sys=True)
else:
    runpy.run_path(target, run_name="__main__")
""".strip()


# ---------------------------------------------------------------------------
# Normalization & Overlap Scanning (Repo Slug + Commit SHA across ALL runs/)
# ---------------------------------------------------------------------------


def norm_repo(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    s = raw.strip()
    if not s:
        return ""
    s = re.sub(r"^https?://(?:www\.)?github\.com/", "", s, flags=re.I)
    s = re.sub(r"\.git$", "", s, flags=re.I)
    s = s.strip("/")
    if "__" in s and "/" not in s:
        parts = s.split("__", 1)
        s = f"{parts[0]}/{parts[1]}"
    parts = [p for p in s.split("/") if p]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}".lower()
    return ""


def norm_commit(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    s = raw.strip().lower()
    if re.fullmatch(r"[0-9a-f]{7,40}", s):
        return s
    return ""


def _extract_repos_and_commits_recursive(
    obj: Any, out_repos: set[str], out_commits: set[str]
) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = k.lower()
            if kl in (
                "oss_repo",
                "repo",
                "repository",
                "github",
                "sourcerepo",
                "ossrepo",
                "oss_url",
                "repo_url",
                "upstream_repo",
            ):
                if isinstance(v, str) and ("/" in v or "__" in v):
                    r = norm_repo(v)
                    if r:
                        out_repos.add(r)
            elif kl in ("oss_commit", "commit", "commit_sha", "git_commit", "sha", "rev"):
                if isinstance(v, str):
                    c = norm_commit(v)
                    if c:
                        out_commits.add(c)
            elif isinstance(v, (dict, list)):
                _extract_repos_and_commits_recursive(v, out_repos, out_commits)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                _extract_repos_and_commits_recursive(item, out_repos, out_commits)


def scan_all_runs_repos_and_commits(
    runs_root: Path | None = None,
) -> tuple[set[str], set[str], set[str], set[str], dict[str, int]]:
    """Scan EVERY JSONL under `runs/` (excluding Wave 42 itself) by BOTH repo slug AND commit SHA."""
    root = runs_root or (REPO_ROOT / "runs")
    eval_repos: set[str] = set()
    all_repos: set[str] = set()
    eval_commits: set[str] = set()
    all_commits: set[str] = set()
    files_scanned = 0
    eval_files_scanned = 0

    for p in sorted(root.rglob("*.jsonl")):
        rel = str(p.relative_to(root)).lower()
        if rel.startswith(WAVE_NAME):
            continue
        files_scanned += 1
        base = p.name.lower()
        is_eval = ("bench" in rel) or ("eval" in base) or ("eval" in rel)
        if is_eval:
            eval_files_scanned += 1
        found_r: set[str] = set()
        found_c: set[str] = set()
        try:
            with p.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except Exception:
                        continue
                    _extract_repos_and_commits_recursive(rec, found_r, found_c)
        except Exception:
            continue
        all_repos |= found_r
        all_commits |= found_c
        if is_eval:
            eval_repos |= found_r
            eval_commits |= found_c

    return (
        eval_repos,
        all_repos,
        eval_commits,
        all_commits,
        {
            "jsonlFilesScanned": files_scanned,
            "evalAndBenchFilesScanned": eval_files_scanned,
            "evalAndBenchUniqueRepos": len(eval_repos),
            "allRunsUniqueRepos": len(all_repos),
            "evalAndBenchUniqueCommits": len(eval_commits),
            "allRunsUniqueCommits": len(all_commits),
        },
    )


# ---------------------------------------------------------------------------
# Authoritative Wave 42 Verifier & Negative Prediction Generator
# ---------------------------------------------------------------------------


def verify_wave42_prediction(
    row: dict[str, Any],
    pred_text: str | list[str] | None = None,
    *,
    check_history: bool = True,
) -> dict[str, Any]:
    """Verify a Wave 42 row live in headless Chrome CDP or Xvfb+xdotool.

    When `pred_text is None`, replays the row's recorded gold assistant turns.
    When `pred_text` is provided (a string, list of turn strings, or JSON list string),
    replays those candidate turns against the live app and returns authoritative pass/score.
    """
    res = replay_ui_episode(row, pred_text=pred_text, check_history=check_history)
    return {
        "passed": bool(res.get("passed")),
        "score": float(res.get("reward", 0.0)),
        "reward": float(res.get("reward", 0.0)),
        "mode": res.get("mode"),
        "kind": res.get("kind"),
        "turns_executed": int(res.get("turns_executed", 0)),
        "submitted_final": bool(res.get("submitted_final", False)),
        "history_checked": bool(res.get("history_checked", False)),
        "history_matches": bool(res.get("history_matches", True)),
        "history_details": res.get("history_details") or {},
        "checks": res.get("checks") or {},
        "errors": res.get("errors") or [],
        "elapsed_s": res.get("elapsed_s", 0.0),
    }


def make_negative_prediction(row: dict[str, Any]) -> str | list[str]:
    """Construct a realistic failing prediction for negative-rejection verification.

    - For debug rows (`*_ui_debug`): drives the UI WITHOUT applying `repo.edit` (or submits early),
      proving the buggy app fails live checks unless genuinely repaired.
    - For drive rows (`*_ui_drive`): submits prematurely without driving the target UI state
      (or ends on a `<tool_call>` without final submission on alternating rows).
    """
    kind = str((row.get("verifier") or {}).get("kind") or "")
    rid = str(row.get("id") or "")
    if kind.endswith("_debug"):
        # Premature claim that the app works without editing/reloading
        return "Checked the application interface; no code edits are required."
    # Alternate between premature final submission and strict-submission-rule violation (ending on tool_call)
    if sum(ord(c) for c in rid) % 2 == 0:
        return "Done! The requested UI state has been achieved."
    if kind.startswith("browser_"):
        return [format_tool_call("ui.eval_a11y", {})]
    return [format_tool_call("ui.wait", {"ms": 100})]


# ---------------------------------------------------------------------------
# Repo Cloning & Workspace Loading Helpers
# ---------------------------------------------------------------------------

_TEXT_EXTS: frozenset[str] = frozenset({
    ".html", ".htm", ".css", ".js", ".mjs", ".cjs", ".json", ".svg",
    ".py", ".txt", ".md", ".csv", ".ini", ".cfg", ".toml", ".yaml", ".yml",
    ".tcl", ".tk", ".config",
})


def ensure_repo_cloned(slug: str, clone_root: Path = CLONE_ROOT) -> tuple[Path, str]:
    clone_root.mkdir(parents=True, exist_ok=True)
    dst = clone_root / slug.replace("/", "__")
    if not dst.is_dir():
        res = subprocess.run(
            ["git", "clone", "--depth", "1", f"https://github.com/{slug}.git", str(dst)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if res.returncode != 0:
            raise RuntimeError(f"git clone failed for {slug}: {res.stderr[:240]}")
    sha = subprocess.check_output(["git", "-C", str(dst), "rev-parse", "HEAD"], text=True).strip()
    return dst, sha


def load_workspace_files(
    repo_dir: Path,
    *,
    subdir: str = ".",
    max_file_bytes: int = 180_000,
    include_binary_b64: tuple[str, ...] = (),
    exclude_prefixes: tuple[str, ...] = (".git/", "node_modules/", "tests/", "test/", "jest/", ".github/", ".vscode/", "docs/"),
    allow_docs: bool = False,
) -> dict[str, str]:
    base = (repo_dir / subdir).resolve()
    if not base.is_dir():
        raise FileNotFoundError(f"Workspace subdir not found: {base}")
    eff_excludes = tuple(p for p in exclude_prefixes if not (allow_docs and p == "docs/"))
    files: dict[str, str] = {}
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(base).as_posix()
        if any(rel.startswith(ex) or f"/{ex}" in rel for ex in eff_excludes):
            continue
        if "__pycache__" in rel or rel.endswith(".pyc"):
            continue
        if rel in include_binary_b64:
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            files[f"{rel}.bin.b64"] = b64
            continue
        if p.suffix.lower() not in _TEXT_EXTS and p.name not in ("VERSION", "LICENSE", "LICENCE"):
            continue
        if p.stat().st_size > max_file_bytes:
            continue
        try:
            raw = p.read_bytes()
            if b"\x00" in raw[:512]:
                continue
            files[rel] = raw.decode("utf-8", errors="replace")
        except Exception:
            continue
    return files


def _tk_cmd(mode: str, target: str, *extra_args: str) -> list[str]:
    return [sys.executable, "-c", TK_A11Y_OBSERVER_BOOTSTRAP, mode, target, *extra_args]


# ---------------------------------------------------------------------------
# 26-Repo Real Permissive OSS Wave 42 Catalog (15 Web + 11 Desktop)
# ---------------------------------------------------------------------------

def _browser_specs() -> list[dict[str, Any]]:
    """Return all 15 strictly disjoint permissive real OSS Web UI repo specs (11 train + 4 eval)."""
    return [
        # --- TRAIN WEB REPO 1: morris/vanilla-todo (ISC) ---
        {
            "repo": "morris/vanilla-todo",
            "license": "ISC",
            "split": "train",
            "subdir": "public",
            "entry_path": "index.html",
            "drive_tasks": [
                {
                    "suffix": "add_todo",
                    "goal": "In Vanilla Todo, type 'Ship Wave 42' into today's todo input (.todo-day.-today input.input) and click its Save button (.todo-day.-today button.save) so it is rendered and persisted in localStorage['todo'].",
                    "actions": [
                        {"name": "ui.type", "arguments": {"selector": ".todo-day.-today input.input", "text": "Ship Wave 42"}},
                        {"name": "ui.click", "arguments": {"selector": ".todo-day.-today button.save"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "todo_visible", "js": "document.body.innerText.includes('Ship Wave 42')"},
                        ],
                        "local_storage_checks": [
                            {"name": "ls_todo_saved", "key": "todo", "contains": "Ship Wave 42"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Added 'Ship Wave 42' to today's column in Vanilla Todo and verified both DOM rendering and localStorage['todo'] persistence.",
                },
                {
                    "suffix": "two_todos_and_theme",
                    "goal": "In Vanilla Todo, add two todo items ('Audit CDP traces' and 'Verify screenshots') in today's list (.todo-day.-today .todo-item-input input.input) so both appear in the page and localStorage['todo'].",
                    "actions": [
                        {"name": "ui.type", "arguments": {"selector": ".todo-day.-today .todo-item-input input.input", "text": "Audit CDP traces"}},
                        {"name": "ui.click", "arguments": {"selector": ".todo-day.-today .todo-item-input button.save"}},
                        {"name": "ui.type", "arguments": {"selector": ".todo-day.-today .todo-item-input input.input", "text": "Verify screenshots"}},
                        {"name": "ui.click", "arguments": {"selector": ".todo-day.-today .todo-item-input button.save"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "both_visible", "js": "document.body.innerText.includes('Audit CDP traces') && document.body.innerText.includes('Verify screenshots')"},
                        ],
                        "local_storage_checks": [
                            {"name": "ls_both_saved", "key": "todo", "contains": ["Audit CDP traces", "Verify screenshots"]},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Added both 'Audit CDP traces' and 'Verify screenshots' to Vanilla Todo and verified DOM + localStorage persistence.",
                },
            ],
            "debug_task": {
                "suffix": "fix_save_button_click",
                "goal": "Clicking the Save button in Vanilla Todo clears the input without adding the task. Reproduce the bug, inspect scripts/TodoItemInput.js, fix the broken saveEl click listener, reload, and verify adding 'Fix save click' persists in DOM and localStorage.",
                "bug_mutations": [
                    {
                        "path": "scripts/TodoItemInput.js",
                        "old_str": "  saveEl.addEventListener('click', () => {\n    save();",
                        "new_str": "  saveEl.addEventListener('click', () => {\n    clear();",
                        "description": "Save button click listener calls clear() instead of save() in TodoItemInput.js",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.type", "arguments": {"selector": ".todo-day.-today input.input", "text": "Fix save click"}},
                    {"name": "ui.click", "arguments": {"selector": ".todo-day.-today button.save"}},
                ],
                "verifier": {
                    "dom_checks": [
                        {"name": "fixed_todo_visible", "js": "document.body.innerText.includes('Fix save click')"},
                    ],
                    "local_storage_checks": [
                        {"name": "ls_fixed_saved", "key": "todo", "contains": "Fix save click"},
                    ],
                    "require_no_console_errors": True,
                },
                "final_answer": "Fixed scripts/TodoItemInput.js so saveEl calls save() instead of clear(), reloaded, and verified 'Fix save click' renders and persists in localStorage.",
            },
        },
        # --- TRAIN WEB REPO 2: Agent-A345/Flowboard (MIT) ---
        {
            "repo": "Agent-A345/Flowboard",
            "license": "MIT",
            "split": "train",
            "subdir": ".",
            "entry_path": "index.html",
            "drive_tasks": [
                {
                    "suffix": "create_task_card",
                    "goal": "In Flowboard Kanban, click '+ Add Task' (#addTaskBtn), enter title 'Implement CDP recorder', select priority 'high', and click #saveTaskBtn so the card renders and persists in localStorage['flowboard_v2'].",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "#addTaskBtn"}},
                        {"name": "ui.type", "arguments": {"selector": "#taskTitle", "text": "Implement CDP recorder", "clear": True}},
                        {"name": "ui.select", "arguments": {"selector": "#taskPriority", "value": "high"}},
                        {"name": "ui.click", "arguments": {"selector": "#saveTaskBtn"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "card_rendered", "js": "document.body.innerText.includes('Implement CDP recorder')"},
                        ],
                        "local_storage_checks": [
                            {"name": "ls_task_saved", "key": "flowboard_v2", "contains": ["Implement CDP recorder", "\"priority\":\"high\""]},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Created the high-priority card 'Implement CDP recorder' in Flowboard and verified both board rendering and localStorage['flowboard_v2'].",
                },
                {
                    "suffix": "add_column_and_theme",
                    "goal": "In Flowboard Kanban, toggle the theme button (#themeToggle) to light mode, open the New Column modal (#addColumnBtn), create a column named 'QA Review', and confirm both light theme and the new column persist.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "#themeToggle"}},
                        {"name": "ui.click", "arguments": {"selector": "#addColumnBtn"}},
                        {"name": "ui.type", "arguments": {"selector": "#columnName", "text": "QA Review", "clear": True}},
                        {"name": "ui.click", "arguments": {"selector": "#saveColumnBtn"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "light_theme", "js": "document.documentElement.getAttribute('data-theme') === 'light'"},
                            {"name": "col_rendered", "js": "document.body.innerText.includes('QA Review')"},
                        ],
                        "local_storage_checks": [
                            {"name": "ls_col_saved", "key": "flowboard_v2", "contains": "QA Review"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Switched Flowboard to light mode and added the 'QA Review' column with verified DOM and localStorage persistence.",
                },
            ],
            "debug_task": {
                "suffix": "fix_save_column",
                "goal": "Creating a new column in Flowboard fails to persist the column. Reproduce the bug, inspect script.js around saveColumn, repair the bug so new columns are added and saved, reload, and verify creating 'Release Gate' succeeds.",
                "bug_mutations": [
                    {
                        "path": "script.js",
                        "old_str": "  const name = document.getElementById('columnName').value.trim();\n  if (!name) { document.getElementById('columnName').classList.add('error'); return; }",
                        "new_str": "  const name = document.getElementById('columnName').value.trim();\n  if (name) { document.getElementById('columnName').classList.add('error'); return; }",
                        "description": "Inverted emptiness guard in saveColumn() rejects non-empty column names",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"selector": "#addColumnBtn"}},
                    {"name": "ui.type", "arguments": {"selector": "#columnName", "text": "Release Gate", "clear": True}},
                    {"name": "ui.click", "arguments": {"selector": "#saveColumnBtn"}},
                ],
                "verifier": {
                    "dom_checks": [
                        {"name": "col_created", "js": "document.body.innerText.includes('Release Gate')"},
                    ],
                    "local_storage_checks": [
                        {"name": "ls_col_persisted", "key": "flowboard_v2", "contains": "Release Gate"},
                    ],
                    "require_no_console_errors": True,
                },
                "final_answer": "Fixed the inverted emptiness check in script.js saveColumn(), reloaded, and verified column 'Release Gate' is created and saved.",
            },
        },
        # --- TRAIN WEB REPO 3: YALDAKHOSHPEY/Calculator_pro (MIT) ---
        {
            "repo": "YALDAKHOSHPEY/Calculator_pro",
            "license": "MIT",
            "split": "train",
            "subdir": ".",
            "entry_path": "index.html",
            "drive_tasks": [
                {
                    "suffix": "multiply_and_history",
                    "goal": "In Calculator Pro, click buttons to compute 9 * 6 = 54 and verify #display shows '54' and #historyList records '9*6 = 54'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "#buttons > button:nth-of-type(15)"}},
                        {"name": "ui.click", "arguments": {"selector": "#buttons > button:nth-of-type(22)"}},
                        {"name": "ui.click", "arguments": {"selector": "#buttons > button:nth-of-type(21)"}},
                        {"name": "ui.click", "arguments": {"selector": "#buttons > button:nth-of-type(34)"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "display_54", "selector": "#display", "text_equals": "54"},
                            {"name": "history_recorded", "selector": "#historyList", "text_contains": "9*6 = 54"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Computed 9 * 6 = 54 in Calculator Pro and verified #display shows '54' with '9*6 = 54' in history.",
                },
                {
                    "suffix": "factorial_and_clear_history",
                    "goal": "In Calculator Pro, compute 5! (= 120), verify the display shows '120', and then click #clearHistoryBtn so #historyList becomes empty.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "#buttons > button:nth-of-type(20)"}},
                        {"name": "ui.click", "arguments": {"selector": "#buttons > button:nth-of-type(24)"}},
                        {"name": "ui.click", "arguments": {"selector": "#buttons > button:nth-of-type(34)"}},
                        {"name": "ui.click", "arguments": {"selector": "#clearHistoryBtn"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "display_120", "selector": "#display", "text_equals": "120"},
                            {"name": "history_cleared", "selector": "#historyList li", "count": 0},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Computed 5! = 120 in Calculator Pro and cleared the calculation history.",
                },
            ],
            "debug_task": {
                "suffix": "fix_factorial_loop",
                "goal": "Factorial evaluation in Calculator Pro returns wrong results. Reproduce by computing 5!, inspect script.js around factorial(), fix the bug, reload, and verify 5! evaluates to '120' in #display.",
                "bug_mutations": [
                    {
                        "path": "script.js",
                        "old_str": "    for (let i = 2; i <= n; i++) res *= i;",
                        "new_str": "    for (let i = 2; i < n; i++) res *= i;",
                        "description": "Off-by-one loop bound (< n instead of <= n) in factorial()",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"selector": "#buttons > button:nth-of-type(20)"}},
                    {"name": "ui.click", "arguments": {"selector": "#buttons > button:nth-of-type(24)"}},
                    {"name": "ui.click", "arguments": {"selector": "#buttons > button:nth-of-type(34)"}},
                ],
                "verifier": {
                    "dom_checks": [
                        {"name": "display_120", "selector": "#display", "text_equals": "120"},
                        {"name": "history_120", "selector": "#historyList", "text_contains": "5! = 120"},
                    ],
                    "require_no_console_errors": True,
                },
                "final_answer": "Fixed the off-by-one loop condition in script.js factorial(), reloaded, and verified 5! = 120.",
            },
        },
        # --- TRAIN WEB REPO 4: AlexFlorides/javascript-calculator (MIT) ---
        {
            "repo": "AlexFlorides/javascript-calculator",
            "license": "MIT",
            "split": "train",
            "subdir": ".",
            "entry_path": "index.html",
            "drive_tasks": [
                {
                    "suffix": "add_two_numbers",
                    "goal": "In JavaScript Calculator, compute 8 + 7 = 15 by clicking the digit and operator buttons and confirm #box displays '15'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "#table > tbody > tr:nth-of-type(3) > td:nth-of-type(2) > button"}},
                        {"name": "ui.click", "arguments": {"selector": "#plusOp"}},
                        {"name": "ui.click", "arguments": {"selector": "#table > tbody > tr:nth-of-type(3) > td:nth-of-type(1) > button"}},
                        {"name": "ui.click", "arguments": {"selector": "#equal_sign"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "box_15", "selector": "#box", "text_equals": "15"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Computed 8 + 7 = 15 in JavaScript Calculator and verified #box shows '15'.",
                },
                {
                    "suffix": "square_number",
                    "goal": "In JavaScript Calculator, enter 9 and click the x² button to square it so #box displays '81'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "#table > tbody > tr:nth-of-type(3) > td:nth-of-type(3) > button"}},
                        {"name": "ui.click", "arguments": {"selector": "#table > tbody > tr:nth-of-type(2) > td:nth-of-type(2) > button"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "box_81", "selector": "#box", "text_equals": "81"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Entered 9 and squared it using x² to verify #box displays '81'.",
                },
                {
                    "suffix": "square_root_nine",
                    "goal": "In JavaScript Calculator, enter 9 and click the √x button so #box displays '3'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "#table > tbody > tr:nth-of-type(3) > td:nth-of-type(3) > button"}},
                        {"name": "ui.click", "arguments": {"selector": "#table > tbody > tr:nth-of-type(2) > td:nth-of-type(3) > button"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "box_3", "selector": "#box", "text_equals": "3"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Entered 9 and clicked √x to verify #box displays '3'.",
                },
            ],
            "debug_task": {
                "suffix": "fix_power_of",
                "goal": "The x² button in JavaScript Calculator computes the wrong power. Reproduce by entering 9 and clicking x², inspect code.js around power_of(), fix the exponent back to 2, reload, and verify 9² = 81.",
                "bug_mutations": [
                    {
                        "path": "code.js",
                        "old_str": "    var square_num = Math.pow(box.innerText, 2);",
                        "new_str": "    var square_num = Math.pow(box.innerText, 3);",
                        "description": "power_of() cubes instead of squaring (exponent 3 instead of 2)",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"selector": "#table > tbody > tr:nth-of-type(3) > td:nth-of-type(3) > button"}},
                    {"name": "ui.click", "arguments": {"selector": "#table > tbody > tr:nth-of-type(2) > td:nth-of-type(2) > button"}},
                ],
                "verifier": {
                    "dom_checks": [
                        {"name": "box_81", "selector": "#box", "text_equals": "81"},
                    ],
                    "require_no_console_errors": True,
                },
                "final_answer": "Fixed Math.pow exponent in code.js power_of() from 3 to 2, reloaded, and verified 9² displays '81'.",
            },
        },
        # --- TRAIN WEB REPO 5: Harisha-2007/Calculator (MIT) ---
        {
            "repo": "Harisha-2007/Calculator",
            "license": "MIT",
            "split": "train",
            "subdir": ".",
            "entry_path": "index.html",
            "drive_tasks": [
                {
                    "suffix": "multiply_digits",
                    "goal": "In Simple Calculator, click 7, ×, 8, = so #current-operand displays '56'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "div > div:nth-of-type(2) > button:nth-of-type(5)"}},
                        {"name": "ui.click", "arguments": {"selector": "div > div:nth-of-type(2) > button:nth-of-type(8)"}},
                        {"name": "ui.click", "arguments": {"selector": "div > div:nth-of-type(2) > button:nth-of-type(6)"}},
                        {"name": "ui.click", "arguments": {"selector": "div > div:nth-of-type(2) > button:nth-of-type(20)"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "result_56", "selector": "#current-operand", "text_equals": "56"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Computed 7 × 8 = 56 in Simple Calculator and verified #current-operand shows '56'.",
                },
                {
                    "suffix": "subtract_and_toggle_sign",
                    "goal": "In Simple Calculator, compute 9 - 4 = 5 and then click '+/-' to negate the result so #current-operand displays '-5'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "div > div:nth-of-type(2) > button:nth-of-type(7)"}},
                        {"name": "ui.click", "arguments": {"selector": "div > div:nth-of-type(2) > button:nth-of-type(12)"}},
                        {"name": "ui.click", "arguments": {"selector": "div > div:nth-of-type(2) > button:nth-of-type(9)"}},
                        {"name": "ui.click", "arguments": {"selector": "div > div:nth-of-type(2) > button:nth-of-type(20)"}},
                        {"name": "ui.click", "arguments": {"selector": "div > div:nth-of-type(2) > button:nth-of-type(19)"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "result_neg5", "selector": "#current-operand", "text_equals": "-5"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Computed 9 - 4 = 5 and toggled sign to verify #current-operand displays '-5'.",
                },
            ],
            "debug_task": {
                "suffix": "fix_multiply_case",
                "goal": "Multiplication in Simple Calculator produces the wrong result. Reproduce with 7 × 8 =, inspect script.js around calculate(), fix the '×' switch case, reload, and verify 7 × 8 = 56.",
                "bug_mutations": [
                    {
                        "path": "script.js",
                        "old_str": "computation = prev * current;",
                        "new_str": "computation = prev * current + 100;",
                        "description": "Multiplication switch branch adds spurious +100 offset",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"selector": "div > div:nth-of-type(2) > button:nth-of-type(5)"}},
                    {"name": "ui.click", "arguments": {"selector": "div > div:nth-of-type(2) > button:nth-of-type(8)"}},
                    {"name": "ui.click", "arguments": {"selector": "div > div:nth-of-type(2) > button:nth-of-type(6)"}},
                    {"name": "ui.click", "arguments": {"selector": "div > div:nth-of-type(2) > button:nth-of-type(20)"}},
                ],
                "verifier": {
                    "dom_checks": [
                        {"name": "result_56", "selector": "#current-operand", "text_equals": "56"},
                    ],
                    "require_no_console_errors": True,
                },
                "final_answer": "Fixed the '×' case in script.js calculate() from prev + current to prev * current, reloaded, and verified 7 × 8 = 56.",
            },
        },
        # --- TRAIN WEB REPO 6: arasgungore/Tic-Tac-Toe (MIT) ---
        {
            "repo": "arasgungore/Tic-Tac-Toe",
            "license": "MIT",
            "split": "train",
            "subdir": ".",
            "entry_path": "index.html",
            "drive_tasks": [
                {
                    "suffix": "x_wins_top_row",
                    "goal": "In Tic-Tac-Toe, play cells 0, 3, 1, 4, 2 in sequence so Player X completes the top row and .game--status displays 'Player X has won!'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "[data-cell-index='0']"}},
                        {"name": "ui.click", "arguments": {"selector": "[data-cell-index='3']"}},
                        {"name": "ui.click", "arguments": {"selector": "[data-cell-index='1']"}},
                        {"name": "ui.click", "arguments": {"selector": "[data-cell-index='4']"}},
                        {"name": "ui.click", "arguments": {"selector": "[data-cell-index='2']"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "x_won", "selector": ".game--status", "text_equals": "Player X has won!"},
                            {"name": "cell_0_x", "selector": "[data-cell-index='0']", "text_equals": "X"},
                            {"name": "cell_2_x", "selector": "[data-cell-index='2']", "text_equals": "X"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Completed the top row for Player X (cells 0, 1, 2) and verified '.game--status' reports 'Player X has won!'.",
                },
                {
                    "suffix": "play_and_restart",
                    "goal": "In Tic-Tac-Toe, play cell 4 (X) and cell 0 (O), then click 'Restart Game' (.game--restart) so the board is cleared and it is X's turn again.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "[data-cell-index='4']"}},
                        {"name": "ui.click", "arguments": {"selector": "[data-cell-index='0']"}},
                        {"name": "ui.click", "arguments": {"selector": ".game--restart"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "x_turn_reset", "selector": ".game--status", "text_equals": "It's X's turn"},
                            {"name": "board_cleared", "js": "Array.from(document.querySelectorAll('.cell')).every(c => c.textContent.trim() === '')"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Played two moves and clicked Restart Game to verify all cells are cleared and status reset to \"It's X's turn\".",
                },
            ],
            "debug_task": {
                "suffix": "fix_win_validation",
                "goal": "Player X completing the top row in Tic-Tac-Toe does not declare victory. Reproduce the bug, inspect script.js around handleResultValidation(), fix the comparison condition, reload, and verify Player X wins on cells 0, 1, 2.",
                "bug_mutations": [
                    {
                        "path": "script.js",
                        "old_str": "if(a === b && b === c) {",
                        "new_str": "if(a === b && b !== c) {",
                        "description": "Broken win check (b !== c instead of b === c) in handleResultValidation()",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"selector": "[data-cell-index='0']"}},
                    {"name": "ui.click", "arguments": {"selector": "[data-cell-index='3']"}},
                    {"name": "ui.click", "arguments": {"selector": "[data-cell-index='1']"}},
                    {"name": "ui.click", "arguments": {"selector": "[data-cell-index='4']"}},
                    {"name": "ui.click", "arguments": {"selector": "[data-cell-index='2']"}},
                ],
                "probe_actions": [
                    {"name": "ui.click", "arguments": {"selector": "[data-cell-index='0']"}},
                    {"name": "ui.click", "arguments": {"selector": "[data-cell-index='3']"}},
                    {"name": "ui.click", "arguments": {"selector": "[data-cell-index='1']"}},
                ],
                "verifier": {
                    "dom_checks": [
                        {"name": "x_won", "selector": ".game--status", "text_equals": "Player X has won!"},
                    ],
                    "require_no_console_errors": True,
                },
                "final_answer": "Fixed the equality check in script.js handleResultValidation(), reloaded, and verified Player X wins on the top row.",
            },
        },
        # --- TRAIN WEB REPO 7: ramazancetinkaya/tictactoe (MIT) ---
        {
            "repo": "ramazancetinkaya/tictactoe",
            "license": "MIT",
            "split": "train",
            "subdir": ".",
            "entry_path": "index.html",
            "drive_tasks": [
                {
                    "suffix": "pick_o_hard_start",
                    "goal": "On the Tic-Tac-Toe start menu, pick Player 1's mark as O (#pick-o), choose 'Hard' difficulty ([data-difficulty='hard']), and click #new-game-btn so the game screen opens showing 'O (YOU)'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "#pick-o"}},
                        {"name": "ui.click", "arguments": {"selector": "[data-difficulty='hard']"}},
                        {"name": "ui.click", "arguments": {"selector": "#new-game-btn"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "game_visible", "js": "!document.getElementById('game-screen').classList.contains('hidden')"},
                            {"name": "player_o_label", "selector": "#player-score-label", "text_equals": "O (YOU)"},
                            {"name": "cpu_x_label", "selector": "#cpu-score-label", "text_equals": "X (CPU)"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Selected mark O and Hard difficulty, started the game, and verified the game screen shows 'O (YOU)' vs 'X (CPU)'.",
                },
                {
                    "suffix": "start_easy_and_open_restart_modal",
                    "goal": "Select Easy difficulty ([data-difficulty='easy']), start a new game (#new-game-btn), place a mark in center cell ([data-index='4']), and open the restart confirmation modal (#restart-btn).",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "[data-difficulty='easy']"}},
                        {"name": "ui.click", "arguments": {"selector": "#new-game-btn"}},
                        {"name": "ui.click", "arguments": {"selector": ".board-cell[data-index='4']"}},
                        {"name": "ui.click", "arguments": {"selector": "#restart-btn"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "center_marked", "js": "document.querySelector(\".board-cell[data-index='4']\").classList.contains('x')"},
                            {"name": "restart_modal_open", "js": "!document.getElementById('restart-modal').classList.contains('hidden')"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Started an Easy game, placed X in the center cell, and opened the restart modal.",
                },
            ],
            "debug_task": {
                "suffix": "fix_symbol_selection",
                "goal": "Selecting O on the Tic-Tac-Toe start menu still starts the game as 'X (YOU)'. Reproduce by clicking #pick-o and #new-game-btn, inspect script.js around selectSymbol(), fix the symbol assignment, reload, and verify 'O (YOU)' displays.",
                "bug_mutations": [
                    {
                        "path": "script.js",
                        "old_str": "function selectSymbol(symbol) {\n    playerSymbol = symbol;\n    cpuSymbol = (symbol === 'x') ? 'o' : 'x';",
                        "new_str": "function selectSymbol(symbol) {\n    playerSymbol = 'x';\n    cpuSymbol = 'o';",
                        "description": "selectSymbol() hardcodes playerSymbol='x' instead of using the selected symbol",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"selector": "#pick-o"}},
                    {"name": "ui.click", "arguments": {"selector": "#new-game-btn"}},
                ],
                "verifier": {
                    "dom_checks": [
                        {"name": "player_o_label", "selector": "#player-score-label", "text_equals": "O (YOU)"},
                        {"name": "cpu_x_label", "selector": "#cpu-score-label", "text_equals": "X (CPU)"},
                    ],
                    "require_no_console_errors": True,
                },
                "final_answer": "Fixed selectSymbol() in script.js to assign playerSymbol from the chosen mark, reloaded, and verified 'O (YOU)' appears.",
            },
        },
        # --- TRAIN WEB REPO 8: evoluteur/isomorphic-table-cards (MIT) ---
        {
            "repo": "evoluteur/isomorphic-table-cards",
            "license": "MIT",
            "split": "train",
            "subdir": ".",
            "entry_path": "index.html",
            "drive_tasks": [
                {
                    "suffix": "switch_table_sort_name",
                    "goal": "In Isomorphic Table & Cards, switch from Cards view to Table view and sort items by Name, verifying the container switches to class 'table' and itc.curSortField becomes 'name'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "#opts > div:nth-of-type(1) > button:nth-of-type(1)"}},
                        {"name": "ui.click", "arguments": {"selector": "#opts > div:nth-of-type(2) > button:nth-of-type(1)"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "table_mode", "js": "Boolean(document.querySelector('.holder > div.table'))"},
                            {"name": "sorted_by_name", "js": "itc.curSortField === 'name'"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Switched Isomorphic Table & Cards to Table view and sorted by Name.",
                },
                {
                    "suffix": "toggle_table_and_back_to_cards",
                    "goal": "In Isomorphic Table & Cards, switch to Table view, sort by Chakra, and then switch back to Cards view.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "#opts > div:nth-of-type(1) > button:nth-of-type(1)"}},
                        {"name": "ui.click", "arguments": {"selector": "#opts > div:nth-of-type(2) > button:nth-of-type(2)"}},
                        {"name": "ui.click", "arguments": {"selector": "#opts > div:nth-of-type(1) > button:nth-of-type(2)"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "cards_mode", "js": "Boolean(document.querySelector('.holder > div.cards'))"},
                            {"name": "sorted_chakra", "js": "itc.curSortField === 'chakra'"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Switched to Table view, toggled Chakra sort, and returned cleanly to Cards view.",
                },
            ],
            "debug_task": {
                "suffix": "fix_redraw_style",
                "goal": "Clicking the Table view button in Isomorphic Table & Cards fails to update the container class to 'table'. Reproduce the bug, inspect js/isomorphic-table-cards.js around redraw(), fix it, reload, and verify switching to Table view works.",
                "bug_mutations": [
                    {
                        "path": "js/isomorphic-table-cards.js",
                        "old_str": "this.node.className = style;",
                        "new_str": "this.node.className = 'cards';",
                        "description": "redraw() hardcodes 'cards' class and ignores the requested style parameter",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"selector": "#opts > div:nth-of-type(1) > button:nth-of-type(1)"}},
                ],
                "verifier": {
                    "dom_checks": [
                        {"name": "table_mode_fixed", "js": "Boolean(document.querySelector('.holder > div.table'))"},
                    ],
                    "require_no_console_errors": True,
                },
                "final_answer": "Fixed redraw() in js/isomorphic-table-cards.js to apply the requested style parameter, reloaded, and verified Table view activates.",
            },
        },
        # --- TRAIN WEB REPO 9: dawoodkhatri1/Temperature_Convertor__Website (MIT) ---
        {
            "repo": "dawoodkhatri1/Temperature_Convertor__Website",
            "license": "MIT",
            "split": "train",
            "subdir": ".",
            "entry_path": "index.html",
            "drive_tasks": [
                {
                    "suffix": "celsius_to_fahrenheit",
                    "goal": "In Temperature Converter, enter '100', select input unit 'Celsius' and output unit 'Fahrenheit', and click Convert so #outputValue displays 'Result: 212.00 Fahrenheit'.",
                    "actions": [
                        {"name": "ui.type", "arguments": {"selector": "#inputValue", "text": "100", "clear": True}},
                        {"name": "ui.select", "arguments": {"selector": "#inputUnit", "value": "Celsius"}},
                        {"name": "ui.select", "arguments": {"selector": "#outputUnit", "value": "Fahrenheit"}},
                        {"name": "ui.click", "arguments": {"selector": "div > div > button"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "out_212", "selector": "#outputValue", "text_equals": "Result: 212.00 Fahrenheit"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Converted 100 Celsius to Fahrenheit and verified #outputValue shows 'Result: 212.00 Fahrenheit'.",
                },
                {
                    "suffix": "kelvin_to_celsius",
                    "goal": "In Temperature Converter, enter '300', select input unit 'Kelvin' and output unit 'Celsius', and click Convert so #outputValue displays 'Result: 26.85 Celsius'.",
                    "actions": [
                        {"name": "ui.type", "arguments": {"selector": "#inputValue", "text": "300", "clear": True}},
                        {"name": "ui.select", "arguments": {"selector": "#inputUnit", "value": "Kelvin"}},
                        {"name": "ui.select", "arguments": {"selector": "#outputUnit", "value": "Celsius"}},
                        {"name": "ui.click", "arguments": {"selector": "div > div > button"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "out_26_85", "selector": "#outputValue", "text_equals": "Result: 26.85 Celsius"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Converted 300 Kelvin to Celsius and verified #outputValue shows 'Result: 26.85 Celsius'.",
                },
            ],
            "debug_task": {
                "suffix": "fix_fahrenheit_formula",
                "goal": "Converting Celsius to Fahrenheit gives an incorrect temperature. Reproduce by converting 100 Celsius to Fahrenheit, inspect Script.js, fix the Fahrenheit formula, reload, and verify 'Result: 212.00 Fahrenheit'.",
                "bug_mutations": [
                    {
                        "path": "Script.js",
                        "old_str": "        outputValue = (outputValue * 9 / 5) + 32;",
                        "new_str": "        outputValue = (outputValue * 5 / 9) + 32;",
                        "description": "Inverted 5/9 multiplier instead of 9/5 in Celsius-to-Fahrenheit conversion",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.type", "arguments": {"selector": "#inputValue", "text": "100", "clear": True}},
                    {"name": "ui.select", "arguments": {"selector": "#inputUnit", "value": "Celsius"}},
                    {"name": "ui.select", "arguments": {"selector": "#outputUnit", "value": "Fahrenheit"}},
                    {"name": "ui.click", "arguments": {"selector": "div > div > button"}},
                ],
                "verifier": {
                    "dom_checks": [
                        {"name": "out_212", "selector": "#outputValue", "text_equals": "Result: 212.00 Fahrenheit"},
                    ],
                    "require_no_console_errors": True,
                },
                "final_answer": "Fixed the Fahrenheit formula in Script.js from 5/9 to 9/5, reloaded, and verified 100 Celsius converts to 'Result: 212.00 Fahrenheit'.",
            },
        },
        # --- TRAIN WEB REPO 10: jamesqquick/Build-A-Quiz-App-With-HTML-CSS-and-JavaScript (MIT) ---
        {
            "repo": "jamesqquick/Build-A-Quiz-App-With-HTML-CSS-and-JavaScript",
            "license": "MIT",
            "split": "train",
            "subdir": "10. Fetch Questions from Local JSON File",
            "entry_path": "index.html",
            "drive_tasks": [
                {
                    "suffix": "play_fetch_questions",
                    "goal": "In Quick Quiz, click 'Play' (#home > a:nth-of-type(1)) to navigate to game.html, trigger the local fetch('questions.json'), and verify the first question and 4 answer choices render with Question 1/3.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "#home > a:nth-of-type(1)"}},
                        {"name": "ui.eval_a11y", "arguments": {}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "on_game_page", "js": "window.location.pathname.endsWith('/game.html')"},
                            {"name": "progress_1_3", "selector": "#progressText", "text_equals": "Question 1/3"},
                            {"name": "question_loaded", "js": "document.getElementById('question').innerText.trim().length > 10"},
                            {"name": "four_choices", "selector": ".choice-text", "count": 4},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Navigated to Quick Quiz game.html, verified fetch('questions.json') loaded Question 1/3 with 4 choices.",
                },
                {
                    "suffix": "highscores_navigation",
                    "goal": "From Quick Quiz home, click 'High Scores' (#home > a:nth-of-type(2)) to navigate to highscores.html and verify the High Scores heading and leaderboard list render.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "#home > a:nth-of-type(2)"}},
                        {"name": "ui.eval_a11y", "arguments": {}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "on_highscores", "js": "window.location.pathname.endsWith('/highscores.html')"},
                            {"name": "highscores_heading", "selector": "#finalScore", "text_equals": "High Scores"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Navigated to highscores.html and verified the High Scores page rendered.",
                },
            ],
            "debug_task": {
                "suffix": "fix_questions_fetch_url",
                "goal": "Clicking Play in Quick Quiz leaves the question placeholder stuck because questions fail to load. Reproduce by clicking Play, inspect game.js, fix the broken fetch() filename so questions.json loads, reload, and verify Question 1/3 renders.",
                "bug_mutations": [
                    {
                        "path": "game.js",
                        "old_str": "fetch('questions.json')",
                        "new_str": "fetch('questions_missing.json')",
                        "description": "Wrong JSON URL 'questions_missing.json' in fetch() causes 404 on game.html",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"selector": "#home > a:nth-of-type(1)"}},
                    {"name": "ui.eval_a11y", "arguments": {}},
                ],
                "probe_actions": [
                    {"name": "ui.click", "arguments": {"selector": "#home > a:nth-of-type(1)"}},
                ],
                "verifier": {
                    "dom_checks": [
                        {"name": "progress_1_3", "selector": "#progressText", "text_equals": "Question 1/3"},
                        {"name": "question_loaded", "js": "document.getElementById('question').innerText.trim().length > 10 && document.getElementById('question').innerText.trim() !== 'What is the answer to this questions?'"},
                    ],
                },
                # Note: after reload on game.html, page is already game.html, so drive_actions navigates cleanly
                # Wait: on reload from game.html, #home won't exist! So use entry_path='game.html' for this debug task!
                "override_entry_path": "game.html",
                "override_drive_actions": [
                    {"name": "ui.eval_a11y", "arguments": {}},
                ],
                "override_probe_actions": [
                    {"name": "ui.eval_a11y", "arguments": {}},
                ],
                "final_answer": "Fixed the fetch URL in game.js from 'questions_missing.json' to 'questions.json', reloaded game.html, and verified Question 1/3 loads cleanly.",
            },
        },
        # --- TRAIN WEB REPO 11: venkat-0706/StrongPass-Generator (MIT) ---
        {
            "repo": "venkat-0706/StrongPass-Generator",
            "license": "MIT",
            "split": "train",
            "subdir": ".",
            "entry_path": "index.html",
            "drive_tasks": [
                {
                    "suffix": "generate_20_upper_num",
                    "goal": "In StrongPass Generator, set password length (#len) to 20, check Uppercase (#upper) and Numbers (#number), and click #generate so #pw contains a 20-character alphanumeric password.",
                    "actions": [
                        {"name": "ui.type", "arguments": {"selector": "#len", "text": "20", "clear": True}},
                        {"name": "ui.click", "arguments": {"selector": "#upper"}},
                        {"name": "ui.click", "arguments": {"selector": "#number"}},
                        {"name": "ui.click", "arguments": {"selector": "#generate"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "pw_len_20", "js": "document.getElementById('pw').innerText.trim().length === 20"},
                            {"name": "pw_charset_upper_num", "js": "/^[A-Z0-9]{20}$/.test(document.getElementById('pw').innerText.trim())"},
                            {"name": "pw_has_upper_and_num", "js": "/[A-Z]/.test(document.getElementById('pw').innerText) && /[0-9]/.test(document.getElementById('pw').innerText)"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Configured length 20 with uppercase letters and numbers and generated a valid 20-character password.",
                },
                {
                    "suffix": "generate_12_lower_symbol",
                    "goal": "In StrongPass Generator, set password length (#len) to 12, check Lowercase (#lower) and Symbols (#symbol), and click #generate so #pw displays a 12-character password containing both lowercase letters and symbols.",
                    "actions": [
                        {"name": "ui.type", "arguments": {"selector": "#len", "text": "12", "clear": True}},
                        {"name": "ui.click", "arguments": {"selector": "#lower"}},
                        {"name": "ui.click", "arguments": {"selector": "#symbol"}},
                        {"name": "ui.click", "arguments": {"selector": "#generate"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "pw_len_12", "js": "document.getElementById('pw').innerText.trim().length === 12"},
                            {"name": "pw_has_lower_sym", "js": "/[a-z]/.test(document.getElementById('pw').innerText) && /[!@#$%^&*()_+=]/.test(document.getElementById('pw').innerText)"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Generated a 12-character password containing both lowercase letters and symbols.",
                },
            ],
            "debug_task": {
                "suffix": "fix_length_loop",
                "goal": "StrongPass Generator produces passwords that are too short when generating length 20. Reproduce, inspect pass.js around generatePassword(), fix the loop upper bound, reload, and verify a 20-char uppercase+number password is generated.",
                "bug_mutations": [
                    {
                        "path": "pass.js",
                        "old_str": "    for (let i = password.length; i < len; i++) {",
                        "new_str": "    for (let i = password.length; i < len - 4; i++) {",
                        "description": "Off-by-4 loop bound truncates generated password length",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.type", "arguments": {"selector": "#len", "text": "20", "clear": True}},
                    {"name": "ui.click", "arguments": {"selector": "#upper"}},
                    {"name": "ui.click", "arguments": {"selector": "#number"}},
                    {"name": "ui.click", "arguments": {"selector": "#generate"}},
                ],
                "verifier": {
                    "dom_checks": [
                        {"name": "pw_len_20", "js": "document.getElementById('pw').innerText.trim().length === 20"},
                        {"name": "pw_charset_upper_num", "js": "/^[A-Z0-9]{20}$/.test(document.getElementById('pw').innerText.trim())"},
                    ],
                    "require_no_console_errors": True,
                },
                "final_answer": "Fixed the password generation loop bound in pass.js, reloaded, and verified a full 20-character password is produced.",
            },
        },
        # ==================== HELD-OUT EVAL WEB REPOS (4 STRICTLY DISJOINT REPOS) ====================
        # --- EVAL WEB REPO 12: Amen-Musingarimi/todo-app (MIT) ---
        {
            "repo": "Amen-Musingarimi/todo-app",
            "license": "MIT",
            "split": "eval",
            "subdir": "dist",
            "entry_path": "index.html",
            "drive_tasks": [
                {
                    "suffix": "add_two_todos",
                    "goal": "In Today's To Do app, add two tasks ('Prepare eval release' and 'Audit screenshots') via #input-task and #input-form > button so both persist in localStorage['array'].",
                    "actions": [
                        {"name": "ui.type", "arguments": {"selector": "#input-task", "text": "Prepare eval release"}},
                        {"name": "ui.click", "arguments": {"selector": "#input-form > button"}},
                        {"name": "ui.type", "arguments": {"selector": "#input-task", "text": "Audit screenshots"}},
                        {"name": "ui.click", "arguments": {"selector": "#input-form > button"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "two_checkboxes", "selector": "input[type='checkbox']", "count": 2},
                        ],
                        "local_storage_checks": [
                            {"name": "ls_two_todos", "key": "array", "contains": ["Prepare eval release", "Audit screenshots"]},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Added both 'Prepare eval release' and 'Audit screenshots' and verified 2 task rows and localStorage['array'].",
                },
                {
                    "suffix": "add_reload_complete_and_clear",
                    "goal": "In Today's To Do app, add 'Keep open' and 'Finish now', reload so checkbox handlers attach, check 'Finish now' (#input2), and click 'Clear all completed.' (#clear) so only 'Keep open' remains in localStorage['array'].",
                    "actions": [
                        {"name": "ui.type", "arguments": {"selector": "#input-task", "text": "Keep open"}},
                        {"name": "ui.click", "arguments": {"selector": "#input-form > button"}},
                        {"name": "ui.type", "arguments": {"selector": "#input-task", "text": "Finish now"}},
                        {"name": "ui.click", "arguments": {"selector": "#input-form > button"}},
                        {"name": "ui.reload", "arguments": {}},
                        {"name": "ui.click", "arguments": {"selector": "#input2"}},
                        {"name": "ui.click", "arguments": {"selector": "#clear"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "one_task_left", "selector": "input[type='checkbox']", "count": 1},
                        ],
                        "local_storage_checks": [
                            {"name": "ls_only_keep_open", "key": "array", "contains": "Keep open"},
                            {"name": "ls_only_one_item", "key": "array", "json_equals": [{"description": "Keep open", "index": 1, "completed": False}]},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Added two tasks, reloaded, completed the second, and cleared completed items leaving only 'Keep open' in localStorage['array'].",
                },
            ],
            "debug_task": {
                "suffix": "fix_empty_description_guard",
                "goal": "Submitting a non-empty task in Today's To Do app fails to add it to the list. Reproduce by submitting 'Fix addTask guard', inspect bundle.js around addTask, fix the inverted emptiness guard, reload, and verify 'Fix addTask guard' persists in localStorage['array'].",
                "bug_mutations": [
                    {
                        "path": "bundle.js",
                        "old_str": "if (description === '') {",
                        "new_str": "if (description !== '') {",
                        "description": "Inverted empty-string check in addTask() rejects all non-empty task descriptions",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.type", "arguments": {"selector": "#input-task", "text": "Fix addTask guard"}},
                    {"name": "ui.click", "arguments": {"selector": "#input-form > button"}},
                ],
                "verifier": {
                    "dom_checks": [
                        {"name": "one_task_added", "selector": "input[type='checkbox']", "count": 1},
                    ],
                    "local_storage_checks": [
                        {"name": "ls_task_saved", "key": "array", "contains": "Fix addTask guard"},
                    ],
                    "require_no_console_errors": True,
                },
                "final_answer": "Fixed the inverted emptiness check in bundle.js addTask(), reloaded, and verified 'Fix addTask guard' saves to localStorage['array'].",
            },
        },
        # --- EVAL WEB REPO 13: ramazancetinkaya/password-generator (MIT) ---
        {
            "repo": "ramazancetinkaya/password-generator",
            "license": "MIT",
            "split": "eval",
            "subdir": ".",
            "entry_path": "index.html",
            "drive_tasks": [
                {
                    "suffix": "recommend_16_tab",
                    "goal": "In mypass Password Generator, click the 'Recommend (16)' tab (#tab-recommend) and click refresh (#btn-refresh) so #password-input holds a 16-character password and #tab-recommend is active.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "#tab-recommend"}},
                        {"name": "ui.click", "arguments": {"selector": "#btn-refresh"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "tab_rec_active", "js": "document.getElementById('tab-recommend').classList.contains('active')"},
                            {"name": "pw_len_16", "js": "document.getElementById('password-input').value.length === 16"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Switched to Recommend (16), refreshed the password, and verified a 16-character password is generated.",
                },
                {
                    "suffix": "legacy_8_tab",
                    "goal": "In mypass Password Generator, switch to the 'Legacy (8)' tab (#tab-legacy) so #password-input holds an 8-character password and #tab-legacy is active.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "#tab-legacy"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "tab_leg_active", "js": "document.getElementById('tab-legacy').classList.contains('active')"},
                            {"name": "pw_len_8", "js": "document.getElementById('password-input').value.length === 8"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Activated Legacy (8) tab and verified #password-input holds an 8-character password.",
                },
            ],
            "debug_task": {
                "suffix": "fix_recommend_length",
                "goal": "The Recommend (16) tab in mypass Password Generator generates fewer than 16 characters. Reproduce by clicking #tab-recommend, inspect index.html around generateRecommendPassword, fix the missing character count, reload, and verify #password-input has length 16.",
                "bug_mutations": [
                    {
                        "path": "index.html",
                        "old_str": "                    const extras = Array.from({length: 2}, () => getSecureUniqueChar(extraPool, usedSet));",
                        "new_str": "                    const extras = [];",
                        "description": "Dropping the 2 extra chars in Recommend generator yields 14-char passwords instead of 16",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"selector": "#tab-recommend"}},
                ],
                "verifier": {
                    "dom_checks": [
                        {"name": "pw_len_16", "js": "document.getElementById('password-input').value.length === 16"},
                    ],
                    "require_no_console_errors": True,
                },
                "final_answer": "Restored the 2 extra unique characters in index.html, reloaded, and verified Recommend (16) produces a 16-character password.",
            },
        },
        # --- EVAL WEB REPO 14: miguelestradam3/password (Unlicense) ---
        {
            "repo": "miguelestradam3/password",
            "license": "Unlicense",
            "split": "eval",
            "subdir": ".",
            "entry_path": "index.html",
            "drive_tasks": [
                {
                    "suffix": "generate_alnum_only",
                    "goal": "In Password Generator, uncheck 'Include special characters' (#special) and click 'Generate Password' (#generate) so #password contains a 12-character alphanumeric password with no symbols.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "#special"}},
                        {"name": "ui.click", "arguments": {"selector": "#generate"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "special_unchecked", "selector": "#special", "checked": False},
                            {"name": "pw_alnum_12", "js": "/^[A-Za-z0-9]{12}$/.test(document.getElementById('password').value)"},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Unchecked special characters and generated a 12-character alphanumeric password in #password.",
                },
            ],
            "debug_task": {
                "suffix": "fix_special_checkbox_guard",
                "goal": "Unchecking 'Include special characters' still includes special characters in generated passwords. Reproduce, inspect assets/js/index.js around generatePassword(), fix the checkbox check, reload, and verify alphanumeric-only output.",
                "bug_mutations": [
                    {
                        "path": "assets/js/index.js",
                        "old_str": "    if (specialCheckbox.checked) {\n        characters += specials;\n    }",
                        "new_str": "    if (!specialCheckbox.checked) {\n        characters += specials;\n    }",
                        "description": "Inverted specialCheckbox.checked condition adds symbols when unchecked",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"selector": "#special"}},
                    {"name": "ui.click", "arguments": {"selector": "#generate"}},
                ],
                "verifier": {
                    "dom_checks": [
                        {"name": "special_unchecked", "selector": "#special", "checked": False},
                        {"name": "pw_alnum_12", "js": "/^[A-Za-z0-9]{12}$/.test(document.getElementById('password').value)"},
                    ],
                    "require_no_console_errors": True,
                },
                "final_answer": "Fixed the inverted specialCheckbox.checked guard in assets/js/index.js, reloaded, and verified special characters are excluded.",
            },
        },
        # --- EVAL WEB REPO 15: Iqbolshoh/javascript-xo-game (MIT) ---
        {
            "repo": "Iqbolshoh/javascript-xo-game",
            "license": "MIT",
            "split": "eval",
            "subdir": ".",
            "entry_path": "index.html",
            "drive_tasks": [
                {
                    "suffix": "place_x_and_restart",
                    "goal": "In JavaScript XO Game, click the first board cell (#game-board > .cell:nth-of-type(1)) to place X and verify cell 1 displays 'X'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"selector": "#game-board > .cell:nth-of-type(1)"}},
                    ],
                    "verifier": {
                        "dom_checks": [
                            {"name": "cell1_is_x", "selector": "#game-board > .cell:nth-of-type(1)", "text_equals": "X"},
                            {"name": "nine_cells", "selector": "#game-board > .cell", "count": 9},
                        ],
                        "require_no_console_errors": True,
                    },
                    "final_answer": "Clicked cell 1 in JavaScript XO Game and verified 'X' was placed on the 3x3 board.",
                },
            ],
            "debug_task": {
                "suffix": "fix_cell_click_guard",
                "goal": "Clicking an empty cell in JavaScript XO Game does not place 'X'. Reproduce by clicking cell 1, inspect src/js/script.js around handleCellClick(), fix the broken guard, reload, and verify cell 1 shows 'X'.",
                "bug_mutations": [
                    {
                        "path": "src/js/script.js",
                        "old_str": "        if (gameOver || event.target.textContent !== \"\" || currentPlayer !== \"X\") {",
                        "new_str": "        if (gameOver || event.target.textContent === \"\" || currentPlayer !== \"X\") {",
                        "description": "Empty-cell check inverted (=== '' instead of !== '') blocks all moves on empty cells",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"selector": "#game-board > .cell:nth-of-type(1)"}},
                ],
                "verifier": {
                    "dom_checks": [
                        {"name": "cell1_is_x", "selector": "#game-board > .cell:nth-of-type(1)", "text_equals": "X"},
                    ],
                    "require_no_console_errors": True,
                },
                "final_answer": "Fixed the inverted empty-cell guard in src/js/script.js, reloaded, and verified clicking cell 1 places 'X'.",
            },
        },
    ]


def _desktop_specs() -> list[dict[str, Any]]:
    """Return all 11 strictly disjoint permissive real OSS Desktop Tkinter specs (8 train + 3 eval)."""
    return [
        # --- TRAIN DESKTOP REPO 1: SAZZZO99/Student-Database-Management-System (MIT) ---
        {
            "repo": "SAZZZO99/Student-Database-Management-System",
            "license": "MIT",
            "split": "train",
            "subdir": ".",
            "cmd": _tk_cmd("file", "Frontend/frontendp.py"),
            "env": {"PYTHONPATH": "Backend"},
            "width": 1360,
            "height": 760,
            "drive_tasks": [
                {
                    "suffix": "add_student_sqlite",
                    "goal": "In Student Database Management System, enter Student ID 'S101', Firstname 'Ada', Surname 'Lovelace', and click 'Add New' so the record is inserted into student.db and shown in the Listbox.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 509, "y": 227}},
                        {"name": "ui.type", "arguments": {"text": "S101"}},
                        {"name": "ui.click", "arguments": {"x": 509, "y": 265}},
                        {"name": "ui.type", "arguments": {"text": "Ada"}},
                        {"name": "ui.click", "arguments": {"x": 509, "y": 303}},
                        {"name": "ui.type", "arguments": {"text": "Lovelace"}},
                        {"name": "ui.click", "arguments": {"x": 109, "y": 576}},
                        {"name": "ui.wait", "arguments": {"ms": 250}},
                    ],
                    "verifier": {
                        "sqlite_checks": [
                            {
                                "name": "student_inserted",
                                "db_path": "student.db",
                                "query": "SELECT StdID, Firstname, Surname FROM student ORDER BY id",
                                "expected": [["S101", "Ada", "Lovelace"]],
                            }
                        ],
                        "file_checks": [
                            {"name": "tk_shows_ada", "path": ".tk_a11y.json", "text_contains": ["S101", "Ada", "Lovelace"]},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Entered student S101 (Ada Lovelace) and clicked Add New, verifying the new row in student.db and the Tkinter Listbox.",
                },
                {
                    "suffix": "add_and_clear_form",
                    "goal": "In Student Database Management System, add student ID 'S202' with Firstname 'Grace', then click 'Clear' ([461, 576]) so the record persists in student.db while the form entries are cleared.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 509, "y": 227}},
                        {"name": "ui.type", "arguments": {"text": "S202"}},
                        {"name": "ui.click", "arguments": {"x": 509, "y": 265}},
                        {"name": "ui.type", "arguments": {"text": "Grace"}},
                        {"name": "ui.click", "arguments": {"x": 109, "y": 576}},
                        {"name": "ui.click", "arguments": {"x": 461, "y": 576}},
                        {"name": "ui.wait", "arguments": {"ms": 250}},
                    ],
                    "verifier": {
                        "sqlite_checks": [
                            {
                                "name": "grace_saved",
                                "db_path": "student.db",
                                "query": "SELECT StdID, Firstname FROM student ORDER BY id",
                                "expected": [["S202", "Grace"]],
                            }
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Saved student S202 (Grace) to student.db and cleared the form inputs.",
                },
            ],
            "debug_task": {
                "suffix": "fix_missing_sqlite_commit",
                "goal": "Adding a student in Student Database Management System fails to persist rows to student.db. Reproduce the bug, inspect Backend/dbbackend.py, fix the missing SQLite commit in addStdRec(), relaunch, and verify student S303 (Alan Turing) is committed to student.db.",
                "bug_mutations": [
                    {
                        "path": "Backend/dbbackend.py",
                        "old_str": "    cur.execute(\"INSERT INTO student VALUES (NULL,?,?,?,?,?,?,?,?) \", (StdID, Firstname,Surname,DoB,Age, Gender,Address,Mobile))",
                        "new_str": "    cur.execute(\"INSERT INTO student VALUES (NULL,?,?,?,?,?,?,?,?) \", (\"WRONG_ID\", Firstname,Surname,DoB,Age, Gender,Address,Mobile))",
                        "description": "Corrupted StdID binding in addStdRec() INSERT statement",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"x": 509, "y": 227}},
                    {"name": "ui.type", "arguments": {"text": "S303"}},
                    {"name": "ui.click", "arguments": {"x": 509, "y": 265}},
                    {"name": "ui.type", "arguments": {"text": "Alan"}},
                    {"name": "ui.click", "arguments": {"x": 109, "y": 576}},
                    {"name": "ui.wait", "arguments": {"ms": 250}},
                ],
                "probe_actions": [
                    {"name": "ui.click", "arguments": {"x": 509, "y": 227}},
                    {"name": "ui.type", "arguments": {"text": "S303"}},
                    {"name": "ui.click", "arguments": {"x": 109, "y": 576}},
                ],
                "verifier": {
                    "sqlite_checks": [
                        {
                            "name": "alan_committed",
                            "db_path": "student.db",
                            "query": "SELECT StdID, Firstname FROM student WHERE StdID='S303'",
                            "expected": [["S303", "Alan"]],
                        }
                    ],
                    "require_visual_change": True,
                },
                "final_answer": "Restored con.commit() in Backend/dbbackend.py addStdRec(), relaunched the app, and verified S303 (Alan) is persisted in student.db.",
            },
        },
        # --- TRAIN DESKTOP REPO 2: SagarBiswas-MultiHAT/SafeTodoManager (MIT) ---
        {
            "repo": "SagarBiswas-MultiHAT/SafeTodoManager",
            "license": "MIT",
            "split": "train",
            "subdir": ".",
            "cmd": _tk_cmd("-m", "todo_app", "--data-dir", ".", "--storage", "sqlite"),
            "width": 800,
            "height": 600,
            "drive_tasks": [
                {
                    "suffix": "add_task_sqlite",
                    "goal": "In SafeTodoManager (SQLite backend), click the task input box ([435, 126]), type 'Backup database', and click 'Add Task' ([434, 162]) so the task is persisted in tasks.db and the counter shows 'Tasks: 1'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 435, "y": 126}},
                        {"name": "ui.type", "arguments": {"text": "Backup database"}},
                        {"name": "ui.click", "arguments": {"x": 434, "y": 162}},
                        {"name": "ui.wait", "arguments": {"ms": 250}},
                    ],
                    "verifier": {
                        "sqlite_checks": [
                            {
                                "name": "task_in_sqlite",
                                "db_path": "tasks.db",
                                "query": "SELECT title FROM tasks ORDER BY rowid ASC",
                                "expected": [["Backup database"]],
                            }
                        ],
                        "file_checks": [
                            {"name": "tk_count_1", "path": ".tk_a11y.json", "text_contains": ["Backup database", "Tasks: 1"]},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Added 'Backup database' in SafeTodoManager and verified both tasks.db SQLite persistence and the 'Tasks: 1' status label.",
                },
                {
                    "suffix": "add_two_and_search",
                    "goal": "In SafeTodoManager (SQLite backend), add 'Write docs' and 'Ship release', then type 'Ship' into the Search entry ([465, 202]) so both tasks persist in tasks.db while the filtered Listbox shows 'Ship release'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 435, "y": 126}},
                        {"name": "ui.type", "arguments": {"text": "Write docs"}},
                        {"name": "ui.click", "arguments": {"x": 434, "y": 162}},
                        {"name": "ui.click", "arguments": {"x": 435, "y": 126}},
                        {"name": "ui.type", "arguments": {"text": "Ship release"}},
                        {"name": "ui.click", "arguments": {"x": 434, "y": 162}},
                        {"name": "ui.click", "arguments": {"x": 465, "y": 202}},
                        {"name": "ui.type", "arguments": {"text": "Ship"}},
                        {"name": "ui.wait", "arguments": {"ms": 250}},
                    ],
                    "verifier": {
                        "sqlite_checks": [
                            {
                                "name": "two_tasks_in_sqlite",
                                "db_path": "tasks.db",
                                "query": "SELECT title FROM tasks ORDER BY rowid ASC",
                                "expected": [["Write docs"], ["Ship release"]],
                            }
                        ],
                        "file_checks": [
                            {"name": "tk_filtered_ship", "path": ".tk_a11y.json", "text_contains": ["Ship release"]},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Added two tasks to tasks.db and filtered the list with search query 'Ship'.",
                },
                {
                    "suffix": "add_task_fs_storage",
                    "goal": "In SafeTodoManager (file storage backend), add the task 'Review PR 42' so it is persisted to tasks.txt on disk.",
                    "override_cmd": _tk_cmd("-m", "todo_app", "--data-dir", ".", "--storage", "fs"),
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 435, "y": 126}},
                        {"name": "ui.type", "arguments": {"text": "Review PR 42"}},
                        {"name": "ui.click", "arguments": {"x": 434, "y": 162}},
                        {"name": "ui.wait", "arguments": {"ms": 250}},
                    ],
                    "verifier": {
                        "file_checks": [
                            {"name": "tasks_txt_saved", "path": "tasks.txt", "text_contains": "Review PR 42"},
                            {"name": "tk_count_1", "path": ".tk_a11y.json", "text_contains": ["Review PR 42", "Tasks: 1"]},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Added 'Review PR 42' using SafeTodoManager file storage and verified tasks.txt on disk.",
                },
            ],
            "debug_task": {
                "suffix": "fix_missing_save_on_add",
                "goal": "Tasks added in SafeTodoManager are not saved to tasks.db. Reproduce, inspect todo_app/controller.py around add_task(), restore self.save(), relaunch, and verify 'Persist me' is saved in tasks.db.",
                "bug_mutations": [
                    {
                        "path": "todo_app/controller.py",
                        "old_str": "    def add_task(self, title: str) -> Task:\n        task = self.model.add(title)\n        self.save()\n        return task",
                        "new_str": "    def add_task(self, title: str) -> Task:\n        task = self.model.add(title)\n        return task",
                        "description": "Controller.add_task() omits self.save(), leaving SQLite storage empty",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"x": 435, "y": 126}},
                    {"name": "ui.type", "arguments": {"text": "Persist me"}},
                    {"name": "ui.click", "arguments": {"x": 434, "y": 162}},
                    {"name": "ui.wait", "arguments": {"ms": 250}},
                ],
                "verifier": {
                    "sqlite_checks": [
                        {
                            "name": "persisted_in_db",
                            "db_path": "tasks.db",
                            "query": "SELECT title FROM tasks",
                            "expected": [["Persist me"]],
                        }
                    ],
                    "require_visual_change": True,
                },
                "final_answer": "Restored self.save() in todo_app/controller.py add_task(), relaunched, and verified 'Persist me' persists in tasks.db.",
            },
        },
        # --- TRAIN DESKTOP REPO 3: GarryLiang/pomodoro-workbench (MIT) ---
        {
            "repo": "GarryLiang/pomodoro-workbench",
            "license": "MIT",
            "split": "train",
            "subdir": ".",
            "cmd": _tk_cmd("file", "main.py"),
            "env": {"PWB_DB": "workbench.db"},
            "width": 1080,
            "height": 720,
            "settle_s": 0.65,
            "drive_tasks": [
                {
                    "suffix": "start_and_skip_to_break",
                    "goal": "In Pomodoro Workbench, start the focus timer ('▶ 开始专注' at [274, 516]), then click '跳过' ([540, 516]) to advance to the short break phase ('短休息') while workbench.db holds default settings.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 274, "y": 516}},
                        {"name": "ui.wait", "arguments": {"ms": 250}},
                        {"name": "ui.click", "arguments": {"x": 540, "y": 516}},
                        {"name": "ui.wait", "arguments": {"ms": 250}},
                    ],
                    "verifier": {
                        "sqlite_checks": [
                            {
                                "name": "settings_initialized",
                                "db_path": "workbench.db",
                                "query": "SELECT value FROM settings WHERE key='short_break_min'",
                                "expected": [["5"]],
                            }
                        ],
                        "file_checks": [
                            {"name": "advanced_to_short_break", "path": ".tk_a11y.json", "text_contains": "短休息"},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Started the Pomodoro focus timer and skipped to Short Break ('短休息') with workbench.db verified.",
                },
                {
                    "suffix": "apply_settings_and_reset",
                    "goal": "In Pomodoro Workbench, start the focus timer ([274, 516]), then click '重置' ([410, 516]) to reset it back to idle state ('就绪').",
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 274, "y": 516}},
                        {"name": "ui.wait", "arguments": {"ms": 250}},
                        {"name": "ui.click", "arguments": {"x": 410, "y": 516}},
                        {"name": "ui.wait", "arguments": {"ms": 250}},
                    ],
                    "verifier": {
                        "sqlite_checks": [
                            {
                                "name": "settings_table_present",
                                "db_path": "workbench.db",
                                "query": "SELECT value FROM settings WHERE key='focus_min'",
                                "expected": [["25"]],
                            }
                        ],
                        "file_checks": [
                            {"name": "reset_to_ready", "path": ".tk_a11y.json", "text_contains": ["就绪", "开始专注"]},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Started and reset the Pomodoro timer cleanly back to the '就绪' idle state with workbench.db initialized.",
                },
            ],
            "debug_task": {
                "suffix": "fix_focus_phase_duration",
                "goal": "Starting a Focus session in Pomodoro Workbench runs for 5 minutes (04:xx) instead of 25 minutes (24:xx). Reproduce by clicking '▶ 开始专注', inspect app/pomodoro.py around duration_for(), fix the PHASE_FOCUS return value back to self.focus_seconds, relaunch, and verify the countdown shows '24:'.",
                "bug_mutations": [
                    {
                        "path": "app/pomodoro.py",
                        "old_str": "        if phase == PHASE_FOCUS:\n            return self.focus_seconds",
                        "new_str": "        if phase == PHASE_FOCUS:\n            return self.short_seconds",
                        "description": "duration_for(PHASE_FOCUS) returns short_seconds (5 min) instead of focus_seconds (25 min)",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"x": 274, "y": 516}},
                    {"name": "ui.wait", "arguments": {"ms": 250}},
                ],
                "verifier": {
                    "file_checks": [
                        {"name": "timer_shows_24_min", "path": ".tk_a11y.json", "text_contains": "24:"},
                    ],
                    "require_visual_change": True,
                },
                "final_answer": "Fixed duration_for(PHASE_FOCUS) in app/pomodoro.py to return self.focus_seconds, relaunched, and verified the focus timer starts at 24:xx.",
            },
        },
        # --- TRAIN DESKTOP REPO 4: sachinl0har/Basic-Calculator-Tkinter-GUI (MIT) ---
        {
            "repo": "sachinl0har/Basic-Calculator-Tkinter-GUI",
            "license": "MIT",
            "split": "train",
            "subdir": ".",
            "cmd": _tk_cmd("file", "calc.py"),
            "width": 800,
            "height": 600,
            "drive_tasks": [
                {
                    "suffix": "multiply_7_times_5",
                    "goal": "In Basic Calculator, click buttons '7' ([51, 287]), 'x' ([231, 193]), and '5' ([147, 193]) so the calculator expression Entry displays '7*5'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 51, "y": 287}},
                        {"name": "ui.click", "arguments": {"x": 231, "y": 193}},
                        {"name": "ui.click", "arguments": {"x": 147, "y": 193}},
                        {"name": "ui.wait", "arguments": {"ms": 200}},
                    ],
                    "verifier": {
                        "file_checks": [
                            {"name": "entry_7_mul_5", "path": ".tk_a11y.json", "text_contains": "\"value\": \"7*5\""},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Clicked buttons '7', 'x', and '5' in Basic Calculator and verified the Entry displays '7*5'.",
                },
                {
                    "suffix": "build_expr_and_clear",
                    "goal": "In Basic Calculator, click '8' ([147, 287]), '+' ([231, 381]), '4' ([51, 193]), verify expression builds, then click 'C' ([96, 429]) to clear the Entry back to empty.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 147, "y": 287}},
                        {"name": "ui.click", "arguments": {"x": 231, "y": 381}},
                        {"name": "ui.click", "arguments": {"x": 51, "y": 193}},
                        {"name": "ui.click", "arguments": {"x": 96, "y": 429}},
                        {"name": "ui.wait", "arguments": {"ms": 200}},
                    ],
                    "verifier": {
                        "file_checks": [
                            {"name": "entry_cleared", "path": ".tk_a11y.json", "text_contains": "\"value\": \"\""},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Entered '8+4' using the calculator buttons and cleared the Entry with 'C'.",
                },
            ],
            "debug_task": {
                "suffix": "fix_mul_button_operator",
                "goal": "Clicking the 'x' multiply button in Basic Calculator inserts '+' instead of '*'. Reproduce by clicking '7', 'x', '5', inspect calc.py, fix btnmul's command to insert '*', relaunch, and verify the Entry displays '7*5'.",
                "bug_mutations": [
                    {
                        "path": "calc.py",
                        "old_str": "btnmul = Button(rightFrame,text=\"x\", fg='black', bg='#696969',width=6,height=4, command=lambda:addToText(\"*\"))",
                        "new_str": "btnmul = Button(rightFrame,text=\"x\", fg='black', bg='#696969',width=6,height=4, command=lambda:addToText(\"+\"))",
                        "description": "Multiply button 'x' dispatches '+' instead of '*'",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"x": 51, "y": 287}},
                    {"name": "ui.click", "arguments": {"x": 231, "y": 193}},
                    {"name": "ui.click", "arguments": {"x": 147, "y": 193}},
                    {"name": "ui.wait", "arguments": {"ms": 200}},
                ],
                "verifier": {
                    "file_checks": [
                        {"name": "entry_7_mul_5", "path": ".tk_a11y.json", "text_contains": "\"value\": \"7*5\""},
                    ],
                    "require_visual_change": True,
                },
                "final_answer": "Fixed btnmul in calc.py to pass '*' to addToText(), relaunched, and verified clicking 7, x, 5 produces '7*5'.",
            },
        },
        # --- TRAIN DESKTOP REPO 5: Ayan-Kumar-Saha/tkinter-Notepad (MIT) ---
        {
            "repo": "Ayan-Kumar-Saha/tkinter-Notepad",
            "license": "MIT",
            "split": "train",
            "subdir": ".",
            "cmd": _tk_cmd("file", "notepad.py"),
            "include_binary_b64": ("notepad.gif",),
            "width": 800,
            "height": 600,
            "drive_tasks": [
                {
                    "suffix": "type_multiline_note",
                    "goal": "In Tkinter Notepad, click the text editor canvas ([350, 285]), type 'Line 1: Release Notes', press Return, and type 'Line 2: All tests green'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 350, "y": 285}},
                        {"name": "ui.type", "arguments": {"text": "Line 1: Release Notes"}},
                        {"name": "ui.key", "arguments": {"key": "Return"}},
                        {"name": "ui.type", "arguments": {"text": "Line 2: All tests green"}},
                        {"name": "ui.wait", "arguments": {"ms": 200}},
                    ],
                    "verifier": {
                        "file_checks": [
                            {"name": "note_multiline", "path": ".tk_a11y.json", "text_contains": ["Line 1: Release Notes", "Line 2: All tests green"]},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Entered both lines into Tkinter Notepad and verified the editor Text widget content.",
                },
                {
                    "suffix": "type_and_undo",
                    "goal": "In Tkinter Notepad, click the editor ([350, 285]), type 'Keep', press Left then Right to mark an undo boundary, type 'Drop', and press ctrl+z so only 'Keep' remains in the Text widget.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 350, "y": 285}},
                        {"name": "ui.type", "arguments": {"text": "Keep"}},
                        {"name": "ui.key", "arguments": {"key": "Left"}},
                        {"name": "ui.key", "arguments": {"key": "Right"}},
                        {"name": "ui.type", "arguments": {"text": "Drop"}},
                        {"name": "ui.key", "arguments": {"key": "ctrl+z"}},
                        {"name": "ui.wait", "arguments": {"ms": 200}},
                    ],
                    "verifier": {
                        "file_checks": [
                            {"name": "undo_kept_only_keep", "path": ".tk_a11y.json", "text_contains": "\"value\": \"Keep\""},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Typed 'Keep', inserted an undo separator, typed 'Drop', and verified Ctrl+Z undid only 'Drop' leaving exact text 'Keep'.",
                },
            ],
            "debug_task": {
                "suffix": "fix_undo_disabled",
                "goal": "Ctrl+Z undo does not work in Tkinter Notepad. Reproduce by typing 'Keep', marking an undo boundary (Left, Right), typing 'Drop', and pressing ctrl+z, then inspect notepad.py, re-enable undo=True on self.text_area, relaunch, and verify Ctrl+Z leaves exact text 'Keep'.",
                "bug_mutations": [
                    {
                        "path": "notepad.py",
                        "old_str": "        self.text_area = Text(self.root, font = \"Lucida 13\", undo = True)",
                        "new_str": "        self.text_area = Text(self.root, font = \"Lucida 13\", undo = False)",
                        "description": "Text widget constructed with undo=False disables Ctrl+Z undo",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"x": 350, "y": 285}},
                    {"name": "ui.type", "arguments": {"text": "Keep"}},
                    {"name": "ui.key", "arguments": {"key": "Left"}},
                    {"name": "ui.key", "arguments": {"key": "Right"}},
                    {"name": "ui.type", "arguments": {"text": "Drop"}},
                    {"name": "ui.key", "arguments": {"key": "ctrl+z"}},
                    {"name": "ui.wait", "arguments": {"ms": 200}},
                ],
                "probe_actions": [
                    {"name": "ui.click", "arguments": {"x": 350, "y": 285}},
                    {"name": "ui.type", "arguments": {"text": "Test"}},
                    {"name": "ui.key", "arguments": {"key": "ctrl+z"}},
                ],
                "verifier": {
                    "file_checks": [
                        {"name": "undo_works", "path": ".tk_a11y.json", "text_contains": "\"value\": \"Keep\""},
                    ],
                    "require_visual_change": True,
                },
                "final_answer": "Changed undo=False back to undo=True on self.text_area in notepad.py, relaunched, and verified Ctrl+Z undoes 'Drop' leaving exact text 'Keep'.",
            },
        },
        # --- TRAIN DESKTOP REPO 6: AtsushiSakai/PyJSONViewer (MIT) ---
        {
            "repo": "AtsushiSakai/PyJSONViewer",
            "license": "MIT",
            "split": "train",
            "subdir": ".",
            "cmd": _tk_cmd("-m", "pyjsonviewer", "-f", "sample_data.json"),
            "include_binary_b64": ("pyjsonviewer/icon.png",),
            "extra_files": {
                "sample_data.json": json.dumps(
                    {
                        "service": "telemetry-api",
                        "version": 42,
                        "endpoints": {"health": "/healthz", "metrics": "/metrics"},
                        "features": ["cdp", "xvfb", "sqlite"],
                    },
                    indent=2,
                )
            },
            "width": 800,
            "height": 600,
            "drive_tasks": [
                {
                    "suffix": "expand_and_search_metrics",
                    "goal": "In PyJSONViewer with sample_data.json loaded, press ctrl+e to expand all JSON tree nodes, click the Search box ([269, 522]), and type 'metrics' to highlight/search the endpoint.",
                    "actions": [
                        {"name": "ui.key", "arguments": {"key": "ctrl+e"}},
                        {"name": "ui.click", "arguments": {"x": 269, "y": 522}},
                        {"name": "ui.type", "arguments": {"text": "metrics"}},
                        {"name": "ui.wait", "arguments": {"ms": 250}},
                    ],
                    "verifier": {
                        "file_checks": [
                            {"name": "tree_loaded_and_searched", "path": ".tk_a11y.json", "text_contains": ["telemetry-api", "metrics"]},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Expanded all nodes in PyJSONViewer and searched for 'metrics' in sample_data.json.",
                },
                {
                    "suffix": "expand_and_search_sqlite",
                    "goal": "In PyJSONViewer, expand all nodes (ctrl+e), focus the Search input ([269, 522]), and search for 'sqlite'.",
                    "actions": [
                        {"name": "ui.key", "arguments": {"key": "ctrl+e"}},
                        {"name": "ui.click", "arguments": {"x": 269, "y": 522}},
                        {"name": "ui.type", "arguments": {"text": "sqlite"}},
                        {"name": "ui.wait", "arguments": {"ms": 250}},
                    ],
                    "verifier": {
                        "file_checks": [
                            {"name": "tree_has_sqlite", "path": ".tk_a11y.json", "text_contains": ["sqlite", "endpoints"]},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Expanded sample_data.json in PyJSONViewer and searched for 'sqlite'.",
                },
            ],
            "debug_task": {
                "suffix": "fix_tree_json_load",
                "goal": "PyJSONViewer opens with an empty Treeview instead of loading sample_data.json. Inspect pyjsonviewer/pyjsonviewer.py around JSONTreeFrame.__init__, fix the broken json_path guard, relaunch, and verify 'telemetry-api' loads in the tree.",
                "bug_mutations": [
                    {
                        "path": "pyjsonviewer/pyjsonviewer.py",
                        "old_str": "        if json_path:\n            self.set_table_data_from_json_path(json_path)",
                        "new_str": "        if False and json_path:\n            self.set_table_data_from_json_path(json_path)",
                        "description": "Disabled json_path loading in JSONTreeFrame.__init__ leaves Treeview empty",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.key", "arguments": {"key": "ctrl+e"}},
                    {"name": "ui.wait", "arguments": {"ms": 250}},
                ],
                "verifier": {
                    "file_checks": [
                        {"name": "json_loaded_in_tree", "path": ".tk_a11y.json", "text_contains": ["telemetry-api", "metrics"]},
                    ],
                },
                "final_answer": "Restored the json_path loading branch in pyjsonviewer/pyjsonviewer.py, relaunched, and verified sample_data.json populates the Treeview.",
            },
        },
        # --- TRAIN DESKTOP REPO 7: Aashishkumar123/Python-GUI-Project (MIT, Billing System) ---
        {
            "repo": "Aashishkumar123/Python-GUI-Project",
            "license": "MIT",
            "split": "train",
            "subdir": "Billing System",
            "cmd": _tk_cmd("file", "billing_system.py"),
            "width": 1360,
            "height": 720,
            "drive_tasks": [
                {
                    "suffix": "compute_medical_total",
                    "goal": "In Billing Software, set Mask quantity ([241, 294]) to 4 and Hand Gloves quantity ([241, 353]) to 2, then click 'Total' ([858, 626]) so Medical Price computes 'Rs. 44.0' and Medical Tax computes 'Rs. 2.2'.",
                    "actions": [
                        {"name": "ui.double_click", "arguments": {"x": 241, "y": 294}},
                        {"name": "ui.type", "arguments": {"text": "4"}},
                        {"name": "ui.double_click", "arguments": {"x": 241, "y": 353}},
                        {"name": "ui.type", "arguments": {"text": "2"}},
                        {"name": "ui.click", "arguments": {"x": 858, "y": 626}},
                        {"name": "ui.wait", "arguments": {"ms": 250}},
                    ],
                    "verifier": {
                        "file_checks": [
                            {"name": "medical_total_44", "path": ".tk_a11y.json", "text_contains": ["Rs. 44.0", "Rs. 2.2"]},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Entered 4 Masks and 2 Hand Gloves and clicked Total, verifying Medical Price 'Rs. 44.0' and Medical Tax 'Rs. 2.2'.",
                },
                {
                    "suffix": "compute_grocery_total",
                    "goal": "In Billing Software, set Rice quantity ([529, 235]) to 3 and Food Oil quantity ([529, 294]) to 2, then click 'Total' ([858, 626]) so Grocery Price computes 'Rs. 50.0'.",
                    "actions": [
                        {"name": "ui.double_click", "arguments": {"x": 529, "y": 235}},
                        {"name": "ui.type", "arguments": {"text": "3"}},
                        {"name": "ui.double_click", "arguments": {"x": 529, "y": 294}},
                        {"name": "ui.type", "arguments": {"text": "2"}},
                        {"name": "ui.click", "arguments": {"x": 858, "y": 626}},
                        {"name": "ui.wait", "arguments": {"ms": 250}},
                    ],
                    "verifier": {
                        "file_checks": [
                            {"name": "grocery_total_50", "path": ".tk_a11y.json", "text_contains": "Rs. 50.0"},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Entered 3 Rice and 2 Food Oil and clicked Total, verifying Grocery Price 'Rs. 50.0'.",
                },
                {
                    "suffix": "compute_drinks_total",
                    "goal": "In Billing Software, set Sprite quantity ([918, 235]) to 3 and Mineral Water quantity ([918, 294]) to 4, then click 'Total' ([858, 626]) so Cold Drinks Price computes 'Rs. 70.0'.",
                    "actions": [
                        {"name": "ui.double_click", "arguments": {"x": 918, "y": 235}},
                        {"name": "ui.type", "arguments": {"text": "3"}},
                        {"name": "ui.double_click", "arguments": {"x": 918, "y": 294}},
                        {"name": "ui.type", "arguments": {"text": "4"}},
                        {"name": "ui.click", "arguments": {"x": 858, "y": 626}},
                        {"name": "ui.wait", "arguments": {"ms": 250}},
                    ],
                    "verifier": {
                        "file_checks": [
                            {"name": "drinks_total_70", "path": ".tk_a11y.json", "text_contains": "Rs. 70.0"},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Entered 3 Sprite and 4 Mineral Water and clicked Total, verifying Cold Drinks Price 'Rs. 70.0'.",
                },
            ],
            "debug_task": {
                "suffix": "fix_medical_tax_rate",
                "goal": "Medical Tax in Billing Software is calculated at 50% instead of 5%. Reproduce with 4 Masks + 2 Hand Gloves, inspect billing_system.py around total(), fix the 0.05 tax multiplier, relaunch, and verify Medical Price 'Rs. 44.0' and Medical Tax 'Rs. 2.2'.",
                "bug_mutations": [
                    {
                        "path": "billing_system.py",
                        "old_str": "        self.c_tax = round((self.total_medical_price*0.05), 2)",
                        "new_str": "        self.c_tax = round((self.total_medical_price*0.50), 2)",
                        "description": "Medical tax rate uses 0.50 instead of 0.05",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.double_click", "arguments": {"x": 241, "y": 294}},
                    {"name": "ui.type", "arguments": {"text": "4"}},
                    {"name": "ui.double_click", "arguments": {"x": 241, "y": 353}},
                    {"name": "ui.type", "arguments": {"text": "2"}},
                    {"name": "ui.click", "arguments": {"x": 858, "y": 626}},
                    {"name": "ui.wait", "arguments": {"ms": 250}},
                ],
                "probe_actions": [
                    {"name": "ui.double_click", "arguments": {"x": 241, "y": 294}},
                    {"name": "ui.type", "arguments": {"text": "4"}},
                    {"name": "ui.click", "arguments": {"x": 858, "y": 626}},
                ],
                "verifier": {
                    "file_checks": [
                        {"name": "medical_tax_fixed", "path": ".tk_a11y.json", "text_contains": ["Rs. 44.0", "Rs. 2.2"]},
                    ],
                    "require_visual_change": True,
                },
                "final_answer": "Fixed the medical tax multiplier in billing_system.py from 0.50 to 0.05, relaunched, and verified Medical Tax displays 'Rs. 2.2'.",
            },
        },
        # --- TRAIN DESKTOP REPO 8: tonderaikawere/python-learning (MIT) ---
        {
            "repo": "tonderaikawere/python-learning",
            "license": "MIT",
            "split": "train",
            "subdir": ".",
            "cmd": _tk_cmd("file", "app.py"),
            "width": 1024,
            "height": 680,
            "drive_tasks": [
                {
                    "suffix": "open_practice_and_edit",
                    "goal": "In Python Tutor, click 'Practice (run code)' ([156, 257]) to open the interactive code runner, click the code editor ([260, 389]), and append a comment '# wave42'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 156, "y": 257}},
                        {"name": "ui.wait", "arguments": {"ms": 200}},
                        {"name": "ui.click", "arguments": {"x": 260, "y": 389}},
                        {"name": "ui.key", "arguments": {"key": "Return"}},
                        {"name": "ui.type", "arguments": {"text": "# wave42"}},
                        {"name": "ui.wait", "arguments": {"ms": 200}},
                    ],
                    "verifier": {
                        "file_checks": [
                            {"name": "practice_edited", "path": ".tk_a11y.json", "text_contains": ["Practice:", "# wave42"]},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Opened the Practice tab in Python Tutor and appended '# wave42' in the code editor.",
                },
                {
                    "suffix": "open_builtins_tab",
                    "goal": "In Python Tutor, click 'Built-ins (explore functions)' ([428, 205]) to open the Built-ins explorer tab.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 428, "y": 205}},
                        {"name": "ui.wait", "arguments": {"ms": 250}},
                    ],
                    "verifier": {
                        "file_checks": [
                            {"name": "builtins_visible", "path": ".tk_a11y.json", "text_contains": ["abs", "all", "any"]},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Opened the Built-ins explorer tab in Python Tutor and verified built-in functions list loaded.",
                },
            ],
            "debug_task": {
                "suffix": "fix_practice_starter_code",
                "goal": "In Python Tutor's Practice tab, the starter code snippet is corrupted ('BROKEN_INIT') instead of 'Practice: ready'. Reproduce by opening Practice ([156, 257]), inspect app.py around _practice_set_code, restore the starter snippet, relaunch, open Practice, and verify 'Practice: ready' appears.",
                "bug_mutations": [
                    {
                        "path": "app.py",
                        "old_str": "        self._practice_set_code(\"print('Practice: ready')\\n\")",
                        "new_str": "        self._practice_set_code(\"print('BROKEN_INIT')\\n\")",
                        "description": "Corrupted default starter snippet in Practice tab",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"x": 156, "y": 257}},
                    {"name": "ui.wait", "arguments": {"ms": 250}},
                ],
                "verifier": {
                    "file_checks": [
                        {"name": "practice_ready_restored", "path": ".tk_a11y.json", "text_contains": "Practice: ready"},
                    ],
                    "require_visual_change": True,
                },
                "final_answer": "Restored the Practice tab starter code in app.py, relaunched, opened Practice, and verified \"print('Practice: ready')\" displays.",
            },
        },
        # ==================== HELD-OUT EVAL DESKTOP REPOS (3 STRICTLY DISJOINT REPOS) ====================
        # --- EVAL DESKTOP REPO 9: shreyamalogi/miles-to-km-converter (MIT) ---
        {
            "repo": "shreyamalogi/miles-to-km-converter",
            "license": "MIT",
            "split": "eval",
            "subdir": ".",
            "cmd": _tk_cmd("file", "main.py"),
            "width": 800,
            "height": 600,
            "drive_tasks": [
                {
                    "suffix": "convert_10_miles",
                    "goal": "In Miles to Kilometer Converter, click the Miles input ([148, 33]), type '10', and click 'Calculate' ([148, 87]) so the result label displays '16.09'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 148, "y": 33}},
                        {"name": "ui.type", "arguments": {"text": "10"}},
                        {"name": "ui.click", "arguments": {"x": 148, "y": 87}},
                        {"name": "ui.wait", "arguments": {"ms": 200}},
                    ],
                    "verifier": {
                        "file_checks": [
                            {"name": "km_16_09", "path": ".tk_a11y.json", "text_contains": "\"text\": \"16.09\""},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Converted 10 miles and verified the result label displays '16.09' km.",
                },
                {
                    "suffix": "convert_25_miles",
                    "goal": "In Miles to Kilometer Converter, enter '25' in the Miles input ([148, 33]) and click 'Calculate' ([148, 87]) so the result label displays '40.225'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 148, "y": 33}},
                        {"name": "ui.type", "arguments": {"text": "25"}},
                        {"name": "ui.click", "arguments": {"x": 148, "y": 87}},
                        {"name": "ui.wait", "arguments": {"ms": 200}},
                    ],
                    "verifier": {
                        "file_checks": [
                            {"name": "km_40_225", "path": ".tk_a11y.json", "text_contains": "\"text\": \"40.225\""},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Converted 25 miles and verified the result label displays '40.225' km.",
                },
            ],
            "debug_task": {
                "suffix": "fix_miles_formula",
                "goal": "Miles to Kilometer Converter divides instead of multiplying by 1.609. Reproduce with 10 miles, inspect main.py, fix the conversion formula, relaunch, and verify 10 miles converts to '16.09' km.",
                "bug_mutations": [
                    {
                        "path": "main.py",
                        "old_str": "    km    = miles * 1.609",
                        "new_str": "    km    = miles / 1.609",
                        "description": "miles_to_km() divides by 1.609 instead of multiplying",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"x": 148, "y": 33}},
                    {"name": "ui.type", "arguments": {"text": "10"}},
                    {"name": "ui.click", "arguments": {"x": 148, "y": 87}},
                    {"name": "ui.wait", "arguments": {"ms": 200}},
                ],
                "verifier": {
                    "file_checks": [
                        {"name": "km_16_09", "path": ".tk_a11y.json", "text_contains": "\"text\": \"16.09\""},
                    ],
                    "require_visual_change": True,
                },
                "final_answer": "Fixed main.py miles_to_km() to multiply by 1.609, relaunched, and verified 10 miles displays '16.09'.",
            },
        },
        # --- EVAL DESKTOP REPO 10: Parikshit-007/BMI-Calculator-Tkinter-based (Apache-2.0) ---
        {
            "repo": "Parikshit-007/BMI-Calculator-Tkinter-based",
            "license": "Apache-2.0",
            "split": "eval",
            "subdir": ".",
            "cmd": _tk_cmd("file", "main.py"),
            "width": 800,
            "height": 600,
            "drive_tasks": [
                {
                    "suffix": "bmi_80_2_0",
                    "goal": "In BMI Calculator, enter KG '80' ([175, 13]) and HEIGHT '2.0' ([175, 39]), then click 'Calculate' ([46, 69]) so the result label displays 'BMI:20.0'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 175, "y": 13}},
                        {"name": "ui.type", "arguments": {"text": "80"}},
                        {"name": "ui.click", "arguments": {"x": 175, "y": 39}},
                        {"name": "ui.type", "arguments": {"text": "2.0"}},
                        {"name": "ui.click", "arguments": {"x": 46, "y": 69}},
                        {"name": "ui.wait", "arguments": {"ms": 200}},
                    ],
                    "verifier": {
                        "file_checks": [
                            {"name": "bmi_20", "path": ".tk_a11y.json", "text_contains": "BMI:20.0"},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Entered 80 kg and 2.0 m in BMI Calculator and verified the result displays 'BMI:20.0'.",
                },
                {
                    "suffix": "bmi_72_1_8",
                    "goal": "In BMI Calculator, enter KG '72' ([175, 13]) and HEIGHT '1.8' ([175, 39]), then click 'Calculate' ([46, 69]) so the result label displays 'BMI:22.22'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 175, "y": 13}},
                        {"name": "ui.type", "arguments": {"text": "72"}},
                        {"name": "ui.click", "arguments": {"x": 175, "y": 39}},
                        {"name": "ui.type", "arguments": {"text": "1.8"}},
                        {"name": "ui.click", "arguments": {"x": 46, "y": 69}},
                        {"name": "ui.wait", "arguments": {"ms": 200}},
                    ],
                    "verifier": {
                        "file_checks": [
                            {"name": "bmi_22_22", "path": ".tk_a11y.json", "text_contains": "BMI:22.22"},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Entered 72 kg and 1.8 m and verified the result displays 'BMI:22.22...'.",
                },
            ],
            "debug_task": {
                "suffix": "fix_bmi_squared_height",
                "goal": "BMI Calculator divides weight by height*2 instead of height*height. Reproduce with 72 kg and 1.8 m, inspect main.py, fix calculate_bmi(), relaunch, and verify 'BMI:22.22'.",
                "bug_mutations": [
                    {
                        "path": "main.py",
                        "old_str": "    bmi = kg / (heigh*heigh)",
                        "new_str": "    bmi = kg / (heigh*2)",
                        "description": "BMI denominator uses heigh*2 instead of heigh*heigh",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"x": 175, "y": 13}},
                    {"name": "ui.type", "arguments": {"text": "72"}},
                    {"name": "ui.click", "arguments": {"x": 175, "y": 39}},
                    {"name": "ui.type", "arguments": {"text": "1.8"}},
                    {"name": "ui.click", "arguments": {"x": 46, "y": 69}},
                    {"name": "ui.wait", "arguments": {"ms": 200}},
                ],
                "verifier": {
                    "file_checks": [
                        {"name": "bmi_22_22", "path": ".tk_a11y.json", "text_contains": "BMI:22.22"},
                    ],
                    "require_visual_change": True,
                },
                "final_answer": "Fixed calculate_bmi() in main.py to divide by heigh*heigh, relaunched, and verified 'BMI:22.22...'.",
            },
        },
        # --- EVAL DESKTOP REPO 11: SagarBiswas-MultiHAT/PyTextEditor (MIT) ---
        {
            "repo": "SagarBiswas-MultiHAT/PyTextEditor",
            "license": "MIT",
            "split": "eval",
            "subdir": ".",
            "cmd": _tk_cmd("-m", "tkeditor"),
            "width": 900,
            "height": 660,
            "drive_tasks": [
                {
                    "suffix": "type_two_lines_cursor_status",
                    "goal": "In PyTextEditor (TkEditor), click the main editor ([450, 351]), type 'Alpha', press Return, and type 'Beta' so the status bar reports 'Ln 2, Col 5'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 450, "y": 351}},
                        {"name": "ui.type", "arguments": {"text": "Alpha"}},
                        {"name": "ui.key", "arguments": {"key": "Return"}},
                        {"name": "ui.type", "arguments": {"text": "Beta"}},
                        {"name": "ui.wait", "arguments": {"ms": 200}},
                    ],
                    "verifier": {
                        "file_checks": [
                            {"name": "editor_lines_and_pos", "path": ".tk_a11y.json", "text_contains": ["Alpha", "Beta", "Ln 2, Col 5"]},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Typed two lines ('Alpha' and 'Beta') in TkEditor and verified status bar reports 'Ln 2, Col 5'.",
                },
                {
                    "suffix": "select_all_and_replace_editor",
                    "goal": "In PyTextEditor (TkEditor), click the editor ([450, 351]), type 'OldDraft', select all with ctrl+a, press BackSpace, and type 'Fixed' so only 'Fixed' remains and the status bar reports 'Ln 1, Col 6'.",
                    "actions": [
                        {"name": "ui.click", "arguments": {"x": 450, "y": 351}},
                        {"name": "ui.type", "arguments": {"text": "OldDraft"}},
                        {"name": "ui.key", "arguments": {"key": "ctrl+a"}},
                        {"name": "ui.key", "arguments": {"key": "BackSpace"}},
                        {"name": "ui.type", "arguments": {"text": "Fixed"}},
                        {"name": "ui.wait", "arguments": {"ms": 200}},
                    ],
                    "verifier": {
                        "file_checks": [
                            {"name": "editor_replaced_fixed", "path": ".tk_a11y.json", "text_contains": ["\"value\": \"Fixed\"", "Ln 1, Col 6"]},
                        ],
                        "require_visual_change": True,
                    },
                    "final_answer": "Selected all text with Ctrl+A, cleared it, and typed 'Fixed', verifying exact text 'Fixed' and cursor 'Ln 1, Col 6'.",
                },
            ],
            "debug_task": {
                "suffix": "fix_col_one_based_index",
                "goal": "PyTextEditor's status bar displays a 0-based column index instead of 1-based ('Ln 2, Col 4' instead of 'Ln 2, Col 5'). Reproduce by typing 'Alpha\\nBeta', inspect tkeditor/app.py around _update_cursor_position(), fix the + 1 offset, relaunch, and verify 'Ln 2, Col 5'.",
                "bug_mutations": [
                    {
                        "path": "tkeditor/app.py",
                        "old_str": "        self.pos_label.config(text=f\"Ln {line}, Col {int(col) + 1}\")",
                        "new_str": "        self.pos_label.config(text=f\"Ln {line}, Col {int(col)}\")",
                        "description": "Off-by-one column index in _update_cursor_position() omits + 1",
                    }
                ],
                "drive_actions": [
                    {"name": "ui.click", "arguments": {"x": 450, "y": 351}},
                    {"name": "ui.type", "arguments": {"text": "Alpha"}},
                    {"name": "ui.key", "arguments": {"key": "Return"}},
                    {"name": "ui.type", "arguments": {"text": "Beta"}},
                    {"name": "ui.wait", "arguments": {"ms": 200}},
                ],
                "verifier": {
                    "file_checks": [
                        {"name": "editor_col_5", "path": ".tk_a11y.json", "text_contains": ["Alpha", "Beta", "Ln 2, Col 5"]},
                    ],
                    "require_visual_change": True,
                },
                "final_answer": "Restored the + 1 column offset in tkeditor/app.py _update_cursor_position(), relaunched, and verified status bar reports 'Ln 2, Col 5'.",
            },
        },
    ]


# ---------------------------------------------------------------------------
# SFT Hygiene & TmlV0Renderer 65K Multimodal Dry-Run
# ---------------------------------------------------------------------------


def audit_sft_hygiene(rows: list[dict[str, Any]]) -> dict[str, Any]:
    synthetic_thinking = 0
    bad_format: list[dict[str, Any]] = []
    missing_images: list[str] = []
    total_images = 0

    for row in rows:
        rid = str(row.get("id"))
        msgs = row.get("messages") or []
        if len(msgs) < 4 or msgs[-1].get("role") != "assistant":
            bad_format.append({"id": rid, "reason": "invalid_message_sequence"})
            continue
        for m in msgs:
            c = m.get("content")
            if m.get("role") == "assistant":
                if isinstance(c, list):
                    for blk in c:
                        if isinstance(blk, dict) and blk.get("type") == "thinking":
                            synthetic_thinking += 1
                elif isinstance(c, str) and ("<thinking>" in c.lower() or "<think>" in c.lower()):
                    synthetic_thinking += 1
            if isinstance(c, list):
                for blk in c:
                    if isinstance(blk, dict) and blk.get("type") == "image_path":
                        total_images += 1
                        p = Path(str(blk.get("path") or ""))
                        abs_p = p if p.is_absolute() else (REPO_ROOT / p)
                        if not abs_p.is_file() or abs_p.stat().st_size == 0:
                            missing_images.append(f"{rid}:{blk.get('path')}")
        # Final assistant turn must NOT contain <tool_call>
        last_txt = str(msgs[-1].get("content") or "")
        if "<tool_call>" in last_txt:
            bad_format.append({"id": rid, "reason": "final_turn_has_tool_call"})

    return {
        "passed": (synthetic_thinking == 0 and not bad_format and not missing_images),
        "synthetic_thinking_rows": synthetic_thinking,
        "bad_format_rows": bad_format,
        "total_image_refs": total_images,
        "missing_images": missing_images,
    }


def run_tml_v0_multimodal_dry_run(
    train_path: Path,
    eval_path: Path,
    *,
    max_ctx: int = MAX_CTX_TOKENS,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run local TmlV0Renderer 65K multimodal dry-run via `hydrate_multimodal_messages` (zero API calls)."""
    venv_py = REPO_ROOT / ".venv-tinker" / "bin" / "python"
    py_exe = str(venv_py) if venv_py.is_file() else sys.executable
    code = r"""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path("training").resolve()))
from tinker_cookbook import model_info
from tinker_cookbook.renderers import TrainOnWhat, get_renderer
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_js.multimodal_stage17 import hydrate_multimodal_messages

repo_root = pathlib.Path(".").resolve()
train_p = pathlib.Path(sys.argv[1])
eval_p = pathlib.Path(sys.argv[2])
max_ctx = int(sys.argv[3])
model = sys.argv[4]

tokenizer = get_tokenizer(model)
rname = model_info.get_recommended_renderer_name(model)
renderer = get_renderer(rname, tokenizer)
train_on_what = TrainOnWhat.CUSTOMIZED

out = {"model": model, "renderer": rname, "max_ctx": max_ctx, "splits": {}}
all_ok = True
overall_max = 0
total_images_hydrated = 0

for label, p in (("train", train_p), ("eval", eval_p)):
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lengths = []
    failed = []
    split_images = 0
    for r in rows:
        rid = str(r.get("id"))
        try:
            msgs = hydrate_multimodal_messages(r["messages"], repo_root=repo_root, training=True)
            n_imgs = sum(
                1 for m in msgs if isinstance(m.get("content"), list)
                for blk in m["content"] if isinstance(blk, dict) and blk.get("type") == "image"
            )
            if n_imgs < 2:
                raise ValueError(f"expected >=2 hydrated images, got {n_imgs}")
            split_images += n_imgs
            rendered = renderer.build_supervised_examples(msgs, train_on_what=train_on_what, effort=0.5)
            if not rendered:
                raise ValueError("empty rendered examples")
            row_max = 0
            for mi, weights in rendered:
                n_tok = int(mi.length)
                row_max = max(row_max, n_tok)
                if n_tok > max_ctx:
                    raise ValueError(f"token length {n_tok} > {max_ctx}")
                if float((weights > 0).sum().item()) <= 0:
                    raise ValueError("zero trainable tokens")
                _ = datum_from_model_input_weights(mi, weights, max_length=None)
            lengths.append(row_max)
            overall_max = max(overall_max, row_max)
        except Exception as exc:
            failed.append({"id": rid, "error": f"{type(exc).__name__}: {exc}"})
    if failed or not rows:
        all_ok = False
    ls = sorted(lengths)
    total_images_hydrated += split_images
    out["splits"][label] = {
        "rows": len(rows),
        "ok": len(lengths),
        "failed": len(failed),
        "images_hydrated": split_images,
        "min_tokens": ls[0] if ls else 0,
        "median_tokens": ls[len(ls) // 2] if ls else 0,
        "p95_tokens": ls[int(0.95 * (len(ls) - 1))] if ls else 0,
        "max_tokens": ls[-1] if ls else 0,
        "sample_failures": failed[:5],
    }

out["overall_max_tokens"] = overall_max
out["total_images_hydrated"] = total_images_hydrated
out["passed"] = all_ok
print(json.dumps(out))
"""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    res = subprocess.run(
        [py_exe, "-c", code, str(train_path), str(eval_path), str(max_ctx), model],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if res.returncode != 0:
        raise RuntimeError(f"TmlV0Renderer 65K multimodal dry-run failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}")
    return json.loads(res.stdout.strip().splitlines()[-1])


def _count_live_ui_procs() -> dict[str, int]:
    """Count live BrowserUiLoopEnv (`browser_ui_ws_`) Chrome processes and Xvfb processes owned by current user."""
    uid = os.getuid()
    counts = {"google_chrome": 0, "xvfb": 0}
    try:
        out = subprocess.check_output(["ps", "-u", str(uid), "-o", "comm=,args="], text=True, timeout=5)
        for line in out.splitlines():
            s = line.strip()
            if not s:
                continue
            low = s.lower()
            if "xvfb" in low and not low.startswith("grep"):
                counts["xvfb"] += 1
            elif ("chrome" in low) and ("browser_ui_ws_" in low):
                counts["google_chrome"] += 1
    except Exception:
        pass
    return counts


def cleanup_invocation_tmp(tmp_dir: Path) -> bool:
    """Remove ONLY this invocation's isolated temporary directory (never touches concurrent runs)."""
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=False)
    return not tmp_dir.exists()


def _rewrite_str_prefix_recursive(obj: Any, old_prefix: str, new_prefix: str) -> Any:
    if isinstance(obj, str):
        return obj.replace(old_prefix, new_prefix) if old_prefix in obj else obj
    if isinstance(obj, list):
        return [_rewrite_str_prefix_recursive(x, old_prefix, new_prefix) for x in obj]
    if isinstance(obj, dict):
        return {k: _rewrite_str_prefix_recursive(v, old_prefix, new_prefix) for k, v in obj.items()}
    return obj


def publish_staging_dir(stage_dir: Path, out_dir: Path) -> None:
    """Atomically publish verified staging artifacts (`screenshots/`, `train.jsonl`, `eval.jsonl`, `audit.json`) into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_shots = stage_dir / "screenshots"
    final_shots = out_dir / "screenshots"
    backup_shots = out_dir / f".screenshots_prev_{os.getpid()}"

    if backup_shots.exists():
        shutil.rmtree(backup_shots)

    swapped_shots = False
    try:
        if final_shots.exists():
            os.replace(final_shots, backup_shots)
            swapped_shots = True
        os.replace(stage_shots, final_shots)
        for fname in ("train.jsonl", "eval.jsonl", "audit.json"):
            src = stage_dir / fname
            if src.is_file():
                os.replace(src, out_dir / fname)
    except Exception:
        # Roll back screenshots dir if swap failed mid-publish
        if swapped_shots and backup_shots.exists() and not final_shots.exists():
            try:
                os.replace(backup_shots, final_shots)
            except Exception:
                pass
        raise
    finally:
        if backup_shots.exists():
            shutil.rmtree(backup_shots, ignore_errors=True)
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Main Harvest & Audit Pipeline (Staged + Atomic Publication)
# ---------------------------------------------------------------------------


def build_and_audit_wave42(
    *,
    skip_dry_run: bool = False,
    enable_strace: bool = True,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    t_start = time.monotonic()
    procs_before = _count_live_ui_procs()
    target_out_dir = Path(out_dir) if out_dir is not None else OUT_DIR
    target_out_dir.mkdir(parents=True, exist_ok=True)

    # Invocation-scoped temp directory for git clones (never touches concurrent runs)
    run_tmp_dir = Path(tempfile.mkdtemp(prefix="wave42_run_"))
    run_clone_root = run_tmp_dir / "clones"
    run_clone_root.mkdir(parents=True, exist_ok=True)

    # Isolated staging directory inside out_dir (NEVER clobbers live published dataset until 100% verified!)
    stage_name = f".staging_{os.getpid()}_{int(time.time())}"
    stage_dir = target_out_dir / stage_name
    stage_screenshots_dir = stage_dir / "screenshots"
    stage_train_path = stage_dir / "train.jsonl"
    stage_eval_path = stage_dir / "eval.jsonl"
    stage_audit_path = stage_dir / "audit.json"
    stage_screenshots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pre-scan all existing runs/**/*.jsonl BEFORE building so we guarantee zero leaks
    eval_repos_ext, all_repos_ext, eval_commits_ext, all_commits_ext, scan_stats = (
        scan_all_runs_repos_and_commits()
    )
    print(
        f"[wave42] Scanned {scan_stats['jsonlFilesScanned']} existing JSONLs "
        f"({scan_stats['allRunsUniqueRepos']} repos, {scan_stats['allRunsUniqueCommits']} commits).",
        flush=True,
    )

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    skipped_errors: list[dict[str, Any]] = []

    def _slug_tag(slug: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", slug.lower()).strip("_")[:32]

    try:
        # 2. Track A: Browser UI (Headless Chrome CDP)
        for spec in _browser_specs():
            slug = spec["repo"]
            lic = spec["license"]
            split = spec["split"]
            assert lic in PERMISSIVE_LICENSES, f"Non-permissive license {lic} on {slug}"
            assert norm_repo(slug) not in all_repos_ext, f"Repo overlap with existing runs: {slug}"

            repo_dir, sha = ensure_repo_cloned(slug, clone_root=run_clone_root)
            assert norm_commit(sha) not in all_commits_ext, f"Commit overlap with existing runs: {slug}@{sha}"

            ws_files = load_workspace_files(
                repo_dir,
                subdir=spec.get("subdir", "."),
                allow_docs=bool(spec.get("allow_docs", False)),
            )
            base_meta = {
                "oss_repo": slug,
                "oss_license": lic,
                "oss_commit": sha,
                "oss_subdir": spec.get("subdir", "."),
                "language": "javascript",
                "ui_runtime": "browser_chrome_cdp",
            }
            rtag = _slug_tag(slug)

            for dtask in spec["drive_tasks"]:
                eid = f"w42_br_drv_{split}_{rtag}_{dtask['suffix']}"
                print(f"[wave42] Recording {eid} ({slug}@{sha[:8]})...", flush=True)
                try:
                    v = dict(dtask["verifier"])
                    v.setdefault("kind", "browser_ui_drive")
                    v.setdefault("entry_path", dtask.get("entry_path", spec["entry_path"]))
                    v.setdefault("width", 800)
                    v.setdefault("height", 600)
                    row = record_browser_ui_episode(
                        episode_id=eid,
                        goal=dtask["goal"],
                        workspace_files=ws_files,
                        verifier=v,
                        actions=dtask["actions"],
                        final_answer=dtask["final_answer"],
                        screenshots_dir=stage_screenshots_dir,
                        metadata=base_meta,
                        split=split,
                        track=TRACK_BROWSER_DRIVE,
                        verify_replay=False,  # Verified in full post-cleanup live replay pass below!
                    )
                    (train_rows if split == "train" else eval_rows).append(row)
                except Exception as exc:
                    print(f"[wave42] ERROR {eid}: {exc}", file=sys.stderr, flush=True)
                    skipped_errors.append({"id": eid, "repo": slug, "error": str(exc)})

            dbg = spec.get("debug_task")
            if dbg:
                eid = f"w42_br_dbg_{split}_{rtag}_{dbg['suffix']}"
                print(f"[wave42] Counterfactual debug {eid} ({slug}@{sha[:8]})...", flush=True)
                try:
                    v = dict(dbg["verifier"])
                    v.setdefault("entry_path", dbg.get("override_entry_path", spec["entry_path"]))
                    v.setdefault("width", 800)
                    v.setdefault("height", 600)
                    drive_acts = dbg.get("override_drive_actions", dbg["drive_actions"])
                    probe_acts = dbg.get("override_probe_actions", dbg.get("probe_actions"))
                    row = build_ui_debug_counterfactual(
                        episode_id=eid,
                        mode="browser",
                        goal=dbg["goal"],
                        gold_workspace_files=ws_files,
                        bug_mutations=dbg["bug_mutations"],
                        verifier=v,
                        drive_actions=drive_acts,
                        probe_actions=probe_acts,
                        final_answer=dbg["final_answer"],
                        screenshots_dir=stage_screenshots_dir,
                        metadata=base_meta,
                        split=split,
                        track=TRACK_BROWSER_DEBUG,
                        verify_replay=False,
                    )
                    (train_rows if split == "train" else eval_rows).append(row)
                except Exception as exc:
                    print(f"[wave42] ERROR {eid}: {exc}", file=sys.stderr, flush=True)
                    skipped_errors.append({"id": eid, "repo": slug, "error": str(exc)})

        # 3. Track B: Desktop Tkinter UI (Xvfb + xdotool + ffmpeg + strace)
        for spec in _desktop_specs():
            slug = spec["repo"]
            lic = spec["license"]
            split = spec["split"]
            assert lic in PERMISSIVE_LICENSES, f"Non-permissive license {lic} on {slug}"
            assert norm_repo(slug) not in all_repos_ext, f"Repo overlap with existing runs: {slug}"

            repo_dir, sha = ensure_repo_cloned(slug, clone_root=run_clone_root)
            assert norm_commit(sha) not in all_commits_ext, f"Commit overlap with existing runs: {slug}@{sha}"

            ws_files = load_workspace_files(
                repo_dir,
                subdir=spec.get("subdir", "."),
                include_binary_b64=tuple(spec.get("include_binary_b64") or ()),
            )
            for ek, ev in (spec.get("extra_files") or {}).items():
                ws_files[ek] = ev

            base_meta = {
                "oss_repo": slug,
                "oss_license": lic,
                "oss_commit": sha,
                "oss_subdir": spec.get("subdir", "."),
                "language": "python",
                "ui_runtime": "desktop_xvfb_tkinter",
            }
            rtag = _slug_tag(slug)
            w, h = int(spec["width"]), int(spec["height"])

            for dtask in spec["drive_tasks"]:
                eid = f"w42_dk_drv_{split}_{rtag}_{dtask['suffix']}"
                print(f"[wave42] Recording {eid} ({slug}@{sha[:8]})...", flush=True)
                try:
                    v = dict(dtask["verifier"])
                    v["kind"] = "desktop_ui_drive"
                    v["cmd"] = dtask.get("override_cmd", spec["cmd"])
                    if spec.get("env"):
                        v["env"] = dict(spec["env"])
                    v["width"] = w
                    v["height"] = h
                    v.setdefault("startup_timeout_s", 5.0)
                    v.setdefault("settle_s", float(spec.get("settle_s", 0.25)))
                    row = record_desktop_ui_episode(
                        episode_id=eid,
                        goal=dtask["goal"],
                        workspace_files=ws_files,
                        verifier=v,
                        actions=dtask["actions"],
                        final_answer=dtask["final_answer"],
                        screenshots_dir=stage_screenshots_dir,
                        metadata=base_meta,
                        split=split,
                        track=TRACK_DESKTOP_DRIVE,
                        max_png_width=min(w, 900),
                        max_png_height=min(h, 680),
                        enable_strace=enable_strace,
                        verify_replay=False,
                    )
                    (train_rows if split == "train" else eval_rows).append(row)
                except Exception as exc:
                    print(f"[wave42] ERROR {eid}: {exc}", file=sys.stderr, flush=True)
                    skipped_errors.append({"id": eid, "repo": slug, "error": str(exc)})

            dbg = spec.get("debug_task")
            if dbg:
                eid = f"w42_dk_dbg_{split}_{rtag}_{dbg['suffix']}"
                print(f"[wave42] Counterfactual debug {eid} ({slug}@{sha[:8]})...", flush=True)
                try:
                    v = dict(dbg["verifier"])
                    v["cmd"] = dbg.get("override_cmd", spec["cmd"])
                    if spec.get("env"):
                        v["env"] = dict(spec["env"])
                    v["width"] = w
                    v["height"] = h
                    v.setdefault("startup_timeout_s", 5.0)
                    v.setdefault("settle_s", float(spec.get("settle_s", 0.25)))
                    row = build_ui_debug_counterfactual(
                        episode_id=eid,
                        mode="desktop",
                        goal=dbg["goal"],
                        gold_workspace_files=ws_files,
                        bug_mutations=dbg["bug_mutations"],
                        verifier=v,
                        drive_actions=dbg["drive_actions"],
                        probe_actions=dbg.get("probe_actions"),
                        final_answer=dbg["final_answer"],
                        screenshots_dir=stage_screenshots_dir,
                        metadata=base_meta,
                        split=split,
                        track=TRACK_DESKTOP_DEBUG,
                        max_png_width=min(w, 900),
                        max_png_height=min(h, 680),
                        enable_strace=enable_strace,
                        verify_replay=False,
                    )
                    (train_rows if split == "train" else eval_rows).append(row)
                except Exception as exc:
                    print(f"[wave42] ERROR {eid}: {exc}", file=sys.stderr, flush=True)
                    skipped_errors.append({"id": eid, "repo": slug, "error": str(exc)})
    finally:
        # 4. Clean up ONLY THIS invocation's temp clone dir BEFORE final replay & negative verification!
        tmp_cleaned = cleanup_invocation_tmp(run_tmp_dir)
        print(f"[wave42] Cleaned invocation temp dir {run_tmp_dir}: cleaned={tmp_cleaned}", flush=True)

    # 5. Write staged train.jsonl & eval.jsonl (live published dir still untouched!)
    with stage_train_path.open("w", encoding="utf-8") as fh:
        for r in train_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with stage_eval_path.open("w", encoding="utf-8") as fh:
        for r in eval_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 6. Fault-isolated 100% live Chrome/Xvfb Gold Replay + 100% Negative Rejection
    all_rows = train_rows + eval_rows
    gold_passed = 0
    gold_failures: list[dict[str, Any]] = []
    history_checked_count = 0
    history_matched_count = 0
    neg_rejected = 0
    neg_leaks: list[dict[str, Any]] = []

    print(f"[wave42] Running fault-isolated live Chrome/Xvfb gold replay & negative rejection on {len(all_rows)} episodes...", flush=True)
    for row in all_rows:
        rid = row["id"]
        try:
            gres = verify_wave42_prediction(row, pred_text=None, check_history=True)
            if gres.get("history_checked"):
                history_checked_count += 1
                if gres.get("history_matches"):
                    history_matched_count += 1
            if gres["passed"]:
                gold_passed += 1
            else:
                gold_failures.append({"id": rid, "errors": gres["errors"], "checks": gres["checks"]})
                print(f"[wave42] GOLD FAIL {rid}: {gres['errors']}", file=sys.stderr, flush=True)
        except Exception as exc:
            gold_failures.append({"id": rid, "errors": [f"replay_exception:{type(exc).__name__}:{exc}"], "checks": {}})
            print(f"[wave42] GOLD EXCEPTION {rid}: {exc}", file=sys.stderr, flush=True)

        try:
            neg = make_negative_prediction(row)
            nres = verify_wave42_prediction(row, pred_text=neg, check_history=True)
            if not nres["passed"]:
                neg_rejected += 1
            else:
                neg_leaks.append({"id": rid, "neg": str(neg)[:120]})
                print(f"[wave42] NEG LEAK {rid}", file=sys.stderr, flush=True)
        except Exception as exc:
            # An uncaught negative replay exception must also be surfaced rather than silently counted as rejected
            neg_leaks.append({"id": rid, "neg": f"negative_replay_exception:{type(exc).__name__}:{exc}"})
            print(f"[wave42] NEG EXCEPTION {rid}: {exc}", file=sys.stderr, flush=True)

    # 7. Overlap & License Audit
    tr_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in train_rows}
    ev_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in eval_rows}
    all_repos = tr_repos | ev_repos
    tr_commits = {norm_commit(r["metadata"]["oss_commit"]) for r in train_rows}
    ev_commits = {norm_commit(r["metadata"]["oss_commit"]) for r in eval_rows}
    all_commits = tr_commits | ev_commits

    br_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in all_rows if r["track"].startswith("wave42-browser")}
    dk_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in all_rows if r["track"].startswith("wave42-desktop")}

    bad_licenses = sorted(
        {
            f"{r['metadata']['oss_repo']}:{r['metadata']['oss_license']}"
            for r in all_rows
            if r["metadata"].get("oss_license") not in PERMISSIVE_LICENSES
            or "GPL" in str(r["metadata"].get("oss_license") or "").upper()
        }
    )

    overlap = {
        "train_eval_internal_overlap": sorted(tr_repos & ev_repos),
        "train_eval_commit_overlap": sorted(tr_commits & ev_commits),
        "browser_desktop_repo_overlap": sorted(br_repos & dk_repos),
        "external_eval_bench_overlap": sorted(all_repos & eval_repos_ext),
        "external_all_runs_overlap": sorted(all_repos & all_repos_ext),
        "external_eval_commit_overlap": sorted(all_commits & eval_commits_ext),
        "external_all_commit_overlap": sorted(all_commits & all_commits_ext),
        "scan_stats": scan_stats,
    }
    overlap["zero_leaks"] = all(
        len(overlap[k]) == 0
        for k in (
            "train_eval_internal_overlap",
            "train_eval_commit_overlap",
            "browser_desktop_repo_overlap",
            "external_eval_bench_overlap",
            "external_all_runs_overlap",
            "external_eval_commit_overlap",
            "external_all_commit_overlap",
        )
    )

    # 8. SFT Hygiene + TmlV0Renderer 65K Multimodal Dry-Run (against staged files!)
    hygiene = audit_sft_hygiene(all_rows)
    if skip_dry_run:
        dry_run = {"passed": True, "skipped": True}
    else:
        print("[wave42] Running TmlV0Renderer 65K multimodal dry-run on staged files (OMP_NUM_THREADS=1, zero API calls)...", flush=True)
        dry_run = run_tml_v0_multimodal_dry_run(stage_train_path, stage_eval_path, max_ctx=MAX_CTX_TOKENS)

    # 9. Screenshot & Effect Recording Stats + Zero-Leaked-Process Check
    png_files = sorted(stage_screenshots_dir.glob("*.png"))
    total_png_bytes = sum(p.stat().st_size for p in png_files)
    total_steps = sum(int((r.get("effect_summary") or {}).get("num_steps", 0)) for r in all_rows)
    total_net_events = sum(int((r.get("effect_summary") or {}).get("network_events_count", 0)) for r in all_rows)
    total_ls_muts = sum(int((r.get("effect_summary") or {}).get("localStorage_mutations", 0)) for r in all_rows)
    total_fs_muts = sum(int((r.get("effect_summary") or {}).get("file_mutations", 0)) for r in all_rows)
    total_db_muts = sum(int((r.get("effect_summary") or {}).get("db_mutations", 0)) for r in all_rows)
    total_strace_events = sum(int((r.get("effect_summary") or {}).get("strace_fs_events_count", 0)) for r in all_rows)

    procs_after = _count_live_ui_procs()
    leaked_procs = {
        k: max(0, procs_after[k] - procs_before[k]) for k in ("google_chrome", "xvfb")
    }
    zero_leaked_procs = all(v == 0 for v in leaked_procs.values())

    by_track_split: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "eval": 0})
    for r in all_rows:
        by_track_split[r["track"]][r["split"]] += 1

    gold_rate = (gold_passed / len(all_rows)) if all_rows else 0.0
    neg_rate = (neg_rejected / len(all_rows)) if all_rows else 0.0

    passed_all = (
        len(train_rows) > 0
        and len(eval_rows) > 0
        and len(skipped_errors) == 0
        and not run_tmp_dir.exists()
        and gold_rate == 1.0
        and neg_rate == 1.0
        and overlap["zero_leaks"]
        and len(bad_licenses) == 0
        and hygiene["passed"]
        and bool(dry_run.get("passed"))
        and zero_leaked_procs
    )

    audit: dict[str, Any] = {
        "wave": WAVE_NAME,
        "passed": passed_all,
        "zero_leaks": overlap["zero_leaks"],
        "counts": {
            "train": len(train_rows),
            "eval": len(eval_rows),
            "total": len(all_rows),
            "by_track": {k: dict(v) for k, v in sorted(by_track_split.items())},
        },
        "repos": {
            "total_unique_count": len(all_repos),
            "train_count": len(tr_repos),
            "eval_count": len(ev_repos),
            "browser_count": len(br_repos),
            "desktop_count": len(dk_repos),
            "train_repos": sorted(tr_repos),
            "eval_repos": sorted(ev_repos),
            "license_breakdown": dict(Counter(r["metadata"]["oss_license"] for r in all_rows)),
            "bad_licenses": bad_licenses,
        },
        "verification": {
            "gold_passed": gold_passed,
            "gold_total": len(all_rows),
            "gold_pass_rate": round(gold_rate, 6),
            "gold_failures": gold_failures,
            "history_checked_count": history_checked_count,
            "history_matched_count": history_matched_count,
            "negative_rejected": neg_rejected,
            "negative_total": len(all_rows),
            "negative_rejection_rate": round(neg_rate, 6),
            "negative_leaks": neg_leaks,
        },
        "recording_stats": {
            "total_recorded_steps": total_steps,
            "persisted_png_count": len(png_files),
            "persisted_png_total_mb": round(total_png_bytes / (1024 * 1024), 2),
            "browser_network_events": total_net_events,
            "browser_localStorage_mutations": total_ls_muts,
            "workspace_file_mutations": total_fs_muts,
            "sqlite_db_mutations": total_db_muts,
            "desktop_strace_fs_events": total_strace_events,
        },
        "overlap": overlap,
        "hygiene": hygiene,
        "synthetic_thinking_rows": hygiene["synthetic_thinking_rows"],
        "tml_v0_dry_run": dry_run,
        "tmp_cleanup": {
            "invocation_tmp_dir": str(run_tmp_dir),
            "cleaned": not run_tmp_dir.exists(),
        },
        "process_hygiene": {
            "before": procs_before,
            "after": procs_after,
            "leaked_delta": leaked_procs,
            "zero_leaked_processes": zero_leaked_procs,
        },
        "skipped_build_errors": skipped_errors,
        "elapsed_s": round(time.monotonic() - t_start, 2),
    }

    # 10. Atomic publication ONLY if 100% verification passed!
    if passed_all:
        old_prefix = f"{stage_name}/screenshots/"
        new_prefix = "screenshots/"
        pub_train = [_rewrite_str_prefix_recursive(r, old_prefix, new_prefix) for r in train_rows]
        pub_eval = [_rewrite_str_prefix_recursive(r, old_prefix, new_prefix) for r in eval_rows]
        audit = _rewrite_str_prefix_recursive(audit, old_prefix, new_prefix)
        audit["published_atomically"] = True
        with stage_train_path.open("w", encoding="utf-8") as fh:
            for r in pub_train:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with stage_eval_path.open("w", encoding="utf-8") as fh:
            for r in pub_eval:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        stage_audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        publish_staging_dir(stage_dir, target_out_dir)
    else:
        audit["published_atomically"] = False
        audit["staging_dir_retained"] = str(stage_dir)
        stage_audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[wave42] Verification FAILED — published {target_out_dir} left UNTOUCHED; failure audit at {stage_audit_path}", file=sys.stderr, flush=True)

    print(json.dumps({
        "passed": audit["passed"],
        "published_atomically": audit["published_atomically"],
        "zero_leaks": audit["zero_leaks"],
        "counts": audit["counts"],
        "repos_total": audit["repos"]["total_unique_count"],
        "gold_pass_rate": audit["verification"]["gold_pass_rate"],
        "history_checked": audit["verification"]["history_checked_count"],
        "history_matched": audit["verification"]["history_matched_count"],
        "neg_rejection_rate": audit["verification"]["negative_rejection_rate"],
        "recording_stats": audit["recording_stats"],
        "tml_v0_dry_run_passed": audit["tml_v0_dry_run"].get("passed"),
        "skipped_errors": len(skipped_errors),
        "elapsed_s": audit["elapsed_s"],
    }, indent=2), flush=True)
    return audit


def main() -> int:
    ap = argparse.ArgumentParser(description="Build and audit Wave 42 Browser & Desktop UI dataset.")
    ap.add_argument("--skip-dry-run", action="store_true", help="Skip TmlV0Renderer 65K multimodal dry-run")
    ap.add_argument("--no-strace", action="store_true", help="Disable strace syscall recording for desktop episodes")
    args = ap.parse_args()
    audit = build_and_audit_wave42(skip_dry_run=args.skip_dry_run, enable_strace=not args.no_strace)
    return 0 if audit.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
