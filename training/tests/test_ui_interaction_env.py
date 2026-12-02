"""Live End-to-End Integration Tests for BrowserUiLoopEnv & DesktopUiLoopEnv.

Exercises REAL local runtimes with zero mocks:
  1. BrowserUiLoopEnv driving a multi-file HTML/CSS/JS Todo app in real headless Google Chrome (CDP).
  2. BrowserUiLoopEnv visual-interactive debugging (`repo.read` -> `repo.edit` -> `ui.reload` -> re-drive).
  3. DesktopUiLoopEnv driving a real Python tkinter GUI app inside `Xvfb` + `xdotool` + `ffmpeg -f x11grab`.
  4. DesktopUiLoopEnv visual-interactive debugging (`repo.read` -> `repo.edit` -> `ui.relaunch` -> re-drive).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

from tinker_multimodal.ui_interaction_env import (
    BROWSER_UI_LOOP_KINDS,
    DESKTOP_UI_LOOP_KINDS,
    BrowserUiLoopEnv,
    DesktopUiLoopEnv,
    format_tool_call,
)


def _load_rgb_array(png_path: str | Path) -> np.ndarray:
    with Image.open(png_path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def _assert_non_blank_png(tc: unittest.TestCase, png_path: str | Path) -> np.ndarray:
    p = Path(png_path)
    tc.assertTrue(p.is_file(), msg=f"Screenshot file missing: {p}")
    tc.assertGreater(p.stat().st_size, 500, msg=f"Screenshot unexpectedly tiny: {p}")
    arr = _load_rgb_array(p)
    tc.assertEqual(arr.ndim, 3)
    tc.assertGreater(arr.shape[0], 100)
    tc.assertGreater(arr.shape[1], 100)
    tc.assertGreater(float(arr.std()), 0.005, msg=f"Screenshot appears blank/uniform: {p}")
    return arr


def _pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _extract_image_from_msg(msg: dict) -> str:
    content = msg.get("content")
    assert isinstance(content, list), f"Expected multimodal list content, got {type(content)}"
    for part in content:
        if isinstance(part, dict):
            if part.get("type") == "image" and part.get("image"):
                return str(part["image"])
            if part.get("type") == "image_path" and part.get("path"):
                return str(part["path"])
    raise AssertionError(f"No image part found in message: {msg!r}")


# ---------------------------------------------------------------------------
# Multi-file Browser App Fixtures
# ---------------------------------------------------------------------------

_TODO_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>NoteBench Live</title>
  <link rel="stylesheet" href="styles.css" />
</head>
<body>
  <main class="app">
    <h1>NoteBench</h1>
    <div class="controls">
      <input id="note-input" type="text" placeholder="Enter a note..." aria-label="New note text" />
      <button id="add-btn" type="button">Add Note</button>
      <select id="priority-select" aria-label="Priority">
        <option value="normal">Normal</option>
        <option value="urgent">Urgent</option>
      </select>
    </div>
    <div class="filters">
      <button id="filter-all" type="button" aria-pressed="true">All</button>
      <button id="filter-urgent" type="button" aria-pressed="false">Urgent Only</button>
      <span id="count-badge">0 notes</span>
    </div>
    <ul id="notes-list"></ul>
  </main>
  <script src="app.js"></script>
</body>
</html>
"""

_TODO_STYLES_CSS = """
* { box-sizing: border-box; font-family: sans-serif; }
body { margin: 0; padding: 24px; background: #f1f5f9; color: #0f172a; }
.app { max-width: 720px; margin: 0 auto; background: #ffffff; border: 2px solid #cbd5e1; border-radius: 12px; padding: 20px; }
h1 { margin: 0 0 16px 0; color: #1e3a8a; }
.controls, .filters { display: flex; gap: 10px; align-items: center; margin-bottom: 14px; }
input, select, button { padding: 10px 12px; font-size: 15px; border-radius: 6px; border: 1px solid #94a3b8; }
input { flex: 1; }
button { background: #2563eb; color: #ffffff; border-color: #1d4ed8; cursor: pointer; font-weight: 600; }
button[aria-pressed="true"] { background: #0f172a; }
#notes-list { list-style: none; padding: 0; margin: 0; display: grid; gap: 8px; }
#notes-list li { padding: 12px 14px; border-radius: 8px; background: #e2e8f0; font-size: 16px; display: flex; justify-content: space-between; }
#notes-list li.urgent { background: #fee2e2; border-left: 6px solid #dc2626; font-weight: 700; }
"""

_TODO_APP_JS = """
const STORAGE_KEY = "notebench_v1";
let notes = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
let filterMode = "all";

const inputEl = document.getElementById("note-input");
const addBtn = document.getElementById("add-btn");
const priorityEl = document.getElementById("priority-select");
const listEl = document.getElementById("notes-list");
const badgeEl = document.getElementById("count-badge");
const filterAllBtn = document.getElementById("filter-all");
const filterUrgentBtn = document.getElementById("filter-urgent");

function save() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(notes));
}

function render() {
  const visible = filterMode === "urgent" ? notes.filter(n => n.priority === "urgent") : notes;
  listEl.innerHTML = "";
  for (const item of visible) {
    const li = document.createElement("li");
    li.className = item.priority === "urgent" ? "urgent" : "normal";
    li.textContent = `${item.text} [${item.priority}]`;
    listEl.appendChild(li);
  }
  badgeEl.textContent = `${visible.length} notes`;
  filterAllBtn.setAttribute("aria-pressed", String(filterMode === "all"));
  filterUrgentBtn.setAttribute("aria-pressed", String(filterMode === "urgent"));
}

function addNote() {
  const text = inputEl.value.trim();
  if (!text) return;
  notes.push({ text, priority: priorityEl.value });
  inputEl.value = "";
  save();
  render();
}

addBtn.addEventListener("click", addNote);
inputEl.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter") {
    ev.preventDefault();
    addNote();
  }
});
filterAllBtn.addEventListener("click", () => { filterMode = "all"; render(); });
filterUrgentBtn.addEventListener("click", () => { filterMode = "urgent"; render(); });

render();
"""

_BUGGY_CALC_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Checkout Coupon Debugger</title>
  <style>
    body { font-family: sans-serif; padding: 28px; background: #0f172a; color: #f8fafc; }
    .card { max-width: 520px; background: #1e293b; padding: 24px; border-radius: 12px; border: 2px solid #334155; }
    button { padding: 10px 18px; font-size: 16px; background: #10b981; color: #052e16; border: none; border-radius: 8px; cursor: pointer; font-weight: 700; }
    #total-out { margin-top: 16px; font-size: 24px; font-weight: 700; color: #38bdf8; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Order Total</h1>
    <p>Subtotal: $100 | Coupon: SAVE25 (25% off)</p>
    <button id="apply-btn" type="button">Apply 25% Discount</button>
    <div id="total-out">$100.00</div>
  </div>
  <script src="app.js"></script>
</body>
</html>
"""

_BUGGY_CALC_JS = """
const SUBTOTAL = 100.0;
const DISCOUNT_RATE = 0.25;

function computeFinalTotal(subtotal, rate) {
  // BUG: adds the discount instead of subtracting it!
  return subtotal * (1 + rate);
}

document.getElementById("apply-btn").addEventListener("click", () => {
  const finalTotal = computeFinalTotal(SUBTOTAL, DISCOUNT_RATE);
  document.getElementById("total-out").textContent = `$${finalTotal.toFixed(2)}`;
  localStorage.setItem("checkout_total", finalTotal.toFixed(2));
});
"""


# ---------------------------------------------------------------------------
# Desktop Tkinter App Fixtures (deterministic widget placement!)
# ---------------------------------------------------------------------------

_TK_NOTE_APP_PY = r'''
import json
from pathlib import Path
import tkinter as tk

OUT_PATH = Path("saved_note.json")

root = tk.Tk()
root.title("Desktop Note Saver")
root.geometry("560x340+0+0")
root.configure(bg="#1e293b")

title = tk.Label(
    root,
    text="Desktop Note Saver",
    font=("DejaVu Sans", 18, "bold"),
    bg="#1e293b",
    fg="#f8fafc",
)
title.place(x=24, y=20, width=400, height=36)

entry = tk.Entry(root, font=("DejaVu Sans", 16), bg="#ffffff", fg="#0f172a")
entry.place(x=24, y=80, width=460, height=44)

status_var = tk.StringVar(value="Status: Ready")
status_lbl = tk.Label(
    root,
    textvariable=status_var,
    font=("DejaVu Sans", 14, "bold"),
    bg="#334155",
    fg="#38bdf8",
    anchor="w",
    padx=10,
)
status_lbl.place(x=24, y=210, width=460, height=44)


def save_note(_event=None):
    text = entry.get().strip()
    payload = {"note": text, "saved": True, "length": len(text)}
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    status_var.set(f"Status: SAVED ({text})")
    print(f"SAVED_NOTE:{text}", flush=True)


save_btn = tk.Button(
    root,
    text="Save Note (Ctrl+S)",
    font=("DejaVu Sans", 14, "bold"),
    bg="#22c55e",
    fg="#052e16",
    command=save_note,
)
save_btn.place(x=24, y=140, width=240, height=48)

root.bind("<Control-s>", save_note)
root.bind("<Control-S>", save_note)
root.mainloop()
'''

_TK_BUGGY_APP_PY = r'''
import json
from pathlib import Path
import tkinter as tk

OUT_PATH = Path("invoice.json")

root = tk.Tk()
root.title("Invoice Exporter")
root.geometry("560x340+0+0")
root.configure(bg="#0f172a")

tk.Label(
    root,
    text="Invoice Exporter",
    font=("DejaVu Sans", 18, "bold"),
    bg="#0f172a",
    fg="#e2e8f0",
).place(x=24, y=20, width=360, height=36)

entry = tk.Entry(root, font=("DejaVu Sans", 16), bg="#ffffff", fg="#0f172a")
entry.place(x=24, y=80, width=460, height=44)

status_var = tk.StringVar(value="Waiting...")
tk.Label(
    root,
    textvariable=status_var,
    font=("DejaVu Sans", 14),
    bg="#1e293b",
    fg="#fbbf24",
    anchor="w",
    padx=10,
).place(x=24, y=210, width=460, height=44)


def format_code(raw: str) -> str:
    # BUG: accidentally reverses and marks status BROKEN!
    return raw[::-1]


def export_invoice(_event=None):
    raw = entry.get().strip()
    code = format_code(raw)
    data = {"code": code, "status": "BROKEN"}
    OUT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    status_var.set(f"Exported: {code} ({data['status']})")
    print(f"EXPORTED:{code}:{data['status']}", flush=True)


tk.Button(
    root,
    text="Export JSON",
    font=("DejaVu Sans", 14, "bold"),
    bg="#3b82f6",
    fg="#ffffff",
    command=export_invoice,
).place(x=24, y=140, width=220, height=48)

root.bind("<Control-s>", export_invoice)
root.mainloop()
'''


class TestUiInteractionEnvironmentsLive(unittest.TestCase):
    def test_1_browser_ui_loop_live_chrome_drive_and_strict_submission(self) -> None:
        self.assertIn("browser_ui_drive", BROWSER_UI_LOOP_KINDS)
        row = {
            "id": "live_browser_notebench",
            "goal": (
                "Add two notes: first 'Buy milk' with normal priority using Add Note button, "
                "then 'Deploy v2' with urgent priority using Enter, then filter to Urgent Only."
            ),
            "workspace_files": {
                "index.html": _TODO_INDEX_HTML,
                "styles.css": _TODO_STYLES_CSS,
                "app.js": _TODO_APP_JS,
            },
            "verifier": {
                "kind": "browser_ui_drive",
                "width": 900,
                "height": 640,
                "require_no_console_errors": True,
                "dom_checks": [
                    {"name": "visible_urgent_item", "selector": "#notes-list li", "count": 1, "text_contains": "Deploy v2"},
                    {"name": "count_badge", "selector": "#count-badge", "text_equals": "1 notes"},
                    {"name": "urgent_filter_active", "selector": "#filter-urgent", "attr": "aria-pressed", "attr_equals": "true"},
                ],
                "local_storage_checks": [
                    {
                        "name": "notebench_persisted",
                        "key": "notebench_v1",
                        "json_equals": [
                            {"text": "Buy milk", "priority": "normal"},
                            {"text": "Deploy v2", "priority": "urgent"},
                        ],
                    }
                ],
            },
        }

        chrome_pid: int | None = None
        ws_dir: Path | None = None
        with BrowserUiLoopEnv(row, max_turns=10) as env:
            chrome_pid = env._chrome_proc.pid if env._chrome_proc else None
            ws_dir = env.workspace_dir
            self.assertIsNotNone(chrome_pid)
            self.assertTrue(_pid_alive(chrome_pid))

            # Turn-1 observation has real non-blank live PNG screenshot + DOM/ARIA summary
            init_png = _extract_image_from_msg(env.messages[-1])
            init_arr = _assert_non_blank_png(self, init_png)
            init_text = env.messages[-1]["content"][0]["text"]
            self.assertIn("#note-input", init_text)
            self.assertIn("#add-btn", init_text)

            # Step 1: Type first note into #note-input
            s1 = env.step(format_tool_call("ui.type", {"selector": "#note-input", "text": "Buy milk", "clear": True}))
            self.assertTrue(s1.tool_result["ok"], msg=s1.tool_result)
            self.assertFalse(s1.done)
            self.assertFalse(s1.passed)
            self.assertEqual(s1.reward, 0.0)
            p1 = _extract_image_from_msg(s1.observation_message)
            arr1 = _assert_non_blank_png(self, p1)
            self.assertGreater(float(np.mean(np.abs(arr1 - init_arr))), 0.0, msg="Screenshot pixels did not change after typing")

            # Step 2: Click Add Note button
            s2 = env.step(format_tool_call("ui.click", {"selector": "#add-btn"}))
            self.assertTrue(s2.tool_result["ok"], msg=s2.tool_result)
            self.assertIn("Buy milk", s2.tool_result["visible_text"])
            self.assertGreater(s2.tool_result["pixel_delta"], 0.0)

            # Step 3: Select 'urgent' priority
            s3 = env.step(format_tool_call("ui.select", {"selector": "#priority-select", "value": "urgent"}))
            self.assertTrue(s3.tool_result["ok"], msg=s3.tool_result)
            self.assertEqual(s3.tool_result["value"], "urgent")

            # Step 4: Type second note and submit via Enter key press!
            s4 = env.step(format_tool_call("ui.type", {"selector": "#note-input", "text": "Deploy v2", "clear": True}))
            self.assertTrue(s4.tool_result["ok"], msg=s4.tool_result)

            s5 = env.step(format_tool_call("ui.press", {"key": "Enter"}))
            self.assertTrue(s5.tool_result["ok"], msg=s5.tool_result)
            self.assertIn("Deploy v2", s5.tool_result["visible_text"])
            self.assertGreater(s5.tool_result["pixel_delta"], 0.0)

            # Step 6: Click Urgent Only filter
            s6 = env.step(format_tool_call("ui.click", {"selector": "#filter-urgent"}))
            self.assertTrue(s6.tool_result["ok"], msg=s6.tool_result)

            # Step 7: Scroll viewport + inspect ARIA / localStorage via ui.eval_a11y
            s_scroll = env.step(format_tool_call("ui.scroll", {"dx": 0, "dy": 120}))
            self.assertTrue(s_scroll.tool_result["ok"], msg=s_scroll.tool_result)

            s7 = env.step(format_tool_call("ui.eval_a11y", {}))
            self.assertTrue(s7.tool_result["ok"], msg=s7.tool_result)
            self.assertIn("a11y", s7.tool_result)
            self.assertIn("network_delta", s7.tool_result)
            self.assertIn("db_delta", s7.tool_result)
            self.assertIn("notebench_v1", s7.tool_result["a11y"]["local_storage"])

            # Step 8: Final non-<tool_call> submission MUST pass DOM + localStorage checks!
            sf = env.step("Added both notes, persisted to localStorage, and activated the Urgent Only filter.")
            self.assertTrue(sf.done)
            self.assertTrue(sf.passed, msg=f"Expected final verification pass, got {sf.metrics}")
            self.assertEqual(sf.reward, 1.0)
            self.assertTrue(env.submitted_final)
            self.assertTrue(env.final_passed)
            self.assertEqual(len(env.turn_scores), 9)
            self.assertEqual(env.turn_scores[-1], 1.0)
            self.assertTrue(all(0.0 <= sc < 1.0 for sc in env.turn_scores[:-1]))

        # Verify Chrome process & temp workspace cleaned up on exit!
        self.assertFalse(_pid_alive(chrome_pid), msg="Chrome process leaked after BrowserUiLoopEnv.__exit__")
        self.assertIsNotNone(ws_dir)
        self.assertFalse(ws_dir.exists(), msg="BrowserUiLoopEnv temp workspace leaked")

        # Strict final-submission rule: ending on <tool_call> at max_turns NEVER passes!
        with BrowserUiLoopEnv(row, max_turns=2) as env2:
            env2.step(format_tool_call("ui.type", {"selector": "#note-input", "text": "Buy milk"}))
            s_last = env2.step(format_tool_call("ui.click", {"selector": "#add-btn"}))
            self.assertTrue(s_last.done)
            self.assertTrue(s_last.is_tool_call)
            self.assertFalse(s_last.passed)
            self.assertEqual(s_last.reward, 0.0)
            self.assertFalse(env2.submitted_final)
            self.assertFalse(env2.final_passed)

    def test_2_browser_ui_loop_visual_interactive_debug_and_repair(self) -> None:
        self.assertIn("browser_ui_debug", BROWSER_UI_LOOP_KINDS)
        row = {
            "id": "live_browser_debug_coupon",
            "goal": "Diagnose why Apply 25% Discount shows the wrong total, patch app.js, reload, apply discount, and verify $75.00.",
            "workspace_files": {
                "index.html": _BUGGY_CALC_HTML,
                "app.js": _BUGGY_CALC_JS,
            },
            "verifier": {
                "kind": "browser_ui_debug",
                "width": 760,
                "height": 520,
                "allow_edits": True,
                "allowed_edit_paths": ["app.js"],
                "require_no_console_errors": True,
                "dom_checks": [
                    {"name": "discounted_total", "selector": "#total-out", "text_equals": "$75.00"},
                ],
                "local_storage_checks": [
                    {"name": "persisted_total", "key": "checkout_total", "equals": "75.00"},
                ],
            },
        }

        with BrowserUiLoopEnv(row, max_turns=8) as env:
            # Step 1: Drive buggy app and observe broken total ($125.00 instead of $75.00!)
            s1 = env.step(format_tool_call("ui.click", {"selector": "#apply-btn"}))
            self.assertTrue(s1.tool_result["ok"])
            self.assertIn("$125.00", s1.tool_result["visible_text"])
            self.assertGreater(s1.tool_result["pixel_delta"], 0.0)

            # Step 2: Inspect buggy app.js
            s2 = env.step(format_tool_call("repo.read", {"path": "app.js"}))
            self.assertTrue(s2.tool_result["ok"])
            self.assertIn("1 + rate", s2.tool_result["content"])

            # Step 3: Patch app.js surgically
            s3 = env.step(
                format_tool_call(
                    "repo.edit",
                    {"path": "app.js", "old_str": "return subtotal * (1 + rate);", "new_str": "return subtotal * (1 - rate);"},
                )
            )
            self.assertTrue(s3.tool_result["ok"], msg=s3.tool_result)

            # Step 4: Reload page with cache disabled
            s4 = env.step(format_tool_call("ui.reload", {}))
            self.assertTrue(s4.tool_result["ok"])
            self.assertIn("$100.00", s4.tool_result["a11y"]["visible_text"])

            # Step 5: Re-click Apply 25% Discount -> observe fixed $75.00!
            s5 = env.step(format_tool_call("ui.click", {"selector": "#apply-btn"}))
            self.assertTrue(s5.tool_result["ok"])
            self.assertIn("$75.00", s5.tool_result["visible_text"])
            _assert_non_blank_png(self, _extract_image_from_msg(s5.observation_message))

            # Step 6: Final submission passes!
            sf = env.step("Fixed discount calculation sign in app.js, reloaded, and verified $75.00 total.")
            self.assertTrue(sf.done)
            self.assertTrue(sf.passed, msg=sf.metrics)
            self.assertEqual(sf.reward, 1.0)
            self.assertEqual(sf.metrics["edited_files"], ["app.js"])

    def test_3_desktop_ui_loop_live_xvfb_xdotool_ffmpeg_tkinter(self) -> None:
        self.assertIn("desktop_ui_drive", DESKTOP_UI_LOOP_KINDS)
        row = {
            "id": "live_desktop_tkinter_note",
            "goal": "Click the text entry box, type 'Hello Desktop RL', and press Ctrl+S to save saved_note.json.",
            "workspace_files": {
                "app.py": _TK_NOTE_APP_PY,
            },
            "verifier": {
                "kind": "desktop_ui_drive",
                "cmd": [sys.executable, "app.py"],
                "width": 640,
                "height": 420,
                "require_visual_change": True,
                "file_checks": [
                    {
                        "name": "saved_note_json",
                        "path": "saved_note.json",
                        "json_equals": {
                            "note": "Hello Desktop RL",
                            "saved": True,
                            "length": len("Hello Desktop RL"),
                        },
                    }
                ],
                "stdout_checks": [
                    {"name": "saved_stdout", "contains": "SAVED_NOTE:Hello Desktop RL"},
                ],
            },
        }

        xvfb_pid: int | None = None
        app_pid: int | None = None
        ws_dir: Path | None = None

        with DesktopUiLoopEnv(row, max_turns=8) as env:
            xvfb_pid = env._xvfb_proc.pid if env._xvfb_proc else None
            app_pid = env._app_proc.pid if env._app_proc else None
            ws_dir = env.workspace_dir
            self.assertTrue(_pid_alive(xvfb_pid))
            self.assertTrue(_pid_alive(app_pid))

            # Turn-1 desktop screenshot is real & non-blank!
            init_png = _extract_image_from_msg(env.messages[-1])
            init_arr = _assert_non_blank_png(self, init_png)
            init_text = env.messages[-1]["content"][0]["text"]
            self.assertIn("Desktop Note Saver", init_text)

            # Step 1: Click inside Entry widget (placed at x=24..484, y=80..124 -> center ~(200, 102))
            s1 = env.step(format_tool_call("ui.click", {"x": 200, "y": 102, "button": 1}))
            self.assertTrue(s1.tool_result["ok"], msg=s1.tool_result)
            self.assertFalse(s1.passed)
            self.assertEqual(s1.reward, 0.0)

            # Step 2: Type text via real xdotool
            s2 = env.step(format_tool_call("ui.type", {"text": "Hello Desktop RL"}))
            self.assertTrue(s2.tool_result["ok"], msg=s2.tool_result)
            p2 = _extract_image_from_msg(s2.observation_message)
            arr2 = _assert_non_blank_png(self, p2)
            self.assertGreater(
                float(np.mean(np.abs(arr2 - init_arr))),
                0.0,
                msg="Desktop screenshot pixels did not change after typing into tkinter Entry",
            )

            # Step 3: Trigger Ctrl+S shortcut via real xdotool + brief ui.wait
            s3 = env.step(format_tool_call("ui.key", {"key": "ctrl+s"}))
            self.assertTrue(s3.tool_result["ok"], msg=s3.tool_result)
            self.assertIn("saved_note.json", s3.tool_result["workspace_delta"]["created"])
            self.assertIn("SAVED_NOTE:Hello Desktop RL", s3.tool_result["stdout_tail"])

            s_wait = env.step(format_tool_call("ui.wait", {"ms": 60}))
            self.assertTrue(s_wait.tool_result["ok"], msg=s_wait.tool_result)

            # Step 4: Final submission verifies real JSON file on disk + stdout + visual change!
            sf = env.step("Typed the note into the desktop app and saved saved_note.json via Ctrl+S.")
            self.assertTrue(sf.done)
            self.assertTrue(sf.passed, msg=f"Expected DesktopUiLoopEnv pass, got {sf.metrics}")
            self.assertEqual(sf.reward, 1.0)
            self.assertTrue(env.submitted_final)
            self.assertEqual(len(env.turn_scores), 5)
            self.assertEqual(env.turn_scores[-1], 1.0)

        # Verify Xvfb + tkinter app processes + temp workspace are 100% cleaned up!
        self.assertFalse(_pid_alive(app_pid), msg="Desktop app process leaked after DesktopUiLoopEnv.__exit__")
        self.assertFalse(_pid_alive(xvfb_pid), msg="Xvfb process leaked after DesktopUiLoopEnv.__exit__")
        self.assertIsNotNone(ws_dir)
        self.assertFalse(ws_dir.exists(), msg="DesktopUiLoopEnv temp workspace leaked")

        # Strict final-submission rule on DesktopUiLoopEnv: ending on <tool_call> NEVER passes!
        with DesktopUiLoopEnv(row, max_turns=2) as env2:
            env2.step(format_tool_call("ui.double_click", {"x": 200, "y": 102}))
            s_last = env2.step(format_tool_call("ui.drag", {"x1": 150, "y1": 102, "x2": 260, "y2": 102}))
            self.assertTrue(s_last.done)
            self.assertTrue(s_last.is_tool_call)
            self.assertFalse(s_last.passed)
            self.assertEqual(s_last.reward, 0.0)
            self.assertFalse(env2.submitted_final)

    def test_4_desktop_ui_loop_visual_interactive_debug_and_relaunch(self) -> None:
        self.assertIn("desktop_ui_debug", DESKTOP_UI_LOOP_KINDS)
        row = {
            "id": "live_desktop_debug_invoice",
            "goal": "Test the Invoice Exporter app, diagnose why invoice.json writes reversed code and BROKEN status, patch app.py, relaunch, re-export 'INV-42', and submit.",
            "workspace_files": {
                "app.py": _TK_BUGGY_APP_PY,
            },
            "verifier": {
                "kind": "desktop_ui_debug",
                "cmd": [sys.executable, "app.py"],
                "width": 640,
                "height": 420,
                "allow_edits": True,
                "allowed_edit_paths": ["app.py"],
                "file_checks": [
                    {
                        "name": "invoice_json_fixed",
                        "path": "invoice.json",
                        "json_equals": {"code": "INV-42", "status": "OK"},
                    }
                ],
                "stdout_checks": [
                    {"name": "stdout_ok", "contains": "EXPORTED:INV-42:OK"},
                ],
            },
        }

        with DesktopUiLoopEnv(row, max_turns=10) as env:
            # Step 1-3: Drive buggy app -> observe broken invoice.json
            env.step(format_tool_call("ui.click", {"x": 200, "y": 102}))
            env.step(format_tool_call("ui.type", {"text": "INV-42"}))
            s3 = env.step(format_tool_call("ui.click", {"x": 120, "y": 164}))
            self.assertTrue(s3.tool_result["ok"])
            self.assertIn("EXPORTED:24-VNI:BROKEN", s3.tool_result["stdout_tail"])

            # Step 4: Read buggy app.py
            s4 = env.step(format_tool_call("repo.read", {"path": "app.py"}))
            self.assertTrue(s4.tool_result["ok"])
            self.assertIn("raw[::-1]", s4.tool_result["content"])

            # Step 5: Patch app.py surgically
            s5 = env.step(
                format_tool_call(
                    "repo.edit",
                    {
                        "edits": [
                            {"path": "app.py", "old_str": "return raw[::-1]", "new_str": "return raw.upper()"},
                            {"path": "app.py", "old_str": '"status": "BROKEN"', "new_str": '"status": "OK"'},
                        ]
                    },
                )
            )
            self.assertTrue(s5.tool_result["ok"], msg=s5.tool_result)

            # Step 6: Relaunch desktop app inside Xvfb
            s6 = env.step(format_tool_call("ui.relaunch", {}))
            self.assertTrue(s6.tool_result["ok"], msg=s6.tool_result)
            _assert_non_blank_png(self, _extract_image_from_msg(s6.observation_message))

            # Step 7-9: Re-drive patched app (click entry, type, click Export button)
            env.step(format_tool_call("ui.click", {"x": 200, "y": 102}))
            env.step(format_tool_call("ui.type", {"text": "inv-42"}))
            s9 = env.step(format_tool_call("ui.click", {"x": 120, "y": 164}))
            self.assertTrue(s9.tool_result["ok"])
            self.assertIn("EXPORTED:INV-42:OK", s9.tool_result["stdout_tail"])

            # Step 10: Final submission passes!
            sf = env.step("Patched format_code and export status in app.py, relaunched, and verified invoice.json.")
            self.assertTrue(sf.done)
            self.assertTrue(sf.passed, msg=sf.metrics)
            self.assertEqual(sf.reward, 1.0)
            self.assertEqual(sf.metrics["edited_files"], ["app.py"])

    def test_5_missing_target_png_fails_explicitly(self) -> None:
        row = {
            "id": "missing_target_png_browser_check",
            "goal": "Check missing target_png is never silently skipped.",
            "workspace_files": {"index.html": _BUGGY_CALC_HTML, "app.js": _BUGGY_CALC_JS},
            "verifier": {
                "kind": "browser_ui_drive",
                "width": 640,
                "height": 420,
                "target_png": "runs/nonexistent/definitely_missing_target.png",
                "dom_checks": [{"name": "has_btn", "selector": "#apply-btn", "exists": True}],
            },
        }
        with BrowserUiLoopEnv(row, max_turns=2) as env:
            sf = env.step("Done.")
            self.assertFalse(sf.passed)
            self.assertLess(sf.reward, 1.0)
            self.assertFalse(sf.metrics["checks"].get("visual_ssim", True))
            self.assertTrue(any("missing_target_png" in e for e in sf.metrics.get("errors", [])))

    def test_6_cross_turn_network_response_and_row_250_sqlite_update_deltas(self) -> None:
        import sqlite3

        row = {
            "id": "ui_telemetry_cross_turn_and_row250",
            "goal": "Verify cross-turn HTTP response events and row-250 SQLite in-place updates are never dropped.",
            "workspace_files": {"index.html": _BUGGY_CALC_HTML, "app.js": _BUGGY_CALC_JS},
            "verifier": {
                "kind": "browser_ui_drive",
                "width": 640,
                "height": 420,
                "dom_checks": [{"name": "has_btn", "selector": "#apply-btn", "exists": True}],
            },
        }
        with BrowserUiLoopEnv(row, max_turns=4) as env:
            # Seed a SQLite DB with 300 rows and take baseline snapshot
            db_path = env.workspace_dir / "app.db"
            conn = sqlite3.connect(str(db_path))
            conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, val TEXT)")
            conn.executemany("INSERT INTO items (id, val) VALUES (?, ?)", [(i, f"v{i}") for i in range(1, 301)])
            conn.commit()
            conn.close()
            _ = env._capture_sqlite_delta()

            # Simulate Turn 1 request start
            env._last_net_idx = len(env.network_events)
            env._on_cdp_event({
                "method": "Network.requestWillBeSent",
                "params": {
                    "requestId": "req-async-1",
                    "request": {"method": "POST", "url": "http://127.0.0.1/api/save"},
                },
            })
            turn1_net = list(env.network_events[env._last_net_idx :])
            env._last_net_idx = len(env.network_events)
            self.assertEqual(len(turn1_net), 1)
            self.assertEqual(turn1_net[0]["event"], "request")
            self.assertIsNone(turn1_net[0]["status"])

            # Deliver HTTP response AFTER Turn 1 snapshot -> Turn 2 MUST observe it!
            env._on_cdp_event({
                "method": "Network.responseReceived",
                "params": {
                    "requestId": "req-async-1",
                    "response": {"url": "http://127.0.0.1/api/save", "status": 201},
                },
            })
            turn2_net = list(env.network_events[env._last_net_idx :])
            env._last_net_idx = len(env.network_events)
            self.assertEqual(len(turn2_net), 1)
            self.assertEqual(turn2_net[0]["event"], "response")
            self.assertEqual(turn2_net[0]["status"], 201)
            self.assertEqual(turn2_net[0]["method"], "POST")

            # Mutate row 250 in-place (unchanged row count = 300!) -> _capture_sqlite_delta MUST detect it!
            conn = sqlite3.connect(str(db_path))
            conn.execute("UPDATE items SET val = 'UPDATED_250' WHERE id = 250")
            conn.commit()
            conn.close()
            db_delta = env._capture_sqlite_delta()
            self.assertIn("app.db", db_delta)
            self.assertIn("items", db_delta["app.db"])
            self.assertTrue(db_delta["app.db"]["items"]["rows_changed"])

    def test_7_ui_launchers_sanitize_parent_env_credentials(self) -> None:
        sentinel_key = "TINKER_TEST_SECRET_SENTINEL"
        prev_val = os.environ.get(sentinel_key)
        os.environ[sentinel_key] = "super-secret-worker-cred"
        try:
            # 1. DesktopUiLoopEnv must NOT pass parent secret env vars to launched app
            desk_app = (
                "import json, os, tkinter as tk\n"
                "from pathlib import Path\n"
                "Path('env_dump.json').write_text(json.dumps({\n"
                f"    'has_sentinel': {sentinel_key!r} in os.environ,\n"
                "    'home': os.environ.get('HOME', ''),\n"
                "}))\n"
                "root = tk.Tk(); root.title('EnvCheck'); root.geometry('240x160+0+0'); root.mainloop()\n"
            )
            desk_row = {
                "id": "desktop_env_sanitize_test",
                "goal": "Check sanitized env.",
                "workspace_files": {"app.py": desk_app},
                "verifier": {
                    "kind": "desktop_ui_drive",
                    "cmd": [sys.executable, "app.py"],
                    "width": 320,
                    "height": 240,
                    "file_checks": [{"name": "env_clean", "path": "env_dump.json", "exists": True}],
                },
            }
            with DesktopUiLoopEnv(desk_row, max_turns=2) as denv:
                dump = json.loads((denv.workspace_dir / "env_dump.json").read_text(encoding="utf-8"))
                self.assertFalse(dump["has_sentinel"], "DesktopUiLoopEnv leaked parent credential env var!")
                self.assertNotEqual(dump["home"], os.environ.get("HOME", ""))

            # 2. BrowserUiLoopEnv custom server_cmd must NOT inherit parent secret env vars
            srv_py = (
                "import http.server, json, os\n"
                "class H(http.server.BaseHTTPRequestHandler):\n"
                "    def do_GET(self):\n"
                "        body = json.dumps({'has_sentinel': " + repr(sentinel_key) + " in os.environ}).encode()\n"
                "        self.send_response(200); self.send_header('Content-Type','text/html'); self.end_headers()\n"
                "        self.wfile.write(b'<html><body><div id=\"out\">' + body + b'</div></body></html>')\n"
                "    def log_message(self, *a): pass\n"
                "http.server.HTTPServer(('127.0.0.1', int(os.environ['PORT'])), H).serve_forever()\n"
            )
            brow_row = {
                "id": "browser_server_env_sanitize_test",
                "goal": "Check sanitized browser backend env.",
                "workspace_files": {"server.py": srv_py},
                "verifier": {
                    "kind": "browser_ui_drive",
                    "width": 480,
                    "height": 320,
                    "server_cmd": [sys.executable, "server.py"],
                    "dom_checks": [{"name": "no_secret", "selector": "#out", "text_contains": '"has_sentinel": false'}],
                },
            }
            with BrowserUiLoopEnv(brow_row, max_turns=2) as benv:
                sf = benv.step("Verified backend env is sanitized.")
                self.assertTrue(sf.passed, msg=f"Browser backend leaked parent env var: {sf.metrics}")
        finally:
            if prev_val is None:
                os.environ.pop(sentinel_key, None)
            else:
                os.environ[sentinel_key] = prev_val


if __name__ == "__main__":
    unittest.main()
