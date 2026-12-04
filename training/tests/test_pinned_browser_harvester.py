"""Integration check using the production recorder on a pinned upstream worker."""

import importlib.util
import json
from pathlib import Path
import subprocess
import threading
import unittest

from tinker_multilang.reactive import ReactiveSession

ROOT = Path(__file__).resolve().parents[2]


def children():
    def visit(pid):
        result = set()
        try:
            tasks = list(Path(f"/proc/{pid}/task").iterdir())
        except FileNotFoundError:
            return result
        for task in tasks:
            try:
                ids = (task / "children").read_text().split()
            except FileNotFoundError:
                continue
            for child in map(int, ids):
                if child not in result:
                    result.add(child)
                    result.update(visit(child))
        return result

    import os

    return visit(os.getpid())


class PinnedBrowserHarvesterTest(unittest.TestCase):
    def test_worker_replay_source_and_cleanup(self):
        repo = ROOT / "runs/wave52-sources/dom-examples"
        if not (repo / ".git").exists():
            self.skipTest(
                "requires pinned mdn/dom-examples checkout from the browser catalog"
            )
        spec = next(
            s
            for s in map(
                json.loads, (ROOT / "catalog/browser-exec-journeys.jsonl").open()
            )
            if s["id"] == "w52c-mdn-0"
        )
        self.assertEqual(
            subprocess.check_output(
                ["git", "-C", repo, "rev-parse", "HEAD"], text=True
            ).strip(),
            spec["commit"],
        )
        module = importlib.util.spec_from_file_location(
            "recorder", ROOT / "tools/harvest-playwright-browser-exec.py"
        )
        recorder = importlib.util.module_from_spec(module)
        module.loader.exec_module(recorder)
        before = children()
        threads = set(threading.enumerate())
        folder = repo / spec["subdir"]
        with recorder.sync_playwright() as pw, pw.chromium.launch(
            executable_path="/usr/bin/google-chrome"
        ) as chrome:
            row = recorder.checked_row(chrome, folder, spec)
            pid_data = chrome.new_browser_cdp_session().send(
                "SystemInfo.getProcessInfo"
            )
            pids = {p["id"] for p in pid_data["processInfo"]}
        self.assertFalse(children() - before)
        self.assertFalse(set(threading.enumerate()) - threads)
        for pid in pids:
            stat = Path(f"/proc/{pid}/stat")
            self.assertFalse(
                stat.exists() and stat.read_text().split(") ")[1][0] != "Z"
            )
        session = ReactiveSession(row["task"])
        try:
            for path, text in row["task"]["files"].items():
                action = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "read",
                            "function": {
                                "name": "code.load",
                                "arguments": json.dumps(
                                    {"arguments": [{"path": "src://" + path}]}
                                ),
                            },
                        }
                    ],
                }
                msg = session.step(action)["messages"][0]
                result = json.loads(msg["content"])["value"][0]
                self.assertEqual(
                    result["content"], (folder / path).read_bytes().decode()
                )
        finally:
            session.close()
