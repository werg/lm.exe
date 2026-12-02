#!/usr/bin/env python3
"""Unit & Live Integration Tests for `ui_capture.py` and Wave 42 (`runs/wave42-browser-desktop-ui/`).

Tests:
  1. `training/tinker_multimodal/ui_capture.py` primitives (bounded PNG persistence,
     SQLite snapshot/diff, strace file-effect parsing, gz_b64 packing).
  2. Live `record_browser_ui_episode`, `record_desktop_ui_episode`, and
     `build_ui_debug_counterfactual` (proving FAIL on buggy & PASS on gold).
  3. Wave 42 dataset invariants: self-contained (zero `/tmp/wave42*` clones),
     `audit.json` passed & `zero_leaks=true`, permissive OSS licenses only,
     strict disjointness against ALL `runs/**/*.jsonl` by repo slug + commit SHA,
     100% persisted non-blank PNGs hydratable via `hydrate_multimodal_messages`,
     `TmlV0Renderer` 65K multimodal dry-run passed, and live `verify_wave42_prediction`
     across all 4 tracks (gold pass + negative rejection + zero leaked processes).
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from typing import Any
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.multimodal_stage17 import hydrate_multimodal_messages  # noqa: E402
from tinker_multimodal.ui_capture import (  # noqa: E402
    BROWSER_UI_SCHEMA,
    DESKTOP_UI_SCHEMA,
    build_ui_debug_counterfactual,
    decode_workspace_files_gz_b64,
    diff_sqlite_snapshots,
    encode_workspace_files_gz_b64,
    parse_strace_file_effects,
    persist_bounded_png,
    record_browser_ui_episode,
    record_desktop_ui_episode,
    replay_ui_episode,
    snapshot_sqlite_dbs,
)
from wave42_browser_desktop_ui import (  # noqa: E402
    ALL_TRACKS,
    AUDIT_PATH,
    CLONE_ROOT,
    EVAL_PATH,
    MAX_CTX_TOKENS,
    PERMISSIVE_LICENSES,
    SCREENSHOTS_DIR,
    TRACK_BROWSER_DEBUG,
    TRACK_BROWSER_DRIVE,
    TRACK_DESKTOP_DEBUG,
    TRACK_DESKTOP_DRIVE,
    TRAIN_PATH,
    _count_live_ui_procs,
    audit_sft_hygiene,
    cleanup_invocation_tmp,
    make_negative_prediction,
    norm_commit,
    norm_repo,
    publish_staging_dir,
    scan_all_runs_repos_and_commits,
    verify_wave42_prediction,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


class TestUiCapturePrimitives(unittest.TestCase):
    def test_workspace_gz_b64_roundtrip(self) -> None:
        files = {"index.html": "<h1>Hello</h1>", "src/app.js": "console.log(42);"}
        encoded = encode_workspace_files_gz_b64(files)
        decoded = decode_workspace_files_gz_b64(encoded)
        self.assertEqual(decoded, files)

    def test_persist_bounded_png_downscales_and_validates(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_png_") as td:
            td_p = Path(td)
            src = td_p / "big.png"
            dst = td_p / "bounded.png"
            arr = np.zeros((900, 1600, 3), dtype=np.uint8)
            arr[100:800, 200:1400] = (40, 140, 220)
            Image.fromarray(arr).save(src)

            info = persist_bounded_png(src, dst, max_width=800, max_height=600)
            self.assertTrue(dst.is_file())
            self.assertLessEqual(info["width"], 800)
            self.assertLessEqual(info["height"], 600)
            self.assertTrue(info["non_blank"])
            self.assertGreater(info["bytes"], 500)
            self.assertEqual(len(info["sha256_16"]), 16)

    def test_sqlite_snapshot_and_diff_300_rows_and_schema_ddl(self) -> None:
        """Point 5B regression test: 300-row update at row 250 + UNIQUE index DDL drop/create."""
        with tempfile.TemporaryDirectory(prefix="test_sql_") as td:
            ws = Path(td)
            db_p = ws / "app.db"
            conn = sqlite3.connect(str(db_p))
            conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, code TEXT, name TEXT)")
            conn.executemany(
                "INSERT INTO items (id, code, name) VALUES (?, ?, ?)",
                [(i, f"C{i:04d}", f"widget_{i}") for i in range(1, 301)],
            )
            conn.commit()
            conn.close()

            snap0 = snapshot_sqlite_dbs(ws)
            self.assertIn("app.db", snap0)
            self.assertEqual(snap0["app.db"]["tables"]["items"]["row_count"], 300)

            # Mutate ONLY row 250 (well beyond the old 200-row truncation cap!)
            conn = sqlite3.connect(str(db_p))
            conn.execute("UPDATE items SET name = 'mutated_row_250' WHERE id = 250")
            conn.commit()
            conn.close()

            snap1 = snapshot_sqlite_dbs(ws)
            delta1 = diff_sqlite_snapshots(snap0, snap1)
            self.assertIn("app.db", delta1, "Updating row 250 of 300 MUST produce non-empty db_delta")
            t_delta = delta1["app.db"]["tables"]["items"]
            self.assertEqual(t_delta["before_count"], 300)
            self.assertEqual(t_delta["after_count"], 300)
            self.assertNotEqual(t_delta["before_rows_sha256"], t_delta["after_rows_sha256"])

            # Create and then drop a UNIQUE index -> must produce non-empty schema DDL delta!
            conn = sqlite3.connect(str(db_p))
            conn.execute("CREATE UNIQUE INDEX idx_items_code ON items(code)")
            conn.commit()
            conn.close()

            snap2 = snapshot_sqlite_dbs(ws)
            delta2 = diff_sqlite_snapshots(snap1, snap2)
            self.assertIn("app.db", delta2)
            self.assertTrue(delta2["app.db"]["schema_changed"])
            self.assertTrue(
                any(o["name"] == "idx_items_code" for o in delta2["app.db"]["schema_diff"]["added"])
            )

            conn = sqlite3.connect(str(db_p))
            conn.execute("DROP INDEX idx_items_code")
            conn.commit()
            conn.close()

            snap3 = snapshot_sqlite_dbs(ws)
            delta3 = diff_sqlite_snapshots(snap2, snap3)
            self.assertIn("app.db", delta3)
            self.assertTrue(delta3["app.db"]["schema_changed"])
            self.assertTrue(
                any(o["name"] == "idx_items_code" for o in delta3["app.db"]["schema_diff"]["removed"])
            )

    def test_cross_turn_async_http_response_delivery_immutable_events(self) -> None:
        """Regression test: delayed fetch() spans Turn 1 (request) -> Turn 2 (immutable response)."""
        import copy as _copy
        from tinker_multimodal.ui_interaction_env import BrowserUiLoopEnv, format_tool_call

        server_py = r'''
import json, os, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

INDEX_HTML = """<!doctype html><html><body>
<button id="go">Fetch Async</button>
<div id="status">idle</div>
<script>
document.getElementById("go").addEventListener("click", () => {
  document.getElementById("status").textContent = "loading";
  fetch("/api/delayed").then(r => r.json()).then(d => {
    document.getElementById("status").textContent = "done:" + d.value;
  });
});
</script></body></html>"""

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): return
    def do_GET(self):
        if self.path == "/api/delayed":
            time.sleep(0.35)
            body = json.dumps({"value": 42}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            body = INDEX_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

ThreadingHTTPServer(("127.0.0.1", int(os.environ["PORT"])), H).serve_forever()
'''
        row = {
            "id": "async_http_regression",
            "goal": "Trigger async fetch and observe cross-turn HTTP response.",
            "verifier": {
                "kind": "browser_ui_drive",
                "workspace_files": {"server.py": server_py},
                "server_cmd": [sys.executable, "server.py"],
                "entry_path": "",
                "width": 640,
                "height": 480,
                "dom_checks": [{"name": "done_42", "selector": "#status", "text_equals": "done:42"}],
            },
        }
        with BrowserUiLoopEnv(row, max_turns=5) as env:
            s1 = env.step(format_tool_call("ui.click", {"selector": "#go"}))
            t1_net_snapshot = _copy.deepcopy(s1.tool_result.get("network_delta") or [])
            # Wait long enough for the 350ms server response to finish, then poll on Turn 2
            import time as _time
            _time.sleep(0.45)
            s2 = env.step(format_tool_call("ui.eval_a11y", {}))
            t2_net = s2.tool_result.get("network_delta") or []

            # Turn 1 events must NOT have been mutated in place when Turn 2 response arrived
            self.assertEqual(s1.tool_result.get("network_delta"), t1_net_snapshot)
            all_net = list(t1_net_snapshot) + list(t2_net)
            self.assertTrue(
                any("/api/delayed" in str(ev.get("url", "")) and ev.get("status") == 200 for ev in all_net),
                f"Expected /api/delayed 200 response across turns, got t1={t1_net_snapshot} t2={t2_net}",
            )
            fin = env.step("Observed async response done:42.")
            self.assertTrue(fin.passed)

    def test_parse_strace_file_effects_scoped_to_workspace(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_strace_") as td:
            root = Path(td)
            ws = root / "workspace"
            ws.mkdir()
            log_p = root / "app.strace"
            log_p.write_text(
                "\n".join([
                    f'1234 openat(AT_FDCWD, "{ws}/tasks.db", O_RDWR|O_CREAT, 0644) = 5',
                    f'1234 openat(AT_FDCWD, "{ws}/.tk_a11y.json", O_WRONLY|O_CREAT, 0644) = 6',
                    '1234 openat(AT_FDCWD, "/usr/lib/python3.14/os.py", O_RDONLY) = 7',
                    '1234 renameat2(AT_FDCWD, "tasks.tmp", AT_FDCWD, "tasks.txt", 0) = 0',
                ]) + "\n",
                encoding="utf-8",
            )
            events, offset = parse_strace_file_effects(log_p, ws, start_offset=0)
            self.assertGreater(offset, 0)
            paths = [e["path"] for e in events]
            self.assertIn("tasks.db", paths)
            self.assertIn("tasks.tmp", paths)
            self.assertNotIn(".tk_a11y.json", paths)
            self.assertTrue(all(not p.startswith("/usr") for p in paths))


class TestWave42BrowserDesktopUiDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_rows = _load_jsonl(TRAIN_PATH)
        cls.eval_rows = _load_jsonl(EVAL_PATH)
        cls.all_rows = cls.train_rows + cls.eval_rows
        cls.audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))

    def test_self_contained_no_tmp_clones(self) -> None:
        self.assertFalse(
            CLONE_ROOT.exists(),
            f"Temporary clone dir {CLONE_ROOT} must be removed before final tests!",
        )
        leftover = list(Path("/tmp").glob("wave42*"))
        self.assertEqual(leftover, [], f"Found leftover /tmp/wave42* paths: {leftover}")

    def test_audit_passed_zero_leaks_and_tml_v0_dry_run(self) -> None:
        self.assertTrue(self.audit["passed"], f"audit.json did not pass: {self.audit}")
        self.assertTrue(self.audit["zero_leaks"], "audit.json must report zero_leaks=true")
        self.assertEqual(self.audit["synthetic_thinking_rows"], 0)
        self.assertEqual(self.audit["skipped_build_errors"], [])
        self.assertTrue(self.audit["process_hygiene"]["zero_leaked_processes"])

        ver = self.audit["verification"]
        self.assertEqual(ver["gold_pass_rate"], 1.0)
        self.assertEqual(ver["gold_passed"], len(self.all_rows))
        self.assertEqual(ver["gold_failures"], [])
        self.assertEqual(ver["negative_rejection_rate"], 1.0)
        self.assertEqual(ver["negative_rejected"], len(self.all_rows))
        self.assertEqual(ver["negative_leaks"], [])

        ov = self.audit["overlap"]
        self.assertTrue(ov["zero_leaks"])
        for k in (
            "train_eval_internal_overlap",
            "train_eval_commit_overlap",
            "browser_desktop_repo_overlap",
            "external_eval_bench_overlap",
            "external_all_runs_overlap",
            "external_eval_commit_overlap",
            "external_all_commit_overlap",
        ):
            self.assertEqual(ov[k], [], f"Non-empty overlap in {k}: {ov[k]}")

        dry = self.audit["tml_v0_dry_run"]
        self.assertTrue(dry["passed"], f"TmlV0Renderer 65K multimodal dry-run failed: {dry}")
        self.assertLessEqual(int(dry["overall_max_tokens"]), MAX_CTX_TOKENS)
        self.assertGreater(int(dry["total_images_hydrated"]), len(self.all_rows) * 2)

    def test_balanced_track_counts_and_repo_coverage(self) -> None:
        self.assertGreaterEqual(len(self.train_rows), 58)
        self.assertLessEqual(len(self.train_rows), 85)
        self.assertGreaterEqual(len(self.eval_rows), 16)
        self.assertLessEqual(len(self.eval_rows), 24)

        ids = [r["id"] for r in self.all_rows]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate episode IDs found")

        for trk in ALL_TRACKS:
            n_tr = sum(1 for r in self.train_rows if r["track"] == trk)
            n_ev = sum(1 for r in self.eval_rows if r["track"] == trk)
            self.assertGreaterEqual(n_tr, 6, f"Too few train rows for {trk}: {n_tr}")
            self.assertGreaterEqual(n_ev, 3, f"Too few eval rows for {trk}: {n_ev}")

    def test_permissive_licenses_and_disjoint_splits(self) -> None:
        tr_repos: set[str] = set()
        ev_repos: set[str] = set()
        br_repos: set[str] = set()
        dk_repos: set[str] = set()

        for r in self.all_rows:
            meta = r["metadata"]
            self.assertTrue(meta.get("realOss"), f"realOss must be True on {r['id']}")
            repo = norm_repo(meta.get("oss_repo"))
            lic = str(meta.get("oss_license") or "")
            sha = norm_commit(meta.get("oss_commit"))
            self.assertTrue(repo, f"Missing oss_repo on {r['id']}")
            self.assertIn(lic, PERMISSIVE_LICENSES, f"Non-permissive license {lic} on {repo}")
            self.assertNotIn("GPL", lic.upper())
            self.assertGreaterEqual(len(sha), 7, f"Missing oss_commit on {r['id']}")

            if r["split"] == "train":
                tr_repos.add(repo)
            else:
                ev_repos.add(repo)
            if r["track"].startswith("wave42-browser"):
                self.assertEqual(r["schema"], BROWSER_UI_SCHEMA)
                br_repos.add(repo)
            else:
                self.assertEqual(r["schema"], DESKTOP_UI_SCHEMA)
                dk_repos.add(repo)

        self.assertEqual(tr_repos & ev_repos, set(), "Train/eval repo overlap!")
        self.assertEqual(br_repos & dk_repos, set(), "Browser/desktop repo overlap!")
        self.assertGreaterEqual(len(tr_repos | ev_repos), 20)
        self.assertLessEqual(len(tr_repos | ev_repos), 30)

    def test_live_zero_overlap_against_all_runs(self) -> None:
        eval_r_ext, all_r_ext, eval_c_ext, all_c_ext, stats = scan_all_runs_repos_and_commits()
        self.assertGreaterEqual(stats["jsonlFilesScanned"], 100)

        all_r = {norm_repo(r["metadata"]["oss_repo"]) for r in self.all_rows}
        all_c = {norm_commit(r["metadata"]["oss_commit"]) for r in self.all_rows}
        self.assertEqual(all_r & eval_r_ext, set())
        self.assertEqual(all_r & all_r_ext, set())
        self.assertEqual(all_c & eval_c_ext, set())
        self.assertEqual(all_c & all_c_ext, set())

    def test_sft_hygiene_persisted_screenshots_and_hydration(self) -> None:
        hyg = audit_sft_hygiene(self.all_rows)
        self.assertTrue(hyg["passed"], f"SFT hygiene failed: {hyg}")
        self.assertEqual(hyg["synthetic_thinking_rows"], 0)
        self.assertEqual(hyg["missing_images"], [])

        # Hydrate a representative sample across all 4 tracks with hydrate_multimodal_messages
        seen_tracks: set[str] = set()
        for r in self.all_rows:
            self.assertGreaterEqual(len(r.get("recorded_steps") or []), 1)
            self.assertGreaterEqual(len(r.get("image_paths") or []), 2)
            for p_str in r["image_paths"]:
                self.assertTrue(p_str.startswith("runs/wave42-browser-desktop-ui/screenshots/"))
                abs_p = REPO_ROOT / p_str
                self.assertTrue(abs_p.is_file() and abs_p.stat().st_size > 500)

            if r["track"].endswith("-debug"):
                cp = (r.get("metadata") or {}).get("counterfactual_proof") or {}
                self.assertTrue(cp.get("buggy_failed"), f"Missing counterfactual buggy_failed on {r['id']}")

            if r["track"] not in seen_tracks:
                seen_tracks.add(r["track"])
                hydrated = hydrate_multimodal_messages(r["messages"], repo_root=REPO_ROOT, training=True)
                pil_count = sum(
                    1
                    for m in hydrated
                    if isinstance(m.get("content"), list)
                    for blk in m["content"]
                    if isinstance(blk, dict) and blk.get("type") == "image" and isinstance(blk.get("image"), Image.Image)
                )
                self.assertGreaterEqual(pil_count, 2)

        self.assertEqual(seen_tracks, set(ALL_TRACKS))

    def test_live_verify_wave42_prediction_all_4_tracks_and_zero_leaked_procs(self) -> None:
        procs_before = _count_live_ui_procs()
        samples_by_track: dict[str, dict[str, Any]] = {}
        for r in self.eval_rows:
            if r["track"] not in samples_by_track:
                samples_by_track[r["track"]] = r
        self.assertEqual(set(samples_by_track.keys()), set(ALL_TRACKS))

        for trk, row in samples_by_track.items():
            gres = verify_wave42_prediction(row, pred_text=None)
            self.assertTrue(gres["passed"], f"Live gold replay failed for {trk} ({row['id']}): {gres}")
            self.assertGreaterEqual(gres["reward"], 0.99)

            neg = make_negative_prediction(row)
            nres = verify_wave42_prediction(row, pred_text=neg)
            self.assertFalse(nres["passed"], f"Negative prediction leaked on {trk} ({row['id']}): {nres}")

        procs_after = _count_live_ui_procs()
        self.assertLessEqual(procs_after["google_chrome"], procs_before["google_chrome"])
        self.assertLessEqual(procs_after["xvfb"], procs_before["xvfb"])

    def test_live_recorder_and_counterfactual_apis_on_real_oss_workspaces(self) -> None:
        """Exercise `record_browser_ui_episode`, `record_desktop_ui_episode`, and `build_ui_debug_counterfactual`."""
        br_row = next(r for r in self.eval_rows if r["track"] == TRACK_BROWSER_DRIVE)
        dk_row = next(r for r in self.eval_rows if r["track"] == TRACK_DESKTOP_DRIVE and "miles" in r["id"])
        br_ws = decode_workspace_files_gz_b64(br_row["verifier"]["workspace_files_gz_b64"])
        dk_ws = decode_workspace_files_gz_b64(dk_row["verifier"]["workspace_files_gz_b64"])

        with tempfile.TemporaryDirectory(prefix="test_uic_rec_") as td:
            shot_dir = Path(td) / "shots"
            br_actions = [s["action"] for s in br_row["recorded_steps"]]
            rec_br = record_browser_ui_episode(
                episode_id="unit_rec_br",
                goal=br_row["goal"],
                workspace_files=br_ws,
                verifier={k: v for k, v in br_row["verifier"].items() if k != "workspace_files_gz_b64"},
                actions=br_actions,
                final_answer="Verified browser live recording.",
                screenshots_dir=shot_dir,
                verify_replay=True,
            )
            self.assertTrue(rec_br["metadata"]["replay_verified"])
            self.assertGreaterEqual(len(rec_br["recorded_steps"]), 1)
            self.assertIn("dom_aria_delta", rec_br["recorded_steps"][0])
            self.assertIn("localStorage_delta", rec_br["recorded_steps"][0])
            self.assertIn("network_events", rec_br["recorded_steps"][0])

            dk_actions = [s["xdotool_action"] for s in dk_row["recorded_steps"]]
            rec_dk = record_desktop_ui_episode(
                episode_id="unit_rec_dk",
                goal=dk_row["goal"],
                workspace_files=dk_ws,
                verifier={k: v for k, v in dk_row["verifier"].items() if k != "workspace_files_gz_b64"},
                actions=dk_actions,
                final_answer="Verified desktop live recording.",
                screenshots_dir=shot_dir,
                enable_strace=True,
                verify_replay=True,
            )
            self.assertTrue(rec_dk["metadata"]["replay_verified"])
            self.assertGreaterEqual(len(rec_dk["recorded_steps"]), 1)
            self.assertIn("window_geometry", rec_dk["recorded_steps"][0])
            self.assertIn("workspace_fs_db_delta", rec_dk["recorded_steps"][0])

            dbg_dk = build_ui_debug_counterfactual(
                episode_id="unit_dbg_dk",
                mode="desktop",
                goal="Fix inverted miles-to-km conversion.",
                gold_workspace_files=dk_ws,
                bug_mutations=[
                    {
                        "path": "main.py",
                        "old_str": "    km    = miles * 1.609",
                        "new_str": "    km    = miles / 1.609",
                        "description": "Divides instead of multiplying by 1.609",
                    }
                ],
                verifier={k: v for k, v in dk_row["verifier"].items() if k != "workspace_files_gz_b64"},
                drive_actions=dk_actions,
                final_answer="Fixed miles_to_km() formula and verified conversion.",
                screenshots_dir=shot_dir,
                enable_strace=True,
                verify_replay=True,
            )
            self.assertTrue(dbg_dk["metadata"]["counterfactual_proof"]["buggy_failed"])
            self.assertTrue(dbg_dk["metadata"]["replay_verified"])

    def test_replay_history_verification_point_5c(self) -> None:
        """Point 5C regression test: replay_ui_episode checks recorded network & SQLite history."""
        import copy as _copy

        # 1. Browser row with recorded fetch('questions.json') network transition
        net_row = next(
            r for r in self.train_rows
            if r["track"] == TRACK_BROWSER_DRIVE and "play_fetch_questions" in r["id"]
        )
        res_ok = replay_ui_episode(net_row, check_history=True)
        self.assertTrue(res_ok["passed"], f"Expected network history replay pass: {res_ok}")
        self.assertTrue(res_ok["history_checked"])
        self.assertTrue(res_ok["history_matches"])

        # Inject a phantom un-observed HTTP endpoint -> check_history=True MUST fail!
        tampered = _copy.deepcopy(net_row)
        tampered["recorded_steps"][0]["network_events"].append(
            {"type": "response", "url": "http://127.0.0.1:9999/api/phantom", "status": 201}
        )
        res_bad = replay_ui_episode(tampered, check_history=True)
        self.assertTrue(res_bad["history_checked"])
        self.assertFalse(res_bad["history_matches"])
        self.assertFalse(res_bad["passed"])

        # 2. Desktop row with recorded SQLite DB mutation
        db_row = next(
            r for r in self.train_rows
            if r["track"] == TRACK_DESKTOP_DRIVE and "add_student_sqlite" in r["id"]
        )
        res_db = replay_ui_episode(db_row, check_history=True)
        self.assertTrue(res_db["passed"], f"Expected SQLite history replay pass: {res_db}")
        self.assertTrue(res_db["history_checked"])
        self.assertTrue(res_db["history_matches"])

    def test_point5_strict_max_turns_enforcement_and_verifier_budget(self) -> None:
        """Point 5 regression test: explicit max_turns=5 on an >=8-turn trajectory MUST fail at 5 turns."""
        # Every Wave 42 row must declare verifier['max_turns'] >= max(len(assistant_turns) + 1, 6)
        for r in self.all_rows:
            n_asst = sum(1 for m in r["messages"] if m.get("role") == "assistant")
            v_max = int((r.get("verifier") or {}).get("max_turns") or 0)
            self.assertGreaterEqual(
                v_max,
                max(n_asst + 1, 6),
                f"Row {r['id']} verifier.max_turns={v_max} < max({n_asst}+1, 6)",
            )

        long_row = next(
            r for r in self.train_rows
            if r["track"] == TRACK_BROWSER_DEBUG
            and sum(1 for m in r["messages"] if m.get("role") == "assistant") >= 8
        )
        # Full replay passes with its declared verifier.max_turns
        res_full = replay_ui_episode(long_row, check_history=True)
        self.assertTrue(res_full["passed"], f"Expected full replay pass: {res_full}")

        # Explicit caller cap max_turns=5 MUST be strictly honored and fail!
        res_capped = replay_ui_episode(long_row, max_turns=5, check_history=False)
        self.assertFalse(res_capped["passed"], "Explicit max_turns=5 on >=8-turn trajectory MUST fail")
        self.assertEqual(res_capped["turns_executed"], 5)
        self.assertFalse(res_capped["submitted_final"])

    def test_point6_atomic_staging_and_invocation_scoped_tmp_cleanup(self) -> None:
        """Point 6 regression test: atomic swap & invocation-scoped tmp cleanup never clobbers siblings."""
        with tempfile.TemporaryDirectory(prefix="test_pt6_") as td:
            td_p = Path(td)
            # 1. Invocation-scoped tmp cleanup leaves concurrent sibling intact
            inv_a = td_p / "wave42_run_a"
            inv_b = td_p / "wave42_run_b"
            (inv_a / "clones").mkdir(parents=True)
            (inv_b / "clones").mkdir(parents=True)
            (inv_b / "clones" / "marker.txt").write_text("concurrent_run", encoding="utf-8")

            self.assertTrue(cleanup_invocation_tmp(inv_a))
            self.assertFalse(inv_a.exists())
            self.assertTrue((inv_b / "clones" / "marker.txt").is_file())

            # 2. Atomic staging publication swaps screenshots + JSONLs cleanly
            out_dir = td_p / "published"
            (out_dir / "screenshots").mkdir(parents=True)
            (out_dir / "screenshots" / "old.png").write_bytes(b"old")
            (out_dir / "train.jsonl").write_text("old_train\n", encoding="utf-8")

            stage_dir = out_dir / ".staging_test"
            (stage_dir / "screenshots").mkdir(parents=True)
            (stage_dir / "screenshots" / "new.png").write_bytes(b"new")
            (stage_dir / "train.jsonl").write_text("new_train\n", encoding="utf-8")
            (stage_dir / "eval.jsonl").write_text("new_eval\n", encoding="utf-8")
            (stage_dir / "audit.json").write_text('{"passed": true}\n', encoding="utf-8")

            publish_staging_dir(stage_dir, out_dir)
            self.assertFalse(stage_dir.exists())
            self.assertTrue((out_dir / "screenshots" / "new.png").is_file())
            self.assertFalse((out_dir / "screenshots" / "old.png").exists())
            self.assertEqual((out_dir / "train.jsonl").read_text(encoding="utf-8"), "new_train\n")
            self.assertEqual((out_dir / "eval.jsonl").read_text(encoding="utf-8"), "new_eval\n")
            self.assertEqual(json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))["passed"], True)


if __name__ == "__main__":
    unittest.main()
