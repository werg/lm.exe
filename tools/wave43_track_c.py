#!/usr/bin/env python3
"""Track 43C — Fossil Cross-Interface CLI + Live Browser UI + Two Local SQLite Repos + HTTP Sync.

Uses real `fossil` (v2.28), real headless Chrome CDP (`BrowserUiLoopEnv`), live local HTTP
`fossil server`, and TWO real local SQLite-backed Fossil repositories (`repo_a.fossil` and
`repo_b.fossil`) seeded with real pinned OSS source files (7 disjoint train repos + 3 disjoint
eval repos = 28 train + 8 eval = 36 rows).

Exercises BOTH directions of genuine cross-interface state propagation:
  1. CLI -> Live Chrome CDP Browser UI -> HTTP Sync -> Dual-DB (`dbByPath`) & CLI verification
     - `cli_commit_to_ui_sync`: CLI file edit + commit -> Chrome CDP `/timeline` -> HTTP pull/sync
     - `cli_branch_tag_to_ui_sync`: CLI branch + tag -> Chrome CDP `/brlist` -> HTTP sync
  2. Live Chrome CDP Browser UI -> HTTP Sync -> CLI & Dual-DB (`dbByPath`) verification
     - `ui_wiki_create_to_cli_sync`: Chrome CDP `/wikinew` + `/wikiedit` Save -> HTTP pull -> CLI `wiki export`
     - `ui_ticket_create_to_cli_sync`: Chrome CDP `/tktnew` Preview + Submit -> HTTP sync -> CLI `ticket show`

Grades multi-DB state using `tinker_multilang.capture_v2._compare_db_by_path_snapshots` and
`tinker_multilang.effects_v2.compare_db_snapshots`, and proves via negative check that omitting
HTTP sync (leaving the change only in `repo_a.fossil`) FAILS verification.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import tempfile
import time
from typing import Any

from wave43_common import (
    SCHEMA_NAME,
    SCREENSHOTS_DIR,
    TRACK_43C,
    WAVE_NAME,
    base_env,
    decode_json_gz_b64,
    encode_json_gz_b64,
    ensure_repo_cloned,
    extract_json_block,
    format_json_gold,
)

from tinker_multilang.capture_v2 import _compare_db_by_path_snapshots  # noqa: E402
from tinker_multilang.effects_v2 import compare_db_snapshots  # noqa: E402
from tinker_multimodal.ui_capture import persist_bounded_png  # noqa: E402
from tinker_multimodal.ui_interaction_env import BrowserUiLoopEnv, format_tool_call  # noqa: E402

VERIFIER_KIND_43C = "wave43_fossil_cross_interface"

SYSTEM_PROMPT_43C = (
    "You are an expert distributed-VCS and cross-interface systems engineer operating real `fossil` "
    "(v2.28), live local `fossil server` HTTP sync, headless Chrome CDP browser actions, and "
    "dual SQLite-backed repositories (`repo_a.fossil` and `repo_b.fossil`). "
    "Carefully inspect the repository files, initial browser UI screenshot, and cross-interface "
    "propagation goal (either CLI mutation -> Browser UI inspection -> HTTP sync -> dual-DB verify, "
    "or live Browser UI mutation -> HTTP sync -> CLI & dual-DB verify). "
    "Return ONLY a single JSON object inside a ```json ... ``` code block containing:\n"
    "- `direction`: `'cli_to_ui_sync'` or `'ui_to_cli_sync'`\n"
    "- `cli_pre_steps`: list of pre-browser steps (each `{kind: 'edit_file', path, append}` or "
    "`{kind: 'fossil', argv: ['fossil', ...]}`)\n"
    "- `browser`: `{entry_path, actions: [{name, arguments}, ...]}`\n"
    "- `sync_command`: argv list using `{url}` placeholder for the live HTTP `fossil server` URL "
    "(e.g., `['fossil', 'pull', '{url}', '-R', 'repo_b.fossil', '--once']`)\n"
    "- `cli_verify_commands`: list of `fossil` argv lists verifying propagation on `repo_b.fossil`\n"
    "- `expected_state`: `{browser_dom_contains, repo_b_cli_contains, synced_db_tables_equal, "
    "expected_artifact_kind, expected_marker}`."
)

# 7 train repos x 4 workflows = 28 train rows; 3 eval repos (3 + 3 + 2) = 8 eval rows -> 36 rows total.
TRACK_43C_REPOS: list[dict[str, Any]] = [
    # Train (7 strictly disjoint clean OSS repos)
    {"split": "train", "repo": "jedisct1/minisign", "license": "ISC", "workflows": ["cli_commit", "cli_branch_tag", "ui_wiki", "ui_ticket"]},
    {"split": "train", "repo": "jedisct1/piknik", "license": "ISC", "workflows": ["cli_commit", "cli_branch_tag", "ui_wiki", "ui_ticket"]},
    {"split": "train", "repo": "antirez/kilo", "license": "BSD-2-Clause", "workflows": ["cli_commit", "cli_branch_tag", "ui_wiki", "ui_ticket"]},
    {"split": "train", "repo": "Neargye/nameof", "license": "MIT", "workflows": ["cli_commit", "cli_branch_tag", "ui_wiki", "ui_ticket"]},
    {"split": "train", "repo": "hashicorp/hcl", "license": "MPL-2.0", "workflows": ["cli_commit", "cli_branch_tag", "ui_wiki", "ui_ticket"]},
    {"split": "train", "repo": "casey/just", "license": "CC0-1.0", "workflows": ["cli_commit", "cli_branch_tag", "ui_wiki", "ui_ticket"]},
    {"split": "train", "repo": "stretchr/testify", "license": "MIT", "workflows": ["cli_commit", "cli_branch_tag", "ui_wiki", "ui_ticket"]},
    # Eval (3 strictly disjoint clean OSS repos -> 8 eval rows)
    {"split": "eval", "repo": "cameron314/concurrentqueue", "license": "BSD-2-Clause", "workflows": ["cli_commit", "ui_wiki", "ui_ticket"]},
    {"split": "eval", "repo": "martinus/unordered_dense", "license": "MIT", "workflows": ["cli_commit", "cli_branch_tag", "ui_wiki"]},
    {"split": "eval", "repo": "arsenm/sanitizers-cmake", "license": "BSD-3-Clause", "workflows": ["cli_branch_tag", "ui_ticket"]},
]


def _fossil_env(work_dir: Path) -> dict[str, str]:
    home = work_dir / ".home"
    home.mkdir(parents=True, exist_ok=True)
    return base_env({"USER": "tester", "HOME": str(home)})


def _harvest_seed_files(repo_dir: Path) -> dict[str, str]:
    """Harvest a small real subset of verbatim OSS text files to commit as baseline into Fossil."""
    out: dict[str, str] = {}
    for p in sorted(repo_dir.rglob("*")):
        if ".git" in p.parts or not p.is_file() or p.is_symlink():
            continue
        if p.suffix.lower() not in (".c", ".h", ".hpp", ".go", ".rs", ".md", ".txt", ".cmake", ".toml"):
            continue
        sz = p.stat().st_size
        if sz == 0 or sz > 12_000:
            continue
        rel = p.relative_to(repo_dir).as_posix()
        out[rel] = p.read_text(encoding="utf-8", errors="replace")
        if len(out) >= 5:
            break
    if not out:
        raise RuntimeError(f"No suitable seed files in {repo_dir}")
    return out


def _snapshot_single_fossil_db(db_path: Path) -> dict[str, Any]:
    """Extract deterministic semantic tables + `__schema__` DDL from a Fossil SQLite repository."""
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    try:
        events = [
            {
                "type": str(r[0]),
                "user": str(r[1] or ""),
                "comment": re.sub(r"\b[0-9a-f]{10,64}\b", "<UUID>", str(r[2] or "").strip()),
            }
            for r in conn.execute(
                "SELECT type, user, comment FROM event ORDER BY type, user, comment"
            ).fetchall()
        ]
        tags = [
            {"tagname": re.sub(r"^tkt-[0-9a-f]{10,64}$", "tkt-<UUID>", str(r[0]))}
            for r in conn.execute(
                "SELECT DISTINCT t.tagname FROM tag t JOIN tagxref x ON t.tagid = x.tagid ORDER BY t.tagname"
            ).fetchall()
        ]
        filenames = [
            {"name": str(r[0])}
            for r in conn.execute("SELECT name FROM filename ORDER BY name").fetchall()
        ]
        tickets: list[dict[str, Any]] = []
        has_ticket = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ticket'"
        ).fetchone()
        if has_ticket:
            tickets = [
                {
                    "title": str(r[0] or ""),
                    "status": str(r[1] or ""),
                    "type": str(r[2] or ""),
                    "comment": str(r[3] or "").strip(),
                }
                for r in conn.execute(
                    "SELECT title, status, type, comment FROM ticket ORDER BY title, status"
                ).fetchall()
            ]
        # Core Fossil schema DDL preservation (tables & indexes)
        schema: dict[str, dict[str, str]] = {"tables": {}, "indexes": {}, "triggers": {}, "views": {}}
        for obj_type, obj_name, obj_sql in conn.execute(
            "SELECT type, name, sql FROM sqlite_master "
            "WHERE type='table' AND name IN ('blob','event','filename','tag','tagxref','ticket') "
            "AND sql IS NOT NULL ORDER BY name"
        ).fetchall():
            no_comments = re.sub(r"--[^\n]*", "", str(obj_sql))
            schema["tables"][str(obj_name)] = re.sub(r"\s+", " ", no_comments).strip()

        return {
            "event_semantic": events,
            "tag_semantic": tags,
            "filename_semantic": filenames,
            "ticket_semantic": tickets,
            "__schema__": schema,
        }
    finally:
        conn.close()


def snapshot_fossil_db_by_path(work_dir: Path) -> dict[str, dict[str, Any]]:
    """Return Capture-v2-compatible `dbByPath` mapping for `repo_a.fossil` and `repo_b.fossil`."""
    return {
        "repo_a.fossil": _snapshot_single_fossil_db(work_dir / "repo_a.fossil"),
        "repo_b.fossil": _snapshot_single_fossil_db(work_dir / "repo_b.fossil"),
    }


def _init_fossil_pair(work_dir: Path, seed_files: dict[str, str], env: dict[str, str]) -> None:
    """Create real `repo_a.fossil` seeded with OSS files, clone to `repo_b.fossil`, open `checkout_a`."""
    fa = work_dir / "repo_a.fossil"
    fb = work_dir / "repo_b.fossil"
    ck = work_dir / "checkout_a"
    ck.mkdir(parents=True, exist_ok=True)

    subprocess.run(["fossil", "init", str(fa), "--admin-user", "tester"], env=env, check=True, capture_output=True, timeout=20)
    subprocess.run(["fossil", "user", "password", "tester", "w43pass", "-R", str(fa)], env=env, check=True, capture_output=True, timeout=15)
    subprocess.run(["fossil", "open", str(fa), "--user", "tester"], cwd=str(ck), env=env, check=True, capture_output=True, timeout=20)

    for rel, content in sorted(seed_files.items()):
        p = ck / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        subprocess.run(["fossil", "add", rel], cwd=str(ck), env=env, check=True, capture_output=True, timeout=15)

    subprocess.run(
        ["fossil", "commit", "-m", "baseline oss import", "--user", "tester", "--no-warnings"],
        cwd=str(ck),
        env=env,
        check=True,
        capture_output=True,
        timeout=20,
    )
    subprocess.run(
        ["fossil", "clone", str(fa), str(fb), "--admin-user", "tester"],
        env=env,
        check=True,
        capture_output=True,
        timeout=20,
    )
    subprocess.run(["fossil", "user", "password", "tester", "w43pass", "-R", str(fb)], env=env, check=True, capture_output=True, timeout=15)


_ALLOWED_FOSSIL_SUBCMDS = frozenset(
    {"commit", "branch", "tag", "wiki", "ticket", "timeline", "info", "sync", "pull", "push", "status", "add"}
)


def _validate_fossil_argv(argv: Any) -> list[str]:
    if not isinstance(argv, list) or len(argv) < 2:
        raise ValueError(f"Invalid fossil argv: {argv!r}")
    cmd = [str(x) for x in argv]
    if cmd[0] != "fossil":
        raise ValueError(f"Only 'fossil' commands allowed, got: {cmd[0]!r}")
    if cmd[1] not in _ALLOWED_FOSSIL_SUBCMDS:
        raise ValueError(f"Disallowed fossil subcommand: {cmd[1]!r}")
    for tok in cmd:
        if "\x00" in tok or ".." in Path(tok).parts:
            raise ValueError(f"Unsafe path token in fossil command: {tok!r}")
    return cmd


def _reap_fossil_servers_for_repo(repo_path: Path) -> None:
    """Cleanly terminate any forked `fossil server` HTTP keep-alive workers bound to `repo_path`."""
    needle = str(repo_path)
    uid = os.getuid()
    try:
        out = subprocess.check_output(
            ["ps", "-u", str(uid), "-o", "pid=,comm=,args="],
            text=True,
            timeout=5,
        )
    except Exception:
        return
    pids: list[int] = []
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid_s, comm, args = parts
        if comm == "fossil" and needle in args:
            try:
                pids.append(int(pid_s))
            except ValueError:
                pass
    for pid in pids:
        try:
            os.kill(pid, 15)
        except ProcessLookupError:
            pass
    if pids:
        time.sleep(0.05)
        for pid in pids:
            try:
                os.kill(pid, 9)
            except ProcessLookupError:
                pass


def _execute_fossil_workflow(
    work_dir: Path,
    seed_files: dict[str, str],
    plan: dict[str, Any],
    *,
    save_screenshot_path: Path | None = None,
) -> dict[str, Any]:
    """Execute a complete Track 43C cross-interface workflow LIVE and return full verification telemetry."""
    env = _fossil_env(work_dir)
    _init_fossil_pair(work_dir, seed_files, env)

    ck = work_dir / "checkout_a"
    fa = work_dir / "repo_a.fossil"

    # 1. Execute CLI pre-steps (if any)
    for step in plan.get("cli_pre_steps") or []:
        if not isinstance(step, dict):
            raise ValueError("cli_pre_step must be dict")
        skind = str(step.get("kind") or "")
        if skind == "edit_file":
            rel = str(step["path"]).lstrip("/")
            if ".." in Path(rel).parts:
                raise ValueError(f"Unsafe edit path: {rel}")
            target = ck / rel
            if not target.is_file():
                raise FileNotFoundError(f"Checkout file missing: {rel}")
            target.write_text(target.read_text(encoding="utf-8", errors="replace") + str(step["append"]), encoding="utf-8")
        elif skind == "fossil":
            argv = _validate_fossil_argv(step["argv"])
            cwd = ck if str(step.get("cwd") or "checkout_a") == "checkout_a" else work_dir
            res = subprocess.run(argv, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=25)
            if res.returncode != 0:
                raise RuntimeError(f"CLI pre-step failed: {argv} rc={res.returncode} err={res.stderr.strip()[:200]}")
        else:
            raise ValueError(f"Unknown cli_pre_step kind: {skind}")

    # 2. Boot live `fossil server` inside `BrowserUiLoopEnv` (live headless Chrome CDP!)
    browser_cfg = plan.get("browser") or {}
    entry_path = str(browser_cfg.get("entry_path") or "timeline").lstrip("/")
    browser_actions = list(browser_cfg.get("actions") or [])
    if not isinstance(browser_actions, list):
        raise ValueError("browser.actions must be list")

    ui_row = {
        "id": "w43c_live",
        "verifier": {
            "kind": "browser_ui_drive",
            "entry_path": entry_path,
            "server_cmd": ["fossil", "server", "--localhost", "--port", "{port}", "--localauth", str(fa)],
            "width": 1024,
            "height": 768,
            "allow_edits": False,
        },
    }

    sync_cmd_raw = plan.get("sync_command")
    sync_stdout = ""
    sync_rc = -1
    dom_text = ""
    dom_title = ""
    screenshot_meta: dict[str, Any] | None = None

    try:
        with BrowserUiLoopEnv(ui_row, max_turns=max(6, len(browser_actions) + 3)) as ui:
            for act in browser_actions:
                aname = str(act["name"])
                aargs = dict(act.get("arguments") or {})
                if aname not in ("ui.click", "ui.type", "ui.press", "ui.select", "ui.scroll", "ui.eval_a11y"):
                    raise ValueError(f"Disallowed browser action: {aname}")
                step_res = ui.step(format_tool_call(aname, aargs))
                # Give Fossil server / JS editor a brief moment on clicks/submits
                if aname == "ui.click":
                    time.sleep(0.35)
            # Final fresh DOM/ARIA capture
            ui.step(format_tool_call("ui.eval_a11y", {}))
            dom_snap = dict(ui._last_dom_snapshot or {})
            dom_text = str(dom_snap.get("visible_text") or "")
            dom_title = str(dom_snap.get("title") or "")

            if save_screenshot_path is not None and ui._last_screenshot_path and ui._last_screenshot_path.is_file():
                screenshot_meta = persist_bounded_png(
                    ui._last_screenshot_path,
                    save_screenshot_path,
                    max_width=800,
                    max_height=600,
                )

            # 3. Execute live HTTP sync/pull/push between repo_a.fossil (live fossil server) and repo_b.fossil!
            if isinstance(sync_cmd_raw, list) and sync_cmd_raw:
                port = ui.base_url.rsplit(":", 1)[1]
                http_url = f"http://tester:w43pass@127.0.0.1:{port}"
                resolved_sync = _validate_fossil_argv([str(x).replace("{url}", http_url) for x in sync_cmd_raw])
                if resolved_sync[1] not in ("sync", "pull", "push"):
                    raise ValueError(f"sync_command must be fossil sync/pull/push, got: {resolved_sync[1]}")
                r_sync = subprocess.run(
                    resolved_sync, cwd=str(work_dir), env=env, capture_output=True, text=True, timeout=25
                )
                sync_rc = r_sync.returncode
                sync_stdout = (r_sync.stdout + "\n" + r_sync.stderr).strip()
                if r_sync.returncode != 0:
                    raise RuntimeError(f"HTTP sync failed (rc={r_sync.returncode}): {sync_stdout[:240]}")
    finally:
        _reap_fossil_servers_for_repo(fa)

    # 4. Run CLI verification commands on `repo_b.fossil`
    cli_verify_outputs: list[str] = []
    for raw_vcmd in plan.get("cli_verify_commands") or []:
        vcmd = _validate_fossil_argv(raw_vcmd)
        r_v = subprocess.run(vcmd, cwd=str(work_dir), env=env, capture_output=True, text=True, timeout=20)
        cli_verify_outputs.append(f"rc={r_v.returncode}\n{r_v.stdout}\n{r_v.stderr}")

    # 5. Multi-DB `dbByPath` snapshot across BOTH `repo_a.fossil` and `repo_b.fossil`!
    db_by_path = snapshot_fossil_db_by_path(work_dir)
    a_vs_b = compare_db_snapshots(db_by_path["repo_a.fossil"], db_by_path["repo_b.fossil"], ignore_row_order=True)

    return {
        "dom_title": dom_title,
        "dom_text": dom_text,
        "screenshot_meta": screenshot_meta,
        "sync_rc": sync_rc,
        "sync_stdout": sync_stdout,
        "cli_verify_combined": "\n".join(cli_verify_outputs),
        "dbByPath": db_by_path,
        "repo_a_equals_repo_b": bool(a_vs_b["passed"]),
        "repo_a_vs_b_diffs": a_vs_b["diffs"],
    }


def verify_track_43c_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Authoritative live Chrome CDP + Fossil HTTP server + dual-DB (`dbByPath`) verifier."""
    verifier = dict(row.get("verifier") or {})
    if pred_text is None:
        msgs = row.get("messages") or []
        pred_text = "".join(
            str(p.get("text") or "") for p in (msgs[-1].get("content") or []) if isinstance(p, dict)
        )

    try:
        pred = extract_json_block(pred_text)
    except Exception as exc:
        return {"passed": False, "error": f"json_parse_error: {exc}"}
    if not isinstance(pred, dict):
        return {"passed": False, "error": "prediction_not_object"}

    if not pred.get("sync_command"):
        return {"passed": False, "error": "missing_sync_command"}

    seed_files = decode_json_gz_b64(verifier["seed_files_gz_b64"])
    expected_db_by_path = verifier["expected_db_by_path"]
    expected_marker = str(verifier["expected_marker"])

    with tempfile.TemporaryDirectory(prefix="w43c_ver_") as td:
        work_dir = Path(td)
        try:
            live = _execute_fossil_workflow(work_dir, seed_files, pred)
        except Exception as exc:
            return {"passed": False, "error": f"live_execution_failed: {exc}"}

        # 1. Multi-DB `dbByPath` verification across BOTH `repo_a.fossil` and `repo_b.fossil`!
        if not live["repo_a_equals_repo_b"]:
            return {
                "passed": False,
                "error": f"repo_a_and_repo_b_diverged: {live['repo_a_vs_b_diffs'][:3]}",
            }
        db_cmp = _compare_db_by_path_snapshots(live["dbByPath"], expected_db_by_path, ignore_row_order=True)
        if not db_cmp["passed"]:
            return {"passed": False, "error": f"dbByPath_mismatch: {db_cmp['diffs'][:3]}"}

        # 2. Cross-interface DOM & CLI checks
        exp_state = pred.get("expected_state") or {}
        if not isinstance(exp_state, dict):
            return {"passed": False, "error": "missing_expected_state"}
        if exp_state.get("synced_db_tables_equal") is not True:
            return {"passed": False, "error": "expected_state.synced_db_tables_equal!=true"}
        if str(exp_state.get("expected_marker") or "") != expected_marker:
            return {"passed": False, "error": "expected_marker_mismatch"}

        dom_combined = live["dom_title"] + "\n" + live["dom_text"]
        for tok in verifier.get("expected_dom_tokens") or []:
            if tok not in dom_combined:
                return {"passed": False, "error": f"browser_dom_missing:{tok!r}"}

        cli_combined = live["cli_verify_combined"]
        for tok in verifier.get("expected_cli_tokens") or []:
            if tok not in cli_combined:
                return {"passed": False, "error": f"repo_b_cli_missing:{tok!r}"}

        return {
            "passed": True,
            "error": "",
            "repo_a_equals_repo_b": live["repo_a_equals_repo_b"],
            "sync_rc": live["sync_rc"],
        }


def make_track_43c_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Build independent negative checks — specifically proving unsynced change (only in repo_a) FAILS!"""
    msgs = row.get("messages") or []
    gold_txt = "".join(str(p.get("text") or "") for p in msgs[-1]["content"])
    gold = extract_json_block(gold_txt)
    negs: dict[str, str] = {}

    # 1. CRITICAL REQUIRED NEGATIVE: Run the exact mutation on repo_a WITHOUT syncing to repo_b!
    #    We pass `sync_command: ["fossil", "status"]` (or empty list) — wait: let's test BOTH
    #    omitted sync (`sync_command: []`) AND a live execution that genuinely leaves repo_a mutated
    #    and repo_b unsynced! Let's verify unsynced live execution explicitly via a dedicated helper too.
    n1 = copy.deepcopy(gold)
    n1["sync_command"] = []
    negs["without_sync"] = format_json_gold(n1)

    # 2. Wrong artifact marker / tampered cross-interface mutation
    n2 = copy.deepcopy(gold)
    n2["expected_state"]["expected_marker"] = "WRONG_UNSYNCED_MARKER"
    negs["wrong_marker"] = format_json_gold(n2)

    return negs


def verify_unsynced_live_rejection(row: dict[str, Any]) -> dict[str, Any]:
    """Execute the exact gold mutation on `repo_a.fossil` LIVE WITHOUT running `fossil sync/pull/push`,
    and prove `_compare_db_by_path_snapshots` + `repo_a_equals_repo_b` REJECT the unsynced world!"""
    verifier = dict(row.get("verifier") or {})
    msgs = row.get("messages") or []
    gold_txt = "".join(str(p.get("text") or "") for p in msgs[-1]["content"])
    plan = copy.deepcopy(extract_json_block(gold_txt))
    plan["sync_command"] = []  # Mutates repo_a live, skips HTTP sync to repo_b!
    seed_files = decode_json_gz_b64(verifier["seed_files_gz_b64"])

    with tempfile.TemporaryDirectory(prefix="w43c_unsync_") as td:
        live = _execute_fossil_workflow(Path(td), seed_files, plan)
        db_cmp = _compare_db_by_path_snapshots(
            live["dbByPath"], verifier["expected_db_by_path"], ignore_row_order=True
        )
        rejected = (not live["repo_a_equals_repo_b"]) and (not db_cmp["passed"])
        return {
            "rejected": rejected,
            "repo_a_equals_repo_b": live["repo_a_equals_repo_b"],
            "db_cmp_passed": db_cmp["passed"],
        }


def _make_workflow_plan(
    wf_kind: str,
    slug: str,
    seed_files: dict[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct the deterministic cross-interface plan + expected tokens for a workflow kind."""
    short = re.sub(r"[^a-z0-9]+", "_", slug.lower()).strip("_")[:18]
    first_file = sorted(seed_files.keys())[0]

    if wf_kind == "cli_commit":
        marker = f"w43c_commit_{short}"
        plan = {
            "direction": "cli_to_ui_sync",
            "cli_pre_steps": [
                {"kind": "edit_file", "path": first_file, "append": f"\n/* {marker} */\n"},
                {
                    "kind": "fossil",
                    "cwd": "checkout_a",
                    "argv": ["fossil", "commit", "-m", marker, "--user", "tester", "--no-warnings"],
                },
            ],
            "browser": {
                "entry_path": "timeline",
                "actions": [{"name": "ui.eval_a11y", "arguments": {}}],
            },
            "sync_command": ["fossil", "pull", "{url}", "-R", "repo_b.fossil", "--once"],
            "cli_verify_commands": [
                ["fossil", "timeline", "-n", "10", "-R", "repo_b.fossil"],
            ],
            "expected_state": {
                "browser_dom_contains": [marker],
                "repo_b_cli_contains": [marker],
                "synced_db_tables_equal": True,
                "expected_artifact_kind": "commit",
                "expected_marker": marker,
            },
        }
        meta = {
            "wf_kind": wf_kind,
            "marker": marker,
            "dom_tokens": [marker],
            "cli_tokens": [marker],
            "goal": (
                f"Edit `{first_file}` in `checkout_a` and commit `{marker}` via Fossil CLI on `repo_a.fossil`, "
                f"verify it appears in the live Fossil web UI (`/timeline`) via Chrome CDP, HTTP-pull into "
                f"`repo_b.fossil`, and verify both SQLite repositories (`dbByPath`) and `repo_b.fossil` CLI timeline."
            ),
        }
        return plan, meta

    if wf_kind == "cli_branch_tag":
        branch_name = f"rel-{short}"
        tag_name = f"tag-{short}"
        plan = {
            "direction": "cli_to_ui_sync",
            "cli_pre_steps": [
                {
                    "kind": "fossil",
                    "cwd": "work_dir",
                    "argv": ["fossil", "branch", "new", branch_name, "trunk", "-R", "repo_a.fossil", "--user", "tester"],
                },
                {
                    "kind": "fossil",
                    "cwd": "work_dir",
                    "argv": ["fossil", "tag", "add", tag_name, branch_name, "-R", "repo_a.fossil", "--user", "tester"],
                },
            ],
            "browser": {
                "entry_path": "brlist",
                "actions": [{"name": "ui.eval_a11y", "arguments": {}}],
            },
            "sync_command": ["fossil", "sync", "{url}", "-R", "repo_b.fossil", "--once"],
            "cli_verify_commands": [
                ["fossil", "branch", "list", "-R", "repo_b.fossil"],
                ["fossil", "tag", "list", "-R", "repo_b.fossil"],
            ],
            "expected_state": {
                "browser_dom_contains": [branch_name],
                "repo_b_cli_contains": [branch_name, tag_name],
                "synced_db_tables_equal": True,
                "expected_artifact_kind": "branch_and_tag",
                "expected_marker": branch_name,
            },
        }
        meta = {
            "wf_kind": wf_kind,
            "marker": branch_name,
            "dom_tokens": [branch_name],
            "cli_tokens": [branch_name, tag_name],
            "goal": (
                f"Create branch `{branch_name}` and tag `{tag_name}` via Fossil CLI on `repo_a.fossil`, "
                f"verify `{branch_name}` renders in the live Fossil web UI (`/brlist`) via Chrome CDP, "
                f"HTTP-sync with `repo_b.fossil`, and verify both SQLite repositories (`dbByPath`) plus "
                f"`repo_b.fossil` branch/tag CLI output."
            ),
        }
        return plan, meta

    if wf_kind == "ui_wiki":
        page_name = f"Wiki_{short}"
        wiki_body = f"# {page_name}\nCross-interface wiki synced for {slug}."
        plan = {
            "direction": "ui_to_cli_sync",
            "cli_pre_steps": [],
            "browser": {
                "entry_path": "wikinew",
                "actions": [
                    {"name": "ui.type", "arguments": {"selector": 'input[name="name"]', "text": page_name}},
                    {"name": "ui.click", "arguments": {"selector": 'input[type="submit"]'}},
                    {"name": "ui.type", "arguments": {"selector": "#wikiedit-content-editor", "text": wiki_body}},
                    {
                        "name": "ui.click",
                        "arguments": {
                            "selector": "#wikiedit-tab-content > div:nth-of-type(1) > div:nth-of-type(3) > button:nth-of-type(1)"
                        },
                    },
                ],
            },
            "sync_command": ["fossil", "pull", "{url}", "-R", "repo_b.fossil", "--once"],
            "cli_verify_commands": [
                ["fossil", "wiki", "export", page_name, "-R", "repo_b.fossil"],
            ],
            "expected_state": {
                "browser_dom_contains": [page_name],
                "repo_b_cli_contains": [f"Cross-interface wiki synced for {slug}."],
                "synced_db_tables_equal": True,
                "expected_artifact_kind": "wiki",
                "expected_marker": page_name,
            },
        }
        meta = {
            "wf_kind": wf_kind,
            "marker": page_name,
            "dom_tokens": [page_name],
            "cli_tokens": [f"Cross-interface wiki synced for {slug}."],
            "goal": (
                f"Create and save Fossil wiki page `{page_name}` interactively through the live Chrome CDP "
                f"browser UI (`/wikinew` -> `/wikiedit`) served by `fossil server` on `repo_a.fossil`, "
                f"HTTP-pull into `repo_b.fossil`, and verify the exact wiki text via CLI "
                f"`fossil wiki export {page_name} -R repo_b.fossil` and dual-DB `dbByPath` comparison."
            ),
        }
        return plan, meta

    if wf_kind == "ui_ticket":
        tkt_title = f"SyncIssue_{short}"
        tkt_body = f"Verified cross-interface ticket for {slug}."
        plan = {
            "direction": "ui_to_cli_sync",
            "cli_pre_steps": [],
            "browser": {
                "entry_path": "tktnew",
                "actions": [
                    {"name": "ui.type", "arguments": {"selector": 'input[name="title"]', "text": tkt_title}},
                    {"name": "ui.type", "arguments": {"selector": 'textarea[name="icomment"]', "text": tkt_body}},
                    {"name": "ui.click", "arguments": {"selector": 'input[name="preview"]'}},
                    {"name": "ui.click", "arguments": {"selector": 'input[name="submit"]'}},
                ],
            },
            "sync_command": ["fossil", "sync", "{url}", "-R", "repo_b.fossil", "--once"],
            "cli_verify_commands": [
                ["fossil", "ticket", "show", "0", "-R", "repo_b.fossil"],
            ],
            "expected_state": {
                "browser_dom_contains": [tkt_title],
                "repo_b_cli_contains": [tkt_title],
                "synced_db_tables_equal": True,
                "expected_artifact_kind": "ticket",
                "expected_marker": tkt_title,
            },
        }
        meta = {
            "wf_kind": wf_kind,
            "marker": tkt_title,
            "dom_tokens": [tkt_title],
            "cli_tokens": [tkt_title],
            "goal": (
                f"Create and submit Fossil ticket `{tkt_title}` interactively through the live Chrome CDP "
                f"browser UI (`/tktnew` Preview -> Submit) served by `fossil server` on `repo_a.fossil`, "
                f"HTTP-sync into `repo_b.fossil`, and verify the ticket via CLI `fossil ticket show 0 -R repo_b.fossil` "
                f"and dual-DB `dbByPath` comparison."
            ),
        }
        return plan, meta

    raise ValueError(f"Unknown workflow kind: {wf_kind}")


def build_track_43c_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Harvest all 36 Track 43C Fossil cross-interface (CLI + live Chrome CDP + HTTP sync) rows."""
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for rspec in TRACK_43C_REPOS:
        slug = rspec["repo"]
        lic = rspec["license"]
        split = rspec["split"]
        rtag = re.sub(r"[^a-z0-9]+", "_", slug.lower()).strip("_")

        try:
            repo_dir, sha = ensure_repo_cloned(slug)
            seed_files = _harvest_seed_files(repo_dir)
            seed_gz_b64 = encode_json_gz_b64(seed_files)
        except Exception as exc:
            errors.append({"task_id": f"43C:{slug}", "error": f"{type(exc).__name__}: {exc}"})
            print(f"[43C] WARN {slug}: {exc}", flush=True)
            continue

        for wf_kind in rspec["workflows"]:
            rid = f"w43c_{split}_{rtag}_{wf_kind}"
            try:
                plan, meta = _make_workflow_plan(wf_kind, slug, seed_files)
                shot_dst = SCREENSHOTS_DIR / f"{rid}.png"
                with tempfile.TemporaryDirectory(prefix="w43c_harv_") as td:
                    live = _execute_fossil_workflow(
                        Path(td),
                        seed_files,
                        plan,
                        save_screenshot_path=shot_dst,
                    )
                if not live["repo_a_equals_repo_b"]:
                    raise RuntimeError(f"repo_a and repo_b diverged after sync: {live['repo_a_vs_b_diffs'][:2]}")
                dom_combined = live["dom_title"] + "\n" + live["dom_text"]
                for tok in meta["dom_tokens"]:
                    if tok not in dom_combined:
                        raise RuntimeError(f"Browser DOM missing {tok!r}; title={live['dom_title']!r}")
                for tok in meta["cli_tokens"]:
                    if tok not in live["cli_verify_combined"]:
                        raise RuntimeError(f"repo_b CLI missing {tok!r}")
                if not live["screenshot_meta"] or not live["screenshot_meta"].get("non_blank"):
                    raise RuntimeError("Persisted Chrome CDP screenshot missing or blank")

                shot_rel = live["screenshot_meta"]["path"]
                user_text = (
                    f"### Track 43C — Fossil Cross-Interface Propagation & Dual-DB HTTP Sync\n"
                    f"- **OSS Seed Repo**: `{slug}` (`{lic}`, commit `{sha[:12]}`)\n"
                    f"- **Workflow**: `{wf_kind}` (`direction={plan['direction']}`)\n"
                    f"- **Seed Files in `repo_a.fossil` & `repo_b.fossil`**: `{json.dumps(sorted(seed_files.keys()))}`\n"
                    f"- **Goal**: {meta['goal']}\n\n"
                    f"### Live Fossil Web UI Screenshot (`{plan['browser']['entry_path']}`)\n"
                    f"(Attached PNG captured via headless Chrome CDP against `fossil server`.)\n\n"
                    f"Return the exact executable cross-interface JSON plan inside a ```json ... ``` code block."
                )

                row = {
                    "schema": SCHEMA_NAME,
                    "id": rid,
                    "wave": WAVE_NAME,
                    "split": split,
                    "track": TRACK_43C,
                    "language": "shell",
                    "image_paths": [shot_rel],
                    "messages": [
                        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT_43C}]},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": user_text},
                                {"type": "image", "image": shot_rel},
                            ],
                        },
                        {"role": "assistant", "content": [{"type": "text", "text": format_json_gold(plan)}]},
                    ],
                    "verifier": {
                        "kind": VERIFIER_KIND_43C,
                        "seed_files_gz_b64": seed_gz_b64,
                        "expected_db_by_path": live["dbByPath"],
                        "expected_marker": meta["marker"],
                        "expected_dom_tokens": meta["dom_tokens"],
                        "expected_cli_tokens": meta["cli_tokens"],
                        "wf_kind": wf_kind,
                    },
                    "metadata": {
                        "oss_repo": slug,
                        "oss_license": lic,
                        "oss_commit": sha,
                        "tool_oss_repo": "drhsqlite/fossil-mirror",
                        "wf_kind": wf_kind,
                        "direction": plan["direction"],
                        "screenshot_bytes": live["screenshot_meta"]["bytes"],
                        "screenshot_non_blank": live["screenshot_meta"]["non_blank"],
                    },
                }
                (train_rows if split == "train" else eval_rows).append(row)
                print(
                    f"[43C] OK   {rid:46s} dir={plan['direction']:14s} "
                    f"png={live['screenshot_meta']['bytes']:6d}B synced={live['repo_a_equals_repo_b']}",
                    flush=True,
                )
            except Exception as exc:
                errors.append({"task_id": rid, "error": f"{type(exc).__name__}: {exc}"})
                print(f"[43C] WARN {rid}: {exc}", flush=True)

    return train_rows, eval_rows, errors


if __name__ == "__main__":
    # Quick smoke test on first 4 workflows (all 4 archetypes!)
    orig = list(TRACK_43C_REPOS)
    TRACK_43C_REPOS[:] = orig[:1]
    try:
        tr, ev, errs = build_track_43c_rows()
        print(f"Track 43C 4-archetype smoke: train={len(tr)} errors={len(errs)}")
        for r in tr:
            g = verify_track_43c_prediction(r)
            u = verify_unsynced_live_rejection(r)
            negs = make_track_43c_negatives(r)
            nres = {k: verify_track_43c_prediction(r, v)["passed"] for k, v in negs.items()}
            print(f"  {r['id']}: gold={g['passed']} unsynced_live_rejected={u['rejected']} negs={nres}")
    finally:
        TRACK_43C_REPOS[:] = orig
