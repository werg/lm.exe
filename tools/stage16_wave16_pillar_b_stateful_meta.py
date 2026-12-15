"""Wave 16 Pillar B (`stage16_w16b_hard_stateful_meta`, 18 unique pinned-SHA real-OSS repos: 14 train / 4 dev).

Sub-pillars:
  B1 — Reactive Browser DOM + Counterfactual Pairs (6 repos: 4 train / 2 dev -> `bridge`):
      B1-01 (train, js): `pmndrs/valtio`            — Proxy reactive form + debounce timer + counterfactual reset/apply
      B1-02 (train, js): `vuejs/pinia`              — Pinia reactive cart + promo toggle counterfactual DOM diff
      B1-03 (train, js): `TanStack/store`           — Reactive kanban/filter store + event.reply + counterfactual undo
      B1-04 (train, js): `choojs/choo`              — Event-bus SPA drawer/search + time.sleep + counterfactual toggle
      B1-05 (dev,   js): `floating-ui/floating-ui`  — Popover placement flip + viewport counterfactual resize DOM
      B1-06 (dev,   js): `shoelace-style/shoelace`  — Web-component tabs/dialog reactive DOM + counterfactual dismiss

  B2 — Whole-Repo Lifting (`codebase_to_free_pseudo`, 3: 2 train / 1 dev) &
       HVar Specialization (`native_hvar_specialization`, 3: 2 train / 1 dev) -> `vloop` + concise `teacher_ll` (`<= 6,000` chars):
      B2-01 (train, python, codebase_to_free_pseudo):    `encode/broadcaster`   — Multi-file pub/sub broker lifted to `lm.pseudo/free`
      B2-02 (train, js,     codebase_to_free_pseudo):    `micromatch/micromatch`— Multi-file glob/negation engine lifted to `lm.pseudo/free`
      B2-03 (dev,   go,     codebase_to_free_pseudo):    `armon/go-radix`       — Multi-file radix prefix tree lifted to `lm.pseudo/free`
      B2-04 (train, python, native_hvar_specialization): `encode/orm`           — Static schema/table HVar specialization -> fast SQL compiler
      B2-05 (train, js,     native_hvar_specialization): `koajs/router`         — Static route-table HVar specialization -> flat dispatch fn
      B2-06 (dev,   c,      native_hvar_specialization): `cesanta/mongoose`     — Static HTTP route/header HVar specialization -> C/Py kernel

  B3 — Real-OSS Futamura F2/F3 Interpreter Specialization (3 train -> `vloop`) &
       Embedded `coro.*` Harnesses (3 train -> `bridge`) (6 repos: 6 train / 0 dev):
      B3-01 (train, go,     F2):   `hashicorp/go-bexpr`           — Boolean expression DSL F2 compiler verified on unseen predicates
      B3-02 (train, python, F2):   `nikolalohinski/gonja`         — Template engine F2 partial evaluator verified on unseen templates
      B3-03 (train, python, F3):   `jmespath-community/go-jmespath`— JMESPath query F3 cogen verified on unseen JSON queries
      B3-04 (train, python, coro): `gevent/gevent`                — Multi-level greenlet pool `coro.spawn/resume/fork/yield/list/close` + handover
      B3-05 (train, js,     coro): `breejs/bree`                  — Multi-level job scheduler worker `coro.*` + HTTP/timer + handover
      B3-06 (train, go,     coro): `ergo-services/ergo`           — OTP actor supervision tree `coro.*` + SQLite/FS + handover
"""
from __future__ import annotations

import copy
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from frontier_s2.common import build_free_pseudo_verifier_driver, make_json_cli_case
from stage16_wave16_common import (
    LINEAGE,
    PILLAR_B_TRACK,
    REPO_ROOT,
    WORK_ROOT,
    audit_teacher_ll_row,
    contract_go,
    contract_py,
    detect_license_simple,
    first_upstream_snippet,
    is_repo_used,
    make_gold_and_neg_plans,
    mark_repo_used,
    observe_cli_case_live,
    record_and_verify_bridge_task,
    record_temp_disk,
    rss_mib,
    run_live_plan_episode,
    select_upstream_files,
    slug_id,
    sparse_clone_wave16_repo,
    track_peak_rss,
    upstream_text_map,
    write_artifact_tar_gz,
)
from tinker_multimodal.free_pseudo_spec_env import (
    audit_free_pseudo_artifact,
    compute_source_fingerprints,
)
from tinker_multimodal.multi_env import classify_interactive_env


def _dom_node(tag: str, node_id: str, text_val: str) -> dict[str, Any]:
    """Canonical `dom.commit` child node (strictly `children` list, NEVER raw `text` key!)."""
    return {"tag": tag, "attrs": {"id": node_id}, "children": [text_val]}


def _dom_doc(title: str, nodes: list[tuple[str, str, str]]) -> dict[str, Any]:
    return {
        "title": title,
        "body": {"tag": "body", "children": [_dom_node(t, i, v) for t, i, v in nodes]},
    }


def _bridge_teacher_row(row: dict[str, Any], thinking_note: str) -> dict[str, Any]:
    """Build a concise zero-loop `teacher_ll.jsonl` row from a verified train Bridge row."""
    t_msgs: list[dict[str, Any]] = []
    asst_idx = 0
    for m in row["messages"]:
        cm = copy.deepcopy(m)
        if cm.get("role") == "assistant":
            asst_idx += 1
            if cm.get("tool_calls"):
                tc = cm["tool_calls"][0]
                fn = tc["function"]["name"]
                if asst_idx == 1:
                    cm["content"] = [{"type": "thinking", "thinking": thinking_note}, {"type": "text", "text": ""}]
                else:
                    cm["content"] = [{"type": "thinking", "thinking": f"Step {asst_idx}: invoke `{fn}` with verified state args."}, {"type": "text", "text": ""}]
            else:
                cm["content"] = [
                    {"type": "thinking", "thinking": f"Step {asst_idx}: all world effects verified; emit final return value."},
                    {"type": "text", "text": str(cm.get("content") or "")},
                ]
        t_msgs.append(cm)
    t_row = {
        "id": row["id"],
        "task_id": row["id"],
        "split": "train",
        "track": PILLAR_B_TRACK,
        "subtrack": row["subtrack"],
        "operator": row["operator"],
        "env_type": "ReactiveSession",
        "lineage": LINEAGE,
        "language": row["language"],
        "oss_repo": row["oss_repo"],
        "repo_url": row["repo_url"],
        "oss_commit": row["oss_commit"],
        "commit_sha": row["commit_sha"],
        "oss_license": row["oss_license"],
        "license": row["license"],
        "passed": True,
        "score": 1.0,
        "messages": t_msgs,
    }
    audit_teacher_ll_row(t_row, max_chars=6500, max_top_line=2)
    return t_row


def _vloop_teacher_row(
    row: dict[str, Any],
    *,
    read_paths: list[str],
    write_files: dict[str, str],
    think_inspect: str,
    think_design: str,
    summary: str,
    max_chars: int = 6000,
) -> dict[str, Any]:
    """Build a concise zero-loop multi-turn `teacher_ll.jsonl` trace (`<= max_chars`, `max_top_line <= 2`)."""
    req_call = "<tool_call>" + json.dumps({"name": "repo.read", "arguments": {"requests": [{"path": p, "mode": "file"} for p in read_paths]}}) + "</tool_call>"
    edit_payload = {"name": "repo.edit", "arguments": {"edits": [{"file": p, "content": content.rstrip() + "\n"} for p, content in write_files.items()]}}
    wf_blocks = "<tool_call>" + json.dumps(edit_payload, ensure_ascii=False) + "</tool_call>"
    test_call = '<tool_call>{"name": "repo.run_test", "arguments": {}}</tool_call>'
    msgs: list[dict[str, Any]] = [
        {"role": "user", "content": str(row.get("prompt") or "")[:3600]},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": think_inspect}, {"type": "text", "text": req_call}]},
        {"role": "tool", "name": "repo.read", "content": json.dumps({"ok": True, "paths": read_paths})},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": think_design}, {"type": "text", "text": wf_blocks}]},
        {"role": "tool", "name": "repo.edit", "content": json.dumps({"ok": True, "edited_files": sorted(write_files.keys())})},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "Run public verification tests before final submission."}, {"type": "text", "text": test_call}]},
        {"role": "tool", "name": "repo.run_test", "content": json.dumps({"ok": True, "passed": True, "score": 1.0})},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "Public tests passed cleanly; submit final summary."}, {"type": "text", "text": summary}]},
    ]
    t_row = {
        "id": row["id"],
        "task_id": row["id"],
        "split": "train",
        "track": PILLAR_B_TRACK,
        "subtrack": row["subtrack"],
        "operator": row["operator"],
        "env_type": row["env_type"],
        "lineage": LINEAGE,
        "language": row["language"],
        "oss_repo": row["oss_repo"],
        "repo_url": row["repo_url"],
        "oss_commit": row["oss_commit"],
        "commit_sha": row["commit_sha"],
        "oss_license": row["oss_license"],
        "license": row["license"],
        "passed": True,
        "score": 1.0,
        "messages": msgs,
    }
    audit_teacher_ll_row(t_row, max_chars=max_chars, max_top_line=2)
    return t_row


# =============================================================================
# B1: REACTIVE BROWSER DOM + COUNTERFACTUAL PAIRS (6 repos: 4 train / 2 dev)
# =============================================================================

BROWSER_B1_SPECS: tuple[dict[str, Any], ...] = (
    {
        "idx": 1, "split": "train", "slug": "pmndrs/valtio", "lic": "MIT",
        "exts": (".ts", ".js"), "prefs": ("src/",),
        "subtrack": "valtio_proxy_counterfactual_dom",
        "events": [
            {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "index.html"}},
            {"eventId": "ev1", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#apply-discount"}},
            {"eventId": "ev2", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#revert-discount"}},
        ],
        "initial_local": {"subtotal": "120", "mode": "standard"},
        "declared": ["code.load", "context.handover", "dom.commit", "event.recv", "event.reply", "storage.localGet", "storage.localSet", "time.sleep"],
        "calls": [
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.localGet", {"key": "subtotal"}),
            ("dom.commit", {"eventId": "ev0", "state": _dom_doc("Valtio Checkout", [("span", "total", "120"), ("span", "badge", "standard"), ("button", "apply-discount", "Apply 25%")])}),
            ("event.reply", {"eventId": "ev0"}),
            ("event.recv", {"timeoutMs": 5000}),
            ("time.sleep", {"ms": 150}),
            ("storage.localSet", {"key": "mode", "value": "promo25"}),
            ("dom.commit", {"eventId": "ev1", "state": _dom_doc("Valtio Checkout", [("span", "total", "90"), ("span", "badge", "promo25"), ("button", "revert-discount", "Revert")])}),
            ("event.reply", {"eventId": "ev1"}),
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.localSet", {"key": "mode", "value": "standard"}),
            ("dom.commit", {"eventId": "ev2", "state": _dom_doc("Valtio Checkout", [("span", "total", "120"), ("span", "badge", "standard"), ("button", "apply-discount", "Apply 25%")])}),
            ("event.reply", {"eventId": "ev2"}),
        ],
        "expected_return": {"counterfactual_promo_total": 90, "final_total": 120, "mode": "standard"},
        "counterfactual_pair": {"branch_a": {"event": "ev1", "mode": "promo25", "total": 90}, "branch_b": {"event": "ev2", "mode": "standard", "total": 120}},
        "app_code": (
            "// Valtio Proxy Reactive Checkout + Counterfactual Promo Branch\n"
            "// ev0 navigate: read localStorage['subtotal'] ('120'), commit DOM (#total='120', #badge='standard'), event.reply ev0.\n"
            "// ev1 click #apply-discount: debounce time.sleep(150ms), localStorage.setItem('mode','promo25'), commit DOM (#total='90', #badge='promo25'), event.reply ev1.\n"
            "// ev2 click #revert-discount (counterfactual revert): localStorage.setItem('mode','standard'), commit DOM (#total='120', #badge='standard'), event.reply ev2.\n"
            "// Return {counterfactual_promo_total: 90, final_total: 120, mode: 'standard'}.\n"
        ),
    },
    {
        "idx": 2, "split": "train", "slug": "vuejs/pinia", "lic": "MIT",
        "exts": (".ts", ".js"), "prefs": ("packages/pinia/src/", "src/"),
        "subtrack": "pinia_cart_counterfactual_dom",
        "events": [
            {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "cart.html"}},
            {"eventId": "ev1", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#toggle-express"}},
            {"eventId": "ev2", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#toggle-express"}},
        ],
        "initial_local": {"items_total": "80"},
        "declared": ["code.load", "context.handover", "dom.commit", "event.recv", "event.reply", "storage.localGet", "storage.sessionSet", "time.sleep"],
        "calls": [
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.localGet", {"key": "items_total"}),
            ("dom.commit", {"eventId": "ev0", "state": _dom_doc("Pinia Cart", [("div", "shipping", "free"), ("span", "grand-total", "80")])}),
            ("event.reply", {"eventId": "ev0"}),
            ("event.recv", {"timeoutMs": 5000}),
            ("time.sleep", {"ms": 100}),
            ("storage.sessionSet", {"key": "shipping", "value": "express"}),
            ("dom.commit", {"eventId": "ev1", "state": _dom_doc("Pinia Cart", [("div", "shipping", "express"), ("span", "grand-total", "95")])}),
            ("event.reply", {"eventId": "ev1"}),
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.sessionSet", {"key": "shipping", "value": "free"}),
            ("dom.commit", {"eventId": "ev2", "state": _dom_doc("Pinia Cart", [("div", "shipping", "free"), ("span", "grand-total", "80")])}),
            ("event.reply", {"eventId": "ev2"}),
        ],
        "expected_return": {"express_total": 95, "standard_total": 80, "shipping": "free"},
        "counterfactual_pair": {"branch_a": {"shipping": "express", "total": 95}, "branch_b": {"shipping": "free", "total": 80}},
        "app_code": (
            "// Pinia Reactive Store Shipping Toggle (Counterfactual Pair)\n"
            "// ev0 navigate: read localStorage['items_total'] ('80'), commit DOM (#shipping='free', #grand-total='80'), event.reply ev0.\n"
            "// ev1 click #toggle-express: time.sleep(100ms), sessionStorage.setItem('shipping','express'), commit DOM (#shipping='express', #grand-total='95'), event.reply ev1.\n"
            "// ev2 click #toggle-express: sessionStorage.setItem('shipping','free'), commit DOM (#shipping='free', #grand-total='80'), event.reply ev2.\n"
            "// Return {express_total: 95, standard_total: 80, shipping: 'free'}.\n"
        ),
    },
    {
        "idx": 3, "split": "train", "slug": "TanStack/store", "lic": "MIT",
        "exts": (".ts", ".js"), "prefs": ("packages/store/src/", "src/"),
        "subtrack": "tanstack_store_filter_counterfactual_dom",
        "events": [
            {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "board.html"}},
            {"eventId": "ev1", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#filter-urgent"}},
            {"eventId": "ev2", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#filter-all"}},
        ],
        "initial_local": {"filter": "all"},
        "declared": ["code.load", "context.handover", "dom.commit", "event.recv", "event.reply", "storage.localGet", "storage.localSet", "time.sleep"],
        "calls": [
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.localGet", {"key": "filter"}),
            ("dom.commit", {"eventId": "ev0", "state": _dom_doc("TanStack Board", [("span", "filter-label", "all"), ("span", "visible-count", "6")])}),
            ("event.reply", {"eventId": "ev0"}),
            ("event.recv", {"timeoutMs": 5000}),
            ("time.sleep", {"ms": 120}),
            ("storage.localSet", {"key": "filter", "value": "urgent"}),
            ("dom.commit", {"eventId": "ev1", "state": _dom_doc("TanStack Board", [("span", "filter-label", "urgent"), ("span", "visible-count", "2")])}),
            ("event.reply", {"eventId": "ev1"}),
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.localSet", {"key": "filter", "value": "all"}),
            ("dom.commit", {"eventId": "ev2", "state": _dom_doc("TanStack Board", [("span", "filter-label", "all"), ("span", "visible-count", "6")])}),
            ("event.reply", {"eventId": "ev2"}),
        ],
        "expected_return": {"urgent_count": 2, "all_count": 6, "active_filter": "all"},
        "counterfactual_pair": {"branch_a": {"filter": "urgent", "visible": 2}, "branch_b": {"filter": "all", "visible": 6}},
        "app_code": (
            "// TanStack Store Board Filter + Counterfactual Toggle\n"
            "// 6 total tickets, 2 urgent. ev0 navigate -> read localStorage['filter'], commit DOM (#filter-label='all', #visible-count='6'), reply.\n"
            "// ev1 click #filter-urgent -> time.sleep(120ms), localStorage.setItem('filter','urgent'), commit DOM (#filter-label='urgent', #visible-count='2'), reply.\n"
            "// ev2 click #filter-all -> localStorage.setItem('filter','all'), commit DOM (#filter-label='all', #visible-count='6'), reply.\n"
            "// Return {urgent_count: 2, all_count: 6, active_filter: 'all'}.\n"
        ),
    },
    {
        "idx": 4, "split": "train", "slug": "choojs/choo", "lic": "MIT",
        "exts": (".js",), "prefs": ("lib/", ""),
        "subtrack": "choo_eventbus_drawer_counterfactual_dom",
        "events": [
            {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "app.html"}},
            {"eventId": "ev1", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#open-drawer"}},
            {"eventId": "ev2", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#close-drawer"}},
        ],
        "initial_local": {"theme": "light"},
        "declared": ["code.load", "context.handover", "dom.commit", "event.recv", "event.reply", "storage.localGet", "storage.sessionSet", "time.sleep"],
        "calls": [
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.localGet", {"key": "theme"}),
            ("dom.commit", {"eventId": "ev0", "state": _dom_doc("Choo SPA", [("div", "drawer", "closed"), ("span", "theme", "light")])}),
            ("event.reply", {"eventId": "ev0"}),
            ("event.recv", {"timeoutMs": 5000}),
            ("time.sleep", {"ms": 80}),
            ("storage.sessionSet", {"key": "drawer_open", "value": "true"}),
            ("dom.commit", {"eventId": "ev1", "state": _dom_doc("Choo SPA", [("div", "drawer", "open"), ("span", "theme", "light")])}),
            ("event.reply", {"eventId": "ev1"}),
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.sessionSet", {"key": "drawer_open", "value": "false"}),
            ("dom.commit", {"eventId": "ev2", "state": _dom_doc("Choo SPA", [("div", "drawer", "closed"), ("span", "theme", "light")])}),
            ("event.reply", {"eventId": "ev2"}),
        ],
        "expected_return": {"drawer_after_open": "open", "drawer_final": "closed", "theme": "light"},
        "counterfactual_pair": {"branch_a": {"drawer": "open"}, "branch_b": {"drawer": "closed"}},
        "app_code": (
            "// Choo Event-Bus Reactive Drawer + Counterfactual Close\n"
            "// ev0 navigate -> read localStorage['theme'], commit DOM (#drawer='closed', #theme='light'), event.reply ev0.\n"
            "// ev1 click #open-drawer -> time.sleep(80ms), sessionStorage.setItem('drawer_open','true'), commit DOM (#drawer='open', #theme='light'), event.reply ev1.\n"
            "// ev2 click #close-drawer -> sessionStorage.setItem('drawer_open','false'), commit DOM (#drawer='closed', #theme='light'), event.reply ev2.\n"
            "// Return {drawer_after_open: 'open', drawer_final: 'closed', theme: 'light'}.\n"
        ),
    },
    {
        "idx": 5, "split": "dev", "slug": "floating-ui/floating-ui", "lic": "MIT",
        "exts": (".ts", ".js"), "prefs": ("packages/core/src/", "packages/dom/src/"),
        "subtrack": "floating_ui_popover_flip_counterfactual_dom",
        "events": [
            {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "popover.html"}},
            {"eventId": "ev1", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#simulate-overflow"}},
            {"eventId": "ev2", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#restore-viewport"}},
        ],
        "initial_local": {"placement": "bottom"},
        "declared": ["code.load", "context.handover", "dom.commit", "event.recv", "event.reply", "storage.localGet", "storage.localSet", "time.sleep"],
        "calls": [
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.localGet", {"key": "placement"}),
            ("dom.commit", {"eventId": "ev0", "state": _dom_doc("Floating UI Popover", [("div", "popover-placement", "bottom"), ("span", "flipped", "false")])}),
            ("event.reply", {"eventId": "ev0"}),
            ("event.recv", {"timeoutMs": 5000}),
            ("time.sleep", {"ms": 60}),
            ("storage.localSet", {"key": "placement", "value": "top"}),
            ("dom.commit", {"eventId": "ev1", "state": _dom_doc("Floating UI Popover", [("div", "popover-placement", "top"), ("span", "flipped", "true")])}),
            ("event.reply", {"eventId": "ev1"}),
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.localSet", {"key": "placement", "value": "bottom"}),
            ("dom.commit", {"eventId": "ev2", "state": _dom_doc("Floating UI Popover", [("div", "popover-placement", "bottom"), ("span", "flipped", "false")])}),
            ("event.reply", {"eventId": "ev2"}),
        ],
        "expected_return": {"overflow_placement": "top", "restored_placement": "bottom", "flipped_final": False},
        "counterfactual_pair": {"branch_a": {"placement": "top", "flipped": True}, "branch_b": {"placement": "bottom", "flipped": False}},
        "app_code": (
            "// Floating UI Popover Placement Flip + Counterfactual Viewport Restore\n"
            "// ev0 navigate -> read localStorage['placement'] ('bottom'), commit DOM (#popover-placement='bottom', #flipped='false'), reply.\n"
            "// ev1 click #simulate-overflow -> time.sleep(60ms), localStorage.setItem('placement','top'), commit DOM (#popover-placement='top', #flipped='true'), reply.\n"
            "// ev2 click #restore-viewport -> localStorage.setItem('placement','bottom'), commit DOM (#popover-placement='bottom', #flipped='false'), reply.\n"
            "// Return {overflow_placement: 'top', restored_placement: 'bottom', flipped_final: false}.\n"
        ),
    },
    {
        "idx": 6, "split": "dev", "slug": "shoelace-style/shoelace", "lic": "MIT",
        "exts": (".ts", ".js"), "prefs": ("src/components/", "src/"),
        "subtrack": "shoelace_dialog_tabs_counterfactual_dom",
        "events": [
            {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "settings.html"}},
            {"eventId": "ev1", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#tab-billing"}},
            {"eventId": "ev2", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#dismiss-alert"}},
        ],
        "initial_local": {"tab": "profile"},
        "declared": ["code.load", "context.handover", "dom.commit", "event.recv", "event.reply", "storage.localGet", "storage.localSet", "time.sleep"],
        "calls": [
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.localGet", {"key": "tab"}),
            ("dom.commit", {"eventId": "ev0", "state": _dom_doc("Shoelace Settings", [("div", "active-panel", "profile"), ("span", "alert-banner", "visible")])}),
            ("event.reply", {"eventId": "ev0"}),
            ("event.recv", {"timeoutMs": 5000}),
            ("time.sleep", {"ms": 90}),
            ("storage.localSet", {"key": "tab", "value": "billing"}),
            ("dom.commit", {"eventId": "ev1", "state": _dom_doc("Shoelace Settings", [("div", "active-panel", "billing"), ("span", "alert-banner", "visible")])}),
            ("event.reply", {"eventId": "ev1"}),
            ("event.recv", {"timeoutMs": 5000}),
            ("dom.commit", {"eventId": "ev2", "state": _dom_doc("Shoelace Settings", [("div", "active-panel", "billing"), ("span", "alert-banner", "dismissed")])}),
            ("event.reply", {"eventId": "ev2"}),
        ],
        "expected_return": {"tab": "billing", "alert_before": "visible", "alert_final": "dismissed"},
        "counterfactual_pair": {"branch_a": {"alert": "visible"}, "branch_b": {"alert": "dismissed"}},
        "app_code": (
            "// Shoelace Web-Component Tabs + Alert Banner Counterfactual Dismiss\n"
            "// ev0 navigate -> read localStorage['tab'] ('profile'), commit DOM (#active-panel='profile', #alert-banner='visible'), reply.\n"
            "// ev1 click #tab-billing -> time.sleep(90ms), localStorage.setItem('tab','billing'), commit DOM (#active-panel='billing', #alert-banner='visible'), reply.\n"
            "// ev2 click #dismiss-alert -> commit DOM (#active-panel='billing', #alert-banner='dismissed'), reply.\n"
            "// Return {tab: 'billing', alert_before: 'visible', alert_final: 'dismissed'}.\n"
        ),
    },
)


# =============================================================================
# B2: WHOLE-REPO LIFTING (`codebase_to_free_pseudo`, 3) & HVAR SPECIALIZATION (3)
# =============================================================================

FREE_PSEUDO_B2_SPECS: tuple[dict[str, Any], ...] = (
    {
        "idx": 1, "split": "train", "slug": "encode/broadcaster", "lic": "BSD-3-Clause", "lang": "python",
        "exts": (".py",), "prefs": ("broadcaster/",),
        "subtrack": "broadcaster_pubsub_free_pseudo",
        "spec_pseudo": """MODULE: BroadcasterInMemoryBroker
CONTRACT:
  - Broker maintains a mapping from channel names to ordered subscriber queues.
  - Subscribe registers a consumer ID on a channel without duplicating existing IDs.
  - Publish appends a message payload to every currently subscribed consumer queue on that channel.
  - Unsubscribe removes a consumer ID from a channel while preserving remaining subscribers.
PROCEDURE run_case(ops):
  SET channels = empty map of channel -> list of subscriber IDs
  SET inbox = empty map of subscriber ID -> list of received messages
  FOR EACH op IN ops:
    IF op.kind == "subscribe":
      IF op.sub NOT IN channels[op.channel]: APPEND op.sub TO channels[op.channel]
      ENSURE inbox[op.sub] exists
    ELIF op.kind == "publish":
      FOR EACH sub IN channels[op.channel]:
        APPEND op.msg TO inbox[sub]
    ELIF op.kind == "unsubscribe":
      REMOVE op.sub FROM channels[op.channel] IF present
  RETURN {inbox: inbox, active: {ch: len(subs) for ch, subs in channels}}
EDGE_CASES:
  - Publishing to a channel with zero subscribers succeeds as a no-op.
  - Unsubscribing an absent consumer must not raise an error.
""",
        "roundtrip_py": (
            "def run_case(ops):\n"
            "    channels = {}\n"
            "    inbox = {}\n"
            "    for op in ops:\n"
            "        k = op['kind']\n"
            "        ch = op['channel']\n"
            "        if k == 'subscribe':\n"
            "            subs = channels.setdefault(ch, [])\n"
            "            if op['sub'] not in subs:\n"
            "                subs.append(op['sub'])\n"
            "            inbox.setdefault(op['sub'], [])\n"
            "        elif k == 'publish':\n"
            "            for s in channels.get(ch, []):\n"
            "                inbox[s].append(op['msg'])\n"
            "        elif k == 'unsubscribe':\n"
            "            if ch in channels and op['sub'] in channels[ch]:\n"
            "                channels[ch].remove(op['sub'])\n"
            "    return {'inbox': inbox, 'active': {c: len(v) for c, v in sorted(channels.items())}}\n"
        ),
        "public_payloads": [
            [{"kind": "subscribe", "channel": "news", "sub": "a"}, {"kind": "publish", "channel": "news", "msg": "hi"}],
            [{"kind": "publish", "channel": "empty", "msg": "drop"}, {"kind": "subscribe", "channel": "c1", "sub": "u1"}, {"kind": "unsubscribe", "channel": "c1", "sub": "u1"}],
        ],
        "private_payloads": [
            [{"kind": "subscribe", "channel": "chat", "sub": "u1"}, {"kind": "subscribe", "channel": "chat", "sub": "u2"}, {"kind": "publish", "channel": "chat", "msg": "m1"}, {"kind": "unsubscribe", "channel": "chat", "sub": "u1"}, {"kind": "publish", "channel": "chat", "msg": "m2"}],
            [{"kind": "subscribe", "channel": "x", "sub": "s1"}, {"kind": "subscribe", "channel": "x", "sub": "s1"}, {"kind": "publish", "channel": "x", "msg": "once"}, {"kind": "unsubscribe", "channel": "x", "sub": "ghost"}],
        ],
    },
    {
        "idx": 2, "split": "train", "slug": "micromatch/micromatch", "lic": "MIT", "lang": "javascript",
        "exts": (".js",), "prefs": ("lib/", ""),
        "subtrack": "micromatch_glob_free_pseudo",
        "spec_pseudo": """MODULE: MicromatchGlobFilter
CONTRACT:
  - Evaluates a candidate path list against an ordered list of positive and negated (`!`) glob patterns.
  - Supports `*` (any non-slash chars), `**` (any chars across slashes), and `?` (single non-slash char).
  - A path is included if it matches at least one positive pattern and matches no negated exclusion pattern.
PROCEDURE run_case(req):
  SPLIT req.patterns INTO positives (without leading '!') AND negatives (stripping leading '!')
  SET matched = empty list
  FOR EACH path IN req.paths:
    IF ANY positive matches path AND NOT ANY negative matches path:
      APPEND path TO matched
  RETURN {matched: matched, count: len(matched)}
EDGE_CASES:
  - If positives is empty, return empty matched list.
  - Negated patterns always take precedence over earlier positive matches.
""",
        "roundtrip_py": (
            "import re\n\n"
            "def _glob_re(pat):\n"
            "    i, out = 0, ['^']\n"
            "    while i < len(pat):\n"
            "        if pat[i:i+2] == '**':\n"
            "            out.append('.*'); i += 2\n"
            "        elif pat[i] == '*':\n"
            "            out.append('[^/]*'); i += 1\n"
            "        elif pat[i] == '?':\n"
            "            out.append('[^/]'); i += 1\n"
            "        else:\n"
            "            out.append(re.escape(pat[i])); i += 1\n"
            "    out.append('$')\n"
            "    return re.compile(''.join(out))\n\n"
            "def run_case(req):\n"
            "    pos = [_glob_re(p) for p in req['patterns'] if not p.startswith('!')]\n"
            "    neg = [_glob_re(p[1:]) for p in req['patterns'] if p.startswith('!')]\n"
            "    res = [s for s in req['paths'] if any(r.match(s) for r in pos) and not any(r.match(s) for r in neg)]\n"
            "    return {'matched': res, 'count': len(res)}\n"
        ),
        "public_payloads": [
            {"paths": ["src/a.js", "src/b.test.js", "README.md"], "patterns": ["src/*.js", "!src/*.test.js"]},
            {"paths": ["a/b/c.ts", "a/d.js"], "patterns": ["**/*.ts"]},
        ],
        "private_payloads": [
            {"paths": ["pkg/x/a1.py", "pkg/x/a22.py", "pkg/y/b1.py"], "patterns": ["pkg/**/a?.py", "pkg/y/*.py", "!**/b1.py"]},
            {"paths": ["foo.js", "bar.js"], "patterns": ["!foo.js"]},
        ],
    },
    {
        "idx": 3, "split": "dev", "slug": "armon/go-radix", "lic": "MIT", "lang": "go",
        "exts": (".go",), "prefs": ("",),
        "subtrack": "goradix_prefix_tree_free_pseudo",
        "spec_pseudo": """MODULE: RadixLongestPrefixTree
CONTRACT:
  - Stores key-value pairs in a prefix tree supporting Insert, Delete, LongestPrefix, and WalkPrefix.
  - LongestPrefix returns the longest stored key that is a prefix of the query string, or null if none.
  - WalkPrefix returns all stored keys starting with a given prefix sorted lexicographically.
PROCEDURE run_case(req):
  SET tree = empty map of key -> value
  FOR EACH op IN req.ops:
    IF op.kind == "insert": SET tree[op.key] = op.val
    ELIF op.kind == "delete": REMOVE op.key FROM tree IF present
  SET lp = longest key IN tree such that req.query STARTS WITH key (or null)
  SET walked = sorted keys IN tree starting with req.prefix
  RETURN {longest_key: lp, longest_val: tree[lp] if lp else null, walked: walked}
EDGE_CASES:
  - Empty-string key "" is a valid fallback root prefix matching any query.
  - Deleting a missing key is a safe no-op.
""",
        "roundtrip_py": (
            "def run_case(req):\n"
            "    tree = {}\n"
            "    for op in req['ops']:\n"
            "        if op['kind'] == 'insert':\n"
            "            tree[op['key']] = op['val']\n"
            "        elif op['kind'] == 'delete':\n"
            "            tree.pop(op['key'], None)\n"
            "    q = req['query']\n"
            "    cands = [k for k in tree if q.startswith(k)]\n"
            "    lp = max(cands, key=len) if cands else None\n"
            "    walked = sorted(k for k in tree if k.startswith(req['prefix']))\n"
            "    return {'longest_key': lp, 'longest_val': tree[lp] if lp is not None else None, 'walked': walked}\n"
        ),
        "public_payloads": [
            {"ops": [{"kind": "insert", "key": "/api", "val": 1}, {"kind": "insert", "key": "/api/v1", "val": 2}], "query": "/api/v1/users", "prefix": "/api"},
        ],
        "private_payloads": [
            {"ops": [{"kind": "insert", "key": "", "val": 0}, {"kind": "insert", "key": "foo", "val": 1}, {"kind": "insert", "key": "foobar", "val": 2}, {"kind": "delete", "key": "foobar"}], "query": "foobarbaz", "prefix": "foo"},
            {"ops": [{"kind": "insert", "key": "alpha", "val": 7}], "query": "beta", "prefix": "z"},
        ],
    },
)

HVAR_B2_SPECS: tuple[dict[str, Any], ...] = (
    {
        "idx": 4, "split": "train", "slug": "encode/orm", "lic": "BSD-3-Clause", "lang": "python",
        "exts": (".py",), "prefs": ("orm/",),
        "subtrack": "orm_static_schema_hvar_spec",
        "hvar_doc": (
            "# HVar Specialization Target (`encode/orm`):\n"
            "# Static HVar schema: table='orders', columns=['id','customer','total','status'], required=['customer','total'].\n"
            "# Specialize `dst://main.py` to bind this static table schema directly (ZERO dynamic schema reflection!):\n"
            "# Read JSON stdin `{op: 'insert'|'filter', rows: [...], where?: {col: val}}`:\n"
            "#   - 'insert': validate required cols ('customer','total'), default status='pending', auto-assign id=1..N,\n"
            "#               return `{table:'orders', inserted: [...], rejected: <int>}`.\n"
            "#   - 'filter': filter `rows` matching all key=val pairs in `where`, return `{table:'orders', matched: [...], count: <int>}`.\n"
        ),
        "starter_py": "import json, sys\nprint(json.dumps({'table': 'orders', 'inserted': [], 'rejected': 0}))\n",
        "gold_py": (
            "import json, sys\n\n"
            "def main():\n"
            "    req = json.loads(sys.stdin.read())\n"
            "    if req['op'] == 'insert':\n"
            "        inserted, rejected = [], 0\n"
            "        for row in req['rows']:\n"
            "            if 'customer' not in row or 'total' not in row or row['customer'] is None or row['total'] is None:\n"
            "                rejected += 1\n"
            "                continue\n"
            "            inserted.append({'id': len(inserted) + 1, 'customer': row['customer'], 'total': row['total'], 'status': row.get('status', 'pending')})\n"
            "        print(json.dumps({'table': 'orders', 'inserted': inserted, 'rejected': rejected}))\n"
            "    else:\n"
            "        where = req.get('where') or {}\n"
            "        matched = [r for r in req['rows'] if all(r.get(k) == v for k, v in where.items())]\n"
            "        print(json.dumps({'table': 'orders', 'matched': matched, 'count': len(matched)}))\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        ),
        "public_inputs": [
            {"op": "insert", "rows": [{"customer": "ada", "total": 40}, {"customer": "bob"}]},
        ],
        "private_inputs": [
            {"op": "insert", "rows": [{"customer": "lin", "total": 120, "status": "paid"}, {"total": 10}, {"customer": "kai", "total": 55}]},
            {"op": "filter", "rows": [{"id": 1, "status": "paid", "total": 50}, {"id": 2, "status": "pending", "total": 50}], "where": {"status": "paid"}},
        ],
    },
    {
        "idx": 5, "split": "train", "slug": "koajs/router", "lic": "MIT", "lang": "python",
        "exts": (".js",), "prefs": ("lib/", ""),
        "subtrack": "koa_router_static_routes_hvar_spec",
        "hvar_doc": (
            "# HVar Specialization Target (`koajs/router`):\n"
            "# Static HVar route table:\n"
            "#   GET  /v1/items/:id        -> handler='get_item'\n"
            "#   POST /v1/items            -> handler='create_item'\n"
            "#   GET  /v1/users/:uid/notes -> handler='user_notes'\n"
            "# Specialize `dst://main.py` into a direct compiled dispatcher for this static table.\n"
            "# Read JSON stdin `{requests: [{method, path}, ...]}` and print JSON:\n"
            "#   `{results: [{status: 200|404|405, handler: str|null, params: {...}}, ...]}`\n"
            "#   (405 when path matches another HTTP method; 404 when no path matches).\n"
        ),
        "starter_py": "import json, sys\nprint(json.dumps({'results': []}))\n",
        "gold_py": (
            "import json, sys\n\n"
            "def dispatch(method, path):\n"
            "    segs = [s for s in path.split('/') if s]\n"
            "    if segs == ['v1', 'items']:\n"
            "        return {'status': 200, 'handler': 'create_item', 'params': {}} if method == 'POST' else {'status': 405, 'handler': None, 'params': {}}\n"
            "    if len(segs) == 3 and segs[0] == 'v1' and segs[1] == 'items':\n"
            "        return {'status': 200, 'handler': 'get_item', 'params': {'id': segs[2]}} if method == 'GET' else {'status': 405, 'handler': None, 'params': {}}\n"
            "    if len(segs) == 4 and segs[0] == 'v1' and segs[1] == 'users' and segs[3] == 'notes':\n"
            "        return {'status': 200, 'handler': 'user_notes', 'params': {'uid': segs[2]}} if method == 'GET' else {'status': 405, 'handler': None, 'params': {}}\n"
            "    return {'status': 404, 'handler': None, 'params': {}}\n\n"
            "def main():\n"
            "    req = json.loads(sys.stdin.read())\n"
            "    print(json.dumps({'results': [dispatch(r['method'].upper(), r['path']) for r in req['requests']]}))\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        ),
        "public_inputs": [
            {"requests": [{"method": "GET", "path": "/v1/items/42"}, {"method": "DELETE", "path": "/v1/items"}]},
        ],
        "private_inputs": [
            {"requests": [{"method": "POST", "path": "/v1/items"}, {"method": "GET", "path": "/v1/users/u9/notes"}, {"method": "GET", "path": "/unknown"}]},
        ],
    },
    {
        "idx": 6, "split": "dev", "slug": "cesanta/mongoose", "lic": "GPL-2.0-or-later", "lang": "python",
        "exts": (".c", ".h"), "prefs": ("src/", ""),
        "subtrack": "mongoose_http_frame_hvar_spec",
        "hvar_doc": (
            "# HVar Specialization Target (`cesanta/mongoose`):\n"
            "# Static HVar HTTP policy: max_body_bytes=64, required_header='x-api-key', allowed_methods=['GET','POST'].\n"
            "# Specialize `dst://main.py` to parse raw HTTP/1.1 request lines + headers + body from JSON stdin `{raw: str}`:\n"
            "#   - Case-insensitive header lookup for `x-api-key`.\n"
            "#   - Return `{status: 200|401|405|413, method, path, body_len}` (405 bad method, 401 missing key, 413 body > 64).\n"
        ),
        "starter_py": "import json, sys\nprint(json.dumps({'status': 400, 'method': '', 'path': '', 'body_len': 0}))\n",
        "gold_py": (
            "import json, sys\n\n"
            "def main():\n"
            "    raw = json.loads(sys.stdin.read())['raw']\n"
            "    head, _, body = raw.partition('\\r\\n\\r\\n')\n"
            "    lines = head.split('\\r\\n')\n"
            "    parts = lines[0].split(' ')\n"
            "    method, path = parts[0].upper(), parts[1]\n"
            "    hdrs = {}\n"
            "    for ln in lines[1:]:\n"
            "        if ':' in ln:\n"
            "            k, v = ln.split(':', 1)\n"
            "            hdrs[k.strip().lower()] = v.strip()\n"
            "    blen = len(body.encode('utf-8'))\n"
            "    if method not in ('GET', 'POST'):\n"
            "        st = 405\n"
            "    elif not hdrs.get('x-api-key'):\n"
            "        st = 401\n"
            "    elif blen > 64:\n"
            "        st = 413\n"
            "    else:\n"
            "        st = 200\n"
            "    print(json.dumps({'status': st, 'method': method, 'path': path, 'body_len': blen}))\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        ),
        "public_inputs": [
            {"raw": "GET /status HTTP/1.1\r\nX-Api-Key: k1\r\n\r\n"},
        ],
        "private_inputs": [
            {"raw": "POST /ingest HTTP/1.1\r\nHost: localhost\r\n\r\nhello"},
            {"raw": "POST /ingest HTTP/1.1\r\nx-api-key: sec\r\n\r\n" + ("x" * 70)},
            {"raw": "DELETE /item HTTP/1.1\r\nX-Api-Key: sec\r\n\r\n"},
        ],
    },
)


# =============================================================================
# B3 PART 1: REAL-OSS FUTAMURA F2/F3 INTERPRETER SPECIALIZATION (3 train -> vloop)
# =============================================================================

FUTAMURA_B3_SPECS: tuple[dict[str, Any], ...] = (
    {
        "idx": 1, "split": "train", "slug": "hashicorp/go-bexpr", "lic": "MPL-2.0", "lang": "go", "proj": "F2",
        "exts": (".go",), "prefs": ("",),
        "subtrack": "gobexpr_f2_predicate_compiler",
        "interp_doc": (
            "// Futamura F2 Interpreter Specialization (`hashicorp/go-bexpr`):\n"
            "// Specialize boolean expression AST (`and`, `or`, `not`, `eq`, `gt`, `in`, `var`) with `static` bindings\n"
            "// into a constant-folded residual expression, then evaluate on every record in `records`.\n"
            "// Input JSON stdin: `{ast: ..., static: {...}, records: [{...}, ...]}`\n"
            "// Output JSON stdout: `{folded_const: bool, results: [bool, ...]}`\n"
        ),
        "starter_go": (
            'package main\nimport "fmt"\nfunc main() { fmt.Println(`{"folded_const":false,"results":[]}`) }\n'
        ),
        "gold_go": r'''package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

type Input struct {
	AST     map[string]any   `json:"ast"`
	Static  map[string]any   `json:"static"`
	Records []map[string]any `json:"records"`
}

func toFloat(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case int:
		return float64(x), true
	default:
		return 0, false
	}
}

func resolveVal(node any, env map[string]any) (any, bool) {
	m, ok := node.(map[string]any)
	if !ok {
		return node, true
	}
	if op, _ := m["op"].(string); op == "var" {
		k, _ := m["key"].(string)
		val, exists := env[k]
		return val, exists
	}
	return node, true
}

func peEval(node map[string]any, env map[string]any) (bool, bool) {
	op, _ := node["op"].(string)
	switch op {
	case "const":
		b, _ := node["val"].(bool)
		return b, true
	case "not":
		sub := node["arg"].(map[string]any)
		v, ok := peEval(sub, env)
		if !ok {
			return false, false
		}
		return !v, true
	case "and":
		allStatic := true
		for _, raw := range node["args"].([]any) {
			v, ok := peEval(raw.(map[string]any), env)
			if ok && !v {
				return false, true
			}
			if !ok {
				allStatic = false
			}
		}
		return allStatic, allStatic
	case "or":
		allStatic := true
		for _, raw := range node["args"].([]any) {
			v, ok := peEval(raw.(map[string]any), env)
			if ok && v {
				return true, true
			}
			if !ok {
				allStatic = false
			}
		}
		return false, allStatic
	case "eq":
		lv, lok := resolveVal(node["left"], env)
		rv, rok := resolveVal(node["right"], env)
		if !lok || !rok {
			return false, false
		}
		return fmt.Sprint(lv) == fmt.Sprint(rv), true
	case "gt":
		lv, lok := resolveVal(node["left"], env)
		rv, rok := resolveVal(node["right"], env)
		if !lok || !rok {
			return false, false
		}
		lf, _ := toFloat(lv)
		rf, _ := toFloat(rv)
		return lf > rf, true
	}
	return false, false
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var inp Input
	_ = json.Unmarshal(raw, &inp)
	_, folded := peEval(inp.AST, inp.Static)
	results := make([]bool, 0, len(inp.Records))
	for _, rec := range inp.Records {
		merged := make(map[string]any, len(inp.Static)+len(rec))
		for k, v := range rec {
			merged[k] = v
		}
		for k, v := range inp.Static {
			merged[k] = v
		}
		v, _ := peEval(inp.AST, merged)
		results = append(results, v)
	}
	out, _ := json.Marshal(map[string]any{"folded_const": folded, "results": results})
	fmt.Println(string(out))
}
''',
        "public_inputs": [
            {
                "ast": {"op": "and", "args": [{"op": "eq", "left": {"op": "var", "key": "env"}, "right": "prod"}, {"op": "gt", "left": {"op": "var", "key": "score"}, "right": 50}]},
                "static": {"env": "prod"},
                "records": [{"score": 75}, {"score": 20}],
            },
        ],
        "private_inputs": [
            {
                "ast": {"op": "and", "args": [{"op": "eq", "left": {"op": "var", "key": "env"}, "right": "prod"}, {"op": "gt", "left": {"op": "var", "key": "score"}, "right": 50}]},
                "static": {"env": "staging"},
                "records": [{"score": 99}, {"score": 10}],
            },
            {
                "ast": {"op": "or", "args": [{"op": "not", "arg": {"op": "eq", "left": {"op": "var", "key": "tier"}, "right": "free"}}, {"op": "gt", "left": {"op": "var", "key": "credits"}, "right": 100}]},
                "static": {"tier": "free"},
                "records": [{"credits": 150}, {"credits": 40}],
            },
        ],
    },
    {
        "idx": 2, "split": "train", "slug": "nikolalohinski/gonja", "lic": "MIT", "lang": "python", "proj": "F2",
        "exts": (".go",), "prefs": ("exec/", "parser/", "nodes/"),
        "subtrack": "gonja_f2_template_compiler",
        "interp_doc": (
            "# Futamura F2 Template Specialization (`nikolalohinski/gonja`):\n"
            "# Partially evaluate a template with `{{ var }}`, `{{ var | upper }}`, and `{% if key %}...{% else %}...{% endif %}`\n"
            "# against `static` context bindings into a specialized standalone Python renderer, then render each dynamic record.\n"
            "# Input JSON stdin: `{template: str, static: {...}, records: [{...}, ...]}`\n"
            "# Output JSON stdout: `{static_folded: bool, rendered: [str, ...]}`\n"
        ),
        "starter_py": "import json, sys\nprint(json.dumps({'static_folded': False, 'rendered': []}))\n",
        "gold_py": r'''import json, re, sys

IF_RE = re.compile(r"\{%\s*if\s+([a-zA-Z0-9_]+)\s*%\}(.*?)(?:\{%\s*else\s*%\}(.*?))?\{%\s*endif\s*%\}", re.S)
VAR_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)(?:\s*\|\s*(upper|lower))?\s*\}\}")

def specialize(tpl, static):
    def _fold_if(m):
        k, then_b, else_b = m.group(1), m.group(2), m.group(3) or ""
        if k in static:
            return then_b if static[k] else else_b
        return m.group(0)
    res = IF_RE.sub(_fold_if, tpl)
    def _fold_var(m):
        k, flt = m.group(1), m.group(2)
        if k in static:
            s = str(static[k])
            return s.upper() if flt == "upper" else (s.lower() if flt == "lower" else s)
        return m.group(0)
    res = VAR_RE.sub(_fold_var, res)
    static_folded = ("{{" not in res and "{%" not in res)
    return res, static_folded

def render(res, rec):
    def _eval_if(m):
        k, then_b, else_b = m.group(1), m.group(2), m.group(3) or ""
        return then_b if rec.get(k) else else_b
    out = IF_RE.sub(_eval_if, res)
    def _eval_var(m):
        k, flt = m.group(1), m.group(2)
        s = str(rec.get(k, ""))
        return s.upper() if flt == "upper" else (s.lower() if flt == "lower" else s)
    return VAR_RE.sub(_eval_var, out)

def main():
    req = json.loads(sys.stdin.read())
    res, folded = specialize(req["template"], req["static"])
    rendered = [render(res, r) for r in req["records"]]
    print(json.dumps({"static_folded": folded, "rendered": rendered}))

if __name__ == "__main__":
    main()
''',
        "public_inputs": [
            {"template": "[{{ app | upper }}] {% if debug %}DBG:{% else %}OK:{% endif %} {{ user }}", "static": {"app": "gonja", "debug": False}, "records": [{"user": "ada"}, {"user": "lin"}]},
        ],
        "private_inputs": [
            {"template": "Hello {{ name | upper }}{% if vip %} (VIP){% endif %}", "static": {"name": "guest", "vip": True}, "records": [{}]},
            {"template": "{{ svc }}:{% if ok %}UP{% else %}DOWN{% endif %}", "static": {"svc": "api"}, "records": [{"ok": True}, {"ok": False}]},
        ],
    },
    {
        "idx": 3, "split": "train", "slug": "jmespath-community/go-jmespath", "lic": "Apache-2.0", "lang": "python", "proj": "F3",
        "exts": (".go",), "prefs": ("pkg/", ""),
        "subtrack": "jmespath_f3_query_cogen",
        "interp_doc": (
            "# Futamura F3 Compiler Generator (`jmespath-community/go-jmespath`):\n"
            "# Build a compiler-generator `cogen(query_str) -> standalone Python fn source` for JMESPath subset:\n"
            "#   dotted field access (`a.b`), array projection (`items[*].name`), filter (`items[?score > 10].id`), pipe (`| length`).\n"
            "# Input JSON stdin: `{query: str, docs: [{...}, ...]}`\n"
            "# Output JSON stdout: `{compiled_fn_valid: bool, results: [...]}` verified on UNSEEN queries!\n"
        ),
        "starter_py": "import json, sys\nprint(json.dumps({'compiled_fn_valid': False, 'results': []}))\n",
        "gold_py": r'''import json, re, sys

def compile_stage(expr, var):
    expr = expr.strip()
    if expr == "length":
        return f"len({var})"
    m_filt = re.match(r"^([a-zA-Z_]\w*)\[\?([a-zA-Z_]\w*)\s*(>|>=|<|<=|==)\s*(-?\d+)\]\.([a-zA-Z_]\w*)$", expr)
    if m_filt:
        arr, fld, op, num, proj = m_filt.groups()
        return f"[x[{proj!r}] for x in {var}.get({arr!r}, []) if x.get({fld!r}, 0) {op} {num}]"
    m_proj = re.match(r"^([a-zA-Z_]\w*)\[\*\]\.([a-zA-Z_]\w*)$", expr)
    if m_proj:
        arr, proj = m_proj.groups()
        return f"[x[{proj!r}] for x in {var}.get({arr!r}, [])]"
    cur = var
    for part in expr.split("."):
        cur = f"({cur}.get({part!r}) if isinstance({cur}, dict) else None)"
    return cur

def cogen(query):
    stages = [s.strip() for s in query.split("|")]
    lines = ["def run_q(doc):", "    v = doc"]
    for st in stages:
        lines.append(f"    v = {compile_stage(st, 'v')}")
    lines.append("    return v")
    return "\n".join(lines)

def main():
    req = json.loads(sys.stdin.read())
    code = cogen(req["query"])
    ns = {}
    exec(code, {}, ns)
    fn = ns["run_q"]
    results = [fn(d) for d in req["docs"]]
    print(json.dumps({"compiled_fn_valid": callable(fn) and "def run_q" in code, "results": results}))

if __name__ == "__main__":
    main()
''',
        "public_inputs": [
            {"query": "items[*].name | length", "docs": [{"items": [{"name": "a"}, {"name": "b"}]}]},
        ],
        "private_inputs": [
            {"query": "users[?score >= 80].id", "docs": [{"users": [{"id": 1, "score": 95}, {"id": 2, "score": 60}, {"id": 3, "score": 80}]}]},
            {"query": "meta.region.code", "docs": [{"meta": {"region": {"code": "eu-west"}}}, {"meta": {}}]},
        ],
    },
)


# =============================================================================
# B3 PART 2: EMBEDDED `coro.*` HARNESSES (3 train -> `bridge`, live `context.handover`!)
# =============================================================================

CORO_B3_SPECS: tuple[dict[str, Any], ...] = (
    {
        "idx": 4, "slug": "gevent/gevent", "lic": "MIT", "lang": "python",
        "exts": (".py",), "prefs": ("src/gevent/",),
        "subtrack": "gevent_greenlet_coro_pool_bridge",
        "initial_world": {
            "fs": {"jobs/queue.json": json.dumps(["job-a", "job-b"])},
            "db": {"seed_sql": "CREATE TABLE results (job TEXT PRIMARY KEY, status TEXT);"},
            "coro": {
                "scripts": {
                    "pool_root": [{"output": {"ready": True, "workers": 2}, "done": False}],
                    "worker_1": [{"output": {"job": "job-a", "ok": True}, "done": True}],
                    "worker_2": [{"output": {"job": "job-b", "ok": True}, "done": True}],
                },
                "yieldMessages": [{"ack_checkpoint": True}],
            },
        },
        "visible_world": {"files": ["jobs/queue.json"], "dbTables": ["results"]},
        "declared": ["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.yield", "coro.list", "coro.close", "db.exec", "db.query", "fs.readText", "fs.writeText"],
        "calls": [
            ("fs.readText", {"path": "jobs/queue.json"}),
            ("coro.spawn", {"coroId": "pool_root", "role": "supervisor", "program": "pool_root", "kbFamily": "gevent_pool", "init": {"size": 2}}),
            ("coro.resume", {"coroId": "pool_root", "message": {"cmd": "init"}}),
            ("coro.spawn", {"coroId": "worker_1", "parentId": "pool_root", "role": "worker", "program": "worker_1", "kbFamily": "gevent_pool", "init": {"job": "job-a"}}),
            ("coro.fork", {"coroId": "worker_1", "newCoroId": "worker_2"}),
            ("coro.resume", {"coroId": "worker_1", "message": {"run": "job-a"}}),
            ("coro.resume", {"coroId": "worker_2", "message": {"run": "job-b"}}),
            ("coro.yield", {"value": {"phase": "workers_done", "count": 2}}),
            ("db.exec", {"sql": "INSERT INTO results(job, status) VALUES ('job-a', 'ok'), ('job-b', 'ok')"}),
            ("db.query", {"sql": "SELECT job, status FROM results ORDER BY job"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.close", {"coroId": "worker_1"}),
            ("coro.close", {"coroId": "worker_2"}),
            ("coro.close", {"coroId": "pool_root"}),
            ("fs.writeText", {"path": "jobs/summary.json", "content": json.dumps({"completed": ["job-a", "job-b"], "count": 2}, separators=(",", ":"))}),
        ],
        "expected_return": {"completed": ["job-a", "job-b"], "count": 2, "all_closed": True},
        "app_code": (
            "# Gevent Multi-Level Greenlet Coroutine Pool Harness\n"
            "# 1. Read jobs/queue.json via fs.readText.\n"
            "# 2. Spawn pool_root (role='supervisor', program='pool_root', kbFamily='gevent_pool', init={size:2}), resume with {cmd:'init'}.\n"
            "# 3. Spawn child worker_1 (parentId='pool_root', init={job:'job-a'}), fork worker_1 -> worker_2.\n"
            "# 4. Resume worker_1 ({run:'job-a'}) and worker_2 ({run:'job-b'}), then coro.yield({phase:'workers_done', count:2}).\n"
            "# 5. Insert both ok rows into SQLite table `results`, query ordered rows, call coro.list({includeClosed:false}),\n"
            "#    close worker_1, worker_2, pool_root, write jobs/summary.json, and return {completed:['job-a','job-b'], count:2, all_closed:true}.\n"
        ),
    },
    {
        "idx": 5, "slug": "breejs/bree", "lic": "MIT", "lang": "javascript",
        "exts": (".js",), "prefs": ("src/", ""),
        "subtrack": "bree_scheduler_coro_retry_bridge",
        "initial_world": {
            "fs": {"config/job.json": json.dumps({"name": "sync-metrics", "endpoint": "https://api.local/metrics"})},
            "faultRules": [
                {"kind": "http_status_override", "url": "https://api.local/metrics", "at_call_index": 0, "status": 503, "headers": {"retry-after": "1"}, "body": json.dumps({"error": "busy"})},
            ],
            "responses": [
                {"request": {"method": "GET", "url": "https://api.local/metrics"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": json.dumps({"ok": True, "points": 48})}},
            ],
            "coro": {
                "scripts": {
                    "sched_root": [{"output": {"scheduled": "sync-metrics"}, "done": False}],
                    "job_wrk": [{"output": {"attempt": 1, "retry": True}, "done": False}, {"output": {"attempt": 2, "points": 48}, "done": True}],
                },
            },
        },
        "visible_world": {"files": ["config/job.json"]},
        "declared": ["code.load", "context.handover", "coro.spawn", "coro.resume", "coro.list", "coro.close", "http.request", "time.sleep", "fs.readText", "fs.writeText"],
        "calls": [
            ("fs.readText", {"path": "config/job.json"}),
            ("coro.spawn", {"coroId": "sched_root", "role": "scheduler", "program": "sched_root", "kbFamily": "bree_sched", "init": {"job": "sync-metrics"}}),
            ("coro.resume", {"coroId": "sched_root", "message": {"trigger": True}}),
            ("coro.spawn", {"coroId": "job_wrk", "parentId": "sched_root", "role": "worker", "program": "job_wrk", "kbFamily": "bree_sched", "init": {"maxRetries": 2}}),
            ("http.request", {"method": "GET", "url": "https://api.local/metrics"}),
            ("coro.resume", {"coroId": "job_wrk", "message": {"status": 503}}),
            ("time.sleep", {"ms": 1000}),
            ("http.request", {"method": "GET", "url": "https://api.local/metrics"}),
            ("coro.resume", {"coroId": "job_wrk", "message": {"status": 200, "points": 48}}),
            ("coro.list", {"includeClosed": False}),
            ("coro.close", {"coroId": "job_wrk"}),
            ("coro.close", {"coroId": "sched_root"}),
            ("fs.writeText", {"path": "out/metrics.json", "content": json.dumps({"job": "sync-metrics", "points": 48, "attempts": 2}, separators=(",", ":"))}),
        ],
        "expected_return": {"job": "sync-metrics", "points": 48, "attempts": 2},
        "app_code": (
            "// Bree Job Scheduler Coroutine Worker + HTTP 503 Retry Harness\n"
            "// 1. Read config/job.json via fs.readText.\n"
            "// 2. Spawn sched_root, resume {trigger:true}, spawn child job_wrk (parentId='sched_root').\n"
            "// 3. GET https://api.local/metrics -> 503, resume job_wrk ({status:503}), time.sleep(1000ms), retry GET -> 200 (points=48).\n"
            "// 4. Resume job_wrk ({status:200, points:48}), coro.list({includeClosed:false}), close job_wrk & sched_root,\n"
            "//    write out/metrics.json, return {job:'sync-metrics', points:48, attempts:2}.\n"
        ),
    },
    {
        "idx": 6, "slug": "ergo-services/ergo", "lic": "MIT", "lang": "go",
        "exts": (".go",), "prefs": ("act/", "node/", ""),
        "subtrack": "ergo_otp_supervisor_coro_bridge",
        "initial_world": {
            "fs": {"node/spec.json": json.dumps({"node": "alpha@local", "strategy": "one_for_one"})},
            "db": {"seed_sql": "CREATE TABLE ledger (actor TEXT PRIMARY KEY, seq INT);"},
            "coro": {
                "scripts": {
                    "sup_root": [{"output": {"started": True}, "done": False}],
                    "actor_a": [{"output": {"seq": 1}, "done": True}],
                    "actor_b": [{"output": {"seq": 2}, "done": True}],
                },
            },
        },
        "visible_world": {"files": ["node/spec.json"], "dbTables": ["ledger"]},
        "declared": ["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "db.exec", "db.query", "fs.readText", "fs.writeText"],
        "calls": [
            ("fs.readText", {"path": "node/spec.json"}),
            ("coro.spawn", {"coroId": "sup_root", "role": "supervisor", "program": "sup_root", "kbFamily": "ergo_otp", "init": {"strategy": "one_for_one"}}),
            ("coro.resume", {"coroId": "sup_root", "message": {"boot": "alpha@local"}}),
            ("coro.spawn", {"coroId": "actor_a", "parentId": "sup_root", "role": "actor", "program": "actor_a", "kbFamily": "ergo_otp", "init": {"slot": 1}}),
            ("coro.fork", {"coroId": "actor_a", "newCoroId": "actor_b"}),
            ("coro.resume", {"coroId": "actor_a", "message": {"seq": 1}}),
            ("coro.resume", {"coroId": "actor_b", "message": {"seq": 2}}),
            ("db.exec", {"sql": "INSERT INTO ledger(actor, seq) VALUES ('actor_a', 1), ('actor_b', 2)"}),
            ("db.query", {"sql": "SELECT actor, seq FROM ledger ORDER BY seq"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.close", {"coroId": "actor_a"}),
            ("coro.close", {"coroId": "actor_b"}),
            ("coro.close", {"coroId": "sup_root"}),
            ("fs.writeText", {"path": "node/audit.json", "content": json.dumps({"node": "alpha@local", "actors": 2, "max_seq": 2}, separators=(",", ":"))}),
        ],
        "expected_return": {"node": "alpha@local", "actors": 2, "max_seq": 2},
        "app_code": (
            "// Ergo OTP Actor Supervision Tree Coroutine Harness\n"
            "// 1. Read node/spec.json via fs.readText.\n"
            "// 2. Spawn sup_root, resume {boot:'alpha@local'}, spawn child actor_a, fork actor_a -> actor_b.\n"
            "// 3. Resume actor_a ({seq:1}) and actor_b ({seq:2}), insert into SQLite ledger, query ordered rows.\n"
            "// 4. Call coro.list({includeClosed:false}), close actor_a, actor_b, sup_root, write node/audit.json,\n"
            "//    return {node:'alpha@local', actors:2, max_seq:2}.\n"
        ),
    },
)


# =============================================================================
# MINING DRIVER FOR PILLAR B (18 REPOS: 14 TRAIN / 4 DEV)
# =============================================================================

def mine_pillar_b(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[
    list[dict[str, Any]],  # bridge_train (7)
    list[dict[str, Any]],  # bridge_dev   (2)
    list[dict[str, Any]],  # vloop_train  (7)
    list[dict[str, Any]],  # vloop_dev    (2)
    list[dict[str, Any]],  # teacher_ll   (14)
    list[dict[str, Any]],  # logs         (18)
]:
    bridge_train: list[dict[str, Any]] = []
    bridge_dev: list[dict[str, Any]] = []
    vloop_train: list[dict[str, Any]] = []
    vloop_dev: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []

    print("\n=== [Pillar B] Mining 18 Hard Stateful & Meta-Computing Tasks (14 train / 4 dev) ===", flush=True)

    # --- B1: 6 Reactive Browser DOM + Counterfactual Pairs (4 train / 2 dev -> bridge) ---
    for sp in BROWSER_B1_SPECS:
        slug = sp["slug"]
        tid = f"s16-w16b-b1-{sp['idx']:02d}-browser-{slug_id(slug).replace('_', '-')}"
        with sparse_clone_wave16_repo(
            slug, sp["lic"], exts=sp["exts"], preferred_prefixes=sp["prefs"],
            min_files=2, max_files=4, used_repos=used_repos,
        ) as (collected, prov, _):
            up_key, up_txt = first_upstream_snippet(collected, 550)
            initial_world = {
                "browser": {
                    "local": dict(sp["initial_local"]),
                    "session": {},
                    "dom": {"title": "Blank", "body": {"tag": "body", "children": []}},
                },
                "events": sp["events"],
            }
            visible_world = {
                "browser": {"local": dict(sp["initial_local"]), "session": {}},
                "eventCount": len(sp["events"]),
            }
            prompt = (
                f"Execute the reactive browser UI app in `app.js` grounded in real OSS `{slug}` "
                f"(`{prov['license']}`, commit `{prov['commit_sha'][:10]}`). Load `app.js` via `code.load`, "
                "poll events with `event.recv`, acknowledge each event with `event.reply`, honor `time.sleep` timers, "
                "commit canonical DOM trees via `dom.commit` (`{eventId, state: {title, body: {tag:'body', children:[...]}}}`), "
                "verify both counterfactual state branches, and return the final JSON. `context.handover` is enabled."
            )
            row, st = record_and_verify_bridge_task(
                row_id=tid, split=sp["split"], track=PILLAR_B_TRACK, subtrack=sp["subtrack"],
                operator="reactive_browser_counterfactual", language="javascript",
                prompt=prompt,
                files={"app.js": sp["app_code"], up_key: up_txt},
                entry="app.js",
                declared_tools=sp["declared"],
                initial_world=initial_world,
                visible_world=visible_world,
                calls=sp["calls"],
                expected_return=sp["expected_return"],
                neg_return={"__wrong_dom__": True},
                prov=prov,
                handover_after_idx=5,
                extra_metadata={"dom_schema_canonical": True, "counterfactual_pair": sp["counterfactual_pair"]},
            )
            mark_repo_used(slug, used_repos)
            if sp["split"] == "train":
                bridge_train.append(row)
                teacher_rows.append(_bridge_teacher_row(row, f"Load `app.js` for `{slug}`, trace initial DOM + counterfactual state transition + timer, and commit canonical `children`-schema DOM snapshots."))
            else:
                bridge_dev.append(row)
            logs.append(st)
            print(f"  [PillarB B1 {sp['idx']:02d}/06] {sp['split']:5s} {tid:46s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    # --- B2 Part 1: 3 Whole-Repo Lifting (`codebase_to_free_pseudo`, 2 train / 1 dev -> vloop) ---
    for sp in FREE_PSEUDO_B2_SPECS:
        slug = sp["slug"]
        tid = f"s16-w16b-b2-{sp['idx']:02d}-pseudo-{slug_id(slug).replace('_', '-')}"
        if is_repo_used(slug, used_repos):
            raise RuntimeError(f"Pillar B2 repo overlap BEFORE clone: {slug}")
        WORK_ROOT.mkdir(parents=True, exist_ok=True)
        td = Path(tempfile.mkdtemp(prefix=f"w16b_fp_{slug_id(slug)[:14]}_", dir=str(WORK_ROOT)))
        try:
            rdir = td / "repo"
            subprocess.run(
                ["git", "clone", "--depth", "1", "--no-tags", "--single-branch", f"https://github.com/{slug}.git", str(rdir)],
                check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=75,
            )
            record_temp_disk(td)
            commit = subprocess.check_output(["git", "-C", str(rdir), "rev-parse", "HEAD"], text=True, stdin=subprocess.DEVNULL).strip()
            lic = detect_license_simple(rdir, sp["lic"])
            ws_raw = select_upstream_files(
                rdir,
                source_exts=sp["exts"],
                min_files=3,
                max_files=18,
                max_file_bytes=25_000,
                max_total_bytes=120_000,
            )
            collected = {f"upstream/{k}": v for k, v in ws_raw.items()}
            prov = {
                "repo": f"https://github.com/{slug}",
                "repo_url": f"https://github.com/{slug}",
                "slug": slug,
                "commit_sha": commit,
                "revision": commit,
                "license": lic,
                "upstream_source_files": len(ws_raw),
                "packed_files": sorted(ws_raw.keys()),
                "temp_clone_mib": round(record_temp_disk(td), 2),
            }
        finally:
            shutil.rmtree(td, ignore_errors=True)
        if True:
            src_txt_map = {k: v.decode("utf-8", errors="replace") for k, v in collected.items()}
            src_fp = compute_source_fingerprints(src_txt_map)
            audit = audit_free_pseudo_artifact(
                sp["spec_pseudo"], src_fp, max_compression_ratio=0.85, max_line_copy_ratio=0.25, max_shingle_copy_ratio=0.30,
            )
            if not audit["passed"]:
                raise RuntimeError(f"{tid}: reference spec.pseudo failed audit: {audit}")
            driver_py = build_free_pseudo_verifier_driver(
                src_fp, max_compression_ratio=0.85, max_line_copy_ratio=0.25, max_shingle_copy_ratio=0.30,
            )
            starter_files = {"verifier_driver.py": driver_py, "roundtrip.py": "def run_case(x):\n    return {}\n"}
            gold_files = {"spec.pseudo": sp["spec_pseudo"].strip() + "\n", "roundtrip.py": sp["roundtrip_py"], "verifier_driver.py": driver_py}
            contract = contract_py("verifier_driver.py")
            pub_cases = [observe_cli_case_live(gold_files, contract, stdin_bytes=json.dumps(p).encode("utf-8"), out_dir=out_dir) for p in sp["public_payloads"]]
            priv_cases = [observe_cli_case_live(gold_files, contract, stdin_bytes=json.dumps(p).encode("utf-8"), out_dir=out_dir) for p in sp["private_payloads"]]

            src_bundle = {k: v for k, v in collected.items()}
            tar_rel, tar_sha, _ws_bytes = write_artifact_tar_gz(src_bundle, out_dir, f"{tid}_src")
            st_rel, _st_sha, _st_bytes = write_artifact_tar_gz({k: v.encode("utf-8") for k, v in starter_files.items()}, out_dir, f"{tid}_starter")
            prompt = (
                f"Lift the multi-file real OSS repository `{slug}` (`{prov['license']}`, commit `{prov['commit_sha'][:10]}`) "
                "from `src://` into concise, structured `lm.pseudo/free` executable pseudocode (`dst://spec.pseudo`) "
                "with sections `MODULE`, `CONTRACT`, `PROCEDURE`, and `EDGE_CASES` (NO raw code fences, NO verbatim copying), "
                "plus the matching executable round-trip module `dst://roundtrip.py` implementing `run_case(payload)`. "
                "Do NOT modify the locked `dst://verifier_driver.py`. Keep reasoning concise and verify with `repo.run_test`."
            )
            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "schema": "lm-exe-large-repo/v1",
                "split": sp["split"],
                "track": PILLAR_B_TRACK,
                "subtrack": sp["subtrack"],
                "operator": "codebase_to_free_pseudo",
                "frontier_s2_mode": "codebase_to_free_pseudo",
                "env_type": "FreePseudoSpecEnv",
                "lineage": LINEAGE,
                "language": sp["lang"],
                "source_language": sp["lang"],
                "oss_repo": prov["repo"],
                "repo_url": prov["repo_url"],
                "oss_commit": prov["commit_sha"],
                "commit_sha": prov["commit_sha"],
                "oss_license": prov["license"],
                "license": prov["license"],
                "file_paths": list(prov["packed_files"]),
                "workspace_tar_sha256": tar_sha,
                "prompt": prompt,
                "messages": [{"role": "user", "content": prompt}],
                "metadata": {**prov, "frontier_s2_mode": "codebase_to_free_pseudo"},
                "verifier": {
                    "kind": "repo_transform_cli",
                    "frontier_s2_mode": "codebase_to_free_pseudo",
                    "workspace_tar_gz": tar_rel,
                    "target_starter_tar_gz": st_rel,
                    "target_contract": contract,
                    "source_fingerprints": src_fp,
                    "public_cases": pub_cases,
                    "private_cases": priv_cases,
                    "target_edit_files": ["spec.pseudo", "roundtrip.py"],
                    "timeout_s": 25.0,
                },
            }
            assert classify_interactive_env(row) == "large_repo_loop"
            write_map = {"dst://spec.pseudo": sp["spec_pseudo"].strip() + "\n", "dst://roundtrip.py": sp["roundtrip_py"]}
            gold_plan, neg_plan = make_gold_and_neg_plans(
                read_files=["dst://roundtrip.py"],
                gold_files=write_map,
                think_inspect=f"Inspect `src://` for `{slug}` and `dst://roundtrip.py`.",
                think_design=f"Distill `{slug}` into concise `dst://spec.pseudo` and exact `dst://roundtrip.py`.",
                think_verify="Run `repo.run_test`.",
                summary=f"Lifted `{slug}` into concise `dst://spec.pseudo` and verified `dst://roundtrip.py`.",
            )
            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=10)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)
            assert gr["passed"] and not nr["passed"], f"{tid}: vloop verification failed"

            mark_repo_used(slug, used_repos)
            if sp["split"] == "train":
                vloop_train.append(row)
                teacher_rows.append(_vloop_teacher_row(
                    row,
                    read_paths=["dst://roundtrip.py"],
                    write_files=write_map,
                    think_inspect=f"Read `dst://roundtrip.py` and lift `{slug}` behavior concisely without dumping raw code.",
                    think_design=f"Emit structured `dst://spec.pseudo` (MODULE/CONTRACT/PROCEDURE/EDGE_CASES) and `dst://roundtrip.py`.",
                    summary=f"Completed concise `lm.pseudo/free` lifting and round-trip verification for `{slug}`.",
                    max_chars=6000,
                ))
            else:
                vloop_dev.append(row)
            logs.append({
                "id": tid, "track": PILLAR_B_TRACK, "subtrack": sp["subtrack"], "split": sp["split"],
                "env_type": "FreePseudoSpecEnv", "language": sp["lang"], "oss_repo": prov["repo"],
                "repo_url": prov["repo_url"], "oss_commit": prov["commit_sha"], "commit_sha": prov["commit_sha"],
                "oss_license": prov["license"], "license": prov["license"], "file_paths": list(prov["packed_files"]),
                "gold_passed": True, "neg_rejected": True,
            })
            print(f"  [PillarB B2 {sp['idx']:02d}/06] {sp['split']:5s} {tid:46s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    # --- B2 Part 2: 3 HVar Specialization (`native_hvar_specialization`, 2 train / 1 dev -> vloop) ---
    for sp in HVAR_B2_SPECS:
        slug = sp["slug"]
        tid = f"s16-w16b-b2-{sp['idx']:02d}-hvar-{slug_id(slug).replace('_', '-')}"
        with sparse_clone_wave16_repo(
            slug, sp["lic"], exts=sp["exts"], preferred_prefixes=sp["prefs"],
            min_files=2, max_files=4, used_repos=used_repos,
        ) as (collected, prov, _):
            contract = contract_py("main.py")
            pub_cases = [observe_cli_case_live({"main.py": sp["gold_py"]}, contract, stdin_bytes=json.dumps(p).encode("utf-8"), out_dir=out_dir) for p in sp["public_inputs"]]
            priv_cases = [observe_cli_case_live({"main.py": sp["gold_py"]}, contract, stdin_bytes=json.dumps(p).encode("utf-8"), out_dir=out_dir) for p in sp["private_inputs"]]
            src_bundle = {**collected, "hvar_spec.txt": sp["hvar_doc"].encode("utf-8")}
            tar_rel, tar_sha, _ws_bytes = write_artifact_tar_gz(src_bundle, out_dir, f"{tid}_src")
            st_rel, _st_sha, _st_bytes = write_artifact_tar_gz({"main.py": sp["starter_py"].encode("utf-8")}, out_dir, f"{tid}_starter")
            prompt = (
                f"Perform native HVar specialization grounded in real OSS `{slug}` (`{prov['license']}`, "
                f"commit `{prov['commit_sha'][:10]}`). Read `src://hvar_spec.txt` and `dst://main.py`, "
                "bind the static HVar configuration directly into a fast specialized `dst://main.py` residual implementation, "
                "and verify via `repo.run_test`."
            )
            row = {
                "id": tid,
                "task_id": tid,
                "schema": "lm-exe-large-repo/v1",
                "split": sp["split"],
                "track": PILLAR_B_TRACK,
                "subtrack": sp["subtrack"],
                "operator": "native_hvar_specialization",
                "env_type": "TransformRepoEnv",
                "lineage": LINEAGE,
                "language": "python",
                "source_language": sp["lang"],
                "oss_repo": prov["repo"],
                "repo_url": prov["repo_url"],
                "oss_commit": prov["commit_sha"],
                "commit_sha": prov["commit_sha"],
                "oss_license": prov["license"],
                "license": prov["license"],
                "file_paths": list(prov["packed_files"]),
                "workspace_tar_sha256": tar_sha,
                "prompt": prompt,
                "messages": [{"role": "user", "content": prompt}],
                "metadata": {**prov, "operator": "native_hvar_specialization"},
                "verifier": {
                    "kind": "repo_transform_cli",
                    "workspace_tar_gz": tar_rel,
                    "target_starter_tar_gz": st_rel,
                    "target_contract": contract,
                    "public_cases": pub_cases,
                    "private_cases": priv_cases,
                    "target_edit_files": ["main.py"],
                    "timeout_s": 25.0,
                },
            }
            assert classify_interactive_env(row) == "large_repo_loop"
            write_map = {"dst://main.py": sp["gold_py"]}
            gold_plan, neg_plan = make_gold_and_neg_plans(
                read_files=["src://hvar_spec.txt", "dst://main.py"],
                gold_files=write_map,
                think_inspect=f"Inspect static HVar contract `src://hvar_spec.txt` for `{slug}`.",
                think_design=f"Bind static HVars directly into specialized `dst://main.py`.",
                think_verify="Run `repo.run_test`.",
                summary=f"Specialized `{slug}` static HVars into `dst://main.py`.",
            )
            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=10)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)
            assert gr["passed"] and not nr["passed"], f"{tid}: HVar vloop verification failed"

            mark_repo_used(slug, used_repos)
            if sp["split"] == "train":
                vloop_train.append(row)
                teacher_rows.append(_vloop_teacher_row(
                    row,
                    read_paths=["src://hvar_spec.txt", "dst://main.py"],
                    write_files=write_map,
                    think_inspect=f"Inspect `src://hvar_spec.txt` for `{slug}` static HVar bindings.",
                    think_design=f"Compile static HVar contract directly into residual `dst://main.py`.",
                    summary=f"Verified HVar specialization in `dst://main.py` for `{slug}`.",
                    max_chars=6000,
                ))
            else:
                vloop_dev.append(row)
            logs.append({
                "id": tid, "track": PILLAR_B_TRACK, "subtrack": sp["subtrack"], "split": sp["split"],
                "env_type": "TransformRepoEnv", "language": "python", "oss_repo": prov["repo"],
                "repo_url": prov["repo_url"], "oss_commit": prov["commit_sha"], "commit_sha": prov["commit_sha"],
                "oss_license": prov["license"], "license": prov["license"], "file_paths": list(prov["packed_files"]),
                "gold_passed": True, "neg_rejected": True,
            })
            print(f"  [PillarB B2 {sp['idx']:02d}/06] {sp['split']:5s} {tid:46s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    # --- B3 Part 1: 3 Real-OSS Futamura F2/F3 Interpreter Specialization (3 train -> vloop) ---
    for sp in FUTAMURA_B3_SPECS:
        slug = sp["slug"]
        tid = f"s16-w16b-b3-{sp['idx']:02d}-{sp['proj'].lower()}-{slug_id(slug).replace('_', '-')}"
        with sparse_clone_wave16_repo(
            slug, sp["lic"], exts=sp["exts"], preferred_prefixes=sp["prefs"],
            min_files=2, max_files=4, used_repos=used_repos,
        ) as (collected, prov, _):
            if sp["lang"] == "go":
                entry_name = "main.go"
                contract = contract_go("main.go")
                starter_code = sp["starter_go"]
                gold_code = sp["gold_go"]
                starter_dict = {"main.go": starter_code.encode("utf-8"), "go.mod": b"module w16bexpr\n\ngo 1.22\n"}
                gold_dict = {"main.go": gold_code, "go.mod": "module w16bexpr\n\ngo 1.22\n"}
            else:
                entry_name = "main.py"
                contract = contract_py("main.py")
                starter_code = sp["starter_py"]
                gold_code = sp["gold_py"]
                starter_dict = {"main.py": starter_code.encode("utf-8")}
                gold_dict = {"main.py": gold_code}
            pub_cases = [observe_cli_case_live(gold_dict, contract, stdin_bytes=json.dumps(p).encode("utf-8"), out_dir=out_dir) for p in sp["public_inputs"]]
            priv_cases = [observe_cli_case_live(gold_dict, contract, stdin_bytes=json.dumps(p).encode("utf-8"), out_dir=out_dir) for p in sp["private_inputs"]]
            src_bundle = {**collected, "interpreter_spec.txt": sp["interp_doc"].encode("utf-8")}
            tar_rel, tar_sha, _ws_bytes = write_artifact_tar_gz(src_bundle, out_dir, f"{tid}_src")
            st_rel, _st_sha, _st_bytes = write_artifact_tar_gz(starter_dict, out_dir, f"{tid}_starter")
            prompt = (
                f"Perform Futamura {sp['proj']} interpreter specialization grounded in real OSS `{slug}` (`{prov['license']}`, "
                f"commit `{prov['commit_sha'][:10]}`). Inspect `src://interpreter_spec.txt` and `dst://{entry_name}`, "
                f"implement the {sp['proj']} partial evaluator / compiler-generator in `dst://{entry_name}`, "
                "and verify on public & unseen guest programs via `repo.run_test`."
            )
            row = {
                "id": tid,
                "task_id": tid,
                "schema": "lm-exe-large-repo/v1",
                "split": "train",
                "track": PILLAR_B_TRACK,
                "subtrack": sp["subtrack"],
                "operator": f"futamura_{sp['proj'].lower()}_specialize",
                "env_type": "TransformRepoEnv",
                "lineage": LINEAGE,
                "language": sp["lang"],
                "source_language": sp["lang"],
                "oss_repo": prov["repo"],
                "repo_url": prov["repo_url"],
                "oss_commit": prov["commit_sha"],
                "commit_sha": prov["commit_sha"],
                "oss_license": prov["license"],
                "license": prov["license"],
                "file_paths": list(prov["packed_files"]),
                "workspace_tar_sha256": tar_sha,
                "prompt": prompt,
                "messages": [{"role": "user", "content": prompt}],
                "metadata": {**prov, "projection": sp["proj"]},
                "verifier": {
                    "kind": "repo_transform_cli",
                    "workspace_tar_gz": tar_rel,
                    "target_starter_tar_gz": st_rel,
                    "target_contract": contract,
                    "public_cases": pub_cases,
                    "private_cases": priv_cases,
                    "target_edit_files": [entry_name],
                    "timeout_s": 30.0,
                },
            }
            assert classify_interactive_env(row) == "large_repo_loop"
            write_map = {f"dst://{entry_name}": gold_code}
            gold_plan, neg_plan = make_gold_and_neg_plans(
                read_files=["src://interpreter_spec.txt", f"dst://{entry_name}"],
                gold_files=write_map,
                think_inspect=f"Inspect `src://interpreter_spec.txt` for Futamura {sp['proj']} on `{slug}`.",
                think_design=f"Write {sp['proj']} partial evaluator / cogen into `dst://{entry_name}`.",
                think_verify="Run `repo.run_test`.",
                summary=f"Implemented Futamura {sp['proj']} specializer for `{slug}`.",
            )
            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=10)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)
            assert gr["passed"] and not nr["passed"], f"{tid}: Futamura F2/F3 verification failed"

            mark_repo_used(slug, used_repos)
            vloop_train.append(row)
            teacher_rows.append(_vloop_teacher_row(
                row,
                read_paths=["src://interpreter_spec.txt", f"dst://{entry_name}"],
                write_files=write_map,
                think_inspect=f"Read `src://interpreter_spec.txt` for Futamura {sp['proj']} specialization on `{slug}`.",
                think_design=f"Implement {sp['proj']} static folding + residual compilation in `dst://{entry_name}`.",
                summary=f"Futamura {sp['proj']} specializer verified on unseen programs for `{slug}`.",
                max_chars=6500,
            ))
            logs.append({
                "id": tid, "track": PILLAR_B_TRACK, "subtrack": sp["subtrack"], "split": "train",
                "env_type": "TransformRepoEnv", "language": sp["lang"], "oss_repo": prov["repo"],
                "repo_url": prov["repo_url"], "oss_commit": prov["commit_sha"], "commit_sha": prov["commit_sha"],
                "oss_license": prov["license"], "license": prov["license"], "file_paths": list(prov["packed_files"]),
                "gold_passed": True, "neg_rejected": True,
            })
            print(f"  [PillarB B3 {sp['idx']:02d}/06] train {tid:46s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    # --- B3 Part 2: 3 Embedded `coro.*` Harnesses (3 train -> bridge + live `context.handover`) ---
    for sp in CORO_B3_SPECS:
        slug = sp["slug"]
        tid = f"s16-w16b-b3-{sp['idx']:02d}-coro-{slug_id(slug).replace('_', '-')}"
        with sparse_clone_wave16_repo(
            slug, sp["lic"], exts=sp["exts"], preferred_prefixes=sp["prefs"],
            min_files=2, max_files=4, used_repos=used_repos,
        ) as (collected, prov, _):
            up_key, up_txt = first_upstream_snippet(collected, 500)
            entry_file = "harness.py" if sp["lang"] == "python" else ("harness.js" if sp["lang"] == "javascript" else "harness.go")
            prompt = (
                f"Execute the multi-level embedded `coro.*` orchestration harness in `{entry_file}` grounded in real OSS "
                f"`{slug}` (`{prov['license']}`, commit `{prov['commit_sha'][:10]}`). Load `{entry_file}` via `code.load`, "
                "drive `coro.spawn`, `coro.fork`/`coro.resume`/`coro.yield`/`coro.list`/`coro.close` together with real "
                "FS/DB/HTTP/timer effects, and return the verified summary JSON. `context.handover` is enabled."
            )
            row, st = record_and_verify_bridge_task(
                row_id=tid, split="train", track=PILLAR_B_TRACK, subtrack=sp["subtrack"],
                operator="embedded_coro_orchestration", language=sp["lang"],
                prompt=prompt,
                files={entry_file: sp["app_code"], up_key: up_txt},
                entry=entry_file,
                declared_tools=sp["declared"],
                initial_world=sp["initial_world"],
                visible_world=sp["visible_world"],
                calls=sp["calls"],
                expected_return=sp["expected_return"],
                neg_return={"__wrong_coro__": True},
                prov=prov,
                handover_after_idx=6,
                extra_metadata={"coro_multilevel": True},
            )
            mark_repo_used(slug, used_repos)
            bridge_train.append(row)
            teacher_rows.append(_bridge_teacher_row(row, f"Load `{entry_file}` for `{slug}`, orchestrate parent/child `coro.*` frames with side effects, close all frames cleanly, and return summary JSON."))
            logs.append(st)
            print(f"  [PillarB B3 {sp['idx']:02d}/06] train {tid:46s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    assert (len(bridge_train), len(bridge_dev)) == (7, 2)
    assert (len(vloop_train), len(vloop_dev)) == (7, 2)
    assert len(teacher_rows) == 14
    return bridge_train, bridge_dev, vloop_train, vloop_dev, teacher_rows, logs
