#!/usr/bin/env python3
"""Wave 15 Track B — Multi-Request Fullstack & Stateful Dev-Server Counterfactuals (Python Part: 30 tasks, 8 families, 15 pairs).

Directly targets Stage 12's 0/4 dev-server / fullstack failure cluster without duplicating
any Wave 5 families:
  - Multi-request HTTP dispatch chains: POST create -> PATCH/PUT mutate -> GET inspect -> DELETE / conflict (409/403/422/401)
  - Real in-memory SQLite (`sqlite3`) + virtual FS (`fs.readText`/`fs.writeText`), KV (`kv_get`/`kv_set`),
    `env.get` config, auth cookies/session tokens, webhook `http.request` POSTs (including retry vs abort)
  - Exact JSON serialization counterfactuals: `json.dumps(..., sort_keys=True)` default `", "`/`": "`
    vs compact `json.dumps(..., separators=(",", ":"), sort_keys=True)` AND exact header casing
  - Parallel batched tool calls (`batch_parallel_reads=True`) for independent reads (`code.load`, `env.get`, `fs.readText`, `kv_get`)

Strictly sequential (`workers=1`, low RAM). Also optionally runs companion JS/TS Track B builder
(`tools/build-wave15-fullstack-js.mjs`) to produce combined `track-b-fullstack.jsonl` (60 tasks, 16 families, 30 pairs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from tinker_py.execution import export_python_example  # noqa: E402

DEFAULT_OUT_DIR = _REPO_ROOT / "runs" / "wave15-deep-oss-fullstack"


def _json_compact(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha256(val: Any) -> str:
    txt = val if isinstance(val, str) else _json_compact(val)
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def _urllib_headers(headers: dict[str, str]) -> dict[str, str]:
    req = urllib.request.Request("https://example.invalid", headers=headers)
    return {str(k): str(v) for k, v in req.header_items()}


def _make_padding_modules(pkg: str, words: list[str]) -> dict[str, str]:
    files: dict[str, str] = {f"{pkg}/__init__.py": f'"""Wave 15 dev-server package {pkg}."""\n'}
    for idx, w in enumerate(words, start=1):
        files[f"{pkg}/contrib/{w}_helper.py"] = (
            f'"""Helper module {w} for {pkg}."""\n'
            f'POLICY_{w.upper()} = {{"name": "{w}", "tier": {idx}, "active": True}}\n\n'
            f"def describe_{w}(tag: str) -> str:\n"
            f'    return f"{pkg}:{w}:{{tag}}"\n'
        )
    files[f"{pkg}/contrib/__init__.py"] = '"""Contrib helpers."""\n'
    return files


def _build_devserver_domain_files(dom: dict[str, Any]) -> dict[str, str]:
    pkg = dom["pkg"]
    files = _make_padding_modules(pkg, dom["pad_words"])

    files[f"{pkg}/config.py"] = (
        f'SERVICE_NAME = "{dom["service"]}"\n'
        f'ENV_REGION_KEY = "{dom["env_key"]}"\n'
        f'FS_POLICY_PATH = "{dom["fs_in"]}"\n'
        f'FS_AUDIT_PATH = "{dom["fs_out"]}"\n'
        f'KV_REV_KEY = "{dom["kv_key"]}"\n'
        f'WEBHOOK_URL = "{dom["webhook_url"]}"\n'
        f'COOKIE_NAME = "{dom["cookie_name"]}"\n'
    )

    files[f"{pkg}/serializer.py"] = (
        "import json\n\n"
        "def encode_wire(obj: dict, compact_wire: bool) -> str:\n"
        "    if compact_wire:\n"
        '        return json.dumps(obj, sort_keys=True, separators=(",", ":"))\n'
        "    return json.dumps(obj, sort_keys=True)\n\n"
        "def make_response(status: int, body: dict, compact_wire: bool, extra_headers: dict | None = None) -> dict:\n"
        "    hdrs = {\n"
        '        "Content-Type": "application/json; charset=utf-8",\n'
        '        "X-Wire-Mode": "compact" if compact_wire else "spaced",\n'
        "    }\n"
        "    if extra_headers:\n"
        "        for k, v in extra_headers.items():\n"
        "            hdrs[k] = v\n"
        '    return {"status": status, "headers": hdrs, "body": encode_wire(body, compact_wire)}\n'
    )

    files[f"{pkg}/auth.py"] = (
        f"from {pkg}.config import COOKIE_NAME\n\n"
        "SESSION_TOKENS = {\n"
        '    "tok-admin-01": {"user": "ada", "role": "admin"},\n'
        '    "tok-ops-02": {"user": "grace", "role": "ops"},\n'
        '    "tok-viewer-03": {"user": "linus", "role": "viewer"},\n'
        "}\n\n"
        "def parse_cookie_session(headers: dict) -> dict | None:\n"
        '    raw = ""\n'
        "    for k, v in headers.items():\n"
        '        if k.lower() == "cookie":\n'
        "            raw = str(v)\n"
        "            break\n"
        "    if not raw:\n"
        "        return None\n"
        '    for part in raw.split(";"):\n'
        "        part = part.strip()\n"
        '        if "=" in part:\n'
        '            ck, cv = part.split("=", 1)\n'
        "            if ck.strip() == COOKIE_NAME:\n"
        "                return SESSION_TOKENS.get(cv.strip())\n"
        "    return None\n\n"
        "def require_role(headers: dict, allowed_roles: tuple) -> tuple:\n"
        "    sess = parse_cookie_session(headers)\n"
        "    if sess is None:\n"
        '        return None, (401, "missing_or_invalid_session")\n'
        '    if sess["role"] not in allowed_roles:\n'
        '        return sess, (403, "insufficient_role")\n'
        "    return sess, None\n"
    )

    files[f"{pkg}/store.py"] = (
        "import json\n"
        "import sqlite3\n\n"
        "class SqliteResourceStore:\n"
        "    def __init__(self) -> None:\n"
        '        self.conn = sqlite3.connect(":memory:")\n'
        "        self.conn.execute(\n"
        '            "CREATE TABLE resources ("\n'
        '            "  rid TEXT PRIMARY KEY,"\n'
        '            "  owner TEXT NOT NULL,"\n'
        '            "  amount INTEGER NOT NULL,"\n'
        '            "  state TEXT NOT NULL,"\n'
        '            "  version INTEGER NOT NULL,"\n'
        '            "  idem_key TEXT UNIQUE"\n'
        '            ")"\n'
        "        )\n\n"
        "    def get(self, rid: str) -> dict | None:\n"
        '        cur = self.conn.execute("SELECT rid, owner, amount, state, version, idem_key FROM resources WHERE rid = ?", (rid,))\n'
        "        row = cur.fetchone()\n"
        "        if row is None:\n"
        "            return None\n"
        '        return {"rid": row[0], "owner": row[1], "amount": row[2], "state": row[3], "version": row[4], "idem_key": row[5]}\n\n'
        "    def find_by_idem(self, idem_key: str) -> dict | None:\n"
        '        cur = self.conn.execute("SELECT rid, owner, amount, state, version, idem_key FROM resources WHERE idem_key = ?", (idem_key,))\n'
        "        row = cur.fetchone()\n"
        "        if row is None:\n"
        "            return None\n"
        '        return {"rid": row[0], "owner": row[1], "amount": row[2], "state": row[3], "version": row[4], "idem_key": row[5]}\n\n'
        "    def create(self, rid: str, owner: str, amount: int, state: str, idem_key: str | None) -> dict:\n"
        "        self.conn.execute(\n"
        '            "INSERT INTO resources(rid, owner, amount, state, version, idem_key) VALUES (?, ?, ?, ?, 1, ?)",\n'
        "            (rid, owner, amount, state, idem_key),\n"
        "        )\n"
        "        return self.get(rid)\n\n"
        "    def update(self, rid: str, amount: int, state: str) -> dict:\n"
        "        self.conn.execute(\n"
        '            "UPDATE resources SET amount = ?, state = ?, version = version + 1 WHERE rid = ?",\n'
        "            (amount, state, rid),\n"
        "        )\n"
        "        return self.get(rid)\n\n"
        "    def delete(self, rid: str) -> bool:\n"
        '        cur = self.conn.execute("DELETE FROM resources WHERE rid = ?", (rid,))\n'
        "        return cur.rowcount > 0\n\n"
        "    def count_all(self) -> int:\n"
        '        return int(self.conn.execute("SELECT COUNT(*) FROM resources").fetchone()[0])\n'
    )

    files[f"{pkg}/webhook.py"] = (
        "import json\n"
        "import urllib.error\n"
        "import urllib.request\n"
        f"from {pkg}.config import SERVICE_NAME, WEBHOOK_URL\n"
        f"from {pkg}.serializer import encode_wire\n\n"
        "def send_webhook(event: dict, region: str, compact_wire: bool, max_attempts: int = 2) -> dict:\n"
        "    body_text = encode_wire(event, compact_wire)\n"
        "    attempts = 0\n"
        "    last_status = 0\n"
        "    while attempts < max_attempts:\n"
        "        attempts += 1\n"
        "        req = urllib.request.Request(\n"
        "            WEBHOOK_URL,\n"
        '            data=body_text.encode("utf-8"),\n'
        "            headers={\n"
        '                "Content-Type": "application/json",\n'
        '                "X-Service": SERVICE_NAME,\n'
        '                "X-Region": region,\n'
        '                "X-Attempt": str(attempts),\n'
        "            },\n"
        '            method="POST",\n'
        "        )\n"
        "        try:\n"
        "            with urllib.request.urlopen(req) as resp:\n"
        "                last_status = int(resp.getcode())\n"
        '                return {"ok": True, "status": last_status, "attempts": attempts, "wireLen": len(body_text)}\n'
        "        except urllib.error.HTTPError as err:\n"
        "            last_status = int(err.code)\n"
        "            if last_status not in (502, 503):\n"
        "                break\n"
        '    return {"ok": False, "status": last_status, "attempts": attempts, "wireLen": len(body_text)}\n'
    )

    files[f"{pkg}/router.py"] = (
        "import json\n"
        f"from {pkg}.auth import require_role\n"
        f"from {pkg}.config import COOKIE_NAME, SERVICE_NAME\n"
        f"from {pkg}.serializer import make_response\n"
        f"from {pkg}.webhook import send_webhook\n\n"
        "def dispatch_request(store, req: dict, policy: dict, region: str, compact_wire: bool) -> dict:\n"
        '    method = str(req["method"]).upper()\n'
        '    path = str(req["path"])\n'
        '    headers = req.get("headers") or {}\n'
        '    body = req.get("body") or {}\n'
        '    max_amount = int(policy["max_amount"])\n'
        '    parts = [p for p in path.strip("/").split("/") if p]\n\n'
        '    if method == "POST" and parts == ["login"]:\n'
        '        role = str(body.get("role", "viewer"))\n'
        '        tok_map = {"admin": "tok-admin-01", "ops": "tok-ops-02", "viewer": "tok-viewer-03"}\n'
        "        tok = tok_map.get(role)\n"
        "        if not tok:\n"
        '            return make_response(422, {"error": "unknown_role"}, compact_wire)\n'
        '        cookie = f"{COOKIE_NAME}={tok}; HttpOnly; SameSite=Strict"\n'
        '        return make_response(200, {"logged_in": True, "role": role}, compact_wire, {"Set-Cookie": cookie})\n\n'
        '    if method == "POST" and parts == ["resources"]:\n'
        '        sess, auth_err = require_role(headers, ("admin", "ops"))\n'
        "        if auth_err:\n"
        '            return make_response(auth_err[0], {"error": auth_err[1]}, compact_wire)\n'
        '        rid = str(body.get("id", ""))\n'
        '        amount = int(body.get("amount", -1))\n'
        "        if not rid or amount <= 0 or amount > max_amount:\n"
        '            return make_response(422, {"error": "invalid_amount_or_id", "max": max_amount}, compact_wire)\n'
        "        idem_key = None\n"
        "        for hk, hv in headers.items():\n"
        '            if hk.lower() == "idempotency-key":\n'
        "                idem_key = str(hv)\n"
        "                break\n"
        "        if idem_key:\n"
        "            existing = store.find_by_idem(idem_key)\n"
        "            if existing:\n"
        '                if existing["rid"] == rid and existing["amount"] == amount:\n'
        '                    return make_response(200, {"replayed": True, "resource": existing}, compact_wire, {"X-Idempotent-Replay": "true"})\n'
        '                return make_response(409, {"error": "idempotency_conflict", "existing_id": existing["rid"]}, compact_wire)\n'
        "        if store.get(rid) is not None:\n"
        '            return make_response(409, {"error": "duplicate_id", "id": rid}, compact_wire)\n'
        '        created = store.create(rid, sess["user"], amount, "open", idem_key)\n'
        '        return make_response(201, {"created": True, "resource": created}, compact_wire, {"ETag": "v1"})\n\n'
        '    if len(parts) == 2 and parts[0] == "resources":\n'
        "        rid = parts[1]\n"
        '        if method == "GET":\n'
        '            sess, auth_err = require_role(headers, ("admin", "ops", "viewer"))\n'
        "            if auth_err:\n"
        '                return make_response(auth_err[0], {"error": auth_err[1]}, compact_wire)\n'
        "            rec = store.get(rid)\n"
        "            if rec is None:\n"
        '                return make_response(404, {"error": "not_found", "id": rid}, compact_wire)\n'
        '            return make_response(200, {"resource": rec, "service": SERVICE_NAME}, compact_wire, {"ETag": f"v{rec[\'version\']}"})\n\n'
        '        if method in ("PATCH", "PUT"):\n'
        '            sess, auth_err = require_role(headers, ("admin", "ops"))\n'
        "            if auth_err:\n"
        '                return make_response(auth_err[0], {"error": auth_err[1]}, compact_wire)\n'
        "            rec = store.get(rid)\n"
        "            if rec is None:\n"
        '                return make_response(404, {"error": "not_found", "id": rid}, compact_wire)\n'
        "            if_match = None\n"
        "            for hk, hv in headers.items():\n"
        '                if hk.lower() == "if-match":\n'
        "                    if_match = str(hv)\n"
        "                    break\n"
        '            expected_etag = f"v{rec[\'version\']}"\n'
        "            if if_match is not None and if_match != expected_etag:\n"
        '                return make_response(409, {"error": "etag_mismatch", "expected": expected_etag}, compact_wire)\n'
        '            new_amount = int(body.get("amount", rec["amount"]))\n'
        '            new_state = str(body.get("state", rec["state"]))\n'
        '            if new_amount <= 0 or new_amount > max_amount or new_state not in ("open", "approved", "locked"):\n'
        '                return make_response(422, {"error": "invalid_patch"}, compact_wire)\n'
        '            if new_state == "approved" and rec["owner"] == sess["user"] and policy.get("forbid_self_approve"):\n'
        '                return make_response(403, {"error": "self_approval_forbidden"}, compact_wire)\n'
        '            if bool(body.get("notify_webhook")):\n'
        '                ev = {"id": rid, "amount": new_amount, "state": new_state, "service": SERVICE_NAME}\n'
        "                wh = send_webhook(ev, region, compact_wire, max_attempts=2)\n"
        '                if not wh["ok"]:\n'
        '                    return make_response(502, {"error": "webhook_aborted", "rollback": True, "attempts": wh["attempts"]}, compact_wire)\n'
        "                updated = store.update(rid, new_amount, new_state)\n"
        '                return make_response(200, {"updated": True, "resource": updated, "webhook": wh}, compact_wire, {"ETag": f"v{updated[\'version\']}"})\n'
        "            updated = store.update(rid, new_amount, new_state)\n"
        '            return make_response(200, {"updated": True, "resource": updated}, compact_wire, {"ETag": f"v{updated[\'version\']}"})\n\n'
        '        if method == "DELETE":\n'
        '            sess, auth_err = require_role(headers, ("admin",))\n'
        "            if auth_err:\n"
        '                return make_response(auth_err[0], {"error": auth_err[1]}, compact_wire)\n'
        "            if not store.delete(rid):\n"
        '                return make_response(404, {"error": "not_found", "id": rid}, compact_wire)\n'
        '            return make_response(200, {"deleted": True, "id": rid}, compact_wire)\n\n'
        '    return make_response(404, {"error": "route_not_found"}, compact_wire)\n'
    )

    files[f"{pkg}/app.py"] = (
        "import json\n"
        "import os\n"
        f"from {pkg}.config import ENV_REGION_KEY, FS_AUDIT_PATH, FS_POLICY_PATH, KV_REV_KEY, SERVICE_NAME\n"
        f"from {pkg}.router import dispatch_request\n"
        f"from {pkg}.serializer import encode_wire\n"
        f"from {pkg}.store import SqliteResourceStore\n\n"
        "def run_server_session(requests: list, compact_wire: bool) -> dict:\n"
        '    region = os.environ.get(ENV_REGION_KEY) or "us-east"\n'
        "    policy = json.loads(host.fs_read_text(FS_POLICY_PATH))\n"
        "    prev_rev = int(host.kv_get(KV_REV_KEY) or 0)\n"
        "    store = SqliteResourceStore()\n"
        "    responses = []\n"
        "    for req in requests:\n"
        "        responses.append(dispatch_request(store, req, policy, region, compact_wire))\n"
        "    next_rev = prev_rev + len(responses)\n"
        "    summary = {\n"
        '        "service": SERVICE_NAME,\n'
        '        "region": region,\n'
        '        "rev": next_rev,\n'
        '        "statuses": [r["status"] for r in responses],\n'
        '        "remaining": store.count_all(),\n'
        '        "bodyLens": [len(r["body"]) for r in responses],\n'
        "    }\n"
        "    audit_text = encode_wire(summary, compact_wire)\n"
        "    host.fs_write_text(FS_AUDIT_PATH, audit_text)\n"
        "    host.kv_set(KV_REV_KEY, next_rev)\n"
        "    return {\n"
        '        "summary": summary,\n'
        '        "auditLen": len(audit_text),\n'
        '        "responses": responses,\n'
        "    }\n"
    )
    return files


def _build_py_track_b_specs() -> list[dict[str, Any]]:
    domains = [
        {
            "family": "wave15-fs-py/invoice-idempotency-api",
            "slug": "inv-idem",
            "pkg": "inv_api",
            "service": "invoice-api",
            "env_key": "INV_API_REGION",
            "region": "us-east-1",
            "fs_in": "/etc/invoice/policy.json",
            "fs_out": "/var/audit/invoice_summary.json",
            "kv_key": "inv:rev",
            "webhook_url": "https://hooks.billing.test/v1/invoice",
            "cookie_name": "inv_sid",
            "policy": {"max_amount": 500, "forbid_self_approve": False},
            "prev_rev": 10,
            "pad_words": ["tax", "ledger", "pdf", "currency"],
            "pairs": [
                {
                    "kind": "idem-replay-vs-409-conflict",
                    "a_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "inv_sid=tok-admin-01", "Idempotency-Key": "ik-100"}, "body": {"id": "inv-1", "amount": 250}},
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "inv_sid=tok-admin-01", "Idempotency-Key": "ik-100"}, "body": {"id": "inv-1", "amount": 250}},
                        {"method": "GET", "path": "/resources/inv-1", "headers": {"Cookie": "inv_sid=tok-viewer-03"}},
                    ],
                    "a_compact": True, "a_wh": [],
                    "b_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "inv_sid=tok-admin-01", "Idempotency-Key": "ik-100"}, "body": {"id": "inv-1", "amount": 250}},
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "inv_sid=tok-admin-01", "Idempotency-Key": "ik-100"}, "body": {"id": "inv-1", "amount": 300}},
                        {"method": "GET", "path": "/resources/inv-1", "headers": {"Cookie": "inv_sid=tok-viewer-03"}},
                    ],
                    "b_compact": True, "b_wh": [],
                },
                {
                    "kind": "json-compact-vs-spaced-wire",
                    "a_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "inv_sid=tok-ops-02"}, "body": {"id": "inv-2", "amount": 180}},
                        {"method": "PATCH", "path": "/resources/inv-2", "headers": {"Cookie": "inv_sid=tok-admin-01"}, "body": {"amount": 210, "state": "approved", "notify_webhook": True}},
                        {"method": "GET", "path": "/resources/inv-2", "headers": {"Cookie": "inv_sid=tok-viewer-03"}},
                    ],
                    "a_compact": True, "a_wh": [{"status": 200, "body": '{"ack":true}'}],
                    "b_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "inv_sid=tok-ops-02"}, "body": {"id": "inv-2", "amount": 180}},
                        {"method": "PATCH", "path": "/resources/inv-2", "headers": {"Cookie": "inv_sid=tok-admin-01"}, "body": {"amount": 210, "state": "approved", "notify_webhook": True}},
                        {"method": "GET", "path": "/resources/inv-2", "headers": {"Cookie": "inv_sid=tok-viewer-03"}},
                    ],
                    "b_compact": False, "b_wh": [{"status": 200, "body": '{"ack":true}'}],
                },
            ],
        },
        {
            "family": "wave15-fs-py/session-cookie-vault",
            "slug": "sess-vault",
            "pkg": "vault_api",
            "service": "vault-api",
            "env_key": "VAULT_REGION",
            "region": "eu-west-1",
            "fs_in": "/etc/vault/policy.json",
            "fs_out": "/var/audit/vault_summary.json",
            "kv_key": "vault:rev",
            "webhook_url": "https://hooks.sec.test/v1/vault",
            "cookie_name": "v_sess",
            "policy": {"max_amount": 1000, "forbid_self_approve": False},
            "prev_rev": 22,
            "pad_words": ["kms", "rotation", "token", "cipher"],
            "pairs": [
                {
                    "kind": "admin-delete-200-vs-ops-403",
                    "a_reqs": [
                        {"method": "POST", "path": "/login", "headers": {}, "body": {"role": "admin"}},
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "v_sess=tok-admin-01"}, "body": {"id": "sec-9", "amount": 400}},
                        {"method": "DELETE", "path": "/resources/sec-9", "headers": {"Cookie": "v_sess=tok-admin-01"}},
                        {"method": "GET", "path": "/resources/sec-9", "headers": {"Cookie": "v_sess=tok-admin-01"}},
                    ],
                    "a_compact": False, "a_wh": [],
                    "b_reqs": [
                        {"method": "POST", "path": "/login", "headers": {}, "body": {"role": "ops"}},
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "v_sess=tok-ops-02"}, "body": {"id": "sec-9", "amount": 400}},
                        {"method": "DELETE", "path": "/resources/sec-9", "headers": {"Cookie": "v_sess=tok-ops-02"}},
                        {"method": "GET", "path": "/resources/sec-9", "headers": {"Cookie": "v_sess=tok-ops-02"}},
                    ],
                    "b_compact": False, "b_wh": [],
                },
                {
                    "kind": "valid-cookie-vs-missing-cookie-401",
                    "a_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "v_sess=tok-admin-01"}, "body": {"id": "sec-10", "amount": 150}},
                        {"method": "GET", "path": "/resources/sec-10", "headers": {"Cookie": "v_sess=tok-viewer-03"}},
                    ],
                    "a_compact": True, "a_wh": [],
                    "b_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "v_sess=tok-admin-01"}, "body": {"id": "sec-10", "amount": 150}},
                        {"method": "GET", "path": "/resources/sec-10", "headers": {"Cookie": "v_sess=expired-tok"}},
                    ],
                    "b_compact": True, "b_wh": [],
                },
            ],
        },
        {
            "family": "wave15-fs-py/feature-flag-rollout-api",
            "slug": "flag-rollout",
            "pkg": "flag_api",
            "service": "flag-api",
            "env_key": "FLAG_REGION",
            "region": "ap-south-1",
            "fs_in": "/etc/flags/policy.json",
            "fs_out": "/var/audit/flag_summary.json",
            "kv_key": "flag:rev",
            "webhook_url": "https://hooks.flags.test/v2/rollout",
            "cookie_name": "flg_sid",
            "policy": {"max_amount": 100, "forbid_self_approve": False},
            "prev_rev": 5,
            "pad_words": ["segment", "bucket", "targeting", "cohort"],
            "pairs": [
                {
                    "kind": "patch-valid-vs-422-over-100",
                    "a_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "flg_sid=tok-ops-02"}, "body": {"id": "dark-mode", "amount": 25}},
                        {"method": "PATCH", "path": "/resources/dark-mode", "headers": {"Cookie": "flg_sid=tok-admin-01"}, "body": {"amount": 80, "state": "approved"}},
                        {"method": "GET", "path": "/resources/dark-mode", "headers": {"Cookie": "flg_sid=tok-viewer-03"}},
                    ],
                    "a_compact": True, "a_wh": [],
                    "b_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "flg_sid=tok-ops-02"}, "body": {"id": "dark-mode", "amount": 25}},
                        {"method": "PATCH", "path": "/resources/dark-mode", "headers": {"Cookie": "flg_sid=tok-admin-01"}, "body": {"amount": 120, "state": "approved"}},
                        {"method": "GET", "path": "/resources/dark-mode", "headers": {"Cookie": "flg_sid=tok-viewer-03"}},
                    ],
                    "b_compact": True, "b_wh": [],
                },
                {
                    "kind": "webhook-503-retry-200-vs-503-abort",
                    "a_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "flg_sid=tok-admin-01"}, "body": {"id": "ai-search", "amount": 10}},
                        {"method": "PATCH", "path": "/resources/ai-search", "headers": {"Cookie": "flg_sid=tok-admin-01"}, "body": {"amount": 50, "state": "approved", "notify_webhook": True}},
                        {"method": "GET", "path": "/resources/ai-search", "headers": {"Cookie": "flg_sid=tok-admin-01"}},
                    ],
                    "a_compact": True, "a_wh": [{"status": 503, "body": "busy"}, {"status": 200, "body": '{"ok":true}'}],
                    "b_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "flg_sid=tok-admin-01"}, "body": {"id": "ai-search", "amount": 10}},
                        {"method": "PATCH", "path": "/resources/ai-search", "headers": {"Cookie": "flg_sid=tok-admin-01"}, "body": {"amount": 50, "state": "approved", "notify_webhook": True}},
                        {"method": "GET", "path": "/resources/ai-search", "headers": {"Cookie": "flg_sid=tok-admin-01"}},
                    ],
                    "b_compact": True, "b_wh": [{"status": 503, "body": "busy"}, {"status": 503, "body": "down"}],
                },
            ],
        },
        {
            "family": "wave15-fs-py/webhook-subscription-hub",
            "slug": "wh-hub",
            "pkg": "wh_hub",
            "service": "webhook-hub",
            "env_key": "WH_HUB_REGION",
            "region": "us-west-2",
            "fs_in": "/etc/wh/policy.json",
            "fs_out": "/var/audit/wh_summary.json",
            "kv_key": "wh:rev",
            "webhook_url": "https://hooks.relay.test/v1/push",
            "cookie_name": "wh_sid",
            "policy": {"max_amount": 300, "forbid_self_approve": False},
            "prev_rev": 31,
            "pad_words": ["signer", "backoff", "dlq", "fanout"],
            "pairs": [
                {
                    "kind": "duplicate-id-409-vs-distinct-201",
                    "a_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "wh_sid=tok-ops-02"}, "body": {"id": "ep-1", "amount": 60}},
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "wh_sid=tok-ops-02"}, "body": {"id": "ep-1", "amount": 90}},
                        {"method": "GET", "path": "/resources/ep-1", "headers": {"Cookie": "wh_sid=tok-viewer-03"}},
                    ],
                    "a_compact": False, "a_wh": [],
                    "b_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "wh_sid=tok-ops-02"}, "body": {"id": "ep-1", "amount": 60}},
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "wh_sid=tok-ops-02"}, "body": {"id": "ep-2", "amount": 90}},
                        {"method": "GET", "path": "/resources/ep-2", "headers": {"Cookie": "wh_sid=tok-viewer-03"}},
                    ],
                    "b_compact": False, "b_wh": [],
                },
                {
                    "kind": "webhook-400-no-retry-vs-200",
                    "a_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "wh_sid=tok-admin-01"}, "body": {"id": "ep-7", "amount": 100}},
                        {"method": "PATCH", "path": "/resources/ep-7", "headers": {"Cookie": "wh_sid=tok-admin-01"}, "body": {"amount": 120, "state": "locked", "notify_webhook": True}},
                        {"method": "GET", "path": "/resources/ep-7", "headers": {"Cookie": "wh_sid=tok-admin-01"}},
                    ],
                    "a_compact": False, "a_wh": [{"status": 400, "body": "bad_payload"}],
                    "b_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "wh_sid=tok-admin-01"}, "body": {"id": "ep-7", "amount": 100}},
                        {"method": "PATCH", "path": "/resources/ep-7", "headers": {"Cookie": "wh_sid=tok-admin-01"}, "body": {"amount": 120, "state": "locked", "notify_webhook": True}},
                        {"method": "GET", "path": "/resources/ep-7", "headers": {"Cookie": "wh_sid=tok-admin-01"}},
                    ],
                    "b_compact": False, "b_wh": [{"status": 200, "body": '{"delivered":true}'}],
                },
            ],
        },
        {
            "family": "wave15-fs-py/quota-lease-coordinator",
            "slug": "quota-lease",
            "pkg": "lease_api",
            "service": "lease-coord",
            "env_key": "LEASE_REGION",
            "region": "eu-central-1",
            "fs_in": "/etc/lease/policy.json",
            "fs_out": "/var/audit/lease_summary.json",
            "kv_key": "lease:rev",
            "webhook_url": "https://hooks.quota.test/v1/lease",
            "cookie_name": "ls_sid",
            "policy": {"max_amount": 200, "forbid_self_approve": False},
            "prev_rev": 7,
            "pad_words": ["bucket", "window", "tenant", "reclaim"],
            "pairs": [
                {
                    "kind": "create-within-cap-vs-422-exceed",
                    "a_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "ls_sid=tok-ops-02"}, "body": {"id": "ls-1", "amount": 195}},
                        {"method": "GET", "path": "/resources/ls-1", "headers": {"Cookie": "ls_sid=tok-viewer-03"}},
                    ],
                    "a_compact": True, "a_wh": [],
                    "b_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "ls_sid=tok-ops-02"}, "body": {"id": "ls-1", "amount": 205}},
                        {"method": "GET", "path": "/resources/ls-1", "headers": {"Cookie": "ls_sid=tok-viewer-03"}},
                    ],
                    "b_compact": True, "b_wh": [],
                },
                {
                    "kind": "compact-vs-spaced-audit-json",
                    "a_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "ls_sid=tok-admin-01"}, "body": {"id": "ls-2", "amount": 50}},
                        {"method": "PUT", "path": "/resources/ls-2", "headers": {"Cookie": "ls_sid=tok-admin-01"}, "body": {"amount": 75, "state": "locked"}},
                        {"method": "DELETE", "path": "/resources/ls-2", "headers": {"Cookie": "ls_sid=tok-admin-01"}},
                    ],
                    "a_compact": True, "a_wh": [],
                    "b_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "ls_sid=tok-admin-01"}, "body": {"id": "ls-2", "amount": 50}},
                        {"method": "PUT", "path": "/resources/ls-2", "headers": {"Cookie": "ls_sid=tok-admin-01"}, "body": {"amount": 75, "state": "locked"}},
                        {"method": "DELETE", "path": "/resources/ls-2", "headers": {"Cookie": "ls_sid=tok-admin-01"}},
                    ],
                    "b_compact": False, "b_wh": [],
                },
            ],
        },
        {
            "family": "wave15-fs-py/catalog-optimistic-etag",
            "slug": "cat-etag",
            "pkg": "cat_api",
            "service": "catalog-api",
            "env_key": "CAT_REGION",
            "region": "us-east-2",
            "fs_in": "/etc/catalog/policy.json",
            "fs_out": "/var/audit/catalog_summary.json",
            "kv_key": "cat:rev",
            "webhook_url": "https://hooks.catalog.test/v1/sku",
            "cookie_name": "cat_sid",
            "policy": {"max_amount": 900, "forbid_self_approve": False},
            "prev_rev": 40,
            "pad_words": ["sku", "pricing", "inventory", "media"],
            "pairs": [
                {
                    "kind": "etag-match-200-vs-stale-409",
                    "a_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "cat_sid=tok-ops-02"}, "body": {"id": "sku-9", "amount": 120}},
                        {"method": "PUT", "path": "/resources/sku-9", "headers": {"Cookie": "cat_sid=tok-ops-02", "If-Match": "v1"}, "body": {"amount": 140, "state": "open"}},
                        {"method": "PUT", "path": "/resources/sku-9", "headers": {"Cookie": "cat_sid=tok-ops-02", "If-Match": "v2"}, "body": {"amount": 160, "state": "approved"}},
                    ],
                    "a_compact": True, "a_wh": [],
                    "b_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "cat_sid=tok-ops-02"}, "body": {"id": "sku-9", "amount": 120}},
                        {"method": "PUT", "path": "/resources/sku-9", "headers": {"Cookie": "cat_sid=tok-ops-02", "If-Match": "v1"}, "body": {"amount": 140, "state": "open"}},
                        {"method": "PUT", "path": "/resources/sku-9", "headers": {"Cookie": "cat_sid=tok-ops-02", "If-Match": "v1"}, "body": {"amount": 160, "state": "approved"}},
                    ],
                    "b_compact": True, "b_wh": [],
                },
                {
                    "kind": "viewer-put-403-vs-ops-put-200",
                    "a_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "cat_sid=tok-admin-01"}, "body": {"id": "sku-12", "amount": 80}},
                        {"method": "PUT", "path": "/resources/sku-12", "headers": {"Cookie": "cat_sid=tok-viewer-03", "If-Match": "v1"}, "body": {"amount": 95, "state": "open"}},
                        {"method": "GET", "path": "/resources/sku-12", "headers": {"Cookie": "cat_sid=tok-viewer-03"}},
                    ],
                    "a_compact": False, "a_wh": [],
                    "b_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "cat_sid=tok-admin-01"}, "body": {"id": "sku-12", "amount": 80}},
                        {"method": "PUT", "path": "/resources/sku-12", "headers": {"Cookie": "cat_sid=tok-ops-02", "If-Match": "v1"}, "body": {"amount": 95, "state": "open"}},
                        {"method": "GET", "path": "/resources/sku-12", "headers": {"Cookie": "cat_sid=tok-viewer-03"}},
                    ],
                    "b_compact": False, "b_wh": [],
                },
            ],
        },
        {
            "family": "wave15-fs-py/approval-workflow-server",
            "slug": "appr-wf",
            "pkg": "appr_api",
            "service": "approval-api",
            "env_key": "APPR_REGION",
            "region": "ca-central-1",
            "fs_in": "/etc/approval/policy.json",
            "fs_out": "/var/audit/approval_summary.json",
            "kv_key": "appr:rev",
            "webhook_url": "https://hooks.gov.test/v1/approve",
            "cookie_name": "ap_sid",
            "policy": {"max_amount": 750, "forbid_self_approve": True},
            "prev_rev": 14,
            "pad_words": ["quorum", "review", "audit", "notify"],
            "pairs": [
                {
                    "kind": "self-approve-403-vs-peer-approve-200",
                    "a_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "ap_sid=tok-ops-02"}, "body": {"id": "cr-44", "amount": 300}},
                        {"method": "PATCH", "path": "/resources/cr-44", "headers": {"Cookie": "ap_sid=tok-ops-02"}, "body": {"state": "approved"}},
                        {"method": "GET", "path": "/resources/cr-44", "headers": {"Cookie": "ap_sid=tok-admin-01"}},
                    ],
                    "a_compact": True, "a_wh": [],
                    "b_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "ap_sid=tok-ops-02"}, "body": {"id": "cr-44", "amount": 300}},
                        {"method": "PATCH", "path": "/resources/cr-44", "headers": {"Cookie": "ap_sid=tok-admin-01"}, "body": {"state": "approved"}},
                        {"method": "GET", "path": "/resources/cr-44", "headers": {"Cookie": "ap_sid=tok-admin-01"}},
                    ],
                    "b_compact": True, "b_wh": [],
                },
                {
                    "kind": "invalid-state-422-vs-locked-200",
                    "a_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "ap_sid=tok-ops-02"}, "body": {"id": "cr-45", "amount": 220}},
                        {"method": "PATCH", "path": "/resources/cr-45", "headers": {"Cookie": "ap_sid=tok-admin-01"}, "body": {"state": "archived"}},
                        {"method": "GET", "path": "/resources/cr-45", "headers": {"Cookie": "ap_sid=tok-admin-01"}},
                    ],
                    "a_compact": False, "a_wh": [],
                    "b_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "ap_sid=tok-ops-02"}, "body": {"id": "cr-45", "amount": 220}},
                        {"method": "PATCH", "path": "/resources/cr-45", "headers": {"Cookie": "ap_sid=tok-admin-01"}, "body": {"state": "locked"}},
                        {"method": "GET", "path": "/resources/cr-45", "headers": {"Cookie": "ap_sid=tok-admin-01"}},
                    ],
                    "b_compact": False, "b_wh": [],
                },
            ],
        },
        {
            "family": "wave15-fs-py/audit-export-gateway",
            "slug": "audit-exp",
            "pkg": "exp_api",
            "service": "export-gw",
            "env_key": "EXP_REGION",
            "region": "eu-north-1",
            "fs_in": "/etc/export/policy.json",
            "fs_out": "/var/audit/export_summary.json",
            "kv_key": "exp:rev",
            "webhook_url": "https://hooks.export.test/v1/done",
            "cookie_name": "ex_sid",
            "policy": {"max_amount": 400, "forbid_self_approve": False},
            "prev_rev": 3,
            "pad_words": ["parquet", "manifest", "checksum", "sink"],
            "pairs": [
                {
                    "kind": "webhook-502-retry-200-vs-502-rollback",
                    "a_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "ex_sid=tok-admin-01"}, "body": {"id": "exp-8", "amount": 180}},
                        {"method": "PATCH", "path": "/resources/exp-8", "headers": {"Cookie": "ex_sid=tok-admin-01"}, "body": {"amount": 200, "state": "approved", "notify_webhook": True}},
                        {"method": "GET", "path": "/resources/exp-8", "headers": {"Cookie": "ex_sid=tok-viewer-03"}},
                    ],
                    "a_compact": True, "a_wh": [{"status": 502, "body": "bad_gw"}, {"status": 200, "body": '{"done":true}'}],
                    "b_reqs": [
                        {"method": "POST", "path": "/resources", "headers": {"Cookie": "ex_sid=tok-admin-01"}, "body": {"id": "exp-8", "amount": 180}},
                        {"method": "PATCH", "path": "/resources/exp-8", "headers": {"Cookie": "ex_sid=tok-admin-01"}, "body": {"amount": 200, "state": "approved", "notify_webhook": True}},
                        {"method": "GET", "path": "/resources/exp-8", "headers": {"Cookie": "ex_sid=tok-viewer-03"}},
                    ],
                    "b_compact": True, "b_wh": [{"status": 502, "body": "bad_gw"}, {"status": 502, "body": "still_down"}],
                },
            ],
        },
    ]

    specs: list[dict[str, Any]] = []
    pair_seq = 0
    for dom in domains:
        files = _build_devserver_domain_files(dom)
        pkg = dom["pkg"]
        policy_json = _json_compact(dom["policy"])

        for pair in dom["pairs"]:
            pair_seq += 1
            pid = f"wave15-fs-py-pair:{dom['slug']}:{pair['kind']}:{pair_seq:02d}"
            for variant, reqs, compact_wire, wh_seq in (
                ("a", pair["a_reqs"], pair["a_compact"], pair["a_wh"]),
                ("b", pair["b_reqs"], pair["b_compact"], pair["b_wh"]),
            ):
                # Construct exact fixture calls matching runtime execution order!
                calls: list[dict[str, Any]] = [
                    {"operation": "env.get", "arguments": [dom["env_key"]], "status": "fulfilled", "result": dom["region"]},
                    {"operation": "fs.readText", "arguments": [dom["fs_in"]], "status": "fulfilled", "result": policy_json},
                    {"operation": "kv_get", "arguments": [dom["kv_key"]], "status": "fulfilled", "result": dom["prev_rev"]},
                ]

                # Add webhook http.request fixture entries if any PATCH triggers notify_webhook
                for r in reqs:
                    b = r.get("body") or {}
                    if r["method"].upper() in ("PATCH", "PUT") and b.get("notify_webhook") and wh_seq:
                        rid = r["path"].strip("/").split("/")[-1]
                        ev = {"id": rid, "amount": int(b["amount"]), "state": str(b["state"]), "service": dom["service"]}
                        wire = json.dumps(ev, sort_keys=True, separators=(",", ":")) if compact_wire else json.dumps(ev, sort_keys=True)
                        for att_idx, wh_res in enumerate(wh_seq, start=1):
                            hdrs = _urllib_headers({
                                "Content-Type": "application/json",
                                "X-Service": dom["service"],
                                "X-Region": dom["region"],
                                "X-Attempt": str(att_idx),
                            })
                            calls.append({
                                "operation": "http.request",
                                "arguments": [{
                                    "method": "POST",
                                    "url": dom["webhook_url"],
                                    "headers": hdrs,
                                    "body": wire,
                                }],
                                "status": "fulfilled",
                                "result": {
                                    "status": wh_res["status"],
                                    "url": dom["webhook_url"],
                                    "headers": {"content-type": "application/json"},
                                    "body": wh_res["body"],
                                },
                            })

                # Precompute expected summary written to fs.writeText + kv_set by running in-memory check?
                # Even better: run a pure-Python dry simulator of our own router to get exact fs_write_text!
                sim_summary = _dry_run_summary(dom, reqs, compact_wire, wh_seq)
                audit_text = (
                    json.dumps(sim_summary, sort_keys=True, separators=(",", ":"))
                    if compact_wire
                    else json.dumps(sim_summary, sort_keys=True)
                )
                calls.append({"operation": "fs.writeText", "arguments": [dom["fs_out"], audit_text], "status": "fulfilled", "result": None})
                calls.append({"operation": "kv_set", "arguments": [dom["kv_key"], dom["prev_rev"] + len(reqs)], "status": "fulfilled", "result": None})

                tid = f"w15-fs-py-{dom['slug']}-{pair_seq:02d}-{variant}"
                specs.append({
                    "id": tid,
                    "family": dom["family"],
                    "language": "py",
                    "files": files,
                    "entryFile": f"{pkg}/app.py",
                    "initialLoadedFiles": [f"{pkg}/app.py"],
                    "entry": "run_server_session",
                    "args": [reqs, compact_wire],
                    "fixture": {"calls": calls},
                    "tier": 5,
                    "features": [
                        "wave15",
                        "python",
                        "multifile",
                        "code-load",
                        "parallel-batched-reads",
                        "devserver-multirequest",
                        "sqlite-inmemory",
                        "cookie-auth",
                        "json-serialization-parity",
                        "causal-pair",
                    ],
                    "metadata": {
                        "wave": "wave15-deep-oss-fullstack",
                        "track": "track-b-fullstack-devserver",
                        "language": "py",
                        "pairId": pid,
                        "pairRole": "base" if variant == "a" else "counterfactual",
                        "pairKind": pair["kind"],
                        "compactWire": compact_wire,
                        "fileCount": len(files),
                    },
                })
    return specs


def _dry_run_summary(dom: dict[str, Any], reqs: list[dict[str, Any]], compact_wire: bool, wh_seq: list[dict[str, Any]]) -> dict[str, Any]:
    """Execute the exact router logic in-memory to compute the deterministic audit JSON written to FS."""
    import sqlite3
    files = _build_devserver_domain_files(dom)
    pkg = dom["pkg"]
    # Build tiny isolated namespace with our own router + store + serializer + auth + config
    # Or execute via temp sys.path? Simple direct exec in isolated dict is cleanest:
    import types
    mods: dict[str, Any] = {}
    root_mod = types.ModuleType(pkg)
    root_mod.__path__ = []  # type: ignore[attr-defined]
    mods[pkg] = root_mod
    saved = {k: sys.modules.get(k) for k in [pkg, f"{pkg}.config", f"{pkg}.serializer", f"{pkg}.auth", f"{pkg}.store", f"{pkg}.webhook", f"{pkg}.router"]}
    try:
        sys.modules[pkg] = root_mod
        for sub in ("config", "serializer", "auth", "store"):
            m = types.ModuleType(f"{pkg}.{sub}")
            sys.modules[f"{pkg}.{sub}"] = m
            exec(files[f"{pkg}/{sub}.py"], m.__dict__)
            setattr(root_mod, sub, m)
        # Stub webhook module using wh_seq directly
        wh_mod = types.ModuleType(f"{pkg}.webhook")
        wh_iter = list(wh_seq)

        def _fake_wh(event: dict, region: str, cw: bool, max_attempts: int = 2) -> dict:
            ser = sys.modules[f"{pkg}.serializer"].encode_wire
            body_text = ser(event, cw)
            attempts = 0
            last_status = 0
            while attempts < max_attempts and wh_iter:
                attempts += 1
                res = wh_iter.pop(0)
                last_status = int(res["status"])
                if last_status < 400:
                    return {"ok": True, "status": last_status, "attempts": attempts, "wireLen": len(body_text)}
                if last_status not in (502, 503):
                    break
            return {"ok": False, "status": last_status, "attempts": attempts, "wireLen": len(body_text)}

        wh_mod.send_webhook = _fake_wh  # type: ignore[attr-defined]
        sys.modules[f"{pkg}.webhook"] = wh_mod
        setattr(root_mod, "webhook", wh_mod)

        r_mod = types.ModuleType(f"{pkg}.router")
        sys.modules[f"{pkg}.router"] = r_mod
        exec(files[f"{pkg}/router.py"], r_mod.__dict__)

        store = sys.modules[f"{pkg}.store"].SqliteResourceStore()
        responses = [r_mod.dispatch_request(store, r, dom["policy"], dom["region"], compact_wire) for r in reqs]
        return {
            "service": dom["service"],
            "region": dom["region"],
            "rev": dom["prev_rev"] + len(responses),
            "statuses": [r["status"] for r in responses],
            "remaining": store.count_all(),
            "bodyLens": [len(r["body"]) for r in responses],
        }
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def _final_sig(row: dict[str, Any]) -> str:
    msg = row["messages"][-1]
    c = msg.get("content")
    if isinstance(c, list):
        for p in c:
            if isinstance(p, dict) and p.get("type") == "text":
                return str(p.get("text") or "")
    return str(c or "")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Wave 15 Track B Fullstack & Dev-Server Counterfactuals (sequential).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--py-only", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    py_specs = _build_py_track_b_specs()
    py_rows: list[dict[str, Any]] = []
    pair_sigs: dict[str, list[tuple[str, str]]] = {}
    parallel_turns_total = 0

    for idx, spec in enumerate(py_specs, start=1):
        exported = export_python_example(
            spec,
            trace_format="compact",
            reasoning_channel="thinking",
            batch_parallel_reads=True,
        )
        if not exported["metadata"].get("traceAudit", {}).get("replayVerified"):
            raise RuntimeError(f"Replay verification failed on {spec['id']}")
        pt = sum(
            1 for m in exported["messages"]
            if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list) and len(m["tool_calls"]) >= 2
        )
        if pt < 1:
            raise RuntimeError(f"Expected >= 1 parallel batched tool turn on {spec['id']}")
        parallel_turns_total += pt

        pid = spec["metadata"]["pairId"]
        exported["split"] = "train"
        exported["split_component"] = f"{exported['family']}::{pid}"
        exported["taskHash"] = _sha256(_json_compact(exported["task"]))
        exported["metadata"]["parallelBatchedToolTurns"] = pt
        py_rows.append(exported)
        pair_sigs.setdefault(pid, []).append((exported["id"], _final_sig(exported)))
        if idx % 10 == 0 or idx == len(py_specs):
            print(f"[wave15-track-b-py] {idx}/{len(py_specs)} exported (parallel_turns={parallel_turns_total})", file=sys.stderr, flush=True)

    for pid, members in sorted(pair_sigs.items()):
        if len(members) != 2:
            raise RuntimeError(f"Pair {pid} has {len(members)} members")
        if members[0][1] == members[1][1]:
            raise RuntimeError(f"Non-divergent Python Track B pair {pid}: {members[0][0]} vs {members[1][0]}")

    py_out = args.out_dir / "track-b-py.jsonl"
    with py_out.open("w", encoding="utf-8") as fh:
        for r in py_rows:
            fh.write(_json_compact(r) + "\n")

    result: dict[str, Any] = {
        "python": {
            "output": str(py_out),
            "tasks": len(py_rows),
            "families": len({r["family"] for r in py_rows}),
            "pairs": len(pair_sigs),
            "parallelBatchedTurns": parallel_turns_total,
        }
    }

    if not args.py_only:
        js_out = args.out_dir / "track-b-js.jsonl"
        js_script = _REPO_ROOT / "tools" / "build-wave15-fullstack-js.mjs"
        if js_script.is_file():
            proc = subprocess.run(
                ["node", str(js_script), "--output", str(js_out)],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            result["js_ts"] = json.loads(proc.stdout)
            combined_out = args.out_dir / "track-b-fullstack.jsonl"
            js_rows = [json.loads(line) for line in js_out.read_text(encoding="utf-8").splitlines() if line.strip()]
            with combined_out.open("w", encoding="utf-8") as fh:
                for r in py_rows + js_rows:
                    fh.write(_json_compact(r) + "\n")
            result["combined"] = {
                "output": str(combined_out),
                "totalTasks": len(py_rows) + len(js_rows),
                "totalFamilies": len({r["family"] for r in py_rows + js_rows}),
                "totalPairs": len(pair_sigs) + int(result["js_ts"]["pairs"]),
            }

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
