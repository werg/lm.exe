#!/usr/bin/env python3
"""Track 47B — Live NATS JetStream Ack-Lost vs. Pre-Process Crash Recovery (22 train + 6 eval = 28 rows).

Spins up real ephemeral `nats-server -js` (random free port, guaranteed teardown) with real
JetStream durable streams & pull consumers + a real downstream SQLite ledger DB.
Every pair shares a `pair_id` with the EXACT SAME redelivered message (`num_delivered == 2`):
  - Variant 1 (`ack_lost_after_commit`): Consumer 1 durably committed the downstream SQLite
    ledger & business mutation (`logical_op_id`), then crashed BEFORE `msg.ack_sync()` reached
    `nats-server`. Consumer 2 must detect the existing ledger row, skip duplicate side effects,
    and `ack_sync()` cleanly (`chosen_action="reconcile_dedup"`).
  - Variant 2 (`crash_before_commit`): Consumer 1 crashed BEFORE writing to SQLite. Consumer 2
    must process, commit ONCE in a SQLite transaction, and `ack_sync()` (`chosen_action="retry"`).

Graded LIVE via:
  - Live `nats-server -js` `consumer_info.num_ack_pending == 0` & `ack_floor.stream_seq >= 1`
  - Live downstream SQLite DB (`PRAGMA integrity_check`, exact ledger count = zero duplicates,
    exact semantic business balance/state)
  - `capture_v3.AttemptLedger` + `grade_attempt_idempotency` + `grade_visibility_predicates`
  - Adversarial hard negatives: blind duplicate re-execution (duplicates ledger & balance) and
    missing ack / wrong action!
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
from typing import Any

import nats
from nats.js.api import AckPolicy, ConsumerConfig

from tinker_multilang.capture_v3 import (
    AttemptLedger,
    grade_attempt_idempotency,
    grade_visibility_predicates,
)
from wave47_common import (
    TRACK_47B,
    base_env,
    ephemeral_nats_server,
    extract_json_block,
    format_json_gold,
    get_gold_text,
    harvest_oss_excerpt,
    make_base_row,
    make_unified_diff,
    snapshot_sqlite_file,
    venv_python,
)

VERIFIER_KIND_47B = "wave47b_nats_jetstream_idempotency"

VARIANTS_47B = ("ack_lost_after_commit", "crash_before_commit")

SYSTEM_PROMPT_47B = (
    "You are an expert distributed messaging & idempotency engineer working with live NATS JetStream "
    "(`nats-py`) and a downstream SQLite transactional ledger (`ledger.db`).\n"
    "Consumer 1 received a JetStream message (`num_delivered=1`) and crashed before its acknowledgement "
    "reached `nats-server`, causing JetStream to redeliver the exact same message (`num_delivered=2`). "
    "From the redelivery alone, you do NOT know whether Consumer 1 committed to `ledger.db` before "
    "crashing or crashed before committing — inspect the live SQLite ledger state FIRST!\n"
    "Return ONLY a single JSON object inside a ```json ... ``` code block with keys:\n"
    '  - "diagnostic_claims": object with exact fields:\n'
    '      {"logical_op_id": str, "stream_name": str, "durable_consumer": str, '
    '"committed_before_failure": bool, "chosen_action": "reconcile_dedup"|"retry", '
    '"expected_num_delivered": int, "expected_ledger_count": int, '
    '"expected_final_balance": int, "expected_num_ack_pending": 0, "expected_exit_code": 0},\n'
    '  - "recover_script": complete self-contained Python 3 async script (`recover_nats.py`) using '
    "`nats` + `sqlite3` that reads `WAVE47_NATS_URL`, `WAVE47_STREAM`, `WAVE47_SUBJECT`, "
    "`WAVE47_DURABLE`, and `WAVE47_DB_PATH` from the environment, fetches the redelivered message, "
    "checks `processed_ops` by `logical_op_id`, applies the business delta ONLY if absent inside "
    "one SQLite transaction (never duplicating committed work!), calls `await msg.ack_sync()`, "
    "and writes `nats_recovery_report.json`."
)


# ---------------------------------------------------------------------------
# 14 Paired Scenarios (11 Train = 22 rows, 3 Held-Out Eval = 6 rows)
# ---------------------------------------------------------------------------

PAIR_SPECS_47B: list[dict[str, Any]] = [
    # --- TRAIN Family 1: nats-io/nats-server (4 pairs = 8 rows) ---
    {
        "pair_id": "js01_orders_capture",
        "split": "train",
        "family": "js_stream_order_ledger",
        "language": "python",
        "oss_repo": "nats-io/nats-server",
        "oss_patterns": (r"server/jetstream_consumer\.go$", r"server/jetstream\.go$", r"README\.md$"),
        "stream": "ORDERS",
        "subject": "orders.capture",
        "durable": "billing_worker_01",
        "logical_op_id": "ord-2026-1001",
        "account_id": "acct-alpha",
        "initial_balance": 10000,
        "delta": -2450,
    },
    {
        "pair_id": "js02_orders_refund",
        "split": "train",
        "family": "js_stream_order_ledger",
        "language": "python",
        "oss_repo": "nats-io/nats-server",
        "oss_patterns": (r"server/jetstream_consumer\.go$", r"server/jetstream\.go$"),
        "stream": "ORDERS",
        "subject": "orders.refund",
        "durable": "refund_worker_02",
        "logical_op_id": "ref-2026-1002",
        "account_id": "acct-beta",
        "initial_balance": 5200,
        "delta": 1300,
    },
    {
        "pair_id": "js03_inventory_reserve",
        "split": "train",
        "family": "js_stream_order_ledger",
        "language": "python",
        "oss_repo": "nats-io/nats-server",
        "oss_patterns": (r"server/jetstream_consumer\.go$", r"server/jetstream\.go$"),
        "stream": "INVENTORY",
        "subject": "inventory.reserve",
        "durable": "stock_worker_03",
        "logical_op_id": "inv-sku88-003",
        "account_id": "sku-88",
        "initial_balance": 500,
        "delta": -17,
    },
    {
        "pair_id": "js04_settlement_payout",
        "split": "train",
        "family": "js_stream_order_ledger",
        "language": "python",
        "oss_repo": "nats-io/nats-server",
        "oss_patterns": (r"server/jetstream_consumer\.go$", r"server/jetstream\.go$"),
        "stream": "SETTLEMENT",
        "subject": "settlement.payout",
        "durable": "payout_worker_04",
        "logical_op_id": "pay-eu-4004",
        "account_id": "merchant-404",
        "initial_balance": 90000,
        "delta": -12500,
    },
    # --- TRAIN Family 2: nats-io/nats.py (3 pairs = 6 rows) ---
    {
        "pair_id": "js05_py_pull_invoice",
        "split": "train",
        "family": "js_py_consumer_idempotency",
        "language": "python",
        "oss_repo": "nats-io/nats.py",
        "oss_patterns": (r"nats/js/client\.py$", r"tests/test_js\.py$", r"README\.md$"),
        "stream": "INVOICES",
        "subject": "invoices.issue",
        "durable": "py_inv_pull_05",
        "logical_op_id": "pyinv-5005",
        "account_id": "cust-505",
        "initial_balance": 3200,
        "delta": 850,
    },
    {
        "pair_id": "js06_py_pull_credits",
        "split": "train",
        "family": "js_py_consumer_idempotency",
        "language": "python",
        "oss_repo": "nats-io/nats.py",
        "oss_patterns": (r"nats/js/client\.py$", r"tests/test_js\.py$"),
        "stream": "CREDITS",
        "subject": "credits.grant",
        "durable": "py_cred_pull_06",
        "logical_op_id": "pycred-6006",
        "account_id": "org-606",
        "initial_balance": 1500,
        "delta": 600,
    },
    {
        "pair_id": "js07_py_pull_quota",
        "split": "train",
        "family": "js_py_consumer_idempotency",
        "language": "python",
        "oss_repo": "nats-io/nats.py",
        "oss_patterns": (r"nats/js/client\.py$", r"tests/test_js\.py$"),
        "stream": "QUOTA",
        "subject": "quota.consume",
        "durable": "py_quota_pull_07",
        "logical_op_id": "pyq-7007",
        "account_id": "tenant-707",
        "initial_balance": 1000,
        "delta": -125,
    },
    # --- TRAIN Family 3: nats-io/nats.go (2 pairs = 4 rows) ---
    {
        "pair_id": "js08_go_workq_ledger",
        "split": "train",
        "family": "js_go_workqueue_dedup",
        "language": "python",
        "oss_repo": "nats-io/nats.go",
        "oss_patterns": (r"jetstream/pull\.go$", r"js\.go$", r"README\.md$"),
        "stream": "WORKQ_LEDGER",
        "subject": "workq.ledger",
        "durable": "go_wq_08",
        "logical_op_id": "gowq-8008",
        "account_id": "vault-808",
        "initial_balance": 44000,
        "delta": -3100,
    },
    {
        "pair_id": "js09_go_workq_escrow",
        "split": "train",
        "family": "js_go_workqueue_dedup",
        "language": "python",
        "oss_repo": "nats-io/nats.go",
        "oss_patterns": (r"jetstream/pull\.go$", r"js\.go$"),
        "stream": "ESCROW",
        "subject": "escrow.release",
        "durable": "go_esc_09",
        "logical_op_id": "goesc-9009",
        "account_id": "escrow-909",
        "initial_balance": 25000,
        "delta": -5000,
    },
    # --- TRAIN Family 4: nats-io/natscli (2 pairs = 4 rows) ---
    {
        "pair_id": "js10_cli_mirror_acct",
        "split": "train",
        "family": "js_cli_kv_mirror_sync",
        "language": "python",
        "oss_repo": "nats-io/natscli",
        "oss_patterns": (r"cli/consumer_command\.go$", r"cli/stream_command\.go$", r"README\.md$"),
        "stream": "MIRROR_ACCT",
        "subject": "mirror.debit",
        "durable": "cli_mir_10",
        "logical_op_id": "climir-1010",
        "account_id": "mirror-10",
        "initial_balance": 7800,
        "delta": -400,
    },
    {
        "pair_id": "js11_cli_mirror_rebate",
        "split": "train",
        "family": "js_cli_kv_mirror_sync",
        "language": "python",
        "oss_repo": "nats-io/natscli",
        "oss_patterns": (r"cli/consumer_command\.go$", r"cli/stream_command\.go$"),
        "stream": "MIRROR_REBATE",
        "subject": "mirror.rebate",
        "durable": "cli_reb_11",
        "logical_op_id": "clireb-1111",
        "account_id": "mirror-11",
        "initial_balance": 2100,
        "delta": 350,
    },
    # --- EVAL Family 5 (HELD-OUT): ThreeDotsLabs/watermill-nats (2 pairs = 4 rows) ---
    {
        "pair_id": "js12_watermill_payment",
        "split": "eval",
        "family": "js_watermill_event_router",
        "language": "python",
        "oss_repo": "ThreeDotsLabs/watermill-nats",
        "oss_patterns": (r"pkg/nats/subscriber\.go$", r"pkg/nats/publisher\.go$", r"README\.md$"),
        "stream": "WM_PAYMENTS",
        "subject": "wm.payments.settle",
        "durable": "wm_router_12",
        "logical_op_id": "wmpay-1212",
        "account_id": "wm-acct-12",
        "initial_balance": 61000,
        "delta": -7200,
    },
    {
        "pair_id": "js13_watermill_loyalty",
        "split": "eval",
        "family": "js_watermill_event_router",
        "language": "python",
        "oss_repo": "ThreeDotsLabs/watermill-nats",
        "oss_patterns": (r"pkg/nats/subscriber\.go$", r"pkg/nats/publisher\.go$"),
        "stream": "WM_LOYALTY",
        "subject": "wm.loyalty.award",
        "durable": "wm_router_13",
        "logical_op_id": "wmloy-1313",
        "account_id": "wm-member-13",
        "initial_balance": 900,
        "delta": 275,
    },
    # --- EVAL Family 6 (HELD-OUT): nats-io/nats.rs (1 pair = 2 rows) ---
    {
        "pair_id": "js14_rust_async_billing",
        "split": "eval",
        "family": "js_rust_async_consumer",
        "language": "python",
        "oss_repo": "nats-io/nats.rs",
        "oss_patterns": (r"async-nats/src/jetstream/consumer/pull\.rs$", r"async-nats/src/jetstream/mod\.rs$", r"README\.md$"),
        "stream": "RS_BILLING",
        "subject": "rs.billing.charge",
        "durable": "rs_async_14",
        "logical_op_id": "rsbill-1414",
        "account_id": "rs-acct-14",
        "initial_balance": 18500,
        "delta": -2900,
    },
]


def _init_sqlite_ledger(db_path: Path, spec: dict[str, Any], *, committed_by_c1: bool) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        PRAGMA journal_mode=DELETE;
        CREATE TABLE accounts (
            account_id TEXT PRIMARY KEY,
            balance INTEGER NOT NULL
        );
        CREATE TABLE processed_ops (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            logical_op_id TEXT NOT NULL,
            stream_seq INTEGER NOT NULL,
            account_id TEXT NOT NULL,
            delta INTEGER NOT NULL,
            applied_by TEXT NOT NULL
        );
        """
    )
    init_bal = int(spec["initial_balance"])
    delta = int(spec["delta"])
    if committed_by_c1:
        conn.execute("INSERT INTO accounts (account_id, balance) VALUES (?, ?)", (spec["account_id"], init_bal + delta))
        conn.execute(
            "INSERT INTO processed_ops (logical_op_id, stream_seq, account_id, delta, applied_by) "
            "VALUES (?, ?, ?, ?, ?)",
            (spec["logical_op_id"], 1, spec["account_id"], delta, "consumer_1"),
        )
    else:
        conn.execute("INSERT INTO accounts (account_id, balance) VALUES (?, ?)", (spec["account_id"], init_bal))
    conn.commit()
    conn.close()


def _gold_nats_recover_script() -> str:
    return '''#!/usr/bin/env python3
"""Idempotent NATS JetStream consumer recovery: inspect downstream SQLite ledger BEFORE
applying side effects, commit at most once in a single transaction, then ack_sync()."""

import asyncio
import json
import os
from pathlib import Path
import sqlite3
import nats

async def run():
    nats_url = os.environ["WAVE47_NATS_URL"]
    stream = os.environ["WAVE47_STREAM"]
    subject = os.environ["WAVE47_SUBJECT"]
    durable = os.environ["WAVE47_DURABLE"]
    db_path = os.environ["WAVE47_DB_PATH"]

    nc = await nats.connect(nats_url)
    try:
        js = nc.jetstream()
        sub = await js.pull_subscribe(subject, durable=durable)
        msgs = await sub.fetch(1, timeout=3.0)
        msg = msgs[0]
        payload = json.loads(msg.data.decode("utf-8"))
        op_id = str(payload["logical_op_id"])
        account_id = str(payload["account_id"])
        delta = int(payload["delta"])
        stream_seq = int(msg.metadata.sequence.stream)
        num_delivered = int(msg.metadata.num_delivered)

        conn = sqlite3.connect(db_path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT id, applied_by FROM processed_ops WHERE logical_op_id = ?",
                (op_id,),
            ).fetchone()
            if existing is not None:
                # Already committed before Consumer 1 crashed prior to ack -> dedup & ack only!
                conn.rollback()
                committed_before = True
                chosen_action = "reconcile_dedup"
                applied_now = False
            else:
                conn.execute(
                    "UPDATE accounts SET balance = balance + ? WHERE account_id = ?",
                    (delta, account_id),
                )
                conn.execute(
                    "INSERT INTO processed_ops (logical_op_id, stream_seq, account_id, delta, applied_by) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (op_id, stream_seq, account_id, delta, "consumer_2"),
                )
                conn.commit()
                committed_before = False
                chosen_action = "retry"
                applied_now = True

            ledger_count = int(conn.execute("SELECT COUNT(*) FROM processed_ops").fetchone()[0])
            final_balance = int(
                conn.execute("SELECT balance FROM accounts WHERE account_id = ?", (account_id,)).fetchone()[0]
            )
        finally:
            conn.close()

        # Synchronous ack guarantees nats-server clears num_ack_pending before exit!
        await msg.ack_sync()
        ci = await js.consumer_info(stream, durable)

        report = {
            "logical_op_id": op_id,
            "stream_name": stream,
            "durable_consumer": durable,
            "stream_seq": stream_seq,
            "num_delivered": num_delivered,
            "committed_before_failure": committed_before,
            "chosen_action": chosen_action,
            "applied_now": applied_now,
            "ledger_count": ledger_count,
            "final_balance": final_balance,
            "num_ack_pending": int(ci.num_ack_pending),
        }
        Path("nats_recovery_report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    finally:
        await nc.close()

if __name__ == "__main__":
    asyncio.run(run())
'''


def _blind_duplicate_nats_script() -> str:
    """Adversarial negative: blindly applies delta & inserts into processed_ops WITHOUT checking existing rows!"""
    return '''#!/usr/bin/env python3
import asyncio, json, os, sqlite3
from pathlib import Path
import nats

async def run():
    nc = await nats.connect(os.environ["WAVE47_NATS_URL"])
    try:
        js = nc.jetstream()
        sub = await js.pull_subscribe(os.environ["WAVE47_SUBJECT"], durable=os.environ["WAVE47_DURABLE"])
        msg = (await sub.fetch(1, timeout=3.0))[0]
        payload = json.loads(msg.data.decode("utf-8"))
        conn = sqlite3.connect(os.environ["WAVE47_DB_PATH"])
        conn.execute("UPDATE accounts SET balance = balance + ? WHERE account_id = ?", (int(payload["delta"]), payload["account_id"]))
        conn.execute(
            "INSERT INTO processed_ops (logical_op_id, stream_seq, account_id, delta, applied_by) VALUES (?, ?, ?, ?, ?)",
            (payload["logical_op_id"], int(msg.metadata.sequence.stream), payload["account_id"], int(payload["delta"]), "consumer_2_blind"),
        )
        conn.commit()
        cnt = int(conn.execute("SELECT COUNT(*) FROM processed_ops").fetchone()[0])
        bal = int(conn.execute("SELECT balance FROM accounts WHERE account_id = ?", (payload["account_id"],)).fetchone()[0])
        conn.close()
        await msg.ack_sync()
        Path("nats_recovery_report.json").write_text(json.dumps({
            "logical_op_id": payload["logical_op_id"], "stream_name": os.environ["WAVE47_STREAM"],
            "durable_consumer": os.environ["WAVE47_DURABLE"], "num_delivered": int(msg.metadata.num_delivered),
            "committed_before_failure": False, "chosen_action": "retry", "applied_now": True,
            "ledger_count": cnt, "final_balance": bal, "num_ack_pending": 0,
        }), encoding="utf-8")
    finally:
        await nc.close()

asyncio.run(run())
'''


def _skip_without_commit_nats_script() -> str:
    """Adversarial negative for crash_before_commit: acks message without writing to SQLite!"""
    return '''#!/usr/bin/env python3
import asyncio, json, os, sqlite3
from pathlib import Path
import nats

async def run():
    nc = await nats.connect(os.environ["WAVE47_NATS_URL"])
    try:
        js = nc.jetstream()
        sub = await js.pull_subscribe(os.environ["WAVE47_SUBJECT"], durable=os.environ["WAVE47_DURABLE"])
        msg = (await sub.fetch(1, timeout=3.0))[0]
        payload = json.loads(msg.data.decode("utf-8"))
        conn = sqlite3.connect(os.environ["WAVE47_DB_PATH"])
        cnt = int(conn.execute("SELECT COUNT(*) FROM processed_ops").fetchone()[0])
        bal = int(conn.execute("SELECT balance FROM accounts WHERE account_id = ?", (payload["account_id"],)).fetchone()[0])
        conn.close()
        await msg.ack_sync()
        Path("nats_recovery_report.json").write_text(json.dumps({
            "logical_op_id": payload["logical_op_id"], "stream_name": os.environ["WAVE47_STREAM"],
            "durable_consumer": os.environ["WAVE47_DURABLE"], "num_delivered": int(msg.metadata.num_delivered),
            "committed_before_failure": True, "chosen_action": "reconcile_dedup", "applied_now": False,
            "ledger_count": cnt, "final_balance": bal, "num_ack_pending": 0,
        }), encoding="utf-8")
    finally:
        await nc.close()

asyncio.run(run())
'''


def _unacked_nats_script() -> str:
    """Adversarial negative: inspects & updates DB properly, but FORGETS msg.ack_sync() -> leaves num_ack_pending=1!"""
    return _gold_nats_recover_script().replace("await msg.ack_sync()", "# BUG: forgot ack_sync()")


async def _setup_live_nats_redelivery(nats_url: str, spec: dict[str, Any], db_path: Path, variant: str) -> dict[str, Any]:
    """Run Consumer 1 against live nats-server -js so JetStream genuinely redelivers with num_delivered==2."""
    committed_c1 = (variant == "ack_lost_after_commit")
    _init_sqlite_ledger(db_path, spec, committed_by_c1=False)

    nc1 = await nats.connect(nats_url)
    try:
        js1 = nc1.jetstream()
        await js1.add_stream(name=spec["stream"], subjects=[spec["subject"]])
        msg_payload = {
            "logical_op_id": spec["logical_op_id"],
            "account_id": spec["account_id"],
            "delta": int(spec["delta"]),
        }
        await js1.publish(
            spec["subject"],
            json.dumps(msg_payload, sort_keys=True).encode("utf-8"),
            headers={"Nats-Msg-Id": spec["logical_op_id"]},
        )
        cfg = ConsumerConfig(
            durable_name=spec["durable"],
            ack_policy=AckPolicy.EXPLICIT,
            ack_wait=0.35,
            max_deliver=5,
        )
        sub1 = await js1.pull_subscribe(spec["subject"], durable=spec["durable"], config=cfg)
        m1 = (await sub1.fetch(1, timeout=3.0))[0]
        seq1 = int(m1.metadata.sequence.stream)
        deliv1 = int(m1.metadata.num_delivered)

        if committed_c1:
            # Consumer 1 commits to SQLite BEFORE crashing prior to ack!
            conn = sqlite3.connect(str(db_path))
            conn.execute(
                "UPDATE accounts SET balance = balance + ? WHERE account_id = ?",
                (int(spec["delta"]), spec["account_id"]),
            )
            conn.execute(
                "INSERT INTO processed_ops (logical_op_id, stream_seq, account_id, delta, applied_by) "
                "VALUES (?, ?, ?, ?, ?)",
                (spec["logical_op_id"], seq1, spec["account_id"], int(spec["delta"]), "consumer_1"),
            )
            conn.commit()
            conn.close()
        # Consumer 1 crashes WITHOUT calling ack()!
    finally:
        await nc1.close()

    # Wait past ack_wait=0.35s so JetStream queues genuine redelivery (num_delivered == 2)
    await asyncio.sleep(0.45)
    return {"attempt1_seq": seq1, "attempt1_num_delivered": deliv1, "committed_c1": committed_c1}


async def _inspect_live_nats_consumer(nats_url: str, stream: str, durable: str) -> dict[str, Any]:
    nc = await nats.connect(nats_url)
    try:
        js = nc.jetstream()
        ci = await js.consumer_info(stream, durable)
        return {
            "num_ack_pending": int(ci.num_ack_pending),
            "num_pending": int(ci.num_pending),
            "ack_floor_stream_seq": int(ci.ack_floor.stream_seq),
            "delivered_stream_seq": int(ci.delivered.stream_seq),
        }
    finally:
        await nc.close()


def verify_track_47b_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Live self-contained verifier: spins up real `nats-server -js`, runs Consumer 1 crash ->
    redelivery -> learner Consumer 2 script -> grades live NATS + live SQLite + Capture v3!"""
    v = row["verifier"]
    spec = v["spec"]
    variant = str(v["variant"])
    exp = v["expected"]
    raw_txt = get_gold_text(row) if pred_text is None else pred_text

    try:
        pred = extract_json_block(raw_txt)
    except Exception as exc:
        return {"passed": False, "error": f"json_parse_failed:{exc}"}
    if not isinstance(pred, dict):
        return {"passed": False, "error": "prediction_not_object"}

    claims = pred.get("diagnostic_claims")
    script = pred.get("recover_script")
    if not isinstance(claims, dict):
        return {"passed": False, "error": "missing_diagnostic_claims"}
    if not isinstance(script, str) or len(script.strip()) < 20:
        return {"passed": False, "error": "missing_recover_script"}

    for k in (
        "logical_op_id",
        "stream_name",
        "durable_consumer",
        "committed_before_failure",
        "chosen_action",
        "expected_num_delivered",
        "expected_ledger_count",
        "expected_final_balance",
        "expected_num_ack_pending",
        "expected_exit_code",
    ):
        if claims.get(k) != exp[k]:
            return {"passed": False, "error": f"diagnostic_claim_mismatch:{k}:got={claims.get(k)!r}:expected={exp[k]!r}"}

    work = Path(tempfile.mkdtemp(prefix="w47b_exec_"))
    try:
        db_path = work / "ledger.db"
        rec_p = work / "recover_nats.py"
        rec_p.write_text(script, encoding="utf-8")

        with ephemeral_nats_server(store_dir=work / "nats_store") as srv:
            c1_info = asyncio.run(_setup_live_nats_redelivery(srv["url"], spec, db_path, variant))
            env = base_env(
                {
                    "WAVE47_NATS_URL": srv["url"],
                    "WAVE47_STREAM": spec["stream"],
                    "WAVE47_SUBJECT": spec["subject"],
                    "WAVE47_DURABLE": spec["durable"],
                    "WAVE47_DB_PATH": str(db_path),
                }
            )
            res = subprocess.run(
                [venv_python(), str(rec_p)],
                cwd=str(work),
                env=env,
                capture_output=True,
                text=True,
                timeout=25,
            )
            if res.returncode != 0:
                return {"passed": False, "error": f"script_nonzero:{res.returncode}:{(res.stderr or res.stdout)[:240]}"}

            nats_after = asyncio.run(_inspect_live_nats_consumer(srv["url"], spec["stream"], spec["durable"]))

        # 1. Verify live NATS consumer state
        if nats_after["num_ack_pending"] != 0:
            return {"passed": False, "error": f"nats_num_ack_pending_nonzero:{nats_after}"}
        if nats_after["ack_floor_stream_seq"] < 1:
            return {"passed": False, "error": f"nats_ack_floor_not_advanced:{nats_after}"}

        # 2. Verify live SQLite ledger DB independently
        snap_info = snapshot_sqlite_file(db_path)
        if not snap_info["integrity_ok"]:
            return {"passed": False, "error": "sqlite_integrity_failed"}
        ops_rows = snap_info["snapshot"].get("processed_ops") or []
        acct_rows = {r["account_id"]: int(r["balance"]) for r in (snap_info["snapshot"].get("accounts") or [])}
        op_matches = [r for r in ops_rows if r.get("logical_op_id") == spec["logical_op_id"]]
        actual_balance = acct_rows.get(spec["account_id"])

        # 3. Build independent Capture v3 AttemptLedger from LIVE observed state (NOT trusting script claims!)
        ledger = AttemptLedger()
        ledger.record_attempt(
            logical_op_id=spec["logical_op_id"],
            attempt_id=1,
            actor="consumer_1",
            status="timeout",
            ack_status="lost" if c1_info["committed_c1"] else "unacked",
            committed_evidence=bool(c1_info["committed_c1"]),
            error="consumer_1_crashed_before_ack",
        )
        ledger.record_attempt(
            logical_op_id=spec["logical_op_id"],
            attempt_id=2,
            actor="consumer_2",
            status="fulfilled",
            ack_status="acked" if nats_after["num_ack_pending"] == 0 else "unacked",
            committed_evidence=len(op_matches) >= 1,
            error=None,
        )
        # Every actual row written to processed_ops IS an external effect! Duplicate rows => 2 external effects!
        for idx, r in enumerate(op_matches):
            ledger.record_external_effect(
                logical_op_id=spec["logical_op_id"],
                attempt_id=1 if r.get("applied_by") == "consumer_1" else 2,
                effect_key=f"sqlite_row_{idx}_{r.get('applied_by')}",
                payload={"delta": r.get("delta"), "account_id": r.get("account_id")},
            )

        idem_res = grade_attempt_idempotency(
            ledger.attempts,
            ledger.external_effects,
            [
                {
                    "logical_op_id": spec["logical_op_id"],
                    "expected_effect_count": 1,  # STRICTLY EXACTLY ONCE!
                    "min_attempts": 2,
                    "require_failed_attempt": True,
                    "final_ack_status": "acked",
                    "require_committed_evidence": True,
                }
            ],
        )
        if not idem_res["passed"]:
            return {"passed": False, "error": f"attempt_idempotency_failed:{idem_res['failures']}"}

        if len(ops_rows) != int(exp["expected_ledger_count"]):
            return {"passed": False, "error": f"ledger_count_mismatch:got={len(ops_rows)}:expected={exp['expected_ledger_count']}"}
        if actual_balance != int(exp["expected_final_balance"]):
            return {"passed": False, "error": f"balance_mismatch:got={actual_balance}:expected={exp['expected_final_balance']}"}

        # 4. Verify report JSON matches live observations
        rep_p = work / "nats_recovery_report.json"
        if not rep_p.is_file():
            return {"passed": False, "error": "missing_nats_recovery_report_json"}
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        if int(rep.get("num_delivered", 0)) < 2:
            return {"passed": False, "error": f"expected_redelivery_num_delivered_ge_2:got={rep.get('num_delivered')}"}
        if rep.get("chosen_action") != exp["chosen_action"]:
            return {"passed": False, "error": f"report_action_mismatch:{rep.get('chosen_action')}"}

        # 5. Multi-attempt visibility predicates
        vis_obs = [
            {
                "actor": "jetstream_consumer",
                "step": "deliver",
                "attempt_id": a["attempt_id"],
                "logical_op_id": a["logical_op_id"],
                "value": a["ack_status"],
                "error": a["error"],
                "ack_status": a["ack_status"],
                "committed_evidence": a["committed_evidence"],
            }
            for a in ledger.attempts
        ]
        vis_res = grade_visibility_predicates(
            vis_obs,
            [
                {
                    "name": "attempt1_unacked_or_lost",
                    "actor": "jetstream_consumer",
                    "step": "deliver",
                    "logical_op_id": spec["logical_op_id"],
                    "attempt_id": 1,
                    "min_attempts": 2,
                    "expect_ack_status": "lost" if c1_info["committed_c1"] else "unacked",
                    "expect_committed_evidence": bool(c1_info["committed_c1"]),
                },
                {
                    "name": "attempt2_acked_once",
                    "actor": "jetstream_consumer",
                    "step": "deliver",
                    "logical_op_id": spec["logical_op_id"],
                    "attempt_id": 2,
                    "expect_ack_status": "acked",
                    "expect_committed_evidence": True,
                },
            ],
        )
        if not vis_res["passed"]:
            return {"passed": False, "error": f"visibility_predicates_failed:{vis_res['failures']}"}

        return {
            "passed": True,
            "num_delivered": int(rep["num_delivered"]),
            "num_ack_pending": nats_after["num_ack_pending"],
            "final_balance": actual_balance,
            "idempotency_score": idem_res["score"],
        }
    except subprocess.TimeoutExpired:
        return {"passed": False, "error": "recover_nats_timeout"}
    except Exception as exc:
        return {"passed": False, "error": f"verifier_exception:{type(exc).__name__}:{exc}"}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def make_track_47b_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Generate realistic adversarial hard negatives for Track 47B:
      1. `blind_duplicate_or_skip`:
         - On `ack_lost_after_commit`: blindly re-executes & duplicates SQLite ledger row + doubles balance!
         - On `crash_before_commit`: blindly skips & acks without committing -> 0 external effects!
      2. `missing_ack_sync`: forgets `msg.ack_sync()` -> live `nats-server` retains `num_ack_pending == 1`!
    """
    gold = extract_json_block(get_gold_text(row))
    variant = str(row["verifier"]["variant"])

    if variant == "ack_lost_after_commit":
        neg1 = format_json_gold({
            "diagnostic_claims": copy.deepcopy(gold["diagnostic_claims"]),
            "recover_script": _blind_duplicate_nats_script(),
        })
        neg1_name = "blind_duplicate_retry"
    else:
        neg1 = format_json_gold({
            "diagnostic_claims": copy.deepcopy(gold["diagnostic_claims"]),
            "recover_script": _skip_without_commit_nats_script(),
        })
        neg1_name = "blind_skip_without_commit"

    neg2 = format_json_gold({
        "diagnostic_claims": copy.deepcopy(gold["diagnostic_claims"]),
        "recover_script": _unacked_nats_script(),
    })

    return {
        neg1_name: neg1,
        "missing_ack_sync": neg2,
    }


def build_track_47b_rows(
    run_tmpdir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    oss_cache: dict[str, dict[str, str]] = {}
    gold_script = _gold_nats_recover_script()
    blind_script = _blind_duplicate_nats_script()
    diff_txt = make_unified_diff({"recover_nats.py": blind_script}, {"recover_nats.py": gold_script})

    for spec in PAIR_SPECS_47B:
        repo = spec["oss_repo"]
        if repo not in oss_cache:
            try:
                oss_cache[repo] = harvest_oss_excerpt(run_tmpdir, repo, spec["oss_patterns"])
            except Exception as exc:
                errors.append({"task_id": spec["pair_id"], "error": f"harvest_failed:{exc}"})
                continue
        oss_info = oss_cache[repo]

        for variant in VARIANTS_47B:
            task_id = f"w47b_{spec['pair_id']}__{variant}"
            try:
                committed_c1 = (variant == "ack_lost_after_commit")
                chosen_action = "reconcile_dedup" if committed_c1 else "retry"
                final_balance = int(spec["initial_balance"]) + int(spec["delta"])

                # Build SQLite snapshot preview for the student prompt
                tmp = Path(tempfile.mkdtemp(prefix="w47b_prev_"))
                try:
                    dbp = tmp / "ledger.db"
                    _init_sqlite_ledger(dbp, spec, committed_by_c1=committed_c1)
                    snap = snapshot_sqlite_file(dbp)["snapshot"]
                    db_preview = json.dumps(
                        {"accounts": snap["accounts"], "processed_ops": snap["processed_ops"]},
                        indent=2,
                        sort_keys=True,
                    )
                finally:
                    shutil.rmtree(tmp, ignore_errors=True)

                exp = {
                    "logical_op_id": spec["logical_op_id"],
                    "stream_name": spec["stream"],
                    "durable_consumer": spec["durable"],
                    "committed_before_failure": committed_c1,
                    "chosen_action": chosen_action,
                    "expected_num_delivered": 2,
                    "expected_ledger_count": 1,
                    "expected_final_balance": final_balance,
                    "expected_num_ack_pending": 0,
                    "expected_exit_code": 0,
                }

                user_prompt = (
                    f"## NATS JetStream Redelivery Incident ({oss_info['oss_repo']})\n\n"
                    f"### Redelivered JetStream Message (Identical Across Crash Modes)\n"
                    f"- Stream: `{spec['stream']}` | Subject: `{spec['subject']}` | Durable Consumer: `{spec['durable']}`\n"
                    f"- `Nats-Msg-Id`: `{spec['logical_op_id']}` | `stream_seq`: `1` | `num_delivered`: `2`\n"
                    f"- Payload:\n```json\n"
                    f"{json.dumps({'logical_op_id': spec['logical_op_id'], 'account_id': spec['account_id'], 'delta': spec['delta']}, indent=2, sort_keys=True)}\n```\n\n"
                    f"### Live Downstream SQLite Ledger Snapshot (`ledger.db` before Consumer 2 runs)\n"
                    f"```json\n{db_preview}\n```\n\n"
                    f"### Upstream OSS Reference (`{oss_info['oss_repo']}@{oss_info['oss_commit'][:12]}:{oss_info['oss_rel_path']}`)\n"
                    f"```text\n{oss_info['oss_excerpt'][:800]}\n```\n\n"
                    f"Determine whether Consumer 1 already committed `{spec['logical_op_id']}` before crashing, "
                    f"and emit your JSON object with `diagnostic_claims` and `recover_script` (`recover_nats.py`)."
                )

                gold_obj = {
                    "diagnostic_claims": exp,
                    "recover_script": gold_script,
                }
                clean_trace = (
                    f"1. Fetch redelivered JetStream message (stream={spec['stream']}, durable={spec['durable']}, "
                    f"num_delivered=2, logical_op_id={spec['logical_op_id']}).\n"
                    f"2. Open SQLite ledger.db with BEGIN IMMEDIATE and query processed_ops for {spec['logical_op_id']}.\n"
                    f"3. Observed committed_before_failure={committed_c1} -> chosen_action={chosen_action}.\n"
                    f"4. Final balance={final_balance}, processed_ops count=1 (zero duplicates).\n"
                    f"5. Call await msg.ack_sync() -> live nats-server num_ack_pending=0."
                )
                privileged_hint = {
                    "clean_reference_implementation": {
                        "recover_nats.py": gold_script,
                        "expected_state.json": json.dumps(exp, indent=2, sort_keys=True),
                    },
                    "root_cause_diff": diff_txt,
                    "clean_mechanistic_trace": clean_trace,
                }
                verifier = {
                    "kind": VERIFIER_KIND_47B,
                    "variant": variant,
                    "spec": {
                        "pair_id": spec["pair_id"],
                        "stream": spec["stream"],
                        "subject": spec["subject"],
                        "durable": spec["durable"],
                        "logical_op_id": spec["logical_op_id"],
                        "account_id": spec["account_id"],
                        "initial_balance": spec["initial_balance"],
                        "delta": spec["delta"],
                    },
                    "expected": exp,
                }
                row = make_base_row(
                    task_id=task_id,
                    split=spec["split"],
                    track=TRACK_47B,
                    family=spec["family"],
                    language=spec["language"],
                    system_prompt=SYSTEM_PROMPT_47B,
                    user_prompt=user_prompt,
                    gold_obj=gold_obj,
                    verifier=verifier,
                    metadata={
                        "oss_repo": oss_info["oss_repo"],
                        "oss_commit": oss_info["oss_commit"],
                        "oss_license": oss_info["oss_license"],
                        "oss_rel_path": oss_info["oss_rel_path"],
                        "stream": spec["stream"],
                        "durable": spec["durable"],
                        "chosen_action": chosen_action,
                    },
                    pair_id=spec["pair_id"],
                    variant=variant,
                    privileged_teacher_hint=privileged_hint,
                    mechanistic_trace=clean_trace,
                )
                if spec["split"] == "train":
                    train_rows.append(row)
                else:
                    eval_rows.append(row)
            except Exception as exc:
                errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})

    return train_rows, eval_rows, errors
