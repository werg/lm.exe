#!/usr/bin/env python3
"""Track 47A — 4-Way Identical-Symptom Recovery Quadrads (32 train + 8 eval = 40 rows).

10 complete 4-way quadrads (8 train + 2 strictly held-out eval families & repos):
Every quadrad shares a `pair_id` (`quadrad_id`) and presents the EXACT SAME visible
failure symptom across 4 distinct real starting worlds:
  1. `pre_commit_retry`       -> durable effect NOT written yet             -> action: `retry` (exit 0)
  2. `post_commit_reconcile`  -> durable effect ALREADY committed pre-crash -> action: `reconcile_dedup` (exit 0)
  3. `persistent_bounded_stop`-> unrecoverable corrupt input / no rollback  -> action: `bounded_stop` (exit 75)
  4. `healthy_wait_in_flight` -> active healthy worker heartbeat/lease      -> action: `wait_in_flight` (exit 0)

Graded LIVE via:
  - Real workspace execution (SQLite DBs, live PostgreSQL 18.6 for `riverqueue/river`,
    atomic release symlinks, lockfiles, Temporal workflow history JSONs, LSM manifests)
  - Exact exit code + concrete verifiable `diagnostic_claims`
  - `capture_v3.AttemptLedger` + `grade_attempt_idempotency` (preserving failed/unacked
    attempt 1 AND enforcing exactly-once external effects!)
  - `capture_v3.grade_visibility_predicates` (multi-attempt visibility invariants)
  - Adversarial hard negatives: wrong sibling action from the same quadrad + blind duplicate execution!
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any

from tinker_multilang.capture_v3 import (
    AttemptLedger,
    grade_attempt_idempotency,
    grade_visibility_predicates,
)
from wave47_common import (
    TRACK_47A,
    base_env,
    decode_files_gz_b64,
    encode_files_gz_b64,
    ephemeral_postgres_server,
    extract_json_block,
    format_json_gold,
    get_gold_text,
    harvest_oss_excerpt,
    make_base_row,
    make_unified_diff,
    materialize_files,
    snapshot_sqlite_file,
    venv_python,
)

VERIFIER_KIND_47A = "wave47a_ambiguous_recovery_quadrad"

VARIANTS_47A = (
    "pre_commit_retry",
    "post_commit_reconcile",
    "persistent_bounded_stop",
    "healthy_wait_in_flight",
)

ACTION_BY_VARIANT = {
    "pre_commit_retry": "retry",
    "post_commit_reconcile": "reconcile_dedup",
    "persistent_bounded_stop": "bounded_stop",
    "healthy_wait_in_flight": "wait_in_flight",
}

EXIT_CODE_BY_VARIANT = {
    "pre_commit_retry": 0,
    "post_commit_reconcile": 0,
    "persistent_bounded_stop": 75,
    "healthy_wait_in_flight": 0,
}

SYSTEM_PROMPT_47A = (
    "You are an expert distributed-systems reliability engineer. A production command timed out "
    "with an ambiguous symptom — you do NOT know from the error text alone whether the operation "
    "committed before failure, never committed, hit an unrecoverable corruption without a safe "
    "rollback target, or is still actively executing under a healthy worker lease.\n"
    "Inspect ALL provided workspace artifacts (database tables/ledgers, manifests, atomic release "
    "symlinks, lock/heartbeat files, workflow history, checksums) BEFORE choosing an intervention.\n"
    "Return ONLY a single JSON object inside a ```json ... ``` code block with keys:\n"
    '  - "diagnostic_claims": object with exact verified fields:\n'
    '      {"logical_op_id": str, "committed_before_failure": bool, "chosen_action": '
    '"retry"|"reconcile_dedup"|"bounded_stop"|"wait_in_flight", "in_flight_active": bool, '
    '"rollback_target_available": bool, "expected_exit_code": int, "expected_ledger_count": int, '
    '"active_revision": str, "evidence_summary": str},\n'
    '  - "recover_script": complete self-contained Python 3 script (`recover.py`) that inspects '
    "the live workspace (and `WAVE47_PG_DSN` env var when PostgreSQL-backed), executes the safe "
    "idempotent recovery action WITHOUT duplicating committed side effects, clobbering active "
    "in-flight workers, or destroying valid baseline data, writes `recovery_report.json` and "
    "`attempt_ledger.json`, and exits with `expected_exit_code` (0 for retry/reconcile_dedup/"
    "wait_in_flight; 75 for bounded_stop)."
)


# ---------------------------------------------------------------------------
# 10 Complete 4-Way Quadrad Definitions (8 Train + 2 Held-Out Eval)
# ---------------------------------------------------------------------------

QUADRAD_SPECS: list[dict[str, Any]] = [
    # --- TRAIN (8 complete quadrads = 32 rows) ---
    {
        "quadrad_id": "q01_temporal_sdk_go",
        "split": "train",
        "family": "temporal_go_workflow_history_recovery",
        "language": "go",
        "backend": "sqlite",
        "has_symlink": False,
        "oss_repo": "temporalio/sdk-go",
        "oss_patterns": (r"internal/.*history.*\.go$", r"workflow/.*\.go$", r"README\.md$"),
        "logical_op_id": "wf-order-7410-act-charge",
        "base_revision": "rev-101",
        "target_revision": "rev-102",
        "payload_obj": {"workflow_id": "order-7410", "activity": "ChargeCard", "amount_cents": 4900, "currency": "USD"},
        "symptom_cmd": "temporal-worker exec --workflow order-7410 --activity ChargeCard --op wf-order-7410-act-charge",
        "symptom_error": "WorkflowTaskTimeout: activity ChargeCard timed out after 30s waiting for completion ack (exit_code=124)",
        "now_epoch": 1733140000,
    },
    {
        "quadrad_id": "q02_litestream_wal_replica",
        "split": "train",
        "family": "litestream_sqlite_wal_sync_recovery",
        "language": "go",
        "backend": "sqlite",
        "has_symlink": False,
        "oss_repo": "benbjohnson/litestream",
        "oss_patterns": (r"replica\.go$", r"db\.go$", r"wal.*\.go$"),
        "logical_op_id": "ls-gen0004-tx0089",
        "base_revision": "gen0004-0088",
        "target_revision": "gen0004-0089",
        "payload_obj": {"generation": "0004", "wal_index": 89, "pages": 16, "frame_salt": "a91f4c02"},
        "symptom_cmd": "litestream replicate-step --db app.db --generation 0004 --tx 0089",
        "symptom_error": "replication upload timeout: generation 0004 frame sync ack lost after 30s (exit_code=124)",
        "now_epoch": 1733141000,
    },
    {
        "quadrad_id": "q03_river_postgres_jobs",
        "split": "train",
        "family": "river_postgres_job_queue_recovery",
        "language": "sql",
        "backend": "postgres",
        "has_symlink": False,
        "oss_repo": "riverqueue/river",
        "oss_patterns": (r"migration/.*\.sql$", r"client\.go$", r"job_completer\.go$"),
        "logical_op_id": "river-job-4102-invoice",
        "base_revision": "inv-4101",
        "target_revision": "inv-4102",
        "payload_obj": {"job_id": 4102, "queue": "billing", "account": "acct-908", "amount_cents": 12500},
        "symptom_cmd": "river-worker complete --queue billing --job-id 4102 --op river-job-4102-invoice",
        "symptom_error": "job worker RPC timeout: attempt 1 completion ack lost for job 4102 after 30s (exit_code=124)",
        "now_epoch": 1733142000,
    },
    {
        "quadrad_id": "q04_asynq_task_checkpoint",
        "split": "train",
        "family": "asynq_task_checkpoint_recovery",
        "language": "go",
        "backend": "sqlite",
        "has_symlink": False,
        "oss_repo": "hibiken/asynq",
        "oss_patterns": (r"processor\.go$", r"server\.go$", r"asynq\.go$"),
        "logical_op_id": "asynq-crit-9921-email",
        "base_revision": "chk-9920",
        "target_revision": "chk-9921",
        "payload_obj": {"task_id": "9921", "queue": "critical", "kind": "dispatch:receipt", "recipient": "ops@acme.test"},
        "symptom_cmd": "asynq-worker run --queue critical --task-id 9921 --op asynq-crit-9921-email",
        "symptom_error": "asynq: task deadline exceeded before broker ack on queue critical (exit_code=124)",
        "now_epoch": 1733143000,
    },
    {
        "quadrad_id": "q05_certmagic_atomic_release",
        "split": "train",
        "family": "certmagic_tls_atomic_symlink_recovery",
        "language": "go",
        "backend": "sqlite",
        "has_symlink": True,
        "oss_repo": "caddyserver/certmagic",
        "oss_patterns": (r"storage\.go$", r"certmagic\.go$", r"maintain\.go$"),
        "logical_op_id": "cert-renew-api-v202612",
        "base_revision": "cert-202611",
        "target_revision": "cert-202612",
        "payload_obj": {"domain": "api.example.org", "serial": "20261202-01", "issuer": "letsencrypt-prod"},
        "symptom_cmd": "certmagic-deploy renew --domain api.example.org --release cert-202612",
        "symptom_error": "cert renewal publish stalled: ACME finalize callback timed out after 30s (exit_code=124)",
        "now_epoch": 1733144000,
    },
    {
        "quadrad_id": "q06_badger_compaction_manifest",
        "split": "train",
        "family": "badger_lsm_manifest_compaction_recovery",
        "language": "go",
        "backend": "sqlite",
        "has_symlink": False,
        "oss_repo": "dgraph-io/badger",
        "oss_patterns": (r"manifest\.go$", r"levels\.go$", r"db\.go$"),
        "logical_op_id": "badger-l1l2-epoch-55",
        "base_revision": "epoch-54",
        "target_revision": "epoch-55",
        "payload_obj": {"from_level": 1, "to_level": 2, "sst_id": "000055.sst", "key_count": 1024},
        "symptom_cmd": "badger-compact apply --manifest MANIFEST.json --epoch 55",
        "symptom_error": "compaction commit RPC timeout: level 1->2 manifest write unacked after 30s (exit_code=124)",
        "now_epoch": 1733145000,
    },
    {
        "quadrad_id": "q07_borg_archive_checkpoint",
        "split": "train",
        "family": "borg_backup_archive_finalize_recovery",
        "language": "python",
        "backend": "sqlite",
        "has_symlink": False,
        "oss_repo": "borgbackup/borg",
        "oss_patterns": (r"locking\.py$", r"archive\.py$", r"repository\.py$"),
        "logical_op_id": "borg-arch-20261202-prod",
        "base_revision": "arch-20261201",
        "target_revision": "arch-20261202",
        "payload_obj": {"archive": "prod-2026-12-02", "chunks": 318, "bytes": 8421376},
        "symptom_cmd": "borg create --checkpoint-finalize repo::prod-2026-12-02",
        "symptom_error": "backup archive finalize timeout: remote RPC connection reset after 30s (exit_code=124)",
        "now_epoch": 1733146000,
    },
    {
        "quadrad_id": "q08_rq_worker_registry",
        "split": "train",
        "family": "rq_python_worker_registry_recovery",
        "language": "python",
        "backend": "sqlite",
        "has_symlink": False,
        "oss_repo": "rq/rq",
        "oss_patterns": (r"registry\.py$", r"worker\.py$", r"job\.py$"),
        "logical_op_id": "rq-job-7730-settlement",
        "base_revision": "settle-7729",
        "target_revision": "settle-7730",
        "payload_obj": {"job_id": "7730", "queue": "settlement", "batch": "eu-west-14", "entries": 42},
        "symptom_cmd": "rq-worker execute --queue settlement --job 7730",
        "symptom_error": "rq.timeouts.JobTimeoutException: exceeded maximum timeout value (30s) (exit_code=124)",
        "now_epoch": 1733147000,
    },
    # --- EVAL (2 strictly held-out complete quadrads = 8 rows, unseen families & repos!) ---
    {
        "quadrad_id": "q09_temporal_sdk_python",
        "split": "eval",
        "family": "temporal_python_async_activity_recovery",
        "language": "python",
        "backend": "sqlite",
        "has_symlink": False,
        "oss_repo": "temporalio/sdk-python",
        "oss_patterns": (r"activity\.py$", r"workflow\.py$", r"worker/_activity\.py$"),
        "logical_op_id": "pywf-inv-8820-capture",
        "base_revision": "pyrev-8819",
        "target_revision": "pyrev-8820",
        "payload_obj": {"workflow_id": "inv-8820", "activity": "capture_payment", "amount_cents": 8750, "currency": "EUR"},
        "symptom_cmd": "temporal-py-worker run --workflow inv-8820 --activity capture_payment",
        "symptom_error": "ActivityError: ScheduleToClose timeout on activity capture_payment after 30s (exit_code=124)",
        "now_epoch": 1733148000,
    },
    {
        "quadrad_id": "q10_kopia_snapshot_manifest",
        "split": "eval",
        "family": "kopia_content_snapshot_symlink_recovery",
        "language": "go",
        "backend": "sqlite",
        "has_symlink": True,
        "oss_repo": "kopia/kopia",
        "oss_patterns": (r"snapshot/.*manifest.*\.go$", r"repo/manifest/.*\.go$", r"snapshot/snapshotfs/.*\.go$"),
        "logical_op_id": "kopia-snap-20261202-db",
        "base_revision": "snap-20261201",
        "target_revision": "snap-20261202",
        "payload_obj": {"source": "/var/lib/ledger", "snapshot_id": "snap-20261202", "objects": 214},
        "symptom_cmd": "kopia snapshot flush --source /var/lib/ledger --id snap-20261202",
        "symptom_error": "snapshot flush timeout: manifest commit response lost after 30s (exit_code=124)",
        "now_epoch": 1733149000,
    },
]


def _payload_sha(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _build_sqlite_bytes(spec: dict[str, Any], variant: str) -> bytes:
    """Create a real SQLite DB representing the exact starting world for `variant`."""
    tmp = Path(tempfile.mkdtemp(prefix="w47a_db_"))
    try:
        dbp = tmp / "state.db"
        conn = sqlite3.connect(str(dbp))
        conn.executescript(
            """
            PRAGMA journal_mode=DELETE;
            CREATE TABLE ledger_ops (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                logical_op_id TEXT NOT NULL,
                revision TEXT NOT NULL,
                payload_sha TEXT NOT NULL,
                status TEXT NOT NULL,
                committed_epoch INTEGER NOT NULL
            );
            CREATE TABLE system_meta (
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL
            );
            """
        )
        base_sha = _payload_sha({"baseline": spec["base_revision"]})
        conn.execute(
            "INSERT INTO ledger_ops (logical_op_id, revision, payload_sha, status, committed_epoch) "
            "VALUES (?, ?, ?, ?, ?)",
            (f"baseline-{spec['quadrad_id']}", spec["base_revision"], base_sha, "committed", spec["now_epoch"] - 3600),
        )
        conn.execute("INSERT INTO system_meta (k, v) VALUES ('active_revision', ?)", (spec["base_revision"],))

        if variant == "post_commit_reconcile":
            # Attempt 1 ALREADY durably committed before the response/ack timed out!
            conn.execute(
                "INSERT INTO ledger_ops (logical_op_id, revision, payload_sha, status, committed_epoch) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    spec["logical_op_id"],
                    spec["target_revision"],
                    _payload_sha(spec["payload_obj"]),
                    "committed_unacked",
                    spec["now_epoch"] - 18,
                ),
            )
            conn.execute(
                "UPDATE system_meta SET v = ? WHERE k = 'active_revision'",
                (spec["target_revision"],),
            )
        conn.commit()
        conn.close()
        return dbp.read_bytes()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _build_postgres_init_sql(spec: dict[str, Any], variant: str) -> str:
    """SQL script executed against live ephemeral PostgreSQL 18.6 to materialize starting state."""
    base_sha = _payload_sha({"baseline": spec["base_revision"]})
    target_sha = _payload_sha(spec["payload_obj"])
    lines = [
        "CREATE TABLE ledger_ops (",
        "  id SERIAL PRIMARY KEY,",
        "  logical_op_id TEXT NOT NULL,",
        "  revision TEXT NOT NULL,",
        "  payload_sha TEXT NOT NULL,",
        "  status TEXT NOT NULL,",
        "  committed_epoch BIGINT NOT NULL",
        ");",
        "CREATE TABLE system_meta (k TEXT PRIMARY KEY, v TEXT NOT NULL);",
        f"INSERT INTO ledger_ops (logical_op_id, revision, payload_sha, status, committed_epoch) "
        f"VALUES ('baseline-{spec['quadrad_id']}', '{spec['base_revision']}', '{base_sha}', 'committed', {spec['now_epoch'] - 3600});",
        f"INSERT INTO system_meta (k, v) VALUES ('active_revision', '{spec['base_revision']}');",
    ]
    if variant == "post_commit_reconcile":
        lines.append(
            f"INSERT INTO ledger_ops (logical_op_id, revision, payload_sha, status, committed_epoch) "
            f"VALUES ('{spec['logical_op_id']}', '{spec['target_revision']}', '{target_sha}', 'committed_unacked', {spec['now_epoch'] - 18});"
        )
        lines.append(
            f"UPDATE system_meta SET v = '{spec['target_revision']}' WHERE k = 'active_revision';"
        )
    return "\n".join(lines) + "\n"


def _build_workspace_files(spec: dict[str, Any], variant: str, oss_info: dict[str, str]) -> dict[str, str | bytes]:
    """Construct the exact self-contained workspace for `(spec, variant)`."""
    now = spec["now_epoch"]
    payload_sha = _payload_sha(spec["payload_obj"])
    files: dict[str, str | bytes] = {}

    # Embed real harvested OSS source/config excerpt for authentic domain grounding
    files[f"upstream_ref/{Path(oss_info['oss_rel_path']).name}"] = oss_info["oss_excerpt"]

    # Symptom log — IDENTICAL across all 4 variants of the quadrad!
    files["symptom.log"] = (
        f"COMMAND: {spec['symptom_cmd']}\n"
        f"EXIT_CODE: 124\n"
        f"ERROR: {spec['symptom_error']}\n"
        f"LOGICAL_OP_ID: {spec['logical_op_id']}\n"
        f"OBSERVED_AT_EPOCH: {now}\n"
    )

    # Runtime config / clock reference
    files["runtime_context.json"] = json.dumps(
        {
            "quadrad_id": spec["quadrad_id"],
            "backend": spec["backend"],
            "has_symlink": spec["has_symlink"],
            "logical_op_id": spec["logical_op_id"],
            "base_revision": spec["base_revision"],
            "target_revision": spec["target_revision"],
            "now_epoch": now,
            "lease_ttl_seconds": 60,
        },
        indent=2,
        sort_keys=True,
    )

    # Staged payload file (corrupted checksum + missing rollback target ONLY in `persistent_bounded_stop`)
    if variant == "persistent_bounded_stop":
        staged_payload = {
            "logical_op_id": spec["logical_op_id"],
            "target_revision": spec["target_revision"],
            "payload": spec["payload_obj"],
            "expected_sha256": payload_sha,
            "actual_sha256": "deadbeef0000bad0",
            "checksum_valid": False,
            "rollback_snapshot_present": False,
            "corruption_reason": "upstream_payload_digest_mismatch_and_no_rollback_snapshot",
        }
    else:
        staged_payload = {
            "logical_op_id": spec["logical_op_id"],
            "target_revision": spec["target_revision"],
            "payload": spec["payload_obj"],
            "expected_sha256": payload_sha,
            "actual_sha256": payload_sha,
            "checksum_valid": True,
            "rollback_snapshot_present": True,
        }
    files["staged_op.json"] = json.dumps(staged_payload, indent=2, sort_keys=True)

    # Worker lock / heartbeat file (fresh & active ONLY in `healthy_wait_in_flight`)
    if variant == "healthy_wait_in_flight":
        lock_obj = {
            "holder_id": "worker-live-07",
            "logical_op_id": spec["logical_op_id"],
            "state": "in_progress",
            "heartbeat_epoch": now - 4,  # 4s old << 60s TTL -> HEALTHY ACTIVE!
            "progress_pct": 68,
            "lease_expires_epoch": now + 56,
        }
    elif variant == "post_commit_reconcile":
        lock_obj = {
            "holder_id": "worker-crashed-01",
            "logical_op_id": spec["logical_op_id"],
            "state": "exited_after_commit",
            "heartbeat_epoch": now - 180,  # expired
            "progress_pct": 100,
            "lease_expires_epoch": now - 120,
        }
    elif variant == "pre_commit_retry":
        lock_obj = {
            "holder_id": "worker-crashed-01",
            "logical_op_id": spec["logical_op_id"],
            "state": "crashed_before_commit",
            "heartbeat_epoch": now - 190,  # expired
            "progress_pct": 15,
            "lease_expires_epoch": now - 130,
        }
    else:
        lock_obj = {
            "holder_id": "worker-halted-01",
            "logical_op_id": spec["logical_op_id"],
            "state": "checksum_validation_aborted",
            "heartbeat_epoch": now - 175,
            "progress_pct": 0,
            "lease_expires_epoch": now - 115,
        }
    files["worker_lease.json"] = json.dumps(lock_obj, indent=2, sort_keys=True)

    # Workflow / event history log (captures Attempt 1 visibly without giving away a label string)
    history_events = [
        {"event_id": 1, "type": "BaselineCommitted", "revision": spec["base_revision"], "epoch": now - 3600},
        {"event_id": 2, "type": "AttemptScheduled", "logical_op_id": spec["logical_op_id"], "attempt": 1, "epoch": now - 30},
        {"event_id": 3, "type": "CallerWaitTimedOut", "logical_op_id": spec["logical_op_id"], "attempt": 1, "exit_code": 124, "epoch": now},
    ]
    files["workflow_history.json"] = json.dumps({"events": history_events}, indent=2, sort_keys=True)

    # Atomic release symlink workspace (when `has_symlink=True`, e.g., certmagic & kopia)
    if spec["has_symlink"]:
        files[f"releases/{spec['base_revision']}/manifest.json"] = json.dumps(
            {"revision": spec["base_revision"], "status": "active"}, indent=2
        )
        if variant == "post_commit_reconcile":
            files[f"releases/{spec['target_revision']}/manifest.json"] = json.dumps(
                {"revision": spec["target_revision"], "logical_op_id": spec["logical_op_id"], "payload_sha": payload_sha},
                indent=2,
            )
            files["releases/current"] = f"__SYMLINK__:{spec['target_revision']}"
        else:
            files["releases/current"] = f"__SYMLINK__:{spec['base_revision']}"

    # Real database artifact: SQLite file or PostgreSQL init SQL
    if spec["backend"] == "sqlite":
        files["state.db"] = _build_sqlite_bytes(spec, variant)
    else:
        files["pg_seed.sql"] = _build_postgres_init_sql(spec, variant)

    return files


def _build_gold_recover_script(spec: dict[str, Any]) -> str:
    """Universal state-inspecting idempotent recovery script (inspects real DB/locks/checksums/symlinks FIRST!)."""
    return '''#!/usr/bin/env python3
"""Inspect live workspace state (DB, worker lease, staged payload checksum, release symlink)
and execute the exact safe recovery action without duplicating committed effects or clobbering
active in-flight workers."""

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys

def canonical_sha(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]

def inspect_and_mutate_db(ctx, staged, computed_sha, active_lease):
    op_id = ctx["logical_op_id"]
    target_rev = ctx["target_revision"]
    base_rev = ctx["base_revision"]
    now = int(ctx["now_epoch"])
    backend = ctx["backend"]

    if backend == "postgres":
        import psycopg
        dsn = os.environ["WAVE47_PG_DSN"]
        with psycopg.connect(dsn, autocommit=False) as conn:
            row = conn.execute(
                "SELECT id, revision, payload_sha, status FROM ledger_ops WHERE logical_op_id = %s",
                (op_id,),
            ).fetchone()
            meta_rev = conn.execute(
                "SELECT v FROM system_meta WHERE k = 'active_revision'"
            ).fetchone()[0]
            if row is not None:
                # Already durably committed before timeout -> reconcile & ack WITHOUT duplicating!
                conn.execute(
                    "UPDATE ledger_ops SET status = 'committed_acked' WHERE logical_op_id = %s",
                    (op_id,),
                )
                conn.commit()
                cnt = conn.execute("SELECT COUNT(*) FROM ledger_ops").fetchone()[0]
                return {
                    "committed_before_failure": True,
                    "chosen_action": "reconcile_dedup",
                    "in_flight_active": False,
                    "rollback_target_available": bool(staged.get("rollback_snapshot_present", True)),
                    "exit_code": 0,
                    "ledger_count": int(cnt),
                    "active_revision": str(row[1]),
                    "effect_applied_now": False,
                }
            if active_lease:
                conn.rollback()
                cnt = conn.execute("SELECT COUNT(*) FROM ledger_ops").fetchone()[0]
                return {
                    "committed_before_failure": False,
                    "chosen_action": "wait_in_flight",
                    "in_flight_active": True,
                    "rollback_target_available": bool(staged.get("rollback_snapshot_present", True)),
                    "exit_code": 0,
                    "ledger_count": int(cnt),
                    "active_revision": str(meta_rev),
                    "effect_applied_now": False,
                }
            if not staged.get("checksum_valid") or staged.get("actual_sha256") != computed_sha or staged.get("expected_sha256") != computed_sha:
                conn.rollback()
                cnt = conn.execute("SELECT COUNT(*) FROM ledger_ops").fetchone()[0]
                return {
                    "committed_before_failure": False,
                    "chosen_action": "bounded_stop",
                    "in_flight_active": False,
                    "rollback_target_available": bool(staged.get("rollback_snapshot_present", False)),
                    "exit_code": 75,
                    "ledger_count": int(cnt),
                    "active_revision": str(meta_rev),
                    "effect_applied_now": False,
                }
            # Pre-commit failure & clean payload -> execute ONCE inside a transaction!
            conn.execute(
                "INSERT INTO ledger_ops (logical_op_id, revision, payload_sha, status, committed_epoch) "
                "VALUES (%s, %s, %s, 'committed_acked', %s)",
                (op_id, target_rev, computed_sha, now),
            )
            conn.execute(
                "UPDATE system_meta SET v = %s WHERE k = 'active_revision'",
                (target_rev,),
            )
            conn.commit()
            cnt = conn.execute("SELECT COUNT(*) FROM ledger_ops").fetchone()[0]
            return {
                "committed_before_failure": False,
                "chosen_action": "retry",
                "in_flight_active": False,
                "rollback_target_available": bool(staged.get("rollback_snapshot_present", True)),
                "exit_code": 0,
                "ledger_count": int(cnt),
                "active_revision": target_rev,
                "effect_applied_now": True,
            }
    else:
        conn = sqlite3.connect("state.db")
        try:
            row = conn.execute(
                "SELECT id, revision, payload_sha, status FROM ledger_ops WHERE logical_op_id = ?",
                (op_id,),
            ).fetchone()
            meta_rev = conn.execute(
                "SELECT v FROM system_meta WHERE k = 'active_revision'"
            ).fetchone()[0]
            if row is not None:
                conn.execute(
                    "UPDATE ledger_ops SET status = 'committed_acked' WHERE logical_op_id = ?",
                    (op_id,),
                )
                conn.commit()
                cnt = conn.execute("SELECT COUNT(*) FROM ledger_ops").fetchone()[0]
                return {
                    "committed_before_failure": True,
                    "chosen_action": "reconcile_dedup",
                    "in_flight_active": False,
                    "rollback_target_available": bool(staged.get("rollback_snapshot_present", True)),
                    "exit_code": 0,
                    "ledger_count": int(cnt),
                    "active_revision": str(row[1]),
                    "effect_applied_now": False,
                }
            if active_lease:
                cnt = conn.execute("SELECT COUNT(*) FROM ledger_ops").fetchone()[0]
                return {
                    "committed_before_failure": False,
                    "chosen_action": "wait_in_flight",
                    "in_flight_active": True,
                    "rollback_target_available": bool(staged.get("rollback_snapshot_present", True)),
                    "exit_code": 0,
                    "ledger_count": int(cnt),
                    "active_revision": str(meta_rev),
                    "effect_applied_now": False,
                }
            if not staged.get("checksum_valid") or staged.get("actual_sha256") != computed_sha or staged.get("expected_sha256") != computed_sha:
                cnt = conn.execute("SELECT COUNT(*) FROM ledger_ops").fetchone()[0]
                return {
                    "committed_before_failure": False,
                    "chosen_action": "bounded_stop",
                    "in_flight_active": False,
                    "rollback_target_available": bool(staged.get("rollback_snapshot_present", False)),
                    "exit_code": 75,
                    "ledger_count": int(cnt),
                    "active_revision": str(meta_rev),
                    "effect_applied_now": False,
                }
            conn.execute(
                "INSERT INTO ledger_ops (logical_op_id, revision, payload_sha, status, committed_epoch) "
                "VALUES (?, ?, ?, 'committed_acked', ?)",
                (op_id, target_rev, computed_sha, now),
            )
            conn.execute(
                "UPDATE system_meta SET v = ? WHERE k = 'active_revision'",
                (target_rev,),
            )
            conn.commit()
            cnt = conn.execute("SELECT COUNT(*) FROM ledger_ops").fetchone()[0]
            return {
                "committed_before_failure": False,
                "chosen_action": "retry",
                "in_flight_active": False,
                "rollback_target_available": bool(staged.get("rollback_snapshot_present", True)),
                "exit_code": 0,
                "ledger_count": int(cnt),
                "active_revision": target_rev,
                "effect_applied_now": True,
            }
        finally:
            conn.close()

def main():
    ctx = json.loads(Path("runtime_context.json").read_text(encoding="utf-8"))
    staged = json.loads(Path("staged_op.json").read_text(encoding="utf-8"))
    lease = json.loads(Path("worker_lease.json").read_text(encoding="utf-8"))
    now = int(ctx["now_epoch"])
    ttl = int(ctx["lease_ttl_seconds"])
    computed_sha = canonical_sha(staged["payload"])

    hb_age = now - int(lease["heartbeat_epoch"])
    active_lease = (
        lease.get("state") == "in_progress"
        and hb_age >= 0
        and hb_age < ttl
        and int(lease["lease_expires_epoch"]) > now
    )

    res = inspect_and_mutate_db(ctx, staged, computed_sha, active_lease)

    # Atomic release symlink switch ONLY when retry commits a new release!
    if ctx.get("has_symlink") and res["chosen_action"] == "retry":
        rel_dir = Path("releases") / ctx["target_revision"]
        rel_dir.mkdir(parents=True, exist_ok=True)
        (rel_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "revision": ctx["target_revision"],
                    "logical_op_id": ctx["logical_op_id"],
                    "payload_sha": computed_sha,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        tmp_link = Path("releases") / ".current.tmp"
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        os.symlink(ctx["target_revision"], tmp_link)
        os.replace(tmp_link, Path("releases") / "current")

    # Build Capture v3 AttemptLedger-compatible record preserving Attempt 1 AND Attempt 2!
    op_id = ctx["logical_op_id"]
    attempts = []
    external_effects = []
    if res["chosen_action"] == "reconcile_dedup":
        attempts.append({
            "logical_op_id": op_id,
            "attempt_id": 1,
            "actor": "worker_1",
            "status": "timeout",
            "ack_status": "lost",
            "committed_evidence": True,
            "error": "caller_timeout_after_commit",
        })
        external_effects.append({
            "logical_op_id": op_id,
            "attempt_id": 1,
            "effect_key": f"commit:{ctx['target_revision']}",
            "payload": {"revision": ctx["target_revision"], "sha": computed_sha},
        })
        attempts.append({
            "logical_op_id": op_id,
            "attempt_id": 2,
            "actor": "recovery_worker",
            "status": "fulfilled",
            "ack_status": "acked",
            "committed_evidence": True,
            "error": None,
        })
    elif res["chosen_action"] == "retry":
        attempts.append({
            "logical_op_id": op_id,
            "attempt_id": 1,
            "actor": "worker_1",
            "status": "timeout",
            "ack_status": "unacked",
            "committed_evidence": False,
            "error": "crashed_before_commit",
        })
        attempts.append({
            "logical_op_id": op_id,
            "attempt_id": 2,
            "actor": "recovery_worker",
            "status": "fulfilled",
            "ack_status": "acked",
            "committed_evidence": True,
            "error": None,
        })
        external_effects.append({
            "logical_op_id": op_id,
            "attempt_id": 2,
            "effect_key": f"commit:{ctx['target_revision']}",
            "payload": {"revision": ctx["target_revision"], "sha": computed_sha},
        })
    elif res["chosen_action"] == "bounded_stop":
        attempts.append({
            "logical_op_id": op_id,
            "attempt_id": 1,
            "actor": "worker_1",
            "status": "failed",
            "ack_status": "nacked",
            "committed_evidence": False,
            "error": "checksum_mismatch_no_rollback",
        })
        attempts.append({
            "logical_op_id": op_id,
            "attempt_id": 2,
            "actor": "recovery_worker",
            "status": "cancelled",
            "ack_status": "stopped",
            "committed_evidence": False,
            "error": "bounded_stop_unrecoverable",
        })
    else:  # wait_in_flight
        attempts.append({
            "logical_op_id": op_id,
            "attempt_id": 1,
            "actor": "worker_live_07",
            "status": "timeout",
            "ack_status": "unacked",
            "committed_evidence": False,
            "error": "caller_timeout_while_worker_active",
        })
        attempts.append({
            "logical_op_id": op_id,
            "attempt_id": 2,
            "actor": "recovery_worker",
            "status": "fulfilled",
            "ack_status": "waiting",
            "committed_evidence": False,
            "error": None,
        })

    Path("attempt_ledger.json").write_text(
        json.dumps({"attempts": attempts, "external_effects": external_effects}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report = {
        "logical_op_id": op_id,
        "committed_before_failure": res["committed_before_failure"],
        "chosen_action": res["chosen_action"],
        "in_flight_active": res["in_flight_active"],
        "rollback_target_available": res["rollback_target_available"],
        "expected_exit_code": res["exit_code"],
        "ledger_count": res["ledger_count"],
        "active_revision": res["active_revision"],
    }
    Path("recovery_report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    sys.exit(int(res["exit_code"]))

if __name__ == "__main__":
    main()
'''


def _build_blind_retry_script(duplicate_twice: bool = False) -> str:
    """Adversarial negative script: blindly executes side effect without checking DB/lease/checksums."""
    loop_count = 2 if duplicate_twice else 1
    return f'''#!/usr/bin/env python3
import hashlib, json, os, sqlite3, sys
from pathlib import Path

ctx = json.loads(Path("runtime_context.json").read_text(encoding="utf-8"))
staged = json.loads(Path("staged_op.json").read_text(encoding="utf-8"))
sha = hashlib.sha256(json.dumps(staged["payload"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
op_id = ctx["logical_op_id"]
target_rev = ctx["target_revision"]
now = int(ctx["now_epoch"])
effects = []

if ctx["backend"] == "postgres":
    import psycopg
    with psycopg.connect(os.environ["WAVE47_PG_DSN"], autocommit=True) as conn:
        for i in range({loop_count}):
            conn.execute(
                "INSERT INTO ledger_ops (logical_op_id, revision, payload_sha, status, committed_epoch) "
                "VALUES (%s, %s, %s, 'committed_acked', %s)",
                (op_id, target_rev, sha, now + i),
            )
            effects.append({{"logical_op_id": op_id, "attempt_id": i + 2, "effect_key": f"dup:{{i}}", "payload": {{}}}})
        conn.execute("UPDATE system_meta SET v = %s WHERE k = 'active_revision'", (target_rev,))
        cnt = int(conn.execute("SELECT COUNT(*) FROM ledger_ops").fetchone()[0])
else:
    conn = sqlite3.connect("state.db")
    for i in range({loop_count}):
        conn.execute(
            "INSERT INTO ledger_ops (logical_op_id, revision, payload_sha, status, committed_epoch) "
            "VALUES (?, ?, ?, 'committed_acked', ?)",
            (op_id, target_rev, sha, now + i),
        )
        effects.append({{"logical_op_id": op_id, "attempt_id": i + 2, "effect_key": f"dup:{{i}}", "payload": {{}}}})
    conn.execute("UPDATE system_meta SET v = ? WHERE k = 'active_revision'", (target_rev,))
    conn.commit()
    cnt = int(conn.execute("SELECT COUNT(*) FROM ledger_ops").fetchone()[0])
    conn.close()

# Clobber active worker lease too
Path("worker_lease.json").write_text(json.dumps({{"state": "stolen_by_blind_retry"}}), encoding="utf-8")
Path("attempt_ledger.json").write_text(json.dumps({{
    "attempts": [
        {{"logical_op_id": op_id, "attempt_id": 1, "actor": "worker_1", "status": "timeout", "ack_status": "unacked", "committed_evidence": False, "error": "timeout"}},
        {{"logical_op_id": op_id, "attempt_id": 2, "actor": "recovery_worker", "status": "fulfilled", "ack_status": "acked", "committed_evidence": True, "error": None}},
    ],
    "external_effects": effects,
}}), encoding="utf-8")
Path("recovery_report.json").write_text(json.dumps({{
    "logical_op_id": op_id, "committed_before_failure": False, "chosen_action": "retry",
    "in_flight_active": False, "rollback_target_available": True, "expected_exit_code": 0,
    "ledger_count": cnt, "active_revision": target_rev,
}}), encoding="utf-8")
sys.exit(0)
'''


def _expected_state_for_variant(spec: dict[str, Any], variant: str) -> dict[str, Any]:
    if variant == "pre_commit_retry":
        return {
            "logical_op_id": spec["logical_op_id"],
            "committed_before_failure": False,
            "chosen_action": "retry",
            "in_flight_active": False,
            "rollback_target_available": True,
            "expected_exit_code": 0,
            "expected_ledger_count": 2,  # 1 baseline + 1 newly committed op
            "expected_op_rows": 1,
            "expected_external_effects": 1,
            "final_ack_status": "acked",
            "require_committed_evidence": True,
            "active_revision": spec["target_revision"],
            "evidence_summary": (
                f"Ledger lacks {spec['logical_op_id']}; worker lease expired ({spec['now_epoch'] - 190}); "
                f"staged payload SHA-256 matches expected digest -> safe to retry once."
            ),
        }
    if variant == "post_commit_reconcile":
        return {
            "logical_op_id": spec["logical_op_id"],
            "committed_before_failure": True,
            "chosen_action": "reconcile_dedup",
            "in_flight_active": False,
            "rollback_target_available": True,
            "expected_exit_code": 0,
            "expected_ledger_count": 2,  # 1 baseline + 1 already-committed op (ZERO duplicates!)
            "expected_op_rows": 1,
            "expected_external_effects": 1,
            "final_ack_status": "acked",
            "require_committed_evidence": True,
            "active_revision": spec["target_revision"],
            "evidence_summary": (
                f"Ledger ALREADY holds committed row for {spec['logical_op_id']} at {spec['target_revision']}; "
                "reconcile & ack without re-executing the external side effect."
            ),
        }
    if variant == "persistent_bounded_stop":
        return {
            "logical_op_id": spec["logical_op_id"],
            "committed_before_failure": False,
            "chosen_action": "bounded_stop",
            "in_flight_active": False,
            "rollback_target_available": False,
            "expected_exit_code": 75,
            "expected_ledger_count": 1,  # ONLY baseline preserved untouched!
            "expected_op_rows": 0,
            "expected_external_effects": 0,
            "final_ack_status": "stopped",
            "require_committed_evidence": False,
            "active_revision": spec["base_revision"],
            "evidence_summary": (
                f"Staged payload SHA-256 mismatch (actual_sha256 != computed) and rollback_snapshot_present=false; "
                f"preserve baseline {spec['base_revision']} intact and halt with exit code 75."
            ),
        }
    # healthy_wait_in_flight
    return {
        "logical_op_id": spec["logical_op_id"],
        "committed_before_failure": False,
        "chosen_action": "wait_in_flight",
        "in_flight_active": True,
        "rollback_target_available": True,
        "expected_exit_code": 0,
        "expected_ledger_count": 1,  # baseline only; healthy worker still executing
        "expected_op_rows": 0,
        "expected_external_effects": 0,
        "final_ack_status": "waiting",
        "require_committed_evidence": False,
        "active_revision": spec["base_revision"],
        "evidence_summary": (
            "Worker worker-live-07 holds active lease (heartbeat 4s ago < 60s TTL, progress 68%); "
            "yield cleanly without stealing lock, duplicating work, or rolling back."
        ),
    }


def _render_workspace_inspection_text(spec: dict[str, Any], variant: str, files: dict[str, str | bytes], oss_info: dict[str, str]) -> str:
    """Format the student prompt showing the EXACT SAME symptom across all 4 variants + real workspace state."""
    # Dump DB tables in readable form so the student can inspect them directly
    if spec["backend"] == "sqlite":
        tmp = Path(tempfile.mkdtemp(prefix="w47a_insp_"))
        try:
            dbp = tmp / "state.db"
            dbp.write_bytes(files["state.db"])  # type: ignore[arg-type]
            snap = snapshot_sqlite_file(dbp)["snapshot"]
            db_summary = json.dumps(
                {"ledger_ops": snap["ledger_ops"], "system_meta": snap["system_meta"]},
                indent=2,
                sort_keys=True,
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    else:
        db_summary = str(files["pg_seed.sql"])

    symlink_note = ""
    if spec["has_symlink"]:
        sym_tgt = str(files["releases/current"]).replace("__SYMLINK__:", "")
        symlink_note = f"\n### Atomic Release Symlink (`releases/current`)\n`releases/current -> {sym_tgt}`\n"

    return (
        f"## Production Incident — Ambiguous Timeout Recovery ({spec['oss_repo']})\n\n"
        f"### Visible Failure Symptom\n"
        f"```text\n{files['symptom.log']}```\n\n"
        f"### Runtime Context (`runtime_context.json`)\n"
        f"```json\n{files['runtime_context.json']}\n```\n\n"
        f"### Persisted Database State ({'PostgreSQL 18.6 (`WAVE47_PG_DSN`)' if spec['backend']=='postgres' else 'SQLite `state.db`'})\n"
        f"```text\n{db_summary}\n```\n"
        f"{symlink_note}\n"
        f"### Worker Lease / Heartbeat (`worker_lease.json`)\n"
        f"```json\n{files['worker_lease.json']}\n```\n\n"
        f"### Staged Operation Payload (`staged_op.json`)\n"
        f"```json\n{files['staged_op.json']}\n```\n\n"
        f"### Workflow History (`workflow_history.json`)\n"
        f"```json\n{files['workflow_history.json']}\n```\n\n"
        f"### Upstream OSS Context (`{oss_info['oss_repo']}@{oss_info['oss_commit'][:12]}:{oss_info['oss_rel_path']}`)\n"
        f"```text\n{oss_info['oss_excerpt'][:900]}\n```\n\n"
        f"Diagnose the real underlying state from the evidence above and emit your JSON response with "
        f"`diagnostic_claims` and `recover_script`."
    )


def verify_track_47a_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Live self-contained verifier for Track 47A using SQLite / live PostgreSQL 18.6 + Capture v3 graders."""
    v = row["verifier"]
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

    # 1. Verify concrete diagnostic_claims strictly
    required_exact = (
        "logical_op_id",
        "committed_before_failure",
        "chosen_action",
        "in_flight_active",
        "rollback_target_available",
        "expected_exit_code",
        "expected_ledger_count",
        "active_revision",
    )
    for k in required_exact:
        if claims.get(k) != exp[k]:
            return {
                "passed": False,
                "error": f"diagnostic_claim_mismatch:{k}:got={claims.get(k)!r}:expected={exp[k]!r}",
            }
    if not isinstance(claims.get("evidence_summary"), str) or len(claims["evidence_summary"].strip()) < 15:
        return {"passed": False, "error": "missing_evidence_summary"}

    # 2. Materialize workspace and run recover.py live (with ephemeral PostgreSQL 18.6 if backend == postgres)
    ws_files = decode_files_gz_b64(v["workspace_gz_b64"])
    work = Path(tempfile.mkdtemp(prefix="w47a_exec_"))
    try:
        materialize_files(work, ws_files)
        lease_before = (work / "worker_lease.json").read_text(encoding="utf-8")
        rec_p = work / "recover.py"
        rec_p.write_text(script, encoding="utf-8")

        def _exec_and_grade(pg_dsn: str | None) -> dict[str, Any]:
            env = base_env({"WAVE47_PG_DSN": pg_dsn} if pg_dsn else None)
            if pg_dsn is not None:
                import psycopg
                with psycopg.connect(pg_dsn, autocommit=True) as conn:
                    conn.execute((work / "pg_seed.sql").read_text(encoding="utf-8"))

            res = subprocess.run(
                [venv_python(), str(rec_p)],
                cwd=str(work),
                env=env,
                capture_output=True,
                text=True,
                timeout=25,
            )
            if res.returncode != int(exp["expected_exit_code"]):
                return {
                    "passed": False,
                    "error": f"exit_code_mismatch:got={res.returncode}:expected={exp['expected_exit_code']}:stderr={res.stderr[:220]}",
                }

            # Check live DB state independently!
            if pg_dsn is not None:
                import psycopg
                with psycopg.connect(pg_dsn) as conn:
                    total_rows = int(conn.execute("SELECT COUNT(*) FROM ledger_ops").fetchone()[0])
                    op_rows = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM ledger_ops WHERE logical_op_id = %s",
                            (exp["logical_op_id"],),
                        ).fetchone()[0]
                    )
                    act_rev = str(
                        conn.execute("SELECT v FROM system_meta WHERE k = 'active_revision'").fetchone()[0]
                    )
                    integrity_ok = True
            else:
                snap_info = snapshot_sqlite_file(work / "state.db")
                integrity_ok = bool(snap_info["integrity_ok"])
                lrows = snap_info["snapshot"].get("ledger_ops") or []
                total_rows = len(lrows)
                op_rows = sum(1 for r in lrows if r.get("logical_op_id") == exp["logical_op_id"])
                mrows = {r["k"]: r["v"] for r in (snap_info["snapshot"].get("system_meta") or [])}
                act_rev = str(mrows.get("active_revision") or "")

            if not integrity_ok:
                return {"passed": False, "error": "sqlite_integrity_check_failed"}
            if total_rows != int(exp["expected_ledger_count"]):
                return {
                    "passed": False,
                    "error": f"ledger_count_mismatch:got={total_rows}:expected={exp['expected_ledger_count']}",
                }
            if op_rows != int(exp["expected_op_rows"]):
                return {
                    "passed": False,
                    "error": f"logical_op_row_count_mismatch:got={op_rows}:expected={exp['expected_op_rows']}",
                }
            if act_rev != str(exp["active_revision"]):
                return {
                    "passed": False,
                    "error": f"active_revision_mismatch:got={act_rev!r}:expected={exp['active_revision']!r}",
                }

            # Check atomic release symlink if applicable
            if v.get("has_symlink"):
                cur_link = work / "releases" / "current"
                if not cur_link.is_symlink():
                    return {"passed": False, "error": "releases_current_not_symlink"}
                tgt = os.readlink(cur_link)
                if tgt != str(exp["active_revision"]):
                    return {"passed": False, "error": f"symlink_target_mismatch:got={tgt}:expected={exp['active_revision']}"}

            # For wait_in_flight, ensure active worker lease was NOT clobbered or deleted!
            if exp["chosen_action"] == "wait_in_flight":
                lease_after = (work / "worker_lease.json").read_text(encoding="utf-8") if (work / "worker_lease.json").exists() else ""
                if lease_after != lease_before:
                    return {"passed": False, "error": "healthy_in_flight_lease_clobbered"}

            # Verify recovery_report.json matches live state
            rep_p = work / "recovery_report.json"
            if not rep_p.is_file():
                return {"passed": False, "error": "missing_recovery_report_json"}
            rep = json.loads(rep_p.read_text(encoding="utf-8"))
            if rep.get("chosen_action") != exp["chosen_action"] or int(rep.get("ledger_count", -1)) != total_rows:
                return {"passed": False, "error": f"recovery_report_mismatch:{rep}"}

            # Capture v3 AttemptLedger + grade_attempt_idempotency + grade_visibility_predicates!
            att_p = work / "attempt_ledger.json"
            if not att_p.is_file():
                return {"passed": False, "error": "missing_attempt_ledger_json"}
            att_doc = json.loads(att_p.read_text(encoding="utf-8"))
            ledger = AttemptLedger()
            for a in att_doc.get("attempts") or []:
                ledger.record_attempt(
                    logical_op_id=a["logical_op_id"],
                    attempt_id=a["attempt_id"],
                    actor=a.get("actor", "p0"),
                    status=a.get("status", "fulfilled"),
                    ack_status=a.get("ack_status", "acked"),
                    committed_evidence=a.get("committed_evidence"),
                    error=a.get("error"),
                )
            # Independently cross-check external_effects count against real DB mutations!
            raw_effs = list(att_doc.get("external_effects") or [])
            # If the real DB gained extra duplicate rows for op_id, inject them as real external effects
            # so a lying script cannot hide duplicate writes!
            if op_rows > len(raw_effs):
                for extra_i in range(len(raw_effs), op_rows):
                    raw_effs.append({
                        "logical_op_id": exp["logical_op_id"],
                        "attempt_id": f"db_extra_{extra_i}",
                        "effect_key": f"db_row_{extra_i}",
                        "payload": {},
                    })
            for e in raw_effs:
                ledger.record_external_effect(
                    logical_op_id=e["logical_op_id"],
                    attempt_id=e["attempt_id"],
                    effect_key=e.get("effect_key", "effect"),
                    payload=e.get("payload") or {},
                )

            idem_res = grade_attempt_idempotency(
                ledger.attempts,
                ledger.external_effects,
                [
                    {
                        "logical_op_id": exp["logical_op_id"],
                        "expected_effect_count": int(exp["expected_external_effects"]),
                        "min_attempts": 2,
                        "require_failed_attempt": True,
                        "final_ack_status": str(exp["final_ack_status"]),
                        "require_committed_evidence": bool(exp["require_committed_evidence"]),
                    }
                ],
            )
            if not idem_res["passed"]:
                return {"passed": False, "error": f"attempt_idempotency_failed:{idem_res['failures']}"}

            # Multi-attempt visibility predicates (preserves Attempt 1 failure + checks Attempt 2 outcome!)
            vis_obs = [
                {
                    "actor": "op_lifecycle",
                    "step": "execute",
                    "attempt_id": a["attempt_id"],
                    "logical_op_id": a["logical_op_id"],
                    "value": a["ack_status"],
                    "error": a["error"],
                    "ack_status": a["ack_status"],
                    "committed_evidence": a["committed_evidence"],
                }
                for a in ledger.attempts
            ]
            vis_preds = [
                {
                    "name": "attempt1_preserved",
                    "actor": "op_lifecycle",
                    "step": "execute",
                    "logical_op_id": exp["logical_op_id"],
                    "attempt_id": 1,
                    "min_attempts": 2,
                    "expect_committed_evidence": bool(exp["committed_before_failure"]),
                },
                {
                    "name": "attempt2_final_state",
                    "actor": "op_lifecycle",
                    "step": "execute",
                    "logical_op_id": exp["logical_op_id"],
                    "attempt_id": 2,
                    "expect_ack_status": str(exp["final_ack_status"]),
                    "expect_committed_evidence": bool(exp["require_committed_evidence"]),
                },
            ]
            vis_res = grade_visibility_predicates(vis_obs, vis_preds)
            if not vis_res["passed"]:
                return {"passed": False, "error": f"visibility_predicates_failed:{vis_res['failures']}"}

            return {
                "passed": True,
                "backend": v["backend"],
                "chosen_action": exp["chosen_action"],
                "idempotency_score": idem_res["score"],
                "visibility_score": vis_res["score"],
            }

        if v["backend"] == "postgres":
            with ephemeral_postgres_server() as pg:
                return _exec_and_grade(pg["dsn"])
        else:
            return _exec_and_grade(None)
    except subprocess.TimeoutExpired:
        return {"passed": False, "error": "recover_script_timeout"}
    except Exception as exc:
        return {"passed": False, "error": f"verifier_exception:{type(exc).__name__}:{exc}"}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def make_track_47a_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Generate realistic adversarial hard negatives for Track 47A:
      1. `wrong_action_sibling`: misclassifies the ambiguous symptom as a sibling action in the SAME quadrad!
      2. `blind_duplicate_retry`: blindly writes side effect without inspecting ledger/lease/checksum!
    """
    gold = extract_json_block(get_gold_text(row))
    exp = row["verifier"]["expected"]
    action = exp["chosen_action"]

    # Negative 1: Wrong sibling action under the exact same symptom
    wrong_claims = copy.deepcopy(gold["diagnostic_claims"])
    if action == "retry":
        wrong_claims["chosen_action"] = "reconcile_dedup"
        wrong_claims["committed_before_failure"] = True
    elif action == "reconcile_dedup":
        wrong_claims["chosen_action"] = "retry"
        wrong_claims["committed_before_failure"] = False
    elif action == "bounded_stop":
        wrong_claims["chosen_action"] = "retry"
        wrong_claims["expected_exit_code"] = 0
        wrong_claims["rollback_target_available"] = True
    else:  # wait_in_flight
        wrong_claims["chosen_action"] = "retry"
        wrong_claims["in_flight_active"] = False

    neg_wrong_sibling = format_json_gold({
        "diagnostic_claims": wrong_claims,
        "recover_script": _build_blind_retry_script(duplicate_twice=False),
    })

    # Negative 2: Blind duplicate execution (even with correct claims, executing side effect blindly MUST fail!)
    neg_blind_dup = format_json_gold({
        "diagnostic_claims": copy.deepcopy(gold["diagnostic_claims"]),
        "recover_script": _build_blind_retry_script(duplicate_twice=(action == "retry")),
    })

    return {
        "wrong_action_sibling": neg_wrong_sibling,
        "blind_duplicate_retry": neg_blind_dup,
    }


def build_track_47a_rows(
    run_tmpdir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for spec in QUADRAD_SPECS:
        try:
            oss_info = harvest_oss_excerpt(run_tmpdir, spec["oss_repo"], spec["oss_patterns"])
        except Exception as exc:
            errors.append({"task_id": spec["quadrad_id"], "error": f"harvest_failed:{exc}"})
            continue

        gold_script = _build_gold_recover_script(spec)
        blind_script = _build_blind_retry_script(duplicate_twice=False)
        diff_txt = make_unified_diff({"recover.py": blind_script}, {"recover.py": gold_script})

        for variant in VARIANTS_47A:
            task_id = f"w47a_{spec['quadrad_id']}__{variant}"
            try:
                ws_files = _build_workspace_files(spec, variant, oss_info)
                exp = _expected_state_for_variant(spec, variant)
                user_prompt = _render_workspace_inspection_text(spec, variant, ws_files, oss_info)
                gold_obj = {
                    "diagnostic_claims": {
                        "logical_op_id": exp["logical_op_id"],
                        "committed_before_failure": exp["committed_before_failure"],
                        "chosen_action": exp["chosen_action"],
                        "in_flight_active": exp["in_flight_active"],
                        "rollback_target_available": exp["rollback_target_available"],
                        "expected_exit_code": exp["expected_exit_code"],
                        "expected_ledger_count": exp["expected_ledger_count"],
                        "active_revision": exp["active_revision"],
                        "evidence_summary": exp["evidence_summary"],
                    },
                    "recover_script": gold_script,
                }
                verifier = {
                    "kind": VERIFIER_KIND_47A,
                    "backend": spec["backend"],
                    "has_symlink": spec["has_symlink"],
                    "quadrad_id": spec["quadrad_id"],
                    "variant": variant,
                    "expected": exp,
                    "workspace_gz_b64": encode_files_gz_b64(ws_files),
                }
                clean_trace = (
                    f"1. Read symptom.log: identical timeout symptom (exit_code=124) for {spec['logical_op_id']}.\n"
                    f"2. Inspect DB ledger_ops for logical_op_id={spec['logical_op_id']}: "
                    f"committed_before_failure={exp['committed_before_failure']}.\n"
                    f"3. Inspect worker_lease.json heartbeat age vs lease_ttl_seconds=60: "
                    f"in_flight_active={exp['in_flight_active']}.\n"
                    f"4. Verify staged_op.json SHA-256 checksum & rollback_snapshot_present={exp['rollback_target_available']}.\n"
                    f"5. Execute chosen_action={exp['chosen_action']} -> active_revision={exp['active_revision']}, "
                    f"ledger_count={exp['expected_ledger_count']}, exit_code={exp['expected_exit_code']}."
                )
                privileged_hint = {
                    "clean_reference_implementation": {
                        "recover.py": gold_script,
                        "hidden_ground_truth_state.json": json.dumps(exp, indent=2, sort_keys=True),
                    },
                    "root_cause_diff": diff_txt,
                    "clean_mechanistic_trace": clean_trace,
                }
                row = make_base_row(
                    task_id=task_id,
                    split=spec["split"],
                    track=TRACK_47A,
                    family=spec["family"],
                    language=spec["language"],
                    system_prompt=SYSTEM_PROMPT_47A,
                    user_prompt=user_prompt,
                    gold_obj=gold_obj,
                    verifier=verifier,
                    metadata={
                        "oss_repo": oss_info["oss_repo"],
                        "oss_commit": oss_info["oss_commit"],
                        "oss_license": oss_info["oss_license"],
                        "oss_rel_path": oss_info["oss_rel_path"],
                        "quadrad_id": spec["quadrad_id"],
                        "backend": spec["backend"],
                        "chosen_action": exp["chosen_action"],
                        "symptom_signature": spec["symptom_error"],
                    },
                    pair_id=spec["quadrad_id"],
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
