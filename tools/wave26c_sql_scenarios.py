#!/usr/bin/env python3
"""Real-OSS SQLite DDL extraction & 50 hairy analytical/transactional SQL scenarios for Wave 26C.

Every scenario uses real `CREATE TABLE` DDL extracted verbatim (with minimal SQLite dialect
normalization for Postgres/MySQL migrations) from 14 real cloned OSS repositories in
`/tmp/wave26c_oss_repos/sql/`:
  - Train (9 repos x 4 tasks = 36 tasks):
      usememos/memos, owncast/owncast, authelia/authelia, atuinsh/atuin, arp242/goatcounter,
      knadh/listmonk, getfider/fider, kanboard/kanboard, umami-software/umami
  - Eval (5 repos = 14 tasks: 3+3+3+3+2):
      actualbudget/actual, go-shiori/shiori, karakeep-app/karakeep, LemmyNet/lemmy,
      iv-org/invidious

Strictly repo-disjoint between train and eval, and strictly disjoint from RealPolyglotBench v2
(`dani-garcia/vaultwarden`, `navidrome/navidrome`, `louislam/uptime-kuma`).
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

SQL_OSS_ROOT = Path("/tmp/wave26c_oss_repos/sql")


def extract_create_tables(sql_text: str) -> dict[str, str]:
    """Extract CREATE TABLE statements from real OSS `.sql` migration files."""
    cleaned = re.sub(r"/\*.*?\*/", "", sql_text, flags=re.S)
    lines: list[str] = []
    for ln in cleaned.splitlines():
        if ln.strip().startswith("-->"):
            continue
        out_ch: list[str] = []
        in_sq = False
        i = 0
        while i < len(ln):
            if in_sq:
                if ln[i] == "'":
                    if i + 1 < len(ln) and ln[i + 1] == "'":
                        out_ch.append("''")
                        i += 2
                        continue
                    in_sq = False
                out_ch.append(ln[i])
                i += 1
            else:
                if ln[i] == "'":
                    in_sq = True
                    out_ch.append(ln[i])
                    i += 1
                elif ln[i : i + 2] == "--":
                    break
                else:
                    out_ch.append(ln[i])
                    i += 1
        lines.append("".join(out_ch))
    text = "\n".join(lines)
    out: dict[str, str] = {}
    pat = re.compile(
        r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:public\.)?[`\"\[]?([A-Za-z0-9_]+)[`\"\]]?\s*\(",
        re.I,
    )
    for m in pat.finditer(text):
        name = m.group(1)
        start = m.start()
        i = m.end() - 1
        depth = 0
        in_sq = False
        while i < len(text):
            ch = text[i]
            if in_sq:
                if ch == "'":
                    if i + 1 < len(text) and text[i + 1] == "'":
                        i += 2
                        continue
                    in_sq = False
                i += 1
                continue
            if ch == "'":
                in_sq = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    out[name] = text[start : i + 1].strip() + ";"
                    break
            i += 1
    return out


def normalize_ddl_to_sqlite(stmt: str) -> str:
    """Minimal faithful dialect normalization so Postgres/MySQL OSS DDL runs cleanly in sqlite3."""
    s = stmt
    s = re.sub(r"\bpublic\.", "", s)
    s = re.sub(r"\bCOLLATE\s+[A-Za-z0-9_]+\b", "", s, flags=re.I)
    s = re.sub(r"\bGENERATED\s+BY\s+DEFAULT\s+AS\s+IDENTITY\b", "", s, flags=re.I)
    s = re.sub(r"\b(?:BIG|SMALL)?SERIAL\b", "INTEGER", s, flags=re.I)
    s = re.sub(r"\bTIMESTAMP\s+WITH(?:OUT)?\s+TIME\s+ZONE\b", "TEXT", s, flags=re.I)
    s = re.sub(r"\bTIMESTAMPTZ\b|\bTIMESTAMP\(\d+\)\b|\bJSONB?\b|\bINET\b|\bCITEXT\b", "TEXT", s, flags=re.I)
    s = re.sub(r"\bBYTEA\b", "BLOB", s, flags=re.I)
    s = re.sub(r"\bDOUBLE\s+PRECISION\b", "REAL", s, flags=re.I)
    s = re.sub(r"\bCHARACTER\s+VARYING(?:\(\d+\))?", "TEXT", s, flags=re.I)
    s = re.sub(r"\b(?:VARCHAR\(\d+\)|TEXT|INT(?:EGER)?|INT8)\[\]", "TEXT", s, flags=re.I)
    s = re.sub(r"\bBOOLEAN\b|\bTINYINT\(\d+\)\b|\bINT\(\d+\)\b|\bBIGINT\(\d+\)\b", "INTEGER", s, flags=re.I)
    s = re.sub(r"\bAUTO_INCREMENT\b|\bUNSIGNED\b", "", s, flags=re.I)
    s = re.sub(r"\bMEDIUMTEXT\b|\bLONGTEXT\b", "TEXT", s, flags=re.I)
    s = re.sub(r"::[A-Za-z0-9_\[\]\s]+", "", s)
    s = re.sub(r"\bDEFAULT\s+NOW\(\)", "DEFAULT CURRENT_TIMESTAMP", s, flags=re.I)
    s = re.sub(r"\bDEFAULT\s+gen_random_uuid\(\)", "DEFAULT ''", s, flags=re.I)
    s = re.sub(r"\bDEFAULT\s+true\b", "DEFAULT 1", s, flags=re.I)
    s = re.sub(r"\bDEFAULT\s+false\b", "DEFAULT 0", s, flags=re.I)
    s = re.sub(r",\s*(?:UNIQUE\s+)?(?:KEY|INDEX)\s+[`\"\[]?[A-Za-z0-9_]+[`\"\]]?\s*\([^)]*\)", "", s, flags=re.I)
    # Replace type-position UUID or custom Postgres enums only when preceded by a column name
    for et in (
        "UUID",
        "uuid",
        "list_type",
        "list_optin",
        "list_status",
        "subscriber_status",
        "subscription_status",
        "campaign_status",
        "campaign_type",
        "content_type",
        "template_type",
        "bounce_type",
        "privacy",
    ):
        s = re.sub(rf"(\b[A-Za-z0-9_`\"]+\s+){et}\b", r"\1TEXT", s)
    s = re.sub(r"\bindex\s+TEXT\b", '"index" TEXT', s)
    s = re.sub(r"\bindex\s+int8\b", '"index" INTEGER', s)
    s = re.sub(r"\(\s*index\s*,", '("index",', s)
    s = re.sub(r"\bint8\b|\bint4\b", "INTEGER", s)
    s = s.replace('DEFAULT ""', "DEFAULT ''")
    return s


def load_repo_ddl(repo: str, rel_files: list[str], table_names: list[str], extra_ddl: str = "") -> str:
    """Load real CREATE TABLE statements from the cloned OSS repo and assemble SQLite DDL."""
    rdir = SQL_OSS_ROOT / repo.replace("/", "__")
    all_tables: dict[str, str] = {}
    for rel in rel_files:
        p = rdir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing OSS SQL file {p}")
        all_tables.update(extract_create_tables(p.read_text(encoding="utf-8", errors="ignore")))
    parts = ["PRAGMA foreign_keys = ON;"]
    for t in table_names:
        if t not in all_tables:
            raise KeyError(f"Table {t!r} not found in {repo} ({rel_files})")
        parts.append(normalize_ddl_to_sqlite(all_tables[t]))
    if extra_ddl.strip():
        parts.append(extra_ddl.strip())
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# 14 Real-OSS SQL Repo Packs (9 Train = 36 tasks, 5 Eval = 14 tasks -> 50 total)
# ---------------------------------------------------------------------------

def get_all_sql_repo_packs() -> list[dict[str, Any]]:
    """Return 14 real-OSS SQL repo packs with 50 genuinely hairy SQL scenarios."""
    return [
        # =====================================================================
        # TRAIN REPO 1: usememos/memos (4 tasks)
        # =====================================================================
        {
            "split": "train",
            "repo": "usememos/memos",
            "slug": "memos",
            "files": ["store/migration/sqlite/LATEST.sql"],
            "tables": ["user", "space", "space_member", "memo", "memo_relation", "reaction"],
            "extra_ddl": """
CREATE TABLE memo_audit_log (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  memo_id INTEGER NOT NULL,
  action TEXT NOT NULL,
  old_status TEXT,
  new_status TEXT
);
""",
            "seed_sql": """
INSERT INTO user (id, created_ts, updated_ts, row_status, username, role, email, nickname, password_hash) VALUES
  (1, 1700000100, 1700000100, 'NORMAL', 'alice', 'HOST', 'alice@memos.dev', 'Alice', 'h1'),
  (2, 1700000200, 1700000200, 'NORMAL', 'bob', 'USER', NULL, 'Bob', 'h2'),
  (3, 1700000300, 1700000300, 'NORMAL', 'carol', 'USER', 'carol@memos.dev', 'Carol', 'h3'),
  (4, 1700000400, 1700000400, 'ARCHIVED', 'dave', 'USER', NULL, 'Dave', 'h4');

INSERT INTO space (id, uid, title, description) VALUES
  (10, 'sp-core', 'Core Eng', 'Architecture notes'),
  (20, 'sp-ops', 'Ops Runbooks', 'Incident procedures');

INSERT INTO space_member (space_id, user_id, status, role) VALUES
  (10, 1, 'ACTIVE', 'ADMIN'),
  (10, 2, 'ACTIVE', 'USER'),
  (10, 3, 'INVITED', 'USER'),
  (20, 1, 'ACTIVE', 'ADMIN'),
  (20, 3, 'ACTIVE', 'USER');

INSERT INTO memo (id, uid, creator_id, created_ts, updated_ts, row_status, content, visibility, pinned, space_id) VALUES
  (101, 'm101', 1, 1700010000, 1700010000, 'NORMAL', 'RFC-01 Root Design', 'PUBLIC', 1, 10),
  (102, 'm102', 2, 1700020000, 1700020000, 'NORMAL', 'RFC-01 Storage Layer', 'PUBLIC', 0, 10),
  (103, 'm103', 1, 1700030000, 1700030000, 'NORMAL', 'RFC-01 WAL Details', 'PROTECTED', 0, 10),
  (104, 'm104', 3, 1700040000, 1700040000, 'NORMAL', 'RFC-01 Benchmark Notes', 'PUBLIC', 0, 10),
  (105, 'm105', 2, 1700050000, 1700050000, 'ARCHIVED', 'Legacy Draft', 'PRIVATE', 0, 10),
  (106, 'm106', 3, 1700060000, 1700060000, 'NORMAL', 'Failover Checklist', 'PROTECTED', 1, 20),
  (107, 'm107', 1, 1700070000, 1700070000, 'NORMAL', 'Failover Drill Log', 'PUBLIC', 0, 20);

INSERT INTO memo_relation (memo_id, related_memo_id, type) VALUES
  (101, 102, 'REFERENCE'),
  (102, 103, 'REFERENCE'),
  (103, 104, 'REFERENCE'),
  (104, 102, 'REFERENCE'),
  (101, 106, 'COMMENT'),
  (106, 107, 'REFERENCE');

INSERT INTO reaction (id, created_ts, creator_id, memo_id, reaction_type) VALUES
  (1, 1700011000, 2, 101, 'thumbs_up'),
  (2, 1700012000, 3, 101, 'rocket'),
  (3, 1700021000, 1, 102, 'thumbs_up'),
  (4, 1700031000, 2, 103, 'eyes'),
  (5, 1700061000, 1, 106, 'rocket'),
  (6, 1700071000, 3, 107, 'thumbs_up'),
  (7, 1700072000, 2, 107, 'rocket');
""",
            "scenarios": [
                {
                    "suffix": "01-recursive-graph",
                    "features": ["recursive-cte", "cycle-guard", "multi-join", "aggregation"],
                    "description": "Cycle-guarded recursive reference traversal from root memo 101 with reaction rollup per reachable depth",
                    "sql": """
WITH RECURSIVE ref_tree(memo_id, depth, path) AS (
  SELECT id, 0, ',' || id || ','
  FROM memo
  WHERE id = 101
  UNION ALL
  SELECT mr.related_memo_id, rt.depth + 1, rt.path || mr.related_memo_id || ','
  FROM ref_tree rt
  JOIN memo_relation mr ON mr.memo_id = rt.memo_id
  WHERE mr.type = 'REFERENCE'
    AND rt.depth < 6
    AND INSTR(rt.path, ',' || mr.related_memo_id || ',') = 0
)
SELECT
  rt.memo_id,
  m.uid,
  u.username AS creator,
  rt.depth,
  COUNT(r.id) AS reaction_cnt
FROM ref_tree rt
JOIN memo m ON m.id = rt.memo_id
JOIN user u ON u.id = m.creator_id
LEFT JOIN reaction r ON r.memo_id = m.id
GROUP BY rt.memo_id, m.uid, u.username, rt.depth
ORDER BY rt.depth ASC, rt.memo_id ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "02-window-running-deltas",
                    "features": ["window-row-number", "window-running-sum", "window-lag", "coalesce"],
                    "description": "Per-space chronological window analytics with running reaction totals and inter-memo timestamp deltas",
                    "sql": """
WITH memo_stats AS (
  SELECT
    m.id AS memo_id,
    s.uid AS space_uid,
    u.username,
    m.created_ts,
    COUNT(r.id) AS rx_cnt
  FROM memo m
  JOIN space s ON s.id = m.space_id
  JOIN user u ON u.id = m.creator_id
  LEFT JOIN reaction r ON r.memo_id = m.id
  WHERE m.row_status = 'NORMAL'
  GROUP BY m.id, s.uid, u.username, m.created_ts
)
SELECT
  space_uid,
  memo_id,
  username,
  ROW_NUMBER() OVER (PARTITION BY space_uid ORDER BY created_ts ASC, memo_id ASC) AS seq_in_space,
  rx_cnt,
  SUM(rx_cnt) OVER (
    PARTITION BY space_uid
    ORDER BY created_ts ASC, memo_id ASC
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS running_rx,
  COALESCE(
    created_ts - LAG(created_ts) OVER (PARTITION BY space_uid ORDER BY created_ts ASC, memo_id ASC),
    0
  ) AS delta_sec
FROM memo_stats
ORDER BY space_uid ASC, seq_in_space ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "03-tx-trigger-savepoint",
                    "features": ["transaction", "savepoint-rollback", "trigger-audit", "mutated-state"],
                    "description": "ACID transaction with AFTER UPDATE/DELETE audit trigger, savepoint rollback, and post-commit summary",
                    "sql": """
CREATE TRIGGER trg_memo_status_audit
AFTER UPDATE OF row_status ON memo
WHEN OLD.row_status != NEW.row_status
BEGIN
  INSERT INTO memo_audit_log (memo_id, action, old_status, new_status)
  VALUES (NEW.id, 'STATUS_CHANGE', OLD.row_status, NEW.row_status);
END;

CREATE TRIGGER trg_memo_delete_audit
AFTER DELETE ON memo
BEGIN
  INSERT INTO memo_audit_log (memo_id, action, old_status, new_status)
  VALUES (OLD.id, 'DELETED', OLD.row_status, NULL);
END;

BEGIN;
UPDATE memo SET row_status = 'ARCHIVED' WHERE id = 104;
SAVEPOINT sp_prune;
DELETE FROM memo WHERE id = 105;
UPDATE memo SET row_status = 'ARCHIVED' WHERE id = 101;
ROLLBACK TO sp_prune;
DELETE FROM memo WHERE id = 105;
RELEASE sp_prune;
COMMIT;

SELECT
  m.row_status,
  COUNT(*) AS memo_cnt,
  SUM(m.pinned) AS pinned_cnt
FROM memo m
GROUP BY m.row_status
ORDER BY m.row_status ASC;
""",
                    "mutated_tables": [
                        ("memo", "id ASC"),
                        ("memo_audit_log", "audit_id ASC"),
                    ],
                },
                {
                    "suffix": "04-view-null-3vl",
                    "features": ["view", "null-3vl", "not-exists", "having-filter"],
                    "description": "View over active spaces & members with NULL-email three-valued logic traps and NOT EXISTS anti-join",
                    "sql": """
CREATE VIEW v_user_memo_activity AS
SELECT
  u.id AS user_id,
  u.username,
  COALESCE(u.email, 'no-email') AS contact,
  COUNT(m.id) AS total_memos,
  COUNT(CASE WHEN m.visibility = 'PUBLIC' THEN 1 END) AS public_memos
FROM user u
LEFT JOIN memo m ON m.creator_id = u.id AND m.row_status = 'NORMAL'
GROUP BY u.id, u.username, u.email;

SELECT
  v.username,
  v.contact,
  v.total_memos,
  v.public_memos,
  CASE
    WHEN EXISTS (
      SELECT 1 FROM space_member sm
      WHERE sm.user_id = v.user_id AND sm.status = 'ACTIVE'
    ) THEN 1 ELSE 0
  END AS has_active_space
FROM v_user_memo_activity v
WHERE NOT EXISTS (
  SELECT 1 FROM user u2
  WHERE u2.id = v.user_id AND u2.row_status = 'ARCHIVED'
)
ORDER BY v.total_memos DESC, v.username ASC;
""",
                    "mutated_tables": [],
                },
            ],
        },
        # =====================================================================
        # TRAIN REPO 2: owncast/owncast (4 tasks)
        # =====================================================================
        {
            "split": "train",
            "repo": "owncast/owncast",
            "slug": "owncast",
            "files": [
                "persistence/migrations/00001_init.sql",
                "persistence/migrations/00006_activitypub_delivery_queue.sql",
            ],
            "tables": ["users", "messages", "webhooks", "ap_followers", "ap_outbox", "ap_delivery_queue"],
            "extra_ddl": """
CREATE TABLE moderation_audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  target_id TEXT NOT NULL,
  event TEXT NOT NULL,
  detail TEXT
);
""",
            "seed_sql": """
INSERT INTO users (id, display_name, display_color, created_at, disabled_at, scopes, type) VALUES
  ('u1', 'StreamHost', 1, '2026-01-01T10:00:00Z', NULL, 'MODERATOR', 'STANDARD'),
  ('u2', 'ViewerA', 2, '2026-01-02T10:00:00Z', NULL, NULL, 'STANDARD'),
  ('u3', 'ViewerB', 3, '2026-01-02T11:00:00Z', '2026-01-05T00:00:00Z', NULL, 'STANDARD'),
  ('u4', 'BotRelay', 4, '2026-01-03T10:00:00Z', NULL, 'CAN_SEND_SYSTEM_MESSAGES', 'API');

INSERT INTO messages (id, user_id, body, eventType, hidden_at, timestamp) VALUES
  ('msg1', 'u1', 'Welcome to the stream!', 'CHAT', NULL, '2026-01-10T18:00:00Z'),
  ('msg2', 'u2', 'Audio looks crisp', 'CHAT', NULL, '2026-01-10T18:01:00Z'),
  ('msg3', 'u3', 'spam link here', 'CHAT', '2026-01-10T18:02:00Z', '2026-01-10T18:01:30Z'),
  ('msg4', 'u2', 'Great demo', 'CHAT', NULL, '2026-01-10T18:05:00Z'),
  ('msg5', 'u4', 'Stream quality switched to 1080p', 'SYSTEM', NULL, '2026-01-10T18:06:00Z'),
  ('msg6', 'u1', 'Q&A starting now', 'CHAT', NULL, '2026-01-10T18:10:00Z');

INSERT INTO webhooks (id, url, events, timestamp, last_used) VALUES
  (1, 'https://hooks.example/chat', '["CHAT"]', '2026-01-01T00:00:00Z', '2026-01-10T18:10:00Z'),
  (2, 'https://hooks.example/stream', '["STREAM_STARTED","STREAM_STOPPED"]', '2026-01-01T00:00:00Z', NULL);

INSERT INTO ap_followers (iri, inbox, shared_inbox, name, username, request, created_at, approved_at, disabled_at) VALUES
  ('https://fed1.org/u/ann', 'https://fed1.org/u/ann/inbox', 'https://fed1.org/inbox', 'Ann', 'ann', '{}', '2026-01-01T00:00:00Z', '2026-01-01T00:05:00Z', NULL),
  ('https://fed1.org/u/ben', 'https://fed1.org/u/ben/inbox', 'https://fed1.org/inbox', 'Ben', 'ben', '{}', '2026-01-02T00:00:00Z', '2026-01-02T00:05:00Z', NULL),
  ('https://fed2.org/u/cy', 'https://fed2.org/u/cy/inbox', NULL, 'Cy', 'cy', '{}', '2026-01-03T00:00:00Z', NULL, NULL),
  ('https://fed3.org/u/dan', 'https://fed3.org/u/dan/inbox', 'https://fed3.org/inbox', 'Dan', 'dan', '{}', '2026-01-04T00:00:00Z', '2026-01-04T00:10:00Z', '2026-01-08T00:00:00Z');

INSERT INTO ap_outbox (iri, value, type, created_at, live_notification) VALUES
  ('https://own.cast/o/1', '{"n":1}', 'Create', '2026-01-10T18:00:00Z', 1),
  ('https://own.cast/o/2', '{"n":2}', 'Update', '2026-01-10T18:15:00Z', 0);

INSERT INTO ap_delivery_queue (id, inbox, payload, actor_iri, activity_type, coalesce_key, attempts, next_attempt_at, failed_at, created_at, revision) VALUES
  (1, 'https://fed1.org/inbox', X'7B7D', 'https://fed1.org/u/ann', 'Create', 'live-1', 1, 1700001000, NULL, 1700000000, 1),
  (2, 'https://fed1.org/inbox', X'7B7D', 'https://fed1.org/u/ben', 'Update', 'live-2', 3, 1700002000, NULL, 1700000500, 2),
  (3, 'https://fed2.org/u/cy/inbox', X'7B7D', 'https://fed2.org/u/cy', 'Create', NULL, 5, 1700003000, 1700002900, 1700000100, 1),
  (4, 'https://fed3.org/inbox', X'7B7D', 'https://fed3.org/u/dan', 'Delete', 'rm-1', 2, 1700004000, NULL, 1700000900, 1);
""",
            "scenarios": [
                {
                    "suffix": "01-window-delivery-rank",
                    "features": ["window-dense-rank", "window-running-sum", "left-join", "case"],
                    "description": "Federation delivery queue priority ranking with running attempt totals per inbox",
                    "sql": """
SELECT
  dq.inbox,
  dq.id AS queue_id,
  COALESCE(f.username, 'unknown') AS follower,
  dq.attempts,
  DENSE_RANK() OVER (PARTITION BY dq.inbox ORDER BY dq.attempts DESC, dq.id ASC) AS retry_rank,
  SUM(dq.attempts) OVER (
    PARTITION BY dq.inbox
    ORDER BY dq.created_at ASC, dq.id ASC
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS cum_attempts,
  CASE
    WHEN dq.failed_at IS NOT NULL THEN 'DEAD'
    WHEN f.disabled_at IS NOT NULL THEN 'SKIP_DISABLED'
    WHEN f.approved_at IS NULL THEN 'UNAPPROVED'
    ELSE 'READY'
  END AS dispatch_state
FROM ap_delivery_queue dq
LEFT JOIN ap_followers f ON f.iri = dq.actor_iri
ORDER BY dq.inbox ASC, dq.created_at ASC, dq.id ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "02-tx-hide-trigger",
                    "features": ["transaction", "trigger-audit", "update-where", "mutated-state"],
                    "description": "Moderation transaction hiding messages from disabled users and pruning failed queue items with trigger audit",
                    "sql": """
CREATE TRIGGER trg_msg_hidden_audit
AFTER UPDATE OF hidden_at ON messages
WHEN OLD.hidden_at IS NULL AND NEW.hidden_at IS NOT NULL
BEGIN
  INSERT INTO moderation_audit (target_id, event, detail)
  VALUES (NEW.id, 'MSG_HIDDEN', NEW.user_id);
END;

CREATE TRIGGER trg_dq_drop_audit
AFTER DELETE ON ap_delivery_queue
BEGIN
  INSERT INTO moderation_audit (target_id, event, detail)
  VALUES (OLD.id, 'QUEUE_PRUNED', OLD.activity_type);
END;

BEGIN;
UPDATE messages
SET hidden_at = '2026-01-10T18:20:00Z'
WHERE user_id = 'u2' AND id = 'msg2';

DELETE FROM ap_delivery_queue
WHERE failed_at IS NOT NULL
   OR actor_iri IN (SELECT iri FROM ap_followers WHERE disabled_at IS NOT NULL);
COMMIT;

SELECT
  u.display_name,
  COUNT(m.id) AS total_msgs,
  COUNT(m.hidden_at) AS hidden_msgs,
  COUNT(m.id) - COUNT(m.hidden_at) AS visible_msgs
FROM users u
LEFT JOIN messages m ON m.user_id = u.id
GROUP BY u.id, u.display_name
ORDER BY visible_msgs DESC, u.display_name ASC;
""",
                    "mutated_tables": [
                        ("messages", "id ASC"),
                        ("ap_delivery_queue", "id ASC"),
                        ("moderation_audit", "id ASC"),
                    ],
                },
                {
                    "suffix": "03-recursive-backoff",
                    "features": ["recursive-cte", "math-backoff", "aggregation"],
                    "description": "Recursive exponential retry schedule simulation for active ActivityPub delivery queue entries",
                    "sql": """
WITH RECURSIVE retry_plan(queue_id, step_no, attempt_num, scheduled_ts) AS (
  SELECT id, 0, attempts, next_attempt_at
  FROM ap_delivery_queue
  WHERE failed_at IS NULL
  UNION ALL
  SELECT rp.queue_id, rp.step_no + 1, rp.attempt_num + 1, rp.scheduled_ts + (60 * (1 << rp.step_no))
  FROM retry_plan rp
  WHERE rp.step_no < 3 AND rp.attempt_num < 4
)
SELECT
  queue_id,
  COUNT(*) AS total_slots,
  MIN(scheduled_ts) AS first_ts,
  MAX(scheduled_ts) AS last_ts,
  MAX(attempt_num) AS max_attempt
FROM retry_plan
GROUP BY queue_id
ORDER BY queue_id ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "04-view-null-scopes",
                    "features": ["view", "null-3vl", "window-lag", "case"],
                    "description": "Chat visibility view with NULL-safe scope checks and per-user message sequence gaps",
                    "sql": """
CREATE VIEW v_visible_chat AS
SELECT
  m.id,
  m.user_id,
  u.display_name,
  COALESCE(u.scopes, 'VIEWER') AS effective_scope,
  m.eventType,
  m.timestamp
FROM messages m
JOIN users u ON u.id = m.user_id
WHERE m.hidden_at IS NULL AND u.disabled_at IS NULL;

SELECT
  id,
  display_name,
  effective_scope,
  ROW_NUMBER() OVER (ORDER BY timestamp ASC, id ASC) AS global_seq,
  COALESCE(LAG(display_name) OVER (ORDER BY timestamp ASC, id ASC), 'START') AS prev_speaker
FROM v_visible_chat
ORDER BY global_seq ASC;
""",
                    "mutated_tables": [],
                },
            ],
        },
        # =====================================================================
        # TRAIN REPO 3: authelia/authelia (4 tasks)
        # =====================================================================
        {
            "split": "train",
            "repo": "authelia/authelia",
            "slug": "authelia",
            "files": [
                "internal/storage/migrations/sqlite/V0001.Initial_Schema.up.sql",
                "internal/storage/migrations/sqlite/V0004.OpenIDConnect.up.sql",
            ],
            "tables": [
                "authentication_logs",
                "totp_configurations",
                "user_preferences",
                "user_opaque_identifier",
                "oauth2_consent_session",
                "oauth2_access_token_session",
            ],
            "extra_ddl": """
CREATE UNIQUE INDEX user_opaque_identifier_identifier_key ON user_opaque_identifier (identifier);
CREATE UNIQUE INDEX oauth2_consent_session_challenge_id_key ON oauth2_consent_session (challenge_id);
CREATE TABLE security_incidents (
  incident_id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT NOT NULL,
  reason TEXT NOT NULL
);
""",
            "seed_sql": """
INSERT INTO authentication_logs (id, time, successful, banned, username, auth_type, remote_ip, request_uri, request_method) VALUES
  (1, '2026-02-01 09:00:00', 0, 0, 'alice', '1FA', '10.0.0.5', '/login', 'POST'),
  (2, '2026-02-01 09:01:00', 0, 0, 'alice', '1FA', '10.0.0.5', '/login', 'POST'),
  (3, '2026-02-01 09:02:00', 1, 0, 'alice', '1FA', '10.0.0.5', '/login', 'POST'),
  (4, '2026-02-01 09:03:00', 1, 0, 'alice', 'TOTP', '10.0.0.5', '/2fa', 'POST'),
  (5, '2026-02-01 09:10:00', 0, 0, 'bob', '1FA', '192.168.1.9', '/login', 'POST'),
  (6, '2026-02-01 09:11:00', 0, 1, 'bob', '1FA', '192.168.1.9', '/login', 'POST'),
  (7, '2026-02-01 09:15:00', 1, 0, 'carol', '1FA', NULL, '/login', 'POST');

INSERT INTO totp_configurations (id, username, issuer, algorithm, digits, period, secret) VALUES
  (1, 'alice', 'Authelia', 'SHA1', 6, 30, X'DEADBEEF'),
  (2, 'carol', 'Authelia', 'SHA256', 8, 30, X'CAFEBABE');

INSERT INTO user_preferences (id, username, second_factor_method) VALUES
  (1, 'alice', 'totp'),
  (2, 'bob', 'webauthn'),
  (3, 'carol', 'totp');

INSERT INTO user_opaque_identifier (id, service, sector_id, username, identifier) VALUES
  (1, 'openid', 'sec1', 'alice', 'sub-alice'),
  (2, 'openid', 'sec1', 'bob', 'sub-bob');

INSERT INTO oauth2_consent_session (id, challenge_id, client_id, subject, authorized, granted, requested_at, responded_at, expires_at, form_data, requested_scopes, granted_scopes, requested_audience, granted_audience) VALUES
  (1, 'ch-1', 'grafana', 'sub-alice', 1, 1, '2026-02-01 09:05:00', '2026-02-01 09:05:10', '2026-02-01 10:05:00', '', 'openid profile', 'openid profile', 'aud1', 'aud1'),
  (2, 'ch-2', 'gitea', 'sub-alice', 1, 1, '2026-02-01 09:06:00', '2026-02-01 09:06:05', '2026-02-01 10:06:00', '', 'openid email', 'openid', 'aud2', ''),
  (3, 'ch-3', 'grafana', 'sub-bob', 0, 0, '2026-02-01 09:12:00', NULL, NULL, '', 'openid profile', '', '', '');

INSERT INTO oauth2_access_token_session (id, challenge_id, request_id, client_id, signature, subject, requested_at, requested_scopes, granted_scopes, requested_audience, granted_audience, active, revoked, form_data, session_data) VALUES
  (1, 'ch-1', 'req-1', 'grafana', 'sig-1', 'sub-alice', '2026-02-01 09:05:11', 'openid profile', 'openid profile', 'aud1', 'aud1', 1, 0, '', X'01'),
  (2, 'ch-2', 'req-2', 'gitea', 'sig-2', 'sub-alice', '2026-02-01 09:06:06', 'openid email', 'openid', 'aud2', '', 1, 0, '', X'02'),
  (3, 'ch-3', 'req-3', 'grafana', 'sig-3', 'sub-bob', '2026-02-01 09:12:05', 'openid profile', '', '', '', 0, 1, '', X'03');
""",
            "scenarios": [
                {
                    "suffix": "01-window-auth-streaks",
                    "features": ["window-lag", "window-running-sum", "gaps-and-islands", "coalesce"],
                    "description": "Auth failure streak detection using LAG and cumulative failure counters per user",
                    "sql": """
WITH ordered_logs AS (
  SELECT
    id,
    username,
    auth_type,
    successful,
    banned,
    COALESCE(remote_ip, 'unknown-ip') AS ip,
    LAG(successful) OVER (PARTITION BY username ORDER BY time ASC, id ASC) AS prev_ok,
    SUM(CASE WHEN successful = 0 THEN 1 ELSE 0 END) OVER (
      PARTITION BY username
      ORDER BY time ASC, id ASC
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS cum_failures
  FROM authentication_logs
)
SELECT
  id,
  username,
  auth_type,
  ip,
  successful,
  cum_failures,
  CASE
    WHEN successful = 1 AND prev_ok = 0 THEN 'RECOVERED'
    WHEN banned = 1 THEN 'BANNED'
    WHEN successful = 0 THEN 'FAILED'
    ELSE 'CLEAN_OK'
  END AS transition
FROM ordered_logs
ORDER BY username ASC, id ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "02-tx-revoke-trigger",
                    "features": ["transaction", "trigger-audit", "update-correlated", "mutated-state"],
                    "description": "Revoke active OAuth2 tokens for partial-scope consents and log banned accounts via trigger",
                    "sql": """
CREATE TRIGGER trg_oauth_revoke_audit
AFTER UPDATE OF revoked ON oauth2_access_token_session
WHEN OLD.revoked = 0 AND NEW.revoked = 1
BEGIN
  INSERT INTO security_incidents (username, reason)
  VALUES (NEW.subject, 'TOKEN_REVOKED:' || NEW.client_id);
END;

BEGIN;
UPDATE oauth2_access_token_session
SET active = 0, revoked = 1
WHERE challenge_id IN (
  SELECT challenge_id FROM oauth2_consent_session
  WHERE requested_scopes != granted_scopes
);
INSERT INTO security_incidents (username, reason)
SELECT DISTINCT username, 'BANNED_LOGIN'
FROM authentication_logs
WHERE banned = 1;
COMMIT;

SELECT
  client_id,
  COUNT(*) AS token_cnt,
  SUM(active) AS active_cnt,
  SUM(revoked) AS revoked_cnt
FROM oauth2_access_token_session
GROUP BY client_id
ORDER BY client_id ASC;
""",
                    "mutated_tables": [
                        ("oauth2_access_token_session", "id ASC"),
                        ("security_incidents", "incident_id ASC"),
                    ],
                },
                {
                    "suffix": "03-recursive-scope-split",
                    "features": ["recursive-cte", "string-tokenization", "aggregation"],
                    "description": "Recursive CTE splitting space-delimited OAuth2 requested_scopes into individual tokens with grant stats",
                    "sql": """
WITH RECURSIVE scope_tokens(consent_id, client_id, granted, token, rest) AS (
  SELECT
    id,
    client_id,
    granted,
    CASE WHEN INSTR(requested_scopes, ' ') > 0
         THEN SUBSTR(requested_scopes, 1, INSTR(requested_scopes, ' ') - 1)
         ELSE requested_scopes END,
    CASE WHEN INSTR(requested_scopes, ' ') > 0
         THEN SUBSTR(requested_scopes, INSTR(requested_scopes, ' ') + 1)
         ELSE '' END
  FROM oauth2_consent_session
  WHERE requested_scopes != ''
  UNION ALL
  SELECT
    consent_id,
    client_id,
    granted,
    CASE WHEN INSTR(rest, ' ') > 0
         THEN SUBSTR(rest, 1, INSTR(rest, ' ') - 1)
         ELSE rest END,
    CASE WHEN INSTR(rest, ' ') > 0
         THEN SUBSTR(rest, INSTR(rest, ' ') + 1)
         ELSE '' END
  FROM scope_tokens
  WHERE rest != ''
)
SELECT
  token AS scope_name,
  COUNT(*) AS request_cnt,
  SUM(granted) AS granted_cnt
FROM scope_tokens
GROUP BY token
ORDER BY request_cnt DESC, scope_name ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "04-view-2fa-posture",
                    "features": ["view", "left-join", "null-3vl", "case"],
                    "description": "Multi-table 2FA compliance posture view combining preferences, TOTP enrollment, and login logs",
                    "sql": """
CREATE VIEW v_user_2fa_posture AS
SELECT
  p.username,
  p.second_factor_method,
  CASE WHEN t.id IS NOT NULL THEN t.algorithm ELSE 'UNENROLLED' END AS totp_algo,
  COUNT(a.id) AS login_events,
  SUM(CASE WHEN a.successful = 1 THEN 1 ELSE 0 END) AS ok_events,
  MAX(a.banned) AS ever_banned
FROM user_preferences p
LEFT JOIN totp_configurations t ON t.username = p.username
LEFT JOIN authentication_logs a ON a.username = p.username
GROUP BY p.username, p.second_factor_method, t.id, t.algorithm;

SELECT
  username,
  second_factor_method,
  totp_algo,
  login_events,
  ok_events,
  CASE
    WHEN ever_banned = 1 THEN 'LOCKED'
    WHEN second_factor_method = 'totp' AND totp_algo != 'UNENROLLED' THEN 'COMPLIANT'
    ELSE 'REVIEW'
  END AS posture
FROM v_user_2fa_posture
ORDER BY username ASC;
""",
                    "mutated_tables": [],
                },
            ],
        },
        # =====================================================================
        # TRAIN REPO 4: atuinsh/atuin (4 tasks)
        # =====================================================================
        {
            "split": "train",
            "repo": "atuinsh/atuin",
            "slug": "atuin",
            "files": [
                "crates/atuin-server/src/db/sqlite/migrations/20240621110730_create-users.sql",
                "crates/atuin-server/src/db/sqlite/migrations/20240108124831_create-sessions.sql",
                "crates/atuin-server/src/db/sqlite/migrations/20240108124830_create-history.sql",
                "crates/atuin-server/src/db/sqlite/migrations/20231203124112_create-store.sql",
            ],
            "tables": ["users", "sessions", "history", "store"],
            "extra_ddl": """
CREATE TABLE sync_audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  table_name TEXT NOT NULL,
  record_key TEXT NOT NULL,
  op TEXT NOT NULL
);
""",
            "seed_sql": """
INSERT INTO users (id, username, email, password, created_at, verified_at) VALUES
  (1, 'dev_ada', 'ada@shell.io', 'pw1', '2026-01-01 00:00:00', '2026-01-01 00:05:00'),
  (2, 'dev_lin', 'lin@shell.io', 'pw2', '2026-01-02 00:00:00', NULL),
  (3, 'dev_kai', 'kai@shell.io', 'pw3', '2026-01-03 00:00:00', '2026-01-03 01:00:00');

INSERT INTO sessions (id, user_id, token) VALUES
  (10, 1, 'tok-ada-1'),
  (11, 1, 'tok-ada-2'),
  (12, 2, 'tok-lin-1');

INSERT INTO history (id, client_id, user_id, hostname, timestamp, data, created_at, deleted_at) VALUES
  (1, 'c1', 1, 'laptop-a', '2026-02-10 10:00:00', 'git status', '2026-02-10 10:00:01', NULL),
  (2, 'c2', 1, 'laptop-a', '2026-02-10 10:02:00', 'cargo test', '2026-02-10 10:02:01', NULL),
  (3, 'c3', 1, 'server-b', '2026-02-10 10:05:00', 'kubectl get po', '2026-02-10 10:05:01', '2026-02-10 11:00:00'),
  (4, 'c4', 2, 'workstation', '2026-02-10 10:01:00', 'docker ps', '2026-02-10 10:01:01', NULL),
  (5, 'c5', 2, 'workstation', '2026-02-10 10:09:00', 'sqlite3 app.db', '2026-02-10 10:09:01', NULL),
  (6, 'c6', 3, 'mini-pc', '2026-02-10 10:12:00', 'jq . pkg.json', '2026-02-10 10:12:01', NULL);

INSERT INTO store (id, client_id, host, idx, timestamp, version, tag, data, cek, user_id, created_at) VALUES
  (1, 's1', 'host-1', 0, 1000, 'v0', 'history', X'0102', X'AA', 1, '2026-02-10 10:00:00'),
  (2, 's2', 'host-1', 1, 1050, 'v0', 'history', X'010203', X'AA', 1, '2026-02-10 10:01:00'),
  (3, 's3', 'host-1', 2, 1120, 'v0', 'kv', X'04', X'BB', 1, '2026-02-10 10:03:00'),
  (4, 's4', 'host-2', 0, 1010, 'v0', 'history', X'05060708', X'CC', 2, '2026-02-10 10:01:00'),
  (5, 's5', 'host-2', 1, 1200, 'v0', 'history', X'09', X'CC', 2, '2026-02-10 10:04:00'),
  (6, 's6', 'host-3', 0, 1300, 'v0', 'dotfiles', X'0A0B', X'DD', 3, '2026-02-10 10:05:00');
""",
            "scenarios": [
                {
                    "suffix": "01-window-store-deltas",
                    "features": ["window-lag", "window-running-sum", "blob-length", "multi-join"],
                    "description": "Per-host encrypted store record byte accumulation and timestamp deltas using LAG and LENGTH(BLOB)",
                    "sql": """
SELECT
  u.username,
  s.host,
  s.idx,
  s.tag,
  LENGTH(s.data) AS payload_bytes,
  SUM(LENGTH(s.data)) OVER (
    PARTITION BY s.host
    ORDER BY s.idx ASC
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS running_bytes,
  COALESCE(s.timestamp - LAG(s.timestamp) OVER (PARTITION BY s.host ORDER BY s.idx ASC), 0) AS ts_delta
FROM store s
JOIN users u ON u.id = s.user_id
ORDER BY s.host ASC, s.idx ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "02-recursive-gap-check",
                    "features": ["recursive-cte", "gap-detection", "left-join"],
                    "description": "Recursive sequence generator detecting missing or present store indices per host up to idx 3",
                    "sql": """
WITH RECURSIVE host_bounds AS (
  SELECT host, MAX(idx) + 1 AS target_max FROM store GROUP BY host
),
expected_idx(host, idx, target_max) AS (
  SELECT host, 0, target_max FROM host_bounds
  UNION ALL
  SELECT host, idx + 1, target_max FROM expected_idx WHERE idx < target_max
)
SELECT
  e.host,
  e.idx,
  CASE WHEN s.id IS NOT NULL THEN s.tag ELSE 'MISSING_SLOT' END AS slot_state
FROM expected_idx e
LEFT JOIN store s ON s.host = e.host AND s.idx = e.idx
ORDER BY e.host ASC, e.idx ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "03-tx-softdelete-upsert",
                    "features": ["transaction", "trigger-audit", "upsert", "mutated-state"],
                    "description": "Transaction tombstoning unverified user history and upserting a store record with trigger logging",
                    "sql": """
CREATE TRIGGER trg_history_tombstone
AFTER UPDATE OF deleted_at ON history
WHEN OLD.deleted_at IS NULL AND NEW.deleted_at IS NOT NULL
BEGIN
  INSERT INTO sync_audit (table_name, record_key, op)
  VALUES ('history', NEW.client_id, 'TOMBSTONED');
END;

CREATE TRIGGER trg_store_insert
AFTER INSERT ON store
BEGIN
  INSERT INTO sync_audit (table_name, record_key, op)
  VALUES ('store', NEW.client_id, 'INSERTED');
END;

BEGIN;
UPDATE history
SET deleted_at = '2026-02-10 12:00:00'
WHERE user_id IN (SELECT id FROM users WHERE verified_at IS NULL)
  AND deleted_at IS NULL;

INSERT INTO store (id, client_id, host, idx, timestamp, version, tag, data, cek, user_id, created_at)
VALUES (7, 's7', 'host-1', 3, 1250, 'v0', 'history', X'0C0D', X'AA', 1, '2026-02-10 12:01:00')
ON CONFLICT(id) DO UPDATE SET timestamp = excluded.timestamp;
COMMIT;

SELECT
  u.username,
  COUNT(h.id) AS total_hist,
  COUNT(h.deleted_at) AS deleted_hist,
  (SELECT COUNT(*) FROM store s WHERE s.user_id = u.id) AS store_cnt
FROM users u
LEFT JOIN history h ON h.user_id = u.id
GROUP BY u.id, u.username
ORDER BY u.id ASC;
""",
                    "mutated_tables": [
                        ("history", "id ASC"),
                        ("store", "id ASC"),
                        ("sync_audit", "id ASC"),
                    ],
                },
                {
                    "suffix": "04-view-session-activity",
                    "features": ["view", "null-3vl", "not-exists", "aggregation"],
                    "description": "Verified-account session and active history summary excluding tombstoned rows",
                    "sql": """
CREATE VIEW v_user_sync_summary AS
SELECT
  u.id,
  u.username,
  CASE WHEN u.verified_at IS NULL THEN 0 ELSE 1 END AS is_verified,
  (SELECT COUNT(*) FROM sessions se WHERE se.user_id = u.id) AS session_cnt,
  (SELECT COUNT(*) FROM history h WHERE h.user_id = u.id AND h.deleted_at IS NULL) AS live_hist_cnt
FROM users u;

SELECT
  username,
  is_verified,
  session_cnt,
  live_hist_cnt,
  CASE
    WHEN session_cnt = 0 THEN 'NO_ACTIVE_SESSION'
    WHEN is_verified = 0 THEN 'UNVERIFIED_SESSION'
    ELSE 'HEALTHY'
  END AS health
FROM v_user_sync_summary
ORDER BY live_hist_cnt DESC, username ASC;
""",
                    "mutated_tables": [],
                },
            ],
        },
        # =====================================================================
        # TRAIN REPO 5: arp242/goatcounter (4 tasks)
        # =====================================================================
        {
            "split": "train",
            "repo": "arp242/goatcounter",
            "slug": "goatcounter",
            "files": ["db/migrate/2022-01-13-1-unfk-sqlite.sql"],
            "tables": ["users2", "api_tokens2", "paths2", "hit_counts2", "ref_counts2"],
            "extra_ddl": """
CREATE TABLE path_merge_audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  path_id INTEGER NOT NULL,
  note TEXT NOT NULL
);
""",
            "seed_sql": """
INSERT INTO users2 (user_id, site_id, email, email_verified, password, totp_enabled, access, settings, created_at) VALUES
  (1, 10, 'owner@gc.test', 1, X'01', 1, '{"all":"a"}', '{}', '2026-01-01 00:00:00'),
  (2, 10, 'analyst@gc.test', 1, X'02', 0, '{"all":"r"}', '{}', '2026-01-02 00:00:00'),
  (3, 20, 'ops@gc.test', 0, X'03', 0, '{"all":"a"}', '{}', '2026-01-03 00:00:00');

INSERT INTO api_tokens2 (api_token_id, site_id, user_id, name, token, permissions, created_at) VALUES
  (1, 10, 1, 'ci-export', 'tok-ci-export-001', 7, '2026-01-05 00:00:00'),
  (2, 10, 2, 'readonly-dash', 'tok-readonly-002', 1, '2026-01-06 00:00:00');

INSERT INTO paths2 (path_id, site_id, path, title, event) VALUES
  (100, 10, '/docs', 'Docs Home', 0),
  (101, 10, '/docs/install', 'Install Guide', 0),
  (102, 10, '/docs/install/docker', 'Docker Setup', 0),
  (103, 10, '/blog/release-v2', 'Release v2', 0),
  (104, 10, 'signup-click', 'Signup CTA', 1),
  (200, 20, '/status', 'System Status', 0);

INSERT INTO hit_counts2 (site_id, path_id, hour, total, total_unique) VALUES
  (10, 100, '2026-03-01 10:00:00', 120, 95),
  (10, 100, '2026-03-01 11:00:00', 180, 140),
  (10, 101, '2026-03-01 10:00:00', 90, 75),
  (10, 101, '2026-03-01 11:00:00', 60, 50),
  (10, 102, '2026-03-01 11:00:00', 45, 40),
  (10, 103, '2026-03-01 10:00:00', 210, 190),
  (10, 104, '2026-03-01 11:00:00', 30, 28),
  (20, 200, '2026-03-01 10:00:00', 50, 45);

INSERT INTO ref_counts2 (site_id, path_id, ref, ref_scheme, hour, total, total_unique) VALUES
  (10, 100, 'news.ycombinator.com', 'h', '2026-03-01 10:00:00', 80, 70),
  (10, 100, '', NULL, '2026-03-01 11:00:00', 40, 35),
  (10, 103, 'lobste.rs', 'h', '2026-03-01 10:00:00', 150, 140),
  (10, 101, 'github.com', 'h', '2026-03-01 10:00:00', 55, 50);
""",
            "scenarios": [
                {
                    "suffix": "01-recursive-url-prefixes",
                    "features": ["recursive-cte", "path-hierarchy", "rollup-aggregation"],
                    "description": "Recursive URL prefix decomposition aggregating hits across every ancestor path prefix",
                    "sql": """
WITH RECURSIVE path_ancestors(path_id, site_id, prefix, depth) AS (
  SELECT path_id, site_id, path, 0
  FROM paths2
  WHERE event = 0 AND path LIKE '/%'
  UNION ALL
  SELECT
    pa.path_id,
    pa.site_id,
    SUBSTR(pa.prefix, 1, LENGTH(pa.prefix) - INSTR(SUBSTR(pa.prefix, 2), '/') - 1) AS parent_prefix,
    pa.depth + 1
  FROM path_ancestors pa
  WHERE LENGTH(pa.prefix) > 1
    AND INSTR(SUBSTR(pa.prefix, 2), '/') > 0
    AND pa.depth < 4
),
clean_prefixes AS (
  SELECT path_id, site_id, prefix FROM path_ancestors WHERE prefix != ''
)
SELECT
  cp.site_id,
  cp.prefix,
  COUNT(DISTINCT cp.path_id) AS matched_paths,
  SUM(hc.total) AS rolled_hits,
  SUM(hc.total_unique) AS rolled_uniques
FROM clean_prefixes cp
JOIN hit_counts2 hc ON hc.site_id = cp.site_id AND hc.path_id = cp.path_id
GROUP BY cp.site_id, cp.prefix
ORDER BY cp.site_id ASC, rolled_hits DESC, cp.prefix ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "02-window-hourly-share",
                    "features": ["window-row-number", "window-lag", "window-sum-partition", "coalesce"],
                    "description": "Hourly traffic window delta and site-level share calculation per path",
                    "sql": """
SELECT
  p.path,
  hc.hour,
  hc.total,
  COALESCE(hc.total - LAG(hc.total) OVER (PARTITION BY hc.path_id ORDER BY hc.hour ASC), 0) AS hr_delta,
  SUM(hc.total) OVER (PARTITION BY hc.site_id, hc.hour) AS site_hour_total,
  ROW_NUMBER() OVER (PARTITION BY hc.site_id, hc.hour ORDER BY hc.total DESC, p.path ASC) AS hr_rank
FROM hit_counts2 hc
JOIN paths2 p ON p.path_id = hc.path_id
WHERE hc.site_id = 10
ORDER BY hc.hour ASC, hr_rank ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "03-tx-upsert-hit-merge",
                    "features": ["transaction", "upsert", "trigger-audit", "mutated-state"],
                    "description": "Transactional hit_counts2 upsert and event-path title update with audit trigger",
                    "sql": """
CREATE TRIGGER trg_path_title_audit
AFTER UPDATE OF title ON paths2
WHEN OLD.title != NEW.title
BEGIN
  INSERT INTO path_merge_audit (path_id, note)
  VALUES (NEW.path_id, OLD.title || '->' || NEW.title);
END;

BEGIN;
INSERT INTO hit_counts2 (site_id, path_id, hour, total, total_unique)
VALUES (10, 100, '2026-03-01 11:00:00', 25, 20)
ON CONFLICT(site_id, path_id, hour) DO UPDATE SET
  total = hit_counts2.total + excluded.total,
  total_unique = hit_counts2.total_unique + excluded.total_unique;

UPDATE paths2 SET title = 'Signup Button Click' WHERE path_id = 104;
COMMIT;

SELECT
  p.path,
  p.title,
  SUM(hc.total) AS total_hits,
  SUM(hc.total_unique) AS unique_hits
FROM paths2 p
JOIN hit_counts2 hc ON hc.path_id = p.path_id
WHERE p.site_id = 10
GROUP BY p.path_id, p.path, p.title
ORDER BY total_hits DESC, p.path ASC;
""",
                    "mutated_tables": [
                        ("hit_counts2", "site_id ASC, path_id ASC, hour ASC"),
                        ("paths2", "path_id ASC"),
                        ("path_merge_audit", "id ASC"),
                    ],
                },
                {
                    "suffix": "04-view-referrer-nulls",
                    "features": ["view", "null-3vl", "left-join", "having"],
                    "description": "Referrer attribution view handling NULL ref_scheme and direct traffic vs external referrers",
                    "sql": """
CREATE VIEW v_path_referrers AS
SELECT
  p.path_id,
  p.path,
  COALESCE(NULLIF(rc.ref, ''), '(direct)') AS source_ref,
  COALESCE(rc.ref_scheme, 'none') AS scheme,
  COALESCE(SUM(rc.total), 0) AS ref_hits
FROM paths2 p
LEFT JOIN ref_counts2 rc ON rc.path_id = p.path_id AND rc.site_id = p.site_id
WHERE p.site_id = 10
GROUP BY p.path_id, p.path, source_ref, scheme;

SELECT
  path,
  source_ref,
  scheme,
  ref_hits
FROM v_path_referrers
ORDER BY ref_hits DESC, path ASC, source_ref ASC;
""",
                    "mutated_tables": [],
                },
            ],
        },
        # =====================================================================
        # TRAIN REPO 6: knadh/listmonk (4 tasks)
        # =====================================================================
        {
            "split": "train",
            "repo": "knadh/listmonk",
            "slug": "listmonk",
            "files": ["schema.sql"],
            "tables": ["subscribers", "lists", "subscriber_lists", "templates", "campaigns", "campaign_lists", "links", "link_clicks"],
            "extra_ddl": """
CREATE TABLE unsubscribe_audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  subscriber_id INTEGER NOT NULL,
  list_id INTEGER NOT NULL,
  old_status TEXT NOT NULL,
  new_status TEXT NOT NULL
);
""",
            "seed_sql": """
INSERT INTO subscribers (id, uuid, email, name, attribs, status) VALUES
  (1, 'su-1', 'ada@acme.org', 'Ada', '{"tier":"pro"}', 'enabled'),
  (2, 'su-2', 'bob@acme.org', 'Bob', '{"tier":"free"}', 'enabled'),
  (3, 'su-3', 'cy@acme.org', 'Cy', '{"tier":"pro"}', 'blocklisted'),
  (4, 'su-4', 'dina@acme.org', 'Dina', '{}', 'enabled');

INSERT INTO lists (id, uuid, name, type, optin, status, created_at, updated_at) VALUES
  (10, 'lu-10', 'Engineering Digest', 'public', 'double', 'active', '2026-01-01 00:00:00', '2026-01-01 00:00:00'),
  (20, 'lu-20', 'Security Alerts', 'private', 'single', 'active', '2026-01-02 00:00:00', '2026-01-02 00:00:00'),
  (30, 'lu-30', 'Deprecated Beta', 'public', 'single', 'archived', '2026-01-03 00:00:00', '2026-01-03 00:00:00');

INSERT INTO subscriber_lists (subscriber_id, list_id, status, created_at, updated_at) VALUES
  (1, 10, 'confirmed', '2026-01-05 00:00:00', '2026-01-05 00:00:00'),
  (1, 20, 'confirmed', '2026-01-05 00:00:00', '2026-01-05 00:00:00'),
  (2, 10, 'confirmed', '2026-01-06 00:00:00', '2026-01-06 00:00:00'),
  (2, 30, 'unsubscribed', '2026-01-06 00:00:00', '2026-01-06 00:00:00'),
  (3, 10, 'confirmed', '2026-01-07 00:00:00', '2026-01-07 00:00:00'),
  (4, 10, 'unconfirmed', '2026-01-08 00:00:00', '2026-01-08 00:00:00'),
  (4, 20, 'confirmed', '2026-01-08 00:00:00', '2026-01-08 00:00:00');

INSERT INTO campaigns (id, uuid, name, subject, from_email, body, status, messenger, to_send, sent) VALUES
  (100, 'cu-100', 'Q1 Release', 'Q1 is live', 'news@acme.org', 'Hello', 'finished', 'email', 3, 3),
  (101, 'cu-101', 'CVE Patch', 'Patch now', 'sec@acme.org', 'Urgent', 'running', 'email', 2, 1),
  (102, 'cu-102', 'Q2 Preview', 'Coming soon', 'news@acme.org', 'Draft', 'draft', 'email', 0, 0);

INSERT INTO campaign_lists (id, campaign_id, list_id, list_name) VALUES
  (1, 100, 10, 'Engineering Digest'),
  (2, 101, 20, 'Security Alerts'),
  (3, 102, 10, 'Engineering Digest');

INSERT INTO links (id, uuid, url) VALUES
  (500, 'lk-1', 'https://acme.org/q1'),
  (501, 'lk-2', 'https://acme.org/cve');

INSERT INTO link_clicks (campaign_id, link_id, subscriber_id, created_at) VALUES
  (100, 500, 1, '2026-02-01 10:00:00'),
  (100, 500, 1, '2026-02-01 10:05:00'),
  (100, 500, 2, '2026-02-01 10:10:00'),
  (101, 501, 1, '2026-02-02 08:00:00'),
  (101, 501, NULL, '2026-02-02 08:05:00');
""",
            "scenarios": [
                {
                    "suffix": "01-window-click-funnel",
                    "features": ["window-dense-rank", "window-running-sum", "null-3vl", "multi-join"],
                    "description": "Campaign link-click engagement funnel handling anonymous NULL subscriber_id clicks",
                    "sql": """
WITH click_rollup AS (
  SELECT
    c.id AS campaign_id,
    c.name AS campaign_name,
    COALESCE(s.email, 'anonymous') AS clicker,
    COUNT(*) AS click_cnt
  FROM campaigns c
  LEFT JOIN link_clicks lc ON lc.campaign_id = c.id
  LEFT JOIN subscribers s ON s.id = lc.subscriber_id
  WHERE lc.link_id IS NOT NULL
  GROUP BY c.id, c.name, clicker
)
SELECT
  campaign_name,
  clicker,
  click_cnt,
  DENSE_RANK() OVER (PARTITION BY campaign_id ORDER BY click_cnt DESC, clicker ASC) AS rnk,
  SUM(click_cnt) OVER (
    PARTITION BY campaign_id
    ORDER BY click_cnt DESC, clicker ASC
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS running_clicks
FROM click_rollup
ORDER BY campaign_id ASC, rnk ASC, clicker ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "02-tx-cascade-trigger",
                    "features": ["transaction", "fk-on-delete-cascade", "trigger-audit", "mutated-state"],
                    "description": "Delete archived list (triggering ON DELETE CASCADE on subscriber_lists) and unsubscribe blocklisted users via trigger",
                    "sql": """
CREATE TRIGGER trg_unsub_audit
AFTER UPDATE OF status ON subscriber_lists
WHEN OLD.status != NEW.status
BEGIN
  INSERT INTO unsubscribe_audit (subscriber_id, list_id, old_status, new_status)
  VALUES (NEW.subscriber_id, NEW.list_id, OLD.status, NEW.status);
END;

BEGIN;
UPDATE subscriber_lists
SET status = 'unsubscribed'
WHERE subscriber_id IN (SELECT id FROM subscribers WHERE status = 'blocklisted')
  AND status != 'unsubscribed';

DELETE FROM lists WHERE status = 'archived';
COMMIT;

SELECT
  l.name AS list_name,
  COUNT(CASE WHEN sl.status = 'confirmed' THEN 1 END) AS confirmed_cnt,
  COUNT(CASE WHEN sl.status = 'unsubscribed' THEN 1 END) AS unsub_cnt,
  COUNT(CASE WHEN sl.status = 'unconfirmed' THEN 1 END) AS unconf_cnt
FROM lists l
LEFT JOIN subscriber_lists sl ON sl.list_id = l.id
GROUP BY l.id, l.name
ORDER BY l.id ASC;
""",
                    "mutated_tables": [
                        ("lists", "id ASC"),
                        ("subscriber_lists", "subscriber_id ASC, list_id ASC"),
                        ("unsubscribe_audit", "id ASC"),
                    ],
                },
                {
                    "suffix": "03-recursive-cohort-batches",
                    "features": ["recursive-cte", "batch-slicing", "aggregation"],
                    "description": "Recursive batch planner partitioning confirmed enabled subscribers into send waves of size 2",
                    "sql": """
WITH eligible AS (
  SELECT
    ROW_NUMBER() OVER (ORDER BY s.id ASC) AS seq_no,
    s.id AS sub_id,
    s.email
  FROM subscribers s
  JOIN subscriber_lists sl ON sl.subscriber_id = s.id
  WHERE sl.list_id = 10 AND sl.status = 'confirmed' AND s.status = 'enabled'
),
RECURSIVE_PLACEHOLDER AS (SELECT 1)
SELECT 1;
""",
                    "mutated_tables": [],
                    "override_sql": """
WITH RECURSIVE eligible AS (
  SELECT
    ROW_NUMBER() OVER (ORDER BY s.id ASC) AS seq_no,
    s.id AS sub_id,
    s.email
  FROM subscribers s
  JOIN subscriber_lists sl ON sl.subscriber_id = s.id
  WHERE sl.list_id = 10 AND sl.status = 'confirmed' AND s.status = 'enabled'
),
batches(batch_no, start_seq, end_seq) AS (
  SELECT 1, 1, 2
  UNION ALL
  SELECT batch_no + 1, end_seq + 1, end_seq + 2
  FROM batches
  WHERE end_seq < (SELECT COALESCE(MAX(seq_no), 0) FROM eligible)
)
SELECT
  b.batch_no,
  COUNT(e.sub_id) AS batch_size,
  GROUP_CONCAT(e.email, ',') AS recipients
FROM batches b
LEFT JOIN eligible e ON e.seq_no BETWEEN b.start_seq AND b.end_seq
GROUP BY b.batch_no
ORDER BY b.batch_no ASC;
""",
                },
                {
                    "suffix": "04-view-eligible-reach",
                    "features": ["view", "not-exists", "having", "multi-join"],
                    "description": "Deliverable audience reach view per campaign excluding blocklisted and unconfirmed subscribers",
                    "sql": """
CREATE VIEW v_campaign_deliverable AS
SELECT
  c.id AS campaign_id,
  c.name AS campaign_name,
  c.status AS campaign_status,
  s.id AS subscriber_id,
  s.email
FROM campaigns c
JOIN campaign_lists cl ON cl.campaign_id = c.id
JOIN subscriber_lists sl ON sl.list_id = cl.list_id AND sl.status = 'confirmed'
JOIN subscribers s ON s.id = sl.subscriber_id AND s.status = 'enabled';

SELECT
  campaign_name,
  campaign_status,
  COUNT(DISTINCT subscriber_id) AS deliverable_cnt,
  COUNT(DISTINCT CASE WHEN EXISTS (
    SELECT 1 FROM link_clicks lc
    WHERE lc.campaign_id = v.campaign_id AND lc.subscriber_id = v.subscriber_id
  ) THEN subscriber_id END) AS clicked_deliverable_cnt
FROM v_campaign_deliverable v
GROUP BY campaign_id, campaign_name, campaign_status
ORDER BY campaign_id ASC;
""",
                    "mutated_tables": [],
                },
            ],
        },
        # =====================================================================
        # TRAIN REPO 7: getfider/fider (4 tasks)
        # =====================================================================
        {
            "split": "train",
            "repo": "getfider/fider",
            "slug": "fider",
            "files": [
                "migrations/201701261850_create_tenants.up.sql",
                "migrations/201702251213_create_users.up.sql",
                "migrations/201702072040_create_ideas.up.sql",
                "migrations/201703240710_create_comments.up.sql",
            ],
            "tables": ["tenants", "users", "ideas", "comments"],
            "extra_ddl": """
CREATE TABLE idea_relations (
  parent_idea_id INTEGER NOT NULL REFERENCES ideas(id) ON DELETE CASCADE,
  child_idea_id INTEGER NOT NULL REFERENCES ideas(id) ON DELETE CASCADE,
  PRIMARY KEY (parent_idea_id, child_idea_id)
);

CREATE TABLE comment_audit (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  comment_id INTEGER NOT NULL,
  idea_id INTEGER NOT NULL,
  action TEXT NOT NULL
);
""",
            "seed_sql": """
INSERT INTO tenants (id, name, domain, created_on, modified_on) VALUES
  (1, 'Acme Feedback', 'acme.fider.io', '2026-01-01', '2026-01-01'),
  (2, 'Beta Labs', 'beta.fider.io', '2026-01-02', '2026-01-02');

INSERT INTO users (id, name, email, created_on, modified_on) VALUES
  (10, 'Alice', 'alice@acme.io', '2026-01-01', '2026-01-01'),
  (11, 'Bob', 'bob@acme.io', '2026-01-02', '2026-01-02'),
  (12, 'Carol', 'carol@beta.io', '2026-01-03', '2026-01-03'),
  (13, 'Dan', 'dan@acme.io', '2026-01-04', '2026-01-04');

INSERT INTO ideas (id, title, description, tenant_id, created_on, modified_on) VALUES
  (100, 'Dark Mode', 'Add theme switcher', 1, '2026-01-10', '2026-01-10'),
  (101, 'High Contrast Theme', 'WCAG AAA palette', 1, '2026-01-11', '2026-01-11'),
  (102, 'Custom CSS Tokens', 'Override colors', 1, '2026-01-12', '2026-01-12'),
  (103, 'SSO SAML', 'Enterprise login', 1, '2026-01-13', '2026-01-13'),
  (200, 'Webhook Retries', 'Exponential backoff', 2, '2026-01-14', '2026-01-14');

INSERT INTO idea_relations (parent_idea_id, child_idea_id) VALUES
  (100, 101),
  (101, 102),
  (102, 100);

INSERT INTO comments (id, content, idea_id, user_id, created_on) VALUES
  (1, 'Needed for night shifts', 100, 10, '2026-01-10 09:00'),
  (2, '+1 for OLED black', 100, 11, '2026-01-10 10:00'),
  (3, 'Should pair with high contrast', 101, 10, '2026-01-11 11:00'),
  (4, 'CSS vars make this clean', 102, 13, '2026-01-12 12:00'),
  (5, 'SAML2 metadata URL support', 103, 11, '2026-01-13 13:00'),
  (6, 'Retry up to 5 times', 200, 12, '2026-01-14 14:00'),
  (7, 'Add dead letter queue', 200, 10, '2026-01-14 15:00');
""",
            "scenarios": [
                {
                    "suffix": "01-recursive-idea-tree",
                    "features": ["recursive-cte", "cycle-guard", "left-join", "aggregation"],
                    "description": "Cycle-guarded recursive rollup of linked sub-ideas from root idea 100 with comment counts",
                    "sql": """
WITH RECURSIVE tree(idea_id, depth, visited) AS (
  SELECT id, 0, ',' || id || ',' FROM ideas WHERE id = 100
  UNION ALL
  SELECT r.child_idea_id, t.depth + 1, t.visited || r.child_idea_id || ','
  FROM tree t
  JOIN idea_relations r ON r.parent_idea_id = t.idea_id
  WHERE INSTR(t.visited, ',' || r.child_idea_id || ',') = 0
)
SELECT
  tr.idea_id,
  i.title,
  tr.depth,
  COUNT(c.id) AS comment_cnt,
  COUNT(DISTINCT c.user_id) AS unique_commenters
FROM tree tr
JOIN ideas i ON i.id = tr.idea_id
LEFT JOIN comments c ON c.idea_id = tr.idea_id
GROUP BY tr.idea_id, i.title, tr.depth
ORDER BY tr.depth ASC, tr.idea_id ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "02-window-tenant-engagement",
                    "features": ["window-row-number", "window-running-sum", "window-lead"],
                    "description": "Per-tenant idea comment leaderboard with running totals and LEAD gap to next ranked idea",
                    "sql": """
WITH counts AS (
  SELECT
    t.name AS tenant_name,
    i.id AS idea_id,
    i.title,
    COUNT(c.id) AS c_cnt
  FROM tenants t
  JOIN ideas i ON i.tenant_id = t.id
  LEFT JOIN comments c ON c.idea_id = i.id
  GROUP BY t.name, i.id, i.title
)
SELECT
  tenant_name,
  title,
  c_cnt,
  ROW_NUMBER() OVER (PARTITION BY tenant_name ORDER BY c_cnt DESC, idea_id ASC) AS rank_in_tenant,
  SUM(c_cnt) OVER (
    PARTITION BY tenant_name
    ORDER BY c_cnt DESC, idea_id ASC
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS cum_comments,
  COALESCE(c_cnt - LEAD(c_cnt) OVER (PARTITION BY tenant_name ORDER BY c_cnt DESC, idea_id ASC), 0) AS lead_margin
FROM counts
ORDER BY tenant_name ASC, rank_in_tenant ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "03-tx-merge-cascade",
                    "features": ["transaction", "fk-on-delete-cascade", "trigger-audit", "mutated-state"],
                    "description": "Merge duplicate idea 102 into 101 by re-parenting comments and deleting 102 (cascading relations) with audit trigger",
                    "sql": """
CREATE TRIGGER trg_comment_reparent
AFTER UPDATE OF idea_id ON comments
WHEN OLD.idea_id != NEW.idea_id
BEGIN
  INSERT INTO comment_audit (comment_id, idea_id, action)
  VALUES (NEW.id, NEW.idea_id, 'REPARENTED_FROM_' || OLD.idea_id);
END;

BEGIN;
UPDATE comments SET idea_id = 101 WHERE idea_id = 102;
DELETE FROM ideas WHERE id = 102;
COMMIT;

SELECT
  i.id,
  i.title,
  COUNT(c.id) AS comment_cnt
FROM ideas i
LEFT JOIN comments c ON c.idea_id = i.id
GROUP BY i.id, i.title
ORDER BY i.id ASC;
""",
                    "mutated_tables": [
                        ("ideas", "id ASC"),
                        ("idea_relations", "parent_idea_id ASC, child_idea_id ASC"),
                        ("comments", "id ASC"),
                        ("comment_audit", "audit_id ASC"),
                    ],
                },
                {
                    "suffix": "04-view-cross-tenant-users",
                    "features": ["view", "having", "distinct-count", "case"],
                    "description": "View classifying users who comment across multiple tenants vs single-tenant contributors",
                    "sql": """
CREATE VIEW v_user_tenant_reach AS
SELECT
  u.id AS user_id,
  u.name,
  COUNT(c.id) AS total_comments,
  COUNT(DISTINCT i.tenant_id) AS tenant_span
FROM users u
LEFT JOIN comments c ON c.user_id = u.id
LEFT JOIN ideas i ON i.id = c.idea_id
GROUP BY u.id, u.name;

SELECT
  name,
  total_comments,
  tenant_span,
  CASE
    WHEN tenant_span >= 2 THEN 'CROSS_TENANT'
    WHEN tenant_span = 1 THEN 'SINGLE_TENANT'
    ELSE 'LURKER'
  END AS cohort
FROM v_user_tenant_reach
ORDER BY tenant_span DESC, total_comments DESC, name ASC;
""",
                    "mutated_tables": [],
                },
            ],
        },
        # =====================================================================
        # TRAIN REPO 8: kanboard/kanboard (4 tasks)
        # =====================================================================
        {
            "split": "train",
            "repo": "kanboard/kanboard",
            "slug": "kanboard",
            "files": ["app/Schema/Sql/mysql.sql"],
            "tables": ["users", "projects", "columns", "swimlanes", "links", "tasks", "subtasks", "task_has_links"],
            "extra_ddl": """
CREATE TABLE task_move_log (
  log_id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id INTEGER NOT NULL,
  from_col INTEGER NOT NULL,
  to_col INTEGER NOT NULL
);
""",
            "seed_sql": """
INSERT INTO users (id, username, name, email, role, is_active) VALUES
  (1, 'pm_ana', 'Ana', 'ana@kb.io', 'app-manager', 1),
  (2, 'eng_bo', 'Bo', 'bo@kb.io', 'app-user', 1),
  (3, 'eng_cy', 'Cy', 'cy@kb.io', 'app-user', 1);

INSERT INTO projects (id, name, is_active, owner_id) VALUES
  (10, 'Platform v3', 1, 1),
  (20, 'Mobile Refresh', 1, 1);

INSERT INTO columns (id, title, position, project_id, task_limit) VALUES
  (100, 'Backlog', 1, 10, 0),
  (101, 'In Progress', 2, 10, 2),
  (102, 'Done', 3, 10, 0),
  (200, 'Todo', 1, 20, 0);

INSERT INTO swimlanes (id, name, position, is_active, project_id) VALUES
  (1, 'Default Swimlane', 1, 1, 10),
  (2, 'Mobile Swimlane', 1, 1, 20);

INSERT INTO links (id, label, opposite_id) VALUES
  (1, 'blocks', 2),
  (2, 'is blocked by', 1);

INSERT INTO tasks (id, title, project_id, column_id, owner_id, position, score, is_active, time_spent, time_estimated, swimlane_id, priority) VALUES
  (1001, 'Schema Migration', 10, 102, 2, 1, 5, 1, 4.5, 4.0, 1, 3),
  (1002, 'API Auth Layer', 10, 101, 2, 1, 8, 1, 6.0, 8.0, 1, 3),
  (1003, 'Billing Webhook', 10, 101, 3, 2, 5, 1, 2.5, 5.0, 1, 2),
  (1004, 'UI Checkout', 10, 100, 3, 1, 3, 1, 0.0, 4.0, 1, 1),
  (1005, 'Push Notifications', 20, 200, 2, 1, 3, 1, 1.0, 3.0, 2, 2);

INSERT INTO subtasks (id, title, status, time_estimated, time_spent, task_id, user_id, position) VALUES
  (1, 'Write SQL up/down', 2, 2.0, 2.5, 1001, 2, 1),
  (2, 'Verify staging', 2, 2.0, 2.0, 1001, 2, 2),
  (3, 'JWT parser', 2, 3.0, 3.0, 1002, 2, 1),
  (4, 'Refresh rotation', 1, 5.0, 3.0, 1002, 2, 2),
  (5, 'HMAC verify', 1, 3.0, 2.5, 1003, 3, 1),
  (6, 'Retry queue', 0, 2.0, 0.0, 1003, 3, 2);

INSERT INTO task_has_links (id, link_id, task_id, opposite_task_id) VALUES
  (1, 1, 1001, 1002),
  (2, 1, 1002, 1003),
  (3, 1, 1003, 1004),
  (4, 1, 1004, 1002);
""",
            "scenarios": [
                {
                    "suffix": "01-recursive-blocker-chain",
                    "features": ["recursive-cte", "cycle-guard", "multi-join", "aggregation"],
                    "description": "Cycle-guarded recursive dependency traversal along 'blocks' links from task 1001 with remaining subtask effort",
                    "sql": """
WITH RECURSIVE chain(task_id, depth, visited) AS (
  SELECT id, 0, ',' || id || ',' FROM tasks WHERE id = 1001
  UNION ALL
  SELECT thl.opposite_task_id, c.depth + 1, c.visited || thl.opposite_task_id || ','
  FROM chain c
  JOIN task_has_links thl ON thl.task_id = c.task_id
  JOIN links l ON l.id = thl.link_id AND l.label = 'blocks'
  WHERE INSTR(c.visited, ',' || thl.opposite_task_id || ',') = 0
)
SELECT
  ch.task_id,
  t.title,
  col.title AS column_name,
  ch.depth,
  ROUND(COALESCE(SUM(CASE WHEN st.status < 2 THEN COALESCE(st.time_estimated, 0) - COALESCE(st.time_spent, 0) ELSE 0 END), 0), 2) AS rem_subtask_hrs
FROM chain ch
JOIN tasks t ON t.id = ch.task_id
JOIN columns col ON col.id = t.column_id
LEFT JOIN subtasks st ON st.task_id = t.id
GROUP BY ch.task_id, t.title, col.title, ch.depth
ORDER BY ch.depth ASC, ch.task_id ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "02-window-wip-capacity",
                    "features": ["window-row-number", "window-running-sum", "case", "multi-join"],
                    "description": "Kanban column WIP limit audit with per-column running estimated hours and priority ranking",
                    "sql": """
SELECT
  c.title AS col_title,
  t.id AS task_id,
  t.title AS task_title,
  t.priority,
  ROW_NUMBER() OVER (PARTITION BY t.column_id ORDER BY t.priority DESC, t.id ASC) AS prio_rank,
  ROUND(SUM(t.time_estimated) OVER (
    PARTITION BY t.column_id
    ORDER BY t.priority DESC, t.id ASC
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ), 2) AS cum_est_hrs,
  CASE
    WHEN c.task_limit > 0 AND COUNT(*) OVER (PARTITION BY t.column_id) >= c.task_limit THEN 'AT_OR_OVER_WIP'
    ELSE 'OK'
  END AS wip_status
FROM tasks t
JOIN columns c ON c.id = t.column_id
WHERE t.project_id = 10
ORDER BY c.position ASC, prio_rank ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "03-tx-move-and-cascade",
                    "features": ["transaction", "fk-on-delete-cascade", "trigger-audit", "mutated-state"],
                    "description": "Move task 1002 to Done (firing move trigger) and delete canceled task 1003 (cascading subtasks & links)",
                    "sql": """
CREATE TRIGGER trg_task_col_move
AFTER UPDATE OF column_id ON tasks
WHEN OLD.column_id != NEW.column_id
BEGIN
  INSERT INTO task_move_log (task_id, from_col, to_col)
  VALUES (NEW.id, OLD.column_id, NEW.column_id);
END;

BEGIN;
UPDATE subtasks SET status = 2, time_spent = time_estimated WHERE task_id = 1002 AND status < 2;
UPDATE tasks SET column_id = 102, time_spent = 8.0 WHERE id = 1002;
DELETE FROM tasks WHERE id = 1003;
COMMIT;

SELECT
  c.title AS column_name,
  COUNT(t.id) AS task_cnt,
  COALESCE(SUM(t.score), 0) AS total_points
FROM columns c
LEFT JOIN tasks t ON t.column_id = c.id
WHERE c.project_id = 10
GROUP BY c.id, c.title, c.position
ORDER BY c.position ASC;
""",
                    "mutated_tables": [
                        ("tasks", "id ASC"),
                        ("subtasks", "id ASC"),
                        ("task_has_links", "id ASC"),
                        ("task_move_log", "log_id ASC"),
                    ],
                },
                {
                    "suffix": "04-view-engineer-burn",
                    "features": ["view", "coalesce", "nullif", "multi-join"],
                    "description": "Engineer workload & estimation accuracy view across tasks and subtasks",
                    "sql": """
CREATE VIEW v_engineer_workload AS
SELECT
  u.username,
  COUNT(DISTINCT t.id) AS owned_tasks,
  ROUND(COALESCE(SUM(t.time_estimated), 0), 2) AS total_est,
  ROUND(COALESCE(SUM(t.time_spent), 0), 2) AS total_spent,
  (SELECT COUNT(*) FROM subtasks s WHERE s.user_id = u.id AND s.status = 2) AS done_subtasks
FROM users u
LEFT JOIN tasks t ON t.owner_id = u.id
GROUP BY u.id, u.username;

SELECT
  username,
  owned_tasks,
  total_est,
  total_spent,
  done_subtasks,
  ROUND(COALESCE(total_spent * 100.0 / NULLIF(total_est, 0), 0.0), 1) AS burn_pct
FROM v_engineer_workload
ORDER BY total_spent DESC, username ASC;
""",
                    "mutated_tables": [],
                },
            ],
        },
        # =====================================================================
        # TRAIN REPO 9: umami-software/umami (4 tasks)
        # =====================================================================
        {
            "split": "train",
            "repo": "umami-software/umami",
            "slug": "umami",
            "files": ["prisma/migrations/01_init/migration.sql"],
            "tables": ["user", "team", "team_user", "website", "session", "website_event"],
            "extra_ddl": """
CREATE TABLE site_retention_audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  website_id TEXT NOT NULL,
  action TEXT NOT NULL,
  detail TEXT
);
""",
            "seed_sql": """
INSERT INTO user (user_id, username, password, role, created_at, deleted_at) VALUES
  ('u1', 'founder', 'h1', 'admin', '2026-01-01', NULL),
  ('u2', 'growth', 'h2', 'user', '2026-01-02', NULL),
  ('u3', 'former', 'h3', 'user', '2026-01-03', '2026-02-01');

INSERT INTO team (team_id, name, access_code) VALUES
  ('t1', 'Core Growth', 'GROWTH-1');

INSERT INTO team_user (team_user_id, team_id, user_id, role) VALUES
  ('tu1', 't1', 'u1', 'team-owner'),
  ('tu2', 't1', 'u2', 'team-member');

INSERT INTO website (website_id, name, domain, user_id, created_at, deleted_at) VALUES
  ('w1', 'Docs Portal', 'docs.acme.dev', 'u1', '2026-01-05', NULL),
  ('w2', 'Marketing Site', 'acme.dev', 'u2', '2026-01-06', NULL),
  ('w3', 'Legacy Microsite', 'old.acme.dev', 'u3', '2026-01-07', '2026-02-10');

INSERT INTO session (session_id, website_id, hostname, browser, os, device, country, created_at) VALUES
  ('s1', 'w1', 'docs.acme.dev', 'chrome', 'linux', 'desktop', 'US', '2026-03-01 10:00:00'),
  ('s2', 'w1', 'docs.acme.dev', 'firefox', 'macos', 'desktop', 'DE', '2026-03-01 10:05:00'),
  ('s3', 'w2', 'acme.dev', 'safari', 'ios', 'mobile', 'US', '2026-03-01 10:10:00'),
  ('s4', 'w2', 'acme.dev', 'chrome', 'android', 'mobile', NULL, '2026-03-01 10:12:00');

INSERT INTO website_event (event_id, website_id, session_id, created_at, url_path, referrer_domain, event_type, event_name) VALUES
  ('e1', 'w1', 's1', '2026-03-01 10:00:01', '/', 'google.com', 1, NULL),
  ('e2', 'w1', 's1', '2026-03-01 10:00:45', '/quickstart', NULL, 1, NULL),
  ('e3', 'w1', 's1', '2026-03-01 10:01:30', '/quickstart', NULL, 2, 'copy-cli'),
  ('e4', 'w1', 's2', '2026-03-01 10:05:02', '/api', 'github.com', 1, NULL),
  ('e5', 'w2', 's3', '2026-03-01 10:10:05', '/', 'x.com', 1, NULL),
  ('e6', 'w2', 's3', '2026-03-01 10:10:40', '/pricing', NULL, 1, NULL),
  ('e7', 'w2', 's3', '2026-03-01 10:11:00', '/pricing', NULL, 2, 'start-trial'),
  ('e8', 'w2', 's4', '2026-03-01 10:12:05', '/pricing', 'google.com', 1, NULL);
""",
            "scenarios": [
                {
                    "suffix": "01-window-session-journey",
                    "features": ["window-row-number", "window-lag", "window-lead", "coalesce"],
                    "description": "Per-session clickstream path reconstruction with previous and next page transitions",
                    "sql": """
SELECT
  w.domain,
  e.session_id,
  ROW_NUMBER() OVER (PARTITION BY e.session_id ORDER BY e.created_at ASC, e.event_id ASC) AS step_no,
  e.url_path,
  COALESCE(e.event_name, 'pageview') AS action,
  COALESCE(LAG(e.url_path) OVER (PARTITION BY e.session_id ORDER BY e.created_at ASC, e.event_id ASC), 'ENTRY') AS prev_path,
  COALESCE(LEAD(e.url_path) OVER (PARTITION BY e.session_id ORDER BY e.created_at ASC, e.event_id ASC), 'EXIT') AS next_path
FROM website_event e
JOIN website w ON w.website_id = e.website_id
ORDER BY w.domain ASC, e.session_id ASC, step_no ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "02-recursive-funnel-steps",
                    "features": ["recursive-cte", "funnel-matching", "multi-join"],
                    "description": "Recursive step-by-step conversion funnel (/ -> /pricing -> start-trial) across sessions",
                    "sql": """
WITH ordered_events AS (
  SELECT
    session_id,
    website_id,
    url_path,
    COALESCE(event_name, 'pageview') AS act,
    ROW_NUMBER() OVER (PARTITION BY session_id ORDER BY created_at ASC, event_id ASC) AS seq
  FROM website_event
),
funnel_def(step_id, req_path, req_act) AS (
  VALUES (1, '/', 'pageview'), (2, '/pricing', 'pageview'), (3, '/pricing', 'start-trial')
),
RECURSIVE_F AS (
  SELECT oe.session_id, 1 AS step_id, oe.seq AS last_seq
  FROM ordered_events oe
  JOIN funnel_def fd ON fd.step_id = 1 AND oe.url_path = fd.req_path AND oe.act = fd.req_act
  UNION ALL
  SELECT rf.session_id, fd.step_id, MIN(oe.seq)
  FROM RECURSIVE_F rf
  JOIN funnel_def fd ON fd.step_id = rf.step_id + 1
  JOIN ordered_events oe
    ON oe.session_id = rf.session_id
   AND oe.seq > rf.last_seq
   AND oe.url_path = fd.req_path
   AND oe.act = fd.req_act
  GROUP BY rf.session_id, fd.step_id
)
SELECT
  fd.step_id,
  fd.req_path,
  fd.req_act,
  COUNT(DISTINCT rf.session_id) AS sessions_reached
FROM funnel_def fd
LEFT JOIN RECURSIVE_F rf ON rf.step_id = fd.step_id
GROUP BY fd.step_id, fd.req_path, fd.req_act
ORDER BY fd.step_id ASC;
""",
                    "mutated_tables": [],
                    "override_sql": """
WITH RECURSIVE ordered_events AS (
  SELECT
    session_id,
    url_path,
    COALESCE(event_name, 'pageview') AS act,
    ROW_NUMBER() OVER (PARTITION BY session_id ORDER BY created_at ASC, event_id ASC) AS seq
  FROM website_event
),
funnel_def(step_id, req_path, req_act) AS (
  VALUES (1, '/', 'pageview'), (2, '/pricing', 'pageview'), (3, '/pricing', 'start-trial')
),
funnel_prog(session_id, step_id, last_seq) AS (
  SELECT oe.session_id, 1, oe.seq
  FROM ordered_events oe
  JOIN funnel_def fd ON fd.step_id = 1 AND oe.url_path = fd.req_path AND oe.act = fd.req_act
  UNION ALL
  SELECT fp.session_id, fd.step_id, oe.seq
  FROM funnel_prog fp
  JOIN funnel_def fd ON fd.step_id = fp.step_id + 1
  JOIN ordered_events oe
    ON oe.session_id = fp.session_id
   AND oe.seq > fp.last_seq
   AND oe.url_path = fd.req_path
   AND oe.act = fd.req_act
)
SELECT
  fd.step_id,
  fd.req_path,
  fd.req_act,
  COUNT(DISTINCT fp.session_id) AS sessions_reached
FROM funnel_def fd
LEFT JOIN funnel_prog fp ON fp.step_id = fd.step_id
GROUP BY fd.step_id, fd.req_path, fd.req_act
ORDER BY fd.step_id ASC;
""",
                },
                {
                    "suffix": "03-tx-softdelete-trigger",
                    "features": ["transaction", "trigger-audit", "update-correlated", "mutated-state"],
                    "description": "Reassign deleted owner's website and record audit events via trigger inside a transaction",
                    "sql": """
CREATE TRIGGER trg_website_owner_audit
AFTER UPDATE OF user_id ON website
WHEN OLD.user_id != NEW.user_id
BEGIN
  INSERT INTO site_retention_audit (website_id, action, detail)
  VALUES (NEW.website_id, 'REASSIGNED', OLD.user_id || '->' || NEW.user_id);
END;

BEGIN;
UPDATE website
SET user_id = 'u1', deleted_at = NULL
WHERE user_id IN (SELECT user_id FROM user WHERE deleted_at IS NOT NULL);

DELETE FROM website_event
WHERE session_id IN (SELECT session_id FROM session WHERE country IS NULL);
COMMIT;

SELECT
  w.website_id,
  u.username AS owner,
  COUNT(e.event_id) AS remaining_events
FROM website w
JOIN user u ON u.user_id = w.user_id
LEFT JOIN website_event e ON e.website_id = w.website_id
GROUP BY w.website_id, u.username
ORDER BY w.website_id ASC;
""",
                    "mutated_tables": [
                        ("website", "website_id ASC"),
                        ("website_event", "event_id ASC"),
                        ("site_retention_audit", "id ASC"),
                    ],
                },
                {
                    "suffix": "04-view-device-country-null",
                    "features": ["view", "null-3vl", "window-dense-rank", "aggregation"],
                    "description": "Website traffic rollup handling NULL country/referrer values with device breakdown",
                    "sql": """
CREATE VIEW v_site_traffic AS
SELECT
  w.name AS site_name,
  COALESCE(s.country, 'ZZ') AS country_code,
  s.device,
  COUNT(DISTINCT s.session_id) AS sessions,
  COUNT(e.event_id) AS total_events,
  COUNT(e.event_name) AS custom_events
FROM website w
JOIN session s ON s.website_id = w.website_id
LEFT JOIN website_event e ON e.session_id = s.session_id
WHERE w.deleted_at IS NULL
GROUP BY w.name, country_code, s.device;

SELECT
  site_name,
  country_code,
  device,
  sessions,
  total_events,
  custom_events,
  DENSE_RANK() OVER (ORDER BY total_events DESC, site_name ASC) AS traffic_rank
FROM v_site_traffic
ORDER BY traffic_rank ASC, country_code ASC;
""",
                    "mutated_tables": [],
                },
            ],
        },
        # =====================================================================
        # EVAL REPO 1: actualbudget/actual (3 tasks)
        # =====================================================================
        {
            "split": "eval",
            "repo": "actualbudget/actual",
            "slug": "actual",
            "files": [
                "packages/loot-core/src/server/sql/init.sql",
                "packages/loot-core/migrations/1550601598648_payees.sql",
            ],
            "tables": ["banks", "accounts", "category_groups", "categories", "payees", "transactions"],
            "extra_ddl": """
CREATE TABLE ledger_audit (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  tx_id TEXT NOT NULL,
  old_amount INTEGER,
  new_amount INTEGER,
  action TEXT NOT NULL
);
""",
            "seed_sql": """
INSERT INTO banks (id, bank_id, name, tombstone) VALUES
  ('b1', 'chase', 'Chase Bank', 0),
  ('b2', 'ally', 'Ally Savings', 0);

INSERT INTO accounts (id, account_id, name, balance_current, type, bank, offbudget, closed, tombstone) VALUES
  ('acc-chk', 'chk-1', 'Checking', 250000, 'checking', 'b1', 0, 0, 0),
  ('acc-sav', 'sav-1', 'Emergency Fund', 800000, 'savings', 'b2', 0, 0, 0),
  ('acc-inv', 'inv-1', 'Brokerage', 1500000, 'investment', 'b2', 1, 0, 0);

INSERT INTO category_groups (id, name, is_income, sort_order, tombstone) VALUES
  ('cg-inc', 'Income', 1, 1.0, 0),
  ('cg-ess', 'Essentials', 0, 2.0, 0),
  ('cg-fun', 'Discretionary', 0, 3.0, 0);

INSERT INTO categories (id, name, is_income, cat_group, sort_order, tombstone) VALUES
  ('cat-sal', 'Salary', 1, 'cg-inc', 1.0, 0),
  ('cat-rent', 'Rent', 0, 'cg-ess', 1.0, 0),
  ('cat-groc', 'Groceries', 0, 'cg-ess', 2.0, 0),
  ('cat-dine', 'Dining', 0, 'cg-fun', 1.0, 0);

INSERT INTO payees (id, name, category, tombstone, transfer_acct) VALUES
  ('p-emp', 'Acme Payroll', 'cat-sal', 0, NULL),
  ('p-land', 'Oak Apartments', 'cat-rent', 0, NULL),
  ('p-mkt', 'Fresh Market', 'cat-groc', 0, NULL),
  ('p-cafe', 'Bistro Nine', 'cat-dine', 0, NULL),
  ('p-xfer', 'Transfer Savings', NULL, 0, 'acc-sav');

INSERT INTO transactions (id, isParent, isChild, acct, category, amount, description, date, transferred_id, tombstone) VALUES
  ('tx1', 0, 0, 'acc-chk', 'cat-sal', 500000, 'p-emp', 20260201, NULL, 0),
  ('tx2', 0, 0, 'acc-chk', 'cat-rent', -180000, 'p-land', 20260202, NULL, 0),
  ('tx3', 1, 0, 'acc-chk', NULL, -35000, 'p-mkt', 20260205, NULL, 0),
  ('tx4', 0, 1, 'acc-chk', 'cat-groc', -25000, 'p-mkt', 20260205, 'tx3', 0),
  ('tx5', 0, 1, 'acc-chk', 'cat-dine', -10000, 'p-cafe', 20260205, 'tx3', 0),
  ('tx6', 0, 0, 'acc-chk', NULL, -100000, 'p-xfer', 20260210, 'tx7', 0),
  ('tx7', 0, 0, 'acc-sav', NULL, 100000, 'p-xfer', 20260210, 'tx6', 0),
  ('tx8', 0, 0, 'acc-chk', 'cat-groc', -12000, 'p-mkt', 20260212, NULL, 1);
""",
            "scenarios": [
                {
                    "suffix": "01-window-running-balance",
                    "features": ["window-running-sum", "window-row-number", "window-lag", "null-3vl"],
                    "description": "Non-tombstoned leaf transaction running cashflow balance per account excluding parent split headers",
                    "sql": """
WITH leaf_tx AS (
  SELECT
    t.id,
    a.name AS account_name,
    t.date,
    COALESCE(c.name, 'Transfer/Uncategorized') AS category_name,
    t.amount
  FROM transactions t
  JOIN accounts a ON a.id = t.acct
  LEFT JOIN categories c ON c.id = t.category
  WHERE t.tombstone = 0 AND t.isParent = 0
)
SELECT
  account_name,
  id AS tx_id,
  date,
  category_name,
  amount,
  ROW_NUMBER() OVER (PARTITION BY account_name ORDER BY date ASC, id ASC) AS seq,
  SUM(amount) OVER (
    PARTITION BY account_name
    ORDER BY date ASC, id ASC
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS running_cents,
  COALESCE(amount - LAG(amount) OVER (PARTITION BY account_name ORDER BY date ASC, id ASC), 0) AS delta_from_prev
FROM leaf_tx
ORDER BY account_name ASC, seq ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "02-recursive-split-and-transfer",
                    "features": ["recursive-cte", "cycle-guard", "split-transactions", "aggregation"],
                    "description": "Cycle-guarded recursive link trace across split parents/children and paired transfer legs",
                    "sql": """
WITH RECURSIVE tx_graph(root_id, tx_id, depth, visited) AS (
  SELECT id, id, 0, ',' || id || ','
  FROM transactions
  WHERE id IN ('tx3', 'tx6')
  UNION ALL
  SELECT g.root_id, t2.id, g.depth + 1, g.visited || t2.id || ','
  FROM tx_graph g
  JOIN transactions t2 ON t2.transferred_id = g.tx_id
  WHERE t2.tombstone = 0
    AND g.depth < 4
    AND INSTR(g.visited, ',' || t2.id || ',') = 0
)
SELECT
  g.root_id,
  g.tx_id,
  g.depth,
  a.name AS account_name,
  t.amount,
  t.isParent,
  t.isChild
FROM tx_graph g
JOIN transactions t ON t.id = g.tx_id
JOIN accounts a ON a.id = t.acct
ORDER BY g.root_id ASC, g.depth ASC, g.tx_id ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "03-tx-reconcile-trigger",
                    "features": ["transaction", "savepoint-rollback", "trigger-audit", "mutated-state"],
                    "description": "Reconciliation transaction adjusting a transaction amount, testing savepoint rollback, and updating account balance with trigger audit",
                    "sql": """
CREATE TRIGGER trg_tx_amount_audit
AFTER UPDATE OF amount ON transactions
WHEN OLD.amount != NEW.amount
BEGIN
  INSERT INTO ledger_audit (tx_id, old_amount, new_amount, action)
  VALUES (NEW.id, OLD.amount, NEW.amount, 'AMOUNT_ADJUSTED');
END;

BEGIN;
UPDATE transactions SET amount = -185000 WHERE id = 'tx2';
SAVEPOINT sp_bad_edit;
UPDATE transactions SET amount = -999999 WHERE id = 'tx4';
ROLLBACK TO sp_bad_edit;
RELEASE sp_bad_edit;
UPDATE accounts
SET balance_current = balance_current - 5000
WHERE id = 'acc-chk';
COMMIT;

SELECT
  cg.name AS group_name,
  COALESCE(SUM(t.amount), 0) AS net_cents
FROM category_groups cg
LEFT JOIN categories c ON c.cat_group = cg.id
LEFT JOIN transactions t ON t.category = c.id AND t.tombstone = 0 AND t.isParent = 0
GROUP BY cg.id, cg.name, cg.sort_order
ORDER BY cg.sort_order ASC;
""",
                    "mutated_tables": [
                        ("transactions", "id ASC"),
                        ("accounts", "id ASC"),
                        ("ledger_audit", "audit_id ASC"),
                    ],
                },
            ],
        },
        # =====================================================================
        # EVAL REPO 2: go-shiori/shiori (3 tasks)
        # =====================================================================
        {
            "split": "eval",
            "repo": "go-shiori/shiori",
            "slug": "shiori",
            "files": [
                "internal/database/migrations/sqlite/0000_system.up.sql",
                "internal/database/migrations/sqlite/0001_initial.up.sql",
            ],
            "tables": ["account", "bookmark", "tag", "bookmark_tag"],
            "extra_ddl": """
CREATE TABLE tag_hierarchy (
  parent_tag_id INTEGER NOT NULL REFERENCES tag(id) ON DELETE CASCADE,
  child_tag_id INTEGER NOT NULL REFERENCES tag(id) ON DELETE CASCADE,
  PRIMARY KEY (parent_tag_id, child_tag_id)
);

CREATE TABLE bookmark_audit (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  bookmark_id INTEGER NOT NULL,
  action TEXT NOT NULL
);
""",
            "seed_sql": """
INSERT INTO account (id, username, password, owner, config) VALUES
  (1, 'admin', 'pw1', 1, '{"theme":"dark"}'),
  (2, 'reader', 'pw2', 0, '{}');

INSERT INTO bookmark (id, url, title, excerpt, author, public, modified, has_content) VALUES
  (10, 'https://sqlite.org/lang_with.html', 'SQLite WITH Clause', 'Recursive CTE reference', 'SQLite Team', 1, '2026-02-01 10:00:00', 1),
  (11, 'https://jqlang.org/manual/', 'jq Manual', 'JSON query language', 'jq Authors', 1, '2026-02-02 10:00:00', 1),
  (12, 'https://dafny.org/latest/', 'Dafny Reference', '', 'Dafny Team', 1, '2026-02-03 10:00:00', 0),
  (13, 'https://lean-lang.org/', 'Lean 4 Docs', 'Theorem prover', '', 0, '2026-02-04 10:00:00', 1),
  (14, 'https://internal.corp/runbook', 'Internal Runbook', 'Ops secrets', 'SRE', 0, '2026-02-05 10:00:00', 0);

INSERT INTO tag (id, name) VALUES
  (1, 'engineering'),
  (2, 'databases'),
  (3, 'sqlite'),
  (4, 'formal-methods'),
  (5, 'cli-tools');

INSERT INTO tag_hierarchy (parent_tag_id, child_tag_id) VALUES
  (1, 2),
  (2, 3),
  (1, 4),
  (1, 5),
  (3, 1);

INSERT INTO bookmark_tag (bookmark_id, tag_id) VALUES
  (10, 2),
  (10, 3),
  (11, 5),
  (12, 4),
  (13, 4),
  (14, 2);
""",
            "scenarios": [
                {
                    "suffix": "01-recursive-tag-taxonomy",
                    "features": ["recursive-cte", "cycle-guard", "distinct-count", "multi-join"],
                    "description": "Cycle-guarded recursive tag taxonomy traversal from root tag 'engineering' counting distinct public vs private bookmarks per subtree",
                    "sql": """
WITH RECURSIVE tax(tag_id, depth, visited) AS (
  SELECT id, 0, ',' || id || ',' FROM tag WHERE name = 'engineering'
  UNION ALL
  SELECT th.child_tag_id, tx.depth + 1, tx.visited || th.child_tag_id || ','
  FROM tax tx
  JOIN tag_hierarchy th ON th.parent_tag_id = tx.tag_id
  WHERE INSTR(tx.visited, ',' || th.child_tag_id || ',') = 0
)
SELECT
  tx.depth,
  t.name AS tag_name,
  COUNT(DISTINCT CASE WHEN b.public = 1 THEN b.id END) AS public_cnt,
  COUNT(DISTINCT CASE WHEN b.public = 0 THEN b.id END) AS private_cnt
FROM tax tx
JOIN tag t ON t.id = tx.tag_id
LEFT JOIN bookmark_tag bt ON bt.tag_id = t.id
LEFT JOIN bookmark b ON b.id = bt.bookmark_id
GROUP BY tx.depth, t.id, t.name
ORDER BY tx.depth ASC, t.name ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "02-tx-cascade-delete-bookmark",
                    "features": ["transaction", "fk-on-delete-cascade", "trigger-audit", "mutated-state"],
                    "description": "Purge private bookmarks lacking cached content (cascading bookmark_tag) and audit via AFTER DELETE trigger",
                    "sql": """
CREATE TRIGGER trg_bookmark_delete_audit
AFTER DELETE ON bookmark
BEGIN
  INSERT INTO bookmark_audit (bookmark_id, action)
  VALUES (OLD.id, 'PURGED:' || OLD.title);
END;

BEGIN;
DELETE FROM bookmark_tag WHERE bookmark_id IN (SELECT id FROM bookmark WHERE public = 0 AND has_content = 0);
DELETE FROM bookmark WHERE public = 0 AND has_content = 0;
UPDATE bookmark SET has_content = 1, excerpt = 'Verified spec' WHERE id = 12;
COMMIT;

SELECT
  t.name AS tag_name,
  COUNT(bt.bookmark_id) AS bookmark_cnt,
  COALESCE(SUM(b.has_content), 0) AS cached_cnt
FROM tag t
LEFT JOIN bookmark_tag bt ON bt.tag_id = t.id
LEFT JOIN bookmark b ON b.id = bt.bookmark_id
GROUP BY t.id, t.name
ORDER BY bookmark_cnt DESC, t.name ASC;
""",
                    "mutated_tables": [
                        ("bookmark", "id ASC"),
                        ("bookmark_tag", "bookmark_id ASC, tag_id ASC"),
                        ("bookmark_audit", "audit_id ASC"),
                    ],
                },
                {
                    "suffix": "03-window-tag-density",
                    "features": ["window-dense-rank", "window-running-sum", "nullif", "view"],
                    "description": "Bookmark tag density view with empty-string NULLIF handling and running cached-content counts",
                    "sql": """
CREATE VIEW v_bookmark_enriched AS
SELECT
  b.id,
  b.title,
  COALESCE(NULLIF(b.author, ''), 'Unknown') AS author_norm,
  b.public,
  b.has_content,
  COUNT(bt.tag_id) AS tag_cnt
FROM bookmark b
LEFT JOIN bookmark_tag bt ON bt.bookmark_id = b.id
GROUP BY b.id, b.title, b.author, b.public, b.has_content;

SELECT
  id,
  title,
  author_norm,
  tag_cnt,
  DENSE_RANK() OVER (PARTITION BY public ORDER BY tag_cnt DESC, id ASC) AS density_rank,
  SUM(has_content) OVER (
    PARTITION BY public
    ORDER BY id ASC
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS running_cached
FROM v_bookmark_enriched
ORDER BY public DESC, id ASC;
""",
                    "mutated_tables": [],
                },
            ],
        },
        # =====================================================================
        # EVAL REPO 3: karakeep-app/karakeep (3 tasks)
        # =====================================================================
        {
            "split": "eval",
            "repo": "karakeep-app/karakeep",
            "slug": "karakeep",
            "files": [
                "packages/db/drizzle/0000_luxuriant_johnny_blaze.sql",
                "packages/db/drizzle/0002_worried_beyonder.sql",
            ],
            "tables": ["user", "bookmarks", "bookmarkTags", "tagsOnBookmarks", "bookmarkLists", "bookmarksInLists"],
            "extra_ddl": """
CREATE TABLE list_membership_audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  bookmark_id TEXT NOT NULL,
  list_id TEXT NOT NULL,
  event TEXT NOT NULL
);
""",
            "seed_sql": """
INSERT INTO user (id, name, email) VALUES
  ('u1', 'Maya', 'maya@kk.app'),
  ('u2', 'Noah', 'noah@kk.app');

INSERT INTO bookmarks (id, createdAt, archived, favourited, userId) VALUES
  ('bm1', 1700001000, 0, 1, 'u1'),
  ('bm2', 1700002000, 0, 0, 'u1'),
  ('bm3', 1700003000, 1, 1, 'u1'),
  ('bm4', 1700004000, 0, 1, 'u2'),
  ('bm5', 1700005000, 1, 0, 'u2');

INSERT INTO bookmarkTags (id, name, createdAt, userId) VALUES
  ('t1', 'rust', 1700000100, 'u1'),
  ('t2', 'sql', 1700000200, 'u1'),
  ('t3', 'ai', 1700000300, 'u2');

INSERT INTO tagsOnBookmarks (bookmarkId, tagId, attachedAt, attachedBy) VALUES
  ('bm1', 't1', 1700001100, 'human'),
  ('bm1', 't2', 1700001200, 'ai'),
  ('bm2', 't2', 1700002100, 'human'),
  ('bm3', 't1', 1700003100, 'ai'),
  ('bm4', 't3', 1700004100, 'ai');

INSERT INTO bookmarkLists (id, name, icon, createdAt, userId) VALUES
  ('l1', 'Reading Queue', 'book', 1700000500, 'u1'),
  ('l2', 'Archived Gems', 'star', 1700000600, 'u1'),
  ('l3', 'Research', 'flask', 1700000700, 'u2');

INSERT INTO bookmarksInLists (bookmarkId, listId, addedAt) VALUES
  ('bm1', 'l1', 1700001500),
  ('bm2', 'l1', 1700002500),
  ('bm3', 'l2', 1700003500),
  ('bm4', 'l3', 1700004500),
  ('bm5', 'l3', NULL);
""",
            "scenarios": [
                {
                    "suffix": "01-tx-cascade-user-delete",
                    "features": ["transaction", "fk-on-delete-cascade", "trigger-audit", "mutated-state"],
                    "description": "Delete archived bookmark bm3 and list l3 (firing real Drizzle ON DELETE CASCADE FKs and DELETE trigger)",
                    "sql": """
CREATE TRIGGER trg_list_item_removed
AFTER DELETE ON bookmarksInLists
BEGIN
  INSERT INTO list_membership_audit (bookmark_id, list_id, event)
  VALUES (OLD.bookmarkId, OLD.listId, 'REMOVED_FROM_LIST');
END;

BEGIN;
DELETE FROM bookmarks WHERE id = 'bm3';
DELETE FROM bookmarkLists WHERE id = 'l3';
COMMIT;

SELECT
  u.name AS owner,
  COUNT(DISTINCT b.id) AS live_bookmarks,
  COUNT(DISTINCT tob.tagId) AS distinct_tags,
  COUNT(DISTINCT bil.listId) AS active_lists
FROM user u
LEFT JOIN bookmarks b ON b.userId = u.id
LEFT JOIN tagsOnBookmarks tob ON tob.bookmarkId = b.id
LEFT JOIN bookmarksInLists bil ON bil.bookmarkId = b.id
GROUP BY u.id, u.name
ORDER BY u.id ASC;
""",
                    "mutated_tables": [
                        ("bookmarks", "id ASC"),
                        ("tagsOnBookmarks", "bookmarkId ASC, tagId ASC"),
                        ("bookmarkLists", "id ASC"),
                        ("bookmarksInLists", "bookmarkId ASC, listId ASC"),
                        ("list_membership_audit", "id ASC"),
                    ],
                },
                {
                    "suffix": "02-window-ai-vs-human-tags",
                    "features": ["window-row-number", "window-running-sum", "window-lag", "case"],
                    "description": "Chronological bookmark tagging window comparing AI vs human tag attachment rates per user",
                    "sql": """
WITH bm_tags AS (
  SELECT
    b.userId,
    b.id AS bookmark_id,
    b.createdAt,
    b.favourited,
    COUNT(CASE WHEN tob.attachedBy = 'ai' THEN 1 END) AS ai_tags,
    COUNT(CASE WHEN tob.attachedBy = 'human' THEN 1 END) AS human_tags
  FROM bookmarks b
  LEFT JOIN tagsOnBookmarks tob ON tob.bookmarkId = b.id
  GROUP BY b.userId, b.id, b.createdAt, b.favourited
)
SELECT
  userId,
  bookmark_id,
  ai_tags,
  human_tags,
  ROW_NUMBER() OVER (PARTITION BY userId ORDER BY createdAt ASC, bookmark_id ASC) AS bm_seq,
  SUM(ai_tags + human_tags) OVER (
    PARTITION BY userId
    ORDER BY createdAt ASC, bookmark_id ASC
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS cum_tags,
  COALESCE(createdAt - LAG(createdAt) OVER (PARTITION BY userId ORDER BY createdAt ASC, bookmark_id ASC), 0) AS gap_sec
FROM bm_tags
ORDER BY userId ASC, bm_seq ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "03-view-null-addedat-not-exists",
                    "features": ["view", "null-3vl", "not-exists", "case"],
                    "description": "Audit untagged or un-timestamped list memberships using NOT EXISTS and NULL-safe COALESCE",
                    "sql": """
CREATE VIEW v_bookmark_coverage AS
SELECT
  b.id AS bookmark_id,
  u.name AS owner,
  b.archived,
  b.favourited,
  (SELECT COUNT(*) FROM tagsOnBookmarks t WHERE t.bookmarkId = b.id) AS tag_cnt,
  (SELECT COUNT(*) FROM bookmarksInLists l WHERE l.bookmarkId = b.id AND l.addedAt IS NOT NULL) AS dated_list_cnt
FROM bookmarks b
JOIN user u ON u.id = b.userId;

SELECT
  bookmark_id,
  owner,
  tag_cnt,
  dated_list_cnt,
  CASE
    WHEN tag_cnt = 0 AND dated_list_cnt = 0 THEN 'ORPHAN'
    WHEN favourited = 1 AND archived = 1 THEN 'FAV_ARCHIVED'
    ELSE 'INDEXED'
  END AS state
FROM v_bookmark_coverage
ORDER BY bookmark_id ASC;
""",
                    "mutated_tables": [],
                },
            ],
        },
        # =====================================================================
        # EVAL REPO 4: LemmyNet/lemmy (3 tasks)
        # =====================================================================
        {
            "split": "eval",
            "repo": "LemmyNet/lemmy",
            "slug": "lemmy",
            "files": [
                "migrations/2019-02-26-002946_create_user/up.sql",
                "migrations/2019-02-27-170003_create_community/up.sql",
                "migrations/2019-03-03-163336_create_post/up.sql",
                "migrations/2019-03-05-233828_create_comment/up.sql",
            ],
            "tables": ["user_", "category", "community", "post", "comment", "comment_like"],
            "extra_ddl": """
CREATE TABLE mod_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  comment_id INTEGER NOT NULL,
  action TEXT NOT NULL
);
""",
            "seed_sql": """
INSERT INTO user_ (id, name, fedi_name, password_encrypted, admin, banned) VALUES
  (1, 'alice', '@alice@lemmy.test', 'enc1', 1, 0),
  (2, 'bob', '@bob@lemmy.test', 'enc2', 0, 0),
  (3, 'carol', '@carol@lemmy.test', 'enc3', 0, 0),
  (4, 'troll', '@troll@lemmy.test', 'enc4', 0, 1);

INSERT INTO category (id, name) VALUES
  (1, 'Technology'),
  (2, 'Science');

INSERT INTO community (id, name, title, category_id, creator_id, removed) VALUES
  (10, 'rust', 'Rust Programming', 1, 1, 0),
  (20, 'sqlite', 'SQLite Internals', 1, 2, 0);

INSERT INTO post (id, name, body, creator_id, community_id, removed, locked) VALUES
  (100, 'Zero-copy parsers', 'Benchmarks inside', 1, 10, 0, 0),
  (101, 'WAL mode tuning', 'Checkpoint notes', 2, 20, 0, 0);

INSERT INTO comment (id, creator_id, post_id, parent_id, content, removed, read, published, updated) VALUES
  (1000, 2, 100, NULL, 'Great benchmark!', 0, 1, '2026-02-01 10:00:00', NULL),
  (1001, 3, 100, 1000, 'Did you test SIMD?', 0, 1, '2026-02-01 10:05:00', NULL),
  (1002, 1, 100, 1001, 'Yes, AVX2 doubled throughput', 0, 0, '2026-02-01 10:10:00', NULL),
  (1003, 4, 100, 1000, 'Flamebait reply', 0, 0, '2026-02-01 10:15:00', NULL),
  (1004, 3, 101, NULL, 'Synchronous=NORMAL helps', 0, 1, '2026-02-02 10:00:00', NULL),
  (1005, 1, 101, 1004, 'Agreed on SSDs', 0, 1, '2026-02-02 10:10:00', NULL);

INSERT INTO comment_like (id, user_id, comment_id, post_id, score, published) VALUES
  (1, 1, 1000, 100, 1, '2026-02-01 10:01:00'),
  (2, 3, 1000, 100, 1, '2026-02-01 10:02:00'),
  (3, 1, 1001, 100, 1, '2026-02-01 10:06:00'),
  (4, 2, 1002, 100, 1, '2026-02-01 10:11:00'),
  (5, 3, 1002, 100, 1, '2026-02-01 10:12:00'),
  (6, 2, 1003, 100, -1, '2026-02-01 10:16:00'),
  (7, 1, 1004, 101, 1, '2026-02-02 10:05:00');
""",
            "scenarios": [
                {
                    "suffix": "01-recursive-comment-thread",
                    "features": ["recursive-cte", "tree-thread", "aggregation", "multi-join"],
                    "description": "Recursive threaded comment tree reconstruction with nesting depth, thread path, and net vote score",
                    "sql": """
WITH RECURSIVE thread(comment_id, post_id, depth, path) AS (
  SELECT id, post_id, 0, CAST(id AS TEXT)
  FROM comment
  WHERE parent_id IS NULL
  UNION ALL
  SELECT c.id, c.post_id, t.depth + 1, t.path || '/' || c.id
  FROM thread t
  JOIN comment c ON c.parent_id = t.comment_id
  WHERE t.depth < 8
)
SELECT
  t.post_id,
  t.comment_id,
  u.name AS author,
  t.depth,
  t.path,
  COALESCE(SUM(cl.score), 0) AS net_score
FROM thread t
JOIN comment c ON c.id = t.comment_id
JOIN user_ u ON u.id = c.creator_id
LEFT JOIN comment_like cl ON cl.comment_id = c.id
GROUP BY t.post_id, t.comment_id, u.name, t.depth, t.path
ORDER BY t.post_id ASC, t.path ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "02-tx-mod-remove-cascade",
                    "features": ["transaction", "trigger-audit", "fk-on-delete-cascade", "mutated-state"],
                    "description": "Soft-remove comments from banned users (firing mod_log trigger) and purge their votes atomically",
                    "sql": """
CREATE TRIGGER trg_comment_removed_log
AFTER UPDATE OF removed ON comment
WHEN OLD.removed = 0 AND NEW.removed = 1
BEGIN
  INSERT INTO mod_log (comment_id, action)
  VALUES (NEW.id, 'REMOVED_BY_MOD');
END;

BEGIN;
UPDATE comment
SET removed = 1
WHERE creator_id IN (SELECT id FROM user_ WHERE banned = 1);

DELETE FROM comment_like
WHERE comment_id IN (SELECT id FROM comment WHERE removed = 1);
COMMIT;

SELECT
  com.name AS community_name,
  COUNT(DISTINCT CASE WHEN c.removed = 0 THEN c.id END) AS live_comments,
  COALESCE(SUM(cl.score), 0) AS net_community_score
FROM community com
JOIN post p ON p.community_id = com.id
LEFT JOIN comment c ON c.post_id = p.id
LEFT JOIN comment_like cl ON cl.comment_id = c.id
GROUP BY com.id, com.name
ORDER BY net_community_score DESC, com.name ASC;
""",
                    "mutated_tables": [
                        ("comment", "id ASC"),
                        ("comment_like", "id ASC"),
                        ("mod_log", "id ASC"),
                    ],
                },
                {
                    "suffix": "03-window-author-karma",
                    "features": ["window-dense-rank", "window-running-sum", "left-join", "coalesce"],
                    "description": "Author comment karma leaderboard with running cumulative karma across non-banned users",
                    "sql": """
WITH author_karma AS (
  SELECT
    u.id AS user_id,
    u.name,
    COUNT(DISTINCT c.id) AS comment_cnt,
    COALESCE(SUM(cl.score), 0) AS total_karma
  FROM user_ u
  LEFT JOIN comment c ON c.creator_id = u.id AND c.removed = 0
  LEFT JOIN comment_like cl ON cl.comment_id = c.id
  WHERE u.banned = 0
  GROUP BY u.id, u.name
)
SELECT
  name,
  comment_cnt,
  total_karma,
  DENSE_RANK() OVER (ORDER BY total_karma DESC, name ASC) AS karma_rank,
  SUM(total_karma) OVER (
    ORDER BY total_karma DESC, name ASC
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS running_karma
FROM author_karma
ORDER BY karma_rank ASC, name ASC;
""",
                    "mutated_tables": [],
                },
            ],
        },
        # =====================================================================
        # EVAL REPO 5: iv-org/invidious (2 tasks)
        # =====================================================================
        {
            "split": "eval",
            "repo": "iv-org/invidious",
            "slug": "invidious",
            "files": [
                "config/sql/channels.sql",
                "config/sql/channel_videos.sql",
                "config/sql/playlists.sql",
                "config/sql/playlist_videos.sql",
                "config/sql/users.sql",
            ],
            "tables": ["channels", "channel_videos", "playlists", "playlist_videos", "users"],
            "extra_ddl": """
CREATE TABLE playlist_audit (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  plid TEXT NOT NULL,
  video_id TEXT NOT NULL,
  event TEXT NOT NULL
);
""",
            "seed_sql": """
INSERT INTO channels (id, author, updated, deleted, subscribed) VALUES
  ('UC1', 'SystemsLab', '2026-03-01', 0, '2026-01-01'),
  ('UC2', 'ProofCraft', '2026-03-01', 0, '2026-01-05'),
  ('UC3', 'OldArchive', '2026-01-01', 1, NULL);

INSERT INTO channel_videos (id, title, published, updated, ucid, author, length_seconds, live_now, views) VALUES
  ('v1', 'B-Tree Pages', '2026-02-01', '2026-02-02', 'UC1', 'SystemsLab', 900, 0, 12000),
  ('v2', 'WAL Internals', '2026-02-10', '2026-02-11', 'UC1', 'SystemsLab', 1200, 0, 18500),
  ('v3', 'Query Planner', '2026-02-20', '2026-02-21', 'UC1', 'SystemsLab', 1500, 0, 15000),
  ('v4', 'Dafny Loops', '2026-02-05', '2026-02-06', 'UC2', 'ProofCraft', 1100, 0, 9500),
  ('v5', 'Lean Tactics', '2026-02-15', '2026-02-16', 'UC2', 'ProofCraft', 1350, 0, 14200),
  ('v6', 'Deprecated Talk', '2025-12-01', '2025-12-02', 'UC3', 'OldArchive', 600, 0, 400);

INSERT INTO playlists (title, id, author, description, video_count, created, updated, privacy) VALUES
  ('DB Engineering', 'PL1', 'alice', 'Core DB talks', 3, '2026-02-01', '2026-02-21', 'Public'),
  ('Formal Verification', 'PL2', 'alice', 'Proofs', 2, '2026-02-06', '2026-02-16', 'Unlisted');

INSERT INTO playlist_videos (title, id, author, ucid, length_seconds, published, plid, "index", live_now) VALUES
  ('B-Tree Pages', 'v1', 'SystemsLab', 'UC1', 900, '2026-02-01', 'PL1', 1, 0),
  ('WAL Internals', 'v2', 'SystemsLab', 'UC1', 1200, '2026-02-10', 'PL1', 2, 0),
  ('Deprecated Talk', 'v6', 'OldArchive', 'UC3', 600, '2025-12-01', 'PL1', 3, 0),
  ('Dafny Loops', 'v4', 'ProofCraft', 'UC2', 1100, '2026-02-05', 'PL2', 1, 0),
  ('Lean Tactics', 'v5', 'ProofCraft', 'UC2', 1350, '2026-02-15', 'PL2', 2, 0);

INSERT INTO users (updated, email, password, token, feed_needs_update) VALUES
  ('2026-03-01', 'alice@inv.io', 'pw1', 't1', 0);
""",
            "scenarios": [
                {
                    "suffix": "01-window-channel-growth",
                    "features": ["window-row-number", "window-lag", "window-running-sum", "multi-join"],
                    "description": "Active-channel video view momentum using LAG deltas and running watch-time totals",
                    "sql": """
SELECT
  c.author,
  cv.id AS video_id,
  cv.title,
  cv.views,
  ROW_NUMBER() OVER (PARTITION BY cv.ucid ORDER BY cv.published ASC, cv.id ASC) AS ep_no,
  COALESCE(cv.views - LAG(cv.views) OVER (PARTITION BY cv.ucid ORDER BY cv.published ASC, cv.id ASC), 0) AS view_delta,
  SUM(cv.length_seconds) OVER (
    PARTITION BY cv.ucid
    ORDER BY cv.published ASC, cv.id ASC
    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
  ) AS cum_seconds
FROM channel_videos cv
JOIN channels c ON c.id = cv.ucid
WHERE c.deleted = 0
ORDER BY c.author ASC, ep_no ASC;
""",
                    "mutated_tables": [],
                },
                {
                    "suffix": "02-tx-playlist-prune-trigger",
                    "features": ["transaction", "trigger-audit", "correlated-update", "mutated-state"],
                    "description": "Prune videos belonging to deleted channels from playlists, log removals via trigger, and synchronize playlists.video_count",
                    "sql": """
CREATE TRIGGER trg_pl_video_prune
AFTER DELETE ON playlist_videos
BEGIN
  INSERT INTO playlist_audit (plid, video_id, event)
  VALUES (OLD.plid, OLD.id, 'PRUNED_DELETED_CHANNEL');
END;

BEGIN;
DELETE FROM playlist_videos
WHERE ucid IN (SELECT id FROM channels WHERE deleted = 1);

UPDATE playlists
SET video_count = (
  SELECT COUNT(*) FROM playlist_videos pv WHERE pv.plid = playlists.id
);
COMMIT;

SELECT
  p.id AS plid,
  p.title,
  p.video_count,
  COALESCE(SUM(pv.length_seconds), 0) AS total_seconds
FROM playlists p
LEFT JOIN playlist_videos pv ON pv.plid = p.id
GROUP BY p.id, p.title, p.video_count
ORDER BY p.id ASC;
""",
                    "mutated_tables": [
                        ("playlist_videos", "plid ASC, \"index\" ASC"),
                        ("playlists", "id ASC"),
                        ("playlist_audit", "audit_id ASC"),
                    ],
                },
            ],
        },
    ]
