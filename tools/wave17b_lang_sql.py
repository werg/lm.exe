#!/usr/bin/env python3
"""Wave 17B + RealPolyglotBench v2 Part 2 — Real-OSS SQLite Schema & Query Builder.

Harvests REAL open-source SQLite schemas, migrations, views, indexes, and DDL directly from
real GitHub OSS repositories (shallow-cloned into `/tmp/wave17b-oss/` and deleted immediately),
and executes realistic CTE, window-function, trigger, UPSERT, and multi-statement transactional
workloads verified natively with SQLite3 via `training/tinker_sql/execution.py`!

Train (20 tasks, 10 divergent pairs, 5 disjoint GitHub OSS repos):
  1. usememos/memos             (store/migration/sqlite/LATEST.sql)
  2. atuinsh/atuin              (crates/atuin-client/migrations/*.sql)
  3. actualbudget/actual        (packages/loot-core/src/server/sql/init.sql + migrations/*.sql)
  4. lerocha/chinook-database   (ChinookDatabase/DataSources/Chinook_Sqlite.sql DDL subset)
  5. jpwhite3/northwind-SQLite3 (src/create.sql DDL subset)

Benchmark Part 2 `sql-oss-schema` (10 tasks, 5 divergent pairs, 3 completely disjoint GitHub OSS repos):
  6. dani-garcia/vaultwarden    (migrations/sqlite/*/up.sql)
  7. navidrome/navidrome        (db/migrations/*.sql)
  8. louislam/uptime-kuma       (db/old_migrations/*.sql + SQLite monitor/heartbeat DDL)
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import re
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
_TOOLS_DIR = str(_REPO_ROOT / "tools")
for _p in (_TRAINING_DIR, _TOOLS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_sql.execution import export_sql_example  # noqa: E402
from wave17b_oss_lib import (  # noqa: E402
    DEFAULT_BENCH_SHARDS_DIR,
    DEFAULT_TRAIN_SHARDS_DIR,
    clone_oss_repo,
    json_compact,
    sha256_text,
    write_shard,
)


def _extract_create_statements(sql_text: str, table_names: list[str] | None = None) -> str:
    """Extract verbatim CREATE TABLE / CREATE INDEX / CREATE VIEW statements from real OSS SQL files."""
    # Remove single-line SQL comments only when scanning for statement headers, keeping clean DDL
    stmts: list[str] = []
    # Match CREATE [UNIQUE] TABLE|INDEX|VIEW ... ;
    pat = re.compile(
        r"CREATE\s+(?:UNIQUE\s+)?(?:TABLE|INDEX|VIEW)\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:[\[\"`]?([A-Za-z0-9_]+)[\]\"`]?).*?;",
        re.IGNORECASE | re.DOTALL,
    )
    wanted = {t.lower() for t in table_names} if table_names else None
    for m in pat.finditer(sql_text):
        stmt = m.group(0).strip()
        # Strip SQLite-incompatible MySQL clauses if any
        name = (m.group(1) or "").lower()
        if wanted is not None and name not in wanted:
            continue
        # Clean inline `--` comments only if needed; SQLite handles them natively
        stmts.append(stmt)
    return "\n\n".join(stmts)


def _export_sql_pair(
    spec_a: dict[str, Any],
    spec_b: dict[str, Any],
    *,
    oss_meta: dict[str, Any],
    oss_files: list[str],
    pair_id: str,
    wave: str,
    track: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sigs: list[str] = []
    for role, spec in (("base", spec_a), ("counterfactual", spec_b)):
        task = copy.deepcopy(spec)
        task.setdefault("metadata", {}).update({
            **oss_meta,
            "oss_files": list(oss_files),
            "wave": wave,
            "track": track,
            "pairId": pair_id,
            "pairRole": role,
        })
        row = export_sql_example(task, trace_format="compact")
        meta = copy.deepcopy(row.get("metadata") or {})
        meta.update({
            **oss_meta,
            "oss_files": list(oss_files),
            "wave": wave,
            "track": track,
            "pairId": pair_id,
            "pairRole": role,
        })
        row["metadata"] = meta
        row["pairId"] = pair_id
        row["track"] = track
        row["wave"] = wave
        row["split_component"] = f"{task['family']}::{pair_id}"
        row["taskHash"] = sha256_text(json_compact(row["task"]))
        last_msg = row["messages"][-1]
        sigs.append(sha256_text(json_compact({
            "expectedResult": row["task"].get("expectedResult"),
            "expectedFinalTables": row["task"].get("expectedFinalTables"),
            "lastMsg": last_msg,
        })))
        rows.append(row)
    if sigs[0] == sigs[1]:
        raise RuntimeError(f"Non-divergent SQL pair {pair_id}")
    return rows


def _mk_sql_task(
    *,
    tid: str,
    family: str,
    schema: str,
    tables: dict[str, dict[str, Any]],
    query: str,
    world_mode: str = "readonly",
    ordered: bool = True,
    features: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": tid,
        "family": family,
        "language": "sql",
        "sqlMode": "inline",
        "worldMode": world_mode,
        "schema": schema,
        "initialTables": tables,
        "query": query,
        "ordered": ordered,
        "tier": 4,
        "features": sorted(set(["sql", "oss-schema", *(features or [])])),
    }


def _run_sql_repo(
    repo: str,
    schema_loader: Any,
    pair_builder: Any,
    *,
    wave: str,
    track: str,
    rows: list[dict[str, Any]],
    errors: list[dict[str, Any]],
) -> None:
    try:
        with clone_oss_repo(repo) as (rdir, oss_meta):
            schema, oss_files = schema_loader(rdir)
            for pair_id, ta, tb in pair_builder(schema):
                try:
                    pair_rows = _export_sql_pair(
                        ta,
                        tb,
                        oss_meta=oss_meta,
                        oss_files=oss_files,
                        pair_id=pair_id,
                        wave=wave,
                        track=track,
                    )
                    rows.extend(pair_rows)
                    print(f"[sql/{track}] OK {pair_id} ({repo})", file=sys.stderr, flush=True)
                except Exception as exc:
                    errors.append({"repo": repo, "pair_id": pair_id, "error": str(exc)[:300]})
                    print(f"[sql/{track}] FAIL {pair_id}: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:
        errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:300]})
        print(f"[sql/{track}] CLONE FAIL {repo}: {exc}", file=sys.stderr, flush=True)


def build_train() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    wave = "wave17b-real-io-remaining8"
    track = "wave17b-sql-oss-schema"

    # 1. usememos/memos — real store/migration/sqlite/LATEST.sql
    def load_memos(rdir: Path) -> tuple[str, list[str]]:
        rel = "store/migration/sqlite/LATEST.sql"
        txt = (rdir / rel).read_text(encoding="utf-8", errors="replace")
        ddl = _extract_create_statements(txt, ["user", "space", "space_member", "memo"])
        return ddl, [rel]

    def pairs_memos(schema: str) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
        tables_a = {
            "user": {
                "columns": ["id", "created_ts", "updated_ts", "username", "role", "email", "nickname", "password_hash", "row_status"],
                "rows": [
                    [1, 1700000001, 1700000001, "ada", "ADMIN", "ada@memos.io", "Ada", "h1", "NORMAL"],
                    [2, 1700000002, 1700000002, "lin", "USER", "lin@memos.io", "Lin", "h2", "NORMAL"],
                    [3, 1700000003, 1700000003, "kai", "USER", "kai@memos.io", "Kai", "h3", "ARCHIVED"],
                ],
            },
            "space": {
                "columns": ["id", "uid", "title"],
                "rows": [
                    [1, "eng", "Engineering"],
                    [2, "ops", "Operations"],
                ],
            },
            "space_member": {
                "columns": ["space_id", "user_id", "status", "role"],
                "rows": [
                    [1, 1, "ACTIVE", "ADMIN"],
                    [1, 2, "ACTIVE", "USER"],
                    [2, 2, "ACTIVE", "ADMIN"],
                ],
            },
            "memo": {
                "columns": ["id", "uid", "creator_id", "created_ts", "updated_ts", "row_status", "content", "visibility", "pinned"],
                "rows": [
                    [10, "m10", 1, 1700000100, 1700000100, "NORMAL", "launch notes", "PUBLIC", 1],
                    [11, "m11", 1, 1700000110, 1700000110, "NORMAL", "draft spec", "PRIVATE", 0],
                    [12, "m12", 2, 1700000120, 1700000120, "NORMAL", "bug triage", "PUBLIC", 0],
                    [13, "m13", 2, 1700000130, 1700000130, "ARCHIVED", "old sprint", "PUBLIC", 0],
                    [14, "m14", 3, 1700000140, 1700000140, "NORMAL", "retro", "PUBLIC", 0],
                ],
            },
        }
        tables_b = copy.deepcopy(tables_a)
        tables_b["memo"]["rows"].append([15, "m15", 2, 1700000150, 1700000150, "NORMAL", "release checklist", "PUBLIC", 1])
        q1 = (
            "WITH active_memos AS (\n"
            "  SELECT m.id, m.uid, u.username, m.pinned,\n"
            "         COUNT(sm.space_id) AS space_cnt\n"
            "  FROM memo m\n"
            "  JOIN user u ON u.id = m.creator_id\n"
            "  LEFT JOIN space_member sm ON sm.user_id = u.id AND sm.status = 'ACTIVE'\n"
            "  WHERE m.row_status = 'NORMAL' AND u.row_status = 'NORMAL' AND m.visibility = 'PUBLIC'\n"
            "  GROUP BY m.id, m.uid, u.username, m.pinned\n"
            ")\n"
            "SELECT username, uid, space_cnt,\n"
            "       SUM(space_cnt) OVER (PARTITION BY username ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_spaces\n"
            "FROM active_memos\n"
            "ORDER BY username ASC, id ASC;"
        )
        # Pair 2: stateful transaction + SAVEPOINT on memos
        q2_a = (
            "BEGIN;\n"
            "UPDATE memo SET pinned = 1 WHERE uid = 'm12' AND row_status = 'NORMAL';\n"
            "DELETE FROM space_member WHERE space_id = 2 AND user_id = 2;\n"
            "COMMIT;\n"
            "SELECT uid, pinned FROM memo WHERE row_status = 'NORMAL' ORDER BY id ASC;"
        )
        q2_b = (
            "BEGIN;\n"
            "UPDATE memo SET pinned = 1 WHERE uid = 'm12' AND row_status = 'NORMAL';\n"
            "SAVEPOINT sp1;\n"
            "DELETE FROM space_member WHERE space_id = 2 AND user_id = 2;\n"
            "ROLLBACK TO sp1;\n"
            "RELEASE sp1;\n"
            "COMMIT;\n"
            "SELECT COUNT(*) AS member_total FROM space_member;"
        )
        return [
            (
                "w17b-sql-memos-01",
                _mk_sql_task(tid="w17b-sql-memos-01a", family="w17b-sql-memos-cte", schema=schema, tables=tables_a, query=q1, features=["cte", "window"]),
                _mk_sql_task(tid="w17b-sql-memos-01b", family="w17b-sql-memos-cte", schema=schema, tables=tables_b, query=q1, features=["cte", "window"]),
            ),
            (
                "w17b-sql-memos-02",
                _mk_sql_task(tid="w17b-sql-memos-02a", family="w17b-sql-memos-dml", schema=schema, tables=tables_a, query=q2_a, world_mode="stateful", features=["transaction", "dml"]),
                _mk_sql_task(tid="w17b-sql-memos-02b", family="w17b-sql-memos-dml", schema=schema, tables=tables_a, query=q2_b, world_mode="stateful", features=["transaction", "savepoint"]),
            ),
        ]

    _run_sql_repo("usememos/memos", load_memos, pairs_memos, wave=wave, track=track, rows=rows, errors=errors)

    # 2. atuinsh/atuin — real SQLite history migrations
    def load_atuin(rdir: Path) -> tuple[str, list[str]]:
        rels = [
            "crates/atuin-client/migrations/20210422143411_create_history.sql",
            "crates/atuin-client/migrations/20220505083406_create-events.sql",
        ]
        parts = [(rdir / r).read_text(encoding="utf-8", errors="replace").strip() for r in rels]
        ddl = "\n\n".join(parts)
        return ddl, rels

    def pairs_atuin(schema: str) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
        tables_a = {
            "history": {
                "columns": ["id", "timestamp", "duration", "exit", "command", "cwd", "session", "hostname"],
                "rows": [
                    ["h1", 1000, 120, 0, "git status", "/repo", "s1", "dev1"],
                    ["h2", 1010, 450, 1, "cargo test", "/repo", "s1", "dev1"],
                    ["h3", 1020, 300, 0, "cargo test", "/repo", "s1", "dev1"],
                    ["h4", 1030, 80, 0, "git diff", "/repo", "s2", "dev2"],
                ],
            },
            "events": {
                "columns": ["id", "timestamp", "hostname", "event_type", "history_id"],
                "rows": [
                    ["e1", 1000, "dev1", "start", "h1"],
                    ["e2", 1010, "dev1", "end", "h2"],
                ],
            },
        }
        tables_b = copy.deepcopy(tables_a)
        tables_b["history"]["rows"].append(["h5", 1040, 900, 1, "cargo build", "/repo", "s2", "dev2"])
        q1 = (
            "SELECT hostname, COUNT(*) AS cmds,\n"
            "       SUM(CASE WHEN exit != 0 THEN 1 ELSE 0 END) AS failed,\n"
            "       MAX(duration) AS max_ms\n"
            "FROM history\n"
            "GROUP BY hostname\n"
            "ORDER BY hostname ASC;"
        )
        q2_a = (
            "INSERT INTO history (id, timestamp, duration, exit, command, cwd, session, hostname)\n"
            "VALUES ('h2', 1050, 200, 0, 'cargo test', '/repo', 's1', 'dev1')\n"
            "ON CONFLICT(id) DO UPDATE SET duration = excluded.duration, exit = excluded.exit;\n"
            "SELECT id, duration, exit FROM history ORDER BY id ASC;"
        )
        q2_b = (
            "INSERT INTO history (id, timestamp, duration, exit, command, cwd, session, hostname)\n"
            "VALUES ('h2', 1050, 200, 0, 'cargo test', '/repo', 's1', 'dev1')\n"
            "ON CONFLICT(id) DO NOTHING;\n"
            "SELECT id, duration, exit FROM history ORDER BY id ASC;"
        )
        return [
            (
                "w17b-sql-atuin-01",
                _mk_sql_task(tid="w17b-sql-atuin-01a", family="w17b-sql-atuin-agg", schema=schema, tables=tables_a, query=q1, features=["group-by", "case"]),
                _mk_sql_task(tid="w17b-sql-atuin-01b", family="w17b-sql-atuin-agg", schema=schema, tables=tables_b, query=q1, features=["group-by", "case"]),
            ),
            (
                "w17b-sql-atuin-02",
                _mk_sql_task(tid="w17b-sql-atuin-02a", family="w17b-sql-atuin-upsert", schema=schema, tables=tables_a, query=q2_a, world_mode="stateful", features=["upsert"]),
                _mk_sql_task(tid="w17b-sql-atuin-02b", family="w17b-sql-atuin-upsert", schema=schema, tables=tables_a, query=q2_b, world_mode="stateful", features=["upsert"]),
            ),
        ]

    _run_sql_repo("atuinsh/atuin", load_atuin, pairs_atuin, wave=wave, track=track, rows=rows, errors=errors)

    # 3. actualbudget/actual — real packages/loot-core/src/server/sql/init.sql
    def load_actual(rdir: Path) -> tuple[str, list[str]]:
        rel = "packages/loot-core/src/server/sql/init.sql"
        txt = (rdir / rel).read_text(encoding="utf-8", errors="replace")
        ddl = _extract_create_statements(txt, ["accounts", "categories", "category_groups", "transactions"])
        return ddl, [rel]

    def pairs_actual(schema: str) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
        tables_a = {
            "accounts": {
                "columns": ["id", "name", "offbudget", "closed", "tombstone"],
                "rows": [
                    ["acc1", "Checking", 0, 0, 0],
                    ["acc2", "Savings", 0, 0, 0],
                    ["acc3", "OldCard", 0, 1, 0],
                ],
            },
            "category_groups": {
                "columns": ["id", "name", "is_income", "tombstone"],
                "rows": [
                    ["cg1", "Bills", 0, 0],
                    ["cg2", "Income", 1, 0],
                ],
            },
            "categories": {
                "columns": ["id", "name", "cat_group", "is_income", "tombstone"],
                "rows": [
                    ["c1", "Rent", "cg1", 0, 0],
                    ["c2", "Internet", "cg1", 0, 0],
                    ["c3", "Salary", "cg2", 1, 0],
                ],
            },
            "transactions": {
                "columns": ["id", "acct", "category", "amount", "date", "tombstone"],
                "rows": [
                    ["t1", "acc1", "c3", 500000, 20260101, 0],
                    ["t2", "acc1", "c1", -180000, 20260103, 0],
                    ["t3", "acc1", "c2", -7500, 20260105, 0],
                    ["t4", "acc2", "c3", 120000, 20260104, 0],
                    ["t5", "acc1", "c2", -9999, 20260106, 1],
                ],
            },
        }
        tables_b = copy.deepcopy(tables_a)
        tables_b["transactions"]["rows"].append(["t6", "acc2", "c1", -50000, 20260107, 0])
        q1 = (
            "SELECT a.name AS account, c.name AS category, SUM(t.amount) AS net_cents,\n"
            "       DENSE_RANK() OVER (ORDER BY SUM(t.amount) DESC) AS rnk\n"
            "FROM transactions t\n"
            "JOIN accounts a ON a.id = t.acct\n"
            "JOIN categories c ON c.id = t.category\n"
            "WHERE t.tombstone = 0 AND a.closed = 0\n"
            "GROUP BY a.name, c.name\n"
            "ORDER BY rnk ASC, account ASC, category ASC;"
        )
        q2_a = (
            "UPDATE transactions SET tombstone = 1 WHERE id = 't3';\n"
            "SELECT acct, SUM(amount) AS bal FROM transactions WHERE tombstone = 0 GROUP BY acct ORDER BY acct ASC;"
        )
        q2_b = (
            "UPDATE transactions SET amount = -10000 WHERE id = 't3';\n"
            "SELECT acct, SUM(amount) AS bal FROM transactions WHERE tombstone = 0 GROUP BY acct ORDER BY acct ASC;"
        )
        return [
            (
                "w17b-sql-actual-01",
                _mk_sql_task(tid="w17b-sql-actual-01a", family="w17b-sql-actual-budget", schema=schema, tables=tables_a, query=q1, features=["window", "join"]),
                _mk_sql_task(tid="w17b-sql-actual-01b", family="w17b-sql-actual-budget", schema=schema, tables=tables_b, query=q1, features=["window", "join"]),
            ),
            (
                "w17b-sql-actual-02",
                _mk_sql_task(tid="w17b-sql-actual-02a", family="w17b-sql-actual-dml", schema=schema, tables=tables_a, query=q2_a, world_mode="stateful", features=["dml", "tombstone"]),
                _mk_sql_task(tid="w17b-sql-actual-02b", family="w17b-sql-actual-dml", schema=schema, tables=tables_a, query=q2_b, world_mode="stateful", features=["dml", "tombstone"]),
            ),
        ]

    _run_sql_repo("actualbudget/actual", load_actual, pairs_actual, wave=wave, track=track, rows=rows, errors=errors)

    # 4. lerocha/chinook-database — real Chinook_Sqlite.sql DDL subset
    def load_chinook(rdir: Path) -> tuple[str, list[str]]:
        rel = "ChinookDatabase/DataSources/Chinook_Sqlite.sql"
        txt = (rdir / rel).read_text(encoding="utf-8", errors="replace")
        ddl = _extract_create_statements(txt, ["Artist", "Album", "Genre", "MediaType", "Track"])
        return ddl, [rel]

    def pairs_chinook(schema: str) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
        tables_a = {
            "Artist": {"columns": ["ArtistId", "Name"], "rows": [[1, "AC/DC"], [2, "Accept"]]},
            "Album": {"columns": ["AlbumId", "Title", "ArtistId"], "rows": [[1, "High Voltage", 1], [2, "Restless", 2]]},
            "Genre": {"columns": ["GenreId", "Name"], "rows": [[1, "Rock"], [2, "Metal"]]},
            "MediaType": {"columns": ["MediaTypeId", "Name"], "rows": [[1, "MPEG audio file"]]},
            "Track": {
                "columns": ["TrackId", "Name", "AlbumId", "MediaTypeId", "GenreId", "Milliseconds", "UnitPrice"],
                "rows": [
                    [1, "TNT", 1, 1, 1, 214000, 0.99],
                    [2, "Live Wire", 1, 1, 1, 349000, 0.99],
                    [3, "Fast as a Shark", 2, 1, 2, 230000, 1.29],
                ],
            },
        }
        tables_b = copy.deepcopy(tables_a)
        tables_b["Track"]["rows"].append([4, "Balls to the Wall", 2, 1, 2, 342000, 1.49])
        q1 = (
            "SELECT ar.Name AS artist, g.Name AS genre, COUNT(t.TrackId) AS tracks,\n"
            "       ROUND(SUM(t.UnitPrice), 2) AS total_price\n"
            "FROM Track t\n"
            "JOIN Album al ON al.AlbumId = t.AlbumId\n"
            "JOIN Artist ar ON ar.ArtistId = al.ArtistId\n"
            "JOIN Genre g ON g.GenreId = t.GenreId\n"
            "GROUP BY ar.Name, g.Name\n"
            "ORDER BY total_price DESC, artist ASC;"
        )
        q2_a = (
            "UPDATE Track SET UnitPrice = 1.19 WHERE GenreId = 1;\n"
            "SELECT TrackId, UnitPrice FROM Track ORDER BY TrackId ASC;"
        )
        q2_b = (
            "DELETE FROM Track WHERE Milliseconds < 220000;\n"
            "SELECT TrackId, UnitPrice FROM Track ORDER BY TrackId ASC;"
        )
        return [
            (
                "w17b-sql-chinook-01",
                _mk_sql_task(tid="w17b-sql-chinook-01a", family="w17b-sql-chinook-join", schema=schema, tables=tables_a, query=q1, features=["multi-join", "group-by"]),
                _mk_sql_task(tid="w17b-sql-chinook-01b", family="w17b-sql-chinook-join", schema=schema, tables=tables_b, query=q1, features=["multi-join", "group-by"]),
            ),
            (
                "w17b-sql-chinook-02",
                _mk_sql_task(tid="w17b-sql-chinook-02a", family="w17b-sql-chinook-dml", schema=schema, tables=tables_a, query=q2_a, world_mode="stateful", features=["dml"]),
                _mk_sql_task(tid="w17b-sql-chinook-02b", family="w17b-sql-chinook-dml", schema=schema, tables=tables_a, query=q2_b, world_mode="stateful", features=["dml"]),
            ),
        ]

    _run_sql_repo("lerocha/chinook-database", load_chinook, pairs_chinook, wave=wave, track=track, rows=rows, errors=errors)

    # 5. jpwhite3/northwind-SQLite3 — real src/create.sql DDL subset
    def load_northwind(rdir: Path) -> tuple[str, list[str]]:
        rel = "src/create.sql"
        txt = (rdir / rel).read_text(encoding="utf-8", errors="replace")
        ddl = _extract_create_statements(txt, ["Categories", "Products", "Suppliers"])
        return ddl, [rel]

    def pairs_northwind(schema: str) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
        tables_a = {
            "Categories": {"columns": ["CategoryID", "CategoryName"], "rows": [[1, "Beverages"], [2, "Condiments"]]},
            "Suppliers": {"columns": ["SupplierID", "CompanyName", "Country"], "rows": [[1, "Exotic Liquids", "UK"], [2, "New Orleans", "USA"]]},
            "Products": {
                "columns": ["ProductID", "ProductName", "SupplierID", "CategoryID", "UnitPrice", "UnitsInStock", "Discontinued"],
                "rows": [
                    [1, "Chai", 1, 1, 18.0, 39, "0"],
                    [2, "Chang", 1, 1, 19.0, 17, "0"],
                    [3, "Aniseed Syrup", 1, 2, 10.0, 13, "0"],
                    [4, "Cajun Seasoning", 2, 2, 22.0, 53, "0"],
                ],
            },
        }
        tables_b = copy.deepcopy(tables_a)
        tables_b["Products"]["rows"][2][6] = "1"
        q1 = (
            "SELECT c.CategoryName, s.Country,\n"
            "       COUNT(p.ProductID) AS active_skus,\n"
            "       SUM(p.UnitsInStock) AS total_stock,\n"
            "       ROUND(AVG(p.UnitPrice), 2) AS avg_price\n"
            "FROM Products p\n"
            "JOIN Categories c ON c.CategoryID = p.CategoryID\n"
            "JOIN Suppliers s ON s.SupplierID = p.SupplierID\n"
            "WHERE p.Discontinued = '0'\n"
            "GROUP BY c.CategoryName, s.Country\n"
            "ORDER BY c.CategoryName ASC, s.Country ASC;"
        )
        q2_a = (
            "UPDATE Products SET UnitsInStock = UnitsInStock - 10 WHERE ProductID = 1;\n"
            "SELECT ProductName, UnitsInStock FROM Products WHERE UnitsInStock < 35 ORDER BY ProductID ASC;"
        )
        q2_b = (
            "UPDATE Products SET UnitsInStock = UnitsInStock + 20 WHERE ProductID = 2;\n"
            "SELECT ProductName, UnitsInStock FROM Products WHERE UnitsInStock < 35 ORDER BY ProductID ASC;"
        )
        return [
            (
                "w17b-sql-northwind-01",
                _mk_sql_task(tid="w17b-sql-northwind-01a", family="w17b-sql-northwind-inv", schema=schema, tables=tables_a, query=q1, features=["join", "aggregate"]),
                _mk_sql_task(tid="w17b-sql-northwind-01b", family="w17b-sql-northwind-inv", schema=schema, tables=tables_b, query=q1, features=["join", "aggregate"]),
            ),
            (
                "w17b-sql-northwind-02",
                _mk_sql_task(tid="w17b-sql-northwind-02a", family="w17b-sql-northwind-dml", schema=schema, tables=tables_a, query=q2_a, world_mode="stateful", features=["dml"]),
                _mk_sql_task(tid="w17b-sql-northwind-02b", family="w17b-sql-northwind-dml", schema=schema, tables=tables_a, query=q2_b, world_mode="stateful", features=["dml"]),
            ),
        ]

    _run_sql_repo("jpwhite3/northwind-SQLite3", load_northwind, pairs_northwind, wave=wave, track=track, rows=rows, errors=errors)

    return rows, errors


def build_bench() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    wave = "real-polyglot-bench-v2-part2"
    track = "sql-oss-schema"

    # Bench Repo 1: dani-garcia/vaultwarden — real migrations/sqlite/*/up.sql -> 2 pairs (4 tasks)
    def load_vw(rdir: Path) -> tuple[str, list[str]]:
        rels = [
            "migrations/sqlite/2018-01-14-171611_create_tables/up.sql",
            "migrations/sqlite/2018-02-17-205753_create_collections_and_orgs/up.sql",
        ]
        parts = [(rdir / r).read_text(encoding="utf-8", errors="replace").strip() for r in rels]
        ddl = _extract_create_statements("\n\n".join(parts), ["users", "folders", "ciphers", "organizations"])
        return ddl, rels

    def pairs_vw(schema: str) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
        tables_a = {
            "users": {
                "columns": [
                    "uuid", "created_at", "updated_at", "email", "name",
                    "password_hash", "salt", "password_iterations", "key",
                    "security_stamp", "equivalent_domains", "excluded_globals",
                ],
                "rows": [
                    ["u1", "2026-01-01", "2026-01-01", "alice@vw.io", "Alice", "p1", "s1", 100000, "k1", "st1", "[]", "[]"],
                    ["u2", "2026-01-02", "2026-01-02", "bob@vw.io", "Bob", "p2", "s2", 100000, "k2", "st2", "[]", "[]"],
                ],
            },
            "organizations": {
                "columns": ["uuid", "name", "billing_email"],
                "rows": [["org1", "AcmeSec", "bill@acme.io"]],
            },
            "ciphers": {
                "columns": ["uuid", "created_at", "updated_at", "user_uuid", "organization_uuid", "type", "name", "data", "favorite"],
                "rows": [
                    ["c1", "2026-01-03", "2026-01-03", "u1", None, 1, "Github", "{}", 0],
                    ["c2", "2026-01-04", "2026-01-04", "u1", "org1", 1, "AWS Root", "{}", 1],
                    ["c3", "2026-01-05", "2026-01-05", "u2", "org1", 2, "VPN Note", "{}", 0],
                ],
            },
        }
        tables_b = copy.deepcopy(tables_a)
        tables_b["ciphers"]["rows"].append(["c4", "2026-01-06", "2026-01-06", "u2", None, 1, "SSH Key", "{}", 1])
        q1 = (
            "SELECT u.name AS owner,\n"
            "       COALESCE(o.name, 'personal') AS vault,\n"
            "       COUNT(c.uuid) AS items\n"
            "FROM ciphers c\n"
            "JOIN users u ON u.uuid = c.user_uuid\n"
            "LEFT JOIN organizations o ON o.uuid = c.organization_uuid\n"
            "GROUP BY u.name, COALESCE(o.name, 'personal')\n"
            "ORDER BY owner ASC, vault ASC;"
        )
        q2_a = (
            "UPDATE ciphers SET organization_uuid = 'org1' WHERE uuid = 'c1';\n"
            "SELECT uuid, COALESCE(organization_uuid, 'none') AS org FROM ciphers ORDER BY uuid ASC;"
        )
        q2_b = (
            "DELETE FROM ciphers WHERE organization_uuid IS NULL;\n"
            "SELECT uuid, COALESCE(organization_uuid, 'none') AS org FROM ciphers ORDER BY uuid ASC;"
        )
        return [
            (
                "rpbv2-sql-vw-01",
                _mk_sql_task(tid="rpbv2-sql-vw-01a", family="rpbv2-sql-vw-vault", schema=schema, tables=tables_a, query=q1, features=["left-join", "coalesce"]),
                _mk_sql_task(tid="rpbv2-sql-vw-01b", family="rpbv2-sql-vw-vault", schema=schema, tables=tables_b, query=q1, features=["left-join", "coalesce"]),
            ),
            (
                "rpbv2-sql-vw-02",
                _mk_sql_task(tid="rpbv2-sql-vw-02a", family="rpbv2-sql-vw-dml", schema=schema, tables=tables_a, query=q2_a, world_mode="stateful", features=["dml"]),
                _mk_sql_task(tid="rpbv2-sql-vw-02b", family="rpbv2-sql-vw-dml", schema=schema, tables=tables_a, query=q2_b, world_mode="stateful", features=["dml"]),
            ),
        ]

    _run_sql_repo("dani-garcia/vaultwarden", load_vw, pairs_vw, wave=wave, track=track, rows=rows, errors=errors)

    # Bench Repo 2: navidrome/navidrome — real db/migrations/*.sql -> 2 pairs (4 tasks)
    def load_navidrome(rdir: Path) -> tuple[str, list[str]]:
        rels = [
            "db/migrations/20260106000620_create_plugin_table.sql",
            "db/migrations/20261110010105_create_api_grant.sql",
        ]
        parts = []
        for r in rels:
            txt = (rdir / r).read_text(encoding="utf-8", errors="replace")
            up_part = txt.split("-- +goose Down")[0]
            parts.append(_extract_create_statements(up_part))
        return "\n\n".join(p for p in parts if p), rels

    def pairs_navidrome(schema: str) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
        tables_a = {
            "plugin": {
                "columns": ["id", "path", "manifest", "config", "users", "all_users", "enabled", "sha256", "created_at", "updated_at"],
                "rows": [
                    ["lastfm", "/p/lfm.wasm", "{}", "{}", "[]", 1, 1, "aaa", "2026-01-01", "2026-01-01"],
                    ["lyrics", "/p/lyr.wasm", "{}", "{}", "[]", 0, 0, "bbb", "2026-01-01", "2026-01-01"],
                    ["scrobbler", "/p/scr.wasm", "{}", "{}", "[]", 1, 1, "ccc", "2026-01-02", "2026-01-02"],
                ],
            },
        }
        tables_b = copy.deepcopy(tables_a)
        tables_b["plugin"]["rows"].append(["radio", "/p/rad.wasm", "{}", "{}", "[]", 0, 1, "ddd", "2026-01-03", "2026-01-03"])
        q1 = (
            "SELECT all_users, COUNT(*) AS plugin_cnt,\n"
            "       SUM(enabled) AS enabled_cnt\n"
            "FROM plugin\n"
            "GROUP BY all_users\n"
            "ORDER BY all_users DESC;"
        )
        q2_a = (
            "UPDATE plugin SET enabled = 1 WHERE id = 'lyrics';\n"
            "SELECT id, enabled FROM plugin ORDER BY id ASC;"
        )
        q2_b = (
            "UPDATE plugin SET enabled = 0 WHERE id = 'lastfm';\n"
            "SELECT id, enabled FROM plugin ORDER BY id ASC;"
        )
        return [
            (
                "rpbv2-sql-navi-01",
                _mk_sql_task(tid="rpbv2-sql-navi-01a", family="rpbv2-sql-navi-plugin-agg", schema=schema, tables=tables_a, query=q1, features=["group-by", "aggregate"]),
                _mk_sql_task(tid="rpbv2-sql-navi-01b", family="rpbv2-sql-navi-plugin-agg", schema=schema, tables=tables_b, query=q1, features=["group-by", "aggregate"]),
            ),
            (
                "rpbv2-sql-navi-02",
                _mk_sql_task(tid="rpbv2-sql-navi-02a", family="rpbv2-sql-navi-plugin", schema=schema, tables=tables_a, query=q2_a, world_mode="stateful", features=["dml"]),
                _mk_sql_task(tid="rpbv2-sql-navi-02b", family="rpbv2-sql-navi-plugin", schema=schema, tables=tables_a, query=q2_b, world_mode="stateful", features=["dml"]),
            ),
        ]

    _run_sql_repo("navidrome/navidrome", load_navidrome, pairs_navidrome, wave=wave, track=track, rows=rows, errors=errors)

    # Bench Repo 3: louislam/uptime-kuma — real db/old_migrations/patch-maintenance-table2.sql -> 1 pair (2 tasks)
    def load_kuma(rdir: Path) -> tuple[str, list[str]]:
        rel = "db/old_migrations/patch-maintenance-table2.sql"
        txt = (rdir / rel).read_text(encoding="utf-8", errors="replace")
        raw_ddl = _extract_create_statements(txt, ["maintenance", "maintenance_timeslot"])
        # Remove inline FK to omitted auth table [user] so subset DDL is self-contained
        ddl = re.sub(
            r"REFERENCES\s+\[user\]\s*\(\[id\]\)\s*(?:ON\s+(?:DELETE|UPDATE)\s+(?:SET\s+NULL|CASCADE|RESTRICT|NO\s+ACTION)\s*)*",
            "",
            raw_ddl,
            flags=re.IGNORECASE,
        )
        return ddl, [rel]

    def pairs_kuma(schema: str) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
        tables_a = {
            "maintenance": {
                "columns": ["id", "title", "description", "active", "strategy"],
                "rows": [
                    [1, "DB Upgrade", "Primary failover", 1, "single"],
                    [2, "Edge Patch", "Nightly kernel", 1, "recurring-interval"],
                    [3, "Old Window", "Archived", 0, "manual"],
                ],
            },
            "maintenance_timeslot": {
                "columns": ["id", "maintenance_id", "start_date", "end_date", "generated_next"],
                "rows": [
                    [10, 1, "2026-02-01 01:00", "2026-02-01 02:00", 0],
                    [11, 2, "2026-02-02 03:00", "2026-02-02 04:00", 1],
                    [12, 2, "2026-02-09 03:00", "2026-02-09 04:00", 0],
                ],
            },
        }
        tables_b = copy.deepcopy(tables_a)
        tables_b["maintenance_timeslot"]["rows"].append([13, 1, "2026-02-15 01:00", "2026-02-15 02:00", 1])
        q1 = (
            "SELECT m.title, m.strategy, COUNT(ts.id) AS slots,\n"
            "       SUM(ts.generated_next) AS generated_cnt\n"
            "FROM maintenance m\n"
            "JOIN maintenance_timeslot ts ON ts.maintenance_id = m.id\n"
            "WHERE m.active = 1\n"
            "GROUP BY m.id, m.title, m.strategy\n"
            "ORDER BY slots DESC, m.id ASC;"
        )
        return [
            (
                "rpbv2-sql-kuma-01",
                _mk_sql_task(tid="rpbv2-sql-kuma-01a", family="rpbv2-sql-kuma-maint", schema=schema, tables=tables_a, query=q1, features=["join", "group-by"]),
                _mk_sql_task(tid="rpbv2-sql-kuma-01b", family="rpbv2-sql-kuma-maint", schema=schema, tables=tables_b, query=q1, features=["join", "group-by"]),
            ),
        ]

    _run_sql_repo("louislam/uptime-kuma", load_kuma, pairs_kuma, wave=wave, track=track, rows=rows, errors=errors)

    return rows, errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "bench", "both"), default="both")
    args = ap.parse_args()
    if args.split in ("train", "both"):
        t_rows, t_errs = build_train()
        write_shard(t_rows, DEFAULT_TRAIN_SHARDS_DIR / "sql.jsonl")
        print(f"[sql train] wrote {len(t_rows)} rows, {len(t_errs)} errors", file=sys.stderr)
    if args.split in ("bench", "both"):
        b_rows, b_errs = build_bench()
        write_shard(b_rows, DEFAULT_BENCH_SHARDS_DIR / "sql.jsonl")
        print(f"[sql bench] wrote {len(b_rows)} rows, {len(b_errs)} errors", file=sys.stderr)


if __name__ == "__main__":
    main()
