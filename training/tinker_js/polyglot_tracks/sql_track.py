"""Track 1 — `sql-planner-stateful` (20 tasks, 6 causal pairs, 8 on-demand db.* tasks).

Brand-new schemas never seen in Wave 7 / Stage 12 / RealExecBench v1:
  - Botanical Herbarium Specimens (3VL NULL traps: NOT IN + NULL, COUNT(*)/COUNT(col)/AVG/LEFT JOIN)
  - Orbital Satellite Telemetry (window frames ROWS vs RANGE, ROW_NUMBER/LAG, WITH RECURSIVE relay DAG)
  - Maritime Canal Locks (stateful DML, CHECK/UNIQUE constraints, triggers, SAVEPOINT/ROLLBACK)
  - Alpine Rail Network (on-demand 5-table DB with batched parallel db.* calls)
  - Aquaculture Hatchery (on-demand 5-table DB with batched parallel db.* calls)
"""

from __future__ import annotations

import hashlib
from typing import Any

from tinker_sql.execution import export_sql_example

TRACK_NAME = "sql-planner-stateful"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _mk_sql_task(
    *,
    tid: str,
    family: str,
    schema: str,
    tables: dict[str, dict[str, Any]],
    query: str,
    bucket: str,
    pair_id: str | None,
    features: list[str],
    tier: int,
    sql_mode: str = "inline",
    world_mode: str = "readonly",
    ordered: bool | None = None,
    teacher_batches: list[list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    task: dict[str, Any] = {
        "id": tid,
        "family": family,
        "language": "sql",
        "sqlMode": sql_mode,
        "worldMode": world_mode,
        "schema": schema,
        "initialTables": tables,
        "query": query,
        "features": sorted(set(["sql", "polyglot-bench-v1", bucket, *features])),
        "tier": tier,
        "metadata": {
            "track": TRACK_NAME,
            "bucket": bucket,
            "pair_id": pair_id,
            "benchmark": "polyglot-bench-v1",
        },
    }
    if ordered is not None:
        task["ordered"] = ordered
    if teacher_batches is not None:
        task["teacherToolBatches"] = teacher_batches
    return task


def build_sql_track_specs() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # =========================================================================
    # 1. 3VL NULL Traps (4 tasks, 2 causal pairs) — Botanical Herbarium
    # =========================================================================
    s_herb = (
        "CREATE TABLE botanists (id INTEGER PRIMARY KEY, full_name TEXT NOT NULL, herbarium TEXT NOT NULL);\n"
        "CREATE TABLE specimens (id INTEGER PRIMARY KEY, botanist_id INTEGER NOT NULL REFERENCES botanists(id), "
        "genus TEXT NOT NULL, elevation_m INTEGER, voucher_tag TEXT);\n"
        "CREATE TABLE restricted_tags (tag TEXT);"
    )
    t_herb_clean = {
        "botanists": {"columns": ["id", "full_name", "herbarium"], "rows": [
            [1, "Dr. Linnea Holm", "Uppsala"],
            [2, "Dr. Tariq Nassar", "Kew"],
            [3, "Dr. Mei-Ling Cho", "Kyoto"],
            [4, "Dr. Pavel Novak", "Prague"],
        ]},
        "specimens": {"columns": ["id", "botanist_id", "genus", "elevation_m", "voucher_tag"], "rows": [
            [101, 1, "Saxifraga", 1420, "V-ALP"],
            [102, 1, "Gentiana", None, "V-RARE"],
            [103, 2, "Erica", 680, "V-HOLD"],
            [104, 2, "Calluna", 740, None],
            [105, 3, "Primula", 2100, "V-ALP"],
            [106, 3, "Dryas", None, "V-OK"],
        ]},
        "restricted_tags": {"columns": ["tag"], "rows": [["V-HOLD"]]},
    }
    t_herb_null = {
        **t_herb_clean,
        "restricted_tags": {"columns": ["tag"], "rows": [["V-HOLD"], [None]]},
    }

    # Pair 1: 3VL NOT IN with vs without NULL in subquery
    q_notin = (
        "SELECT s.id, s.genus, s.voucher_tag "
        "FROM specimens s "
        "WHERE s.voucher_tag NOT IN (SELECT tag FROM restricted_tags) "
        "ORDER BY s.id;"
    )
    tasks.extend([
        _mk_sql_task(
            tid="peb-sql-herb-notin-clean",
            family="peb-sql-botanical-herbarium",
            schema=s_herb,
            tables=t_herb_clean,
            query=q_notin,
            bucket="3vl-null-trap",
            pair_id="peb-sql-pair-3vl-notin",
            features=["3vl", "not-in", "null-trap", "causal-pair"],
            tier=3,
        ),
        _mk_sql_task(
            tid="peb-sql-herb-notin-null",
            family="peb-sql-botanical-herbarium",
            schema=s_herb,
            tables=t_herb_null,
            query=q_notin,
            bucket="3vl-null-trap",
            pair_id="peb-sql-pair-3vl-notin",
            features=["3vl", "not-in", "null-trap", "causal-pair"],
            tier=4,
        ),
    ])

    # Pair 2: LEFT JOIN predicate in ON vs WHERE + COUNT(*) vs COUNT(col) + AVG NULL exclusion
    tasks.extend([
        _mk_sql_task(
            tid="peb-sql-herb-left-on",
            family="peb-sql-botanical-herbarium",
            schema=s_herb,
            tables=t_herb_clean,
            query=(
                "SELECT b.full_name, COUNT(s.id) AS total_spec, COUNT(s.elevation_m) AS measured_spec, "
                "COALESCE(ROUND(AVG(s.elevation_m), 1), 0.0) AS avg_elev "
                "FROM botanists b LEFT JOIN specimens s ON s.botanist_id = b.id AND s.elevation_m >= 700 "
                "GROUP BY b.id, b.full_name ORDER BY b.id;"
            ),
            bucket="3vl-null-trap",
            pair_id="peb-sql-pair-left-join-filter",
            features=["3vl", "left-join", "count-null", "avg-null", "causal-pair"],
            tier=3,
        ),
        _mk_sql_task(
            tid="peb-sql-herb-left-where",
            family="peb-sql-botanical-herbarium",
            schema=s_herb,
            tables=t_herb_clean,
            query=(
                "SELECT b.full_name, COUNT(s.id) AS total_spec, COUNT(s.elevation_m) AS measured_spec, "
                "COALESCE(ROUND(AVG(s.elevation_m), 1), 0.0) AS avg_elev "
                "FROM botanists b LEFT JOIN specimens s ON s.botanist_id = b.id "
                "WHERE s.elevation_m >= 700 "
                "GROUP BY b.id, b.full_name ORDER BY b.id;"
            ),
            bucket="3vl-null-trap",
            pair_id="peb-sql-pair-left-join-filter",
            features=["3vl", "left-join", "where-nullifies-outer", "causal-pair"],
            tier=3,
        ),
    ])

    # =========================================================================
    # 2. Window Functions & WITH RECURSIVE (4 tasks, 1 pair + 2 singletons)
    #    Domain: Orbital Satellite Telemetry
    # =========================================================================
    s_sat = (
        "CREATE TABLE satellites (id INTEGER PRIMARY KEY, callsign TEXT NOT NULL, orbit_band TEXT NOT NULL);\n"
        "CREATE TABLE orbital_passes (id INTEGER PRIMARY KEY, sat_id INTEGER NOT NULL REFERENCES satellites(id), "
        "pass_epoch INTEGER NOT NULL, altitude_km INTEGER NOT NULL, signal_db INTEGER NOT NULL);\n"
        "CREATE TABLE relay_links (src_node TEXT NOT NULL, dst_node TEXT NOT NULL, latency_ms INTEGER NOT NULL, "
        "PRIMARY KEY (src_node, dst_node));"
    )
    t_sat = {
        "satellites": {"columns": ["id", "callsign", "orbit_band"], "rows": [
            [1, "AURA-7", "LEO"],
            [2, "BOREAL-3", "MEO"],
        ]},
        "orbital_passes": {"columns": ["id", "sat_id", "pass_epoch", "altitude_km", "signal_db"], "rows": [
            [1, 1, 100, 520, 14],
            [2, 1, 100, 518, 18],
            [3, 1, 200, 515, 22],
            [4, 1, 300, 525, 16],
            [5, 2, 100, 2100, 9],
            [6, 2, 200, 2085, 13],
            [7, 2, 200, 2090, 11],
        ]},
        "relay_links": {"columns": ["src_node", "dst_node", "latency_ms"], "rows": [
            ["GS-ALPINE", "SAT-A1", 28],
            ["GS-ALPINE", "SAT-B2", 42],
            ["SAT-A1", "SAT-C3", 19],
            ["SAT-B2", "SAT-C3", 15],
            ["SAT-C3", "SAT-D4", 24],
            ["SAT-D4", "GS-POLAR", 31],
            ["SAT-B2", "GS-POLAR", 60],
        ]},
    }

    # Pair 3: ROWS vs RANGE window frame on tied pass_epoch timestamps!
    tasks.extend([
        _mk_sql_task(
            tid="peb-sql-sat-win-rows",
            family="peb-sql-orbital-telemetry",
            schema=s_sat,
            tables=t_sat,
            query=(
                "SELECT p.id, s.callsign, p.pass_epoch, p.signal_db, "
                "SUM(p.signal_db) OVER (PARTITION BY p.sat_id ORDER BY p.pass_epoch, p.id "
                "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_sig "
                "FROM orbital_passes p JOIN satellites s ON s.id = p.sat_id "
                "ORDER BY p.sat_id, p.pass_epoch, p.id;"
            ),
            bucket="window-cte",
            pair_id="peb-sql-pair-win-rows-vs-range",
            features=["window", "rows-frame", "causal-pair"],
            tier=4,
        ),
        _mk_sql_task(
            tid="peb-sql-sat-win-range",
            family="peb-sql-orbital-telemetry",
            schema=s_sat,
            tables=t_sat,
            query=(
                "SELECT p.id, s.callsign, p.pass_epoch, p.signal_db, "
                "SUM(p.signal_db) OVER (PARTITION BY p.sat_id ORDER BY p.pass_epoch "
                "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_sig "
                "FROM orbital_passes p JOIN satellites s ON s.id = p.sat_id "
                "ORDER BY p.sat_id, p.pass_epoch, p.id;"
            ),
            bucket="window-cte",
            pair_id="peb-sql-pair-win-rows-vs-range",
            features=["window", "range-frame", "peers-tie", "causal-pair"],
            tier=4,
        ),
        # Singleton 1: LAG + DENSE_RANK altitude drift
        _mk_sql_task(
            tid="peb-sql-sat-lag-rank",
            family="peb-sql-orbital-telemetry",
            schema=s_sat,
            tables=t_sat,
            query=(
                "WITH ranked AS ("
                "  SELECT s.callsign, p.pass_epoch, p.altitude_km, "
                "  p.altitude_km - LAG(p.altitude_km) OVER (PARTITION BY p.sat_id ORDER BY p.pass_epoch, p.id) AS alt_delta, "
                "  DENSE_RANK() OVER (PARTITION BY p.sat_id ORDER BY p.signal_db DESC) AS sig_rank "
                "  FROM orbital_passes p JOIN satellites s ON s.id = p.sat_id"
                ") "
                "SELECT callsign, pass_epoch, altitude_km, COALESCE(alt_delta, 0) AS delta_km, sig_rank "
                "FROM ranked WHERE sig_rank <= 2 ORDER BY callsign, pass_epoch, altitude_km;"
            ),
            bucket="window-cte",
            pair_id=None,
            features=["window", "lag", "dense-rank", "cte"],
            tier=4,
        ),
        # Singleton 2: WITH RECURSIVE multi-hop relay shortest latency
        _mk_sql_task(
            tid="peb-sql-sat-recursive-relay",
            family="peb-sql-orbital-relay-dag",
            schema=s_sat,
            tables=t_sat,
            query=(
                "WITH RECURSIVE paths(node, hops, total_ms, visited) AS ("
                "  SELECT 'GS-ALPINE', 0, 0, '|GS-ALPINE|' "
                "  UNION ALL "
                "  SELECT r.dst_node, p.hops + 1, p.total_ms + r.latency_ms, p.visited || r.dst_node || '|' "
                "  FROM paths p JOIN relay_links r ON r.src_node = p.node "
                "  WHERE p.hops < 5 AND INSTR(p.visited, '|' || r.dst_node || '|') = 0"
                ") "
                "SELECT node, MIN(total_ms) AS best_ms, MIN(hops) AS min_hops, COUNT(*) AS route_cnt "
                "FROM paths WHERE hops > 0 GROUP BY node ORDER BY best_ms, node;"
            ),
            bucket="window-cte",
            pair_id=None,
            features=["with-recursive", "dag", "graph-reachability"],
            tier=5,
        ),
    ])

    # =========================================================================
    # 3. Stateful DML / Constraints / Triggers / Rollbacks (4 tasks, 1 pair + 2 singletons)
    #    Domain: Maritime Canal Locks
    # =========================================================================
    s_canal = (
        "CREATE TABLE lock_chambers (id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, "
        "water_m INTEGER NOT NULL CHECK (water_m >= 0 AND water_m <= 24));\n"
        "CREATE TABLE vessels (code TEXT PRIMARY KEY, chamber_id INTEGER NOT NULL REFERENCES lock_chambers(id), "
        "draft_m INTEGER NOT NULL);\n"
        "CREATE TABLE lock_audit (id INTEGER PRIMARY KEY AUTOINCREMENT, chamber_id INTEGER NOT NULL, "
        "old_m INTEGER NOT NULL, new_m INTEGER NOT NULL);\n"
        "CREATE TRIGGER trg_chamber_water AFTER UPDATE OF water_m ON lock_chambers\n"
        "BEGIN\n"
        "  INSERT INTO lock_audit (chamber_id, old_m, new_m) VALUES (NEW.id, OLD.water_m, NEW.water_m);\n"
        "END;"
    )
    t_canal = {
        "lock_chambers": {"columns": ["id", "name", "water_m"], "rows": [
            [1, "NORTH-UPPER", 14],
            [2, "SOUTH-LOWER", 6],
        ]},
        "vessels": {"columns": ["code", "chamber_id", "draft_m"], "rows": [
            ["MV-FJORD", 1, 9],
            ["MV-TAIGA", 2, 4],
        ]},
        "lock_audit": {"columns": ["id", "chamber_id", "old_m", "new_m"], "rows": []},
    }

    # Pair 4: SAVEPOINT rollback vs release in stateful DML with trigger
    tasks.extend([
        _mk_sql_task(
            tid="peb-sql-canal-sp-rollback",
            family="peb-sql-maritime-canal-locks",
            schema=s_canal,
            tables=t_canal,
            query=(
                "BEGIN; "
                "UPDATE lock_chambers SET water_m = water_m + 4 WHERE id = 2; "
                "SAVEPOINT sp_surge; "
                "UPDATE lock_chambers SET water_m = water_m + 8 WHERE id = 2; "
                "ROLLBACK TO sp_surge; RELEASE sp_surge; "
                "UPDATE lock_chambers SET water_m = water_m - 4 WHERE id = 1; "
                "COMMIT; "
                "SELECT id, name, water_m FROM lock_chambers ORDER BY id;"
            ),
            bucket="stateful-dml",
            pair_id="peb-sql-pair-canal-savepoint",
            features=["stateful", "transaction", "savepoint", "trigger", "causal-pair"],
            tier=4,
            world_mode="stateful",
        ),
        _mk_sql_task(
            tid="peb-sql-canal-sp-commit",
            family="peb-sql-maritime-canal-locks",
            schema=s_canal,
            tables=t_canal,
            query=(
                "BEGIN; "
                "UPDATE lock_chambers SET water_m = water_m + 4 WHERE id = 2; "
                "SAVEPOINT sp_surge; "
                "UPDATE lock_chambers SET water_m = water_m + 8 WHERE id = 2; "
                "RELEASE sp_surge; "
                "UPDATE lock_chambers SET water_m = water_m - 4 WHERE id = 1; "
                "COMMIT; "
                "SELECT id, name, water_m FROM lock_chambers ORDER BY id;"
            ),
            bucket="stateful-dml",
            pair_id="peb-sql-pair-canal-savepoint",
            features=["stateful", "transaction", "savepoint", "trigger", "causal-pair"],
            tier=4,
            world_mode="stateful",
        ),
        # Singleton 3: CHECK constraint overflow causing rollback
        _mk_sql_task(
            tid="peb-sql-canal-check-overflow",
            family="peb-sql-maritime-canal-locks",
            schema=s_canal,
            tables=t_canal,
            query=(
                "BEGIN; "
                "UPDATE lock_chambers SET water_m = water_m + 6 WHERE id = 2; "
                "UPDATE lock_chambers SET water_m = water_m + 15 WHERE id = 1; "
                "COMMIT; "
                "SELECT id, name, water_m FROM lock_chambers ORDER BY id;"
            ),
            bucket="stateful-dml",
            pair_id=None,
            features=["stateful", "check-constraint", "rollback", "trigger"],
            tier=4,
            world_mode="stateful",
        ),
        # Singleton 4: UPSERT ON CONFLICT DO UPDATE + DELETE
        _mk_sql_task(
            tid="peb-sql-canal-upsert-delete",
            family="peb-sql-maritime-canal-locks",
            schema=s_canal,
            tables=t_canal,
            query=(
                "BEGIN; "
                "INSERT INTO vessels (code, chamber_id, draft_m) VALUES ('MV-FJORD', 2, 11) "
                "ON CONFLICT(code) DO UPDATE SET chamber_id = excluded.chamber_id, draft_m = excluded.draft_m; "
                "INSERT INTO vessels (code, chamber_id, draft_m) VALUES ('MV-BALTIC', 1, 7); "
                "DELETE FROM vessels WHERE code = 'MV-TAIGA'; "
                "COMMIT; "
                "SELECT code, chamber_id, draft_m FROM vessels ORDER BY code;"
            ),
            bucket="stateful-dml",
            pair_id=None,
            features=["stateful", "upsert", "delete", "transaction"],
            tier=4,
            world_mode="stateful",
        ),
    ])

    # =========================================================================
    # 4. On-Demand db.* Batched Multi-Tool Planning (8 tasks, 2 pairs + 4 singletons)
    # =========================================================================
    # Domain A: Alpine Rail Network (5 tables, 450 rows)
    s_rail = (
        "CREATE TABLE stations (id INTEGER PRIMARY KEY, code TEXT NOT NULL, canton TEXT NOT NULL, altitude_m INTEGER NOT NULL);\n"
        "CREATE INDEX idx_station_canton ON stations(canton);\n"
        "CREATE TABLE trains (id INTEGER PRIMARY KEY, series TEXT NOT NULL, capacity INTEGER NOT NULL);\n"
        "CREATE INDEX idx_train_series ON trains(series);\n"
        "CREATE TABLE departures (id INTEGER PRIMARY KEY, station_id INTEGER NOT NULL REFERENCES stations(id), "
        "train_id INTEGER NOT NULL REFERENCES trains(id), state TEXT NOT NULL, pax INTEGER NOT NULL, slot TEXT NOT NULL);\n"
        "CREATE INDEX idx_dep_state ON departures(state);\n"
        "CREATE INDEX idx_dep_station ON departures(station_id);\n"
        "CREATE TABLE crew_rosters (id INTEGER PRIMARY KEY, departure_id INTEGER NOT NULL REFERENCES departures(id), "
        "lead TEXT NOT NULL, certified INTEGER NOT NULL);\n"
        "CREATE INDEX idx_crew_dep ON crew_rosters(departure_id);\n"
        "CREATE TABLE weather_holds (id INTEGER PRIMARY KEY, station_id INTEGER NOT NULL REFERENCES stations(id), "
        "wind_kph INTEGER NOT NULL);\n"
        "CREATE INDEX idx_wh_station ON weather_holds(station_id);"
    )
    t_rail_stations = [
        [i, f"CH{i:02d}", ["GR", "VS", "BE", "TI", "UR"][i % 5], 600 + (i * 47) % 1700]
        for i in range(1, 61)
    ]
    t_rail_trains = [
        [i, ["ICN", "RE", "GLACIER", "PANORAMA"][i % 4], 160 + (i % 5) * 40]
        for i in range(1, 41)
    ]
    t_rail_deps = []
    for i in range(1, 181):
        sid = ((i * 7) % 60) + 1
        tid = ((i * 11) % 40) + 1
        st = (
            "held" if i in (9, 44, 97, 151)
            else ("diverted" if i in (18, 63, 122, 168) else ("on_time" if i % 4 else "boarding"))
        )
        t_rail_deps.append([i, sid, tid, st, 40 + (i * 13) % 180, f"0{(i % 9) + 1}:{(i * 5) % 60:02d}"])
    t_rail_crew = [
        [i, i, f"Lead{i:03d}", 1 if i % 3 else 0]
        for i in range(1, 101)
    ]
    t_rail_wh = [
        [i, ((i * 3) % 60) + 1, 35 + (i * 9) % 85]
        for i in range(1, 71)
    ]
    t_rail = {
        "stations": {"columns": ["id", "code", "canton", "altitude_m"], "rows": t_rail_stations},
        "trains": {"columns": ["id", "series", "capacity"], "rows": t_rail_trains},
        "departures": {"columns": ["id", "station_id", "train_id", "state", "pax", "slot"], "rows": t_rail_deps},
        "crew_rosters": {"columns": ["id", "departure_id", "lead", "certified"], "rows": t_rail_crew},
        "weather_holds": {"columns": ["id", "station_id", "wind_kph"], "rows": t_rail_wh},
    }

    # Pair 5: Alpine Rail status flip ('held' vs 'diverted')
    for slug, state_val in (("held", "held"), ("diverted", "diverted")):
        tasks.append(_mk_sql_task(
            tid=f"peb-sql-od-rail-{slug}",
            family="peb-sql-od-alpine-rail",
            schema=s_rail,
            tables=t_rail,
            query=(
                "SELECT d.id, s.code, s.canton, t.series, d.pax "
                "FROM departures d JOIN stations s ON s.id = d.station_id JOIN trains t ON t.id = d.train_id "
                f"WHERE d.state = '{state_val}' ORDER BY d.id;"
            ),
            bucket="ondemand-db",
            pair_id="peb-sql-pair-od-rail-state",
            features=["ondemand-db", "batched-tool-calls", "join", "causal-pair"],
            tier=4,
            sql_mode="ondemand",
            world_mode="readonly",
            teacher_batches=[
                [
                    {"operation": "db.index_lookup", "arguments": ["departures", "idx_dep_state", {"state": state_val}]},
                    {"operation": "db.table_stats", "arguments": ["stations"]},
                    {"operation": "db.table_stats", "arguments": ["trains"]},
                ],
                [
                    {"operation": "db.index_lookup", "arguments": ["stations", "PRIMARY", {"id": {"$from_prev_values": {"table": "departures", "column": "station_id"}}}]},
                    {"operation": "db.index_lookup", "arguments": ["trains", "PRIMARY", {"id": {"$from_prev_values": {"table": "departures", "column": "train_id"}}}]},
                ],
            ],
        ))

    # 2 Alpine Rail on-demand singletons
    tasks.extend([
        _mk_sql_task(
            tid="peb-sql-od-rail-crew-left",
            family="peb-sql-od-alpine-rail",
            schema=s_rail,
            tables=t_rail,
            query=(
                "SELECT d.id, s.code, COALESCE(c.lead, 'UNASSIGNED') AS lead_name, COALESCE(c.certified, 0) AS cert "
                "FROM departures d JOIN stations s ON s.id = d.station_id "
                "LEFT JOIN crew_rosters c ON c.departure_id = d.id "
                "WHERE d.state = 'held' ORDER BY d.id;"
            ),
            bucket="ondemand-db",
            pair_id=None,
            features=["ondemand-db", "batched-tool-calls", "left-join"],
            tier=4,
            sql_mode="ondemand",
            world_mode="readonly",
            teacher_batches=[
                [
                    {"operation": "db.index_lookup", "arguments": ["departures", "idx_dep_state", {"state": "held"}]},
                    {"operation": "db.table_stats", "arguments": ["crew_rosters"]},
                ],
                [
                    {"operation": "db.index_lookup", "arguments": ["stations", "PRIMARY", {"id": {"$from_prev_values": {"table": "departures", "column": "station_id"}}}]},
                    {"operation": "db.index_lookup", "arguments": ["crew_rosters", "idx_crew_dep", {"departure_id": {"$from_prev_values": {"table": "departures", "column": "id"}}}]},
                ],
            ],
        ),
        _mk_sql_task(
            tid="peb-sql-od-rail-canton-agg",
            family="peb-sql-od-alpine-rail",
            schema=s_rail,
            tables=t_rail,
            query=(
                "SELECT s.canton, COUNT(d.id) AS diverted_cnt, SUM(d.pax) AS total_pax "
                "FROM departures d JOIN stations s ON s.id = d.station_id "
                "WHERE d.state = 'diverted' GROUP BY s.canton ORDER BY total_pax DESC, s.canton;"
            ),
            bucket="ondemand-db",
            pair_id=None,
            features=["ondemand-db", "batched-tool-calls", "group-by"],
            tier=4,
            sql_mode="ondemand",
            world_mode="readonly",
            teacher_batches=[
                [
                    {"operation": "db.index_lookup", "arguments": ["departures", "idx_dep_state", {"state": "diverted"}]},
                    {"operation": "db.table_stats", "arguments": ["stations"]},
                ],
                [
                    {"operation": "db.index_lookup", "arguments": ["stations", "PRIMARY", {"id": {"$from_prev_values": {"table": "departures", "column": "station_id"}}}]},
                ],
            ],
        ),
    ])

    # Domain B: Aquaculture Hatchery (5 tables, 420 rows)
    s_aqua = (
        "CREATE TABLE species (id INTEGER PRIMARY KEY, latin_name TEXT NOT NULL, target_temp_c INTEGER NOT NULL);\n"
        "CREATE TABLE tanks (id INTEGER PRIMARY KEY, bay TEXT NOT NULL, species_id INTEGER NOT NULL REFERENCES species(id), "
        "volume_kl INTEGER NOT NULL);\n"
        "CREATE INDEX idx_tank_bay ON tanks(bay);\n"
        "CREATE TABLE alerts (id INTEGER PRIMARY KEY, tank_id INTEGER NOT NULL REFERENCES tanks(id), "
        "severity TEXT NOT NULL, metric TEXT NOT NULL, measured_val INTEGER NOT NULL);\n"
        "CREATE INDEX idx_alert_sev ON alerts(severity);\n"
        "CREATE INDEX idx_alert_tank ON alerts(tank_id);\n"
        "CREATE TABLE feed_batches (id INTEGER PRIMARY KEY, tank_id INTEGER NOT NULL REFERENCES tanks(id), kg INTEGER NOT NULL);\n"
        "CREATE INDEX idx_feed_tank ON feed_batches(tank_id);\n"
        "CREATE TABLE biologists (id INTEGER PRIMARY KEY, bay TEXT NOT NULL, on_call TEXT NOT NULL);\n"
        "CREATE INDEX idx_bio_bay ON biologists(bay);"
    )
    t_aqua_species = [
        [1, "Salmo salar", 11],
        [2, "Oncorhynchus mykiss", 13],
        [3, "Gadus morhua", 8],
        [4, "Dicentrarchus labrax", 18],
        [5, "Sparus aurata", 19],
        [6, "Hippoglossus hippoglossus", 7],
    ]
    t_aqua_tanks = [
        [i, ["BAY-A", "BAY-B", "BAY-C", "BAY-D"][i % 4], (i % 6) + 1, 25 + (i % 5) * 15]
        for i in range(1, 65)
    ]
    t_aqua_alerts = []
    for i in range(1, 161):
        tid = ((i * 5) % 64) + 1
        sev = (
            "critical" if i in (11, 53, 107, 149)
            else ("advisory" if i in (22, 66, 119, 154) else "nominal")
        )
        met = ["dissolved_o2", "salinity_ppt", "ammonia_ppb"][i % 3]
        t_aqua_alerts.append([i, tid, sev, met, 40 + (i * 7) % 60])
    t_aqua_feed = [
        [i, ((i * 3) % 64) + 1, 10 + (i % 9) * 5]
        for i in range(1, 121)
    ]
    t_aqua_bio = [
        [1, "BAY-A", "K. Solberg"],
        [2, "BAY-B", "R. Lindqvist"],
        [3, "BAY-C", "H. Takahashi"],
        [4, "BAY-D", "M. Alvarez"],
    ]
    t_aqua = {
        "species": {"columns": ["id", "latin_name", "target_temp_c"], "rows": t_aqua_species},
        "tanks": {"columns": ["id", "bay", "species_id", "volume_kl"], "rows": t_aqua_tanks},
        "alerts": {"columns": ["id", "tank_id", "severity", "metric", "measured_val"], "rows": t_aqua_alerts},
        "feed_batches": {"columns": ["id", "tank_id", "kg"], "rows": t_aqua_feed},
        "biologists": {"columns": ["id", "bay", "on_call"], "rows": t_aqua_bio},
    }

    # Pair 6: Aquaculture severity flip ('critical' vs 'advisory')
    for slug, sev_val in (("critical", "critical"), ("advisory", "advisory")):
        tasks.append(_mk_sql_task(
            tid=f"peb-sql-od-aqua-{slug}",
            family="peb-sql-od-aquaculture",
            schema=s_aqua,
            tables=t_aqua,
            query=(
                "SELECT a.id, t.bay, sp.latin_name, a.metric, a.measured_val "
                "FROM alerts a JOIN tanks t ON t.id = a.tank_id JOIN species sp ON sp.id = t.species_id "
                f"WHERE a.severity = '{sev_val}' ORDER BY a.id;"
            ),
            bucket="ondemand-db",
            pair_id="peb-sql-pair-od-aqua-severity",
            features=["ondemand-db", "batched-tool-calls", "join", "causal-pair"],
            tier=4,
            sql_mode="ondemand",
            world_mode="readonly",
            teacher_batches=[
                [
                    {"operation": "db.index_lookup", "arguments": ["alerts", "idx_alert_sev", {"severity": sev_val}]},
                    {"operation": "db.scan_table", "arguments": ["species", 0, 20]},
                    {"operation": "db.table_stats", "arguments": ["tanks"]},
                ],
                [
                    {"operation": "db.index_lookup", "arguments": ["tanks", "PRIMARY", {"id": {"$from_prev_values": {"table": "alerts", "column": "tank_id"}}}]},
                ],
            ],
        ))

    # 2 Aquaculture on-demand singletons
    tasks.extend([
        _mk_sql_task(
            tid="peb-sql-od-aqua-oncall-join",
            family="peb-sql-od-aquaculture",
            schema=s_aqua,
            tables=t_aqua,
            query=(
                "SELECT a.id, t.bay, b.on_call, a.measured_val "
                "FROM alerts a JOIN tanks t ON t.id = a.tank_id JOIN biologists b ON b.bay = t.bay "
                "WHERE a.severity = 'critical' ORDER BY a.id;"
            ),
            bucket="ondemand-db",
            pair_id=None,
            features=["ondemand-db", "batched-tool-calls", "join"],
            tier=4,
            sql_mode="ondemand",
            world_mode="readonly",
            teacher_batches=[
                [
                    {"operation": "db.index_lookup", "arguments": ["alerts", "idx_alert_sev", {"severity": "critical"}]},
                    {"operation": "db.scan_table", "arguments": ["biologists", 0, 20]},
                ],
                [
                    {"operation": "db.index_lookup", "arguments": ["tanks", "PRIMARY", {"id": {"$from_prev_values": {"table": "alerts", "column": "tank_id"}}}]},
                ],
            ],
        ),
        _mk_sql_task(
            tid="peb-sql-od-aqua-feed-having",
            family="peb-sql-od-aquaculture",
            schema=s_aqua,
            tables=t_aqua,
            query=(
                "SELECT t.bay, COUNT(a.id) AS alert_cnt, SUM(t.volume_kl) AS affected_kl "
                "FROM alerts a JOIN tanks t ON t.id = a.tank_id "
                "WHERE a.severity = 'advisory' GROUP BY t.bay HAVING SUM(t.volume_kl) >= 40 "
                "ORDER BY affected_kl DESC, t.bay;"
            ),
            bucket="ondemand-db",
            pair_id=None,
            features=["ondemand-db", "batched-tool-calls", "group-by", "having"],
            tier=4,
            sql_mode="ondemand",
            world_mode="readonly",
            teacher_batches=[
                [
                    {"operation": "db.index_lookup", "arguments": ["alerts", "idx_alert_sev", {"severity": "advisory"}]},
                    {"operation": "db.table_stats", "arguments": ["tanks"]},
                ],
                [
                    {"operation": "db.index_lookup", "arguments": ["tanks", "PRIMARY", {"id": {"$from_prev_values": {"table": "alerts", "column": "tank_id"}}}]},
                ],
            ],
        ),
    ])

    assert len(tasks) == 20, f"Expected 20 SQL tasks, got {len(tasks)}"
    return tasks


def export_sql_track() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in build_sql_track_specs():
        exported = export_sql_example(spec, trace_format="compact", reasoning_channel="thinking")
        pair_id = (spec.get("metadata") or {}).get("pair_id")
        exported["track"] = TRACK_NAME
        exported["split"] = "test"
        exported["pair_id"] = pair_id
        exported["split_component"] = _sha256(f"{TRACK_NAME}:{exported['family']}:{exported['sourceHash']}")
        meta = dict(exported.get("metadata") or {})
        meta.update({
            "track": TRACK_NAME,
            "pair_id": pair_id,
            "benchmark": "polyglot-bench-v1",
            "bucket": (spec.get("metadata") or {}).get("bucket"),
            "language": "sql",
        })
        exported["metadata"] = meta
        rows.append(exported)
    return rows
