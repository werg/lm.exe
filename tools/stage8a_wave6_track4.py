"""Track 4: Deep 24-26 Event Multi-Actor Causal Concurrency DAGs & 6-Phase Rare-Language `<state_note>`.

6 tasks (5 train / 1 dev):
  - Subtrack 4A (3 tasks: 2 train / 1 dev, `CausalConcurrencyEnv`, `causal_concurrency_dag`):
      5-actor, 24-26 event causal DAGs combining `http.request`, dual FIFO `chan.send`/`chan.recv`,
      contended mutex handover + disjoint mutex (`lock.acquire`/`kv.set`/`lock.release`),
      2-phase synchronization barriers (`barrier.wait` phase 0 & phase 1), and atomic `fs.writeText`
      commit, with a crystal-clear `### Concurrent Reactive Workflow Specification` in every prompt.
  - Subtrack 4B (3 tasks: 3 train / 0 dev, `wave30_exec_json`, single-turn):
      6-phase deep `<state_note>` algorithmic execution tasks grounded in 3 brand-new real OSS
      rare/systems-language repos (Zig, Nim, Elixir), written to `train_single.jsonl` and audited
      with `<state_note>` checkpoints in `teacher.jsonl`.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

from stage8a_wave6_common import (
    LINEAGE,
    SOURCE_CODE_EXTS,
    TRACK4_NAME,
    clone_ephemeral_repo,
    has_bug_comment,
    normalize_repo_url,
    rss_mib,
    sanitize_upstream_text,
    sha256_text,
    slug_id,
)


def _pick_clean_excerpt(repo_dir: Path, exts: tuple[str, ...]) -> tuple[str, str]:
    cands: list[Path] = []
    for p in sorted(repo_dir.rglob("*")):
        if not p.is_file() or p.is_symlink() or ".git" in p.parts:
            continue
        if p.suffix.lower() not in exts:
            continue
        sz = p.stat().st_size
        if 300 <= sz <= 120_000:
            cands.append(p)
    cands.sort(key=lambda p: (1 if "test" in p.as_posix().lower() else 0, len(p.parts), p.as_posix()))
    for p in cands[:24]:
        txt = sanitize_upstream_text(p.read_text(encoding="utf-8", errors="ignore"))
        excerpt = "\n".join(txt.splitlines()[:32]).strip()
        if len(excerpt) >= 120 and not has_bug_comment(excerpt):
            return p.relative_to(repo_dir).as_posix(), excerpt
    raise RuntimeError(f"No clean source excerpt found in {repo_dir} for {exts}")


def _fmt_causal_turn(evs: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for ev in evs:
        payload = {
            "name": ev["operation"],
            "arguments": {
                "actor": ev["actor"],
                "arguments": ev["arguments"],
            },
        }
        blocks.append(f"<tool_call>\n{json.dumps(payload, separators=(',', ':'))}\n</tool_call>")
    return "\n".join(blocks)


# =============================================================================
# Subtrack 4A (3 tasks: 2 train / 1 dev): Deep 24-26 Event 5-Actor Causal DAGs
# =============================================================================

CAUSAL_SPECS = [
    {
        "slug": "hashicorp/memberlist",
        "lic": "MPL-2.0",
        "split": "train",
        "lang": "go",
        "exts": (".go",),
        "protocol": "SWIM Gossip & Membership Quorum",
        "seed": 61,
        "ch_a": "gossip_a",
        "ch_b": "gossip_b",
        "bus_lock": "quorum_lock",
        "aux_lock": "epoch_lock",
        "barrier": "quorum_sync",
        "http_a": "https://cluster.internal/seeds/a",
        "http_b": "https://cluster.internal/seeds/b",
        "http_vals": (17, 23),
        "a_vals": (14, 28),
        "b_vals": (19, 31),
        "bus1_val": 100,
        "aux_val": 45,
        "report_path": "/var/state/memberlist_quorum_61.json",
        "extra_audit_commit": False,
    },
    {
        "slug": "zesterer/flume",
        "lic": "Apache-2.0",
        "split": "train",
        "lang": "rust",
        "exts": (".rs",),
        "protocol": "MPMC Channel Broker & Ledger Sync",
        "seed": 73,
        "ch_a": "tx_lane_a",
        "ch_b": "tx_lane_b",
        "bus_lock": "ledger_lock",
        "aux_lock": "metrics_lock",
        "barrier": "broker_epoch",
        "http_a": "https://broker.internal/config/lane_a",
        "http_b": "https://broker.internal/config/lane_b",
        "http_vals": (29, 37),
        "a_vals": (22, 41),
        "b_vals": (18, 27),
        "bus1_val": 250,
        "aux_val": 64,
        "report_path": "/var/state/flume_ledger_73.json",
        "extra_audit_commit": True,  # 26 events!
    },
    {
        "slug": "mochi-mqtt/server",
        "lic": "MIT",
        "split": "dev",
        "lang": "go",
        "exts": (".go",),
        "protocol": "MQTT Pub/Sub Fan-In & Retained Snapshot",
        "seed": 89,
        "ch_a": "topic_in_a",
        "ch_b": "topic_in_b",
        "bus_lock": "retain_lock",
        "aux_lock": "session_lock",
        "barrier": "broker_snap",
        "http_a": "https://mqtt.internal/acl/tenant_a",
        "http_b": "https://mqtt.internal/acl/tenant_b",
        "http_vals": (13, 31),
        "a_vals": (35, 15),
        "b_vals": (24, 26),
        "bus1_val": 180,
        "aux_val": 52,
        "report_path": "/var/state/mqtt_snapshot_89.json",
        "extra_audit_commit": False,
    },
]


def _mine_track4a_causal(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for idx, sp in enumerate(CAUSAL_SPECS, 1):
        slug = sp["slug"]
        with clone_ephemeral_repo(slug, sp["lic"], out_dir, used_repos) as (rdir, prov, _lic_txt):
            rel_file, excerpt = _pick_clean_excerpt(rdir, sp["exts"])
            seed = sp["seed"]
            ch_a, ch_b = sp["ch_a"], sp["ch_b"]
            bus_lock, aux_lock = sp["bus_lock"], sp["aux_lock"]
            bar = sp["barrier"]
            ha_val, hb_val = sp["http_vals"]
            a1, a2 = sp["a_vals"]
            b1, b2 = sp["b_vals"]
            sum_a = a1 + a2
            sum_b = b1 + b2
            http_sum = ha_val + hb_val
            bus1_val = sp["bus1_val"]
            aux_val = sp["aux_val"]
            bus2_val = bus1_val + http_sum + sum_a + sum_b
            grand_total = bus2_val + aux_val

            kv_bus = f"{bus_lock}/reg_{seed}"
            kv_aux = f"{aux_lock}/cal_{seed}"
            kv_audit = f"audit/digest_{seed}"
            report_path = sp["report_path"]
            report_obj = {
                "http_sum": http_sum,
                "ch_a_sum": sum_a,
                "ch_b_sum": sum_b,
                "bus_final": bus2_val,
                "aux_final": aux_val,
                "grand_total": grand_total,
            }
            report_json = json.dumps(report_obj, separators=(",", ":"))

            # 5 distinct actors: ingest_a, ingest_b, worker_a, worker_b, coordinator
            # 24 events (or 26 events with extra_audit_commit=True)
            events: list[dict[str, Any]] = [
                # Turn 1: Parallel HTTP upstream fetches + initial primary bus_lock acquire
                {"id": "http_a", "operation": "http.request", "actor": "ingest_a", "arguments": ["GET", sp["http_a"]], "result": {"status": 200, "body": {"weight": ha_val}}},
                {"id": "http_b", "operation": "http.request", "actor": "ingest_b", "arguments": ["GET", sp["http_b"]], "result": {"status": 200, "body": {"weight": hb_val}}},
                {"id": "bus1_acq", "operation": "lock.acquire", "actor": "worker_a", "lock": bus_lock, "lock_op": "acquire", "critical_section": "cs_bus1", "arguments": [{"lock": bus_lock}], "result": {"acquired": True}},

                # Turn 2: Parallel first FIFO sends (causally after HTTP fetches) + guarded bus1 write
                {"id": "sa1", "operation": "chan.send", "actor": "ingest_a", "channel": ch_a, "chan_op": "send", "message_id": f"fa1_{seed}", "arguments": [{"channel": ch_a, "message_id": f"fa1_{seed}", "value": a1}], "result": {"ok": True}},
                {"id": "sb1", "operation": "chan.send", "actor": "ingest_b", "channel": ch_b, "chan_op": "send", "message_id": f"fb1_{seed}", "arguments": [{"channel": ch_b, "message_id": f"fb1_{seed}", "value": b1}], "result": {"ok": True}},
                {"id": "bus1_wr", "operation": "kv.set", "actor": "worker_a", "lock": bus_lock, "lock_op": "inside", "critical_section": "cs_bus1", "arguments": [kv_bus, bus1_val], "result": {"ok": True}},

                # Turn 3: Parallel second FIFO sends + first FIFO receives + bus1 release
                {"id": "sa2", "operation": "chan.send", "actor": "ingest_a", "channel": ch_a, "chan_op": "send", "message_id": f"fa2_{seed}", "arguments": [{"channel": ch_a, "message_id": f"fa2_{seed}", "value": a2}], "result": {"ok": True}},
                {"id": "sb2", "operation": "chan.send", "actor": "ingest_b", "channel": ch_b, "chan_op": "send", "message_id": f"fb2_{seed}", "arguments": [{"channel": ch_b, "message_id": f"fb2_{seed}", "value": b2}], "result": {"ok": True}},
                {"id": "ra1", "operation": "chan.recv", "actor": "worker_a", "channel": ch_a, "chan_op": "recv", "message_id": f"fa1_{seed}", "arguments": [{"channel": ch_a, "message_id": f"fa1_{seed}"}], "result": {"message_id": f"fa1_{seed}", "value": a1}},
                {"id": "rb1", "operation": "chan.recv", "actor": "worker_b", "channel": ch_b, "chan_op": "recv", "message_id": f"fb1_{seed}", "arguments": [{"channel": ch_b, "message_id": f"fb1_{seed}"}], "result": {"message_id": f"fb1_{seed}", "value": b1}},
                {"id": "bus1_rel", "operation": "lock.release", "actor": "worker_a", "lock": bus_lock, "lock_op": "release", "critical_section": "cs_bus1", "arguments": [{"lock": bus_lock}], "result": {"released": True}},

                # Turn 4: Parallel second FIFO receives
                {"id": "ra2", "operation": "chan.recv", "actor": "worker_a", "channel": ch_a, "chan_op": "recv", "message_id": f"fa2_{seed}", "arguments": [{"channel": ch_a, "message_id": f"fa2_{seed}"}], "result": {"message_id": f"fa2_{seed}", "value": a2}},
                {"id": "rb2", "operation": "chan.recv", "actor": "worker_b", "channel": ch_b, "chan_op": "recv", "message_id": f"fb2_{seed}", "arguments": [{"channel": ch_b, "message_id": f"fb2_{seed}"}], "result": {"message_id": f"fb2_{seed}", "value": b2}},

                # Turn 5: Epoch-0 Barrier
                {"id": "bar0_a", "operation": "barrier.wait", "actor": "worker_a", "barrier": bar, "phase": 0, "arguments": [{"barrier": bar, "phase": 0}], "result": {"barrier": bar, "phase": 0, "released": True}},
                {"id": "bar0_b", "operation": "barrier.wait", "actor": "worker_b", "barrier": bar, "phase": 0, "arguments": [{"barrier": bar, "phase": 0}], "result": {"barrier": bar, "phase": 0, "released": True}},

                # Turn 6: Contended bus_lock handover (coordinator) in parallel with disjoint aux_lock (worker_b)
                {"id": "bus2_acq", "operation": "lock.acquire", "actor": "coordinator", "lock": bus_lock, "lock_op": "acquire", "critical_section": "cs_bus2", "arguments": [{"lock": bus_lock}], "result": {"acquired": True}},
                {"id": "aux_acq", "operation": "lock.acquire", "actor": "worker_b", "lock": aux_lock, "lock_op": "acquire", "critical_section": "cs_aux", "arguments": [{"lock": aux_lock}], "result": {"acquired": True}},

                # Turn 7: Guarded KV writes under both locks in parallel
                {"id": "bus2_wr", "operation": "kv.set", "actor": "coordinator", "lock": bus_lock, "lock_op": "inside", "critical_section": "cs_bus2", "arguments": [kv_bus, bus2_val], "result": {"ok": True}},
                {"id": "aux_wr", "operation": "kv.set", "actor": "worker_b", "lock": aux_lock, "lock_op": "inside", "critical_section": "cs_aux", "arguments": [kv_aux, aux_val], "result": {"ok": True}},

                # Turn 8: Release both locks in parallel
                {"id": "bus2_rel", "operation": "lock.release", "actor": "coordinator", "lock": bus_lock, "lock_op": "release", "critical_section": "cs_bus2", "arguments": [{"lock": bus_lock}], "result": {"released": True}},
                {"id": "aux_rel", "operation": "lock.release", "actor": "worker_b", "lock": aux_lock, "lock_op": "release", "critical_section": "cs_aux", "arguments": [{"lock": aux_lock}], "result": {"released": True}},

                # Turn 9: Epoch-1 Barrier
                {"id": "bar1_a", "operation": "barrier.wait", "actor": "coordinator", "barrier": bar, "phase": 1, "arguments": [{"barrier": bar, "phase": 1}], "result": {"barrier": bar, "phase": 1, "released": True}},
                {"id": "bar1_b", "operation": "barrier.wait", "actor": "worker_b", "barrier": bar, "phase": 1, "arguments": [{"barrier": bar, "phase": 1}], "result": {"barrier": bar, "phase": 1, "released": True}},

                # Turn 10: Final atomic FS commit
                {"id": "commit_fs", "operation": "fs.writeText", "actor": "coordinator", "arguments": [report_path, report_json], "result": {"ok": True}},
            ]

            happens_before: list[dict[str, str]] = [
                {"from": "http_a", "to": "sa1", "kind": "data_dep"},
                {"from": "http_b", "to": "sb1", "kind": "data_dep"},
                {"from": "sa1", "to": "sa2", "kind": "fifo"},
                {"from": "sb1", "to": "sb2", "kind": "fifo"},
                {"from": "sa1", "to": "ra1", "kind": "chan"},
                {"from": "sb1", "to": "rb1", "kind": "chan"},
                {"from": "sa2", "to": "ra2", "kind": "chan"},
                {"from": "sb2", "to": "rb2", "kind": "chan"},
                {"from": "ra1", "to": "ra2", "kind": "fifo"},
                {"from": "rb1", "to": "rb2", "kind": "fifo"},
                {"from": "bus1_acq", "to": "bus1_wr", "kind": "cs_order"},
                {"from": "bus1_wr", "to": "bus1_rel", "kind": "cs_order"},
                {"from": "ra2", "to": "bar0_a", "kind": "barrier_in"},
                {"from": "bus1_rel", "to": "bar0_a", "kind": "barrier_in"},
                {"from": "rb2", "to": "bar0_b", "kind": "barrier_in"},
                {"from": "bar0_a", "to": "bus2_acq", "kind": "barrier_out"},
                {"from": "bar0_b", "to": "bus2_acq", "kind": "barrier_out"},
                {"from": "bar0_a", "to": "aux_acq", "kind": "barrier_out"},
                {"from": "bar0_b", "to": "aux_acq", "kind": "barrier_out"},
                {"from": "bus1_rel", "to": "bus2_acq", "kind": "mutex_handover"},
                {"from": "bus2_acq", "to": "bus2_wr", "kind": "cs_order"},
                {"from": "bus2_wr", "to": "bus2_rel", "kind": "cs_order"},
                {"from": "aux_acq", "to": "aux_wr", "kind": "cs_order"},
                {"from": "aux_wr", "to": "aux_rel", "kind": "cs_order"},
                {"from": "bus2_rel", "to": "bar1_a", "kind": "barrier_in"},
                {"from": "aux_rel", "to": "bar1_b", "kind": "barrier_in"},
                {"from": "bar1_a", "to": "commit_fs", "kind": "barrier_out"},
                {"from": "bar1_b", "to": "commit_fs", "kind": "barrier_out"},
            ]

            critical_sections = [
                {"cs_id": "cs_bus1", "lock": bus_lock, "actor": "worker_a", "acquire_id": "bus1_acq", "release_id": "bus1_rel", "inner_ids": ["bus1_wr"]},
                {"cs_id": "cs_bus2", "lock": bus_lock, "actor": "coordinator", "acquire_id": "bus2_acq", "release_id": "bus2_rel", "inner_ids": ["bus2_wr"]},
                {"cs_id": "cs_aux", "lock": aux_lock, "actor": "worker_b", "acquire_id": "aux_acq", "release_id": "aux_rel", "inner_ids": ["aux_wr"]},
            ]

            expected_world_state: dict[str, Any] = {
                "kv": {kv_bus: bus2_val, kv_aux: aux_val},
                "fs": {report_path: report_json},
            }

            turn_groups: list[tuple[str, list[str]]] = [
                ("Phase 0 step 1: batch both upstream HTTP GET requests (`ingest_a`, `ingest_b`) with acquiring primary mutex (`worker_a`).", ["http_a", "http_b", "bus1_acq"]),
                ("Phase 0 step 2: send first FIFO frames on both channels in parallel with writing the initial primary bus KV register.", ["sa1", "sb1", "bus1_wr"]),
                ("Phase 0 step 3: send second FIFO frames, receive first FIFO frames on both channels, and release the primary mutex in parallel.", ["sa2", "sb2", "ra1", "rb1", "bus1_rel"]),
                ("Phase 0 step 4: receive the remaining second FIFO frames on both channels in parallel.", ["ra2", "rb2"]),
                ("Barrier 0: all Phase-0 HTTP fetches, FIFO drains, and primary lock release are complete; synchronize `worker_a` and `worker_b` at phase 0.", ["bar0_a", "bar0_b"]),
                ("Phase 1 step 1 (post-Barrier 0): acquire contended primary mutex (`coordinator`) in parallel with acquiring disjoint auxiliary mutex (`worker_b`).", ["bus2_acq", "aux_acq"]),
                ("Phase 1 step 2: write the aggregated primary register and auxiliary register in parallel.", ["bus2_wr", "aux_wr"]),
                ("Phase 1 step 3: release both Phase-1 mutexes in parallel.", ["bus2_rel", "aux_rel"]),
                ("Barrier 1: synchronize `coordinator` and `worker_b` at phase 1 before final commits.", ["bar1_a", "bar1_b"]),
            ]

            extra_spec_line = ""
            if sp["extra_audit_commit"]:
                events.extend([
                    {"id": "commit_kv", "operation": "kv.set", "actor": "worker_a", "arguments": [kv_audit, grand_total], "result": {"ok": True}},
                    {"id": "audit_http", "operation": "http.request", "actor": "ingest_a", "arguments": ["POST", "https://broker.internal/audit/ack", {"grand_total": grand_total}], "result": {"status": 202, "ok": True}},
                ])
                happens_before.extend([
                    {"from": "bar1_a", "to": "commit_kv", "kind": "barrier_out"},
                    {"from": "bar1_b", "to": "commit_kv", "kind": "barrier_out"},
                    {"from": "commit_fs", "to": "audit_http", "kind": "data_dep"},
                    {"from": "commit_kv", "to": "audit_http", "kind": "data_dep"},
                ])
                expected_world_state["kv"][kv_audit] = grand_total
                turn_groups.append(("Phase 2 step 1: commit final JSON snapshot (`coordinator`) and audit KV digest (`worker_a`) in parallel.", ["commit_fs", "commit_kv"]))
                turn_groups.append(("Phase 2 step 2: notify audit endpoint via `http.request` POST strictly after both commits succeed.", ["audit_http"]))
                extra_spec_line = (
                    f"  - Concurrently with `fs.writeText`, `worker_a` writes `kv.set(\"{kv_audit}\", {grand_total})`.\n"
                    f"  - Strictly AFTER both `fs.writeText` and `kv.set(\"{kv_audit}\", ...)` complete, `ingest_a` calls "
                    f"`http.request(\"POST\", \"https://broker.internal/audit/ack\", {{\"grand_total\": {grand_total}}})`.\n"
                )
            else:
                turn_groups.append(("Phase 2 commit: Barrier 1 released; `coordinator` atomically writes final JSON snapshot.", ["commit_fs"]))

            tid = f"s8w6_t4a_causal_{idx:02d}_{sp['lang']}_{slug_id(slug)}"
            dag_obj = {
                "events": events,
                "happens_before": happens_before,
                "critical_sections": critical_sections,
                "auto_infer": True,
                "fifo_channels": True,
            }
            prompt = (
                f"Execute the multi-actor {sp['protocol']} concurrent reactive pipeline grounded in real OSS "
                f"`{slug}` ({prov['license']}, commit `{prov['revision'][:12]}`).\n"
                f"### Upstream `{slug}/{rel_file}` excerpt\n"
                f"```\n{excerpt}\n```\n"
                f"### Concurrent Reactive Workflow Specification\n"
                f"5 actors (`ingest_a`, `ingest_b`, `worker_a`, `worker_b`, `coordinator`), {len(events)} causal events, 2 synchronization barriers, dual FIFO channels, HTTP fetches, contended+disjoint mutexes, and atomic final commits:\n"
                f"- **Phase 0 (parallel HTTP fetches + dual FIFO channels + initial mutex)**:\n"
                f"  - `ingest_a` calls `http.request(\"GET\", \"{sp['http_a']}\")` (returns weight `{ha_val}`); `ingest_b` calls `http.request(\"GET\", \"{sp['http_b']}\")` (returns weight `{hb_val}`).\n"
                f"  - After `ingest_a` completes its GET, on FIFO channel `{ch_a}`: `ingest_a` sends `{{\"channel\": \"{ch_a}\", \"message_id\": \"fa1_{seed}\", \"value\": {a1}}}` then `fa2_{seed}` (`value={a2}`); `worker_a` receives `fa1_{seed}` then `fa2_{seed}`.\n"
                f"  - After `ingest_b` completes its GET, on FIFO channel `{ch_b}`: `ingest_b` sends `{{\"channel\": \"{ch_b}\", \"message_id\": \"fb1_{seed}\", \"value\": {b1}}}` then `fb2_{seed}` (`value={b2}`); `worker_b` receives `fb1_{seed}` then `fb2_{seed}`.\n"
                f"  - Concurrently, `worker_a` acquires `{bus_lock}` (`{{\"lock\": \"{bus_lock}\"}}`), writes `kv.set(\"{kv_bus}\", {bus1_val})`, and releases `{bus_lock}`.\n"
                f"- **Barrier 0 (parallel)**: strictly AFTER `worker_a` finishes receiving `fa2_{seed}` and releasing `{bus_lock}` AND `worker_b` finishes receiving `fb2_{seed}`, BOTH `worker_a` and `worker_b` call `barrier.wait` with `{{\"barrier\": \"{bar}\", \"phase\": 0}}`.\n"
                f"- **Phase 1 (parallel contended handover + disjoint mutex, strictly after Barrier 0)**:\n"
                f"  - `coordinator` acquires `{bus_lock}`, writes `kv.set(\"{kv_bus}\", {bus2_val})` (`{bus1_val} + http_sum({http_sum}) + sum_a({sum_a}) + sum_b({sum_b})`), and releases `{bus_lock}`.\n"
                f"  - Concurrently, `worker_b` acquires disjoint `{aux_lock}`, writes `kv.set(\"{kv_aux}\", {aux_val})`, and releases `{aux_lock}`.\n"
                f"- **Barrier 1 (parallel)**: strictly AFTER both `{bus_lock}` and `{aux_lock}` are released, BOTH `coordinator` and `worker_b` call `barrier.wait` with `{{\"barrier\": \"{bar}\", \"phase\": 1}}`.\n"
                f"- **Phase 2 (atomic final commit, strictly after Barrier 1)**:\n"
                f"  - `coordinator` writes `fs.writeText(\"{report_path}\", '{report_json}')`.\n"
                f"{extra_spec_line}"
                f"- Batch independent operations in parallel per turn (`require_parallel_calls=true`), passing `{{\"actor\": \"<actor>\", \"arguments\": [...]}}` inside each `<tool_call>` JSON.\n"
                f"- Final response (with NO `<tool_call>`): compact JSON `{{\"return_value\": {report_json}, \"final_world_state\": {json.dumps(expected_world_state, separators=(',', ':'))}}}`."
            )

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": sp["split"],
                "track": TRACK4_NAME,
                "subtrack": f"deep_causal_{sp['lang']}_{len(events)}ev",
                "operator": "causal_concurrency_exec",
                "engine_family": f"causal_dag_deep_{sp['lang']}",
                "env_type": "CausalConcurrencyEnv",
                "lineage": LINEAGE,
                "language": sp["lang"],
                "source_language": sp["lang"],
                "oss_repo": prov["slug"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "upstream_source_files": prov["upstream_source_files"],
                "provenance": [prov],
                "sourceHash": sha256_text(json.dumps(dag_obj, sort_keys=True)),
                "taskHash": sha256_text(f"{tid}:{prompt}"),
                "prompt": prompt,
                "verifier": {
                    "kind": "causal_concurrency_dag",
                    "require_parallel_calls": True,
                    "causal_dag": dag_obj,
                    "expected_return": report_obj,
                    "expected_world_state": expected_world_state,
                },
            }

            ev_by_id = {e["id"]: e for e in events}
            gold_plan: list[dict[str, Any]] = [
                {"thinking": th, "raw_text": _fmt_causal_turn([ev_by_id[eid] for eid in eids])}
                for th, eids in turn_groups
            ]
            final_payload = json.dumps({"return_value": report_obj, "final_world_state": expected_world_state}, separators=(",", ":"))
            gold_plan.append({
                "thinking": f"All {len(events)} causal events across 5 actors, HTTP fetches, dual FIFO channels, contended+disjoint mutexes, 2 barriers, and final commits succeeded. Emitting final JSON.",
                "raw_text": final_payload,
            })
            neg_plan = [
                {"thinking": "Negative control: prematurely acquire post-barrier contended mutex.", "raw_text": _fmt_causal_turn([ev_by_id["bus2_acq"]])},
                {"thinking": "Negative control final submission.", "raw_text": final_payload},
            ]

            used_repos.add(normalize_repo_url(slug))
            recs.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
            print(f"  [T4A {idx:02d}/03] {sp['split']:5s} {sp['lang']:5s} {tid:48s} events={len(events)} turns={len(gold_plan)} RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()
    return recs


# =============================================================================
# Subtrack 4B (3 tasks: 3 train / 0 dev): 6-Phase Deep `<state_note>` Single-Turn
# =============================================================================

STATE_NOTE_SPECS = [
    ("mitchellh/libxev", "MIT", "zig", (".zig",), "io_ring_vm", 701),
    ("treeform/jsony", "MIT", "nim", (".nim",), "parser_tape_vm", 733),
    ("michalmuskala/jason", "Apache-2.0", "elixir", (".ex", ".exs"), "codec_frame_vm", 769),
]


def _build_6phase_problem(seed: int, mode: str) -> tuple[str, dict[str, Any], str]:
    """Build deterministic 6-phase stateful execution problem + verified `<state_note>` reasoning chain."""
    # Phase 1: Initial 6 integer registers
    regs = [((seed * 19 + i * 31) % 97) - 35 for i in range(6)]
    op_names = ("ADD", "SUB", "MUL_MOD", "XOR_ROT", "SWAP", "ACC_SHIFT")
    ops_spec = []
    for step in range(20):
        op = op_names[(step * 5 + seed) % len(op_names)]
        a = (step + seed) % 6
        b = (step * 3 + seed + 1) % 6
        imm = ((step * 11 + seed * 7) % 23) + 1
        ops_spec.append((op, a, b, imm))

    # Phase 2: 20-step Register VM (snapshots after steps 05, 10, 15, 20)
    r = list(regs)
    checkpoints: list[list[int]] = []
    for idx, (op, a, b, imm) in enumerate(ops_spec, 1):
        if op == "ADD":
            r[a] = (r[a] + r[b] + imm) % 1009
        elif op == "SUB":
            r[a] = (r[a] - r[b] - imm) % 1009
        elif op == "MUL_MOD":
            r[a] = (r[a] * ((imm % 7) + 2) + r[b]) % 1009
        elif op == "XOR_ROT":
            r[a] = ((r[a] ^ (r[b] + imm)) + 13) % 1009
        elif op == "SWAP":
            r[a], r[b] = r[b], (r[a] + imm) % 1009
        elif op == "ACC_SHIFT":
            r[a] = ((r[a] * 3) - r[b] + imm) % 1009
        if idx in (5, 10, 15, 20):
            checkpoints.append(list(r))

    # Phase 3: 6-node directed weighted shortest-path relaxation
    edges = [(i, (i + 1) % 6, (r[i] % 19) + 1) for i in range(6)] + [
        (i, (i + 2) % 6, (r[(i + 3) % 6] % 23) + 2) for i in range(6)
    ]
    dist = [0, 999999, 999999, 999999, 999999, 999999]
    for _ in range(5):
        for u, v, w in edges:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w

    # Phase 4: Width-3 sliding-window max-sum & total window sum mod 10007 over combined = final_regs + shortest_dists
    combined = r + dist
    win_sums = [combined[i] + combined[i + 1] + combined[i + 2] for i in range(len(combined) - 2)]
    win_max = max(win_sums)
    win_sum_mod = sum(win_sums) % 10007

    # Phase 5: Polynomial rolling hash (mod 1000003) & 16-bit XOR parity over combined + [win_max, win_sum_mod]
    ext = combined + [win_max, win_sum_mod]
    poly = 0
    for i, val in enumerate(ext):
        poly = (poly * 37 + (val % 1009) + (i + 1)) % 1000003
    parity_xor = 0
    for val in ext:
        parity_xor ^= (val & 0xFFFF)

    # Phase 6: Final canonical JSON
    expected = {
        "phase2_checkpoints": checkpoints,
        "final_regs": r,
        "shortest_dists": dist,
        "win_max": win_max,
        "win_sum_mod": win_sum_mod,
        "poly_hash": poly,
        "parity_xor": parity_xor,
    }
    prog_lines = [f"  {i+1:02d}. {op} r[{a}], r[{b}], imm={imm}" for i, (op, a, b, imm) in enumerate(ops_spec)]
    spec_text = (
        f"### Multi-Phase Stateful Execution Spec (`{mode}`, 6 chained phases — emit `<state_note>` between phases)\n"
        f"- **Phase 1 (Initial State)**: 6 integer registers `r[0..5] = {regs}` (all register arithmetic is Python modulo `1009`, non-negative in `[0, 1008]`).\n"
        f"- **Phase 2 (20-Step Register VM — record snapshots after steps 05, 10, 15, 20)**:\n"
        "  Semantics:\n"
        "  - `ADD r[a], r[b], imm`: `r[a] = (r[a] + r[b] + imm) % 1009`\n"
        "  - `SUB r[a], r[b], imm`: `r[a] = (r[a] - r[b] - imm) % 1009`\n"
        "  - `MUL_MOD r[a], r[b], imm`: `r[a] = (r[a] * ((imm % 7) + 2) + r[b]) % 1009`\n"
        "  - `XOR_ROT r[a], r[b], imm`: `r[a] = ((r[a] ^ (r[b] + imm)) + 13) % 1009`\n"
        "  - `SWAP r[a], r[b], imm`: simultaneously `r[a], r[b] = r[b], (r[a] + imm) % 1009`\n"
        "  - `ACC_SHIFT r[a], r[b], imm`: `r[a] = ((r[a] * 3) - r[b] + imm) % 1009`\n"
        "  Program:\n" + "\n".join(prog_lines) + "\n"
        "- **Phase 3 (Shortest-Path Relaxation on 6-Node Graph derived from `final_regs`)**:\n"
        "  Directed edges for `i in 0..5`: `i -> (i+1)%6` with weight `(r[i] % 19) + 1`, and `i -> (i+2)%6` with weight `(r[(i+3)%6] % 23) + 2`.\n"
        "  Compute shortest path distances `dist[0..5]` from node `0` (`dist[0] = 0`).\n"
        "- **Phase 4 (Width-3 Sliding-Window Reduction over `combined = final_regs + shortest_dists`)**:\n"
        "  For `i in 0..len(combined)-3`: `w[i] = combined[i] + combined[i+1] + combined[i+2]`. Compute `win_max = max(w)` and `win_sum_mod = sum(w) % 10007`.\n"
        "- **Phase 5 (Hash & Parity Fold over `ext = combined + [win_max, win_sum_mod]`)**:\n"
        "  Initialize `poly = 0`, for `i, val in enumerate(ext)`: `poly = (poly * 37 + (val % 1009) + (i + 1)) % 1000003`.\n"
        "  `parity_xor = XOR over (val & 0xFFFF) for val in ext`.\n"
        "- **Phase 6 (Final Output)**: Return ONLY a single JSON object with keys `phase2_checkpoints`, `final_regs`, `shortest_dists`, `win_max`, `win_sum_mod`, `poly_hash`, `parity_xor`."
    )

    teacher_thinking = (
        f"Phase 1 initialized registers r={regs}.\n"
        f"<state_note>phase=2_step05 r={checkpoints[0]}</state_note>\n"
        f"Executed steps 06..10 modulo 1009.\n"
        f"<state_note>phase=2_step10 r={checkpoints[1]}</state_note>\n"
        f"Executed steps 11..15 modulo 1009.\n"
        f"<state_note>phase=2_step15 r={checkpoints[2]}</state_note>\n"
        f"Executed steps 16..20 modulo 1009 yielding final_regs={checkpoints[3]}.\n"
        f"<state_note>phase=3_shortest_paths edges={edges[:6]} dist={dist}</state_note>\n"
        f"Phase 4 sliding window width-3 over 12 elements gives win_max={win_max}, win_sum_mod={win_sum_mod}.\n"
        f"<state_note>phase=4_5 win_max={win_max} win_sum_mod={win_sum_mod} poly_hash={poly} parity_xor={parity_xor}</state_note>\n"
        "Phase 6 emitting exact canonical JSON object."
    )
    return spec_text, expected, teacher_thinking


def _mine_track4b_state_note(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for idx, (slug, lic, lang, exts, mode, seed) in enumerate(STATE_NOTE_SPECS, 1):
        with clone_ephemeral_repo(slug, lic, out_dir, used_repos) as (rdir, prov, _lic_txt):
            rel_file, excerpt = _pick_clean_excerpt(rdir, exts)
            spec_text, expected, teacher_thinking = _build_6phase_problem(seed, mode)
            tid = f"s8w6_t4b_sn6_{idx:02d}_{lang}_{slug_id(slug)}"
            user_prompt = (
                f"6-Phase Deep Stateful Algorithmic Execution grounded in real-OSS `{slug}` "
                f"({prov['license']}, commit `{prov['revision'][:10]}`, language `{lang}`).\n"
                f"### Upstream `{slug}/{rel_file}` excerpt\n"
                f"```{lang}\n{excerpt}\n```\n\n"
                f"{spec_text}\n"
            )
            sys_prompt = (
                "You are a precise long-horizon algorithmic execution engine. "
                "Work phase-by-phase across all 6 phases, emitting compact `<state_note>...</state_note>` checkpoints "
                "between phases, and end with ONLY the exact final JSON object."
            )
            gold_json = json.dumps(expected, separators=(",", ":"))
            neg_obj = {**expected, "poly_hash": (expected["poly_hash"] + 1) % 1000003}
            neg_json = json.dumps(neg_obj, separators=(",", ":"))

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": "train",
                "track": TRACK4_NAME,
                "subtrack": f"deep_state_note_6phase_{lang}",
                "operator": "deep_state_note_multiphase_exec",
                "engine_family": f"state_note_6phase_{lang}",
                "env_type": "SingleTurnExecJson",
                "lineage": LINEAGE,
                "language": lang,
                "source_language": lang,
                "oss_repo": prov["slug"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "upstream_source_files": prov["upstream_source_files"],
                "provenance": [prov],
                "target_state_note_segments": "5-6",
                "prompt": user_prompt,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": gold_json},
                ],
                "verifier": {
                    "kind": "wave30_exec_json",
                    "language": lang,
                    "expectedOutput": expected,
                    "float_tol": 1e-9,
                },
            }
            teacher_messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": teacher_thinking},
                        {"type": "text", "text": gold_json},
                    ],
                },
            ]
            used_repos.add(normalize_repo_url(slug))
            recs.append({
                "row": row,
                "gold_json": gold_json,
                "neg_json": neg_json,
                "teacher_messages": teacher_messages,
            })
            print(f"  [T4B {idx:02d}/03] train {lang:6s} {tid:48s} (poly={expected['poly_hash']}) RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()
    return recs


def mine_track4(used_repos: set[str], out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    return _mine_track4a_causal(used_repos, out_dir), _mine_track4b_state_note(used_repos, out_dir)
