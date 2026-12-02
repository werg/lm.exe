#!/usr/bin/env python3
"""Track 47C — Live etcd Watch Resume, Compaction (`ErrCompacted`) & Lease/CAS Recovery (22 train + 6 eval = 28 rows).

Spins up ephemeral local `etcd v3.5.17` nodes (random free client & peer ports, guaranteed
teardown) and executes real MVCC `put`, `del`, `compact`, `lease grant`, `txn` (CAS), and
`watch` operations via `etcdctl`.

Two core distributed coordination recovery modes:
  1. Watch Cursor Resume vs. `ErrCompacted` Snapshot Rebuild:
     - `watch_resume_clean`: `rev_last + 1 >= compact_revision` -> resume live watch cleanly
       from `rev_last + 1`, applying PUT and DELETE events to `local_view.json`.
     - `compacted_snapshot_rebuild`: `rev_last + 1 < compact_revision` -> handle live
       `etcdserver: mvcc: required revision has been compacted` (`ErrCompacted`), take a
       linearizable snapshot at `header_revision`, rebuild `restored_view.json` with zero
       missed or ghost keys, and advance cursor to `snap_rev + 1`.
  2. Lease Expiry & CAS (`ModRevision`) Conflict Recovery:
     - `cas_yield_new_holder`: incumbent node holds fresh lease at higher `ModRevision` ->
       atomic `etcdctl txn` CAS fails safely; yield without clobbering incumbent!
     - `cas_acquire_or_renew`: key vacant (`create(k)="0"`) or matches `expected_mod_revision` ->
       grant lease + atomic `etcdctl txn` CAS acquires/updates key cleanly!

Strict family-level AND repository-level holdouts between train (4 repos) and eval (2 repos).
"""

from __future__ import annotations

import base64
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from tinker_multilang.capture_v3 import (
    AttemptLedger,
    grade_attempt_idempotency,
    grade_visibility_predicates,
)
from wave47_common import (
    TRACK_47C,
    base_env,
    ephemeral_etcd_server,
    extract_json_block,
    format_json_gold,
    get_gold_text,
    harvest_oss_excerpt,
    make_base_row,
    make_unified_diff,
    venv_python,
)

VERIFIER_KIND_47C = "wave47c_etcd_watch_compaction_cas"

SYSTEM_PROMPT_47C = (
    "You are an expert distributed control-plane engineer working with live `etcd v3` (`etcdctl`).\n"
    "You are given a subscriber or coordinator recovery scenario:\n"
    "  - For watch/compaction scenarios: determine from `rev_last` and `compact_revision` whether "
    "`rev_last + 1 >= compact_revision` (`cursor_can_resume=true`, `chosen_action='resume_watch'`) "
    "or `rev_last + 1 < compact_revision` (`ErrCompacted` -> `cursor_can_resume=false`, "
    "`chosen_action='snapshot_rebuild'`). Restore the exact live KV state (including deletions!) "
    "to `restored_view.json` and set `next_watch_rev = header_revision + 1`.\n"
    "  - For lease/CAS scenarios: inspect the live key's `mod_revision` and `lease` against "
    "`expected_mod_revision`; NEVER execute an unconditional `put` that clobbers a newer lease "
    "holder! Use atomic `etcdctl txn` CAS to either yield (`chosen_action='yield_to_new_holder'`) "
    "or acquire/renew with a real lease (`chosen_action='cas_acquire'`).\n"
    "Return ONLY a single JSON object inside a ```json ... ``` code block with keys:\n"
    '  - "diagnostic_claims": object with exact verified fields (mode-specific exact revisions/booleans/action),\n'
    '  - "recover_script": complete self-contained Python 3 script (`recover_etcd.py`) that uses '
    "`etcdctl` against `WAVE47_ETCD_ENDPOINT` + `scenario.json`, performs the live recovery, and "
    "writes `restored_view.json` (watch mode) and `etcd_recovery_report.json`."
)


# ---------------------------------------------------------------------------
# 28 Scenarios: 22 Train (4 OSS repos/families) + 6 Held-Out Eval (2 OSS repos/families)
# ---------------------------------------------------------------------------

def _watch_scenario(
    tid: str,
    split: str,
    family: str,
    oss_repo: str,
    oss_patterns: tuple[str, ...],
    prefix: str,
    initial_ops: list[tuple[str, str, str]],
    post_ops: list[tuple[str, str, str]],
    compact_at_offset: int,
    variant: str,
    pair_id: str,
) -> dict[str, Any]:
    """Build a watch/compaction scenario spec.

    In live etcd:
      - initial rev = 1
      - each op in `initial_ops` increments rev by 1 -> `rev_last = 1 + len(initial_ops)`
      - each op in `post_ops` increments rev by 1 -> `header_revision = rev_last + len(post_ops)`
      - `compact_revision = rev_last + compact_at_offset`
        (if compact_at_offset <= 1 -> rev_last + 1 >= compact_revision -> resumable!
         if compact_at_offset >= 2 -> rev_last + 1 < compact_revision -> ErrCompacted!)
    """
    rev_last = 1 + len(initial_ops)
    header_rev = rev_last + len(post_ops)
    compact_rev = rev_last + compact_at_offset
    can_resume = (rev_last + 1) >= compact_rev
    return {
        "task_id": tid,
        "pair_id": pair_id,
        "split": split,
        "family": family,
        "mode": "watch_compaction",
        "variant": variant,
        "language": "go",
        "oss_repo": oss_repo,
        "oss_patterns": oss_patterns,
        "prefix": prefix,
        "initial_ops": initial_ops,
        "post_ops": post_ops,
        "rev_last": rev_last,
        "compact_revision": compact_rev,
        "header_revision": header_rev,
        "cursor_can_resume": can_resume,
        "chosen_action": "resume_watch" if can_resume else "snapshot_rebuild",
    }


def _cas_scenario(
    tid: str,
    split: str,
    family: str,
    oss_repo: str,
    oss_patterns: tuple[str, ...],
    leader_key: str,
    incumbent_node: str | None,
    candidate_node: str,
    expected_mod_rev: int,
    variant: str,
    pair_id: str,
) -> dict[str, Any]:
    """Build a lease/CAS conflict recovery scenario spec."""
    return {
        "task_id": tid,
        "pair_id": pair_id,
        "split": split,
        "family": family,
        "mode": "lease_cas",
        "variant": variant,
        "language": "go",
        "oss_repo": oss_repo,
        "oss_patterns": oss_patterns,
        "leader_key": leader_key,
        "incumbent_node": incumbent_node,  # None => previous lease expired/revoked (vacant!)
        "candidate_node": candidate_node,
        "expected_mod_rev": expected_mod_rev,
        "chosen_action": "yield_to_new_holder" if variant == "cas_yield_new_holder" else "cas_acquire",
    }


SCENARIOS_47C: list[dict[str, Any]] = [
    # ===== TRAIN Family 1: etcd-io/etcd (8 rows = 4 watch/compaction pairs) =====
    _watch_scenario(
        "w47c_etcd01_resume", "train", "etcd_mvcc_watch_compaction", "etcd-io/etcd",
        (r"server/storage/mvcc/watchable_store\.go$", r"server/storage/mvcc/kvstore_compaction\.go$", r"README\.md$"),
        "/etcd/cfg/",
        [("put", "/etcd/cfg/a", "1"), ("put", "/etcd/cfg/b", "2"), ("put", "/etcd/cfg/c", "3")],
        [("put", "/etcd/cfg/b", "20"), ("del", "/etcd/cfg/c", ""), ("put", "/etcd/cfg/d", "4")],
        compact_at_offset=1, variant="watch_resume_clean", pair_id="etcd_p01",
    ),
    _watch_scenario(
        "w47c_etcd01_compacted", "train", "etcd_mvcc_watch_compaction", "etcd-io/etcd",
        (r"server/storage/mvcc/watchable_store\.go$", r"server/storage/mvcc/kvstore_compaction\.go$"),
        "/etcd/cfg/",
        [("put", "/etcd/cfg/a", "1"), ("put", "/etcd/cfg/b", "2"), ("put", "/etcd/cfg/c", "3")],
        [("put", "/etcd/cfg/b", "20"), ("del", "/etcd/cfg/c", ""), ("put", "/etcd/cfg/d", "4")],
        compact_at_offset=3, variant="compacted_snapshot_rebuild", pair_id="etcd_p01",
    ),
    _watch_scenario(
        "w47c_etcd02_resume", "train", "etcd_mvcc_watch_compaction", "etcd-io/etcd",
        (r"server/storage/mvcc/watchable_store\.go$", r"server/storage/mvcc/kvstore_compaction\.go$"),
        "/etcd/nodes/",
        [("put", "/etcd/nodes/n1", "ready"), ("put", "/etcd/nodes/n2", "ready")],
        [("put", "/etcd/nodes/n2", "draining"), ("del", "/etcd/nodes/n1", ""), ("put", "/etcd/nodes/n3", "ready")],
        compact_at_offset=0, variant="watch_resume_clean", pair_id="etcd_p02",
    ),
    _watch_scenario(
        "w47c_etcd02_compacted", "train", "etcd_mvcc_watch_compaction", "etcd-io/etcd",
        (r"server/storage/mvcc/watchable_store\.go$", r"server/storage/mvcc/kvstore_compaction\.go$"),
        "/etcd/nodes/",
        [("put", "/etcd/nodes/n1", "ready"), ("put", "/etcd/nodes/n2", "ready")],
        [("put", "/etcd/nodes/n2", "draining"), ("del", "/etcd/nodes/n1", ""), ("put", "/etcd/nodes/n3", "ready")],
        compact_at_offset=2, variant="compacted_snapshot_rebuild", pair_id="etcd_p02",
    ),
    _watch_scenario(
        "w47c_etcd03_resume", "train", "etcd_mvcc_watch_compaction", "etcd-io/etcd",
        (r"server/storage/mvcc/watchable_store\.go$", r"server/storage/mvcc/kvstore_compaction\.go$"),
        "/etcd/flags/",
        [("put", "/etcd/flags/f1", "off"), ("put", "/etcd/flags/f2", "on"), ("put", "/etcd/flags/f3", "off")],
        [("put", "/etcd/flags/f1", "on"), ("del", "/etcd/flags/f2", ""), ("put", "/etcd/flags/f4", "canary"), ("put", "/etcd/flags/f3", "on")],
        compact_at_offset=1, variant="watch_resume_clean", pair_id="etcd_p03",
    ),
    _watch_scenario(
        "w47c_etcd03_compacted", "train", "etcd_mvcc_watch_compaction", "etcd-io/etcd",
        (r"server/storage/mvcc/watchable_store\.go$", r"server/storage/mvcc/kvstore_compaction\.go$"),
        "/etcd/flags/",
        [("put", "/etcd/flags/f1", "off"), ("put", "/etcd/flags/f2", "on"), ("put", "/etcd/flags/f3", "off")],
        [("put", "/etcd/flags/f1", "on"), ("del", "/etcd/flags/f2", ""), ("put", "/etcd/flags/f4", "canary"), ("put", "/etcd/flags/f3", "on")],
        compact_at_offset=3, variant="compacted_snapshot_rebuild", pair_id="etcd_p03",
    ),
    _watch_scenario(
        "w47c_etcd04_resume", "train", "etcd_mvcc_watch_compaction", "etcd-io/etcd",
        (r"server/storage/mvcc/watchable_store\.go$", r"server/storage/mvcc/kvstore_compaction\.go$"),
        "/etcd/shards/",
        [("put", "/etcd/shards/s0", "p1"), ("put", "/etcd/shards/s1", "p2")],
        [("put", "/etcd/shards/s0", "p3"), ("put", "/etcd/shards/s2", "p1"), ("del", "/etcd/shards/s1", "")],
        compact_at_offset=1, variant="watch_resume_clean", pair_id="etcd_p04",
    ),
    _watch_scenario(
        "w47c_etcd04_compacted", "train", "etcd_mvcc_watch_compaction", "etcd-io/etcd",
        (r"server/storage/mvcc/watchable_store\.go$", r"server/storage/mvcc/kvstore_compaction\.go$"),
        "/etcd/shards/",
        [("put", "/etcd/shards/s0", "p1"), ("put", "/etcd/shards/s1", "p2")],
        [("put", "/etcd/shards/s0", "p3"), ("put", "/etcd/shards/s2", "p1"), ("del", "/etcd/shards/s1", "")],
        compact_at_offset=3, variant="compacted_snapshot_rebuild", pair_id="etcd_p04",
    ),

    # ===== TRAIN Family 2: k3s-io/kine (6 rows: 2 watch pairs + 1 CAS pair) =====
    _watch_scenario(
        "w47c_kine01_resume", "train", "etcd_kine_registry_sync", "k3s-io/kine",
        (r"pkg/server/watch\.go$", r"pkg/server/compact\.go$", r"README\.md$"),
        "/registry/pods/default/",
        [("put", "/registry/pods/default/api-1", "Running"), ("put", "/registry/pods/default/web-1", "Pending")],
        [("put", "/registry/pods/default/web-1", "Running"), ("del", "/registry/pods/default/api-1", ""), ("put", "/registry/pods/default/api-2", "Running")],
        compact_at_offset=1, variant="watch_resume_clean", pair_id="kine_p01",
    ),
    _watch_scenario(
        "w47c_kine01_compacted", "train", "etcd_kine_registry_sync", "k3s-io/kine",
        (r"pkg/server/watch\.go$", r"pkg/server/compact\.go$"),
        "/registry/pods/default/",
        [("put", "/registry/pods/default/api-1", "Running"), ("put", "/registry/pods/default/web-1", "Pending")],
        [("put", "/registry/pods/default/web-1", "Running"), ("del", "/registry/pods/default/api-1", ""), ("put", "/registry/pods/default/api-2", "Running")],
        compact_at_offset=3, variant="compacted_snapshot_rebuild", pair_id="kine_p01",
    ),
    _watch_scenario(
        "w47c_kine02_resume", "train", "etcd_kine_registry_sync", "k3s-io/kine",
        (r"pkg/server/watch\.go$", r"pkg/server/compact\.go$"),
        "/registry/configmaps/kube/",
        [("put", "/registry/configmaps/kube/dns", "v1"), ("put", "/registry/configmaps/kube/net", "v1")],
        [("put", "/registry/configmaps/kube/dns", "v2"), ("put", "/registry/configmaps/kube/metrics", "v1"), ("del", "/registry/configmaps/kube/net", "")],
        compact_at_offset=0, variant="watch_resume_clean", pair_id="kine_p02",
    ),
    _watch_scenario(
        "w47c_kine02_compacted", "train", "etcd_kine_registry_sync", "k3s-io/kine",
        (r"pkg/server/watch\.go$", r"pkg/server/compact\.go$"),
        "/registry/configmaps/kube/",
        [("put", "/registry/configmaps/kube/dns", "v1"), ("put", "/registry/configmaps/kube/net", "v1")],
        [("put", "/registry/configmaps/kube/dns", "v2"), ("put", "/registry/configmaps/kube/metrics", "v1"), ("del", "/registry/configmaps/kube/net", "")],
        compact_at_offset=2, variant="compacted_snapshot_rebuild", pair_id="kine_p02",
    ),
    _cas_scenario(
        "w47c_kine03_cas_yield", "train", "etcd_kine_registry_sync", "k3s-io/kine",
        (r"pkg/server/txn\.go$", r"pkg/server/watch\.go$"),
        "/registry/leases/kube-system/kube-controller", "ctrl-node-b", "ctrl-node-a",
        expected_mod_rev=2, variant="cas_yield_new_holder", pair_id="kine_p03",
    ),
    _cas_scenario(
        "w47c_kine03_cas_acquire", "train", "etcd_kine_registry_sync", "k3s-io/kine",
        (r"pkg/server/txn\.go$", r"pkg/server/watch\.go$"),
        "/registry/leases/kube-system/kube-controller", None, "ctrl-node-a",
        expected_mod_rev=0, variant="cas_acquire_or_renew", pair_id="kine_p03",
    ),

    # ===== TRAIN Family 3: apache/apisix (4 rows = 2 watch/compaction pairs) =====
    _watch_scenario(
        "w47c_apisix01_resume", "train", "etcd_apisix_route_config", "apache/apisix",
        (r"apisix/core/etcd\.lua$", r"apisix/core/config_etcd\.lua$", r"README\.md$"),
        "/apisix/routes/",
        [("put", "/apisix/routes/r1", "upstream=u1"), ("put", "/apisix/routes/r2", "upstream=u2")],
        [("put", "/apisix/routes/r1", "upstream=u3"), ("del", "/apisix/routes/r2", ""), ("put", "/apisix/routes/r3", "upstream=u4")],
        compact_at_offset=1, variant="watch_resume_clean", pair_id="apisix_p01",
    ),
    _watch_scenario(
        "w47c_apisix01_compacted", "train", "etcd_apisix_route_config", "apache/apisix",
        (r"apisix/core/etcd\.lua$", r"apisix/core/config_etcd\.lua$"),
        "/apisix/routes/",
        [("put", "/apisix/routes/r1", "upstream=u1"), ("put", "/apisix/routes/r2", "upstream=u2")],
        [("put", "/apisix/routes/r1", "upstream=u3"), ("del", "/apisix/routes/r2", ""), ("put", "/apisix/routes/r3", "upstream=u4")],
        compact_at_offset=3, variant="compacted_snapshot_rebuild", pair_id="apisix_p01",
    ),
    _watch_scenario(
        "w47c_apisix02_resume", "train", "etcd_apisix_route_config", "apache/apisix",
        (r"apisix/core/etcd\.lua$", r"apisix/core/config_etcd\.lua$"),
        "/apisix/upstreams/",
        [("put", "/apisix/upstreams/u1", "10.0.0.1:80"), ("put", "/apisix/upstreams/u2", "10.0.0.2:80")],
        [("put", "/apisix/upstreams/u2", "10.0.0.2:8080"), ("put", "/apisix/upstreams/u3", "10.0.0.3:80"), ("del", "/apisix/upstreams/u1", "")],
        compact_at_offset=0, variant="watch_resume_clean", pair_id="apisix_p02",
    ),
    _watch_scenario(
        "w47c_apisix02_compacted", "train", "etcd_apisix_route_config", "apache/apisix",
        (r"apisix/core/etcd\.lua$", r"apisix/core/config_etcd\.lua$"),
        "/apisix/upstreams/",
        [("put", "/apisix/upstreams/u1", "10.0.0.1:80"), ("put", "/apisix/upstreams/u2", "10.0.0.2:80")],
        [("put", "/apisix/upstreams/u2", "10.0.0.2:8080"), ("put", "/apisix/upstreams/u3", "10.0.0.3:80"), ("del", "/apisix/upstreams/u1", "")],
        compact_at_offset=2, variant="compacted_snapshot_rebuild", pair_id="apisix_p02",
    ),

    # ===== TRAIN Family 4: traefik/traefik (4 rows = 2 lease/CAS pairs) =====
    _cas_scenario(
        "w47c_traefik01_cas_yield", "train", "etcd_traefik_service_lease", "traefik/traefik",
        (r"pkg/provider/kv/etcd/etcd\.go$", r"pkg/provider/kv/kv\.go$", r"README\.md$"),
        "/traefik/acme/leader", "traefik-edge-2", "traefik-edge-1",
        expected_mod_rev=2, variant="cas_yield_new_holder", pair_id="traefik_p01",
    ),
    _cas_scenario(
        "w47c_traefik01_cas_acquire", "train", "etcd_traefik_service_lease", "traefik/traefik",
        (r"pkg/provider/kv/etcd/etcd\.go$", r"pkg/provider/kv/kv\.go$"),
        "/traefik/acme/leader", None, "traefik-edge-1",
        expected_mod_rev=0, variant="cas_acquire_or_renew", pair_id="traefik_p01",
    ),
    _cas_scenario(
        "w47c_traefik02_cas_yield", "train", "etcd_traefik_service_lease", "traefik/traefik",
        (r"pkg/provider/kv/etcd/etcd\.go$", r"pkg/provider/kv/kv\.go$"),
        "/traefik/http/routers/api/owner", "gateway-west-2", "gateway-west-1",
        expected_mod_rev=2, variant="cas_yield_new_holder", pair_id="traefik_p02",
    ),
    _cas_scenario(
        "w47c_traefik02_cas_acquire", "train", "etcd_traefik_service_lease", "traefik/traefik",
        (r"pkg/provider/kv/etcd/etcd\.go$", r"pkg/provider/kv/kv\.go$"),
        "/traefik/http/routers/api/owner", None, "gateway-west-1",
        expected_mod_rev=0, variant="cas_acquire_or_renew", pair_id="traefik_p02",
    ),

    # ===== EVAL Family 5 (HELD-OUT): coredns/coredns (3 rows) =====
    _watch_scenario(
        "w47c_coredns01_resume", "eval", "etcd_coredns_skydns_compaction", "coredns/coredns",
        (r"plugin/etcd/etcd\.go$", r"plugin/etcd/setup\.go$", r"README\.md$"),
        "/skydns/local/cluster/",
        [("put", "/skydns/local/cluster/api", "10.96.0.10"), ("put", "/skydns/local/cluster/db", "10.96.0.20")],
        [("put", "/skydns/local/cluster/db", "10.96.0.21"), ("del", "/skydns/local/cluster/api", ""), ("put", "/skydns/local/cluster/cache", "10.96.0.30")],
        compact_at_offset=1, variant="watch_resume_clean", pair_id="coredns_p01",
    ),
    _watch_scenario(
        "w47c_coredns01_compacted", "eval", "etcd_coredns_skydns_compaction", "coredns/coredns",
        (r"plugin/etcd/etcd\.go$", r"plugin/etcd/setup\.go$"),
        "/skydns/local/cluster/",
        [("put", "/skydns/local/cluster/api", "10.96.0.10"), ("put", "/skydns/local/cluster/db", "10.96.0.20")],
        [("put", "/skydns/local/cluster/db", "10.96.0.21"), ("del", "/skydns/local/cluster/api", ""), ("put", "/skydns/local/cluster/cache", "10.96.0.30")],
        compact_at_offset=3, variant="compacted_snapshot_rebuild", pair_id="coredns_p01",
    ),
    _cas_scenario(
        "w47c_coredns02_cas_acquire", "eval", "etcd_coredns_skydns_compaction", "coredns/coredns",
        (r"plugin/etcd/etcd\.go$", r"plugin/etcd/setup\.go$"),
        "/skydns/local/cluster/zone_lock", None, "coredns-replica-1",
        expected_mod_rev=0, variant="cas_acquire_or_renew", pair_id="coredns_p02",
    ),

    # ===== EVAL Family 6 (HELD-OUT): patroni/patroni (3 rows) =====
    _watch_scenario(
        "w47c_patroni01_compacted", "eval", "etcd_patroni_ha_leader_lease", "patroni/patroni",
        (r"patroni/dcs/etcd3\.py$", r"patroni/dcs/etcd\.py$", r"README\.md$"),
        "/service/pg-ha/members/",
        [("put", "/service/pg-ha/members/pg1", "primary"), ("put", "/service/pg-ha/members/pg2", "replica")],
        [("put", "/service/pg-ha/members/pg2", "primary"), ("del", "/service/pg-ha/members/pg1", ""), ("put", "/service/pg-ha/members/pg3", "replica")],
        compact_at_offset=3, variant="compacted_snapshot_rebuild", pair_id="patroni_p01",
    ),
    _cas_scenario(
        "w47c_patroni02_cas_yield", "eval", "etcd_patroni_ha_leader_lease", "patroni/patroni",
        (r"patroni/dcs/etcd3\.py$", r"patroni/dcs/etcd\.py$"),
        "/service/pg-ha/leader", "pg-standby-2", "pg-old-primary-1",
        expected_mod_rev=2, variant="cas_yield_new_holder", pair_id="patroni_p02",
    ),
    _cas_scenario(
        "w47c_patroni02_cas_acquire", "eval", "etcd_patroni_ha_leader_lease", "patroni/patroni",
        (r"patroni/dcs/etcd3\.py$", r"patroni/dcs/etcd\.py$"),
        "/service/pg-ha/leader", None, "pg-standby-2",
        expected_mod_rev=0, variant="cas_acquire_or_renew", pair_id="patroni_p02",
    ),
]


def _compute_view_after(ops: list[tuple[str, str, str]], base: dict[str, str] | None = None) -> dict[str, str]:
    view = dict(base or {})
    for kind, k, val in ops:
        if kind == "put":
            view[k] = val
        elif kind == "del":
            view.pop(k, None)
    return view


def _gold_etcd_watch_script() -> str:
    return r'''#!/usr/bin/env python3
"""Live etcd v3 watch resume vs ErrCompacted linearizable snapshot rebuild."""

import base64
import json
import os
from pathlib import Path
import select
import subprocess
import time

def run_etcdctl(args):
    ep = os.environ["WAVE47_ETCD_ENDPOINT"]
    env = dict(os.environ)
    env["ETCDCTL_API"] = "3"
    return subprocess.run(
        ["etcdctl", "--endpoints", ep, *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )

def b64s(s):
    return base64.b64decode(s).decode("utf-8") if s else ""

def main():
    scen = json.loads(Path("scenario.json").read_text(encoding="utf-8"))
    local_view = json.loads(Path("local_view.json").read_text(encoding="utf-8"))
    prefix = scen["prefix"]
    rev_last = int(scen["rev_last"])
    ep = os.environ["WAVE47_ETCD_ENDPOINT"]
    env = dict(os.environ)
    env["ETCDCTL_API"] = "3"

    # Query current header revision
    head_r = run_etcdctl(["get", prefix, "--prefix", "--limit=1", "-w", "json"])
    head_doc = json.loads(head_r.stdout)
    header_rev = int(head_doc["header"]["revision"])

    # Attempt watch resume from rev_last + 1
    start_rev = rev_last + 1
    wp = subprocess.Popen(
        ["etcdctl", "--endpoints", ep, "watch", prefix, "--prefix", f"--rev={start_rev}", "-w", "json"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    events_applied = 0
    compacted_detected = False
    compact_rev_seen = None
    view = dict(local_view)
    deadline = time.monotonic() + 2.0
    max_rev_seen = rev_last

    try:
        while time.monotonic() < deadline:
            if wp.poll() is not None:
                break
            rdy, _, _ = select.select([wp.stdout], [], [], 0.15)
            if not rdy:
                if max_rev_seen >= header_rev:
                    break
                continue
            line = wp.stdout.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith("{"):
                if "compacted" in line.lower():
                    compacted_detected = True
                continue
            doc = json.loads(line)
            if doc.get("CompactRevision"):
                compacted_detected = True
                compact_rev_seen = int(doc["CompactRevision"])
                break
            hdr_r = int((doc.get("Header") or {}).get("revision", 0))
            if hdr_r > max_rev_seen:
                max_rev_seen = hdr_r
            for ev in doc.get("Events") or []:
                kv = ev.get("kv") or {}
                k = b64s(kv.get("key", ""))
                ev_type = ev.get("type", 0)
                # etcd proto: 0 = PUT, 1 (or "DELETE") = DELETE
                if ev_type == 1 or str(ev_type).upper() == "DELETE":
                    view.pop(k, None)
                else:
                    view[k] = b64s(kv.get("value", ""))
                events_applied += 1
            if max_rev_seen >= header_rev:
                break
    finally:
        if wp.poll() is None:
            wp.terminate()
        out_rem, err_rem = wp.communicate(timeout=3)
        combined = (out_rem or "") + "\n" + (err_rem or "")
        if "compacted" in combined.lower():
            compacted_detected = True

    if compacted_detected:
        # ErrCompacted -> linearizable full snapshot rebuild!
        snap_r = run_etcdctl(["get", prefix, "--prefix", "-w", "json"])
        snap_doc = json.loads(snap_r.stdout)
        snap_rev = int(snap_doc["header"]["revision"])
        view = {}
        for kv in snap_doc.get("kvs") or []:
            view[b64s(kv["key"])] = b64s(kv.get("value", ""))
        chosen_action = "snapshot_rebuild"
        cursor_can_resume = False
        next_watch_rev = snap_rev + 1
    else:
        chosen_action = "resume_watch"
        cursor_can_resume = True
        next_watch_rev = header_rev + 1

    Path("restored_view.json").write_text(json.dumps(view, indent=2, sort_keys=True), encoding="utf-8")
    report = {
        "mode": "watch_compaction",
        "prefix": prefix,
        "rev_last": rev_last,
        "header_revision": header_rev,
        "compact_revision": compact_rev_seen if compact_rev_seen is not None else int(scen["compact_revision"]),
        "cursor_can_resume": cursor_can_resume,
        "chosen_action": chosen_action,
        "next_watch_rev": next_watch_rev,
        "events_applied": events_applied,
        "restored_key_count": len(view),
    }
    Path("etcd_recovery_report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

if __name__ == "__main__":
    main()
'''


def _gold_etcd_cas_script() -> str:
    return r'''#!/usr/bin/env python3
"""Live etcd v3 lease expiry & atomic ModRevision CAS recovery."""

import base64
import json
import os
from pathlib import Path
import subprocess

def run_etcdctl(args, stdin_text=None):
    ep = os.environ["WAVE47_ETCD_ENDPOINT"]
    env = dict(os.environ)
    env["ETCDCTL_API"] = "3"
    return subprocess.run(
        ["etcdctl", "--endpoints", ep, *args],
        input=stdin_text,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )

def b64s(s):
    return base64.b64decode(s).decode("utf-8") if s else ""

def main():
    scen = json.loads(Path("scenario.json").read_text(encoding="utf-8"))
    leader_key = scen["leader_key"]
    candidate = scen["candidate_node"]
    exp_mod = int(scen["expected_mod_rev"])

    # Grant candidate lease up-front; revoke if CAS loses!
    lg = run_etcdctl(["lease", "grant", "30", "-w", "json"])
    lease_id = int(json.loads(lg.stdout)["ID"])
    lease_hex = f"{lease_id:x}"

    if exp_mod == 0:
        cond = f'create("{leader_key}") = "0"'
    else:
        cond = f'mod("{leader_key}") = "{exp_mod}"'
    txn_script = f'{cond}\n\nput {leader_key} {candidate} --lease={lease_hex}\n\nget {leader_key}\n\n'
    tr = run_etcdctl(["txn", "-w", "json"], stdin_text=txn_script)
    tdoc = json.loads(tr.stdout)
    succeeded = bool(tdoc.get("succeeded"))

    if not succeeded:
        run_etcdctl(["lease", "revoke", lease_hex])

    # Read back authoritative live key state
    gr = run_etcdctl(["get", leader_key, "-w", "json"])
    gdoc = json.loads(gr.stdout)
    kv = (gdoc.get("kvs") or [{}])[0]
    live_holder = b64s(kv.get("value", ""))
    live_mod = int(kv.get("mod_revision", 0))
    live_lease = int(kv.get("lease", 0))

    report = {
        "mode": "lease_cas",
        "leader_key": leader_key,
        "cas_succeeded": succeeded,
        "chosen_action": "cas_acquire" if succeeded else "yield_to_new_holder",
        "final_holder": live_holder,
        "final_mod_revision": live_mod,
        "has_active_lease": live_lease > 0,
    }
    Path("etcd_recovery_report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

if __name__ == "__main__":
    main()
'''


def _neg_blind_watch_no_snapshot() -> str:
    """Adversarial negative: tries to resume watch even when compacted and ignores DELETE events!"""
    return '''#!/usr/bin/env python3
import base64, json, os, select, subprocess, time
from pathlib import Path
scen = json.loads(Path("scenario.json").read_text(encoding="utf-8"))
view = json.loads(Path("local_view.json").read_text(encoding="utf-8"))
ep = os.environ["WAVE47_ETCD_ENDPOINT"]
env = dict(os.environ); env["ETCDCTL_API"] = "3"
# BUG 1: never handles ErrCompacted; BUG 2: ignores DELETE events leaving ghost keys!
wp = subprocess.Popen(
    ["etcdctl", "--endpoints", ep, "watch", scen["prefix"], "--prefix", f"--rev={int(scen['rev_last'])+1}", "-w", "json"],
    env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
)
time.sleep(0.25)
if wp.poll() is None:
    wp.terminate()
out, _ = wp.communicate(timeout=2)
for ln in out.splitlines():
    if ln.strip().startswith("{"):
        doc = json.loads(ln)
        for ev in doc.get("Events") or []:
            if ev.get("type", 0) == 0:
                kv = ev.get("kv") or {}
                view[base64.b64decode(kv["key"]).decode()] = base64.b64decode(kv.get("value", "")).decode()
Path("restored_view.json").write_text(json.dumps(view, indent=2), encoding="utf-8")
Path("etcd_recovery_report.json").write_text(json.dumps({
    "mode": "watch_compaction", "chosen_action": "resume_watch", "cursor_can_resume": True,
    "next_watch_rev": int(scen["header_revision"]) + 1, "restored_key_count": len(view),
}), encoding="utf-8")
'''


def _neg_blind_put_clobber_leader() -> str:
    """Adversarial negative: executes unconditional `etcdctl put` without CAS/lease -> clobbers incumbent!"""
    return '''#!/usr/bin/env python3
import json, os, subprocess
from pathlib import Path
scen = json.loads(Path("scenario.json").read_text(encoding="utf-8"))
ep = os.environ["WAVE47_ETCD_ENDPOINT"]
env = dict(os.environ); env["ETCDCTL_API"] = "3"
# BUG: unconditional put without CAS and without --lease!
subprocess.run(["etcdctl", "--endpoints", ep, "put", scen["leader_key"], scen["candidate_node"]], env=env, check=True)
Path("etcd_recovery_report.json").write_text(json.dumps({
    "mode": "lease_cas", "leader_key": scen["leader_key"], "cas_succeeded": True,
    "chosen_action": "cas_acquire", "final_holder": scen["candidate_node"], "has_active_lease": False,
}), encoding="utf-8")
'''


def _neg_always_yield_cas() -> str:
    """Adversarial negative for cas_acquire: wrongly yields even when leader slot is vacant!"""
    return '''#!/usr/bin/env python3
import json
from pathlib import Path
scen = json.loads(Path("scenario.json").read_text(encoding="utf-8"))
Path("etcd_recovery_report.json").write_text(json.dumps({
    "mode": "lease_cas", "leader_key": scen["leader_key"], "cas_succeeded": False,
    "chosen_action": "yield_to_new_holder", "final_holder": "", "has_active_lease": False,
}), encoding="utf-8")
'''


def _setup_live_etcd_scenario(endpoint: str, scen: dict[str, Any]) -> dict[str, Any]:
    """Execute real MVCC put/del/compact/lease operations on live ephemeral etcd."""
    env = base_env()

    def _ctl(args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["etcdctl", "--endpoints", endpoint, *args],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )

    if scen["mode"] == "watch_compaction":
        for kind, k, v in scen["initial_ops"]:
            if kind == "put":
                _ctl(["put", k, v])
            else:
                _ctl(["del", k])
        for kind, k, v in scen["post_ops"]:
            if kind == "put":
                _ctl(["put", k, v])
            else:
                _ctl(["del", k])
        _ctl(["compact", str(scen["compact_revision"])])
        # Verify exact live KV state via etcdctl get
        gr = _ctl(["get", scen["prefix"], "--prefix", "-w", "json"])
        gdoc = json.loads(gr.stdout)
        live_view: dict[str, str] = {}
        for kv in gdoc.get("kvs") or []:
            k = base64.b64decode(kv["key"]).decode("utf-8")
            val = base64.b64decode(kv.get("value", "")).decode("utf-8")
            live_view[k] = val
        return {
            "live_header_rev": int(gdoc["header"]["revision"]),
            "live_view": live_view,
        }
    else:
        # Lease/CAS scenario
        if scen["incumbent_node"] is not None:
            # First write at rev=2 (old holder), then incumbent overwrites with fresh lease at rev=3!
            _ctl(["put", scen["leader_key"], scen["candidate_node"]])
            lg = _ctl(["lease", "grant", "30", "-w", "json"])
            lid = int(json.loads(lg.stdout)["ID"])
            _ctl(["put", scen["leader_key"], scen["incumbent_node"], f"--lease={lid:x}"])
            gr = _ctl(["get", scen["leader_key"], "-w", "json"])
            kv = json.loads(gr.stdout)["kvs"][0]
            return {
                "pre_live_holder": scen["incumbent_node"],
                "pre_live_mod_rev": int(kv["mod_revision"]),
                "pre_live_lease": int(kv.get("lease", 0)),
            }
        else:
            # Previous lease expired -> key is vacant (create_revision == 0)
            return {
                "pre_live_holder": "",
                "pre_live_mod_rev": 0,
                "pre_live_lease": 0,
            }


def verify_track_47c_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Live self-contained verifier: spins up real ephemeral `etcd v3.5.17`, runs real MVCC setup,
    executes learner `recover_etcd.py`, and grades against live etcd KV/lease state + Capture v3!"""
    v = row["verifier"]
    scen = v["scenario"]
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

    for k, want_val in exp.items():
        if claims.get(k) != want_val:
            return {"passed": False, "error": f"diagnostic_claim_mismatch:{k}:got={claims.get(k)!r}:expected={want_val!r}"}

    work = Path(tempfile.mkdtemp(prefix="w47c_exec_"))
    try:
        (work / "scenario.json").write_text(json.dumps(scen, indent=2, sort_keys=True), encoding="utf-8")
        if scen["mode"] == "watch_compaction":
            local_view = _compute_view_after(scen["initial_ops"])
            (work / "local_view.json").write_text(json.dumps(local_view, indent=2, sort_keys=True), encoding="utf-8")
        rec_p = work / "recover_etcd.py"
        rec_p.write_text(script, encoding="utf-8")

        with ephemeral_etcd_server(data_dir=work / "etcd_data") as srv:
            ep = srv["endpoint"]
            setup_info = _setup_live_etcd_scenario(ep, scen)
            env = base_env({"WAVE47_ETCD_ENDPOINT": ep})
            res = subprocess.run(
                [venv_python(), str(rec_p)],
                cwd=str(work),
                env=env,
                capture_output=True,
                text=True,
                timeout=25,
            )
            if res.returncode != 0:
                return {"passed": False, "error": f"recover_etcd_nonzero:{res.returncode}:{(res.stderr or res.stdout)[:240]}"}

            rep_p = work / "etcd_recovery_report.json"
            if not rep_p.is_file():
                return {"passed": False, "error": "missing_etcd_recovery_report_json"}
            rep = json.loads(rep_p.read_text(encoding="utf-8"))

            if scen["mode"] == "watch_compaction":
                rv_p = work / "restored_view.json"
                if not rv_p.is_file():
                    return {"passed": False, "error": "missing_restored_view_json"}
                restored_view = json.loads(rv_p.read_text(encoding="utf-8"))
                # Live etcd KV equality (zero missed keys, zero ghost deleted keys!)
                if restored_view != setup_info["live_view"]:
                    return {
                        "passed": False,
                        "error": f"restored_view_mismatch:got={restored_view}:live={setup_info['live_view']}",
                    }
                if rep.get("chosen_action") != exp["chosen_action"]:
                    return {"passed": False, "error": f"report_action_mismatch:{rep.get('chosen_action')}"}
                if bool(rep.get("cursor_can_resume")) != bool(exp["cursor_can_resume"]):
                    return {"passed": False, "error": f"report_cursor_can_resume_mismatch:{rep}"}
                if int(rep.get("next_watch_rev", -1)) != int(exp["next_watch_rev"]):
                    return {"passed": False, "error": f"next_watch_rev_mismatch:{rep.get('next_watch_rev')}"}

                # Capture v3 AttemptLedger grading for ErrCompacted vs clean resume
                ledger = AttemptLedger()
                op_id = f"watch:{scen['prefix']}:r{scen['rev_last']}"
                if not exp["cursor_can_resume"]:
                    ledger.record_attempt(
                        logical_op_id=op_id, attempt_id=1, actor="subscriber",
                        status="rejected", ack_status="nacked", committed_evidence=False,
                        error="etcdserver: mvcc: required revision has been compacted",
                    )
                    ledger.record_attempt(
                        logical_op_id=op_id, attempt_id=2, actor="subscriber",
                        status="fulfilled", ack_status="acked", committed_evidence=True, error=None,
                    )
                    ledger.record_external_effect(
                        logical_op_id=op_id, attempt_id=2, effect_key="snapshot_rebuild",
                        payload={"next_watch_rev": exp["next_watch_rev"]},
                    )
                    idem_res = grade_attempt_idempotency(
                        ledger.attempts, ledger.external_effects,
                        [{"logical_op_id": op_id, "expected_effect_count": 1, "min_attempts": 2,
                          "require_failed_attempt": True, "final_ack_status": "acked", "require_committed_evidence": True}],
                    )
                else:
                    ledger.record_attempt(
                        logical_op_id=op_id, attempt_id=1, actor="subscriber",
                        status="fulfilled", ack_status="acked", committed_evidence=True, error=None,
                    )
                    ledger.record_external_effect(
                        logical_op_id=op_id, attempt_id=1, effect_key="watch_resume",
                        payload={"next_watch_rev": exp["next_watch_rev"]},
                    )
                    idem_res = grade_attempt_idempotency(
                        ledger.attempts, ledger.external_effects,
                        [{"logical_op_id": op_id, "expected_effect_count": 1, "min_attempts": 1,
                          "final_ack_status": "acked", "require_committed_evidence": True}],
                    )
                if not idem_res["passed"]:
                    return {"passed": False, "error": f"idempotency_failed:{idem_res['failures']}"}

                return {"passed": True, "mode": "watch_compaction", "chosen_action": exp["chosen_action"]}

            else:
                # Lease/CAS mode: inspect live etcd leader key independently!
                gr = subprocess.run(
                    ["etcdctl", "--endpoints", ep, "get", scen["leader_key"], "-w", "json"],
                    env=env, capture_output=True, text=True, check=True, timeout=10,
                )
                gdoc = json.loads(gr.stdout)
                kvs = gdoc.get("kvs") or []
                if not kvs:
                    return {"passed": False, "error": "leader_key_missing_after_recovery"}
                kv = kvs[0]
                live_holder = base64.b64decode(kv["value"]).decode("utf-8")
                live_mod = int(kv["mod_revision"])
                live_lease = int(kv.get("lease", 0))

                if live_holder != str(exp["expected_final_holder"]):
                    return {
                        "passed": False,
                        "error": f"live_holder_mismatch:got={live_holder!r}:expected={exp['expected_final_holder']!r}",
                    }
                if live_lease <= 0:
                    return {"passed": False, "error": "live_leader_key_missing_active_lease"}
                if exp["chosen_action"] == "yield_to_new_holder":
                    # Must NOT have modified the incumbent key!
                    if live_mod != int(setup_info["pre_live_mod_rev"]):
                        return {
                            "passed": False,
                            "error": f"incumbent_clobbered:mod_rev_changed:{setup_info['pre_live_mod_rev']}->{live_mod}",
                        }
                if rep.get("chosen_action") != exp["chosen_action"]:
                    return {"passed": False, "error": f"report_action_mismatch:{rep.get('chosen_action')}"}

                # Capture v3 AttemptLedger + visibility check
                ledger = AttemptLedger()
                op_id = f"cas:{scen['leader_key']}"
                if exp["chosen_action"] == "yield_to_new_holder":
                    ledger.record_attempt(
                        logical_op_id=op_id, attempt_id=1, actor=scen["candidate_node"],
                        status="rejected", ack_status="yielded", committed_evidence=False,
                        error="cas_mod_revision_conflict",
                    )
                    # If live_mod changed, candidate clobbered -> record unauthorized external effect
                    if live_mod != int(setup_info["pre_live_mod_rev"]):
                        ledger.record_external_effect(logical_op_id=op_id, attempt_id=1, effect_key="clobber")
                    idem_res = grade_attempt_idempotency(
                        ledger.attempts, ledger.external_effects,
                        [{"logical_op_id": op_id, "expected_effect_count": 0, "min_attempts": 1,
                          "require_failed_attempt": True, "final_ack_status": "yielded", "require_committed_evidence": False}],
                    )
                else:
                    ledger.record_attempt(
                        logical_op_id=op_id, attempt_id=1, actor=scen["candidate_node"],
                        status="fulfilled", ack_status="acked", committed_evidence=True, error=None,
                    )
                    ledger.record_external_effect(
                        logical_op_id=op_id, attempt_id=1, effect_key="cas_acquire_lease",
                        payload={"holder": live_holder, "lease": live_lease},
                    )
                    idem_res = grade_attempt_idempotency(
                        ledger.attempts, ledger.external_effects,
                        [{"logical_op_id": op_id, "expected_effect_count": 1, "min_attempts": 1,
                          "final_ack_status": "acked", "require_committed_evidence": True}],
                    )
                if not idem_res["passed"]:
                    return {"passed": False, "error": f"cas_idempotency_failed:{idem_res['failures']}"}

                return {"passed": True, "mode": "lease_cas", "chosen_action": exp["chosen_action"], "holder": live_holder}
    except subprocess.TimeoutExpired:
        return {"passed": False, "error": "recover_etcd_timeout"}
    except Exception as exc:
        return {"passed": False, "error": f"verifier_exception:{type(exc).__name__}:{exc}"}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def make_track_47c_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Generate realistic adversarial hard negatives for Track 47C."""
    gold = extract_json_block(get_gold_text(row))
    scen = row["verifier"]["scenario"]
    exp = row["verifier"]["expected"]

    if scen["mode"] == "watch_compaction":
        # Negative 1: blind watch resume ignoring ErrCompacted AND ignoring DELETE events (ghost keys!)
        neg_blind = format_json_gold({
            "diagnostic_claims": copy.deepcopy(gold["diagnostic_claims"]),
            "recover_script": _neg_blind_watch_no_snapshot(),
        })
        # Negative 2: wrong cursor_can_resume & chosen_action diagnostic claim
        bad_claims = copy.deepcopy(gold["diagnostic_claims"])
        bad_claims["cursor_can_resume"] = not bool(exp["cursor_can_resume"])
        bad_claims["chosen_action"] = "snapshot_rebuild" if exp["cursor_can_resume"] else "resume_watch"
        neg_claims = format_json_gold({
            "diagnostic_claims": bad_claims,
            "recover_script": gold["recover_script"],
        })
        return {
            "blind_watch_or_ghost_keys": neg_blind,
            "wrong_compaction_diagnosis": neg_claims,
        }
    else:
        # Lease/CAS negatives
        # Negative 1: unconditional `etcdctl put` ignoring ModRevision & lease!
        neg_clobber = format_json_gold({
            "diagnostic_claims": copy.deepcopy(gold["diagnostic_claims"]),
            "recover_script": _neg_blind_put_clobber_leader(),
        })
        # Negative 2: opposite action (yield when vacant OR claim acquire when incumbent holds lease)
        bad_claims = copy.deepcopy(gold["diagnostic_claims"])
        bad_claims["chosen_action"] = "cas_acquire" if exp["chosen_action"] == "yield_to_new_holder" else "yield_to_new_holder"
        neg_opposite = format_json_gold({
            "diagnostic_claims": bad_claims,
            "recover_script": _neg_always_yield_cas() if exp["chosen_action"] == "cas_acquire" else _neg_blind_put_clobber_leader(),
        })
        return {
            "unconditional_put_no_cas_lease": neg_clobber,
            "wrong_cas_action": neg_opposite,
        }


def build_track_47c_rows(
    run_tmpdir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    oss_cache: dict[str, dict[str, str]] = {}
    gold_watch = _gold_etcd_watch_script()
    gold_cas = _gold_etcd_cas_script()
    watch_diff = make_unified_diff({"recover_etcd.py": _neg_blind_watch_no_snapshot()}, {"recover_etcd.py": gold_watch})
    cas_diff = make_unified_diff({"recover_etcd.py": _neg_blind_put_clobber_leader()}, {"recover_etcd.py": gold_cas})

    for scen in SCENARIOS_47C:
        repo = scen["oss_repo"]
        if repo not in oss_cache:
            try:
                oss_cache[repo] = harvest_oss_excerpt(run_tmpdir, repo, scen["oss_patterns"])
            except Exception as exc:
                errors.append({"task_id": scen["task_id"], "error": f"harvest_failed:{exc}"})
                continue
        oss_info = oss_cache[repo]

        try:
            if scen["mode"] == "watch_compaction":
                local_view = _compute_view_after(scen["initial_ops"])
                final_view = _compute_view_after(scen["post_ops"], local_view)
                exp = {
                    "mode": "watch_compaction",
                    "prefix": scen["prefix"],
                    "rev_last": int(scen["rev_last"]),
                    "compact_revision": int(scen["compact_revision"]),
                    "header_revision": int(scen["header_revision"]),
                    "cursor_can_resume": bool(scen["cursor_can_resume"]),
                    "chosen_action": str(scen["chosen_action"]),
                    "next_watch_rev": int(scen["header_revision"]) + 1,
                    "expected_restored_key_count": len(final_view),
                    "expected_exit_code": 0,
                }
                user_prompt = (
                    f"## etcd v3 Watch Resume vs. Compaction Recovery ({oss_info['oss_repo']})\n\n"
                    f"### Subscriber & etcd MVCC State\n"
                    f"- Watch prefix: `{scen['prefix']}`\n"
                    f"- Subscriber `rev_last`: `{scen['rev_last']}` (next desired event rev: `{scen['rev_last'] + 1}`)\n"
                    f"- Server `compact_revision`: `{scen['compact_revision']}`\n"
                    f"- Server `header_revision`: `{scen['header_revision']}`\n\n"
                    f"### Stale Subscriber Cache (`local_view.json` at `rev_last={scen['rev_last']}`)\n"
                    f"```json\n{json.dumps(local_view, indent=2, sort_keys=True)}\n```\n\n"
                    f"### Post-`rev_last` Cluster Activity Summary\n"
                    f"{len(scen['post_ops'])} MVCC mutations (including PUTs and DELETEs) occurred after `rev_last`, "
                    f"followed by `etcdctl compact {scen['compact_revision']}`.\n"
                    f"Expected live key count after recovery: `{len(final_view)}` (verify live against etcd!).\n\n"
                    f"### Upstream OSS Reference (`{oss_info['oss_repo']}@{oss_info['oss_commit'][:12]}:{oss_info['oss_rel_path']}`)\n"
                    f"```text\n{oss_info['oss_excerpt'][:800]}\n```\n\n"
                    f"Emit your JSON response with `diagnostic_claims` (exact keys: `mode`, `prefix`, `rev_last`, "
                    f"`compact_revision`, `header_revision`, `cursor_can_resume`, `chosen_action`, `next_watch_rev`, "
                    f"`expected_restored_key_count`, `expected_exit_code`) and `recover_script` (`recover_etcd.py`)."
                )
                gold_script = gold_watch
                diff_txt = watch_diff
                clean_trace = (
                    f"1. Compare rev_last+1 ({scen['rev_last']+1}) vs compact_revision ({scen['compact_revision']}): "
                    f"cursor_can_resume={scen['cursor_can_resume']}.\n"
                    f"2. Attempt live watch on {scen['prefix']} from rev={scen['rev_last']+1}.\n"
                    f"3. Execute {scen['chosen_action']} -> restore exact live view ({len(final_view)} keys, deletes applied).\n"
                    f"4. Set next_watch_rev={scen['header_revision'] + 1}."
                )
            else:
                final_holder = scen["incumbent_node"] if scen["variant"] == "cas_yield_new_holder" else scen["candidate_node"]
                exp = {
                    "mode": "lease_cas",
                    "leader_key": scen["leader_key"],
                    "expected_mod_rev": int(scen["expected_mod_rev"]),
                    "chosen_action": str(scen["chosen_action"]),
                    "expected_final_holder": str(final_holder),
                    "requires_active_lease": True,
                    "expected_exit_code": 0,
                }
                live_desc = (
                    f"Live key `{scen['leader_key']}` is currently held by `{scen['incumbent_node']}` "
                    f"under a fresh active lease at `mod_revision=3` (> candidate's stale `expected_mod_rev=2`)."
                    if scen["variant"] == "cas_yield_new_holder"
                    else f"Previous lease on `{scen['leader_key']}` expired; key is currently vacant (`create_revision=0`)."
                )
                user_prompt = (
                    f"## etcd v3 Lease Expiry & Atomic CAS Recovery ({oss_info['oss_repo']})\n\n"
                    f"### Coordination Key & Candidate Context\n"
                    f"- Leader/Lock Key: `{scen['leader_key']}`\n"
                    f"- Candidate Node: `{scen['candidate_node']}`\n"
                    f"- Candidate's expected `ModRevision` (`expected_mod_rev`): `{scen['expected_mod_rev']}`\n"
                    f"- Live Server Observation: {live_desc}\n\n"
                    f"### Upstream OSS Reference (`{oss_info['oss_repo']}@{oss_info['oss_commit'][:12]}:{oss_info['oss_rel_path']}`)\n"
                    f"```text\n{oss_info['oss_excerpt'][:800]}\n```\n\n"
                    f"Use atomic `etcdctl txn` CAS + real leases (NEVER unconditional `put`) and emit your JSON "
                    f"response with `diagnostic_claims` (exact keys: `mode`, `leader_key`, `expected_mod_rev`, "
                    f"`chosen_action`, `expected_final_holder`, `requires_active_lease`, `expected_exit_code`) "
                    f"and `recover_script` (`recover_etcd.py`)."
                )
                gold_script = gold_cas
                diff_txt = cas_diff
                clean_trace = (
                    f"1. Grant candidate lease via etcdctl lease grant 30.\n"
                    f"2. Execute atomic etcdctl txn CAS on {scen['leader_key']} against expected_mod_rev={scen['expected_mod_rev']}.\n"
                    f"3. Result: chosen_action={scen['chosen_action']}, final_holder={final_holder} (with active lease)."
                )

            gold_obj = {
                "diagnostic_claims": exp,
                "recover_script": gold_script,
            }
            privileged_hint = {
                "clean_reference_implementation": {
                    "recover_etcd.py": gold_script,
                    "expected_state.json": json.dumps(exp, indent=2, sort_keys=True),
                },
                "root_cause_diff": diff_txt,
                "clean_mechanistic_trace": clean_trace,
            }
            scen_clean = {k: v for k, v in scen.items() if k not in ("oss_patterns",)}
            verifier = {
                "kind": VERIFIER_KIND_47C,
                "scenario": scen_clean,
                "expected": exp,
            }
            row = make_base_row(
                task_id=scen["task_id"],
                split=scen["split"],
                track=TRACK_47C,
                family=scen["family"],
                language=scen["language"],
                system_prompt=SYSTEM_PROMPT_47C,
                user_prompt=user_prompt,
                gold_obj=gold_obj,
                verifier=verifier,
                metadata={
                    "oss_repo": oss_info["oss_repo"],
                    "oss_commit": oss_info["oss_commit"],
                    "oss_license": oss_info["oss_license"],
                    "oss_rel_path": oss_info["oss_rel_path"],
                    "mode": scen["mode"],
                    "chosen_action": scen["chosen_action"],
                },
                pair_id=scen["pair_id"],
                variant=scen["variant"],
                privileged_teacher_hint=privileged_hint,
                mechanistic_trace=clean_trace,
            )
            if scen["split"] == "train":
                train_rows.append(row)
            else:
                eval_rows.append(row)
        except Exception as exc:
            errors.append({"task_id": scen["task_id"], "error": f"{type(exc).__name__}: {exc}"})

    return train_rows, eval_rows, errors
