#!/usr/bin/env python3
"""Strict single-epoch seen-task ledger & replay exposure tracker for lm.exe.

Modeled after SourceMedic's `r64_seen_ledger.py`, adapted for lm.exe's multi-stream
RL/LL/Replay architecture (`stage17b_unified_rl.py`).

Tracks per-task and per-normalized-prompt-hash exposure counts across stages:
  - `rl_exposures`: online GRPO RL task exposures (`bridge`, `single_turn`, `visual_loop`)
  - `ll_exposures`: likelihood/OPSD RL task exposures (`likelihood_rl_sources`)
  - `replay_exposures`: SFT anchor replay exposures (`replay_sources`)

Default persistent ledger path: `runs/seen_task_ledger.json` (git-ignored/runtime artifact).

CLI commands:
  - `bootstrap`: scan historical `runs/inkling-v17-*/rollout_trajectories.jsonl`
    (plus `state.json` / `summary.json` where applicable) without guessing.
  - `audit`: audit single-epoch & replay-cap compliance across any candidate config JSON
    (`visual_loop_sources`, `bridge_sources`, `single_turn_sources`,
    `likelihood_rl_sources`, `replay_sources`), showing exact fresh vs already-seen
    task counts per source.
  - `stats`: print summary statistics of an existing ledger.
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Iterable

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEDGER_PATH = _REPO_ROOT / "runs" / "seen_task_ledger.json"
SCHEMA_VERSION = "lm_exe.seen_task_ledger.v1"

RL_POOL_KEYS: tuple[str, ...] = (
    "visual_loop_sources",
    "bridge_sources",
    "single_turn_sources",
)
REPLAY_LL_POOL_KEYS: tuple[str, ...] = (
    "likelihood_rl_sources",
    "replay_sources",
)
ALL_CONFIG_POOL_KEYS: tuple[str, ...] = RL_POOL_KEYS + REPLAY_LL_POOL_KEYS

_TRAJ_ID_RE = re.compile(r"^step\d+_(?:bridge|single|vloop)_(.+)_g\d+$")


def normalize_prompt(text: str) -> str:
    """Deterministic whitespace normalization for exact user prompt hashing."""
    s = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.rstrip() for ln in s.split("\n")]
    return "\n".join(lines).strip()


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" or "text" in item:
                    parts.append(str(item.get("text") or ""))
        return "\n".join(parts)
    return str(content or "")


def extract_user_prompt(row: dict[str, Any]) -> str:
    """Extract the normalized initial user prompt from trajectory, RL, LL, or replay rows.

    Uses the FIRST `role == "user"` message when `messages`/`prompt_messages` are present
    so multi-turn rollouts/handovers hash to the canonical task prompt rather than a later
    context-handover message.
    """
    for key in ("prompt_messages", "messages"):
        msgs = row.get(key)
        if isinstance(msgs, list):
            for msg in msgs:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    txt = _message_text(msg.get("content"))
                    if txt:
                        return normalize_prompt(txt)
    if row.get("prompt"):
        return normalize_prompt(str(row["prompt"]))
    task = row.get("task")
    if isinstance(task, dict):
        for tk in ("prompt", "description", "instruction"):
            if task.get(tk):
                return normalize_prompt(str(task[tk]))
    return ""


def compute_prompt_hash(row: dict[str, Any]) -> str:
    """Return SHA-256 hex digest of normalized user prompt, or empty string if absent."""
    prompt = extract_user_prompt(row)
    if not prompt:
        return ""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def extract_row_prompt_hashes(row: dict[str, Any]) -> list[str]:
    """Return all distinct non-empty prompt SHA-256 hashes associated with `row`.

    Includes explicit `raw_prompt_hash` and `env_prompt_hash` recorded on trajectory
    artifacts alongside the hash computed from `row`'s messages/prompt, so wrapped
    interactive environments (e.g. `visual_loop`) match raw dataset rows 100%.
    """
    if not isinstance(row, dict):
        return []
    hashes: list[str] = []
    seen: set[str] = set()
    for candidate in (
        row.get("raw_prompt_hash"),
        row.get("env_prompt_hash"),
        compute_prompt_hash(row),
    ):
        s = str(candidate or "").strip()
        if s and s not in seen:
            seen.add(s)
            hashes.append(s)
    return hashes


def extract_primary_task_id(row: dict[str, Any]) -> str:
    """Return the canonical task ID for a trajectory or dataset row."""
    if not isinstance(row, dict):
        return ""
    # Rollout trajectories store per-rollout id (`step0001_..._g0`) in `id` and canonical ID in `task_id`.
    if row.get("schema") == "lm-exe-rl-trajectory/v1":
        tid = str(row.get("task_id") or "").strip()
        if tid:
            return tid
    task = row.get("task") if isinstance(row.get("task"), dict) else {}
    for candidate in (
        row.get("task_id"),
        row.get("id"),
        task.get("id"),
        row.get("source_id"),
    ):
        s = str(candidate or "").strip()
        if s:
            return s
    return ""


def extract_row_task_keys(row: dict[str, Any], *, include_embedded_traj_id: bool = True) -> list[str]:
    """Return all canonical task ID keys associated with `row` (deduplicated, order-preserving)."""
    if not isinstance(row, dict):
        return []
    keys: list[str] = []
    seen: set[str] = set()

    def _add(val: Any) -> None:
        s = str(val or "").strip()
        if s and s not in seen:
            seen.add(s)
            keys.append(s)

    if row.get("schema") == "lm-exe-rl-trajectory/v1":
        _add(row.get("task_id"))
        return keys

    task = row.get("task") if isinstance(row.get("task"), dict) else {}
    _add(row.get("id"))
    _add(row.get("task_id"))
    _add(task.get("id"))
    _add(row.get("source_id"))

    if include_embedded_traj_id:
        for k in list(keys):
            m = _TRAJ_ID_RE.match(k)
            if m:
                _add(m.group(1))
    return keys


def empty_ledger() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "tasks": {},
        "prompt_hashes": {},
        "ingested_runs": {},
    }


def _normalize_ingested_runs(ledger: dict[str, Any]) -> dict[str, Any]:
    """Normalize `ledger['ingested_runs']` to a dict (converting legacy list entries safely)."""
    raw = ledger.get("ingested_runs")
    if isinstance(raw, dict):
        return raw
    normalized: dict[str, Any] = {}
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                rn = item.strip()
                if rn and rn not in normalized:
                    normalized[rn] = {"legacy_list_entry": True}
            elif isinstance(item, dict):
                rn = str(item.get("run_name") or item.get("name") or item.get("run_dir") or "").strip()
                if rn:
                    normalized[rn] = dict(item)
    ledger["ingested_runs"] = normalized
    return normalized


def load_ledger(path: Path | str = DEFAULT_LEDGER_PATH) -> dict[str, Any]:
    """Load a seen-task ledger JSON from disk, or return an empty ledger if absent."""
    p = Path(path)
    if not p.is_file():
        return empty_ledger()
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid seen-task ledger format in {p}")
    data.setdefault("schema_version", SCHEMA_VERSION)
    data.setdefault("tasks", {})
    data.setdefault("prompt_hashes", {})
    _normalize_ingested_runs(data)
    return data


def save_ledger(ledger: dict[str, Any], path: Path | str = DEFAULT_LEDGER_PATH) -> None:
    """Atomically save the ledger JSON to disk."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ledger["schema_version"] = SCHEMA_VERSION
    ledger["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def _kind_field(kind: str) -> str:
    k = str(kind or "").strip().lower()
    if k in ("rl", "bridge", "single", "single_turn", "vloop", "visual_loop"):
        return "rl_exposures"
    if k in ("ll", "likelihood_rl", "likelihood"):
        return "ll_exposures"
    if k in ("replay", "sft_replay"):
        return "replay_exposures"
    raise ValueError(f"Unknown exposure kind: {kind!r}")


def _ensure_task_entry(tasks: dict[str, Any], task_id: str, run_name: str) -> dict[str, Any]:
    entry = tasks.get(task_id)
    if not isinstance(entry, dict):
        entry = {
            "rl_exposures": 0,
            "replay_exposures": 0,
            "ll_exposures": 0,
            "streams": [],
            "first_seen_run": run_name,
            "last_seen_run": run_name,
            "prompt_hashes": [],
        }
        tasks[task_id] = entry
    return entry


def _ensure_prompt_entry(prompt_hashes: dict[str, Any], ph: str, run_name: str) -> dict[str, Any]:
    entry = prompt_hashes.get(ph)
    if not isinstance(entry, dict):
        entry = {
            "rl_exposures": 0,
            "replay_exposures": 0,
            "ll_exposures": 0,
            "task_ids": [],
            "first_seen_run": run_name,
            "last_seen_run": run_name,
        }
        prompt_hashes[ph] = entry
    return entry


def record_task_exposure(
    ledger: dict[str, Any],
    *,
    task_id: str = "",
    prompt_hash: str = "",
    extra_prompt_hashes: Iterable[str] = (),
    kind: str = "rl",
    stream: str = "",
    run_name: str = "",
    count: int = 1,
) -> None:
    """Increment exposure count in-place for `task_id` and/or prompt hash(es)."""
    inc = int(count)
    if inc <= 0:
        return
    field = _kind_field(kind)
    tid = str(task_id or "").strip()
    rn = str(run_name or "").strip()
    st = str(stream or "").strip()

    all_phs: list[str] = []
    seen_phs: set[str] = set()
    for candidate_ph in (prompt_hash, *extra_prompt_hashes):
        s = str(candidate_ph or "").strip()
        if s and s not in seen_phs:
            seen_phs.add(s)
            all_phs.append(s)

    if tid:
        tasks = ledger.setdefault("tasks", {})
        entry = _ensure_task_entry(tasks, tid, rn)
        entry[field] = int(entry.get(field, 0)) + inc
        if rn:
            if not entry.get("first_seen_run"):
                entry["first_seen_run"] = rn
            entry["last_seen_run"] = rn
            if field == "rl_exposures":
                entry["last_rl_run"] = rn
            elif field == "ll_exposures":
                entry["last_ll_run"] = rn
            elif field == "replay_exposures":
                entry["last_replay_run"] = rn
        if st:
            streams = entry.setdefault("streams", [])
            if st not in streams:
                streams.append(st)
        if all_phs:
            phs = entry.setdefault("prompt_hashes", [])
            for ph in all_phs:
                if ph not in phs:
                    phs.append(ph)

    if all_phs:
        ph_map = ledger.setdefault("prompt_hashes", {})
        for ph in all_phs:
            p_entry = _ensure_prompt_entry(ph_map, ph, rn)
            p_entry[field] = int(p_entry.get(field, 0)) + inc
            if rn:
                if not p_entry.get("first_seen_run"):
                    p_entry["first_seen_run"] = rn
                p_entry["last_seen_run"] = rn
                if field == "rl_exposures":
                    p_entry["last_rl_run"] = rn
                elif field == "ll_exposures":
                    p_entry["last_ll_run"] = rn
                elif field == "replay_exposures":
                    p_entry["last_replay_run"] = rn
            if tid:
                tids = p_entry.setdefault("task_ids", [])
                if tid not in tids:
                    tids.append(tid)


def record_row_exposures(
    ledger: dict[str, Any],
    rows: Iterable[dict[str, Any]],
    *,
    kind: str,
    stream: str = "",
    run_name: str = "",
    dedup_within_call: bool = True,
) -> int:
    """Record exposures for a batch of trained rows (deduplicated per call by default)."""
    seen_keys: set[tuple[str, str]] = set()
    recorded = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        tids = extract_row_task_keys(row, include_embedded_traj_id=False)
        primary_tid = tids[0] if tids else ""
        phs = extract_row_prompt_hashes(row)
        primary_ph = phs[0] if phs else ""
        if not primary_tid and not primary_ph:
            continue
        dedup_key = (primary_tid, primary_ph)
        if dedup_within_call and dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        # Record on primary task ID + all prompt hashes; also mirror onto secondary task_id alias if distinct
        record_task_exposure(
            ledger,
            task_id=primary_tid,
            prompt_hash=primary_ph,
            extra_prompt_hashes=phs[1:],
            kind=kind,
            stream=stream,
            run_name=run_name,
            count=1,
        )
        for alias in tids[1:]:
            record_task_exposure(
                ledger,
                task_id=alias,
                prompt_hash="",
                kind=kind,
                stream=stream,
                run_name=run_name,
                count=1,
            )
        recorded += 1
    return recorded


def _record_ingested_run_commit(
    ledger: dict[str, Any],
    *,
    run_name: str,
    rl_rec: int,
    ll_rec: int,
    rep_rec: int,
) -> None:
    """Record `run_name` in `ledger['ingested_runs']` (deduped) and separate `last_rl_run` / `last_ll_run` fields."""
    rn = str(run_name or "").strip()
    if not rn:
        return
    if rl_rec > 0:
        ledger["last_rl_run"] = rn
    if ll_rec > 0:
        ledger["last_ll_run"] = rn
    if rep_rec > 0:
        ledger["last_replay_run"] = rn
    ingested = ledger.get("ingested_runs")
    if isinstance(ingested, list):
        if rn not in ingested:
            ingested.append(rn)
        return
    if not isinstance(ingested, dict):
        ingested = {}
        ledger["ingested_runs"] = ingested
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    rec = ingested.get(rn)
    if not isinstance(rec, dict):
        rec = {
            "rl_task_exposures": 0,
            "ll_task_exposures": 0,
            "replay_task_exposures": 0,
            "ingested_at": now_iso,
        }
        ingested[rn] = rec
    rec["rl_task_exposures"] = int(rec.get("rl_task_exposures", 0)) + int(rl_rec)
    rec["ll_task_exposures"] = int(rec.get("ll_task_exposures", 0)) + int(ll_rec)
    rec["replay_task_exposures"] = int(rec.get("replay_task_exposures", 0)) + int(rep_rec)
    rec["updated_at"] = now_iso


def commit_step_to_seen_ledger(
    ledger: dict[str, Any] | None,
    *,
    ledger_path: Path | str | None,
    run_name: str,
    rl_rows_by_stream: dict[str, list[dict[str, Any]]] | None = None,
    ll_rows: list[dict[str, Any]] | None = None,
    replay_rows: list[dict[str, Any]] | None = None,
    write_mode: str = "in_place",
    delta_ledger: dict[str, Any] | None = None,
    delta_path: Path | str | None = None,
) -> dict[str, int]:
    """Commit a completed training step's RL/LL/replay exposures to `ledger` and persist atomically.

    Updates `ledger["ingested_runs"]` (deduped) and separate `last_rl_run` / `last_ll_run` fields.
    When `write_mode == "delta"`, updates `ledger` in memory without overwriting `ledger_path`,
    and persists incremental exposures to `delta_path` instead.
    """
    if ledger is None:
        return {
            "rl_recorded": 0,
            "ll_recorded": 0,
            "replay_recorded": 0,
            "ledger_unique_tasks": 0,
            "ledger_unique_prompt_hashes": 0,
        }
    if write_mode not in ("in_place", "delta"):
        raise ValueError(f"Unsupported seen_task_ledger_write_mode: {write_mode!r} (expected 'in_place' or 'delta')")

    def _apply_to(target: dict[str, Any]) -> tuple[int, int, int]:
        rl_r = 0
        for stream_name, rows in (rl_rows_by_stream or {}).items():
            if rows:
                rl_r += record_row_exposures(target, rows, kind="rl", stream=stream_name, run_name=run_name)
        ll_r = (
            record_row_exposures(target, ll_rows, kind="ll", stream="likelihood_rl", run_name=run_name)
            if ll_rows
            else 0
        )
        rep_r = (
            record_row_exposures(target, replay_rows, kind="replay", stream="replay", run_name=run_name)
            if replay_rows
            else 0
        )
        if rl_r > 0 or ll_r > 0 or rep_r > 0:
            _record_ingested_run_commit(
                target,
                run_name=run_name,
                rl_rec=rl_r,
                ll_rec=ll_r,
                rep_rec=rep_r,
            )
        return rl_r, ll_r, rep_r

    rl_rec, ll_rec, rep_rec = _apply_to(ledger)

    if write_mode == "delta":
        if delta_path is not None:
            dp = Path(delta_path)
            target_delta = delta_ledger if delta_ledger is not None else load_ledger(dp)
            _apply_to(target_delta)
            if rl_rec > 0 or ll_rec > 0 or rep_rec > 0 or not dp.is_file():
                save_ledger(target_delta, dp)
    else:
        if ledger_path is not None:
            lp = Path(ledger_path)
            if rl_rec > 0 or ll_rec > 0 or rep_rec > 0 or not lp.is_file():
                save_ledger(ledger, lp)

    return {
        "rl_recorded": rl_rec,
        "ll_recorded": ll_rec,
        "replay_recorded": rep_rec,
        "ledger_unique_tasks": len(ledger.get("tasks") or {}),
        "ledger_unique_prompt_hashes": len(ledger.get("prompt_hashes") or {}),
    }


def get_row_exposures(
    row: dict[str, Any],
    ledger: dict[str, Any] | None,
    *,
    match_embedded_traj_id: bool = True,
) -> dict[str, Any]:
    """Return observed exposure counts (`rl_exposures`, `replay_exposures`, `ll_exposures`) for `row`.

    Takes the maximum across matching `tasks` entries (by task ID) and `prompt_hashes`
    entries (by normalized user prompt SHA-256) so single events recorded under both
    keys are never double-counted, while renamed IDs or wrapped prompts are still caught.
    """
    if not isinstance(ledger, dict) or not isinstance(row, dict):
        return {
            "rl_exposures": 0,
            "replay_exposures": 0,
            "ll_exposures": 0,
            "total_replay_ll_exposures": 0,
            "matched_by": "none",
            "matched_task_ids": [],
            "prompt_hash": "",
        }
    tasks_map = ledger.get("tasks") or {}
    ph_map = ledger.get("prompt_hashes") or {}

    tids = extract_row_task_keys(row, include_embedded_traj_id=match_embedded_traj_id)
    phs = extract_row_prompt_hashes(row)
    ph = phs[0] if phs else ""

    rl_max = 0
    rep_max = 0
    ll_max = 0
    matched_tids: list[str] = []
    matched_ph = False

    for tid in tids:
        entry = tasks_map.get(tid)
        if isinstance(entry, dict):
            matched_tids.append(tid)
            rl_max = max(rl_max, int(entry.get("rl_exposures", 0)))
            rep_max = max(rep_max, int(entry.get("replay_exposures", 0)))
            ll_max = max(ll_max, int(entry.get("ll_exposures", 0)))

    for cand_ph in phs:
        p_entry = ph_map.get(cand_ph)
        if isinstance(p_entry, dict):
            matched_ph = True
            rl_max = max(rl_max, int(p_entry.get("rl_exposures", 0)))
            rep_max = max(rep_max, int(p_entry.get("replay_exposures", 0)))
            ll_max = max(ll_max, int(p_entry.get("ll_exposures", 0)))

    if matched_tids and matched_ph:
        matched_by = "both"
    elif matched_tids:
        matched_by = "task_id"
    elif matched_ph:
        matched_by = "prompt_hash"
    else:
        matched_by = "none"

    return {
        "rl_exposures": rl_max,
        "replay_exposures": rep_max,
        "ll_exposures": ll_max,
        "total_replay_ll_exposures": rep_max + ll_max,
        "matched_by": matched_by,
        "matched_task_ids": matched_tids,
        "prompt_hash": ph,
    }


def _row_unique_key(row: dict[str, Any], idx: int) -> str:
    tid = extract_primary_task_id(row)
    if tid:
        return f"id:{tid}"
    ph = compute_prompt_hash(row)
    if ph:
        return f"ph:{ph}"
    return f"row:{idx}"


def filter_strict_single_epoch_rl(
    rows: list[dict[str, Any]],
    ledger: dict[str, Any] | None,
    *,
    max_prior_rl_exposures: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Exclude rows whose prior `rl_exposures > max_prior_rl_exposures` (default: exclude `>= 1`)."""
    if not rows or ledger is None:
        uniq = {_row_unique_key(r, i) for i, r in enumerate(rows)}
        return list(rows), {
            "total_rows": len(rows),
            "kept_rows": len(rows),
            "excluded_rows": 0,
            "total_unique": len(uniq),
            "kept_unique": len(uniq),
            "excluded_unique": 0,
        }
    kept: list[dict[str, Any]] = []
    all_uniq: set[str] = set()
    kept_uniq: set[str] = set()
    excluded_uniq: set[str] = set()

    for i, row in enumerate(rows):
        uk = _row_unique_key(row, i)
        all_uniq.add(uk)
        exp = get_row_exposures(row, ledger)
        if exp["rl_exposures"] > max_prior_rl_exposures:
            excluded_uniq.add(uk)
        else:
            kept.append(row)
            kept_uniq.add(uk)

    return kept, {
        "total_rows": len(rows),
        "kept_rows": len(kept),
        "excluded_rows": len(rows) - len(kept),
        "total_unique": len(all_uniq),
        "kept_unique": len(kept_uniq),
        "excluded_unique": len(excluded_uniq),
    }


def filter_replay_or_ll_by_cap(
    rows: list[dict[str, Any]],
    ledger: dict[str, Any] | None,
    *,
    max_exposures: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Exclude replay/LL rows whose combined `(replay_exposures + ll_exposures) >= max_exposures`."""
    if not rows or ledger is None or max_exposures <= 0:
        uniq = {_row_unique_key(r, i) for i, r in enumerate(rows)}
        return list(rows), {
            "total_rows": len(rows),
            "kept_rows": len(rows),
            "excluded_rows": 0,
            "total_unique": len(uniq),
            "kept_unique": len(uniq),
            "excluded_unique": 0,
        }
    kept: list[dict[str, Any]] = []
    all_uniq: set[str] = set()
    kept_uniq: set[str] = set()
    excluded_uniq: set[str] = set()

    for i, row in enumerate(rows):
        uk = _row_unique_key(row, i)
        all_uniq.add(uk)
        exp = get_row_exposures(row, ledger, match_embedded_traj_id=False)
        if exp["total_replay_ll_exposures"] >= max_exposures:
            excluded_uniq.add(uk)
        else:
            kept.append(row)
            kept_uniq.add(uk)

    return kept, {
        "total_rows": len(rows),
        "kept_rows": len(kept),
        "excluded_rows": len(rows) - len(kept),
        "total_unique": len(all_uniq),
        "kept_unique": len(kept_uniq),
        "excluded_unique": len(excluded_uniq),
    }


def ingest_run_directory(
    run_dir: Path,
    ledger: dict[str, Any],
    *,
    repo_root: Path = _REPO_ROOT,
) -> dict[str, Any]:
    """Ingest a single historical run directory into `ledger` cleanly without guessing.

    Sources read (when present):
      1. `rollout_trajectories.jsonl`: counts 1 `rl_exposures` per unique `(step, source, task_id)`
         so GRPO group rollouts (`g0..g3`) are counted as 1 task exposure, and records both
         `task_id` and normalized first-user `prompt_hash`.
      2. `state.json` (`difficulty_sampler.task_stats`): for tasks present with `n > 0` that were
         NOT already recorded in that run's `rollout_trajectories.jsonl`, records 1 `ll_exposures`
         (when `rollout_trajectories.jsonl` exists, since only `likelihood_rl` updates `diff_sampler`
         without emitting rollout trajectories) or 1 `rl_exposures` (if no trajectory file exists).
      3. `summary.json`: captures completion/step metadata for provenance.
    """
    run_name = run_dir.name
    traj_path = run_dir / "rollout_trajectories.jsonl"
    state_path = run_dir / "state.json"
    summary_path = run_dir / "summary.json"

    summary_meta: dict[str, Any] = {}
    if summary_path.is_file():
        try:
            s_obj = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(s_obj, dict):
                summary_meta = s_obj
        except Exception:
            pass

    state_meta: dict[str, Any] = {}
    if state_path.is_file():
        try:
            st_obj = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(st_obj, dict):
                state_meta = st_obj
        except Exception:
            pass

    rl_step_keys: dict[tuple[int, str, str], list[str]] = {}
    traj_task_ids: set[str] = set()
    traj_lines = 0
    has_traj_file = traj_path.is_file() and traj_path.stat().st_size > 0

    if has_traj_file:
        with traj_path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                traj_lines += 1
                tid = extract_primary_task_id(obj)
                if not tid:
                    continue
                step = int(obj.get("step") or 0)
                stream = str(obj.get("source") or "rl").strip() or "rl"
                key = (step, stream, tid)
                bucket = rl_step_keys.setdefault(key, [])
                for ph in extract_row_prompt_hashes(obj):
                    if ph not in bucket:
                        bucket.append(ph)
                traj_task_ids.add(tid)

        for (_step, stream, tid), ph_list in sorted(rl_step_keys.items()):
            record_task_exposure(
                ledger,
                task_id=tid,
                prompt_hash=ph_list[0] if ph_list else "",
                extra_prompt_hashes=ph_list[1:],
                kind="rl",
                stream=stream,
                run_name=run_name,
                count=1,
            )

    ll_recorded = 0
    state_rl_recorded = 0
    ds = state_meta.get("difficulty_sampler")
    if isinstance(ds, dict) and isinstance(ds.get("task_stats"), dict):
        for raw_tid, stat in sorted(ds["task_stats"].items()):
            tid = str(raw_tid or "").strip()
            if not tid or tid in traj_task_ids:
                continue
            n_val = float(stat.get("n", 0.0)) if isinstance(stat, dict) else 0.0
            if n_val <= 0.0:
                continue
            if has_traj_file:
                record_task_exposure(
                    ledger,
                    task_id=tid,
                    prompt_hash="",
                    kind="ll",
                    stream="likelihood_rl",
                    run_name=run_name,
                    count=1,
                )
                ll_recorded += 1
            else:
                record_task_exposure(
                    ledger,
                    task_id=tid,
                    prompt_hash="",
                    kind="rl",
                    stream="state_task_stats",
                    run_name=run_name,
                    count=1,
                )
                state_rl_recorded += 1

    try:
        rel_dir = str(run_dir.resolve().relative_to(repo_root.resolve()))
    except Exception:
        rel_dir = str(run_dir)

    run_rec = {
        "run_dir": rel_dir,
        "traj_lines": traj_lines,
        "rl_task_exposures": len(rl_step_keys) + state_rl_recorded,
        "ll_task_exposures": ll_recorded,
        "replay_task_exposures": 0,
        "completed_step": state_meta.get("completed_step"),
        "rl_steps": summary_meta.get("rl_steps"),
        "completed": bool(state_meta.get("completed")) or ("sampler_checkpoint" in summary_meta),
        "ingested_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    _normalize_ingested_runs(ledger)[run_name] = run_rec
    return run_rec


def bootstrap_ledger(
    *,
    runs_dir: Path | str = _REPO_ROOT / "runs",
    run_glob: str = "inkling-v17-*",
    repo_root: Path = _REPO_ROOT,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a fresh ledger by scanning all matching historical `runs/inkling-v17-*` directories."""
    ledger = empty_ledger()
    rdir = Path(runs_dir)
    run_dirs = sorted(p for p in rdir.glob(run_glob) if p.is_dir())

    runs_with_exposures = 0
    total_rl_exposures = 0
    total_ll_exposures = 0
    total_traj_lines = 0

    for rd in run_dirs:
        has_any = (
            (rd / "rollout_trajectories.jsonl").is_file()
            or (rd / "state.json").is_file()
            or (rd / "summary.json").is_file()
        )
        if not has_any:
            continue
        rec = ingest_run_directory(rd, ledger, repo_root=repo_root)
        total_traj_lines += int(rec["traj_lines"])
        total_rl_exposures += int(rec["rl_task_exposures"])
        total_ll_exposures += int(rec["ll_task_exposures"])
        if rec["rl_task_exposures"] > 0 or rec["ll_task_exposures"] > 0:
            runs_with_exposures += 1

    stats = {
        "runs_scanned": len(run_dirs),
        "runs_with_exposures": runs_with_exposures,
        "total_traj_lines": total_traj_lines,
        "total_rl_exposures": total_rl_exposures,
        "total_ll_exposures": total_ll_exposures,
        "unique_tasks": len(ledger["tasks"]),
        "unique_prompt_hashes": len(ledger["prompt_hashes"]),
    }
    return ledger, stats


def audit_config(
    config_path: Path | str,
    ledger: dict[str, Any],
    *,
    repo_root: Path = _REPO_ROOT,
    max_rl_exposures: int = 1,
    max_replay_exposures: int = 0,
) -> dict[str, Any]:
    """Audit single-epoch & exposure compliance across all 5 source pools of a config JSON."""
    cfg_p = Path(config_path)
    raw = json.loads(cfg_p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a JSON object: {cfg_p}")

    pools_report: dict[str, Any] = {}
    all_rl_seen_map: dict[str, int] = {}  # unique_key -> prior rl_exposures
    any_repeat_violation = False

    for pool_key in ALL_CONFIG_POOL_KEYS:
        is_rl_pool = pool_key in RL_POOL_KEYS
        sources_cfg = raw.get(pool_key) or []
        source_reports: list[dict[str, Any]] = []
        pool_uniq_keys: dict[str, dict[str, int]] = {}

        for src in sources_cfg:
            if not isinstance(src, dict) or not src.get("path"):
                continue
            src_name = str(src.get("name") or Path(src["path"]).stem)
            src_path = Path(src["path"])
            if not src_path.is_absolute():
                src_path = repo_root / src_path

            if not src_path.is_file():
                source_reports.append({
                    "name": src_name,
                    "path": str(src["path"]),
                    "repeat": int(src.get("repeat", 1)),
                    "max_rows": src.get("max_rows"),
                    "missing": True,
                    "total_rows": 0,
                    "unique_tasks": 0,
                    "fresh_tasks": 0,
                    "already_seen_tasks": 0,
                    "rl_seen_tasks": 0,
                    "ll_seen_tasks": 0,
                    "replay_seen_tasks": 0,
                    "repeat_violations": 0,
                    "fresh_pct": 100.0,
                    "max_rl_exposures_seen": 0,
                    "max_ll_exposures_seen": 0,
                    "max_replay_exposures_seen": 0,
                })
                continue

            total_rows = 0
            src_uniq: dict[str, dict[str, int]] = {}
            with src_path.open("r", encoding="utf-8") as fh:
                for idx, raw_line in enumerate(fh):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(row, dict):
                        continue
                    total_rows += 1
                    uk = _row_unique_key(row, idx)
                    exp = get_row_exposures(row, ledger, match_embedded_traj_id=is_rl_pool)
                    prev = src_uniq.get(uk)
                    cur_counts = {
                        "rl": int(exp["rl_exposures"]),
                        "ll": int(exp["ll_exposures"]),
                        "replay": int(exp["replay_exposures"]),
                    }
                    if prev is None:
                        src_uniq[uk] = cur_counts
                    else:
                        for ck in ("rl", "ll", "replay"):
                            prev[ck] = max(prev[ck], cur_counts[ck])

                    p_prev = pool_uniq_keys.get(uk)
                    if p_prev is None:
                        pool_uniq_keys[uk] = dict(cur_counts)
                    else:
                        for ck in ("rl", "ll", "replay"):
                            p_prev[ck] = max(p_prev[ck], cur_counts[ck])

                    if is_rl_pool:
                        all_rl_seen_map[uk] = max(all_rl_seen_map.get(uk, 0), cur_counts["rl"])

            n_uniq = len(src_uniq)
            rl_seen = sum(1 for c in src_uniq.values() if c["rl"] >= 1)
            ll_seen = sum(1 for c in src_uniq.values() if c["ll"] >= 1)
            rep_seen = sum(1 for c in src_uniq.values() if c["replay"] >= 1)
            any_seen = sum(1 for c in src_uniq.values() if (c["rl"] + c["ll"] + c["replay"]) >= 1)

            if is_rl_pool:
                already_seen = rl_seen
                fresh = n_uniq - already_seen
                violations = sum(1 for c in src_uniq.values() if c["rl"] >= max_rl_exposures) if max_rl_exposures > 0 else 0
            else:
                already_seen = sum(1 for c in src_uniq.values() if (c["ll"] + c["replay"]) >= 1)
                fresh = n_uniq - already_seen
                violations = (
                    sum(1 for c in src_uniq.values() if (c["ll"] + c["replay"]) >= max_replay_exposures)
                    if max_replay_exposures > 0
                    else 0
                )

            if violations > 0:
                any_repeat_violation = True

            source_reports.append({
                "name": src_name,
                "path": str(src["path"]),
                "repeat": int(src.get("repeat", 1)),
                "max_rows": src.get("max_rows"),
                "missing": False,
                "total_rows": total_rows,
                "unique_tasks": n_uniq,
                "fresh_tasks": fresh,
                "already_seen_tasks": already_seen,
                "rl_seen_tasks": rl_seen,
                "ll_seen_tasks": ll_seen,
                "replay_seen_tasks": rep_seen,
                "any_seen_tasks": any_seen,
                "repeat_violations": violations,
                "fresh_pct": round(100.0 * fresh / n_uniq, 2) if n_uniq > 0 else 100.0,
                "max_rl_exposures_seen": max((c["rl"] for c in src_uniq.values()), default=0),
                "max_ll_exposures_seen": max((c["ll"] for c in src_uniq.values()), default=0),
                "max_replay_exposures_seen": max((c["replay"] for c in src_uniq.values()), default=0),
            })

        p_uniq = len(pool_uniq_keys)
        p_rl_seen = sum(1 for c in pool_uniq_keys.values() if c["rl"] >= 1)
        p_ll_seen = sum(1 for c in pool_uniq_keys.values() if c["ll"] >= 1)
        p_rep_seen = sum(1 for c in pool_uniq_keys.values() if c["replay"] >= 1)
        if is_rl_pool:
            p_seen = p_rl_seen
            p_fresh = p_uniq - p_seen
            p_viol = sum(1 for c in pool_uniq_keys.values() if c["rl"] >= max_rl_exposures) if max_rl_exposures > 0 else 0
        else:
            p_seen = sum(1 for c in pool_uniq_keys.values() if (c["ll"] + c["replay"]) >= 1)
            p_fresh = p_uniq - p_seen
            p_viol = (
                sum(1 for c in pool_uniq_keys.values() if (c["ll"] + c["replay"]) >= max_replay_exposures)
                if max_replay_exposures > 0
                else 0
            )

        pools_report[pool_key] = {
            "is_rl_pool": is_rl_pool,
            "sources_count": len(source_reports),
            "unique_tasks": p_uniq,
            "fresh_tasks": p_fresh,
            "already_seen_tasks": p_seen,
            "rl_seen_tasks": p_rl_seen,
            "ll_seen_tasks": p_ll_seen,
            "replay_seen_tasks": p_rep_seen,
            "repeat_violations": p_viol,
            "fresh_pct": round(100.0 * p_fresh / p_uniq, 2) if p_uniq > 0 else 100.0,
            "sources": source_reports,
        }

    rl_total_uniq = len(all_rl_seen_map)
    rl_total_seen = sum(1 for v in all_rl_seen_map.values() if v >= 1)
    rl_total_fresh = rl_total_uniq - rl_total_seen
    rl_total_viol = sum(1 for v in all_rl_seen_map.values() if v >= max_rl_exposures) if max_rl_exposures > 0 else 0

    return {
        "config_path": str(cfg_p),
        "max_rl_exposures": int(max_rl_exposures),
        "max_replay_exposures": int(max_replay_exposures),
        "single_epoch_compliant": (not any_repeat_violation),
        "rl_combined": {
            "unique_tasks": rl_total_uniq,
            "fresh_tasks": rl_total_fresh,
            "already_seen_tasks": rl_total_seen,
            "repeat_violations": rl_total_viol,
            "fresh_pct": round(100.0 * rl_total_fresh / rl_total_uniq, 2) if rl_total_uniq > 0 else 100.0,
        },
        "pools": pools_report,
    }


def format_audit_report(report: dict[str, Any]) -> str:
    """Format an `audit_config()` result as a concise, honest human-readable table."""
    lines: list[str] = []
    rc = report["rl_combined"]
    status = "PASS (single-epoch compliant)" if report["single_epoch_compliant"] else "FAIL (repeat exposures detected)"
    lines.append(f"=== Seen-Task Ledger Audit: {report['config_path']} ===")
    lines.append(
        f"Verdict: {status} | max_rl_exposures={report['max_rl_exposures']} "
        f"| max_replay_exposures={report['max_replay_exposures']}"
    )
    lines.append(
        f"Combined RL Pools (vloop+bridge+single, deduplicated): "
        f"fresh={rc['fresh_tasks']}/{rc['unique_tasks']} ({rc['fresh_pct']:.2f}%), "
        f"already_seen={rc['already_seen_tasks']}/{rc['unique_tasks']}, "
        f"violations={rc['repeat_violations']}"
    )
    lines.append("")
    for pool_key in ALL_CONFIG_POOL_KEYS:
        pr = report["pools"][pool_key]
        kind_tag = "RL" if pr["is_rl_pool"] else "LL/Replay"
        lines.append(
            f"[{pool_key}] ({kind_tag}) unique={pr['unique_tasks']} "
            f"fresh={pr['fresh_tasks']} ({pr['fresh_pct']:.2f}%) "
            f"seen={pr['already_seen_tasks']} (rl={pr['rl_seen_tasks']}, ll={pr['ll_seen_tasks']}, replay={pr['replay_seen_tasks']}) "
            f"violations={pr['repeat_violations']}"
        )
        for s in pr["sources"]:
            miss = " [MISSING]" if s["missing"] else ""
            lines.append(
                f"  - {s['name']}: unique={s['unique_tasks']} fresh={s['fresh_tasks']} ({s['fresh_pct']:.1f}%) "
                f"seen={s['already_seen_tasks']} (rl={s['rl_seen_tasks']}, ll={s['ll_seen_tasks']}, rep={s['replay_seen_tasks']}) "
                f"max_exp=(rl={s['max_rl_exposures_seen']},ll={s['max_ll_exposures_seen']},rep={s['max_replay_exposures_seen']}) "
                f"repeat={s['repeat']} viol={s['repeat_violations']}{miss}"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def _cmd_bootstrap(args: argparse.Namespace) -> int:
    out_path = args.output or args.ledger
    ledger, stats = bootstrap_ledger(
        runs_dir=args.runs_dir,
        run_glob=args.glob,
        repo_root=_REPO_ROOT,
    )
    save_ledger(ledger, out_path)
    payload = {
        "event": "seen_task_ledger_bootstrapped",
        "ledger_path": str(out_path),
        **stats,
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    ledger = load_ledger(args.ledger)
    tasks = ledger.get("tasks") or {}
    ph_map = ledger.get("prompt_hashes") or {}
    rl_tot = sum(int(v.get("rl_exposures", 0)) for v in tasks.values() if isinstance(v, dict))
    ll_tot = sum(int(v.get("ll_exposures", 0)) for v in tasks.values() if isinstance(v, dict))
    rep_tot = sum(int(v.get("replay_exposures", 0)) for v in tasks.values() if isinstance(v, dict))
    rl_multi = sum(1 for v in tasks.values() if isinstance(v, dict) and int(v.get("rl_exposures", 0)) > 1)
    top_rl = sorted(
        ((k, int(v.get("rl_exposures", 0))) for k, v in tasks.items() if isinstance(v, dict) and int(v.get("rl_exposures", 0)) > 0),
        key=lambda kv: (-kv[1], kv[0]),
    )[:10]
    print(json.dumps({
        "ledger_path": str(args.ledger),
        "schema_version": ledger.get("schema_version"),
        "updated_at": ledger.get("updated_at"),
        "ingested_runs": len(ledger.get("ingested_runs") or {}),
        "unique_tasks": len(tasks),
        "unique_prompt_hashes": len(ph_map),
        "total_rl_exposures": rl_tot,
        "total_ll_exposures": ll_tot,
        "total_replay_exposures": rep_tot,
        "tasks_with_gt1_rl_exposure": rl_multi,
        "top_rl_repeated_tasks": [{"task_id": k, "rl_exposures": v} for k, v in top_rl],
    }, indent=2))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    ledger = load_ledger(args.ledger)
    report = audit_config(
        args.config,
        ledger,
        repo_root=_REPO_ROOT,
        max_rl_exposures=args.max_rl_exposures,
        max_replay_exposures=args.max_replay_exposures,
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_audit_report(report))
    if args.fail_on_repeat and not report["single_epoch_compliant"]:
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--ledger",
        type=Path,
        default=DEFAULT_LEDGER_PATH,
        help=f"Path to persistent seen-task ledger JSON (default: {DEFAULT_LEDGER_PATH})",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_boot = sub.add_parser("bootstrap", help="Populate ledger from historical runs/inkling-v17-* directories")
    p_boot.add_argument("--runs-dir", type=Path, default=_REPO_ROOT / "runs", help="Directory containing run folders")
    p_boot.add_argument("--glob", type=str, default="inkling-v17-*", help="Glob pattern under --runs-dir")
    p_boot.add_argument("--output", type=Path, default=None, help="Optional output path (defaults to --ledger)")
    p_boot.set_defaults(func=_cmd_bootstrap)

    p_stats = sub.add_parser("stats", help="Print ledger statistics")
    p_stats.set_defaults(func=_cmd_stats)

    p_audit = sub.add_parser("audit", help="Audit single-epoch compliance of a candidate training config JSON")
    p_audit.add_argument("config", type=Path, help="Candidate training config JSON path")
    p_audit.add_argument(
        "--max-rl-exposures",
        type=int,
        default=1,
        help="Max allowed total RL exposures per task (default: 1 => tasks with >=1 prior RL exposure fail)",
    )
    p_audit.add_argument(
        "--max-replay-exposures",
        type=int,
        default=0,
        help="Optional max allowed combined LL+replay exposures (default: 0 = report-only)",
    )
    p_audit.add_argument(
        "--fail-on-repeat",
        action="store_true",
        help="Exit with code 1 if any source exceeds exposure caps",
    )
    p_audit.add_argument("--json", action="store_true", help="Emit full JSON report to stdout")
    p_audit.add_argument("--json-out", type=Path, default=None, help="Optional path to save JSON report")
    p_audit.set_defaults(func=_cmd_audit)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
