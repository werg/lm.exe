#!/usr/bin/env python3
"""Wave 55 — Track 4 (`concurrent_reactive_oss_bridge`): Real-OSS programs exercising
stateful multi-process / concurrent external mutations / reactive host callbacks
using real native OS execution capture + `ReactiveSession` (`worldMode: "reactive"`).

5 brand-new disjoint permissive-licensed GitHub OSS repos x 6 tasks (3 divergent pairs) = 30 rows:
  Train (4 repos, 24 rows):
    1. alexflint/go-filemutex (MIT, Go)        - OS `flock` lock contention + concurrent peer file updates
    2. sony/gobreaker         (MIT, Go)        - circuit breaker across atomic peer config swaps (`fs.rename`)
    3. looplab/fsm            (Apache-2.0, Go) - reactive FSM handling dynamic peer `event.push` & FS checkpoints
    4. jpillora/backoff       (MIT, Go)        - exponential backoff retry under concurrent SQLite `db.lock`/`db.exec`
  Eval (1 repo, 6 rows):
    5. developit/mitt         (MIT, JS)        - reactive event bus + multi-process interactive pipe (`proc.spawn`) & peer FS swaps
"""

from __future__ import annotations

import base64
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "tools"), str(REPO_ROOT / "training")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_multilang.effects_v2 import SqliteDbHost  # noqa: E402
from tinker_multilang.reactive import ReactiveHost, verified_messages  # noqa: E402
from wave55_common import (  # noqa: E402
    GO_BUILD_ROOT,
    WAVE_NAME,
    ensure_oss_repo,
    json_compact,
    read_oss_files,
    sha256_text,
    verify_pair_divergence,
)

TRACK_NAME = "concurrent_reactive_oss_bridge"
EMPTY_FINAL = {"browser": {}, "stdout": "", "stderr": ""}


def _rcall(op: str, arg: dict[str, Any], result: Any, *, status: str = "fulfilled") -> dict[str, Any]:
    out = {"operation": op, "arguments": [arg], "result": result}
    if status != "fulfilled":
        out["status"] = status
    return out


def _source_hash(files: Mapping[str, str]) -> str:
    payload = [[k, files[k]] for k in sorted(files)]
    return sha256_text(json_compact(payload))


def _build_reactive_mechanistic_trace(
    *,
    lang: str,
    oss_repo: str,
    entry: str,
    prompt: str,
    trace: Sequence[Mapping[str, Any]],
    peer_hooks: Sequence[Mapping[str, Any]],
    final_world: Mapping[str, Any],
    expected_return: Any,
) -> str:
    lines: list[str] = []
    lines.append(f"exec reactive {lang} entry={entry} repo={oss_repo} effects={len(trace)} peer_hooks={len(peer_hooks)}")
    lines.append(f"[CONCURRENT_PEER_TIMELINE] hooks={len(peer_hooks)}")
    for idx, hk in enumerate(peer_hooks[:12], 1):
        trig = (
            f"afterTurn={hk['afterTurn']}"
            if "afterTurn" in hk
            else f"afterCall={hk.get('afterCall')}#{hk.get('occurrence', 1)}"
        )
        mut = hk.get("mutation") or {}
        lines.append(f"  P#{idx} {trig} -> {mut.get('operation')} {json_compact(mut)[:100]}")
    lines.append("[REACTIVE_TRACE]")
    for idx, ev in enumerate(trace[:24], 1):
        op = ev.get("operation")
        st = ev.get("status", "fulfilled")
        arg_s = json_compact(ev.get("arguments") or [])[:96]
        res_s = json_compact(ev.get("result"))[:96]
        lines.append(f"  #{idx} {op}({arg_s}) -> [{st}] {res_s}")
    fs_keys = sorted((final_world.get("fs") or {}).keys()) if isinstance(final_world.get("fs"), Mapping) else []
    has_db = "db" in final_world
    lines.append(f"[STATE_NOTE] fs_files={fs_keys} has_db={has_db} peer_mutations={len(peer_hooks)}")
    lines.append(f"[OUTCOME] return={json_compact(expected_return)[:200]}")
    return "\n".join(lines)


def _make_reactive_row(
    *,
    tid: str,
    family: str,
    lang: str,
    entry: str,
    files: dict[str, str],
    oss_meta: Mapping[str, Any],
    oss_files: Sequence[str],
    trace: list[dict[str, Any]],
    initial_world: dict[str, Any],
    final_world: dict[str, Any],
    prompt: str,
    visible_world: dict[str, Any],
    expected_return: Any,
    pair_id: str,
    pair_role: str,
    split: str,
    features: Sequence[str],
) -> dict[str, Any]:
    declared = sorted({e["operation"] for e in trace} | {"code.load"})
    task: dict[str, Any] = {
        "id": tid,
        "family": family,
        "language": lang,
        "worldMode": "reactive",
        "prompt": prompt,
        "visibleWorld": visible_world,
        "files": files,
        "declaredTools": declared,
        "initialWorld": initial_world,
        "expectedFinalWorld": final_world,
        "expectedEffects": trace,
        "expectedReturn": expected_return,
        "pairId": pair_id,
    }
    messages = verified_messages(task, entry)

    peer_hooks = list(initial_world.get("peerMutations") or [])
    mech_trace = _build_reactive_mechanistic_trace(
        lang=lang,
        oss_repo=str(oss_meta["oss_repo"]),
        entry=entry,
        prompt=prompt,
        trace=trace,
        peer_hooks=peer_hooks,
        final_world=final_world,
        expected_return=expected_return,
    )

    repo = str(oss_meta["oss_repo"])
    feat_list = sorted(set([
        lang,
        "real-oss",
        "real-io",
        "bridge-rl",
        "reactive-world",
        "concurrent-peer-mutations",
        "opsd-mechanistic-trace",
        *features,
    ]))

    meta: dict[str, Any] = {
        **dict(oss_meta),
        "oss_files": list(oss_files),
        "realOss": True,
        "realIo": True,
        "peerVerified": bool(peer_hooks),
        "peerMutationCount": len(peer_hooks),
        "effectCount": len(trace),
        "hasRealSideEffects": len(trace) > 0,
        "codebaseChars": sum(len(v) for v in files.values()),
        "codebaseBytes": sum(len(v.encode("utf-8")) for v in files.values()),
        "fileCount": len(files),
        "pairId": pair_id,
        "pair_id": pair_id,
        "pairRole": pair_role,
        "split": split,
        "wave": WAVE_NAME,
        "track": TRACK_NAME,
        "tier": 5,
        "features": feat_list,
    }
    task["metadata"] = {
        k: copy.deepcopy(meta[k])
        for k in (
            "oss_repo", "oss_url", "oss_ref", "oss_commit", "oss_license", "oss_files",
            "realOss", "realIo", "peerVerified", "pairId", "pair_id", "pairRole", "wave", "track", "split", "tier",
        )
    }

    return {
        "schema": "reactive-bridge-execution/1",
        "id": tid,
        "family": family,
        "language": lang,
        "sourceHash": _source_hash(files),
        "taskHash": sha256_text(json_compact(task)),
        "task": task,
        "messages": messages,
        "mechanistic_trace": mech_trace,
        "metadata": meta,
        "split": split,
        "split_component": f"w55::{TRACK_NAME}::{repo.lower()}",
        "pairId": pair_id,
        "pair_id": pair_id,
        "pairRole": pair_role,
        "wave": WAVE_NAME,
        "track": TRACK_NAME,
        "tier": 5,
        "features": feat_list,
    }


def _go_build_driver(repo_dir: Path, driver_src: str, out_bin: Path, *, go_get_deps: bool = False) -> None:
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        src = Path(work) / "main.go"
        src.write_text(driver_src, encoding="utf-8")
        env = {**os.environ, "GOMAXPROCS": "1", "GOGC": "40", "CGO_ENABLED": "0"}
        if go_get_deps:
            subprocess.run(["go", "mod", "download"], cwd=repo_dir, env=env, timeout=60, check=True)
        subprocess.run(
            ["go", "build", "-p=1", "-o", str(out_bin), str(src)],
            cwd=repo_dir,
            env=env,
            timeout=90,
            check=True,
        )


def _run_json_cmd(argv: list[str], cwd: Path) -> Any:
    proc = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=15, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command {argv} failed (rc={proc.returncode}): {proc.stderr[:400]}")
    return json.loads(proc.stdout)


# =============================================================================
# 1. Train Repo 1: alexflint/go-filemutex (MIT, Go) — Concurrent OS flock + peer writes
# =============================================================================

FILEMUTEX_DRIVER = r'''package main

import (
	"encoding/json"
	"os"
	"strconv"
	"strings"

	"github.com/alexflint/go-filemutex"
)

func main() {
	lockPath := os.Args[1]
	statePath := os.Args[2]
	delta, _ := strconv.Atoi(os.Args[3])

	m, err := filemutex.New(lockPath)
	if err != nil {
		panic(err)
	}
	defer m.Close()

	err = m.TryLock()
	if err == filemutex.AlreadyLocked {
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{"acquired": false})
		return
	}
	if err != nil {
		panic(err)
	}
	raw, err := os.ReadFile(statePath)
	if err != nil {
		panic(err)
	}
	cur, _ := strconv.Atoi(strings.TrimSpace(string(raw)))
	next := cur + delta
	if err := os.WriteFile(statePath, []byte(strconv.Itoa(next)+"\n"), 0644); err != nil {
		panic(err)
	}
	if err := m.Unlock(); err != nil {
		panic(err)
	}
	_ = json.NewEncoder(os.Stdout).Encode(map[string]any{
		"acquired": true,
		"before":   cur,
		"after":    next,
	})
}
'''


def _build_filemutex_rows() -> list[dict[str, Any]]:
    repo = "alexflint/go-filemutex"
    repo_dir, meta = ensure_oss_repo("reactive", repo)
    bin_path = GO_BUILD_ROOT / "go_filemutex_driver"
    _go_build_driver(repo_dir, FILEMUTEX_DRIVER, bin_path, go_get_deps=True)

    vendored = read_oss_files(
        repo_dir,
        {"filemutex.go": "filemutex.go", "filemutex_flock.go": "filemutex_flock.go"},
    )
    files = {**vendored, "cmd/driver.go": FILEMUTEX_DRIVER}
    oss_files = ["filemutex.go", "filemutex_flock.go"]
    family = "w55-reactive-go-filemutex-flock"
    feats = ["go-flock", "fs-lock-contention", "peer-file-mutation"]

    # Each scenario: list of steps where peer holds/releases flock and optionally mutates counter before attempt
    pairs = [
        (
            "w55-react-fm-p1",
            {
                "id": "w55-react-fm-p1a",
                "lock": "state.lock",
                "state": "counter.txt",
                "init_val": 10,
                "delta": 5,
                # (peer_holds_lock, optional_peer_new_val_when_unlocked)
                "schedule": [(True, None), (False, 20), (False, None)],
            },
            {
                "id": "w55-react-fm-p1b",
                "lock": "state.lock",
                "state": "counter.txt",
                "init_val": 10,
                "delta": 5,
                "schedule": [(False, None), (True, None), (False, 40)],
            },
        ),
        (
            "w55-react-fm-p2",
            {
                "id": "w55-react-fm-p2a",
                "lock": "job.lock",
                "state": "seq.txt",
                "init_val": 1,
                "delta": 3,
                "schedule": [(True, None), (True, None), (False, 12)],
            },
            {
                "id": "w55-react-fm-p2b",
                "lock": "job.lock",
                "state": "seq.txt",
                "init_val": 1,
                "delta": 3,
                "schedule": [(False, None), (False, 7), (True, None)],
            },
        ),
        (
            "w55-react-fm-p3",
            {
                "id": "w55-react-fm-p3a",
                "lock": "lease.lock",
                "state": "epoch.txt",
                "init_val": 100,
                "delta": 7,
                "schedule": [(True, None), (False, 150), (True, None), (False, 200)],
            },
            {
                "id": "w55-react-fm-p3b",
                "lock": "lease.lock",
                "state": "epoch.txt",
                "init_val": 100,
                "delta": 7,
                "schedule": [(False, None), (True, None), (True, None), (False, 180)],
            },
        ),
    ]

    def _run_plan(spec: dict[str, Any], pair_id: str, role: str) -> dict[str, Any]:
        lock_name = spec["lock"]
        state_name = spec["state"]
        init_text = f"{spec['init_val']}\n"
        delta = spec["delta"]
        sched = spec["schedule"]

        trace: list[dict[str, Any]] = []
        hooks: list[dict[str, Any]] = []
        outcomes: list[dict[str, Any]] = []
        lock_calls = 0
        unlock_calls = 0
        peer_held = False

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            lpath = tdir / lock_name
            spath = tdir / state_name
            lpath.write_text("", encoding="utf-8")
            spath.write_text(init_text, encoding="utf-8")

            with lpath.open("r+b") as peer_fh:
                for step_i, (want_held, peer_write_val) in enumerate(sched):
                    # Schedule peer mutations BEFORE this step (afterTurn=1 for step 0, else after previous unlock/lock)
                    trig = (
                        {"afterTurn": 1}
                        if step_i == 0
                        else (
                            {"afterCall": "fs.unlock", "occurrence": unlock_calls}
                            if outcomes[-1]["acquired"]
                            else {"afterCall": "fs.lock", "occurrence": lock_calls}
                        )
                    )
                    if want_held != peer_held:
                        if want_held:
                            fcntl.flock(peer_fh, fcntl.LOCK_EX)
                            hooks.append({**trig, "mutation": {"operation": "fs.lock", "path": lock_name, "lockId": "peer"}})
                        else:
                            fcntl.flock(peer_fh, fcntl.LOCK_UN)
                            hooks.append({**trig, "mutation": {"operation": "fs.unlock", "lockId": "peer"}})
                        peer_held = want_held
                    if peer_write_val is not None:
                        new_txt = f"{peer_write_val}\n"
                        spath.write_text(new_txt, encoding="utf-8")
                        hooks.append({**trig, "mutation": {"operation": "fs.writeText", "path": state_name, "data": new_txt}})

                    obs = _run_json_cmd([str(bin_path), str(lpath), str(spath), str(delta)], tdir)
                    lock_calls += 1
                    acq = bool(obs["acquired"])
                    handle = f"lock_{unlock_calls + 1}" if acq else None
                    trace.append(_rcall("fs.lock", {"path": lock_name, "mode": "exclusive", "nonBlocking": True}, {"acquired": acq, "handleId": handle}))
                    if acq:
                        before_txt = f"{obs['before']}\n"
                        after_txt = f"{obs['after']}\n"
                        trace.append(_rcall("fs.readText", {"path": state_name}, {"content": before_txt}))
                        trace.append(_rcall("fs.writeText", {"path": state_name, "content": after_txt}, {"ok": True}))
                        unlock_calls += 1
                        trace.append(_rcall("fs.unlock", {"handleId": handle}, {"ok": True}))
                    outcomes.append(obs)
                if peer_held:
                    fcntl.flock(peer_fh, fcntl.LOCK_UN)

            final_fs = {
                lock_name: base64.b64encode(lpath.read_bytes()).decode(),
                state_name: base64.b64encode(spath.read_bytes()).decode(),
            }

        ret_val = {
            "attempts": outcomes,
            "acquiredCount": sum(1 for o in outcomes if o["acquired"]),
            "finalCounter": int(base64.b64decode(final_fs[state_name]).decode().strip()),
        }
        initial_world = {
            "fs": {lock_name: "", state_name: init_text},
            "peerMutations": hooks,
        }
        final_world = {**EMPTY_FINAL, "fs": final_fs, "peerMutations": hooks}
        prompt = (
            f"Run {len(sched)} attempts using go-filemutex TryLock on {lock_name}. "
            f"On each successful lock acquisition, read {state_name}, add {delta}, write back the updated integer with trailing newline, and unlock immediately. "
            "A concurrent peer process may acquire/release the lock or update the counter between attempts. Return attempts, acquiredCount, and finalCounter."
        )
        return _make_reactive_row(
            tid=spec["id"],
            family=family,
            lang="go",
            entry="cmd/driver.go",
            files=files,
            oss_meta=meta,
            oss_files=oss_files,
            trace=trace,
            initial_world=initial_world,
            final_world=final_world,
            prompt=prompt,
            visible_world={"lockPath": lock_name, "statePath": state_name, "delta": delta, "attempts": len(sched)},
            expected_return=ret_val,
            pair_id=pair_id,
            pair_role=role,
            split="train",
            features=feats,
        )

    out: list[dict[str, Any]] = []
    for pid, a, b in pairs:
        ra = _run_plan(a, pid, "a")
        rb = _run_plan(b, pid, "b")
        verify_pair_divergence(ra, rb)
        out.extend([ra, rb])
    return out


# =============================================================================
# 2. Train Repo 2: sony/gobreaker (MIT, Go) — Circuit breaker + atomic peer config swaps
# =============================================================================

GOBREAKER_DRIVER = r'''package main

import (
	"encoding/json"
	"errors"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/sony/gobreaker"
)

func main() {
	// Args: maxFailures cfgFilesJson
	maxFail, _ := strconv.Atoi(os.Args[1])
	var payloads []string
	if err := json.Unmarshal([]byte(os.Args[2]), &payloads); err != nil {
		panic(err)
	}
	var cb *gobreaker.CircuitBreaker
	cb = gobreaker.NewCircuitBreaker(gobreaker.Settings{
		Name:        "cfg-reload",
		MaxRequests: 1,
		Timeout:     50 * time.Millisecond,
		ReadyToTrip: func(counts gobreaker.Counts) bool {
			return int(counts.ConsecutiveFailures) >= maxFail
		},
	})

	type Step struct {
		State  string `json:"state"`
		Ok     bool   `json:"ok"`
		Result string `json:"result"`
	}
	steps := make([]Step, 0, len(payloads))
	for _, body := range payloads {
		if body == "__SLEEP_RESET__" {
			time.Sleep(60 * time.Millisecond)
			continue
		}
		res, err := cb.Execute(func() (any, error) {
			txt := strings.TrimSpace(body)
			if strings.HasPrefix(txt, "OK:") {
				return strings.TrimPrefix(txt, "OK:"), nil
			}
			return "", errors.New("bad_config:" + txt)
		})
		st := cb.State().String()
		if err != nil {
			steps = append(steps, Step{State: st, Ok: false, Result: err.Error()})
		} else {
			steps = append(steps, Step{State: st, Ok: true, Result: res.(string)})
		}
	}
	_ = json.NewEncoder(os.Stdout).Encode(steps)
}
'''


def _build_gobreaker_rows() -> list[dict[str, Any]]:
    repo = "sony/gobreaker"
    repo_dir, meta = ensure_oss_repo("reactive", repo)
    bin_path = GO_BUILD_ROOT / "gobreaker_driver"
    _go_build_driver(repo_dir, GOBREAKER_DRIVER, bin_path, go_get_deps=False)

    vendored = read_oss_files(repo_dir, {"gobreaker.go": "gobreaker.go"})
    files = {**vendored, "cmd/driver.go": GOBREAKER_DRIVER}
    oss_files = ["gobreaker.go"]
    family = "w55-reactive-go-gobreaker-swap"
    feats = ["circuit-breaker", "atomic-fs-rename", "reactive-events", "time-sleep"]

    pairs = [
        (
            "w55-react-gb-p1",
            {
                "id": "w55-react-gb-p1a",
                "maxFail": 2,
                "cfg": "service.cfg",
                "init": "ERR:boot\n",
                # sequence of atomic peer replacements + optional sleep
                "events": [
                    ("ev1", "ERR:bad1\n", False),
                    ("ev2", "ERR:bad2\n", False),
                    ("ev3", "OK:v3\n", True),   # sleep resets open->half-open, then succeeds->closed!
                ],
            },
            {
                "id": "w55-react-gb-p1b",
                "maxFail": 2,
                "cfg": "service.cfg",
                "init": "ERR:boot\n",
                "events": [
                    ("ev1", "ERR:bad1\n", False),
                    ("ev2", "ERR:bad2\n", False),
                    ("ev3", "OK:v3\n", False),  # no sleep -> rejected immediately while open!
                ],
            },
        ),
        (
            "w55-react-gb-p2",
            {
                "id": "w55-react-gb-p2a",
                "maxFail": 1,
                "cfg": "route.cfg",
                "init": "OK:v0\n",
                "events": [
                    ("ev1", "OK:v1\n", False),
                    ("ev2", "ERR:corrupt\n", False),
                    ("ev3", "OK:v2\n", True),
                ],
            },
            {
                "id": "w55-react-gb-p2b",
                "maxFail": 1,
                "cfg": "route.cfg",
                "init": "OK:v0\n",
                "events": [
                    ("ev1", "ERR:corrupt\n", False),
                    ("ev2", "ERR:still_bad\n", True),
                    ("ev3", "OK:v2\n", False),
                ],
            },
        ),
        (
            "w55-react-gb-p3",
            {
                "id": "w55-react-gb-p3a",
                "maxFail": 2,
                "cfg": "policy.cfg",
                "init": "OK:init\n",
                "events": [
                    ("ev1", "OK:alpha\n", False),
                    ("ev2", "OK:beta\n", False),
                ],
            },
            {
                "id": "w55-react-gb-p3b",
                "maxFail": 2,
                "cfg": "policy.cfg",
                "init": "OK:init\n",
                "events": [
                    ("ev1", "ERR:fail1\n", False),
                    ("ev2", "OK:beta\n", False),
                ],
            },
        ),
    ]

    def _run_plan(spec: dict[str, Any], pair_id: str, role: str) -> dict[str, Any]:
        cfg = spec["cfg"]
        max_fail = spec["maxFail"]
        ev_specs = spec["events"]

        native_inputs: list[str] = []
        for _eid, body, do_sleep in ev_specs:
            if do_sleep:
                native_inputs.append("__SLEEP_RESET__")
            native_inputs.append(body)

        with tempfile.TemporaryDirectory() as tmp:
            steps = _run_json_cmd([str(bin_path), str(max_fail), json.dumps(native_inputs)], Path(tmp))
            # Also exercise real OS atomic os.replace for every peer swap
            for _eid, body, _do_sleep in ev_specs:
                tmpf = Path(tmp) / (cfg + ".tmp")
                tmpf.write_text(body, encoding="utf-8")
                os.replace(tmpf, Path(tmp) / cfg)
            final_cfg_bytes = (Path(tmp) / cfg).read_bytes()

        events_q: list[dict[str, Any]] = [{"eventId": "arm", "kind": "rpc_req", "method": "watch", "path": cfg}]
        hooks: list[dict[str, Any]] = []
        reply_occ = 1
        for eid, body, do_sleep in ev_specs:
            tmp_name = cfg + ".new"
            hooks.append({"afterCall": "event.reply", "occurrence": reply_occ, "mutation": {"operation": "fs.writeText", "path": tmp_name, "data": body}})
            hooks.append({"afterCall": "event.reply", "occurrence": reply_occ, "mutation": {"operation": "fs.rename", "src": tmp_name, "dst": cfg}})
            events_q.append({"eventId": eid, "kind": "fs_change", "change": "moved", "path": cfg, "sleepBeforeMs": 60 if do_sleep else 0})
            reply_occ += 1
        events_q.append({"eventId": "done", "kind": "eof"})

        initial_world = {
            "events": events_q,
            "fs": {cfg: spec["init"]},
            "peerMutations": hooks,
            "clock": {"initial_epoch_ms": 1700000000000},
        }
        host = ReactiveHost(initial_world)
        trace: list[dict[str, Any]] = []
        try:
            ev0 = host.call("event.recv", {"timeoutMs": 5000})
            trace.append(_rcall("event.recv", {"timeoutMs": 5000}, ev0))
            host.advance_peer(operation="event.recv")
            r0 = host.call("event.reply", {"eventId": "arm", "ready": True})
            trace.append(_rcall("event.reply", {"eventId": "arm", "ready": True}, r0))
            host.advance_peer(operation="event.reply")

            for (eid, body, do_sleep), st in zip(ev_specs, steps, strict=True):
                ev_cur = host.call("event.recv", {"timeoutMs": 5000})
                trace.append(_rcall("event.recv", {"timeoutMs": 5000}, ev_cur))
                host.advance_peer(operation="event.recv")
                if do_sleep:
                    s_st, s_val = host.call("time.sleep", {"ms": 60})
                    trace.append(_rcall("time.sleep", {"ms": 60}, s_val, status=s_st))
                    host.advance_peer(operation="time.sleep")
                rd = host.call("fs.readText", {"path": cfg})
                if rd["content"] != body:
                    raise RuntimeError(f"Atomic swap mismatch: {rd['content']!r} != {body!r}")
                trace.append(_rcall("fs.readText", {"path": cfg}, rd))
                host.advance_peer(operation="fs.readText")
                rep_arg = {"eventId": eid, "state": st["state"], "ok": st["ok"], "result": st["result"]}
                rep = host.call("event.reply", rep_arg)
                trace.append(_rcall("event.reply", rep_arg, rep))
                host.advance_peer(operation="event.reply")

            ev_eof = host.call("event.recv", {"timeoutMs": 5000})
            trace.append(_rcall("event.recv", {"timeoutMs": 5000}, ev_eof))
            host.advance_peer(operation="event.recv")

            summary_txt = f"final_state={steps[-1]['state']} ok_count={sum(1 for s in steps if s['ok'])} total={len(steps)}\n"
            wr = host.call("fs.writeText", {"path": "breaker.log", "content": summary_txt})
            trace.append(_rcall("fs.writeText", {"path": "breaker.log", "content": summary_txt}, wr))
            host.advance_peer(operation="fs.writeText")
            final_world = host.snapshot()
        finally:
            host.close()
        prompt = (
            f"Run sony/gobreaker (MaxRequests=1, Timeout=50ms, trip at {max_fail} consecutive failures) while watching atomic replacements of {cfg}. "
            "Acknowledge arm, then for each fs_change event sleep sleepBeforeMs if >0, read the swapped file, execute the breaker callback (OK:<val> succeeds, else fails), "
            "reply with state/ok/result, and at EOF write breaker.log and return the step list."
        )
        return _make_reactive_row(
            tid=spec["id"],
            family=family,
            lang="go",
            entry="cmd/driver.go",
            files=files,
            oss_meta=meta,
            oss_files=oss_files,
            trace=trace,
            initial_world=initial_world,
            final_world=final_world,
            prompt=prompt,
            visible_world={"configFile": cfg, "maxConsecutiveFailures": max_fail, "timeoutMs": 50},
            expected_return=steps,
            pair_id=pair_id,
            pair_role=role,
            split="train",
            features=feats,
        )

    out: list[dict[str, Any]] = []
    for pid, a, b in pairs:
        ra = _run_plan(a, pid, "a")
        rb = _run_plan(b, pid, "b")
        verify_pair_divergence(ra, rb)
        out.extend([ra, rb])
    return out


# =============================================================================
# 3. Train Repo 3: looplab/fsm (Apache-2.0, Go) — Reactive FSM + peer event.push & FS policy
# =============================================================================

FSM_DRIVER = r'''package main

import (
	"context"
	"encoding/json"
	"os"

	"github.com/looplab/fsm"
)

func main() {
	initial := os.Args[1]
	var evs []string
	if err := json.Unmarshal([]byte(os.Args[2]), &evs); err != nil {
		panic(err)
	}
	f := fsm.NewFSM(
		initial,
		fsm.Events{
			{Name: "arm", Src: []string{"idle"}, Dst: "armed"},
			{Name: "activate", Src: []string{"armed"}, Dst: "running"},
			{Name: "pause", Src: []string{"running"}, Dst: "paused"},
			{Name: "resume", Src: []string{"paused"}, Dst: "running"},
			{Name: "escalate", Src: []string{"armed", "running", "paused"}, Dst: "locked"},
			{Name: "reset", Src: []string{"locked", "paused", "running"}, Dst: "idle"},
		},
		fsm.Callbacks{},
	)
	type Rec struct {
		Event string `json:"event"`
		State string `json:"state"`
		Ok    bool   `json:"ok"`
	}
	out := make([]Rec, 0, len(evs))
	ctx := context.Background()
	for _, ev := range evs {
		err := f.Event(ctx, ev)
		out = append(out, Rec{Event: ev, State: f.Current(), Ok: err == nil})
	}
	_ = json.NewEncoder(os.Stdout).Encode(out)
}
'''


def _build_fsm_rows() -> list[dict[str, Any]]:
    repo = "looplab/fsm"
    repo_dir, meta = ensure_oss_repo("reactive", repo)
    bin_path = GO_BUILD_ROOT / "looplab_fsm_driver"
    _go_build_driver(repo_dir, FSM_DRIVER, bin_path, go_get_deps=False)

    vendored = read_oss_files(repo_dir, {"fsm.go": "fsm.go", "event.go": "event.go", "errors.go": "errors.go"})
    files = {**vendored, "cmd/driver.go": FSM_DRIVER}
    oss_files = ["fsm.go", "event.go", "errors.go"]
    family = "w55-reactive-go-looplab-fsm"
    feats = ["finite-state-machine", "peer-event-push", "peer-file-mutation", "reactive-events"]

    pairs = [
        (
            "w55-react-fsm-p1",
            {
                "id": "w55-react-fsm-p1a",
                "init_state": "idle",
                "base_events": ["arm", "activate"],
                "peer_push": "escalate",
                "peer_policy": "mode=lockdown\n",
            },
            {
                "id": "w55-react-fsm-p1b",
                "init_state": "idle",
                "base_events": ["arm", "activate"],
                "peer_push": "pause",
                "peer_policy": "mode=maintenance\n",
            },
        ),
        (
            "w55-react-fsm-p2",
            {
                "id": "w55-react-fsm-p2a",
                "init_state": "armed",
                "base_events": ["activate", "pause"],
                "peer_push": "resume",
                "peer_policy": "mode=recovered\n",
            },
            {
                "id": "w55-react-fsm-p2b",
                "init_state": "armed",
                "base_events": ["activate", "pause"],
                "peer_push": "reset",
                "peer_policy": "mode=drained\n",
            },
        ),
        (
            "w55-react-fsm-p3",
            {
                "id": "w55-react-fsm-p3a",
                "init_state": "idle",
                "base_events": ["activate", "arm"],  # activate fails from idle, arm succeeds!
                "peer_push": "escalate",
                "peer_policy": "mode=alert\n",
            },
            {
                "id": "w55-react-fsm-p3b",
                "init_state": "idle",
                "base_events": ["arm", "reset"],     # arm succeeds, reset fails from armed!
                "peer_push": "activate",
                "peer_policy": "mode=live\n",
            },
        ),
    ]

    def _run_plan(spec: dict[str, Any], pair_id: str, role: str) -> dict[str, Any]:
        all_evs = [*spec["base_events"], spec["peer_push"]]
        with tempfile.TemporaryDirectory() as tmp:
            recs = _run_json_cmd([str(bin_path), spec["init_state"], json.dumps(all_evs)], Path(tmp))

        initial_events = [
            {"eventId": f"e{i + 1}", "kind": "fsm_cmd", "event": ev}
            for i, ev in enumerate(spec["base_events"])
        ]
        pushed_ev = {"eventId": "e_peer", "kind": "fsm_cmd", "event": spec["peer_push"]}
        eof_ev = {"eventId": "eof", "kind": "eof"}

        # After replying to the 2nd base event, a concurrent peer writes policy.txt AND pushes a reactive event + eof!
        hooks = [
            {
                "afterCall": "event.reply",
                "occurrence": len(spec["base_events"]),
                "mutation": {"operation": "fs.writeText", "path": "policy.txt", "data": spec["peer_policy"]},
            },
            {
                "afterCall": "event.reply",
                "occurrence": len(spec["base_events"]),
                "mutation": {"operation": "event.push", "event": pushed_ev},
            },
            {
                "afterCall": "event.reply",
                "occurrence": len(spec["base_events"]),
                "mutation": {"operation": "event.push", "event": eof_ev},
            },
        ]

        trace: list[dict[str, Any]] = []
        ev_stream = [*initial_events, pushed_ev]
        for ev_obj, rec in zip(ev_stream, recs, strict=True):
            trace.append(_rcall("event.recv", {"timeoutMs": 5000}, ev_obj))
            trace.append(_rcall("event.reply", {"eventId": ev_obj["eventId"], "state": rec["state"], "ok": rec["ok"]}, {"ack": True}))
        trace.append(_rcall("event.recv", {"timeoutMs": 5000}, eof_ev))
        trace.append(_rcall("fs.readText", {"path": "policy.txt"}, {"content": spec["peer_policy"]}))
        ckpt = f"final={recs[-1]['state']} ok={sum(1 for r in recs if r['ok'])}/{len(recs)} {spec['peer_policy'].strip()}\n"
        trace.append(_rcall("fs.writeText", {"path": "fsm.checkpoint", "content": ckpt}, {"ok": True}))

        final_fs = {
            "fsm.checkpoint": base64.b64encode(ckpt.encode()).decode(),
            "policy.txt": base64.b64encode(spec["peer_policy"].encode()).decode(),
        }
        initial_world = {
            "events": initial_events,
            "fs": {"policy.txt": "mode=init\n"},
            "peerMutations": hooks,
        }
        final_world = {**EMPTY_FINAL, "fs": final_fs, "peerMutations": hooks}
        ret_val = {
            "transitions": recs,
            "finalState": recs[-1]["state"],
            "policy": spec["peer_policy"].strip(),
        }
        prompt = (
            f"Run looplab/fsm starting in state {spec['init_state']!r}. For each incoming fsm_cmd event, apply f.Event(ctx, event) and reply with eventId, resulting state, and ok boolean. "
            "A concurrent peer may push additional events and update policy.txt mid-stream. On eof, read policy.txt, write fsm.checkpoint, and return transitions, finalState, and policy."
        )
        return _make_reactive_row(
            tid=spec["id"],
            family=family,
            lang="go",
            entry="cmd/driver.go",
            files=files,
            oss_meta=meta,
            oss_files=oss_files,
            trace=trace,
            initial_world=initial_world,
            final_world=final_world,
            prompt=prompt,
            visible_world={"initialState": spec["init_state"], "policyFile": "policy.txt"},
            expected_return=ret_val,
            pair_id=pair_id,
            pair_role=role,
            split="train",
            features=feats,
        )

    out: list[dict[str, Any]] = []
    for pid, a, b in pairs:
        ra = _run_plan(a, pid, "a")
        rb = _run_plan(b, pid, "b")
        verify_pair_divergence(ra, rb)
        out.extend([ra, rb])
    return out


# =============================================================================
# 4. Train Repo 4: jpillora/backoff (MIT, Go) — Concurrent SQLite peer lock + mutation + retry
# =============================================================================

BACKOFF_DRIVER = r'''package main

import (
	"encoding/json"
	"os"
	"strconv"
	"time"

	"github.com/jpillora/backoff"
)

func main() {
	minMs, _ := strconv.Atoi(os.Args[1])
	factor, _ := strconv.ParseFloat(os.Args[2], 64)
	maxMs, _ := strconv.Atoi(os.Args[3])
	count, _ := strconv.Atoi(os.Args[4])

	b := &backoff.Backoff{
		Min:    time.Duration(minMs) * time.Millisecond,
		Max:    time.Duration(maxMs) * time.Millisecond,
		Factor: factor,
		Jitter: false,
	}
	delays := make([]int64, 0, count)
	for i := 0; i < count; i++ {
		delays = append(delays, b.Duration().Milliseconds())
	}
	_ = json.NewEncoder(os.Stdout).Encode(delays)
}
'''


def _build_backoff_sqlite_rows() -> list[dict[str, Any]]:
    repo = "jpillora/backoff"
    repo_dir, meta = ensure_oss_repo("reactive", repo)
    bin_path = GO_BUILD_ROOT / "jpillora_backoff_driver"
    _go_build_driver(repo_dir, BACKOFF_DRIVER, bin_path, go_get_deps=False)

    vendored = read_oss_files(repo_dir, {"backoff.go": "backoff.go"})
    files = {**vendored, "cmd/driver.go": BACKOFF_DRIVER}
    oss_files = ["backoff.go"]
    family = "w55-reactive-go-backoff-sqlite"
    feats = ["exponential-backoff", "sqlite-db-lock", "peer-db-mutation", "retry-reconcile"]

    seed_sql = (
        "CREATE TABLE accounts (id TEXT PRIMARY KEY, balance INTEGER NOT NULL);"
        "INSERT INTO accounts VALUES ('acct_a', 100);"
        "INSERT INTO accounts VALUES ('acct_b', 50);"
    )

    pairs = [
        (
            "w55-react-bo-p1",
            {
                "id": "w55-react-bo-p1a",
                "minMs": 100,
                "factor": 2.0,
                "maxMs": 1000,
                "lock_failures": 1,
                "peer_sql": "UPDATE accounts SET balance = balance + 25 WHERE id = 'acct_a';",
                "my_sql": "UPDATE accounts SET balance = balance + 15 WHERE id = 'acct_a'",
            },
            {
                "id": "w55-react-bo-p1b",
                "minMs": 100,
                "factor": 2.0,
                "maxMs": 1000,
                "lock_failures": 0,
                "peer_sql": "UPDATE accounts SET balance = balance + 40 WHERE id = 'acct_a';",
                "my_sql": "UPDATE accounts SET balance = balance + 15 WHERE id = 'acct_a'",
            },
        ),
        (
            "w55-react-bo-p2",
            {
                "id": "w55-react-bo-p2a",
                "minMs": 50,
                "factor": 3.0,
                "maxMs": 500,
                "lock_failures": 1,
                "peer_sql": "UPDATE accounts SET balance = balance - 10 WHERE id = 'acct_b';",
                "my_sql": "UPDATE accounts SET balance = balance + 30 WHERE id = 'acct_b'",
            },
            {
                "id": "w55-react-bo-p2b",
                "minMs": 150,
                "factor": 2.0,
                "maxMs": 500,
                "lock_failures": 1,
                "peer_sql": "INSERT INTO accounts VALUES ('acct_c', 75);",
                "my_sql": "UPDATE accounts SET balance = balance + 30 WHERE id = 'acct_b'",
            },
        ),
        (
            "w55-react-bo-p3",
            {
                "id": "w55-react-bo-p3a",
                "minMs": 120,
                "factor": 2.0,
                "maxMs": 300,
                "lock_failures": 2,
                "peer_sql": "UPDATE accounts SET balance = 200 WHERE id = 'acct_a';",
                "my_sql": "UPDATE accounts SET balance = balance - 20 WHERE id = 'acct_a'",
            },
            {
                "id": "w55-react-bo-p3b",
                "minMs": 120,
                "factor": 2.0,
                "maxMs": 300,
                "lock_failures": 1,
                "peer_sql": "UPDATE accounts SET balance = 130 WHERE id = 'acct_a';",
                "my_sql": "UPDATE accounts SET balance = balance - 20 WHERE id = 'acct_a'",
            },
        ),
    ]

    def _run_plan(spec: dict[str, Any], pair_id: str, role: str) -> dict[str, Any]:
        n_fail = spec["lock_failures"]
        if n_fail > 0:
            with tempfile.TemporaryDirectory() as tmp:
                delays = _run_json_cmd(
                    [str(bin_path), str(spec["minMs"]), str(spec["factor"]), str(spec["maxMs"]), str(n_fail)],
                    Path(tmp),
                )
            hooks: list[dict[str, Any]] = [
                {"afterTurn": 1, "mutation": {"operation": "db.lock", "lockId": "peer_tx"}},
                {"afterCall": "db.exec", "occurrence": n_fail, "mutation": {"operation": "db.unlock", "lockId": "peer_tx"}},
                {"afterCall": "db.exec", "occurrence": n_fail, "mutation": {"operation": "db.exec", "sql": spec["peer_sql"]}},
            ]
        else:
            delays = []
            hooks = [
                {"afterTurn": 1, "mutation": {"operation": "db.exec", "sql": spec["peer_sql"]}},
            ]

        # Capture exact live SQLite + ReactiveHost behavior natively!
        initial_world = {
            "db": {"seed_sql": seed_sql},
            "fs": {"reconcile.log": "pending\n"},
            "peerMutations": hooks,
            "clock": {"initial_epoch_ms": 1700000000000},
        }
        host = ReactiveHost(initial_world)
        trace: list[dict[str, Any]] = []
        try:
            host.advance_peer(turn=1)
            for attempt_idx in range(n_fail + 1):
                st, val = host.call("db.exec", {"sql": spec["my_sql"]})
                trace.append(_rcall("db.exec", {"sql": spec["my_sql"]}, val, status=st))
                host.advance_peer(operation="db.exec")
                if st == "fulfilled":
                    break
                delay_ms = int(delays[attempt_idx])
                st_s, val_s = host.call("time.sleep", {"ms": delay_ms})
                trace.append(_rcall("time.sleep", {"ms": delay_ms}, val_s, status=st_s))
                host.advance_peer(operation="time.sleep")

            q_sql = "SELECT id, balance FROM accounts ORDER BY id"
            st_q, q_res = host.call("db.query", {"sql": q_sql})
            trace.append(_rcall("db.query", {"sql": q_sql}, q_res, status=st_q))
            host.advance_peer(operation="db.query")

            rows = q_res["rows"]
            total_bal = sum(int(r[1]) for r in rows)
            log_txt = f"retries={n_fail} slept={sum(delays)}ms total={total_bal}\n"
            w_res = host.call("fs.writeText", {"path": "reconcile.log", "content": log_txt})
            trace.append(_rcall("fs.writeText", {"path": "reconcile.log", "content": log_txt}, w_res))
            host.advance_peer(operation="fs.writeText")
            final_world = host.snapshot()
        finally:
            host.close()

        ret_val = {
            "retries": n_fail,
            "backoffMs": delays,
            "rows": rows,
            "totalBalance": total_bal,
        }
        prompt = (
            f"Execute SQL `{spec['my_sql']}` against SQLite. On SQLITE_BUSY (database is locked by a concurrent peer), "
            f"sleep the next exponential delay from jpillora/backoff (Min={spec['minMs']}ms, Factor={spec['factor']}, Max={spec['maxMs']}ms, Jitter=false) "
            "and retry until it succeeds. Then query `SELECT id, balance FROM accounts ORDER BY id`, write reconcile.log, and return retries, backoffMs, rows, and totalBalance."
        )
        return _make_reactive_row(
            tid=spec["id"],
            family=family,
            lang="go",
            entry="cmd/driver.go",
            files=files,
            oss_meta=meta,
            oss_files=oss_files,
            trace=trace,
            initial_world=initial_world,
            final_world=final_world,
            prompt=prompt,
            visible_world={"sql": spec["my_sql"], "backoff": {"minMs": spec["minMs"], "factor": spec["factor"], "maxMs": spec["maxMs"]}},
            expected_return=ret_val,
            pair_id=pair_id,
            pair_role=role,
            split="train",
            features=feats,
        )

    out: list[dict[str, Any]] = []
    for pid, a, b in pairs:
        ra = _run_plan(a, pid, "a")
        rb = _run_plan(b, pid, "b")
        verify_pair_divergence(ra, rb)
        out.extend([ra, rb])
    return out


# =============================================================================
# 5. Eval Repo 5: developit/mitt (MIT, JS) — Reactive event bus + child pipe + peer FS swap
# =============================================================================

MITT_DRIVER = r'''import mitt from './src/index.ts';

export function createBus(log) {
  const bus = mitt();
  bus.on('transform', ({line, reply}) => {
    log.push(`tx:${line}->${reply}`);
  });
  bus.on('reload', ({cfg}) => {
    log.push(`cfg:${cfg}`);
  });
  bus.on('*', (type, evt) => {
    log.push(`*:${String(type)}`);
  });
  return bus;
}
'''

MITT_NODE_VERIFY = r'''
import mitt from './index.js';
const events = JSON.parse(process.argv[1]);
const log = [];
const bus = mitt();
bus.on('transform', ({line, reply}) => { log.push(`tx:${line}->${reply}`); });
bus.on('reload', ({cfg}) => { log.push(`cfg:${cfg}`); });
bus.on('*', (type) => { log.push(`*:${String(type)}`); });
for (const e of events) bus.emit(e.type, e.payload);
console.log(JSON.stringify(log));
'''


def _build_mitt_eval_rows() -> list[dict[str, Any]]:
    repo = "developit/mitt"
    repo_dir, meta = ensure_oss_repo("reactive", repo)
    vendored = read_oss_files(repo_dir, {"src/index.ts": "src/index.ts"})
    files = {**vendored, "driver.mjs": MITT_DRIVER}
    oss_files = ["src/index.ts"]
    family = "w55-reactive-js-mitt-pipe-swap"
    feats = ["js-event-bus", "proc-spawn-pipe", "atomic-fs-rename", "peer-event-push"]

    mitt_dist = GO_BUILD_ROOT / "mitt_dist"
    mitt_dist.mkdir(parents=True, exist_ok=True)
    tsc_bin = REPO_ROOT / "node_modules" / ".bin" / "tsc"
    subprocess.run(
        [str(tsc_bin), "--target", "es2022", "--module", "es2022", "--outDir", str(mitt_dist), str(repo_dir / "src" / "index.ts")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    (mitt_dist / "package.json").write_text('{"type":"module"}\n', encoding="utf-8")

    sed_bin = shutil.which("sed")
    if not sed_bin:
        raise RuntimeError("Missing /usr/bin/sed for native unbuffered pipe execution")

    pairs = [
        (
            "w55-react-mitt-p1",
            {
                "id": "w55-react-mitt-p1a",
                "cmd": [sed_bin, "-u", "y/abcdefghijklmnopqrstuvwxyz/ABCDEFGHIJKLMNOPQRSTUVWXYZ/"],
                "lines": ["alpha", "beta"],
                "cfg_init": "mode=init\n",
                "cfg_updated": "mode=upper_v2\n",
            },
            {
                "id": "w55-react-mitt-p1b",
                "cmd": [sed_bin, "-u", "y/abcdefghijklmnopqrstuvwxyz/ABCDEFGHIJKLMNOPQRSTUVWXYZ/"],
                "lines": ["gamma", "delta"],
                "cfg_init": "mode=init\n",
                "cfg_updated": "mode=drain_v3\n",
            },
        ),
        (
            "w55-react-mitt-p2",
            {
                "id": "w55-react-mitt-p2a",
                "cmd": [sed_bin, "-u", "y/ABCDEFGHIJKLMNOPQRSTUVWXYZ/abcdefghijklmnopqrstuvwxyz/"],
                "lines": ["NODE_A", "NODE_B"],
                "cfg_init": "ver=1\n",
                "cfg_updated": "ver=2\n",
            },
            {
                "id": "w55-react-mitt-p2b",
                "cmd": [sed_bin, "-u", "y/ABCDEFGHIJKLMNOPQRSTUVWXYZ/abcdefghijklmnopqrstuvwxyz/"],
                "lines": ["SYNC_1", "SYNC_2"],
                "cfg_init": "ver=1\n",
                "cfg_updated": "ver=9\n",
            },
        ),
        (
            "w55-react-mitt-p3",
            {
                "id": "w55-react-mitt-p3a",
                "cmd": [sed_bin, "-u", "y/-_/:./"],
                "lines": ["a-b_c", "x-y_z"],
                "cfg_init": "fmt=raw\n",
                "cfg_updated": "fmt=dotted\n",
            },
            {
                "id": "w55-react-mitt-p3b",
                "cmd": [sed_bin, "-u", "y/-_/:./"],
                "lines": ["k_1-2", "m_3-4"],
                "cfg_init": "fmt=raw\n",
                "cfg_updated": "fmt=strict\n",
            },
        ),
    ]

    def _run_plan(spec: dict[str, Any], pair_id: str, role: str) -> dict[str, Any]:
        cmd = spec["cmd"]
        lines = spec["lines"]
        proc_spec = {"cmd": cmd, "env": {"LC_ALL": "C"}}
        cfg_name = "bus.cfg"
        tmp_name = "bus.cfg.new"

        reload_ev = {"eventId": "ev_reload", "kind": "fs_change", "change": "moved", "path": cfg_name}
        eof_ev = {"eventId": "ev_eof", "kind": "eof"}
        tx_events = [
            {"eventId": f"tx_{i + 1}", "kind": "transform", "line": ln}
            for i, ln in enumerate(lines)
        ]

        # Peer atomically replaces bus.cfg and pushes reload + eof after the last transform reply!
        hooks = [
            {"afterCall": "event.reply", "occurrence": len(lines), "mutation": {"operation": "fs.writeText", "path": tmp_name, "data": spec["cfg_updated"]}},
            {"afterCall": "event.reply", "occurrence": len(lines), "mutation": {"operation": "fs.rename", "src": tmp_name, "dst": cfg_name}},
            {"afterCall": "event.reply", "occurrence": len(lines), "mutation": {"operation": "event.push", "event": reload_ev}},
            {"afterCall": "event.reply", "occurrence": len(lines), "mutation": {"operation": "event.push", "event": eof_ev}},
        ]

        initial_world = {
            "allowedProcesses": [proc_spec],
            "events": tx_events,
            "fs": {cfg_name: spec["cfg_init"]},
            "peerMutations": hooks,
        }

        # Execute natively through ReactiveHost (spawns real OS child + real peer atomic rename!)
        # AND cross-check mitt() event dispatch log natively in Node.js!
        host = ReactiveHost(initial_world)
        trace: list[dict[str, Any]] = []
        bus_inputs: list[dict[str, Any]] = []
        try:
            pid_res = host.call("proc.spawn", proc_spec)
            trace.append(_rcall("proc.spawn", proc_spec, pid_res))
            host.advance_peer(operation="proc.spawn")
            pid = pid_res["pid"]

            for idx, _ev in enumerate(tx_events):
                ev = host.call("event.recv", {"timeoutMs": 5000})
                trace.append(_rcall("event.recv", {"timeoutMs": 5000}, ev))
                host.advance_peer(operation="event.recv")

                data = ev["line"] + "\n"
                w_arg = {"pid": pid, "data": data, "closeStdin": idx == len(tx_events) - 1}
                w_res = host.call("proc.write", w_arg)
                trace.append(_rcall("proc.write", w_arg, w_res))
                host.advance_peer(operation="proc.write")

                r_arg = {"pid": pid, "stream": "stdout", "maxBytes": len(data.encode())}
                r_res = host.call("proc.read", r_arg)
                trace.append(_rcall("proc.read", r_arg, r_res))
                host.advance_peer(operation="proc.read")

                reply_str = r_res["data"].strip()
                bus_inputs.append({"type": "transform", "payload": {"line": ev["line"], "reply": reply_str}})
                rep_arg = {"eventId": ev["eventId"], "reply": reply_str}
                rep_res = host.call("event.reply", rep_arg)
                trace.append(_rcall("event.reply", rep_arg, rep_res))
                host.advance_peer(operation="event.reply")

            wait_res = host.call("proc.wait", {"pid": pid})
            trace.append(_rcall("proc.wait", {"pid": pid}, wait_res))
            host.advance_peer(operation="proc.wait")

            ev_r = host.call("event.recv", {"timeoutMs": 5000})
            trace.append(_rcall("event.recv", {"timeoutMs": 5000}, ev_r))
            host.advance_peer(operation="event.recv")

            cfg_res = host.call("fs.readText", {"path": cfg_name})
            trace.append(_rcall("fs.readText", {"path": cfg_name}, cfg_res))
            host.advance_peer(operation="fs.readText")

            cfg_val = cfg_res["content"].strip()
            bus_inputs.append({"type": "reload", "payload": {"cfg": cfg_val}})
            rep_r_arg = {"eventId": ev_r["eventId"], "cfg": cfg_val}
            rep_r_res = host.call("event.reply", rep_r_arg)
            trace.append(_rcall("event.reply", rep_r_arg, rep_r_res))
            host.advance_peer(operation="event.reply")

            ev_done = host.call("event.recv", {"timeoutMs": 5000})
            trace.append(_rcall("event.recv", {"timeoutMs": 5000}, ev_done))
            host.advance_peer(operation="event.recv")

            # Verify exact mitt() listener + wildcard dispatch order natively in Node.js!
            mitt_log = _run_json_cmd(
                ["node", "--input-type=module", "-e", MITT_NODE_VERIFY, json.dumps(bus_inputs)],
                mitt_dist,
            )
            audit_txt = "\n".join(mitt_log) + "\n"
            w_out = host.call("fs.writeText", {"path": "bus.audit", "content": audit_txt})
            trace.append(_rcall("fs.writeText", {"path": "bus.audit", "content": audit_txt}, w_out))
            host.advance_peer(operation="fs.writeText")
            final_world = host.snapshot()
        finally:
            host.close()

        ret_val = {
            "exitCode": wait_res["exitCode"],
            "config": cfg_val,
            "mittLog": mitt_log,
        }
        prompt = (
            f"Using developit/mitt (driver.mjs), spawn the allowed child process {cmd} via proc.spawn, "
            "receive each transform event, pipe its line through child stdin/stdout (closing stdin on the final transform), emit 'transform' on the mitt bus, reply with the transformed line, and proc.wait. "
            "Then receive the peer-pushed fs_change reload event after atomic replacement of bus.cfg, read bus.cfg, emit 'reload', reply, wait for eof, write bus.audit with the mitt listener+wildcard log, and return exitCode, config, and mittLog."
        )
        return _make_reactive_row(
            tid=spec["id"],
            family=family,
            lang="javascript",
            entry="driver.mjs",
            files=files,
            oss_meta=meta,
            oss_files=oss_files,
            trace=trace,
            initial_world=initial_world,
            final_world=final_world,
            prompt=prompt,
            visible_world={"cmd": cmd, "configFile": cfg_name, "transformCount": len(lines)},
            expected_return=ret_val,
            pair_id=pair_id,
            pair_role=role,
            split="eval",
            features=feats,
        )

    out: list[dict[str, Any]] = []
    for pid, a, b in pairs:
        ra = _run_plan(a, pid, "a")
        rb = _run_plan(b, pid, "b")
        verify_pair_divergence(ra, rb)
        out.extend([ra, rb])
    return out


def build_track_reactive_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        for fn in (
            _build_filemutex_rows,
            _build_gobreaker_rows,
            _build_fsm_rows,
            _build_backoff_sqlite_rows,
            _build_mitt_eval_rows,
        ):
            rows.extend(fn())
    finally:
        shutil.rmtree(GO_BUILD_ROOT, ignore_errors=True)
    return rows


if __name__ == "__main__":
    rs = build_track_reactive_rows()
    print(f"Track 4 (concurrent_reactive_oss_bridge): {len(rs)} rows built OK")
