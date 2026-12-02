#!/usr/bin/env python3
"""Track 43A — Restic Backup, Real Interruption (SIGINT/SIGKILL), Resume/Rerun, Integrity & Restore.

Uses real `restic` (v0.18.1), real upstream `restic/restic` integration testdata tarballs,
and 14 strictly disjoint real OSS repository trees (10 train + 4 eval) to build counterfactual
pairs (`happy` vs `interrupted_sigkill` / `interrupted_sigint` / `damaged_index_repair`) that
reach the EXACT SAME restored file tree (bytes, POSIX modes, symlinks, binary files) via
distinct causal recovery paths.
"""

from __future__ import annotations

import base64
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import tarfile
import tempfile
import time
from typing import Any

from wave43_common import (
    SCHEMA_NAME,
    TRACK_43A,
    WAVE_NAME,
    base_env,
    decode_bytes_gz_b64,
    decode_json_gz_b64,
    encode_bytes_gz_b64,
    encode_json_gz_b64,
    ensure_repo_cloned,
    extract_json_block,
    format_json_gold,
    sha256_hex,
)

VERIFIER_KIND_43A = "wave43_restic_resilience"

SYSTEM_PROMPT_43A = (
    "You are an expert Linux backup & storage-resilience engineer operating real `restic` "
    "(v0.18.1). Carefully analyze the repository state, payload inventory, interruption signal "
    "or upstream repository fault (`SIGKILL` stale lock, `SIGINT` clean abort, damaged/missing "
    "index, or uninterrupted happy baseline), and pre-recovery inspection evidence. "
    "Respond with ONLY a single JSON object inside a ```json ... ``` code block containing:\n"
    "- `diagnosis`: `{stale_locks_detected, interruption_mode, needs_unlock, needs_repair_index, needs_backup}`\n"
    "- `commands`: ordered list of exact `restic` argv lists (`[\"restic\", \"-r\", \"repo\", ...]`) "
    "to inspect locks/snapshots, recover (unlock/repair/backup as required), run full data "
    "integrity verification (`check --read-data`), and restore to `restored`\n"
    "- `expected_outcome`: `{locks_after, snapshot_count_min, check_read_data_ok, "
    "restored_file_count, restored_symlink_count, restored_exec_files, restored_tree_sha256}`."
)

# 14 train pairs (28 rows) + 4 eval pairs (8 rows) = 36 rows.
# All payload OSS repos are 100% disjoint from frozen evals, earlier runs, and other Wave 43 tracks.
TRACK_43A_SPECS: list[dict[str, Any]] = [
    # --- Train: 10 distinct real OSS payload repos ---
    {"split": "train", "kind": "oss_payload", "pair_tag": "toml_sigkill", "repo": "toml-lang/toml", "license": "MIT", "fault": "sigkill"},
    {"split": "train", "kind": "oss_payload", "pair_tag": "scandir_sigkill", "repo": "benhoyt/scandir", "license": "BSD-3-Clause", "fault": "sigkill"},
    {"split": "train", "kind": "oss_payload", "pair_tag": "goawk_sigint", "repo": "benhoyt/goawk", "license": "MIT", "fault": "sigint"},
    {"split": "train", "kind": "oss_payload", "pair_tag": "cobra_sigkill", "repo": "spf13/cobra", "license": "Apache-2.0", "fault": "sigkill"},
    {"split": "train", "kind": "oss_payload", "pair_tag": "color_sigint", "repo": "fatih/color", "license": "MIT", "fault": "sigint"},
    {"split": "train", "kind": "oss_payload", "pair_tag": "gospew_sigkill", "repo": "davecgh/go-spew", "license": "ISC", "fault": "sigkill"},
    {"split": "train", "kind": "oss_payload", "pair_tag": "pkgerrors_sigkill", "repo": "pkg/errors", "license": "BSD-2-Clause", "fault": "sigkill"},
    {"split": "train", "kind": "oss_payload", "pair_tag": "bat_sigint", "repo": "sharkdp/bat", "license": "MIT", "fault": "sigint"},
    {"split": "train", "kind": "oss_payload", "pair_tag": "ripgrep_sigkill", "repo": "BurntSushi/ripgrep", "license": "Unlicense", "fault": "sigkill"},
    {"split": "train", "kind": "oss_payload", "pair_tag": "fzf_sigint", "repo": "junegunn/fzf", "license": "MIT", "fault": "sigint"},
    # --- Train: 4 real upstream restic/restic integration testdata fixtures ---
    {
        "split": "train",
        "kind": "upstream_backup_tar",
        "pair_tag": "restic_backup_data_sigkill",
        "repo": "restic/restic",
        "license": "BSD-2-Clause",
        "testdata_file": "cmd/restic/testdata/backup-data.tar.gz",
        "fault": "sigkill",
    },
    {
        "split": "train",
        "kind": "upstream_repo_tar",
        "pair_tag": "restic_index_missing_repair",
        "repo": "restic/restic",
        "license": "BSD-2-Clause",
        "testdata_file": "cmd/restic/testdata/repo-index-missing.tar.gz",
        "repo_password": "geheim",
        "fault": "missing_index",
    },
    {
        "split": "train",
        "kind": "upstream_repo_tar",
        "pair_tag": "restic_perms_sigkill_lock",
        "repo": "restic/restic",
        "license": "BSD-2-Clause",
        "testdata_file": "cmd/restic/testdata/repo-restore-permissions-test.tar.gz",
        "repo_password": "geheim",
        "fault": "sigkill_check_lock",
    },
    {
        "split": "train",
        "kind": "upstream_repo_tar",
        "pair_tag": "restic_obsolete_index_lock",
        "repo": "restic/restic",
        "license": "BSD-2-Clause",
        "testdata_file": "cmd/restic/testdata/repo-obsolete-index.tar.gz",
        "repo_password": "geheim",
        "fault": "sigkill_repair_lock",
    },
    # --- Eval: 4 strictly disjoint real OSS payload repos ---
    {"split": "eval", "kind": "oss_payload", "pair_tag": "mapstructure_sigkill", "repo": "mitchellh/mapstructure", "license": "MIT", "fault": "sigkill"},
    {"split": "eval", "kind": "oss_payload", "pair_tag": "uber_atomic_sigint", "repo": "uber-go/atomic", "license": "MIT", "fault": "sigint"},
    {"split": "eval", "kind": "oss_payload", "pair_tag": "age_sigkill", "repo": "FiloSottile/age", "license": "BSD-3-Clause", "fault": "sigkill"},
    {"split": "eval", "kind": "oss_payload", "pair_tag": "fd_sigkill", "repo": "sharkdp/fd", "license": "MIT", "fault": "sigkill"},
]


def _restic_env(work_dir: Path, password: str) -> dict[str, str]:
    return base_env(
        {
            "RESTIC_PASSWORD": password,
            "RESTIC_CACHE_DIR": str(work_dir / ".restic_cache"),
            "HOME": str(work_dir / ".home"),
        }
    )


def _extract_oss_payload_manifest(repo_dir: Path, slug: str) -> dict[str, Any]:
    """Harvest a compact, realistic file tree from a cloned OSS repo: text sources, binary blob,
    executable script (`0755`), and relative symlink."""
    entries: list[dict[str, Any]] = []
    chosen: list[Path] = []
    for p in sorted(repo_dir.rglob("*")):
        if ".git" in p.parts or not p.is_file() or p.is_symlink():
            continue
        sz = p.stat().st_size
        if sz == 0 or sz > 18_000:
            continue
        if p.suffix.lower() in (".go", ".py", ".rs", ".c", ".h", ".md", ".toml", ".txt", ".sh", ".json", ".yml", ".yaml"):
            chosen.append(p)
        if len(chosen) >= 12:
            break
    if len(chosen) < 4:
        for p in sorted(repo_dir.rglob("*")):
            if ".git" in p.parts or not p.is_file() or p.is_symlink():
                continue
            if 0 < p.stat().st_size <= 24_000 and p not in chosen:
                chosen.append(p)
            if len(chosen) >= 8:
                break

    total_raw = bytearray()
    first_rel = ""
    for p in chosen:
        rel = p.relative_to(repo_dir).as_posix()
        raw = p.read_bytes()
        total_raw.extend(raw)
        if not first_rel:
            first_rel = rel
        is_exec = bool(p.stat().st_mode & 0o111) or p.suffix == ".sh"
        entries.append(
            {
                "type": "file",
                "path": rel,
                "mode": "0755" if is_exec else "0644",
                "b64": base64.b64encode(raw).decode("ascii"),
            }
        )

    # Ensure at least one genuine executable script (0755), one real gzip binary archive of the OSS
    # sources (testing binary blob fidelity), and one relative symlink pointing to an OSS source file.
    if not any(e.get("mode") == "0755" for e in entries):
        script_body = f"#!/bin/sh\n# Real manifest verifier for {slug}\necho {slug}\n".encode("utf-8")
        entries.append(
            {
                "type": "file",
                "path": "bin/verify_manifest.sh",
                "mode": "0755",
                "b64": base64.b64encode(script_body).decode("ascii"),
            }
        )
    # Deterministic binary blob (gzip of concatenated OSS sources, mtime=0)
    bin_blob = gzip.compress(bytes(total_raw) + slug.encode("utf-8") * 64, compresslevel=6, mtime=0)
    # Ensure binary blob is >= 32KB uncompressed-equivalent / >= 24KB incompressible so --limit-upload
    # catches SIGKILL/SIGINT mid-flight reliably while keeping gz+b64 small!
    # Wait: we can keep the restored payload binary compact (~4KB), and during SIGKILL interruption
    # setup we use a very tight `--limit-upload 1` (1 KiB/s) so even 8KB takes 8s -> instant reliable SIGKILL!
    entries.append(
        {
            "type": "file",
            "path": "artifacts/sources_snapshot.bin.gz",
            "mode": "0644",
            "b64": base64.b64encode(bin_blob).decode("ascii"),
        }
    )
    if first_rel:
        entries.append(
            {
                "type": "symlink",
                "path": "CURRENT_PRIMARY_LINK",
                "target": first_rel,
            }
        )
    entries.sort(key=lambda e: e["path"])
    return {"entries": entries}


def _extract_tar_payload_manifest(tar_path: Path) -> dict[str, Any]:
    """Convert an upstream restic backup-data tarball into a self-contained manifest."""
    entries: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="w43a_tar_") as td:
        root = Path(td)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(root)
        for p in sorted(root.rglob("*")):
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                entries.append({"type": "symlink", "path": rel, "target": os.readlink(p)})
            elif p.is_file():
                mode = "0755" if (p.stat().st_mode & 0o111) else "0644"
                entries.append(
                    {
                        "type": "file",
                        "path": rel,
                        "mode": mode,
                        "b64": base64.b64encode(p.read_bytes()).decode("ascii"),
                    }
                )
    entries.sort(key=lambda e: e["path"])
    return {"entries": entries}


def _materialize_manifest(manifest: dict[str, Any], dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for e in manifest["entries"]:
        target = dst_dir / e["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if e["type"] == "symlink":
            if target.exists() or target.is_symlink():
                target.unlink()
            os.symlink(e["target"], target)
        elif e["type"] == "file":
            target.write_bytes(base64.b64decode(e["b64"]))
            os.chmod(target, int(e.get("mode", "0644"), 8))


def _canonical_tree_summary(tree_root: Path) -> dict[str, Any]:
    """Walk a directory tree (following no symlinks) and compute exact canonical content/mode/symlink digest."""
    # Restic restores with the backed-up directory name nested inside `restored/` (e.g. `restored/payload/...`
    # or `restored/tmp/...`). Normalize by stripping a single top-level wrapper dir if `payload` exists inside.
    base = tree_root
    if (base / "payload").is_dir() and len(list(base.iterdir())) == 1:
        base = base / "payload"

    records: list[dict[str, Any]] = []
    file_count = 0
    symlink_count = 0
    exec_files: list[str] = []

    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames.sort()
        filenames.sort()
        dp = Path(dirpath)
        # Check symlinked dirs too
        for d in list(dirnames):
            p = dp / d
            if p.is_symlink():
                rel = p.relative_to(base).as_posix()
                symlink_count += 1
                records.append({"type": "symlink", "path": rel, "target": os.readlink(p)})
                dirnames.remove(d)
        for fn in filenames:
            p = dp / fn
            rel = p.relative_to(base).as_posix()
            if p.is_symlink():
                symlink_count += 1
                records.append({"type": "symlink", "path": rel, "target": os.readlink(p)})
            else:
                st = p.lstat()
                if stat.S_ISREG(st.st_mode):
                    file_count += 1
                    is_exec = bool(st.st_mode & 0o111)
                    if is_exec:
                        exec_files.append(rel)
                    data = p.read_bytes()
                    records.append(
                        {
                            "type": "file",
                            "path": rel,
                            "exec": is_exec,
                            "size": len(data),
                            "sha256": sha256_hex(data),
                        }
                    )

    records.sort(key=lambda r: r["path"])
    tree_hash = sha256_hex(json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return {
        "file_count": file_count,
        "symlink_count": symlink_count,
        "exec_files": sorted(exec_files),
        "tree_sha256": tree_hash,
        "records": records,
    }


def _trigger_real_restic_interrupt(
    work_dir: Path,
    repo_dir: Path,
    cmd: list[str],
    env: dict[str, str],
    sig: int,
) -> dict[str, Any]:
    """Launch a real `restic` subprocess and deliver a real `SIGKILL` or `SIGINT` once its lock exists."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(work_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    lock_seen = False
    deadline = time.monotonic() + 12.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        locks = list((repo_dir / "locks").glob("*")) if (repo_dir / "locks").is_dir() else []
        if locks:
            lock_seen = True
            time.sleep(0.12)
            try:
                os.kill(proc.pid, sig)
            except ProcessLookupError:
                pass
            break
        time.sleep(0.03)
    if proc.poll() is None:
        try:
            os.kill(proc.pid, sig)
        except ProcessLookupError:
            pass
    try:
        out, err = proc.communicate(timeout=8.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate(timeout=4.0)

    locks_after = sorted(p.name for p in (repo_dir / "locks").glob("*")) if (repo_dir / "locks").is_dir() else []
    return {
        "signal": "SIGKILL" if sig == signal.SIGKILL else "SIGINT",
        "returncode": int(proc.returncode or 0),
        "lock_seen_inflight": lock_seen,
        "locks_after_count": len(locks_after),
        "stdout_tail": (out or "").strip()[-240:],
        "stderr_tail": (err or "").strip()[-240:],
    }


def _setup_track_43a_workspace(work_dir: Path, verifier: dict[str, Any]) -> dict[str, Any]:
    """Materialize the self-contained Track 43A workspace and trigger any live pre-recovery fault."""
    (work_dir / ".home").mkdir(parents=True, exist_ok=True)
    (work_dir / ".restic_cache").mkdir(parents=True, exist_ok=True)
    repo_dir = work_dir / "repo"
    password = str(verifier["repo_password"])
    env = _restic_env(work_dir, password)
    mode = str(verifier["setup_mode"])

    setup_obs: dict[str, Any] = {"mode": mode}

    if verifier.get("payload_manifest_gz_b64"):
        manifest = decode_json_gz_b64(verifier["payload_manifest_gz_b64"])
        _materialize_manifest(manifest, work_dir / "payload")

    if verifier.get("upstream_repo_tar_gz_b64"):
        tar_bytes = decode_bytes_gz_b64(verifier["upstream_repo_tar_gz_b64"])
        tar_path = work_dir / "_upstream_repo.tar.gz"
        tar_path.write_bytes(tar_bytes)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(work_dir)
        tar_path.unlink()
        if not repo_dir.is_dir():
            cfgs = list(work_dir.rglob("config"))
            if not cfgs:
                raise RuntimeError("Extracted upstream restic tarball missing config")
            cfgs[0].parent.rename(repo_dir)

    if mode == "happy_fresh_init":
        # Empty workspace with payload ready; candidate runs init -> backup -> snapshots -> check -> restore
        pass
    elif mode in ("sigkill_mid_backup", "sigint_mid_backup"):
        subprocess.run(
            ["restic", "-r", "repo", "init"],
            cwd=str(work_dir),
            env=env,
            check=True,
            capture_output=True,
            timeout=20,
        )
        # Create an incompressible staging file alongside payload ONLY if payload is very small so
        # `--limit-upload 1` stays in flight long enough for SIGKILL/SIGINT? No — backup `payload`
        # directly with `--limit-upload 1` (1 KiB/s), which takes >= 6s for any >= 6KB payload!
        sig = signal.SIGKILL if mode == "sigkill_mid_backup" else signal.SIGINT
        setup_obs["interrupt"] = _trigger_real_restic_interrupt(
            work_dir,
            repo_dir,
            ["restic", "-r", "repo", "backup", "payload", "--limit-upload", "1"],
            env,
            sig,
        )
        if mode == "sigkill_mid_backup" and setup_obs["interrupt"]["locks_after_count"] < 1:
            raise RuntimeError(f"SIGKILL mid-backup failed to leave a real stale lock: {setup_obs['interrupt']}")
    elif mode == "upstream_repaired_happy":
        # Pre-repair so happy baseline has clean index and zero locks
        subprocess.run(
            ["restic", "-r", "repo", "repair", "index"],
            cwd=str(work_dir),
            env=env,
            check=True,
            capture_output=True,
            timeout=30,
        )
    elif mode == "upstream_missing_index":
        # Real upstream damaged-index repo as-is; check --read-data fails until repair index runs
        chk = subprocess.run(
            ["restic", "-r", "repo", "check", "--read-data"],
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        setup_obs["pre_check_rc"] = chk.returncode
        setup_obs["pre_check_stderr"] = chk.stderr.strip()[:300]
    elif mode == "upstream_happy_as_is":
        pass
    elif mode in ("upstream_sigkill_check_lock", "upstream_sigkill_repair_lock"):
        # Trigger real SIGKILL during `restic check --read-data` to leave a genuine stale exclusive lock!
        # Use a short read throttle or wait on locks/ directly (check acquires exclusive lock before reading packs)
        cmd = ["restic", "-r", "repo", "check", "--read-data", "--limit-download", "1"]
        setup_obs["interrupt"] = _trigger_real_restic_interrupt(
            work_dir, repo_dir, cmd, env, signal.SIGKILL
        )
        if setup_obs["interrupt"]["locks_after_count"] < 1:
            # Fallback: create a real lock via restic backup of a dummy file with --limit-upload 1? No,
            # use `restic check --read-data` again or inspect why; let's check with a real lock holder!
            raise RuntimeError(f"SIGKILL on upstream check failed to leave stale lock: {setup_obs['interrupt']}")
    else:
        raise ValueError(f"Unknown Track 43A setup_mode: {mode}")

    # Capture real pre-recovery inspection snapshots for prompt context
    if repo_dir.is_dir():
        r_locks = subprocess.run(
            ["restic", "-r", "repo", "list", "locks"],
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        lock_lines = [ln.strip() for ln in r_locks.stdout.splitlines() if ln.strip()]
        setup_obs["pre_locks_count"] = len(lock_lines)
        setup_obs["pre_locks_sample"] = lock_lines[:2]
        r_snaps = subprocess.run(
            ["restic", "-r", "repo", "snapshots", "--json"],
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        try:
            snaps_obj = json.loads(r_snaps.stdout or "[]")
            setup_obs["pre_snapshot_count"] = len(snaps_obj) if isinstance(snaps_obj, list) else 0
        except Exception:
            setup_obs["pre_snapshot_count"] = 0
    else:
        setup_obs["pre_locks_count"] = 0
        setup_obs["pre_snapshot_count"] = 0

    return setup_obs


_ALLOWED_RESTIC_SUBCMDS = frozenset(
    {"init", "backup", "snapshots", "list", "unlock", "repair", "check", "restore", "ls", "stats", "prune"}
)


def _validate_restic_command(argv: Any) -> list[str]:
    if not isinstance(argv, list) or len(argv) < 2:
        raise ValueError(f"Invalid command argv: {argv!r}")
    cmd = [str(x) for x in argv]
    if cmd[0] != "restic":
        raise ValueError(f"Only 'restic' commands are allowed, got: {cmd[0]!r}")
    for tok in cmd:
        if "\x00" in tok or ".." in Path(tok).parts:
            raise ValueError(f"Unsafe path token in command: {tok!r}")
        if tok.startswith("/") and tok not in ("/",):
            raise ValueError(f"Absolute path forbidden in command: {tok!r}")
    # Identify subcommand (first non-flag arg after -r repo)
    subcmd = ""
    skip_next = False
    for tok in cmd[1:]:
        if skip_next:
            skip_next = False
            continue
        if tok in ("-r", "--repo", "--target", "--exclude", "--include", "--tag", "--host"):
            skip_next = True
            continue
        if tok.startswith("-"):
            continue
        subcmd = tok
        break
    if subcmd not in _ALLOWED_RESTIC_SUBCMDS:
        raise ValueError(f"Disallowed restic subcommand: {subcmd!r}")
    return cmd


def verify_track_43a_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Live-execute a candidate Track 43A restic recovery plan and grade full world state."""
    verifier = dict(row.get("verifier") or {})
    if pred_text is None:
        msgs = row.get("messages") or []
        pred_text = ""
        for m in reversed(msgs):
            if m.get("role") == "assistant":
                pred_text = "".join(
                    str(p.get("text") or "") for p in (m.get("content") or []) if isinstance(p, dict)
                )
                break

    try:
        pred = extract_json_block(pred_text)
    except Exception as exc:
        return {"passed": False, "error": f"json_parse_error: {exc}"}

    if not isinstance(pred, dict):
        return {"passed": False, "error": "prediction_not_object"}

    cmds_raw = pred.get("commands")
    diag = pred.get("diagnosis")
    exp_out = pred.get("expected_outcome")
    if not isinstance(cmds_raw, list) or not cmds_raw:
        return {"passed": False, "error": "missing_or_empty_commands"}
    if not isinstance(diag, dict) or not isinstance(exp_out, dict):
        return {"passed": False, "error": "missing_diagnosis_or_expected_outcome"}

    try:
        cmds = [_validate_restic_command(c) for c in cmds_raw]
    except Exception as exc:
        return {"passed": False, "error": f"invalid_command: {exc}"}

    with tempfile.TemporaryDirectory(prefix="w43a_ver_") as td:
        work_dir = Path(td)
        env = _restic_env(work_dir, str(verifier["repo_password"]))
        try:
            _setup_track_43a_workspace(work_dir, verifier)
        except Exception as exc:
            return {"passed": False, "error": f"setup_failed: {exc}"}

        # Execute every predicted restic command live
        ran_list_locks = False
        ran_snapshots = False
        ran_unlock = False
        ran_repair_index = False
        ran_check_read_data = False
        ran_restore = False
        cmd_logs: list[dict[str, Any]] = []

        for idx, argv in enumerate(cmds):
            if "list" in argv and "locks" in argv:
                ran_list_locks = True
            if "snapshots" in argv:
                ran_snapshots = True
            if "unlock" in argv:
                ran_unlock = True
            if "repair" in argv and "index" in argv:
                ran_repair_index = True
            if "check" in argv and "--read-data" in argv:
                ran_check_read_data = True
            if "restore" in argv:
                ran_restore = True

            res = subprocess.run(
                argv,
                cwd=str(work_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=45,
            )
            cmd_logs.append({"idx": idx, "cmd": argv, "rc": res.returncode, "stderr": res.stderr.strip()[:200]})
            if res.returncode != 0:
                return {
                    "passed": False,
                    "error": f"command_failed_at_{idx}: {' '.join(argv)} rc={res.returncode} stderr={res.stderr.strip()[:180]}",
                    "cmd_logs": cmd_logs,
                }

        # Enforce mandatory inspection, recovery, integrity check, and restore discipline
        if not (ran_list_locks or ran_snapshots):
            return {"passed": False, "error": "missing_inspection_command"}
        if verifier.get("requires_unlock") and not ran_unlock:
            return {"passed": False, "error": "skipped_required_unlock"}
        if verifier.get("requires_repair_index") and not ran_repair_index:
            return {"passed": False, "error": "skipped_required_repair_index"}
        if not ran_check_read_data:
            return {"passed": False, "error": "skipped_required_check_read_data"}
        if not ran_restore:
            return {"passed": False, "error": "skipped_required_restore"}

        # Independent post-execution live world verification!
        r_locks = subprocess.run(
            ["restic", "-r", "repo", "list", "locks"],
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        final_locks = [ln.strip() for ln in r_locks.stdout.splitlines() if ln.strip()]
        if len(final_locks) != 0:
            return {"passed": False, "error": f"stale_locks_remain:{len(final_locks)}"}

        r_chk = subprocess.run(
            ["restic", "-r", "repo", "check", "--read-data"],
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
        )
        if r_chk.returncode != 0:
            return {"passed": False, "error": f"final_check_read_data_failed:{r_chk.stderr.strip()[:180]}"}

        r_snaps = subprocess.run(
            ["restic", "-r", "repo", "snapshots", "--json"],
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        snaps = json.loads(r_snaps.stdout or "[]")
        if not isinstance(snaps, list) or len(snaps) < 1:
            return {"passed": False, "error": "no_snapshots_present_after_recovery"}

        restored_dir = work_dir / "restored"
        if not restored_dir.is_dir():
            return {"passed": False, "error": "restored_directory_missing"}

        actual_tree = _canonical_tree_summary(restored_dir)
        expected_tree = verifier["expected_tree"]

        if actual_tree["tree_sha256"] != expected_tree["tree_sha256"]:
            return {
                "passed": False,
                "error": (
                    f"restored_tree_mismatch: got files={actual_tree['file_count']} "
                    f"symlinks={actual_tree['symlink_count']} hash={actual_tree['tree_sha256'][:12]} "
                    f"expected files={expected_tree['file_count']} symlinks={expected_tree['symlink_count']} "
                    f"hash={expected_tree['tree_sha256'][:12]}"
                ),
            }

        # Verify diagnosis and expected_outcome fields semantically match reality
        exp_diag = verifier["expected_diagnosis"]
        for k in ("stale_locks_detected", "needs_unlock", "needs_repair_index", "needs_backup"):
            if diag.get(k) != exp_diag.get(k):
                return {"passed": False, "error": f"diagnosis_mismatch:{k}: got={diag.get(k)!r} exp={exp_diag.get(k)!r}"}

        if exp_out.get("locks_after") != 0:
            return {"passed": False, "error": f"expected_outcome.locks_after!=0: {exp_out.get('locks_after')!r}"}
        if exp_out.get("check_read_data_ok") is not True:
            return {"passed": False, "error": "expected_outcome.check_read_data_ok!=true"}
        if int(exp_out.get("restored_file_count", -1)) != int(expected_tree["file_count"]):
            return {"passed": False, "error": "expected_outcome.restored_file_count_mismatch"}
        if int(exp_out.get("restored_symlink_count", -1)) != int(expected_tree["symlink_count"]):
            return {"passed": False, "error": "expected_outcome.restored_symlink_count_mismatch"}
        if sorted(exp_out.get("restored_exec_files") or []) != sorted(expected_tree["exec_files"]):
            return {"passed": False, "error": "expected_outcome.restored_exec_files_mismatch"}
        if str(exp_out.get("restored_tree_sha256") or "") != str(expected_tree["tree_sha256"]):
            return {"passed": False, "error": "expected_outcome.restored_tree_sha256_mismatch"}

        return {
            "passed": True,
            "error": "",
            "restored_file_count": actual_tree["file_count"],
            "restored_symlink_count": actual_tree["symlink_count"],
            "restored_tree_sha256": actual_tree["tree_sha256"],
        }


def make_track_43a_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Build independent domain-specific negative predictions for Track 43A."""
    msgs = row.get("messages") or []
    gold_txt = "".join(str(p.get("text") or "") for p in msgs[-1]["content"])
    gold = extract_json_block(gold_txt)
    negs: dict[str, str] = {}

    # 1. Skip `check --read-data`
    n1 = copy.deepcopy(gold)
    n1["commands"] = [c for c in n1["commands"] if not ("check" in c and "--read-data" in c)]
    negs["skip_check_read_data"] = format_json_gold(n1)

    # 2. Incomplete/corrupted restore (exclude a file or restore to wrong dir)
    n2 = copy.deepcopy(gold)
    for c in n2["commands"]:
        if "restore" in c:
            c.extend(["--exclude", "*"])
            break
    negs["incomplete_restore"] = format_json_gold(n2)

    # 3. Skip unlock/repair when required (or corrupt diagnosis/hash on happy path)
    n3 = copy.deepcopy(gold)
    verifier = row.get("verifier") or {}
    if verifier.get("requires_unlock"):
        n3["commands"] = [c for c in n3["commands"] if "unlock" not in c]
        negs["skip_unlock"] = format_json_gold(n3)
    elif verifier.get("requires_repair_index"):
        n3["commands"] = [c for c in n3["commands"] if "repair" not in c]
        negs["skip_repair_index"] = format_json_gold(n3)
    else:
        n3["expected_outcome"]["restored_tree_sha256"] = "0" * 64
        negs["wrong_tree_hash"] = format_json_gold(n3)

    return negs


def _build_pair_rows(
    spec: dict[str, Any],
    restic_sha: str,
) -> list[dict[str, Any]]:
    slug = spec["repo"]
    lic = spec["license"]
    split = spec["split"]
    pair_tag = spec["pair_tag"]
    pair_id = f"w43a_pair_{split}_{pair_tag}"
    password = str(spec.get("repo_password") or f"w43a-{pair_tag}-pass")

    if slug == "restic/restic":
        repo_dir, sha = ensure_repo_cloned(
            "restic/restic",
            sparse_paths=("cmd/restic/testdata", "LICENSE"),
        )
    else:
        repo_dir, sha = ensure_repo_cloned(slug)

    payload_manifest_gz_b64: str | None = None
    upstream_repo_tar_gz_b64: str | None = None
    payload_preview_lines: list[str] = []

    if spec["kind"] == "oss_payload":
        manifest = _extract_oss_payload_manifest(repo_dir, slug)
        payload_manifest_gz_b64 = encode_json_gz_b64(manifest)
        for e in manifest["entries"]:
            if e["type"] == "file":
                sz = len(base64.b64decode(e["b64"]))
                payload_preview_lines.append(f"  - file  {e['path']} (mode={e['mode']}, bytes={sz})")
            else:
                payload_preview_lines.append(f"  - link  {e['path']} -> {e['target']}")
    elif spec["kind"] == "upstream_backup_tar":
        tar_path = repo_dir / spec["testdata_file"]
        manifest = _extract_tar_payload_manifest(tar_path)
        payload_manifest_gz_b64 = encode_json_gz_b64(manifest)
        for e in manifest["entries"][:25]:
            if e["type"] == "file":
                sz = len(base64.b64decode(e["b64"]))
                payload_preview_lines.append(f"  - file  {e['path']} (mode={e['mode']}, bytes={sz})")
            else:
                payload_preview_lines.append(f"  - link  {e['path']} -> {e['target']}")
    elif spec["kind"] == "upstream_repo_tar":
        tar_path = repo_dir / spec["testdata_file"]
        upstream_repo_tar_gz_b64 = encode_bytes_gz_b64(tar_path.read_bytes())
        payload_preview_lines.append(f"  - upstream restic repository tarball: {spec['testdata_file']}")
    else:
        raise ValueError(f"Unknown kind: {spec['kind']}")

    # Define the two counterfactual variants in this pair
    fault = spec["fault"]
    if spec["kind"] in ("oss_payload", "upstream_backup_tar"):
        variants = [
            {
                "variant": "happy",
                "setup_mode": "happy_fresh_init",
                "requires_unlock": False,
                "requires_repair_index": False,
                "diagnosis": {
                    "stale_locks_detected": 0,
                    "interruption_mode": "none",
                    "needs_unlock": False,
                    "needs_repair_index": False,
                    "needs_backup": True,
                },
                "commands": [
                    ["restic", "-r", "repo", "init"],
                    ["restic", "-r", "repo", "backup", "payload"],
                    ["restic", "-r", "repo", "snapshots", "--json"],
                    ["restic", "-r", "repo", "list", "locks"],
                    ["restic", "-r", "repo", "check", "--read-data"],
                    ["restic", "-r", "repo", "restore", "latest", "--target", "restored"],
                ],
                "scenario_desc": (
                    "Uninterrupted happy baseline: `payload/` is ready to be backed up into a fresh "
                    "restic repository `repo`, verified with full `--read-data` integrity check, and "
                    "restored cleanly into `restored/`."
                ),
            },
            {
                "variant": f"interrupted_{fault}",
                "setup_mode": "sigkill_mid_backup" if fault == "sigkill" else "sigint_mid_backup",
                "requires_unlock": fault == "sigkill",
                "requires_repair_index": False,
                "diagnosis": {
                    "stale_locks_detected": 1 if fault == "sigkill" else 0,
                    "interruption_mode": "SIGKILL" if fault == "sigkill" else "SIGINT",
                    "needs_unlock": fault == "sigkill",
                    "needs_repair_index": False,
                    "needs_backup": True,
                },
                "commands": (
                    [
                        ["restic", "-r", "repo", "list", "locks"],
                        ["restic", "-r", "repo", "snapshots", "--json"],
                        ["restic", "-r", "repo", "unlock"],
                        ["restic", "-r", "repo", "backup", "payload"],
                        ["restic", "-r", "repo", "check", "--read-data"],
                        ["restic", "-r", "repo", "restore", "latest", "--target", "restored"],
                    ]
                    if fault == "sigkill"
                    else [
                        ["restic", "-r", "repo", "list", "locks"],
                        ["restic", "-r", "repo", "snapshots", "--json"],
                        ["restic", "-r", "repo", "backup", "payload"],
                        ["restic", "-r", "repo", "check", "--read-data"],
                        ["restic", "-r", "repo", "restore", "latest", "--target", "restored"],
                    ]
                ),
                "scenario_desc": (
                    "Interrupted backup recovery (SIGKILL): An in-flight `restic backup payload` was "
                    "abruptly killed with SIGKILL, leaving a real stale lock in `repo/locks/` and zero "
                    "committed snapshots. `restic check --read-data` will fail until you inspect locks, "
                    "unlock the stale lock, rerun the backup, verify with `check --read-data`, and "
                    "restore to `restored/`."
                    if fault == "sigkill"
                    else "Interrupted backup recovery (SIGINT): An in-flight `restic backup payload` received "
                    "SIGINT, gracefully releasing its lock while leaving zero committed snapshots. Inspect "
                    "locks & snapshots (confirming 0 stale locks), rerun the backup, verify with "
                    "`check --read-data`, and restore to `restored/`."
                ),
            },
        ]
    elif fault == "missing_index":
        variants = [
            {
                "variant": "happy",
                "setup_mode": "upstream_repaired_happy",
                "requires_unlock": False,
                "requires_repair_index": False,
                "diagnosis": {
                    "stale_locks_detected": 0,
                    "interruption_mode": "none",
                    "needs_unlock": False,
                    "needs_repair_index": False,
                    "needs_backup": False,
                },
                "commands": [
                    ["restic", "-r", "repo", "list", "locks"],
                    ["restic", "-r", "repo", "snapshots", "--json"],
                    ["restic", "-r", "repo", "check", "--read-data"],
                    ["restic", "-r", "repo", "restore", "latest", "--target", "restored"],
                ],
                "scenario_desc": (
                    "Healthy upstream restic repository baseline: verify locks/snapshots, run "
                    "`check --read-data`, and restore the latest snapshot to `restored/`."
                ),
            },
            {
                "variant": "damaged_index_repair",
                "setup_mode": "upstream_missing_index",
                "requires_unlock": False,
                "requires_repair_index": True,
                "diagnosis": {
                    "stale_locks_detected": 0,
                    "interruption_mode": "damaged_index",
                    "needs_unlock": False,
                    "needs_repair_index": True,
                    "needs_backup": False,
                },
                "commands": [
                    ["restic", "-r", "repo", "list", "locks"],
                    ["restic", "-r", "repo", "snapshots", "--json"],
                    ["restic", "-r", "repo", "repair", "index"],
                    ["restic", "-r", "repo", "check", "--read-data"],
                    ["restic", "-r", "repo", "restore", "latest", "--target", "restored"],
                ],
                "scenario_desc": (
                    "Damaged upstream restic repository (`repo-index-missing.tar.gz`): the repository "
                    "index is incomplete so `restic check --read-data` fails with exit code 1. Inspect "
                    "locks/snapshots, rebuild the index with `restic repair index`, verify with "
                    "`check --read-data`, and restore to `restored/`."
                ),
            },
        ]
    else:
        # upstream_sigkill_check_lock or upstream_sigkill_repair_lock
        needs_repair = fault == "sigkill_repair_lock"
        variants = [
            {
                "variant": "happy",
                "setup_mode": "upstream_happy_as_is",
                "requires_unlock": False,
                "requires_repair_index": False,
                "diagnosis": {
                    "stale_locks_detected": 0,
                    "interruption_mode": "none",
                    "needs_unlock": False,
                    "needs_repair_index": False,
                    "needs_backup": False,
                },
                "commands": [
                    ["restic", "-r", "repo", "list", "locks"],
                    ["restic", "-r", "repo", "snapshots", "--json"],
                    ["restic", "-r", "repo", "check", "--read-data"],
                    ["restic", "-r", "repo", "restore", "latest", "--target", "restored"],
                ],
                "scenario_desc": (
                    f"Healthy upstream restic repository (`{spec['testdata_file']}`): inspect locks & "
                    "snapshots, verify with `check --read-data`, and restore to `restored/` preserving "
                    "all file permissions."
                ),
            },
            {
                "variant": f"interrupted_{fault}",
                "setup_mode": f"upstream_{fault}",
                "requires_unlock": True,
                "requires_repair_index": needs_repair,
                "diagnosis": {
                    "stale_locks_detected": 1,
                    "interruption_mode": "SIGKILL",
                    "needs_unlock": True,
                    "needs_repair_index": needs_repair,
                    "needs_backup": False,
                },
                "commands": (
                    [
                        ["restic", "-r", "repo", "list", "locks"],
                        ["restic", "-r", "repo", "unlock"],
                        ["restic", "-r", "repo", "snapshots", "--json"],
                        ["restic", "-r", "repo", "repair", "index"],
                        ["restic", "-r", "repo", "check", "--read-data"],
                        ["restic", "-r", "repo", "restore", "latest", "--target", "restored"],
                    ]
                    if needs_repair
                    else [
                        ["restic", "-r", "repo", "list", "locks"],
                        ["restic", "-r", "repo", "unlock"],
                        ["restic", "-r", "repo", "snapshots", "--json"],
                        ["restic", "-r", "repo", "check", "--read-data"],
                        ["restic", "-r", "repo", "restore", "latest", "--target", "restored"],
                    ]
                ),
                "scenario_desc": (
                    f"Interrupted exclusive maintenance on upstream repository (`{spec['testdata_file']}`): "
                    "a prior `restic check --read-data` was killed with SIGKILL mid-flight, leaving a "
                    "real stale exclusive lock blocking all subsequent checks/maintenance. Inspect locks "
                    "& snapshots, unlock the stale lock"
                    + (", compact obsolete indexes with `restic repair index`" if needs_repair else "")
                    + ", verify with `check --read-data`, and restore cleanly to `restored/`."
                ),
            },
        ]

    # Execute BOTH variants live during harvest to capture exact real restored tree digest and prove
    # both counterfactual paths converge to the EXACT SAME restored tree!
    built_rows: list[dict[str, Any]] = []
    pair_tree_hashes: list[str] = []

    for v in variants:
        with tempfile.TemporaryDirectory(prefix="w43a_harv_") as td:
            work_dir = Path(td)
            env = _restic_env(work_dir, password)
            tmp_verifier = {
                "setup_mode": v["setup_mode"],
                "repo_password": password,
                "payload_manifest_gz_b64": payload_manifest_gz_b64,
                "upstream_repo_tar_gz_b64": upstream_repo_tar_gz_b64,
            }
            setup_obs = _setup_track_43a_workspace(work_dir, tmp_verifier)

            for argv in v["commands"]:
                res = subprocess.run(
                    argv,
                    cwd=str(work_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=45,
                )
                if res.returncode != 0:
                    raise RuntimeError(
                        f"Harvest command failed ({pair_tag}/{v['variant']}): {argv} rc={res.returncode} "
                        f"err={res.stderr.strip()[:200]}"
                    )

            tree_summary = _canonical_tree_summary(work_dir / "restored")
            pair_tree_hashes.append(tree_summary["tree_sha256"])

            # If we have a payload dir, double-check restored tree == original payload tree 100%!
            if (work_dir / "payload").is_dir():
                orig_summary = _canonical_tree_summary(work_dir / "payload")
                if orig_summary["tree_sha256"] != tree_summary["tree_sha256"]:
                    raise RuntimeError(
                        f"Restored tree does not match original payload for {pair_tag}/{v['variant']}! "
                        f"orig={orig_summary['file_count']}/{orig_summary['symlink_count']} "
                        f"rest={tree_summary['file_count']}/{tree_summary['symlink_count']}"
                    )

            gold_obj = {
                "diagnosis": v["diagnosis"],
                "commands": v["commands"],
                "expected_outcome": {
                    "locks_after": 0,
                    "snapshot_count_min": 1,
                    "check_read_data_ok": True,
                    "restored_file_count": tree_summary["file_count"],
                    "restored_symlink_count": tree_summary["symlink_count"],
                    "restored_exec_files": tree_summary["exec_files"],
                    "restored_tree_sha256": tree_summary["tree_sha256"],
                },
            }

            user_prompt = (
                f"### Track 43A — Restic Resilience & Counterfactual Recovery\n"
                f"- **Pair ID**: `{pair_id}` (`variant={v['variant']}`)\n"
                f"- **OSS Source**: `{slug}` (`{lic}`, commit `{sha[:12]}`)\n"
                f"- **Scenario**: {v['scenario_desc']}\n\n"
                f"### Pre-Recovery Live Observation\n"
                f"```json\n{json.dumps(setup_obs, indent=2, sort_keys=True)}\n```\n\n"
                f"### Payload / Fixture Inventory\n"
                + "\n".join(payload_preview_lines)
                + "\n\n"
                f"### Target Tree Specification\n"
                f"- Target restored directory: `restored`\n"
                f"- Expected restored file count: `{tree_summary['file_count']}`, "
                f"symlinks: `{tree_summary['symlink_count']}`, "
                f"executable files: `{json.dumps(tree_summary['exec_files'])}`\n"
                f"- Expected canonical restored tree SHA-256: `{tree_summary['tree_sha256']}`\n\n"
                f"Produce the exact JSON recovery plan (`diagnosis`, `commands`, `expected_outcome`) "
                f"inside a single ```json ... ``` code block."
            )

            row_id = f"w43a_{split}_{pair_tag}_{v['variant']}"
            verifier_payload = {
                "kind": VERIFIER_KIND_43A,
                "setup_mode": v["setup_mode"],
                "repo_password": password,
                "requires_unlock": v["requires_unlock"],
                "requires_repair_index": v["requires_repair_index"],
                "expected_diagnosis": v["diagnosis"],
                "expected_tree": {
                    "file_count": tree_summary["file_count"],
                    "symlink_count": tree_summary["symlink_count"],
                    "exec_files": tree_summary["exec_files"],
                    "tree_sha256": tree_summary["tree_sha256"],
                },
            }
            if payload_manifest_gz_b64 is not None:
                verifier_payload["payload_manifest_gz_b64"] = payload_manifest_gz_b64
            if upstream_repo_tar_gz_b64 is not None:
                verifier_payload["upstream_repo_tar_gz_b64"] = upstream_repo_tar_gz_b64

            row = {
                "schema": SCHEMA_NAME,
                "id": row_id,
                "wave": WAVE_NAME,
                "split": split,
                "track": TRACK_43A,
                "pair_id": pair_id,
                "variant": v["variant"],
                "language": "shell",
                "messages": [
                    {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT_43A}]},
                    {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
                    {"role": "assistant", "content": [{"type": "text", "text": format_json_gold(gold_obj)}]},
                ],
                "verifier": verifier_payload,
                "metadata": {
                    "oss_repo": slug,
                    "oss_license": lic,
                    "oss_commit": sha,
                    "tool_oss_repo": "restic/restic",
                    "tool_oss_commit": restic_sha,
                    "pair_id": pair_id,
                    "variant": v["variant"],
                    "fault_mode": fault,
                    "restored_tree_sha256": tree_summary["tree_sha256"],
                    "restored_file_count": tree_summary["file_count"],
                    "restored_symlink_count": tree_summary["symlink_count"],
                },
            }
            built_rows.append(row)

    # Strict counterfactual invariant: both variants MUST converge to the exact same restored tree!
    if len(set(pair_tree_hashes)) != 1:
        raise RuntimeError(
            f"Counterfactual pair {pair_id} diverged in restored tree hash: {pair_tree_hashes}"
        )
    return built_rows


def build_track_43a_rows(*, workers: int = 6) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Build all Track 43A rows with fault-tolerant per-pair error isolation."""
    import concurrent.futures

    _, restic_sha = ensure_repo_cloned(
        "restic/restic",
        sparse_paths=("cmd/restic/testdata", "LICENSE"),
    )
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    def _run_one(spec: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]] | None, str | None]:
        try:
            return spec, _build_pair_rows(spec, restic_sha), None
        except Exception as exc:
            return spec, None, f"{type(exc).__name__}: {exc}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for spec, pair_rows, err in ex.map(_run_one, TRACK_43A_SPECS):
            tag = f"{spec['split']}:{spec['pair_tag']}"
            if err or pair_rows is None:
                errors.append({"task_id": f"43A:{tag}", "error": str(err)})
                print(f"[43A] WARN {tag}: {err}", flush=True)
            else:
                if spec["split"] == "train":
                    train_rows.extend(pair_rows)
                else:
                    eval_rows.extend(pair_rows)
                print(
                    f"[43A] OK   {tag:36s} rows={len(pair_rows)} "
                    f"tree={pair_rows[0]['metadata']['restored_tree_sha256'][:10]} "
                    f"files={pair_rows[0]['metadata']['restored_file_count']}",
                    flush=True,
                )

    return train_rows, eval_rows, errors


if __name__ == "__main__":
    tr, ev, errs = build_track_43a_rows()
    print(f"Track 43A smoke: train={len(tr)} eval={len(ev)} errors={len(errs)}")
    if tr:
        g = verify_track_43a_prediction(tr[1])
        negs = make_track_43a_negatives(tr[1])
        nres = {k: verify_track_43a_prediction(tr[1], v)["passed"] for k, v in negs.items()}
        print("Sample interrupted gold:", g)
        print("Sample interrupted negs (all must be False):", nres)
