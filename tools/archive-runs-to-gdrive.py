#!/usr/bin/env python3
"""Archive completed runs & spent SFT waves to Google Drive via `rclone`, verify remote integrity, and optionally prune local copies.

Safety guarantees:
  1. Compresses each target directory into a deterministic `.tar.gz` archive + writes a `.sha256` sidecar.
  2. Uploads both `.tar.gz` and `.sha256` to `gdrive:lm.exe-archive/<category>/`.
  3. Verifies exact remote file presence AND byte-size equality via `rclone lsjson` before deleting anything.
  4. Never deletes any target unless `--prune-local` is explicitly passed AND remote verification succeeded 100%.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RCLONE_BIN = shutil.which("rclone") or str(Path.home() / ".local" / "bin" / "rclone")


def _hash_file(path: Path) -> tuple[str, str]:
    h256 = hashlib.sha256()
    hmd5 = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h256.update(chunk)
            hmd5.update(chunk)
    return h256.hexdigest(), hmd5.hexdigest()


def _dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def _rclone_lsjson(remote_path: str) -> list[dict[str, Any]]:
    proc = subprocess.run(
        [RCLONE_BIN, "lsjson", "--hash", remote_path],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        return []
    try:
        return json.loads(proc.stdout)
    except Exception:
        return []


def _remote_hash_matches(item: dict[str, Any] | None, *, expected_size: int, expected_sha256: str, expected_md5: str) -> bool:
    if item is None or int(item.get("Size", -1)) != expected_size:
        return False
    hashes = {str(k).lower(): str(v).lower() for k, v in (item.get("Hashes") or {}).items()}
    if "sha256" in hashes:
        return hashes["sha256"] == expected_sha256.lower()
    if "md5" in hashes:
        return hashes["md5"] == expected_md5.lower()
    return False


def archive_and_upload_one(
    target: Path,
    *,
    remote_dir: str,
    prune_local: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    if not target.exists():
        return {"target": str(target), "ok": False, "error": "not_found"}

    raw_bytes = _dir_size_bytes(target)
    archive_name = f"{target.name}.tar.gz"
    sha_name = f"{archive_name}.sha256"

    with tempfile.TemporaryDirectory(prefix="lmexe_gdrive_") as td:
        td_path = Path(td)
        archive_path = td_path / archive_name
        sha_path = td_path / sha_name

        # Create compressed tar.gz preserving relative directory name
        with tarfile.open(archive_path, "w:gz", compresslevel=3) as tf:
            tf.add(target, arcname=target.name)

        digest, md5_digest = _hash_file(archive_path)
        arc_bytes = archive_path.stat().st_size
        sha_path.write_text(f"{digest}  {archive_name}\n", encoding="utf-8")
        sha_sidecar_sha256, sha_sidecar_md5 = _hash_file(sha_path)

        subprocess.run([RCLONE_BIN, "mkdir", remote_dir], check=True, timeout=60)
        for local_f in (archive_path, sha_path):
            subprocess.run(
                [
                    RCLONE_BIN,
                    "copyto",
                    str(local_f),
                    f"{remote_dir}/{local_f.name}",
                    "--transfers",
                    "4",
                    "--retries",
                    "5",
                    "--drive-chunk-size",
                    "64M",
                    "--stats",
                    "60s",
                    "--stats-one-line",
                ],
                check=True,
                timeout=7200,
            )

        # Verify remote file exists with exact matching byte size AND server-side cryptographic hash (SHA-256 / MD5)
        remote_items = {it["Name"]: it for it in _rclone_lsjson(remote_dir)}
        rem_arc = remote_items.get(archive_name)
        rem_sha = remote_items.get(sha_name)
        verified = (
            _remote_hash_matches(
                rem_arc,
                expected_size=arc_bytes,
                expected_sha256=digest,
                expected_md5=md5_digest,
            )
            and _remote_hash_matches(
                rem_sha,
                expected_size=sha_path.stat().st_size,
                expected_sha256=sha_sidecar_sha256,
                expected_md5=sha_sidecar_md5,
            )
        )
        if not verified:
            return {
                "target": str(target),
                "ok": False,
                "error": f"remote_hash_verify_failed: expected_size={arc_bytes} sha256={digest}, got={rem_arc}",
            }

    pruned = False
    if prune_local and verified:
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        pruned = True

    return {
        "target": target.name,
        "remote": f"{remote_dir}/{archive_name}",
        "ok": True,
        "raw_mb": round(raw_bytes / 1e6, 2),
        "archive_mb": round(arc_bytes / 1e6, 2),
        "sha256": digest,
        "pruned_local": pruned,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--remote-dir", type=str, default="gdrive:lm.exe-archive/spent-runs")
    ap.add_argument("--prune-local", action="store_true")
    ap.add_argument("--manifest-out", type=Path, default=None)
    ap.add_argument("targets", nargs="+", type=Path)
    args = ap.parse_args(argv)

    results: list[dict[str, Any]] = []
    tot_raw = 0.0
    tot_arc = 0.0
    for tgt in args.targets:
        p = tgt if tgt.is_absolute() else (REPO_ROOT / tgt)
        print(f"[archive] processing {p} -> {args.remote_dir} (prune={args.prune_local})...", flush=True)
        res = archive_and_upload_one(p, remote_dir=args.remote_dir, prune_local=args.prune_local)
        results.append(res)
        if res.get("ok"):
            tot_raw += float(res["raw_mb"])
            tot_arc += float(res["archive_mb"])
        print(f"[archive]   -> {json.dumps(res)}", flush=True)

    summary = {
        "remote_dir": args.remote_dir,
        "prune_local": args.prune_local,
        "total_targets": len(results),
        "succeeded": sum(1 for r in results if r.get("ok")),
        "failed": sum(1 for r in results if not r.get("ok")),
        "total_raw_mb": round(tot_raw, 2),
        "total_archive_mb": round(tot_arc, 2),
        "results": results,
    }
    if args.manifest_out:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
