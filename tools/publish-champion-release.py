#!/usr/bin/env python3
"""Gated Champion Release & Chunky Transfer Publisher for Futamura-26B (`lm.exe`).

Enforces our release invariants automatically:
  1. Verifies mandatory **9/9 Canary Gate v2 PASS** from `canary_gate.json` (refuses to publish otherwise).
  2. Verifies the HF model card `README.md` satisfies Tinker's `push-hf` rule:
     the FIRST `tinker://...` URI in the file MUST equal the training `weights` URI being pushed
     (with the public `sampler_weights` URI listed second).
  3. Publishes the public sampler checkpoint on Tinker (`tinker checkpoint publish <sampler_uri>`).
  4. Uploads the updated model card `README.md` to Hugging Face (`gabrielpickard/futamura-26b`)
     and runs `tinker checkpoint push-hf --repo gabrielpickard/futamura-26b --public --no-model-card <weights_uri>`.
  5. Optionally refreshes `/home/werg/chunky/runs/lm_exe_transfer` (inside a RAM-capped systemd scope)
     and uploads to `gdrive:chunky-lm-exe-transfer/` via manifest-last 3-pass `rclone copy`.

Always test with `--dry-run` first!
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TINKER_URI_RE = re.compile(r"tinker://[^\s`\"')>]+")


def validate_canary_gate(gate_json_path: Path) -> tuple[bool, list[str], dict[str, Any]]:
    """Verify Canary Gate v2 JSON shows 100% pass across all required gates."""
    if not gate_json_path.is_file():
        return False, [f"missing canary gate file: {gate_json_path}"], {}
    data = json.loads(gate_json_path.read_text(encoding="utf-8"))
    errors: list[str] = []

    overall = data.get("overall_pass")
    if overall is None:
        overall = data.get("passed")
    if overall is not True:
        errors.append(f"overall_pass is not True (got {overall!r})")

    gates = data.get("gates") or data.get("checks") or []
    if isinstance(gates, dict):
        gate_items = [{"name": k, **(v if isinstance(v, dict) else {"passed": bool(v)})} for k, v in gates.items()]
    elif isinstance(gates, list):
        gate_items = gates
    else:
        gate_items = []

    req_gates = [g for g in gate_items if not g.get("diagnostic", False) and not g.get("informational", False)]
    if len(req_gates) < 9:
        errors.append(f"expected >= 9 required Canary Gate v2 checks, found {len(req_gates)}")
    for g in req_gates:
        g_pass = g.get("passed")
        if g_pass is None:
            g_pass = g.get("pass")
        if g_pass is not True:
            errors.append(f"gate failed: {g.get('check') or g.get('name') or g.get('id') or g}")

    return len(errors) == 0, errors, data


def validate_hf_readme_uri_order(readme_path: Path, weights_uri: str, sampler_uri: str) -> tuple[bool, list[str]]:
    """Enforce `tinker checkpoint push-hf` invariant: FIRST `tinker://` URI == training `weights_uri`."""
    if not readme_path.is_file():
        return False, [f"missing HF README: {readme_path}"]
    text = readme_path.read_text(encoding="utf-8")
    uris = TINKER_URI_RE.findall(text)
    errors: list[str] = []
    if not uris:
        errors.append("no tinker:// URI found in HF README")
        return False, errors
    if uris[0] != weights_uri:
        errors.append(
            f"first tinker:// URI in {readme_path.name} is {uris[0]!r}, "
            f"but push-hf requires it to match training weights URI {weights_uri!r}"
        )
    if sampler_uri not in uris:
        errors.append(f"public sampler URI {sampler_uri!r} not found in {readme_path.name}")
    return len(errors) == 0, errors


def _load_secret(path: Path, env_key: str) -> str:
    val = os.environ.get(env_key, "").strip()
    if val:
        return val
    if path.is_file():
        raw = path.read_text(encoding="utf-8").strip()
        if "=" in raw:
            raw = raw.split("=", 1)[1].strip().strip("'\"")
        return raw
    return ""


def _run(cmd: list[str], *, env: dict[str, str], dry_run: bool, cwd: Path | None = None) -> None:
    print(f"[{'DRY-RUN' if dry_run else 'EXEC'}] {' '.join(cmd)}")
    if dry_run:
        return
    subprocess.run(cmd, env=env, cwd=str(cwd or REPO_ROOT), check=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--canary-gate-json", type=Path, required=True)
    ap.add_argument("--weights-uri", required=True, help="Tinker training weights URI (tinker://.../weights/...)")
    ap.add_argument("--sampler-uri", required=True, help="Tinker sampler weights URI (tinker://.../sampler_weights/...)")
    ap.add_argument("--hf-readme", type=Path, required=True, help="Prepared Hugging Face model card README.md")
    ap.add_argument("--hf-repo", default="gabrielpickard/futamura-26b")
    ap.add_argument("--skip-chunky-sync", action="store_true")
    ap.add_argument("--skip-tinker-prune", action="store_true")
    ap.add_argument(
        "--keep-superseded-public",
        action="store_true",
        help="Keep older superseded public Tinker checkpoints instead of unpublishing and deleting them.",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    gate_ok, gate_errs, _ = validate_canary_gate(args.canary_gate_json)
    if not gate_ok:
        print("REFUSING TO PUBLISH — Canary Gate v2 check failed:", file=sys.stderr)
        for err in gate_errs:
            print(f"  - {err}", file=sys.stderr)
        return 2

    readme_ok, readme_errs = validate_hf_readme_uri_order(args.hf_readme, args.weights_uri, args.sampler_uri)
    if not readme_ok:
        print("REFUSING TO PUBLISH — HF README URI order check failed:", file=sys.stderr)
        for err in readme_errs:
            print(f"  - {err}", file=sys.stderr)
        return 3

    env = dict(os.environ)
    tinker_key = _load_secret(Path.home() / "tinker", "TINKER_API_KEY")
    hf_token = _load_secret(Path.home() / "hf_tok", "HF_TOKEN")
    if tinker_key:
        env["TINKER_API_KEY"] = tinker_key
    if hf_token:
        env["HF_TOKEN"] = hf_token
        env["HUGGING_FACE_HUB_TOKEN"] = hf_token

    tinker_bin = str(REPO_ROOT / ".venv-tinker/bin/tinker")
    py_bin = str(REPO_ROOT / ".venv-tinker/bin/python")

    # 1. Publish public sampler checkpoint on Tinker
    _run([tinker_bin, "checkpoint", "publish", args.sampler_uri], env=env, dry_run=args.dry_run)

    # 2. Upload HF README.md FIRST (so push-hf sees weights_uri as first tinker:// URI)
    upload_code = (
        "from huggingface_hub import HfApi; import os; "
        f"HfApi(token=os.environ['HF_TOKEN']).upload_file("
        f"path_or_fileobj={str(args.hf_readme.resolve())!r}, "
        f"path_in_repo='README.md', repo_id={args.hf_repo!r}, repo_type='model', "
        f"commit_message='Update Futamura-26B champion model card')"
    )
    _run([py_bin, "-c", upload_code], env=env, dry_run=args.dry_run)

    # 3. Push weights to Hugging Face via tinker checkpoint push-hf
    _run(
        [
            tinker_bin,
            "checkpoint",
            "push-hf",
            "--repo",
            args.hf_repo,
            "--public",
            "--no-model-card",
            args.weights_uri,
        ],
        env=env,
        dry_run=args.dry_run,
    )

    # 4. Refresh Chunky transfer bundle (RAM-capped) + sync to Google Drive
    if not args.skip_chunky_sync:
        chunky_root = Path.home() / "chunky"
        chunky_bin = chunky_root / ".venv/bin/chunky"
        if chunky_root.is_dir() and chunky_bin.is_file():
            export_cmd = [
                "systemd-run",
                "--user",
                "--scope",
                "-p",
                "MemoryHigh=2G",
                "-p",
                "MemoryMax=3G",
                str(chunky_bin),
                "export-lm-exe",
                "--lm-exe-root",
                str(REPO_ROOT),
                "--out",
                str(chunky_root / "runs/lm_exe_transfer"),
            ]
            _run(
                export_cmd,
                env={**env, "OMP_NUM_THREADS": "1", "MALLOC_ARENA_MAX": "2"},
                dry_run=args.dry_run,
                cwd=chunky_root,
            )
            transfer_dir = str(chunky_root / "runs/lm_exe_transfer")
            remote_dir = "gdrive:chunky-lm-exe-transfer/"
            # Manifest-last 3-pass additive copy (never destructive `rclone sync`, so concurrent readers
            # never observe deleted shards or indexes/manifests pointing to un-uploaded files).
            for extra_filters in (
                ["--filter", "- *manifest.json", "--filter", "- *_index.json"],
                ["--filter", "+ *_index.json", "--filter", "- *"],
                ["--filter", "+ *manifest.json", "--filter", "- *"],
            ):
                _run(
                    [
                        "rclone",
                        "copy",
                        transfer_dir,
                        remote_dir,
                        *extra_filters,
                        "--transfers",
                        "4",
                        "--stats-one-line",
                    ],
                    env=env,
                    dry_run=args.dry_run,
                )

    # 5. Auto-prune superseded remote Tinker checkpoints (keep new champion + anchor teachers)
    if not args.skip_tinker_prune:
        prune_cmd = [
            py_bin,
            str(REPO_ROOT / "tools/prune-tinker-checkpoints.py"),
            "--keep",
            args.weights_uri,
            "--keep",
            args.sampler_uri,
        ]
        if not args.keep_superseded_public:
            prune_cmd.append("--prune-superseded-public")
        if not args.dry_run:
            prune_cmd.append("--apply")
        _run(prune_cmd, env=env, dry_run=args.dry_run)

    print("Champion release workflow completed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
