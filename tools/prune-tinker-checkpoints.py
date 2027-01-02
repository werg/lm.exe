#!/usr/bin/env python3
"""Allowlist-based Tinker remote checkpoint pruner for `lm.exe`.

Keeps remote Tinker checkpoint storage lean across multi-stage RL + polish runs
by deleting superseded intermediate training/sampler checkpoints while strictly
protecting the active champion, in-flight candidates, and pinned anchor teachers.

Defaults to dry-run mode; pass `--apply` to execute deletions.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any

DEFAULT_ANCHOR_TEACHERS = (
    "tinker://ee80cf83-9083-59be-81c8-07ff4185ca6e:train:0/sampler_weights/stage17-final-000024",
)


def _load_tinker_key(key_file: Path | None = None) -> str:
    if key_file is not None and key_file.is_file():
        raw = key_file.read_text(encoding="utf-8").strip()
        if "=" in raw:
            raw = raw.split("=", 1)[1].strip().strip("'\"")
        return raw
    val = os.environ.get("TINKER_API_KEY", "").strip()
    if val:
        return val
    p = Path.home() / "tinker"
    if p.is_file():
        raw = p.read_text(encoding="utf-8").strip()
        if "=" in raw:
            raw = raw.split("=", 1)[1].strip().strip("'\"")
        return raw
    return ""


DEFAULT_OWNED_PREFIXES = (
    "stage17",
    "stage16",
    "stage15",
    "stage14",
    "lm-exe",
    "futamura",
)


def _is_owned_checkpoint(uri: str, owned_prefixes: tuple[str, ...]) -> bool:
    if not owned_prefixes:
        return True
    leaf = uri.rsplit("/", 1)[-1].lower()
    return any(leaf.startswith(p.lower()) for p in owned_prefixes)


def select_checkpoints_to_prune(
    checkpoints: list[dict[str, Any]],
    *,
    keep_uris: set[str],
    prune_superseded_public: bool = False,
    owned_prefixes: tuple[str, ...] = DEFAULT_OWNED_PREFIXES,
    checkpoint_type: str = "all",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition checkpoints into (kept, to_prune), protecting non-owned projects."""
    kept: list[dict[str, Any]] = []
    to_prune: list[dict[str, Any]] = []
    ctype_filter = (checkpoint_type or "all").strip().lower()
    for ckpt in checkpoints:
        uri = str(ckpt.get("tinker_path") or "")
        is_public = bool(ckpt.get("public", False))
        ctype = str(ckpt.get("checkpoint_type") or "").strip().lower()
        if uri in keep_uris or not _is_owned_checkpoint(uri, owned_prefixes):
            kept.append(ckpt)
        elif ctype_filter != "all" and ctype != ctype_filter:
            kept.append(ckpt)
        elif is_public and not prune_superseded_public:
            kept.append(ckpt)
        else:
            to_prune.append(ckpt)
    return kept, to_prune


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--keep",
        action="append",
        default=[],
        help="Tinker checkpoint URI to protect (repeatable).",
    )
    ap.add_argument(
        "--no-default-anchors",
        action="store_true",
        help="Do not automatically protect DEFAULT_ANCHOR_TEACHERS.",
    )
    ap.add_argument(
        "--prune-superseded-public",
        action="store_true",
        help="Also unpublish and delete public checkpoints not in --keep.",
    )
    ap.add_argument(
        "--owned-prefixes",
        default=",".join(DEFAULT_OWNED_PREFIXES),
        help="Comma-separated checkpoint name prefixes owned by lm.exe (protects other projects sharing the account).",
    )
    ap.add_argument(
        "--key-file",
        type=Path,
        default=None,
        help="Path to Tinker API key file (e.g. ~/tinker for Account A or ~/tinker2 for Account B).",
    )
    ap.add_argument(
        "--checkpoint-type",
        choices=("all", "training", "sampler"),
        default="all",
        help="Restrict pruning to a specific checkpoint type (use `training` to sweep bulky 8.8 GiB states only).",
    )
    ap.add_argument(
        "--protect-registry",
        type=Path,
        default=None,
        help="Optional specialist registry.json whose active sampler & generalist URIs will be protected.",
    )
    ap.add_argument(
        "--apply",
        action="store_true",
        help="Actually unpublish/delete selected checkpoints (default: dry-run).",
    )
    args = ap.parse_args(argv)

    keep_uris = {u.strip() for u in args.keep if u and u.strip()}
    if not args.no_default_anchors:
        keep_uris.update(DEFAULT_ANCHOR_TEACHERS)
    if args.protect_registry and args.protect_registry.is_file():
        import json as _json

        reg = _json.loads(args.protect_registry.read_text(encoding="utf-8"))
        for k in ("generalist_weights", "generalist_sampler"):
            if reg.get(k):
                keep_uris.add(str(reg[k]))
        for rec in (reg.get("specialists") or {}).values():
            if rec.get("sampler_checkpoint"):
                keep_uris.add(str(rec["sampler_checkpoint"]))

    if not keep_uris:
        print("Refusing to prune with an empty keep set.", file=sys.stderr)
        return 2

    api_key = _load_tinker_key(args.key_file)
    if api_key:
        os.environ["TINKER_API_KEY"] = api_key

    import tinker

    rc = tinker.RestClient()
    raw_ckpts: list[Any] = []
    offset = 0
    while True:
        resp = rc.list_user_checkpoints(limit=100, offset=offset).result()
        batch = getattr(resp, "checkpoints", None) or []
        raw_ckpts.extend(batch)
        if len(batch) < 100:
            break
        offset += len(batch)

    records = [
        {
            "tinker_path": str(getattr(c, "tinker_path", "")),
            "checkpoint_type": str(getattr(c, "checkpoint_type", "")),
            "public": bool(getattr(c, "public", False)),
            "size_bytes": int(getattr(c, "size_bytes", 0) or 0),
            "time": str(getattr(c, "time", ""))[:19],
        }
        for c in sorted(raw_ckpts, key=lambda x: str(getattr(x, "time", "")))
    ]

    owned_prefixes = tuple(p.strip() for p in str(args.owned_prefixes).split(",") if p.strip())
    kept, to_prune = select_checkpoints_to_prune(
        records,
        keep_uris=keep_uris,
        prune_superseded_public=args.prune_superseded_public,
        owned_prefixes=owned_prefixes,
        checkpoint_type=args.checkpoint_type,
    )

    total_bytes = sum(r["size_bytes"] for r in records)
    kept_bytes = sum(r["size_bytes"] for r in kept)
    prune_bytes = sum(r["size_bytes"] for r in to_prune)

    print(
        f"Tinker storage summary: {len(records)} checkpoints ({total_bytes / 1e9:.2f} GB) -> "
        f"keep {len(kept)} ({kept_bytes / 1e9:.2f} GB), "
        f"{'DELETE' if args.apply else 'WOULD DELETE'} {len(to_prune)} ({prune_bytes / 1e9:.2f} GB)"
    )
    for r in kept:
        print(
            f"  [KEEP ] {r['time']} | {r['checkpoint_type']:8s} | pub={str(r['public']):5s} | "
            f"{r['size_bytes'] / 1e9:5.2f}G | {r['tinker_path']}"
        )
    for r in to_prune:
        tag = "PRUNE" if args.apply else "DRY  "
        print(
            f"  [{tag}] {r['time']} | {r['checkpoint_type']:8s} | pub={str(r['public']):5s} | "
            f"{r['size_bytes'] / 1e9:5.2f}G | {r['tinker_path']}"
        )

    if not args.apply:
        return 0

    deleted = 0
    for r in to_prune:
        uri = r["tinker_path"]
        try:
            if r["public"]:
                rc.unpublish_checkpoint_from_tinker_path(uri).result()
                print(f"  unpublished: {uri}")
            rc.delete_checkpoint_from_tinker_path(uri).result()
            deleted += 1
            print(f"  deleted:     {uri}")
        except Exception as exc:
            print(f"  WARNING: failed to prune {uri}: {exc}", file=sys.stderr)

    print(f"Pruned {deleted}/{len(to_prune)} checkpoints (~{prune_bytes / 1e9:.2f} GB freed).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
