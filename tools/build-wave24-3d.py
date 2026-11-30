#!/usr/bin/env python3
"""Unified builder, verifier, negative-tester, TmlV0Renderer dry-run checker,
and strict 0-overlap auditor for:
  - Wave 24 Train: `runs/wave24-3d-modeling/train.jsonl`
  - Frozen Held-Out Eval: `runs/3d-model-bench-v1/benchmark.jsonl`

Builds and merges all 6 real-OSS 3D tracks:
  - Track 1 (`image-to-3d-cad`)       via `tools/wave24_3d_cad_sdf.py`
  - Track 2 (`3d-model-edit`)         via `tools/wave24_3d_edits.py`
  - Track 3 (`image-to-3d-sdf`)       via `tools/wave24_3d_cad_sdf.py`
  - Track 4 (`3d-mesh-script-ops`)    via `tools/wave24_3d_mesh_ops.py`
  - Track 5 (`3d-pose-from-image`)    via `tools/wave24_3d_mesh_ops.py`
  - Track 6 (`svg-to-3d-extrude`)     via `tools/wave24_3d_cad_sdf.py`

Audits:
  - Strict 0 repo overlap between train and eval (`repo_overlap_with_other_split == []`)
  - Strict 0 cross-split asset path leakage (both PNGs and OBJ meshes)
  - 100% PIL image integrity + dimension/disk stats
  - 100% deterministic verifier self-check pass rate (score >= 0.98)
  - 100% negative-verification rejection across all 6 verifier kinds
  - 100% `TmlV0Renderer` tokenization dry-run under 65536 tokens (local only, no Tinker API calls)
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

from PIL import Image
import torch

_TOOLS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TOOLS_DIR.parent
for _p in (str(_TOOLS_DIR), str(_REPO_ROOT / "training")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave24_3d_lib as lib  # noqa: E402
import wave24_3d_cad_sdf as cad_sdf  # noqa: E402
import wave24_3d_edits as edits  # noqa: E402
import wave24_3d_mesh_ops as mesh_ops  # noqa: E402


PART_FILES = [
    "track1_image_to_3d_cad.jsonl",
    "track2_3d_model_edit.jsonl",
    "track3_image_to_3d_sdf.jsonl",
    "track4_3d_mesh_script_ops.jsonl",
    "track5_3d_pose_from_image.jsonl",
    "track6_svg_to_3d_extrude.jsonl",
]

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def _prune_unreferenced_pngs(split: str, rows: list[dict[str, Any]]) -> int:
    referenced = {
        lib.resolve_repo_path(p).resolve()
        for r in rows
        for p in r.get("image_paths", [])
    }
    assets_root = lib.split_out_dir(split) / "assets"
    removed = 0
    if assets_root.is_dir():
        for p in list(assets_root.rglob("*.png")):
            if p.resolve() not in referenced:
                p.unlink(missing_ok=True)
                removed += 1
    return removed


def _run_negative_tests(eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Run adversarial / corrupted predictions across all 6 verifier kinds and assert 100% rejection."""
    by_kind: dict[str, dict[str, Any]] = {}
    for r in eval_rows:
        k = r["verifier"]["kind"]
        if k not in by_kind:
            by_kind[k] = r
    results: dict[str, Any] = {}
    all_rejected = True

    for kind, row in sorted(by_kind.items()):
        tests: list[tuple[str, str]] = []
        if kind == "cad_csg_multiview":
            tests = [
                ("wrong_shape", "def build_model():\n    return sphere(0.18)"),
                ("syntax_error", "def build_model(:\n    pass"),
                ("forbidden_call", "def build_model():\n    return eval('sphere(0.5)')"),
            ]
        elif kind == "cad_edit_multiview":
            tests = [
                ("unedited_copy", row["verifier"]["source_code"]),
                ("wrong_shape", "def build_model():\n    return box(0.25)"),
            ]
        elif kind == "sdf_program_multiview":
            tests = [
                ("wrong_sdf", "import torch\ndef sdf(p):\n    return torch.linalg.norm(p, dim=-1) - 0.15"),
                ("nan_sdf", "import torch\ndef sdf(p):\n    return torch.full(p.shape[:-1], float('nan'))"),
            ]
        elif kind == "mesh_script_invariants":
            if row["verifier"]["op_mode"] == "analyze":
                tests = [
                    ("wrong_metrics", "def analyze_mesh(V, F):\n    return {'num_vertices': 0, 'num_faces': 0}"),
                ]
            else:
                tests = [
                    ("identity_noop_or_wrong", "import numpy as np\ndef transform_mesh(V, F):\n    return V * 0.2 + 0.7, F"),
                    ("inverted_winding", "import numpy as np\ndef transform_mesh(V, F):\n    return V, F[:, [0, 2, 1]]"),
                ]
        elif kind == "mesh_pose_rerender":
            tests = [
                ("wrong_pose", json.dumps({"rx_deg": 180.0, "ry_deg": 90.0, "rz_deg": -90.0, "tx": 0.6, "ty": -0.5, "tz": 0.4, "scale": 0.4})),
                ("bad_json", "{not valid json"),
            ]
        elif kind == "svg_extrude_3d_multiview":
            tests = [
                ("wrong_extrude", "def build_model():\n    return box((0.2, 0.2, 0.2))"),
                ("empty_code", "x = 1"),
            ]

        kind_cases = []
        for label, bad_pred in tests:
            res = lib.verify_3d_prediction(row, pred_text=bad_pred)
            rejected = not bool(res.get("passed"))
            if not rejected:
                all_rejected = False
            kind_cases.append({"case": label, "rejected": rejected, "score": res.get("score"), "reason": res.get("reason", "")})
        results[kind] = {"row_id": row["id"], "all_rejected": all(c["rejected"] for c in kind_cases), "cases": kind_cases}

    # Also test an `analyze` mesh row specifically if the first sampled mesh row was `transform`
    for r in eval_rows:
        if r["verifier"]["kind"] == "mesh_script_invariants" and r["verifier"]["op_mode"] == "analyze":
            res = lib.verify_3d_prediction(r, pred_text="def analyze_mesh(V, F):\n    return {'num_vertices': -1}")
            rej = not bool(res.get("passed"))
            if not rej:
                all_rejected = False
            results["mesh_script_invariants"]["cases"].append(
                {"case": "analyze_wrong_metrics", "rejected": rej, "score": res.get("score"), "reason": res.get("reason", "")}
            )
            results["mesh_script_invariants"]["all_rejected"] = all(
                c["rejected"] for c in results["mesh_script_invariants"]["cases"]
            )
            break

    return {"all_negative_tests_rejected": all_rejected, "per_kind": results}


def _run_tml_renderer_dry_run(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    effort: float = 0.5,
    max_ctx: int = 65536,
) -> dict[str, Any]:
    """Verify 100% of train & eval multimodal rows hydrate + tokenize cleanly via `TmlV0Renderer` (zero API calls)."""
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import TrainOnWhat, get_renderer
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(model)
    rname = model_info.get_recommended_renderer_name(model)
    renderer = get_renderer(rname, tokenizer)
    train_on_what = TrainOnWhat.CUSTOMIZED

    def hydrate(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            content = msg.get("content")
            if isinstance(content, list):
                parts: list[dict[str, Any]] = []
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") == "image_path":
                        abs_p = lib.resolve_repo_path(blk["path"])
                        with Image.open(abs_p) as im:
                            rgb = im.convert("RGB")
                        parts.append({"type": "image", "image": rgb})
                    else:
                        parts.append(blk)
                new_content: Any = parts
            else:
                new_content = content
            out.append({"role": role, "content": new_content, "trainable": role == "assistant"})
        return out

    summary: dict[str, Any] = {"model": model, "renderer": rname, "max_ctx": max_ctx, "splits": {}}
    all_ok = True
    for label, rows in (("train", train_rows), ("eval", eval_rows)):
        lengths: list[int] = []
        failed: list[dict[str, str]] = []
        for r in rows:
            try:
                msgs = hydrate(r["messages"])
                rendered = renderer.build_supervised_examples(msgs, train_on_what=train_on_what, effort=effort)
                if not rendered:
                    raise ValueError("empty rendered examples")
                row_max = 0
                for mi, weights in rendered:
                    n_tok = int(mi.length)
                    row_max = max(row_max, n_tok)
                    if n_tok > max_ctx:
                        raise ValueError(f"token length {n_tok} > {max_ctx}")
                    _ = datum_from_model_input_weights(mi, weights, max_length=None)
                lengths.append(row_max)
            except Exception as exc:
                failed.append({"id": str(r.get("id")), "error": f"{type(exc).__name__}: {exc}"})
        if failed:
            all_ok = False
        lengths_sorted = sorted(lengths)
        p95 = lengths_sorted[int(0.95 * (len(lengths_sorted) - 1))] if lengths_sorted else 0
        summary["splits"][label] = {
            "total": len(rows),
            "ok": len(lengths),
            "failed": len(failed),
            "min_tokens": min(lengths) if lengths else 0,
            "mean_tokens": round(sum(lengths) / max(len(lengths), 1), 1),
            "p95_tokens": p95,
            "max_tokens": max(lengths) if lengths else 0,
            "sample_failures": failed[:5],
        }
    summary["all_ok"] = all_ok
    return summary


def _audit_split(
    split: str,
    rows: list[dict[str, Any]],
    *,
    other_split_repos: set[str],
    negative_tests: dict[str, Any] | None = None,
    renderer_dry_run: dict[str, Any] | None = None,
) -> dict[str, Any]:
    expected_prefix = "runs/wave24-3d-modeling/assets/" if split == "train" else "runs/3d-model-bench-v1/assets/"
    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    missing_images: list[str] = []
    bad_images: list[str] = []
    missing_meshes: list[str] = []
    cross_split_assets: list[str] = []
    failed_self_checks: list[dict[str, Any]] = []
    checked_assets: dict[str, dict[str, Any]] = {}

    track_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    repo_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    verifier_counts: Counter[str] = Counter()
    track_pass: Counter[str] = Counter()

    for row in rows:
        rid = row["id"]
        if rid in seen_ids:
            dup_ids.append(rid)
        seen_ids.add(rid)

        track = row["track"]
        track_counts[track] += 1
        family_counts[row["family"]] += 1
        repo_counts[row["oss_repo"]] += 1
        license_counts[row["oss_license"]] += 1
        verifier_counts[row["verifier"]["kind"]] += 1

        sc_pass = bool(row["verifier"].get("self_check_passed"))
        sc_score = float(row["verifier"].get("self_check_score", 0.0))
        if sc_pass and sc_score >= 0.98:
            track_pass[track] += 1
        else:
            failed_self_checks.append(
                {"id": rid, "track": track, "score": sc_score, "details": row["verifier"].get("self_check_details")}
            )

        msg_img_paths = [
            blk["path"]
            for msg in row.get("messages", [])
            if isinstance(msg.get("content"), list)
            for blk in msg["content"]
            if isinstance(blk, dict) and blk.get("type") == "image_path"
        ]
        all_paths = list(dict.fromkeys([*row.get("image_paths", []), *msg_img_paths]))
        for rel_p in all_paths:
            if not rel_p.startswith(expected_prefix):
                cross_split_assets.append(f"{rid}:{rel_p}")
            if rel_p in checked_assets:
                continue
            abs_p = lib.resolve_repo_path(rel_p)
            if not abs_p.is_file():
                missing_images.append(rel_p)
                continue
            try:
                with Image.open(abs_p) as im:
                    im.verify()
                with Image.open(abs_p) as im2:
                    w, h = im2.size
                    mode = im2.mode
                checked_assets[rel_p] = {"width": w, "height": h, "mode": mode, "bytes": abs_p.stat().st_size}
            except Exception as exc:
                bad_images.append(f"{rel_p}:{exc}")

        # Also audit referenced real OSS `.obj` mesh files
        mesh_rel = row["verifier"].get("mesh_obj")
        if mesh_rel:
            if not mesh_rel.startswith(expected_prefix):
                cross_split_assets.append(f"{rid}:{mesh_rel}")
            if not lib.resolve_repo_path(mesh_rel).is_file():
                missing_meshes.append(mesh_rel)

    assets_root = lib.split_out_dir(split) / "assets"
    all_asset_files = [p for p in assets_root.rglob("*") if p.is_file()] if assets_root.is_dir() else []
    png_files = [p for p in all_asset_files if p.suffix.lower() == ".png"]
    obj_files = [p for p in all_asset_files if p.suffix.lower() == ".obj"]
    total_asset_bytes = sum(p.stat().st_size for p in all_asset_files)
    png_bytes = sum(p.stat().st_size for p in png_files)
    obj_bytes = sum(p.stat().st_size for p in obj_files)
    referenced_bytes = sum(v["bytes"] for v in checked_assets.values())

    repos_set = set(repo_counts.keys())
    overlap_repos = sorted(repos_set & other_split_repos)
    multimodal_rows = sum(1 for r in rows if r.get("image_paths"))

    per_track_summary = {
        t: {
            "count": track_counts[t],
            "self_check_passed": track_pass[t],
            "pass_rate": round(track_pass[t] / max(track_counts[t], 1), 6),
        }
        for t in sorted(track_counts.keys())
    }

    neg_ok = True if negative_tests is None else bool(negative_tests.get("all_negative_tests_rejected"))
    ren_ok = True if renderer_dry_run is None else bool(renderer_dry_run.get("all_ok"))

    all_ok = (
        len(dup_ids) == 0
        and len(overlap_repos) == 0
        and len(missing_images) == 0
        and len(bad_images) == 0
        and len(missing_meshes) == 0
        and len(cross_split_assets) == 0
        and len(failed_self_checks) == 0
        and neg_ok
        and ren_ok
    )

    out: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "audit_passed": all_ok,
        "total_rows": len(rows),
        "multimodal_rows": multimodal_rows,
        "text_only_rows": len(rows) - multimodal_rows,
        "self_check_passed_rows": sum(track_pass.values()),
        "self_check_pass_rate": round(sum(track_pass.values()) / max(len(rows), 1), 6),
        "unique_oss_repos": len(repos_set),
        "oss_repos": sorted(repos_set),
        "repo_overlap_with_other_split": overlap_repos,
        "per_track": per_track_summary,
        "per_family": dict(sorted(family_counts.items())),
        "per_repo": dict(sorted(repo_counts.items())),
        "per_license": dict(sorted(license_counts.items())),
        "per_verifier_kind": dict(sorted(verifier_counts.items())),
        "assets": {
            "referenced_unique_images": len(checked_assets),
            "referenced_image_bytes": referenced_bytes,
            "referenced_image_mb": round(referenced_bytes / (1024 * 1024), 3),
            "png_files_on_disk": len(png_files),
            "png_mb_on_disk": round(png_bytes / (1024 * 1024), 3),
            "mesh_obj_files_on_disk": len(obj_files),
            "mesh_obj_mb_on_disk": round(obj_bytes / (1024 * 1024), 3),
            "total_asset_files_on_disk": len(all_asset_files),
            "total_asset_bytes_on_disk": total_asset_bytes,
            "total_asset_mb_on_disk": round(total_asset_bytes / (1024 * 1024), 3),
        },
        "errors": {
            "duplicate_ids": dup_ids,
            "missing_images": missing_images,
            "bad_images": bad_images,
            "missing_meshes": missing_meshes,
            "cross_split_assets": cross_split_assets,
            "failed_self_checks": failed_self_checks,
        },
    }
    if negative_tests is not None:
        out["negative_verification"] = negative_tests
    if renderer_dry_run is not None:
        out["renderer_dry_run"] = renderer_dry_run["splits"][split]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & audit Wave 24 3D Modeling + 3DModelBench v1.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rebuild", action="store_true", help="Re-run all 6 tracks from scratch.")
    parser.add_argument("--skip-renderer-check", action="store_true")
    args = parser.parse_args()

    # Prevent PyTorch intra-op thread contention across worker threads
    torch.set_num_threads(2)
    t_start = time.perf_counter()

    # Harvest normalized real OSS `.obj` meshes + write `meshes_manifest.json` for both splits
    print("[build] Harvesting & normalizing real OSS 3D meshes (.obj/.off/.stl/.gltf)...")
    train_manifest = mesh_ops.harvest_real_oss_meshes("train")
    eval_manifest = mesh_ops.harvest_real_oss_meshes("eval")
    print(f"[build] Harvested real OSS meshes: train={len(train_manifest)}, eval={len(eval_manifest)}")

    builders = [
        (PART_FILES[0], "Track 1: image-to-3d-cad", lambda: cad_sdf.build_track1_image_to_3d_cad(max_workers=args.workers)),
        (PART_FILES[1], "Track 2: 3d-model-edit", lambda: edits.build_track2_3d_model_edit(max_workers=args.workers)),
        (PART_FILES[2], "Track 3: image-to-3d-sdf", lambda: cad_sdf.build_track3_image_to_3d_sdf(max_workers=args.workers)),
        (PART_FILES[3], "Track 4: 3d-mesh-script-ops", lambda: mesh_ops.build_track4_mesh_script_ops(train_manifest, eval_manifest, max_workers=args.workers)),
        (PART_FILES[4], "Track 5: 3d-pose-from-image", lambda: mesh_ops.build_track5_pose_from_image(train_manifest, eval_manifest, max_workers=args.workers)),
        (PART_FILES[5], "Track 6: svg-to-3d-extrude", lambda: cad_sdf.build_track6_svg_to_3d_extrude(max_workers=args.workers)),
    ]

    for fname, label, fn in builders:
        tr_p = lib.TRAIN_OUT_DIR / fname
        ev_p = lib.EVAL_OUT_DIR / fname
        if args.rebuild or not tr_p.is_file() or not ev_p.is_file():
            t0 = time.perf_counter()
            print(f"[build] Running {label}...")
            tr, ev = fn()
            lib.save_jsonl(tr_p, tr)
            lib.save_jsonl(ev_p, ev)
            dt = time.perf_counter() - t0
            tr_ok = sum(1 for r in tr if r["verifier"].get("self_check_passed"))
            ev_ok = sum(1 for r in ev if r["verifier"].get("self_check_passed"))
            print(f"[build]   -> {label}: train={len(tr)} (pass={tr_ok}/{len(tr)}), eval={len(ev)} (pass={ev_ok}/{len(ev)}) in {dt:.1f}s")

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    for fname in PART_FILES:
        train_rows.extend(lib.load_jsonl(lib.TRAIN_OUT_DIR / fname))
        eval_rows.extend(lib.load_jsonl(lib.EVAL_OUT_DIR / fname))

    pr_t = _prune_unreferenced_pngs("train", train_rows)
    pr_e = _prune_unreferenced_pngs("eval", eval_rows)
    print(f"[build] Pruned unreferenced PNGs: train={pr_t}, eval={pr_e}")

    train_out = lib.TRAIN_OUT_DIR / "train.jsonl"
    eval_out = lib.EVAL_OUT_DIR / "benchmark.jsonl"
    lib.save_jsonl(train_out, train_rows)
    lib.save_jsonl(eval_out, eval_rows)

    print("[build] Running negative verification across all 6 verifier kinds...")
    neg_res = _run_negative_tests(eval_rows)
    print(f"[build] Negative verification all_rejected={neg_res['all_negative_tests_rejected']}")

    ren_res = None
    if not args.skip_renderer_check:
        print("[build] Running TmlV0Renderer tokenization dry-run (local, zero API calls)...")
        ren_res = _run_tml_renderer_dry_run(train_rows, eval_rows)
        print(
            f"[build] Renderer dry-run all_ok={ren_res['all_ok']} | "
            f"train={ren_res['splits']['train']['ok']}/{ren_res['splits']['train']['total']} (max_tok={ren_res['splits']['train']['max_tokens']}) | "
            f"eval={ren_res['splits']['eval']['ok']}/{ren_res['splits']['eval']['total']} (max_tok={ren_res['splits']['eval']['max_tokens']})"
        )

    train_repos = {r["oss_repo"] for r in train_rows}
    eval_repos = {r["oss_repo"] for r in eval_rows}

    train_audit = _audit_split("train", train_rows, other_split_repos=eval_repos, negative_tests=neg_res, renderer_dry_run=ren_res)
    eval_audit = _audit_split("eval", eval_rows, other_split_repos=train_repos, negative_tests=neg_res, renderer_dry_run=ren_res)

    (lib.TRAIN_OUT_DIR / "audit.json").write_text(json.dumps(train_audit, indent=2) + "\n", encoding="utf-8")
    (lib.EVAL_OUT_DIR / "audit.json").write_text(json.dumps(eval_audit, indent=2) + "\n", encoding="utf-8")

    elapsed = time.perf_counter() - t_start
    print(f"\n================ WAVE 24 AUDIT SUMMARY ({elapsed:.1f}s) ================")
    for label, out_p, aud in (("TRAIN", train_out, train_audit), ("EVAL ", eval_out, eval_audit)):
        print(
            f"{label} ({out_p.relative_to(lib.REPO_ROOT)}): rows={aud['total_rows']} "
            f"(multimodal={aud['multimodal_rows']}) "
            f"self_check={aud['self_check_passed_rows']}/{aud['total_rows']} "
            f"repos={aud['unique_oss_repos']} overlap={len(aud['repo_overlap_with_other_split'])} "
            f"pngs={aud['assets']['referenced_unique_images']} ({aud['assets']['png_mb_on_disk']} MB) "
            f"objs={aud['assets']['mesh_obj_files_on_disk']} ({aud['assets']['mesh_obj_mb_on_disk']} MB) "
            f"PASSED={aud['audit_passed']}"
        )
        for t, info in aud["per_track"].items():
            print(f"  [{label.strip().lower():5s}] {t:26s} {info['count']:4d}  (pass={info['self_check_passed']}/{info['count']})")

    if not (train_audit["audit_passed"] and eval_audit["audit_passed"]):
        print("\n[ERROR] Wave 24 audit FAILED! Inspect audit.json files.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
