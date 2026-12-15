#!/usr/bin/env python3
"""Build & Exhaustively Verify Wave 17 (`4-Stage Promptable Software Stack`) + Held-Out `PromptableSoftwareBench`.

Outputs:
  1. `runs/stage12-wave17-promptable-software/` (36 unique pinned-SHA real-OSS train packages):
       - `warmup_codebase_to_pseudo_train.jsonl`      (36 vloop tasks: real OSS codebase -> lm.pseudo/free, View 17A)
       - `opsd_desc_to_pseudo_train.jsonl`            (36 likelihood_rl OPSD rows: description -> lm.pseudo/free with `<hidden_source>`, View 17B)
       - `pseudo_codebase_exec_single_train.jsonl`    (24 single tasks: full-codebase lm.pseudo/free execution, View 17C-single)
       - `pseudo_codebase_exec_bridge_train.jsonl`    (12 bridge tasks: stateful FS/SQLite/HTTP + context.handover, View 17C-bridge)
       - `e2e_desc_to_pseudo_exec_train.jsonl`        (36 vloop E2E RL tasks: description -> lm.pseudo/free -> Futamura neural exec, View 17D)
       - `manifest.json` & `audit_report.json`
  2. `runs/promptable-software-bench/` (12 strictly disjoint held-out pinned-SHA real-OSS packages):
       - `promptable_software_bench.jsonl`            (12 packages x 3 linked views = 36 tasks: 12 17A + 12 17C [8 single + 4 bridge] + 12 17D)
       - `manifest.json` & `audit_report.json`

Hard host guardrails:
  - Strictly sequential (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`)
  - Blobless sparse `--depth 1` clones in `/tmp/lm-wave17-work`, deleted immediately after each repo
  - Peak RSS < 1.0 GB, Peak temp disk < 150 MiB
  - 5-axis global zero-leakage audit across ALL prior pools + 0 train/held-out overlap
  - 100% build-time AND fresh disk-reload GOLD PASS & NEG REJECT across all 48 packages / all 4 views!
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["CARGO_BUILD_JOBS"] = "1"
os.environ["MAKEFLAGS"] = "-j1"
os.environ["GOMAXPROCS"] = "1"
os.environ["MALLOC_ARENA_MAX"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["GIT_TERMINAL_PROMPT"] = "0"
os.environ["GIT_ASKPASS"] = "true"

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stage17_wave17_common import (  # noqa: E402
    BENCH_OUT_DIR,
    LINEAGE,
    MAX_RSS_MIB,
    MAX_TEMP_DISK_MIB,
    TRAIN_OUT_DIR,
    WORK_ROOT,
    audit_global_zero_leakage,
    audit_teacher_ll_row,
    build_and_verify_all_four_views,
    build_used_repo_set,
    dir_size_mib,
    get_peak_rss_mib,
    get_peak_temp_disk_mib,
    load_wave17_leakage_index,
    mark_repo_used,
    normalize_repo_url,
    sparse_clone_wave17_repo,
    track_peak_rss,
    verify_17a_row,
    verify_17b_row,
    verify_17c_bridge_row,
    verify_17c_single_row,
    verify_17d_row,
    write_jsonl,
)
from stage17_wave17_specs_py_js_go import GROUP_A_PACKAGES  # noqa: E402
from stage17_wave17_specs_rs_c_rb import GROUP_B_PACKAGES  # noqa: E402


ALL_PACKAGES: list[dict[str, Any]] = [*GROUP_A_PACKAGES, *GROUP_B_PACKAGES]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _audit_view_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows:
        nr = dict(r)
        if "oss_repo" not in nr and isinstance(nr.get("metadata"), dict):
            nr["oss_repo"] = nr["metadata"].get("oss_repo", "")
        msgs = nr.get("messages")
        if isinstance(msgs, list) and len(msgs) >= 3 and isinstance(msgs[1], dict) and msgs[1].get("role") == "tool_declare":
            nr["messages"] = [msgs[0], msgs[2]]
        out.append(nr)
    return out


def _gold_lookup_by_pkg() -> dict[str, dict[str, str]]:
    from stage8a_wave6_common import slug_id

    out: dict[str, dict[str, str]] = {}
    for spec in ALL_PACKAGES:
        pk = slug_id(spec["slug"]).replace("_", "-")
        out[pk] = {
            "spec_pseudo": spec["spec_pseudo"].strip() + "\n",
            "roundtrip_py": spec["roundtrip_py"],
        }
    return out


def verify_disk_reload(
    train_dir: Path,
    bench_dir: Path,
    global_index: dict[str, dict[str, set[str]]],
) -> dict[str, Any]:
    """Fresh disk-reload verification of all Wave 17 train + PromptableSoftwareBench artifacts."""
    rows_17a = _read_jsonl(train_dir / "warmup_codebase_to_pseudo_train.jsonl")
    rows_17b = _read_jsonl(train_dir / "opsd_desc_to_pseudo_train.jsonl")
    rows_17c_s = _read_jsonl(train_dir / "pseudo_codebase_exec_single_train.jsonl")
    rows_17c_b = _read_jsonl(train_dir / "pseudo_codebase_exec_bridge_train.jsonl")
    rows_17d = _read_jsonl(train_dir / "e2e_desc_to_pseudo_exec_train.jsonl")
    bench_rows = _read_jsonl(bench_dir / "promptable_software_bench.jsonl")

    assert len(rows_17a) == 36, f"Expected 36 17A train rows, got {len(rows_17a)}"
    assert len(rows_17b) == 36, f"Expected 36 17B OPSD train rows, got {len(rows_17b)}"
    assert len(rows_17c_s) == 24, f"Expected 24 17C single train rows, got {len(rows_17c_s)}"
    assert len(rows_17c_b) == 12, f"Expected 12 17C bridge train rows, got {len(rows_17c_b)}"
    assert len(rows_17d) == 36, f"Expected 36 17D E2E train rows, got {len(rows_17d)}"
    assert len(bench_rows) == 36, f"Expected 36 held-out bench rows (12 pkgs x 3 views), got {len(bench_rows)}"

    gold_map = _gold_lookup_by_pkg()
    all_train = [*rows_17a, *rows_17b, *rows_17c_s, *rows_17c_b, *rows_17d]

    # 1. Verify 0 package/repo/SHA/ID overlap between Train and Held-Out PromptableSoftwareBench
    train_pkgs = {r["package_id"] for r in all_train}
    bench_pkgs = {r["package_id"] for r in bench_rows}
    train_repos = {normalize_repo_url(r["repo_url"]) for r in all_train}
    bench_repos = {normalize_repo_url(r["repo_url"]) for r in bench_rows}
    train_shas = {r["commit_sha"] for r in all_train}
    bench_shas = {r["commit_sha"] for r in bench_rows}
    train_ids = {r["id"] for r in all_train}
    bench_ids = {r["id"] for r in bench_rows}

    assert len(train_pkgs) == 36, f"Expected 36 unique train packages, got {len(train_pkgs)}"
    assert len(bench_pkgs) == 12, f"Expected 12 unique held-out packages, got {len(bench_pkgs)}"
    assert len(train_repos) == 36 and len(bench_repos) == 12
    assert len(train_pkgs & bench_pkgs) == 0, f"Train/bench package overlap: {train_pkgs & bench_pkgs}"
    assert len(train_repos & bench_repos) == 0, f"Train/bench repo overlap: {train_repos & bench_repos}"
    assert len(train_shas & bench_shas) == 0, f"Train/bench SHA overlap: {train_shas & bench_shas}"
    assert len(train_ids & bench_ids) == 0, f"Train/bench ID overlap: {train_ids & bench_ids}"
    assert len(train_ids) == len(all_train), "Duplicate task IDs in train!"
    assert len(bench_ids) == len(bench_rows), "Duplicate task IDs in bench!"

    # 2. 5-axis global zero-leakage audit across ALL prior pools + train vs held-out bench
    non_opsd_train = [*rows_17a, *rows_17c_s, *rows_17c_b, *rows_17d]
    global_leak = audit_global_zero_leakage(
        _audit_view_rows(non_opsd_train),
        _audit_view_rows(bench_rows),
        _audit_view_rows(rows_17b),
        global_index=global_index,
    )
    if not global_leak.get("passed"):
        raise RuntimeError(f"Global 5-axis zero-leakage audit FAILED: {global_leak}")

    # 3. Fresh disk-reload GOLD PASS & NEG REJECT on every single row across all views
    gold_pass_counts: Counter[str] = Counter()
    neg_reject_counts: Counter[str] = Counter()
    max_opsd_top_line = 0
    max_opsd_chars = 0

    for r in rows_17a:
        g = gold_map[r["package_id"]]
        src_files = {k: v for k, v in r["verifier"]["workspace_files"].items() if k != "LICENSE"}
        verify_17a_row(r, g["spec_pseudo"], g["roundtrip_py"], src_files)
        gold_pass_counts["17A_train"] += 1
        neg_reject_counts["17A_train"] += 1

    for r in rows_17b:
        st = audit_teacher_ll_row(r, max_chars=6500, max_top_line=2)
        max_opsd_top_line = max(max_opsd_top_line, st["max_top_line"])
        max_opsd_chars = max(max_opsd_chars, st["assistant_chars"])
        verify_17b_row(r, r["hidden_source_files"])
        gold_pass_counts["17B_train"] += 1
        neg_reject_counts["17B_train"] += 1

    for r in rows_17c_s:
        verify_17c_single_row(r, {"results": [{"__corrupt__": True}]})
        gold_pass_counts["17C_single_train"] += 1
        neg_reject_counts["17C_single_train"] += 1

    for r in rows_17c_b:
        verify_17c_bridge_row(r)
        gold_pass_counts["17C_bridge_train"] += 1
        neg_reject_counts["17C_bridge_train"] += 1

    for r in rows_17d:
        g = gold_map[r["package_id"]]
        verify_17d_row(r, g["spec_pseudo"], r["hidden_source_files"])
        gold_pass_counts["17D_train"] += 1
        neg_reject_counts["17D_train"] += 1

    for r in bench_rows:
        g = gold_map[r["package_id"]]
        v = r["view"]
        if v == "17A":
            src_files = {k: v2 for k, v2 in r["verifier"]["workspace_files"].items() if k != "LICENSE"}
            verify_17a_row(r, g["spec_pseudo"], g["roundtrip_py"], src_files)
            gold_pass_counts["bench_17A"] += 1
            neg_reject_counts["bench_17A"] += 1
        elif v == "17C_single":
            verify_17c_single_row(r, {"results": [{"__corrupt__": True}]})
            gold_pass_counts["bench_17C_single"] += 1
            neg_reject_counts["bench_17C_single"] += 1
        elif v == "17C_bridge":
            verify_17c_bridge_row(r)
            gold_pass_counts["bench_17C_bridge"] += 1
            neg_reject_counts["bench_17C_bridge"] += 1
        elif v == "17D":
            verify_17d_row(r, g["spec_pseudo"], r["hidden_source_files"])
            gold_pass_counts["bench_17D"] += 1
            neg_reject_counts["bench_17D"] += 1
        else:
            raise RuntimeError(f"Unknown bench view: {v}")

    track_peak_rss()
    return {
        "passed": True,
        "global_5axis_zero_leakage": global_leak,
        "train_bench_overlap": {
            "package_overlap": 0,
            "repo_overlap": 0,
            "commit_sha_overlap": 0,
            "task_id_overlap": 0,
        },
        "gold_pass_counts": dict(sorted(gold_pass_counts.items())),
        "neg_reject_counts": dict(sorted(neg_reject_counts.items())),
        "opsd_hygiene": {
            "max_top_line": max_opsd_top_line,
            "max_assistant_chars": max_opsd_chars,
            "limit_top_line": 2,
            "limit_chars": 6500,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & verify Wave 17 Promptable Software Stack + PromptableSoftwareBench.")
    ap.add_argument("--only-idx", type=int, default=None, help="Optional single package index (1..48) smoke test.")
    ap.add_argument("--rebuild-leak-cache", action="store_true", help="Force full rescan of leakage index.")
    ap.add_argument("--finalize-from-disk", action="store_true", help="Reload already-built JSONLs, run full disk-reload GOLD/NEG + 5-axis leak verification, and write manifest/audit reports.")
    args = ap.parse_args()

    t0 = time.monotonic()
    print(f"[wave17] Loading exhaustive global leakage index across runs/** and benchmarks/** ...", flush=True)
    global_index = load_wave17_leakage_index(rebuild=args.rebuild_leak_cache)
    used_repos = build_used_repo_set(global_index)
    print(
        f"[wave17] Loaded {len(global_index)} prior pools ({len(used_repos)} repo keys) in {time.monotonic() - t0:.1f}s "
        f"| RSS={get_peak_rss_mib():.1f} MiB",
        flush=True,
    )

    if args.finalize_from_disk:
        rows_17a_train = _read_jsonl(TRAIN_OUT_DIR / "warmup_codebase_to_pseudo_train.jsonl")
        rows_17b_train = _read_jsonl(TRAIN_OUT_DIR / "opsd_desc_to_pseudo_train.jsonl")
        rows_17c_single_train = _read_jsonl(TRAIN_OUT_DIR / "pseudo_codebase_exec_single_train.jsonl")
        rows_17c_bridge_train = _read_jsonl(TRAIN_OUT_DIR / "pseudo_codebase_exec_bridge_train.jsonl")
        rows_17d_train = _read_jsonl(TRAIN_OUT_DIR / "e2e_desc_to_pseudo_exec_train.jsonl")
        bench_rows = _read_jsonl(BENCH_OUT_DIR / "promptable_software_bench.jsonl")
        pkg_stats = []
        seen_p: set[str] = set()
        for r in [*rows_17a_train, *[b for b in bench_rows if b["view"] == "17A"]]:
            pid = r["package_id"]
            if pid in seen_p:
                continue
            seen_p.add(pid)
            m = r.get("metadata") or {}
            pkg_stats.append({
                "package_id": pid,
                "slug": m.get("oss_repo") or r.get("oss_repo"),
                "split": r["split"],
                "language": r["source_language"],
                "domain": r["domain"],
                "repo_url": r["repo_url"],
                "commit_sha": r["commit_sha"],
                "license": r["license"],
                "file_paths": r["file_paths"],
                "compression_ratio": m.get("compression_ratio"),
                "temp_clone_mib": m.get("temp_clone_mib", 0.0),
            })
    else:
        specs = [s for s in ALL_PACKAGES if args.only_idx is None or s["idx"] == args.only_idx]
        if args.only_idx is None:
            assert len(specs) == 48, f"Expected 48 packages, got {len(specs)}"

        rows_17a_train = []
        rows_17b_train = []
        rows_17c_single_train = []
        rows_17c_bridge_train = []
        rows_17d_train = []
        bench_rows = []
        pkg_stats = []

        for spec in specs:
            idx = spec["idx"]
            slug = spec["slug"]
            split = spec["split"]
            lang = spec["source_language"]
            emode = spec["exec_mode"]
            print(f"[wave17] ({idx:02d}/48) [{split:5s}] [{lang:6s}] [{emode:6s}] {slug} ...", flush=True)

            with sparse_clone_wave17_repo(
                slug,
                spec["expected_lic"],
                source_paths=spec["source_paths"],
                extra_checkout_paths=spec.get("extra_checkout_paths", ()),
                used_repos=used_repos,
            ) as (src_files, lic_text, readme_overview, prov, rdir):
                pub_in = list(spec["public_payloads"])
                priv_in = list(spec["private_payloads"])
                all_in = [*pub_in, *priv_in]
                native_outs = spec["native_probe"](rdir, all_in)
                if len(native_outs) != len(all_in):
                    raise RuntimeError(f"{slug}: native_probe returned {len(native_outs)} outputs, expected {len(all_in)}")
                pub_out = native_outs[: len(pub_in)]
                priv_out = native_outs[len(pub_in) :]
                bridge_spec = spec["build_bridge_spec"](native_outs) if emode == "bridge" else None

                built = build_and_verify_all_four_views(
                    pkg_idx=idx,
                    split=split,
                    slug=slug,
                    pkg_name=spec["pkg_name"],
                    domain=spec["domain"],
                    source_language=lang,
                    exec_mode=emode,
                    src_files=src_files,
                    lic_text=lic_text,
                    readme_overview=readme_overview,
                    prov=prov,
                    behavioral_spec=spec["behavioral_spec"],
                    spec_pseudo=spec["spec_pseudo"],
                    roundtrip_py=spec["roundtrip_py"],
                    required_contract_terms=spec["required_contract_terms"],
                    public_payloads=pub_in,
                    private_payloads=priv_in,
                    public_outputs=pub_out,
                    private_outputs=priv_out,
                    bridge_spec=bridge_spec,
                    max_compression_ratio=float(spec.get("max_compression_ratio", 0.80)),
                )

            mark_repo_used(slug, used_repos)
            pkg_stats.append(built["stats"])
            if split == "train":
                rows_17a_train.append(built["row_17a"])
                assert built["row_17b"] is not None
                rows_17b_train.append(built["row_17b"])
                if emode == "single":
                    rows_17c_single_train.append(built["row_17c"])
                else:
                    rows_17c_bridge_train.append(built["row_17c"])
                rows_17d_train.append(built["row_17d"])
            else:
                bench_rows.extend([built["row_17a"], built["row_17c"], built["row_17d"]])

            gc.collect()
            rss = track_peak_rss()
            if rss >= MAX_RSS_MIB:
                raise RuntimeError(f"Host RAM guardrail breached: {rss:.1f} MiB >= {MAX_RSS_MIB} MiB")

        if args.only_idx is not None:
            print(f"[wave17] Smoke test passed for idx={args.only_idx}! Peak RSS={get_peak_rss_mib()} MiB", flush=True)
            return 0

        # Clean temp work dir completely
        shutil.rmtree(WORK_ROOT, ignore_errors=True)
        shutil.rmtree(Path("/tmp/lm-wave17-gocache"), ignore_errors=True)
        shutil.rmtree(Path("/tmp/lm-wave17-gopath"), ignore_errors=True)

        # Write all output JSONLs
        TRAIN_OUT_DIR.mkdir(parents=True, exist_ok=True)
        BENCH_OUT_DIR.mkdir(parents=True, exist_ok=True)
        write_jsonl(TRAIN_OUT_DIR / "warmup_codebase_to_pseudo_train.jsonl", rows_17a_train)
        write_jsonl(TRAIN_OUT_DIR / "opsd_desc_to_pseudo_train.jsonl", rows_17b_train)
        write_jsonl(TRAIN_OUT_DIR / "pseudo_codebase_exec_single_train.jsonl", rows_17c_single_train)
        write_jsonl(TRAIN_OUT_DIR / "pseudo_codebase_exec_bridge_train.jsonl", rows_17c_bridge_train)
        write_jsonl(TRAIN_OUT_DIR / "e2e_desc_to_pseudo_exec_train.jsonl", rows_17d_train)
        write_jsonl(BENCH_OUT_DIR / "promptable_software_bench.jsonl", bench_rows)

    print("[wave17] Running fresh disk-reload GOLD/NEG + 5-axis zero-leakage verification ...", flush=True)
    reload_audit = verify_disk_reload(TRAIN_OUT_DIR, BENCH_OUT_DIR, global_index)

    elapsed = round(time.monotonic() - t0, 1)
    peak_rss = get_peak_rss_mib()
    peak_tmp = get_peak_temp_disk_mib()
    if peak_rss >= MAX_RSS_MIB or peak_tmp >= MAX_TEMP_DISK_MIB:
        raise RuntimeError(f"Resource guardrail exceeded: peak_rss={peak_rss} MiB, peak_tmp={peak_tmp} MiB")

    train_stats = [s for s in pkg_stats if s["split"] == "train"]
    bench_stats = [s for s in pkg_stats if s["split"] != "train"]

    train_manifest = {
        "lineage": LINEAGE,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "packages_total": len(train_stats),
        "languages": dict(sorted(Counter(s["language"] for s in train_stats).items())),
        "files": {
            "warmup_codebase_to_pseudo_train.jsonl": len(rows_17a_train),
            "opsd_desc_to_pseudo_train.jsonl": len(rows_17b_train),
            "pseudo_codebase_exec_single_train.jsonl": len(rows_17c_single_train),
            "pseudo_codebase_exec_bridge_train.jsonl": len(rows_17c_bridge_train),
            "e2e_desc_to_pseudo_exec_train.jsonl": len(rows_17d_train),
        },
        "output_disk_mib": round(dir_size_mib(TRAIN_OUT_DIR), 2),
        "peak_rss_mib": peak_rss,
        "peak_temp_disk_mib": peak_tmp,
        "elapsed_seconds": elapsed,
        "packages": train_stats,
    }
    bench_manifest = {
        "benchmark": "PromptableSoftwareBench",
        "lineage": LINEAGE,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "packages_total": len(bench_stats),
        "tasks_total": len(bench_rows),
        "views": dict(sorted(Counter(r["view"] for r in bench_rows).items())),
        "languages": dict(sorted(Counter(s["language"] for s in bench_stats).items())),
        "files": {"promptable_software_bench.jsonl": len(bench_rows)},
        "output_disk_mib": round(dir_size_mib(BENCH_OUT_DIR), 2),
        "peak_rss_mib": peak_rss,
        "peak_temp_disk_mib": peak_tmp,
        "elapsed_seconds": elapsed,
        "packages": bench_stats,
    }
    audit_payload = {
        "lineage": LINEAGE,
        "passed": True,
        "prior_pools_scanned": len(global_index),
        "train_packages": len(train_stats),
        "held_out_bench_packages": len(bench_stats),
        "peak_rss_mib": peak_rss,
        "peak_temp_disk_mib": peak_tmp,
        "elapsed_seconds": elapsed,
        **reload_audit,
    }

    (TRAIN_OUT_DIR / "manifest.json").write_text(json.dumps(train_manifest, indent=2) + "\n", encoding="utf-8")
    (TRAIN_OUT_DIR / "audit_report.json").write_text(json.dumps(audit_payload, indent=2) + "\n", encoding="utf-8")
    (BENCH_OUT_DIR / "manifest.json").write_text(json.dumps(bench_manifest, indent=2) + "\n", encoding="utf-8")
    (BENCH_OUT_DIR / "audit_report.json").write_text(json.dumps(audit_payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"[wave17] COMPLETE in {elapsed}s! 48/48 real-OSS packages verified (36 train / 12 held-out bench) "
        f"| Peak RSS={peak_rss} MiB | Peak temp={peak_tmp} MiB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
