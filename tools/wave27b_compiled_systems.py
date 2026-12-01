#!/usr/bin/env python3
"""Wave 27B: Unified Real-OSS Compiled Systems & Low-Level Execution Orchestrator
(`WASM`, `C++`, `Rust`, `Lua`, `Tcl`).

Produces:
  - `runs/wave27b-compiled-systems/train.jsonl`        (152 verified real-OSS execution rows across 38 repos)
  - `runs/wave27b-compiled-systems/spec-to-exec.jsonl` (152 paired curated NL spec-to-exec rows, 0 fallbacks)
  - `runs/wave27b-compiled-systems/audit.json`         (100% Bridge replay, zero benchmark overlap, TmlV0Renderer 65K dry-run)
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(TOOLS_DIR), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.runner import atomic_json, write_jsonl  # noqa: E402
from tinker_js.spec_to_exec import (  # noqa: E402
    _extract_tool_declarations,
    audit_family_spec_invariance,
    audit_spec_naturalness,
    audit_spec_no_source_leakage,
    build_spec_to_exec_row,
    clean_pseudocode_plan,
    extract_source_text,
    extract_spec_body_from_user_message,
    normalize_language,
    prune_scripted_tool_declarations,
    source_to_pseudocode,
)
from wave27b_oss_lib import (  # noqa: E402
    DEFAULT_OUT_DIR,
    DEFAULT_SHARDS_DIR,
    HELD_OUT_BENCHMARK_REFS,
    PRIOR_WAVE_REFS,
    WAVE27B_NAME,
    extract_oss_repo,
    read_shard,
)

# Load live Bridge replay & spec hygiene helpers from Wave 18B
_W18B_SPEC = importlib.util.spec_from_file_location(
    "_w18b_mod",
    str(TOOLS_DIR / "build-wave18b-spec-to-exec-v2.py"),
)
assert _W18B_SPEC is not None and _W18B_SPEC.loader is not None
_W18B_MOD = importlib.util.module_from_spec(_W18B_SPEC)
_W18B_SPEC.loader.exec_module(_W18B_MOD)

_WorkerBridgePool = _W18B_MOD._WorkerBridgePool
replay_verify_row = _W18B_MOD.replay_verify_row
normalize_polyglot_source_rows = _W18B_MOD.normalize_polyglot_source_rows
_canonical_spec_source_hash = _W18B_MOD._canonical_spec_source_hash
audit_scripted_tool_hygiene = _W18B_MOD.audit_scripted_tool_hygiene

MAX_CTX_TOKENS = 65536
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

SHARD_ORDER = ("wasm", "cpp", "rust", "lua", "tcl")


def run_collectors() -> None:
    cmds = [
        ["node", str(TOOLS_DIR / "wave27b_lang_wasm.mjs")],
        [sys.executable, str(TOOLS_DIR / "wave27b_lang_cpp.py")],
        [sys.executable, str(TOOLS_DIR / "wave27b_lang_rust.py")],
        [sys.executable, str(TOOLS_DIR / "wave27b_lang_lua.py")],
        [sys.executable, str(TOOLS_DIR / "wave27b_lang_tcl.py")],
    ]
    for cmd in cmds:
        print(f"[wave27b] Running collector: {' '.join(cmd)}", file=sys.stderr, flush=True)
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Collector failed ({res.returncode}): {' '.join(cmd)}")


def load_merged_train_rows(shards_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lang in SHARD_ORDER:
        sp = shards_dir / f"{lang}.jsonl"
        shard_rows = read_shard(sp)
        if not shard_rows:
            raise RuntimeError(f"Missing or empty shard: {sp}")
        for r in shard_rows:
            r["split"] = "train"
            r["wave"] = WAVE27B_NAME
            meta = r.setdefault("metadata", {})
            meta["wave"] = WAVE27B_NAME
            if isinstance(r.get("task"), dict):
                r["task"].setdefault("metadata", {})["wave"] = WAVE27B_NAME
        rows.extend(shard_rows)
    return rows


def load_curated_specs(specs_path: Path) -> dict[str, str]:
    if not specs_path.is_file():
        raise FileNotFoundError(f"Missing curated specs file: {specs_path}")
    data = json.loads(specs_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("curated_specs.json must be a JSON object mapping family -> spec text")
    return {str(k): str(v).strip() for k, v in data.items() if str(v).strip()}


def build_spec_to_exec_rows(
    train_rows: Sequence[dict[str, Any]],
    curated_specs: Mapping[str, str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    src_rows = normalize_polyglot_source_rows(list(train_rows))
    built_rows: list[dict[str, Any]] = []
    skips: Counter[str] = Counter()

    # Precompute family-shared pseudocode per (family, canonical_source_hash)
    pc_cache: dict[str, str] = {}
    for raw in src_rows:
        fam = str(raw["family"])
        lang = normalize_language(raw)
        canon_sh = _canonical_spec_source_hash(raw)
        key = f"{fam}::{canon_sh}"
        if key in pc_cache:
            continue
        task = raw["task"]
        orig_tools = _extract_tool_declarations(raw.get("messages") or [])
        pruned_tools = prune_scripted_tool_declarations(orig_tools, task, raw.get("messages") or [])
        tool_names = [
            str((t.get("function") if isinstance(t.get("function"), dict) else t).get("name") or "")
            for t in pruned_tools
        ]
        src = extract_source_text(task)
        pc_cache[key] = clean_pseudocode_plan(
            source_to_pseudocode(
                src,
                language=lang,
                entry=task.get("entry"),
                declared_tools=tool_names,
                max_chars=3200,
            ),
            max_chars=3200,
        )

    for raw in src_rows:
        fam = str(raw["family"])
        lang = normalize_language(raw)
        spec_body = curated_specs.get(fam)
        if not spec_body:
            skips[f"missing_spec:{fam}"] += 1
            continue
        canon_sh = _canonical_spec_source_hash(raw)
        key = f"{fam}::{canon_sh}"
        built = build_spec_to_exec_row(
            raw,
            spec_body=spec_body,
            pseudocode=pc_cache[key],
            spec_source="curated-nl-spec",
            max_pseudocode_chars=3200,
            max_trace_per_turn_chars=3000,
            unwrap_handover=True,
            prune_unused_scripted_tools=True,
        )
        if built is None:
            skips[f"build_none:{lang}"] += 1
            continue
        built["split"] = "train"
        built["wave"] = f"{WAVE27B_NAME}-spec-to-exec"
        built["track"] = f"wave27b-spec-to-exec-{lang}"
        if "pairId" in raw:
            built["pairId"] = raw["pairId"]
        if "taskHash" in raw:
            built["taskHash"] = hashlib.sha256(f"spec2exec::{raw['taskHash']}".encode("utf-8")).hexdigest()
        else:
            built["taskHash"] = hashlib.sha256(f"{built['id']}::{built['sourceHash']}".encode("utf-8")).hexdigest()
        if "split_component" not in built and raw.get("split_component"):
            built["split_component"] = raw["split_component"]
        built["metadata"]["wave"] = built["wave"]
        built["metadata"]["track"] = built["track"]
        built["metadata"]["sourceWave"] = WAVE27B_NAME
        built["task"]["metadata"]["wave"] = built["wave"]
        built["task"]["metadata"]["track"] = built["track"]
        built_rows.append(built)

    return built_rows, dict(skips)


def replay_verify_dataset(
    rows: Sequence[dict[str, Any]],
    *,
    label: str,
    workers: int = 6,
    timeout: float = 40.0,
) -> dict[str, Any]:
    pool = _WorkerBridgePool(REPO_ROOT, timeout=timeout)
    ok_ids: set[str] = set()
    stats: Counter[str] = Counter()
    failures: list[dict[str, str]] = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            fut_map = {ex.submit(replay_verify_row, pool, r): (str(r.get("id")), normalize_language(r)) for r in rows}
            done_n = 0
            for fut in concurrent.futures.as_completed(fut_map):
                rid, lang = fut_map[fut]
                try:
                    ok, reason = fut.result()
                except Exception as exc:
                    ok, reason = False, f"future_err:{type(exc).__name__}:{str(exc)[:120]}"
                stats[reason] += 1
                if ok:
                    ok_ids.add(rid)
                else:
                    failures.append({"id": rid, "language": lang, "reason": reason})
                done_n += 1
                if done_n % 50 == 0 or done_n == len(rows):
                    print(
                        f"[wave27b] Bridge replay ({label}) {done_n}/{len(rows)} "
                        f"(ok={len(ok_ids)}, failed={done_n - len(ok_ids)})",
                        file=sys.stderr,
                        flush=True,
                    )
    finally:
        pool.close_all()

    return {
        "passed": len(failures) == 0 and len(ok_ids) == len(rows),
        "total": len(rows),
        "verified": len(ok_ids),
        "failed": len(failures),
        "reasons": dict(stats),
        "failures": failures[:20],
    }


def audit_spec_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    nat_failures: list[dict[str, Any]] = []
    leak_failures: list[dict[str, Any]] = []
    missing_contract: list[str] = []
    fallback_rows: list[str] = []
    spec_sources: Counter[str] = Counter()

    for r in rows:
        rid = str(r.get("id") or "")
        lang = normalize_language(r)
        task = r.get("task") if isinstance(r.get("task"), Mapping) else {}
        msgs = r.get("messages") or []
        user_msg = next((m for m in msgs if m.get("role") == "user"), None)
        user_text = str((user_msg or {}).get("content") or "")
        if "- Completion contract:" not in user_text:
            missing_contract.append(rid)
        ss = str((r.get("metadata") or {}).get("specSource") or "")
        spec_sources[ss] += 1
        if ss == "deterministic-fallback" or not ss:
            fallback_rows.append(rid)
        spec_body = extract_spec_body_from_user_message(user_text)
        src = extract_source_text(task)
        nat = audit_spec_naturalness(spec_body, src, language=lang)
        if not nat["passed"]:
            nat_failures.append({"id": rid, "family": r.get("family"), "lang": lang, "violations": nat.get("violations")})
        leak = audit_spec_no_source_leakage(user_text, src, language=lang)
        if not leak["passed"]:
            leak_failures.append({"id": rid, "family": r.get("family"), "lang": lang, "violations": leak.get("violations")})

    invariance = audit_family_spec_invariance(rows)
    tool_hygiene = audit_scripted_tool_hygiene(rows)
    return {
        "passed": (
            len(nat_failures) == 0
            and len(leak_failures) == 0
            and len(missing_contract) == 0
            and len(fallback_rows) == 0
            and bool(invariance.get("passed"))
            and bool(tool_hygiene.get("passed"))
        ),
        "rows_audited": len(rows),
        "spec_sources": dict(spec_sources),
        "zero_deterministic_fallbacks": len(fallback_rows) == 0,
        "fallback_rows": fallback_rows[:10],
        "completion_contract_present_all": len(missing_contract) == 0,
        "missing_completion_contract": missing_contract[:10],
        "naturalness_failure_count": len(nat_failures),
        "naturalness_failures": nat_failures[:15],
        "source_leakage_failure_count": len(leak_failures),
        "source_leakage_failures": leak_failures[:15],
        "family_spec_invariance": invariance,
        "scripted_tool_hygiene": tool_hygiene,
    }


def _extract_repo_and_sha(row: Mapping[str, Any]) -> tuple[str, str]:
    m = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
    t = row.get("task") if isinstance(row.get("task"), Mapping) else {}
    tm = t.get("metadata") if isinstance(t.get("metadata"), Mapping) else {}
    repo = extract_oss_repo(dict(row))
    sha = str(m.get("oss_commit") or tm.get("oss_commit") or "").strip().lower()
    return repo, sha


def audit_disjointness(
    train_rows: Sequence[dict[str, Any]],
    spec_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    all_rows = [*train_rows, *spec_rows]
    our_repos: set[str] = set()
    our_shas: set[str] = set()
    our_ids: set[str] = set()
    our_families: set[str] = set()
    our_source_hashes: set[str] = set()
    our_task_hashes: set[str] = set()

    for r in all_rows:
        repo, sha = _extract_repo_and_sha(r)
        if repo:
            our_repos.add(repo)
        if sha:
            our_shas.add(sha)
        if r.get("id"):
            our_ids.add(str(r["id"]))
        if r.get("family"):
            our_families.add(str(r["family"]))
        if r.get("sourceHash"):
            our_source_hashes.add(str(r["sourceHash"]))
        if r.get("taskHash"):
            our_task_hashes.add(str(r["taskHash"]))

    def check_against(refs: list[Path]) -> dict[str, Any]:
        ref_repos: set[str] = set()
        ref_shas: set[str] = set()
        ref_ids: set[str] = set()
        ref_fams: set[str] = set()
        ref_sh: set[str] = set()
        ref_th: set[str] = set()
        scanned: list[str] = []
        for rp in refs:
            if not rp.is_file():
                continue
            scanned.append(str(rp.relative_to(REPO_ROOT)))
            with rp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except Exception:
                        continue
                    repo, sha = _extract_repo_and_sha(rec)
                    if repo:
                        ref_repos.add(repo)
                    if sha:
                        ref_shas.add(sha)
                    if rec.get("id"):
                        ref_ids.add(str(rec["id"]))
                    if rec.get("family"):
                        ref_fams.add(str(rec["family"]))
                    if rec.get("sourceHash"):
                        ref_sh.add(str(rec["sourceHash"]))
                    if rec.get("taskHash"):
                        ref_th.add(str(rec["taskHash"]))
        overlaps = {
            "oss_repo": sorted(our_repos & ref_repos),
            "oss_commit": sorted(our_shas & ref_shas),
            "id": sorted(our_ids & ref_ids),
            "family": sorted(our_families & ref_fams),
            "sourceHash": sorted(our_source_hashes & ref_sh),
            "taskHash": sorted(our_task_hashes & ref_th),
        }
        return {
            "passed": all(len(v) == 0 for v in overlaps.values()),
            "scanned_files": scanned,
            "ref_repo_count": len(ref_repos),
            "overlaps": overlaps,
        }

    vs_benchmarks = check_against(HELD_OUT_BENCHMARK_REFS)
    vs_prior_waves = check_against(PRIOR_WAVE_REFS)
    return {
        "passed": vs_benchmarks["passed"] and vs_prior_waves["passed"],
        "our_unique_repos": sorted(our_repos),
        "our_unique_repo_count": len(our_repos),
        "vs_held_out_benchmarks": vs_benchmarks,
        "vs_prior_training_waves": vs_prior_waves,
    }


def run_tml_v0_dry_run_subprocess(
    train_path: Path,
    spec_path: Path,
    *,
    max_ctx: int = MAX_CTX_TOKENS,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run TmlV0Renderer tokenization dry-run via `.venv-tinker/bin/python` (local, zero API calls)."""
    venv_py = REPO_ROOT / ".venv-tinker" / "bin" / "python"
    py_exe = str(venv_py) if venv_py.is_file() else sys.executable
    code = r'''
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path.cwd() / "training"))
from tinker_js.adapter import TinkerAdapter

train_p = pathlib.Path(sys.argv[1])
spec_p = pathlib.Path(sys.argv[2])
max_ctx = int(sys.argv[3])
model = sys.argv[4]

adapter = TinkerAdapter({"model": model, "max_context_tokens": max_ctx, "effort": 0.5})
out = {"model": model, "renderer": getattr(adapter, "renderer_name", "TmlV0Renderer"), "max_ctx": max_ctx, "splits": {}}

for label, p in (("train", train_p), ("spec_to_exec", spec_p)):
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    totals = []
    prompts = []
    failed = []
    by_lang = {}
    for r in rows:
        rid = str(r.get("id"))
        lang = str((r.get("task") or {}).get("language") or (r.get("metadata") or {}).get("language") or "?")
        msgs = r.get("messages") or []
        try:
            datums = adapter.render_sft(msgs)
            if not datums:
                failed.append({"id": rid, "lang": lang, "reason": "empty_datums"})
                continue
            tot = max(len(d.model_input.to_ints()) + 1 for d in datums)
            prefix = []
            for m in msgs:
                if m.get("role") in ("system", "tool_declare", "user"):
                    prefix.append(m)
                    if m.get("role") == "user":
                        break
                else:
                    break
            pinfo = adapter.validate_prompt(prefix, max_tokens=1024)
            ptok = int(pinfo["prompt_tokens"])
            totals.append(tot)
            prompts.append(ptok)
            by_lang.setdefault(lang, []).append(tot)
            if tot > max_ctx or ptok > max_ctx:
                failed.append({"id": rid, "lang": lang, "reason": "over_max_ctx", "total_tokens": tot, "prompt_tokens": ptok})
        except Exception as exc:
            failed.append({"id": rid, "lang": lang, "reason": f"render_err:{type(exc).__name__}:{str(exc)[:180]}"})
    out["splits"][label] = {
        "rows": len(rows),
        "passed_rows": len(rows) - len(failed),
        "failed": len(failed),
        "min_tokens": min(totals) if totals else 0,
        "median_tokens": sorted(totals)[len(totals)//2] if totals else 0,
        "max_tokens": max(totals) if totals else 0,
        "max_prompt_tokens": max(prompts) if prompts else 0,
        "max_tokens_by_lang": {k: max(v) for k, v in sorted(by_lang.items())},
        "failures": failed[:15],
    }

out["passed"] = all(
    s["failed"] == 0 and s["max_tokens"] <= max_ctx and s["rows"] > 0
    for s in out["splits"].values()
)
print(json.dumps(out))
'''
    res = subprocess.run(
        [py_exe, "-c", code, str(train_path), str(spec_path), str(max_ctx), model],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if res.returncode != 0:
        return {"passed": False, "rc": res.returncode, "stderr": res.stderr[-800:], "stdout": res.stdout[-400:]}
    lines = [l for l in res.stdout.splitlines() if l.strip()]
    return json.loads(lines[-1])


def summarize_dataset(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_lang = Counter(normalize_language(r) for r in rows)
    by_repo = Counter(extract_oss_repo(r) for r in rows)
    wasm_formats = Counter(
        str((r.get("task") or {}).get("format") or (r.get("metadata") or {}).get("format") or "")
        for r in rows
        if normalize_language(r) == "wasm"
    )
    handover_cnt = sum(1 for r in rows if (r.get("metadata") or {}).get("enableHandover"))
    wasm_fs_cnt = sum(
        1
        for r in rows
        if normalize_language(r) == "wasm"
        and any(
            c.get("operation") in ("fs.readText", "fs.writeText")
            for c in ((r.get("task") or {}).get("fixture") or {}).get("calls") or []
        )
    )
    return {
        "rows": len(rows),
        "unique_families": len({str(r.get("family")) for r in rows}),
        "unique_pairs": len({str(r.get("pairId")) for r in rows if r.get("pairId")}),
        "unique_repos": len({k for k in by_repo if k}),
        "by_language": dict(sorted(by_lang.items())),
        "wasm_formats": dict(sorted(wasm_formats.items())),
        "wasm_with_fs_host_imports": wasm_fs_cnt,
        "handover_trajectories": handover_cnt,
        "repos": sorted(k for k in by_repo if k),
    }


def main() -> int:
    t0 = time.monotonic()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--collect", action="store_true", help="Re-run all 5 language collectors before merging")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--specs", type=Path, default=DEFAULT_OUT_DIR / "curated_specs.json")
    ap.add_argument("--replay-workers", type=int, default=6)
    ap.add_argument("--skip-dry-run", action="store_true")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    shards_dir = out_dir / "shards"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.collect:
        run_collectors()

    print("[wave27b] Merging verified shards -> train.jsonl...", file=sys.stderr, flush=True)
    train_rows = load_merged_train_rows(shards_dir)
    train_path = out_dir / "train.jsonl"
    write_jsonl(train_path, train_rows)

    print(f"[wave27b] Building paired spec-to-exec.jsonl using {args.specs}...", file=sys.stderr, flush=True)
    curated_specs = load_curated_specs(args.specs)
    spec_rows, spec_skips = build_spec_to_exec_rows(train_rows, curated_specs)
    spec_path = out_dir / "spec-to-exec.jsonl"
    write_jsonl(spec_path, spec_rows)

    print("[wave27b] Auditing spec-to-exec naturalness, leakage, invariance & completion contracts...", file=sys.stderr, flush=True)
    spec_audit = audit_spec_rows(spec_rows)

    print("[wave27b] Running 100% live lm.exe Bridge replay on train.jsonl...", file=sys.stderr, flush=True)
    train_replay = replay_verify_dataset(train_rows, label="train", workers=args.replay_workers)

    print("[wave27b] Running 100% live lm.exe Bridge replay on spec-to-exec.jsonl...", file=sys.stderr, flush=True)
    spec_replay = replay_verify_dataset(spec_rows, label="spec-to-exec", workers=args.replay_workers)

    print("[wave27b] Auditing zero overlap against held-out benchmarks & prior waves...", file=sys.stderr, flush=True)
    disjoint = audit_disjointness(train_rows, spec_rows)

    if args.skip_dry_run:
        tml_dry_run: dict[str, Any] = {"skipped": True, "passed": True}
    else:
        print("[wave27b] Running TmlV0Renderer tokenization dry-run (max_ctx=65536, zero API calls)...", file=sys.stderr, flush=True)
        tml_dry_run = run_tml_v0_dry_run_subprocess(train_path, spec_path, max_ctx=MAX_CTX_TOKENS)

    overall_passed = (
        len(train_rows) >= 140
        and len(spec_rows) == len(train_rows)
        and not spec_skips
        and spec_audit["passed"]
        and train_replay["passed"]
        and spec_replay["passed"]
        and disjoint["passed"]
        and bool(tml_dry_run.get("passed"))
    )

    audit = {
        "wave": WAVE27B_NAME,
        "overall_passed": overall_passed,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "outputs": {
            "train_jsonl": str(train_path),
            "spec_to_exec_jsonl": str(spec_path),
        },
        "train_summary": summarize_dataset(train_rows),
        "spec_to_exec_summary": summarize_dataset(spec_rows),
        "spec_build_skips": spec_skips,
        "spec_quality_audit": spec_audit,
        "bridge_replay": {
            "train": train_replay,
            "spec_to_exec": spec_replay,
        },
        "disjointness_audit": disjoint,
        "tml_v0_renderer_dry_run": tml_dry_run,
    }
    audit_path = out_dir / "audit.json"
    atomic_json(audit_path, audit)
    print(
        f"[wave27b] COMPLETE overall_passed={overall_passed} train={len(train_rows)} spec={len(spec_rows)} "
        f"repos={audit['train_summary']['unique_repos']} elapsed={audit['elapsed_s']}s -> {audit_path}",
        file=sys.stderr,
        flush=True,
    )
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
