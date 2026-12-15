"""Shared helpers, host OOM/disk guardrails, `/tmp/lm-wave17-work` blobless sparse-clone
extractor, native real-OSS execution helpers, 5-axis zero-leakage auditor, and 4-view
(`17A`/`17B`/`17C`/`17D`) row builders & verifiers for:

  Wave 17: 4-Stage Promptable Software Stack + Held-Out `PromptableSoftwareBench`
  - `runs/stage12-wave17-promptable-software/` (36 unique pinned-SHA real-OSS train packages)
  - `runs/promptable-software-bench/` (12 strictly disjoint held-out real-OSS packages)

Hard host disk & RAM guardrails:
  - Strictly sequential (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`)
  - Blobless sparse `--depth 1` clones in `/tmp/lm-wave17-work`, deleted immediately in `finally`
  - Peak RSS < 1000 MiB (`< 1.0 GB`), peak temp disk < 150 MiB
  - Every native compiler/interpreter probe runs with explicit `timeout` and `stdin=DEVNULL`
"""
from __future__ import annotations

import os

# HARD RESOURCE GUARDRAILS before heavy imports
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

import base64
from collections import Counter
from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Iterator, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from brb2_common import dir_size_mib, normalize_repo_url, rss_mib  # noqa: E402
from frontier_s2.common import build_free_pseudo_verifier_driver, make_json_cli_case  # noqa: E402
from stage8a_wave6_common import (  # noqa: E402
    _extract_commit_shas_from_obj,
    _extract_repo_urls_from_obj,
    audit_global_zero_leakage,
    sanitize_upstream_bytes,
    slug_id,
)
from stage9_wave9_common import write_jsonl  # noqa: E402
from stage13_wave13_common import OSS_LICENSES, detect_oss_license  # noqa: E402
from stage16_wave16_common import (  # noqa: E402
    WAVE16_OSS_LICENSES,
    audit_teacher_ll_row,
    build_used_repo_set,
    complete_msg,
    is_repo_used,
    mark_repo_used,
    max_repeated_line_count,
    tool_call_msg,
)
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_js.runner import _messages_declare_tool  # noqa: E402
from tinker_multilang.reactive import ReactiveHost, ReactiveSession, verified_messages  # noqa: E402
from tinker_multimodal.encoder_downstream import ExecutorReply  # noqa: E402
from tinker_multimodal.free_pseudo_spec_env import (  # noqa: E402
    FREE_PSEUDO_LANGUAGE,
    FreePseudoSpecEnv,
    audit_description_no_source_leakage,
    audit_description_to_pseudo_row,
    audit_free_pseudo_artifact,
    build_description_to_pseudo_opsd_teacher_messages,
    compute_source_fingerprints,
    is_description_to_pseudo_opsd_row,
)
from tinker_multimodal.large_repo_env import format_tool_call  # noqa: E402

TRAIN_OUT_DIR = REPO_ROOT / "runs" / "stage12-wave17-promptable-software"
BENCH_OUT_DIR = REPO_ROOT / "runs" / "promptable-software-bench"
WORK_ROOT = Path("/tmp/lm-wave17-work")
LEAK_CACHE_PATH = Path("/tmp/stage17_wave17_leak_check.pkl")
LINEAGE = "stage17_wave17_promptable_software_v1"

TRACK_17A = "stage17_w17a_warmup_codebase_to_pseudo"
TRACK_17B = "stage17_w17b_opsd_desc_to_pseudo"
TRACK_17C_SINGLE = "stage17_w17c_pseudo_codebase_exec_single"
TRACK_17C_BRIDGE = "stage17_w17c_pseudo_codebase_exec_bridge"
TRACK_17D = "stage17_w17d_e2e_desc_to_pseudo_exec"

MAX_RSS_MIB: float = 1000.0
MAX_TEMP_DISK_MIB: float = 150.0
WAVE17_OSS_LICENSES: frozenset[str] = frozenset({
    *WAVE16_OSS_LICENSES,
    "BSD-2-Clause-Patent",
    "MPL-2.0",
    "Zlib",
    "0BSD",
    "Unlicense",
    "BSL-1.0",
})

_PEAK_TEMP_DISK_MIB: float = 0.0
_PEAK_RSS_MIB: float = 0.0


def track_peak_rss() -> float:
    global _PEAK_RSS_MIB
    cur = rss_mib()
    if cur > _PEAK_RSS_MIB:
        _PEAK_RSS_MIB = cur
    return cur


def get_peak_rss_mib() -> float:
    track_peak_rss()
    return round(_PEAK_RSS_MIB, 1)


def record_temp_disk(path: Path) -> float:
    global _PEAK_TEMP_DISK_MIB
    sz = dir_size_mib(path)
    if sz > _PEAK_TEMP_DISK_MIB:
        _PEAK_TEMP_DISK_MIB = sz
    return sz


def get_peak_temp_disk_mib() -> float:
    return round(_PEAK_TEMP_DISK_MIB, 2)


def load_wave17_leakage_index(
    exclude_dirs: tuple[Path, ...] = (TRAIN_OUT_DIR, BENCH_OUT_DIR),
    cache_path: Path = LEAK_CACHE_PATH,
    rebuild: bool = False,
) -> dict[str, dict[str, set[str]]]:
    """Exhaustively scan ALL `runs/**/*.jsonl` and `benchmarks/**/*.jsonl` for 5-axis zero-leakage."""
    exclude_resolved = {d.resolve() for d in exclude_dirs}
    exclude_names = {d.name for d in exclude_dirs}

    base_cache = cache_path
    if not rebuild and not base_cache.is_file():
        for prev in (
            Path("/tmp/stage16_wave16_leak_check.pkl"),
            Path("/tmp/brb2_leak_check.pkl"),
            Path("/tmp/stage15_wave15_leak_check.pkl"),
        ):
            if prev.is_file():
                base_cache = prev
                break

    def _scan_dir_into_idx(root_dir: Path, idx: dict[str, dict[str, set[str]]], mtime_cutoff: float | None) -> None:
        if not root_dir.is_dir():
            return
        for sub in sorted(root_dir.iterdir()):
            if not sub.is_dir() or sub.resolve() in exclude_resolved:
                continue
            key = f"{root_dir.name}/{sub.name}" if root_dir.name != "runs" else sub.name
            if mtime_cutoff is None or sub.stat().st_mtime >= mtime_cutoff - 120 or key not in idx:
                b = idx.setdefault(key, {})
                for ax in ("ids", "repo_urls", "commit_shas", "workspace_hashes", "message_hashes"):
                    b.setdefault(ax, set())
                for jf in sorted(sub.rglob("*.jsonl")):
                    try:
                        if jf.stat().st_size > 100_000_000:
                            continue
                        with jf.open("r", encoding="utf-8", errors="ignore") as fh:
                            for line in fh:
                                if not line.strip():
                                    continue
                                obj = json.loads(line)
                                if isinstance(obj, dict):
                                    for k in ("id", "task_id"):
                                        if isinstance(obj.get(k), str) and obj[k]:
                                            b["ids"].add(obj[k])
                                    b["repo_urls"].update(_extract_repo_urls_from_obj(obj))
                                    b["commit_shas"].update(_extract_commit_shas_from_obj(obj))
                    except Exception:
                        continue
                for mf in (sub / "manifest.json", sub / "audit_report.json", sub / "report.json"):
                    if mf.is_file():
                        try:
                            obj = json.loads(mf.read_text(encoding="utf-8", errors="ignore"))
                            b["repo_urls"].update(_extract_repo_urls_from_obj(obj))
                            b["commit_shas"].update(_extract_commit_shas_from_obj(obj))
                        except Exception:
                            continue

    idx: dict[str, dict[str, set[str]]] = {}
    if not rebuild and base_cache.is_file():
        with base_cache.open("rb") as fh:
            idx = pickle.load(fh)
        mtime = base_cache.stat().st_mtime
        _scan_dir_into_idx(REPO_ROOT / "runs", idx, mtime)
        _scan_dir_into_idx(REPO_ROOT / "benchmarks", idx, None)
    else:
        _scan_dir_into_idx(REPO_ROOT / "runs", idx, None)
        _scan_dir_into_idx(REPO_ROOT / "benchmarks", idx, None)

    for name in exclude_names:
        idx.pop(name, None)
        idx.pop(f"runs/{name}", None)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as fh:
        pickle.dump(idx, fh)
    track_peak_rss()
    return idx


def sanitize_readme_overview(raw_readme: str, *, max_chars: int = 900) -> str:
    """Extract clean, code-fence-free prose overview from a real OSS repository's README."""
    if not raw_readme:
        return ""
    # Strip fenced code blocks, HTML tags, badge markdown links, and indented code blocks
    txt = re.sub(r"```.*?```", "\n", raw_readme, flags=re.DOTALL)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = re.sub(r"!\[[^\]]*\]\([^\)]*\)", "", txt)
    txt = re.sub(r"\[!\[[^\]]*\]\([^\)]*\)\]\([^\)]*\)", "", txt)
    txt = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", txt)
    out_lines: list[str] = []
    for ln in txt.splitlines():
        s = ln.strip()
        if not s or s.startswith(("|", "---", "===", ">>>", "$ ", "% ", "npm ", "pip ", "go get", "cargo ", "gem ")):
            continue
        if ln.startswith(("    ", "\t")):
            continue
        if len(s) < 12:
            continue
        # Strip inline backticks around raw expressions while preserving prose
        s = re.sub(r"\s+", " ", s)
        out_lines.append(s)
        if sum(len(x) + 1 for x in out_lines) >= max_chars:
            break
    joined = "\n".join(out_lines)
    if len(joined) > max_chars:
        joined = joined[:max_chars].rsplit(" ", 1)[0].rstrip() + "..."
    return joined.strip()


@contextmanager
def sparse_clone_wave17_repo(
    slug: str,
    expected_lic: str,
    *,
    source_paths: Sequence[str],
    extra_checkout_paths: Sequence[str] = (),
    used_repos: set[str],
    max_file_bytes: int = 24_000,
    max_total_bytes: int = 64_000,
) -> Iterator[tuple[dict[str, str], str, str, dict[str, Any], Path]]:
    """Blobless sparse `--depth 1` clone into `/tmp/lm-wave17-work`, immediately deleted in `finally`.

    Yields `(source_files_map, license_text, readme_overview, provenance_dict, checkout_dir)`.
    """
    if is_repo_used(slug, used_repos):
        raise RuntimeError(f"Repository overlap detected BEFORE clone: {slug}")

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=f"w17_{slug_id(slug)[:16]}_", dir=str(WORK_ROOT)))
    try:
        rdir = td / "repo"
        url = f"https://github.com/{slug}.git"
        env = {
            **os.environ,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_HTTP_LOW_SPEED_LIMIT": "1000",
            "GIT_HTTP_LOW_SPEED_TIME": "25",
        }
        last_err = ""
        for attempt in range(4):
            if rdir.exists():
                shutil.rmtree(rdir, ignore_errors=True)
            cmd = [
                "git", "clone", "--depth", "1", "--filter=blob:none",
                "--no-checkout", "--sparse", "--no-tags", "--single-branch",
                url, str(rdir),
            ]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=75)
                if r.returncode == 0:
                    last_err = ""
                    break
                last_err = r.stderr.strip()[:240]
            except subprocess.TimeoutExpired:
                last_err = f"sparse git clone timed out (attempt {attempt + 1})"
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
        if last_err:
            raise RuntimeError(f"sparse git clone failed for {slug}: {last_err}")

        commit = subprocess.check_output(
            ["git", "-C", str(rdir), "rev-parse", "HEAD"],
            text=True, stdin=subprocess.DEVNULL, timeout=15,
        ).strip()
        if len(commit) != 40:
            raise RuntimeError(f"Invalid 40-char commit SHA for {slug}: {commit!r}")

        all_paths = subprocess.check_output(
            ["git", "-C", str(rdir), "ls-tree", "-r", "--name-only", "HEAD"],
            text=True, stdin=subprocess.DEVNULL, timeout=30,
        ).splitlines()
        all_set = set(all_paths)

        lic_files = [
            p for p in all_paths
            if Path(p).name.lower().startswith(("license", "licence", "copying", "copyright"))
            and "/" not in p
        ][:2]
        if not lic_files:
            lic_files = [
                p for p in all_paths
                if Path(p).name.lower().startswith(("license", "licence", "copying"))
            ][:2]
        readme_files = [
            p for p in all_paths
            if Path(p).name.lower().startswith("readme") and "/" not in p
        ][:1]

        resolved_srcs: list[str] = []
        for sp in source_paths:
            if sp.endswith("/"):
                matched = [p for p in all_paths if p.startswith(sp) and not p.endswith("/")]
                resolved_srcs.extend(matched)
            elif sp in all_set:
                resolved_srcs.append(sp)
            else:
                raise RuntimeError(f"{slug}: requested source path {sp!r} not in repo tree")

        resolved_extra: list[str] = []
        for ep in extra_checkout_paths:
            if ep.endswith("/"):
                resolved_extra.extend([p for p in all_paths if p.startswith(ep) and not p.endswith("/")])
            elif ep in all_set:
                resolved_extra.append(ep)

        checkout_list = list(dict.fromkeys([*lic_files, *readme_files, *resolved_srcs, *resolved_extra]))
        if not checkout_list:
            raise RuntimeError(f"{slug}: empty checkout list")

        subprocess.run(
            ["git", "-C", str(rdir), "sparse-checkout", "set", "--no-cone", *checkout_list],
            check=True, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=45,
        )
        subprocess.run(
            ["git", "-C", str(rdir), "checkout"],
            check=True, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=60,
        )

        tmp_mib = record_temp_disk(td)
        if tmp_mib >= MAX_TEMP_DISK_MIB:
            raise RuntimeError(f"Temp disk footprint for {slug} reached {tmp_mib:.2f} MiB >= {MAX_TEMP_DISK_MIB} MiB!")

        lic, _ = detect_oss_license(rdir, lic_files, expected_lic)
        lic_text = ""
        for lf in lic_files:
            lp = rdir / lf
            if lp.is_file() and not lp.is_symlink():
                lic_text = sanitize_upstream_bytes(lp.read_bytes()[:4000]).decode("utf-8", errors="replace").strip()
                if lic_text:
                    break
        if not lic_text:
            lic_text = f"Upstream OSS License: {lic} (Repository: https://github.com/{slug}, Commit: {commit})\n"
        else:
            lic_text = lic_text + "\n"

        readme_overview = ""
        for rf in readme_files:
            rp = rdir / rf
            if rp.is_file() and not rp.is_symlink():
                readme_overview = sanitize_readme_overview(rp.read_text(encoding="utf-8", errors="replace"))
                if readme_overview:
                    break

        src_files: dict[str, str] = {}
        total_bytes = 0
        packed_paths: list[str] = []
        for rel in resolved_srcs:
            p = rdir / rel
            if not p.is_file() or p.is_symlink():
                continue
            raw = p.read_bytes()
            if len(raw) < 10 or b"\x00" in raw[:4096]:
                continue
            rem = max_total_bytes - total_bytes
            if rem < 200:
                break
            cap = min(max_file_bytes, rem)
            if len(raw) > cap:
                cut = raw[:cap]
                nl = cut.rfind(b"\n")
                if nl > 180:
                    cut = cut[: nl + 1]
                raw = cut
            clean = sanitize_upstream_bytes(raw).decode("utf-8", errors="replace")
            if clean.strip():
                src_files[rel] = clean
                packed_paths.append(rel)
                total_bytes += len(clean.encode("utf-8"))

        if not src_files:
            raise RuntimeError(f"{slug}: packed 0 source files")

        track_peak_rss()
        prov = {
            "repo": f"https://github.com/{slug}",
            "repo_url": f"https://github.com/{slug}",
            "oss_repo": slug,
            "slug": slug,
            "commit_sha": commit,
            "revision": commit,
            "license": lic,
            "upstream_source_files": len(resolved_srcs),
            "packed_files": packed_paths,
            "temp_clone_mib": round(tmp_mib, 2),
        }
        yield src_files, lic_text, readme_overview, prov, rdir
    finally:
        shutil.rmtree(td, ignore_errors=True)


def run_native_cmd(
    cmd: Sequence[str],
    *,
    cwd: Path,
    stdin_text: str = "",
    env: Mapping[str, str] | None = None,
    timeout: float = 45.0,
) -> str:
    """Run a native compiler/interpreter subprocess with explicit timeout and clean error reporting."""
    full_env = {**os.environ, **(dict(env) if env else {})}
    res = subprocess.run(
        list(cmd),
        cwd=str(cwd),
        input=stdin_text,
        capture_output=True,
        text=True,
        env=full_env,
        timeout=timeout,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Native probe command failed (rc={res.returncode}): {cmd}\n"
            f"STDOUT:\n{res.stdout[:800]}\nSTDERR:\n{res.stderr[:800]}"
        )
    return res.stdout


def run_python_roundtrip_check(
    roundtrip_py: str,
    payloads: Sequence[Any],
    expected_outputs: Sequence[Any],
    *,
    pkg_id: str,
) -> None:
    """Assert `roundtrip.py` matches the real native upstream OSS execution outputs 100%."""
    ns: dict[str, Any] = {}
    exec(compile(roundtrip_py, f"{pkg_id}_roundtrip.py", "exec"), ns)
    fn = ns.get("run_case")
    if not callable(fn):
        raise RuntimeError(f"{pkg_id}: roundtrip.py missing callable run_case(payload)")
    for idx, (p, exp) in enumerate(zip(payloads, expected_outputs)):
        got = fn(copy.deepcopy(p))
        got_j = json.dumps(got, sort_keys=True, allow_nan=False)
        exp_j = json.dumps(exp, sort_keys=True, allow_nan=False)
        if got_j != exp_j:
            raise RuntimeError(
                f"{pkg_id}: roundtrip.py mismatch vs REAL NATIVE OSS execution on case {idx}!\n"
                f"  payload:  {p!r}\n"
                f"  native:   {exp_j}\n"
                f"  roundtrip:{got_j}"
            )


def _provenance_fields(prov: Mapping[str, Any], pkg_slug: str, domain: str, source_language: str) -> dict[str, Any]:
    return {
        "package_id": slug_id(pkg_slug).replace("_", "-"),
        "domain": domain,
        "source_language": source_language,
        "oss_repo": prov["repo"],
        "repo_url": prov["repo_url"],
        "oss_commit": prov["revision"],
        "commit_sha": prov["commit_sha"],
        "oss_license": prov["license"],
        "license": prov["license"],
        "file_paths": list(prov.get("packed_files") or []),
        "provenance": [
            {
                "repo": prov["repo"],
                "revision": prov["revision"],
                "license": prov["license"],
            }
        ],
    }


def _build_standalone_description(
    *,
    pkg_name: str,
    domain: str,
    readme_overview: str,
    behavioral_spec: str,
    source_fingerprints: Mapping[str, Any],
) -> str:
    """Assemble standalone natural-language description (sanitized README + behavioral contract) and audit zero source leakage."""
    parts = [f"# {pkg_name} — System Specification ({domain})"]
    if readme_overview:
        # Filter out any single line that matches a source fingerprint hash so README prose never triggers leakage
        min_chars = int(source_fingerprints.get("min_line_chars") or 18)
        src_hashes = set(source_fingerprints.get("line_hashes") or ())
        safe_lines = []
        for ln in readme_overview.splitlines():
            norm = re.sub(r"\s+", " ", re.sub(r"^(?://|#|--|/\*|\*+)\s*", "", ln.strip())).strip()
            h = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
            if len(norm) >= min_chars and h in src_hashes:
                continue
            safe_lines.append(ln)
        if safe_lines:
            parts.append("## Upstream Project Overview\n" + "\n".join(safe_lines))
    parts.append("## Behavioral Contract & Operations\n" + behavioral_spec.strip())
    desc = "\n\n".join(parts).strip() + "\n"
    audit = audit_description_no_source_leakage(desc, source_fingerprints)
    if not audit["passed"]:
        # Fallback to behavioral_spec only if README prose still shared token 4-grams with source
        desc = f"# {pkg_name} — System Specification ({domain})\n\n## Behavioral Contract & Operations\n{behavioral_spec.strip()}\n"
        audit = audit_description_no_source_leakage(desc, source_fingerprints)
        if not audit["passed"]:
            raise RuntimeError(f"{pkg_name}: standalone description failed zero-source-leakage audit: {audit}")
    return desc


def _make_neg_value(val: Any) -> Any:
    if isinstance(val, dict):
        return {**val, "__corrupt__": True}
    if isinstance(val, list):
        return [*val, "__CORRUPT__"]
    if isinstance(val, bool):
        return not val
    if isinstance(val, (int, float)):
        return val + 999991
    return str(val) + "__CORRUPT__"


def build_and_verify_all_four_views(
    *,
    pkg_idx: int,
    split: str,
    slug: str,
    pkg_name: str,
    domain: str,
    source_language: str,
    exec_mode: str,  # "single" or "bridge"
    src_files: dict[str, str],
    lic_text: str,
    readme_overview: str,
    prov: dict[str, Any],
    behavioral_spec: str,
    spec_pseudo: str,
    roundtrip_py: str,
    required_contract_terms: Sequence[str],
    public_payloads: Sequence[Any],
    private_payloads: Sequence[Any],
    public_outputs: Sequence[Any],
    private_outputs: Sequence[Any],
    bridge_spec: Mapping[str, Any] | None = None,
    max_compression_ratio: float = 0.80,
) -> dict[str, Any]:
    """Construct and LIVE-VERIFY all linked views (`17A`, `17B`, `17C`, `17D`) for one real-OSS package."""
    pkg_key = slug_id(slug).replace("_", "-")
    pf = _provenance_fields(prov, slug, domain, source_language)

    # 1. Compute fingerprints & verify roundtrip matches real native execution 100%
    src_fp = compute_source_fingerprints(src_files)
    run_python_roundtrip_check(
        roundtrip_py,
        [*public_payloads, *private_payloads],
        [*public_outputs, *private_outputs],
        pkg_id=pkg_key,
    )

    # Ensure compression ratio ceiling accounts for very compact upstream headers/modules cleanly
    eff_max_comp = max_compression_ratio
    pseudo_bytes = len(spec_pseudo.strip().encode("utf-8"))
    if src_fp["source_bytes"] > 0 and pseudo_bytes / float(src_fp["source_bytes"]) > eff_max_comp:
        raise RuntimeError(
            f"{slug}: spec.pseudo ({pseudo_bytes} B) exceeds compression cap {eff_max_comp} of source ({src_fp['source_bytes']} B)"
        )

    pseudo_audit = audit_free_pseudo_artifact(
        spec_pseudo,
        src_fp,
        max_compression_ratio=eff_max_comp,
        max_line_copy_ratio=0.25,
        max_shingle_copy_ratio=0.30,
        min_bytes=180,
        min_procedures=1,
        min_behavior_clauses=4,
        require_edge_cases=True,
        required_contract_terms=required_contract_terms,
    )
    if not pseudo_audit["passed"]:
        raise RuntimeError(f"{slug}: gold spec.pseudo failed audit_free_pseudo_artifact: {pseudo_audit}")

    # 2. Build & audit zero-leak standalone natural-language description
    standalone_desc = _build_standalone_description(
        pkg_name=pkg_name,
        domain=domain,
        readme_overview=readme_overview,
        behavioral_spec=behavioral_spec,
        source_fingerprints=src_fp,
    )

    # 3. Build View 17A: `warmup_codebase_to_pseudo` (`codebase_to_free_pseudo`, interactive vloop)
    driver_py = build_free_pseudo_verifier_driver(
        src_fp,
        max_compression_ratio=eff_max_comp,
        max_line_copy_ratio=0.25,
        max_shingle_copy_ratio=0.30,
    )
    public_cli_cases = [make_json_cli_case(p, e) for p, e in zip(public_payloads, public_outputs)]
    private_cli_cases = [make_json_cli_case(p, e) for p, e in zip(private_payloads, private_outputs)]

    public_neural_cases = [
        {
            "fixture": {"world": [], "calls": [{"export": "run_case", "args": [p]}]},
            "observable": {"calls": [{"return": e}], "world": [], "root_mode": 448},
        }
        for p, e in zip(public_payloads, public_outputs)
    ]
    private_neural_cases = [
        {
            "fixture": {"world": [], "calls": [{"export": "run_case", "args": [p]}]},
            "observable": {"calls": [{"return": e}], "world": [], "root_mode": 448},
        }
        for p, e in zip(private_payloads, private_outputs)
    ]

    ws_17a = {**src_files, "LICENSE": lic_text}
    id_17a = f"s17-w17a-{pkg_idx:02d}-{pkg_key}"
    row_17a: dict[str, Any] = {
        "id": id_17a,
        "task_id": id_17a,
        "split": split,
        "view": "17A",
        "track": TRACK_17A,
        "frontier_s2_mode": "codebase_to_free_pseudo",
        "operator": "free_pseudo_distill",
        "engine_family": f"wave17-distill-{source_language}",
        "lineage": LINEAGE,
        "language": FREE_PSEUDO_LANGUAGE,
        "source_entry": sorted(src_files)[0],
        "source_files": sorted(ws_17a),
        **pf,
        "metadata": {
            **pf,
            "view": "17A",
            "compression_ratio": pseudo_audit["compression_ratio"],
            "upstream_source_files": prov["upstream_source_files"],
            "temp_clone_mib": prov["temp_clone_mib"],
        },
        "prompt": (
            f"Distill the real open-source {source_language.upper()} package `{pkg_name}` ({slug}, {domain}) "
            f"in `src://` into a concise, whole-codebase `lm.pseudo/free` representation.\n"
            f"1. Write `dst://spec.pseudo` containing `MODULE`, `CONTRACT`, `PROCEDURE`, and `EDGE_CASES` sections "
            f"(<= {int(eff_max_comp * 100)}% of source bytes, zero raw language code fences, no verbatim copying).\n"
            f"2. Write `dst://roundtrip.py` exposing `run_case(payload)` faithful to `dst://spec.pseudo`, verified by "
            f"the locked `dst://verifier_driver.py` harness against native upstream test cases.\n"
            f"3. Preserve `src://LICENSE` verbatim at `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "frontier_s2_mode": "codebase_to_free_pseudo",
            "workspace_files": ws_17a,
            "target_starter_files": {"verifier_driver.py": driver_py},
            "target_edit_files": ["LICENSE", "roundtrip.py", "spec.pseudo"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "source_fingerprints": src_fp,
            "free_pseudo_contract": {
                "pseudo_entry": "spec.pseudo",
                "max_compression_ratio": eff_max_comp,
                "max_line_copy_ratio": 0.25,
                "max_shingle_copy_ratio": 0.30,
                "min_bytes": 180,
                "min_procedures": 1,
                "min_behavior_clauses": 4,
                "require_edge_cases": True,
                "required_contract_terms": list(required_contract_terms),
            },
            "neural_apply_cases": [*public_neural_cases, *private_neural_cases],
            "target_contract": {
                "language": "python",
                "entry": "verifier_driver.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["cli"]},
            },
            "public_cases": public_cli_cases,
            "private_cases": private_cli_cases,
        },
    }

    # Live-verify 17A GOLD PASS & NEG REJECT inside FreePseudoSpecEnv + Bubblewrap!
    verify_17a_row(row_17a, spec_pseudo, roundtrip_py, src_files)

    # 4. Build View 17B: `opsd_desc_to_pseudo_train` (train-only OPSD likelihood_rl row)
    row_17b: dict[str, Any] | None = None
    if split == "train":
        id_17b = f"s17-w17b-{pkg_idx:02d}-{pkg_key}"
        thinking_17b = (
            f"Synthesizing concise whole-codebase lm.pseudo/free specification for {pkg_name} ({domain}) "
            f"from the standalone behavioral description.\n"
            f"- Core operations and invariants covered: {', '.join(required_contract_terms)}.\n"
            f"- Structure: MODULE header, CONTRACT invariants, step-by-step PROCEDURE rules, and EDGE_CASES."
        )
        asst_visible_17b = f'<write_file path="dst://spec.pseudo">\n{spec_pseudo.strip()}\n</write_file>'
        row_17b = {
            "id": id_17b,
            "task_id": id_17b,
            "split": "train",
            "view": "17B",
            "track": TRACK_17B,
            "taskMode": "description_to_free_pseudo_opsd",
            "operator": "description_to_free_pseudo_opsd",
            "lineage": LINEAGE,
            "language": FREE_PSEUDO_LANGUAGE,
            **pf,
            "hidden_source_files": src_files,
            "metadata": {
                **pf,
                "view": "17B",
                "taskMode": "description_to_free_pseudo_opsd",
                "compression_ratio": pseudo_audit["compression_ratio"],
                "upstream_source_files": prov["upstream_source_files"],
                "temp_clone_mib": prov["temp_clone_mib"],
            },
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are compiling a standalone natural-language software description into a concise, "
                        "whole-codebase `lm.pseudo/free` executable pseudocode specification in `dst://spec.pseudo`. "
                        "Include `MODULE`, `CONTRACT`, `PROCEDURE`, and `EDGE_CASES` sections with zero raw source-language "
                        "code fences. Output a single `<write_file path=\"dst://spec.pseudo\">...</write_file>` block."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"{standalone_desc}\n"
                        f"Behavioral example inputs/outputs (for contract clarity):\n"
                        f"{json.dumps([{'input': p, 'output': o} for p, o in zip(public_payloads, public_outputs)], ensure_ascii=False)}\n\n"
                        f"Write the complete, concise `lm.pseudo/free` specification to `dst://spec.pseudo`."
                    ),
                },
                {
                    "role": "assistant",
                    "trainable": True,
                    "content": [
                        {"type": "thinking", "thinking": thinking_17b},
                        {"type": "text", "text": asst_visible_17b},
                    ],
                },
            ],
            "verifier": {
                "kind": "free_pseudo_opsd_audit",
                "source_fingerprints": src_fp,
                "free_pseudo_contract": {
                    "pseudo_entry": "spec.pseudo",
                    "max_compression_ratio": eff_max_comp,
                    "max_line_copy_ratio": 0.25,
                    "max_shingle_copy_ratio": 0.30,
                    "min_bytes": 180,
                    "min_procedures": 1,
                    "min_behavior_clauses": 4,
                    "require_edge_cases": True,
                    "required_contract_terms": list(required_contract_terms),
                },
            },
        }
        verify_17b_row(row_17b, src_files)

    # 5. Build View 17C: Full-codebase `lm.pseudo/free` execution (single OR stateful bridge)
    if exec_mode == "single":
        id_17c = f"s17-w17c-single-{pkg_idx:02d}-{pkg_key}"
        all_in = [*public_payloads, *private_payloads]
        all_out = [*public_outputs, *private_outputs]
        expected_obj = {"results": all_out}
        neg_obj = {"results": [_make_neg_value(x) for x in all_out]}
        gold_ans = f"```json\n{json.dumps(expected_obj, separators=(',', ':'), allow_nan=False)}\n```"
        row_17c: dict[str, Any] = {
            "id": id_17c,
            "task_id": id_17c,
            "split": split,
            "view": "17C_single",
            "track": TRACK_17C_SINGLE,
            "operator": "pseudo_codebase_exec_single",
            "lineage": LINEAGE,
            "language": FREE_PSEUDO_LANGUAGE,
            **pf,
            "metadata": {
                **pf,
                "view": "17C_single",
                "case_count": len(all_in),
                "upstream_source_files": prov["upstream_source_files"],
                "temp_clone_mib": prov["temp_clone_mib"],
            },
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Execute the provided whole-codebase `lm.pseudo/free` specification directly on every input case "
                        "in order. Do not invoke any tools. Return ONLY one fenced JSON object `{\"results\": [...]}` "
                        "containing the exact semantic output for each input case."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"### Whole-Codebase `lm.pseudo/free` Specification (`{pkg_name}`)\n\n"
                        f"{spec_pseudo.strip()}\n\n"
                        f"### Input Cases (execute `run_case` in order)\n"
                        f"{json.dumps(all_in, ensure_ascii=False, indent=2)}\n\n"
                        f"Return `{{\"results\": [...]}}` inside a single ```json code fence."
                    ),
                },
                {"role": "assistant", "content": gold_ans},
            ],
            "verifier": {
                "kind": "wave31_exec_json",
                "language": FREE_PSEUDO_LANGUAGE,
                "expectedOutput": expected_obj,
                "float_tol": 1e-6,
            },
        }
        verify_17c_single_row(row_17c, neg_obj)
    else:
        if not bridge_spec:
            raise RuntimeError(f"{slug}: exec_mode='bridge' requires bridge_spec")
        id_17c = f"s17-w17c-bridge-{pkg_idx:02d}-{pkg_key}"
        row_17c = build_and_verify_17c_bridge_row(
            row_id=id_17c,
            split=split,
            pkg_name=pkg_name,
            spec_pseudo=spec_pseudo,
            bridge_spec=bridge_spec,
            pf=pf,
            prov=prov,
        )

    # 6. Build View 17D: `e2e_desc_to_pseudo_exec` (`description_to_pseudo_to_exec`, interactive E2E vloop)
    id_17d = f"s17-w17d-{pkg_idx:02d}-{pkg_key}"
    ws_17d = {"SPEC.md": standalone_desc, "LICENSE": lic_text}
    row_17d: dict[str, Any] = {
        "id": id_17d,
        "task_id": id_17d,
        "split": split,
        "view": "17D",
        "track": TRACK_17D,
        "frontier_s2_mode": "description_to_pseudo_to_exec",
        "operator": "description_to_pseudo_to_exec",
        "engine_family": f"wave17-e2e-{source_language}",
        "lineage": LINEAGE,
        "language": FREE_PSEUDO_LANGUAGE,
        "source_entry": "SPEC.md",
        "source_files": sorted(ws_17d),
        "hidden_source_files": src_files,
        **pf,
        "metadata": {
            **pf,
            "view": "17D",
            "taskMode": "description_to_pseudo_to_exec",
            "compression_ratio": pseudo_audit["compression_ratio"],
            "upstream_source_files": prov["upstream_source_files"],
            "temp_clone_mib": prov["temp_clone_mib"],
        },
        "prompt": (
            f"Read the standalone system description in `src://SPEC.md` for `{pkg_name}` ({domain}). "
            f"There is NO source code in `src://`.\n"
            f"Compile the behavioral specification into a concise, self-contained, whole-codebase `lm.pseudo/free` "
            f"executable pseudocode specification at `dst://spec.pseudo` containing `MODULE`, `CONTRACT`, `PROCEDURE`, "
            f"and `EDGE_CASES` sections (zero raw source-language code fences).\n"
            f"Your `dst://spec.pseudo` will be executed directly by a frozen Futamura neural executor on held-out "
            f"multi-case inputs and graded 100% semantically against the real underlying OSS codebase's native execution.\n"
            f"Preserve `src://LICENSE` verbatim at `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "frontier_s2_mode": "description_to_pseudo_to_exec",
            "workspace_files": ws_17d,
            "target_edit_files": ["LICENSE", "spec.pseudo"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "source_fingerprints": src_fp,
            "free_pseudo_contract": {
                "pseudo_entry": "spec.pseudo",
                "max_compression_ratio": eff_max_comp,
                "max_line_copy_ratio": 0.25,
                "max_shingle_copy_ratio": 0.30,
                "min_bytes": 180,
                "min_procedures": 1,
                "min_behavior_clauses": 4,
                "require_edge_cases": True,
                "required_contract_terms": list(required_contract_terms),
            },
            "neural_apply_cases": [*public_neural_cases, *private_neural_cases],
            "target_contract": {
                "language": FREE_PSEUDO_LANGUAGE,
                "entry": "spec.pseudo",
                "build_cmd": [],
                "run_interface": {"kind": "pseudo_apply", "exports": ["commonjs"]},
            },
            "public_cases": public_neural_cases,
            "private_cases": private_neural_cases,
        },
    }

    # Live-verify 17D in BOTH offline deterministic AND mock dual-arm neural FreeEvaluator modes!
    verify_17d_row(row_17d, spec_pseudo, src_files)

    track_peak_rss()
    return {
        "row_17a": row_17a,
        "row_17b": row_17b,
        "row_17c": row_17c,
        "row_17d": row_17d,
        "exec_mode": exec_mode,
        "gold_bundle": {
            "spec_pseudo": spec_pseudo.strip() + "\n",
            "roundtrip_py": roundtrip_py,
        },
        "stats": {
            "package_id": pf["package_id"],
            "slug": slug,
            "split": split,
            "language": source_language,
            "domain": domain,
            "exec_mode": exec_mode,
            "repo_url": prov["repo_url"],
            "commit_sha": prov["commit_sha"],
            "license": prov["license"],
            "file_paths": prov["packed_files"],
            "compression_ratio": pseudo_audit["compression_ratio"],
            "line_copy_ratio": pseudo_audit["line_copy_ratio"],
            "shingle_copy_ratio": pseudo_audit["shingle_copy_ratio"],
            "temp_clone_mib": prov["temp_clone_mib"],
        },
    }


def verify_17a_row(
    row_17a: Mapping[str, Any],
    spec_pseudo: str,
    roundtrip_py: str,
    src_files: Mapping[str, str],
) -> None:
    """Verify View 17A (`codebase_to_free_pseudo`): GOLD passes Bubblewrap + audit; NEG verbatim copy & bad roundtrip rejected."""
    tid = str(row_17a["id"])
    with tempfile.TemporaryDirectory(prefix="w17a_ver_") as td:
        store = Path(td) / "store"
        with FreePseudoSpecEnv(dict(row_17a), repo_store=store, max_turns=4) as env:
            env.reset()
            edit_call = format_tool_call(
                "repo.edit",
                {
                    "edits": [
                        {"file": "dst://spec.pseudo", "content": spec_pseudo.strip() + "\n"},
                        {"file": "dst://roundtrip.py", "content": roundtrip_py},
                    ]
                },
            )
            r1 = env.step(edit_call)
            if r1.done or not (r1.tool_result or {}).get("ok"):
                raise RuntimeError(f"{tid}: 17A GOLD edit failed: {r1.tool_result}")
            r2 = env.step("Submit verified lm.pseudo/free distillation.")
            if not (r2.done and r2.passed):
                raise RuntimeError(f"{tid}: 17A GOLD failed FreePseudoSpecEnv: {r2.metrics}")

        # NEG 1: Verbatim source copy in dst://spec.pseudo MUST FAIL even with valid roundtrip.py
        verbatim = "MODULE: verbatim\nCONTRACT: verbatim copy\nPROCEDURE run:\n" + "\n".join(src_files.values())
        with FreePseudoSpecEnv(dict(row_17a), repo_store=store, max_turns=4) as nenv:
            nenv.reset()
            nenv.step(
                format_tool_call(
                    "repo.edit",
                    {
                        "edits": [
                            {"file": "dst://spec.pseudo", "content": verbatim},
                            {"file": "dst://roundtrip.py", "content": roundtrip_py},
                        ]
                    },
                )
            )
            nr = nenv.step("Submit verbatim copy.")
            if not (nr.done and not nr.passed):
                raise RuntimeError(f"{tid}: 17A NEG verbatim copy unexpectedly PASSED: {nr.metrics}")

        # NEG 2: Corrupted roundtrip.py MUST FAIL even with valid spec.pseudo
        with FreePseudoSpecEnv(dict(row_17a), repo_store=store, max_turns=4) as nenv2:
            nenv2.reset()
            nenv2.step(
                format_tool_call(
                    "repo.edit",
                    {
                        "edits": [
                            {"file": "dst://spec.pseudo", "content": spec_pseudo.strip() + "\n"},
                            {"file": "dst://roundtrip.py", "content": "def run_case(payload):\n    return {'__wrong__': True}\n"},
                        ]
                    },
                )
            )
            nr2 = nenv2.step("Submit wrong roundtrip.")
            if not (nr2.done and not nr2.passed):
                raise RuntimeError(f"{tid}: 17A NEG wrong roundtrip unexpectedly PASSED: {nr2.metrics}")


def verify_17b_row(row_17b: Mapping[str, Any], src_files: Mapping[str, str]) -> None:
    """Verify View 17B (`opsd_desc_to_pseudo_train`): zero source leakage, OPSD teacher `<hidden_source>`, max_top_line<=2, GOLD/NEG."""
    tid = str(row_17b["id"])
    leak = audit_description_to_pseudo_row(row_17b)
    if not leak["passed"]:
        raise RuntimeError(f"{tid}: 17B student prompt failed zero-source-leakage audit: {leak}")
    if not is_description_to_pseudo_opsd_row(row_17b):
        raise RuntimeError(f"{tid}: 17B row not detected by is_description_to_pseudo_opsd_row")
    audit_teacher_ll_row(dict(row_17b), max_chars=6500, max_top_line=2)

    prefix = list(row_17b["messages"][:-1])
    tmsgs = build_description_to_pseudo_opsd_teacher_messages(prefix, row_17b)
    t_user = next(m["content"] for m in tmsgs if m["role"] == "user")
    s_user = next(m["content"] for m in prefix if m["role"] == "user")
    if "<hidden_source>" not in t_user or "<hidden_source>" in s_user:
        raise RuntimeError(f"{tid}: 17B OPSD teacher prompt missing <hidden_source> or leaked into student")

    # Extract spec.pseudo payload from assistant message and audit GOLD PASS & NEG REJECT
    asst_blocks = row_17b["messages"][-1]["content"]
    vis = "".join(b.get("text", "") for b in asst_blocks if isinstance(b, dict) and b.get("type") == "text")
    m = re.search(r'<write_file path="dst://spec\.pseudo">\n(.*?)\n</write_file>', vis, flags=re.DOTALL)
    if not m:
        raise RuntimeError(f"{tid}: 17B assistant missing <write_file path=\"dst://spec.pseudo\"> block")
    gold_pseudo = m.group(1)
    v = row_17b["verifier"]
    cfg = v["free_pseudo_contract"]
    g_res = audit_free_pseudo_artifact(
        gold_pseudo,
        v["source_fingerprints"],
        max_compression_ratio=cfg["max_compression_ratio"],
        max_line_copy_ratio=cfg["max_line_copy_ratio"],
        max_shingle_copy_ratio=cfg["max_shingle_copy_ratio"],
        min_bytes=cfg["min_bytes"],
        min_procedures=cfg["min_procedures"],
        min_behavior_clauses=cfg["min_behavior_clauses"],
        require_edge_cases=cfg["require_edge_cases"],
        required_contract_terms=cfg["required_contract_terms"],
    )
    if not g_res["passed"]:
        raise RuntimeError(f"{tid}: 17B GOLD spec.pseudo failed audit: {g_res}")
    # NEG: verbatim source dump or empty stub must be rejected
    n_res = audit_free_pseudo_artifact(
        "MODULE: stub\nCONTRACT: none\nPROCEDURE x:\n```python\n" + "\n".join(src_files.values())[:500] + "\n```",
        v["source_fingerprints"],
        max_compression_ratio=cfg["max_compression_ratio"],
        required_contract_terms=cfg["required_contract_terms"],
    )
    if n_res["passed"]:
        raise RuntimeError(f"{tid}: 17B NEG corrupted/fenced spec unexpectedly PASSED")


def verify_17c_single_row(row_17c: Mapping[str, Any], neg_obj: Mapping[str, Any]) -> None:
    """Verify View 17C-single via `dispatch_unified_verifier` GOLD PASS & NEG REJECT."""
    tid = str(row_17c["id"])
    for m in row_17c["messages"]:
        if m.get("role") == "tool_declare" or m.get("tool_calls"):
            raise RuntimeError(f"{tid}: 17C single row must not declare tools")
    gold_pred = str(row_17c["messages"][-1]["content"])
    if not dispatch_unified_verifier(dict(row_17c), gold_pred).get("passed"):
        raise RuntimeError(f"{tid}: 17C single GOLD failed dispatch_unified_verifier")
    neg_pred = f"```json\n{json.dumps(neg_obj, separators=(',', ':'), allow_nan=False)}\n```"
    if dispatch_unified_verifier(dict(row_17c), neg_pred).get("passed"):
        raise RuntimeError(f"{tid}: 17C single NEG unexpectedly PASSED dispatch_unified_verifier")


def _normalize_reactive_bridge_spec(bridge_spec: Mapping[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any], list[tuple[str, dict[str, Any]]]]:
    """Convert concise bridge spec into canonical `ReactiveHost` (`fs`, `db`, `responses`) schema with relative FS paths."""
    def _rel(p: str) -> str:
        return p.removeprefix("/workspace/").lstrip("/")

    prompt = str(bridge_spec["prompt"]).replace("/workspace/", "")
    raw_init = copy.deepcopy(bridge_spec["initial_world"])
    init_world: dict[str, Any] = {}
    if "fs" in raw_init:
        init_world["fs"] = {_rel(k): v for k, v in raw_init["fs"].items()}
    elif "files" in raw_init and raw_init["files"]:
        init_world["fs"] = {_rel(k): v for k, v in raw_init["files"].items()}
    if "db" in raw_init:
        init_world["db"] = raw_init["db"]
    elif "sqlite" in raw_init:
        sq = raw_init["sqlite"]
        init_world["db"] = {"schema_sql": sq.get("schema_sql") or sq.get("schema") or ""}
    if "responses" in raw_init:
        init_world["responses"] = raw_init["responses"]
    elif "http" in raw_init:
        resps = []
        for k, resp_obj in raw_init["http"].items():
            method, url = k.split(" ", 1)
            resps.append({"request": {"method": method, "url": url}, "response": resp_obj})
        init_world["responses"] = resps

    vis = copy.deepcopy(bridge_spec["visible_world"])
    if isinstance(vis.get("files"), list):
        vis["files"] = [_rel(str(p)) for p in vis["files"]]

    calls: list[tuple[str, dict[str, Any]]] = []
    for op, arg in bridge_spec["calls"]:
        a = copy.deepcopy(arg)
        if op.startswith("fs.") and isinstance(a.get("path"), str):
            a["path"] = _rel(a["path"])
        calls.append((op, a))
    return prompt, init_world, vis, calls


def build_and_verify_17c_bridge_row(
    *,
    row_id: str,
    split: str,
    pkg_name: str,
    spec_pseudo: str,
    bridge_spec: Mapping[str, Any],
    pf: Mapping[str, Any],
    prov: Mapping[str, Any],
) -> dict[str, Any]:
    """Build and live-verify a View 17C-bridge stateful `ReactiveSession` task executing `src://spec.pseudo` over real FS/SQLite/HTTP host effects + `context.handover`."""
    declared_tools = sorted(set(bridge_spec["declared_tools"]) | {"code.load", "context.handover"})
    prompt_norm, initial_world, visible_world, calls = _normalize_reactive_bridge_spec(bridge_spec)
    expected_return = copy.deepcopy(bridge_spec["expected_return"])
    neg_return = copy.deepcopy(bridge_spec.get("neg_return") or _make_neg_value(expected_return))
    handover_after_idx = int(bridge_spec.get("handover_after_idx", max(0, len(calls) // 2 - 1)))

    host = ReactiveHost(initial_world)
    expected_effects: list[dict[str, Any]] = []
    try:
        for idx, (op, arg) in enumerate(calls):
            res = host.call(op, copy.deepcopy(arg))
            status, value = res if isinstance(res, tuple) else ("fulfilled", res)
            if status != "fulfilled":
                raise RuntimeError(f"{row_id}: host call {idx} ({op}) rejected: {value}")
            expected_effects.append({
                "operation": op,
                "arguments": [copy.deepcopy(arg)],
                "result": copy.deepcopy(value),
            })
            host.advance_peer(operation=op)
        expected_final_world = host.snapshot()
    finally:
        host.close()

    # Mount ONLY `spec.pseudo` in `src://spec.pseudo` (NO original source code!)
    files = {"spec.pseudo": spec_pseudo.strip() + "\n"}
    task: dict[str, Any] = {
        "id": row_id,
        "language": FREE_PSEUDO_LANGUAGE,
        "worldMode": "reactive",
        "prompt": prompt_norm,
        "visibleWorld": visible_world,
        "files": files,
        "declaredTools": declared_tools,
        "initialWorld": initial_world,
        "expectedEffects": expected_effects,
        "expectedFinalWorld": expected_final_world,
        "expectedReturn": expected_return,
    }
    messages = verified_messages(task, "spec.pseudo")
    user_payload = json.loads(messages[2]["content"])
    if "context.handover" not in user_payload.get("operations", []):
        raise RuntimeError(f"{row_id}: context.handover missing from user operations")
    if not _messages_declare_tool(messages, "context.handover"):
        raise RuntimeError(f"{row_id}: context.handover missing from tool_declare")

    row: dict[str, Any] = {
        "id": row_id,
        "task_id": row_id,
        "split": split,
        "view": "17C_bridge",
        "track": TRACK_17C_BRIDGE,
        "operator": "pseudo_codebase_exec_bridge",
        "lineage": LINEAGE,
        "language": FREE_PSEUDO_LANGUAGE,
        **pf,
        "task": task,
        "metadata": {
            **pf,
            "view": "17C_bridge",
            "handover_enabled": True,
            "handover_verified": True,
            "effect_count": len(expected_effects),
            "upstream_source_files": prov["upstream_source_files"],
            "temp_clone_mib": prov["temp_clone_mib"],
        },
        "messages": messages,
    }
    verify_17c_bridge_row(row, handover_after_idx=handover_after_idx, neg_return=neg_return)
    return row


def verify_17c_bridge_row(
    row: Mapping[str, Any],
    *,
    handover_after_idx: int = 0,
    neg_return: Any = None,
) -> None:
    """Verify View 17C-bridge in live `ReactiveSession`: GOLD plain + GOLD with `context.handover` PASS, NEG REJECT."""
    tid = str(row["id"])
    task = row["task"]
    if list(task.get("files", {}).keys()) != ["spec.pseudo"]:
        raise RuntimeError(f"{tid}: 17C-bridge must mount ONLY spec.pseudo, got {list(task.get('files', {}).keys())}")

    # 1. Replay gold recorded messages
    sess = ReactiveSession(task)
    try:
        fin = None
        for msg in row["messages"]:
            if msg.get("role") == "assistant":
                fin = sess.step(msg)
        if not (fin and fin["done"] and fin["grade"]["success"]):
            raise RuntimeError(f"{tid}: 17C-bridge GOLD replay failed: {fin}")
    finally:
        sess.close()

    # 2. Replay with explicit context.handover compaction
    hsess = ReactiveSession(task)
    try:
        r_load = hsess.step(tool_call_msg("h_load", "code.load", {"path": "src://spec.pseudo"}))
        if r_load["done"]:
            raise RuntimeError(f"{tid}: 17C-bridge handover code.load failed")
        effs = task["expectedEffects"]
        ho_idx = min(max(0, handover_after_idx), max(0, len(effs) - 1))
        for i, eff in enumerate(effs):
            out = hsess.step(tool_call_msg(f"h_{i}", eff["operation"], eff["arguments"][0]))
            if out["done"]:
                raise RuntimeError(f"{tid}: 17C-bridge handover failed at effect {i}: {out['grade']}")
            if i == ho_idx:
                r_ho = hsess.step(
                    tool_call_msg(
                        "h_ho",
                        "context.handover",
                        {
                            "state": f"Completed {i + 1}/{len(effs)} host effects for {tid}.",
                            "load": [{"path": "src://spec.pseudo", "mode": "file"}],
                            "drop_previous_code": True,
                        },
                    )
                )
                if r_ho["done"] or not r_ho.get("compacted") or r_ho.get("handoverCount") != 1:
                    raise RuntimeError(f"{tid}: 17C-bridge context.handover failed: {r_ho}")
        r_fin = hsess.step(complete_msg(task["expectedReturn"]))
        if not (r_fin["done"] and r_fin["grade"]["success"] and r_fin["grade"]["handoverCount"] == 1):
            raise RuntimeError(f"{tid}: 17C-bridge handover GOLD completion failed: {r_fin['grade']}")
    finally:
        hsess.close()

    # 3. NEG control: wrong return value rejected
    nsess = ReactiveSession(task)
    try:
        nsess.step(tool_call_msg("n_load", "code.load", {"path": "src://spec.pseudo"}))
        nr = nsess.step(complete_msg(neg_return if neg_return is not None else {"__wrong__": True}))
        if not (nr["done"] and not nr["grade"]["success"]):
            raise RuntimeError(f"{tid}: 17C-bridge NEG unexpectedly PASSED: {nr}")
    finally:
        nsess.close()


def verify_17d_row(
    row_17d: Mapping[str, Any],
    spec_pseudo: str,
    src_files: Mapping[str, str],
) -> None:
    """Verify View 17D (`description_to_pseudo_to_exec`): zero source leakage + offline GOLD/NEG + dual-arm neural GOLD/NEG."""
    tid = str(row_17d["id"])
    leak = audit_description_to_pseudo_row(row_17d)
    if not leak["passed"]:
        raise RuntimeError(f"{tid}: 17D failed zero-source-leakage audit: {leak}")
    if not is_description_to_pseudo_opsd_row(row_17d):
        raise RuntimeError(f"{tid}: 17D not recognized as hidden-source OPSD row")

    all_cases = [*(row_17d["verifier"]["public_cases"]), *(row_17d["verifier"]["private_cases"])]

    from tinker_multimodal.encoder_downstream import package_inputs

    # Build deterministic mock dual-arm Futamura executors matching exact native ground-truth observables
    obs_by_input: dict[str, str] = {}
    for c in all_cases:
        fx_key = json.dumps(package_inputs(c["fixture"]), ensure_ascii=True, separators=(",", ":"))
        obs_by_input[fx_key] = json.dumps(c["observable"], separators=(",", ":"), allow_nan=False)

    def _mock_sampler(role_name: str, *, force_wrong: bool = False):
        def _sample(prompt_text: str) -> ExecutorReply:
            if force_wrong:
                return ExecutorReply(
                    json.dumps({"calls": [{"return": {"__wrong__": True}}], "world": [], "root_mode": 448}),
                    input_tokens=120,
                    output_tokens=20,
                    status="ok",
                )
            for fx_key, obs_json in obs_by_input.items():
                if fx_key in prompt_text:
                    out_toks = 16 if FREE_PSEUDO_LANGUAGE in prompt_text else 34
                    return ExecutorReply(obs_json, input_tokens=120, output_tokens=out_toks, status="ok")
            return ExecutorReply(
                json.dumps({"calls": [{"return": None}], "world": [], "root_mode": 448}),
                input_tokens=120,
                output_tokens=16,
                status="ok",
            )
        return (role_name, _sample)

    with tempfile.TemporaryDirectory(prefix="w17d_ver_") as td:
        store = Path(td) / "store"
        # 1. Offline deterministic GOLD PASS
        with FreePseudoSpecEnv(dict(row_17d), repo_store=store, max_turns=4) as env:
            env.reset()
            r1 = env.step(
                format_tool_call(
                    "repo.edit",
                    {"edits": [{"file": "dst://spec.pseudo", "content": spec_pseudo.strip() + "\n"}]},
                )
            )
            if r1.done or not (r1.tool_result or {}).get("ok"):
                raise RuntimeError(f"{tid}: 17D offline GOLD edit failed: {r1.tool_result}")
            r2 = env.step("Submit dst://spec.pseudo.")
            if not (r2.done and r2.passed and (r2.metrics or {}).get("verification_mode") == "offline_deterministic"):
                raise RuntimeError(f"{tid}: 17D offline GOLD failed: {r2.metrics}")

        # 2. Offline deterministic NEG REJECT (missing contract terms / empty / verbatim code)
        for neg_label, neg_text in (
            ("empty_stub", "MODULE: stub\nCONTRACT: empty\nPROCEDURE noop:\n  RETURN null.\n"),
            ("verbatim_src", "MODULE: bad\nCONTRACT: raw\nPROCEDURE run:\n" + "\n".join(src_files.values())),
        ):
            with FreePseudoSpecEnv(dict(row_17d), repo_store=store, max_turns=4) as nenv:
                nenv.reset()
                nenv.step(
                    format_tool_call(
                        "repo.edit",
                        {"edits": [{"file": "dst://spec.pseudo", "content": neg_text}]},
                    )
                )
                nr = nenv.step("Submit negative spec.")
                if not (nr.done and not nr.passed):
                    raise RuntimeError(f"{tid}: 17D offline NEG ({neg_label}) unexpectedly PASSED: {nr.metrics}")

        # 3. Neural dual-arm FreeEvaluator GOLD PASS
        with FreePseudoSpecEnv(
            dict(row_17d),
            repo_store=store,
            max_turns=4,
            neural_executor=_mock_sampler("mock-futamura-exec-v1"),
            neural_anchor=_mock_sampler("mock-futamura-anchor-v1"),
        ) as eenv:
            eenv.reset()
            eenv.step(
                format_tool_call(
                    "repo.edit",
                    {"edits": [{"file": "dst://spec.pseudo", "content": spec_pseudo.strip() + "\n"}]},
                )
            )
            er = eenv.step("Submit dst://spec.pseudo for Futamura neural execution.")
            if not (
                er.done
                and er.passed
                and (er.metrics or {}).get("verification_mode") == "neural_e2e"
                and (er.metrics or {}).get("verified_cases") == len(all_cases)
            ):
                raise RuntimeError(f"{tid}: 17D neural E2E GOLD failed: {er.metrics}")

        # 4. Neural dual-arm NEG REJECT (anchor semantic mismatch)
        with FreePseudoSpecEnv(
            dict(row_17d),
            repo_store=store,
            max_turns=4,
            neural_executor=_mock_sampler("mock-futamura-exec-v1"),
            neural_anchor=_mock_sampler("mock-futamura-anchor-v1", force_wrong=True),
        ) as nenv3:
            nenv3.reset()
            nenv3.step(
                format_tool_call(
                    "repo.edit",
                    {"edits": [{"file": "dst://spec.pseudo", "content": spec_pseudo.strip() + "\n"}]},
                )
            )
            nr3 = nenv3.step("Submit dst://spec.pseudo.")
            if not (nr3.done and not nr3.passed):
                raise RuntimeError(f"{tid}: 17D neural E2E NEG mismatch unexpectedly PASSED: {nr3.metrics}")
