#!/usr/bin/env python3
"""Wave 27D: Broadened Deep Multi-File Formal Verification Harness (Lean 4 & Dafny 4).

Upgrades over Wave 22C / Wave 26C:
  1. Dafny 4 multi-file `include "..."` + `dfyconfig.toml` module resolution:
     - Indexes full repository `.dfy` files (up to 250KB for read-only helpers) so relative
       `include "../..."` dependencies never break on large helper modules.
     - Supports `dfyconfig.toml` projects via minimal bundled `dfyconfig.toml` +
       `--filter-position=<target>` verification, plus auto-detection of `--standard-libraries`,
       `--function-syntax:3`, `--type-system-refresh`, `--general-traits=datatype`, and
       `--general-newtypes`.
     - Broadened declaration extractor capturing `lemma`, `ghost lemma`, `twostate lemma`,
       `least/greatest lemma`, `method`, `ghost method`, `static method/lemma`, `constructor`,
       `function`, `opaque function`, `predicate`, `opaque predicate`, plus `calc`, `decreases`,
       `modifies`, `reads`, datatype/loop `invariant`, `forall ... ensures`, and `assert ... by`.
  2. Lean 4.36 multi-module & `module` system support:
     - Auto-discovers package roots from `lakefile.toml`/`lakefile.lean` (`srcDir`) and standard
       project layouts (`src/`, `lib/`, `Lean/`, `lean/`, `formal/`, `ExArray/lean/`, etc.).
     - Parses full Lean 4.36 import syntax (`public import`, `private import`, `meta import`,
       `import all`) and compiles transitive `.olean` + `.olean.server` + `.olean.private` +
       `.ir` artifacts with `--root=<owning_root>` and content-addressed disk caching.
     - Extracts both `:= ...` proofs AND equation-compiler pattern-matching proofs (`| ... => ...`),
       prioritizing multi-lemma dependency chains (`induction`, `cases`, `rcases`, `have`, `calc`,
       `rw`, `simp`, `omega`, `decide`, `ext`, `funext`).
  3. Substantial multi-line proof corruptions (`>= 4` changed lines, targeting 5–25 lines).
  4. Strict 0-overlap programmatic verification against ALL existing eval benchmarks under `runs/`,
     plus de-duplication against prior Wave 22C / Wave 26C train tasks.
  5. Deterministic native verifier entrypoint: `verify_wave27d_prediction(row, pred_text=None)`.

Outputs:
  - `runs/wave27d-deep-formal/train.jsonl` (~160–176 rows: ~85–90 Dafny 4 + ~75–86 Lean 4)
  - `runs/wave27d-deep-formal/eval.jsonl`  (30 strictly repo-disjoint rows: 15 Dafny 4 + 15 Lean 4)
  - `runs/wave27d-deep-formal/audit.json`
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
from datetime import datetime, timezone
import difflib
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import wave22c_formal_native as w22c  # noqa: E402
from wave17a_oss_lib import detect_license, json_compact, sha256_text  # noqa: E402

OSS_ROOT = Path("/tmp/wave27d_oss_formal")
OUT_DIR = _REPO_ROOT / "runs" / "wave27d-deep-formal"
TRAIN_OUT_PATH = OUT_DIR / "train.jsonl"
EVAL_OUT_PATH = OUT_DIR / "eval.jsonl"
AUDIT_OUT_PATH = OUT_DIR / "audit.json"

_LEAN_IMPORT_RE = re.compile(
    r"^\s*(?:(?:public|private|meta)\s+)*import\s+(?:all\s+)?([A-Za-z_][A-Za-z0-9_.']*)\b"
)
_DAFNY_INCLUDE_RE = re.compile(r'^\s*include\s+"([^"]+)"', re.M)
_DAFNY_IMPORT_RE = re.compile(
    r"^\s*import\s+(?:opened\s+)?(?:[A-Za-z_][A-Za-z0-9_']*\s*=\s*)?([A-Za-z_][A-Za-z0-9_']*)\b",
    re.M,
)
_DAFNY_MODULE_DECL_RE = re.compile(
    r"^\s*(?:abstract\s+|replaceable\s+)?module\s+(?:\{:[^}]*\}\s*)*([A-Za-z_][A-Za-z0-9_']*)\b",
    re.M,
)
_CODE_FENCE_RE = re.compile(r"```(?:lean4?|dafny)?\s*\n(.*?)```", re.S)


# ---------------------------------------------------------------------------
# Repo rosters (strictly disjoint from ALL existing eval benchmarks & train/eval)
# ---------------------------------------------------------------------------

DAFNY_TRAIN_ROSTER: list[dict[str, Any]] = [
    {"repo": "dafny-lang/libraries", "quota": 20, "max_per_file": 3},
    {"repo": "monadius/dafny_examples", "quota": 16, "max_per_file": 3},
    {"repo": "wiegerw/minimax", "quota": 16, "max_per_file": 3},
    {"repo": "mit-pdos/daisy-nfsd", "quota": 16, "max_per_file": 3},
    {"repo": "dafny-lang/Dafny-VMC", "quota": 16, "max_per_file": 3},
    {"repo": "eniac/causalmesh", "quota": 12, "max_per_file": 3},
    {"repo": "dafny-lang/b3", "quota": 10, "max_per_file": 3},
    {"repo": "Consensys/dafny-sc-fmics", "quota": 10, "max_per_file": 3},
    {"repo": "franck44/evm-dis", "quota": 10, "max_per_file": 2},
    {"repo": "Consensys-inc-archive/qbft-formal-spec-and-verification", "quota": 8, "max_per_file": 2},
    {"repo": "Consensys/distributed-validator-formal-specs-and-verification", "quota": 8, "max_per_file": 2},
    {"repo": "stefanzetzsche/dafny-well-behaved-coalgebraic-semantics", "quota": 6, "max_per_file": 3},
    {"repo": "lemmy/lets-prove-blocking-queue", "quota": 4, "max_per_file": 4},
    {"repo": "RustanLeino/compiler-tutorial", "quota": 6, "max_per_file": 2},
    {"repo": "franck44/dafny-cetus-math-256", "quota": 4, "max_per_file": 2},
]

DAFNY_EVAL_ROSTER: list[dict[str, Any]] = [
    {"repo": "jorge-jbs/adt-verification-dafny", "quota": 3, "max_per_file": 2},
    {"repo": "uuverifiers/e-voting", "quota": 3, "max_per_file": 2},
    {"repo": "joaopascoalfariafeup/DafnyProjects", "quota": 3, "max_per_file": 1},
    {"repo": "Dargones/DafnyMPI", "quota": 2, "max_per_file": 1},
    {"repo": "ChuyueSun/Clover", "quota": 2, "max_per_file": 1},
    {"repo": "tchajed/dafny-syntax-tutorial", "quota": 2, "max_per_file": 1},
    {"repo": "masecla22/DafnyProofs", "quota": 1, "max_per_file": 1},
]

LEAN_TRAIN_ROSTER: list[dict[str, Any]] = [
    {"repo": "ethereum/EthLib", "quota": 18, "max_per_file": 2},
    {"repo": "opencompl/veir", "quota": 16, "max_per_file": 2},
    {"repo": "Verilean/sparkle", "quota": 14, "max_per_file": 2},
    {"repo": "lfglabs-dev/verity", "quota": 12, "max_per_file": 2},
    {"repo": "kim-em/lean-zip", "quota": 12, "max_per_file": 2},
    {"repo": "paulbutcher/lean-json", "quota": 10, "max_per_file": 3},
    {"repo": "paulbutcher/lean-cbor", "quota": 8, "max_per_file": 3},
    {"repo": "NethermindEth/LeanCIL", "quota": 10, "max_per_file": 2},
    {"repo": "leanprover/lean4", "quota": 16, "max_per_file": 2},
    {"repo": "fgdorais/lean4-parseit", "quota": 4, "max_per_file": 2},
    {"repo": "leanprover/theorem_proving_in_lean4", "quota": 6, "max_per_file": 2},
]

LEAN_EVAL_ROSTER: list[dict[str, Any]] = [
    {"repo": "Volland/rdf-lean", "quota": 4, "max_per_file": 2},
    {"repo": "lean-ja/lean-by-example", "quota": 4, "max_per_file": 2},
    {"repo": "josevalim/lynx", "quota": 3, "max_per_file": 2},
    {"repo": "charlielidbury/ochre", "quota": 3, "max_per_file": 2},
    {"repo": "leanprover/verso", "quota": 3, "max_per_file": 2},
    {"repo": "sunblaze-ucb/vero", "quota": 2, "max_per_file": 2},
]


# ---------------------------------------------------------------------------
# Overlap & prior-train deduplication helpers
# ---------------------------------------------------------------------------

def get_git_commit(repo_dir: Path) -> str:
    try:
        cp = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if cp.returncode == 0:
            return cp.stdout.strip()
    except Exception:
        pass
    return ""


def load_all_existing_eval_repos_and_files() -> tuple[set[str], set[tuple[str, str]], list[str]]:
    """Scan ALL existing eval/benchmark JSONLs under `runs/` (excluding our own wave27d output)."""
    repos: set[str] = set()
    repo_files: set[tuple[str, str]] = set()
    scanned: list[str] = []

    patterns = [
        str(_REPO_ROOT / "runs" / "*bench*" / "*.jsonl"),
        str(_REPO_ROOT / "runs" / "*eval*" / "*.jsonl"),
        str(_REPO_ROOT / "runs" / "*" / "eval*.jsonl"),
    ]
    seen_paths: set[str] = set()
    for pat in patterns:
        for p in sorted(glob.glob(pat)):
            ap = os.path.abspath(p)
            if ap in seen_paths:
                continue
            seen_paths.add(ap)
            if "wave27d-deep-formal" in ap:
                continue
            base = os.path.basename(p).lower()
            if any(tok in base for tok in ("pred", "score", "result", "smoke")):
                continue
            scanned.append(os.path.relpath(ap, str(_REPO_ROOT)))
            try:
                with open(p, "r", encoding="utf-8") as fh:
                    for line in fh:
                        s = line.strip()
                        if not s:
                            continue
                        r = json.loads(s)
                        m = r.get("metadata") or {}
                        t = r.get("task") or {}
                        repo_val = None
                        for k in ("oss_repo", "repo", "sourceRepo"):
                            v = m.get(k) or r.get(k)
                            if isinstance(v, str) and "/" in v:
                                repo_val = v.strip().lower()
                                repos.add(repo_val)
                                break
                        tf = m.get("targetFile") or t.get("targetFile")
                        if repo_val and tf:
                            repo_files.add((repo_val, str(tf)))
                        for of in (m.get("oss_files") or []):
                            if repo_val and isinstance(of, str):
                                repo_files.add((repo_val, of))
            except Exception:
                continue
    return repos, repo_files, scanned


def load_prior_formal_train_keys() -> set[tuple[str, str, str]]:
    """Load `(repo_lower, targetFile, declKey)` from Wave 22C / Wave 26C train to avoid exact duplicates."""
    keys: set[tuple[str, str, str]] = set()
    for rel_p in (
        "runs/wave22c-formal-native/train.jsonl",
        "runs/wave26c-hairy-sql-jq-formal/train.jsonl",
    ):
        p = _REPO_ROOT / rel_p
        if not p.is_file():
            continue
        try:
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    r = json.loads(s)
                    if r.get("language") not in ("dafny", "lean"):
                        continue
                    m = r.get("metadata") or {}
                    t = r.get("task") or {}
                    repo = str(m.get("oss_repo") or "").lower()
                    tf = str(m.get("targetFile") or t.get("targetFile") or "")
                    dnames = m.get("declNames") or ([m.get("declName")] if m.get("declName") else [])
                    if repo and tf:
                        for dn in dnames:
                            if dn:
                                keys.add((repo, tf, str(dn)))
                        if dnames:
                            keys.add((repo, tf, "+".join(str(x) for x in dnames)))
        except Exception:
            continue
    return keys


# ---------------------------------------------------------------------------
# Diff stats & cheat detection
# ---------------------------------------------------------------------------

def compute_diff_stats(broken_src: str, gold_src: str) -> dict[str, int]:
    diff = list(difflib.unified_diff(
        broken_src.splitlines(),
        gold_src.splitlines(),
        lineterm="",
        n=0,
    ))
    added = 0
    removed = 0
    for ln in diff:
        if ln.startswith("+++") or ln.startswith("---") or ln.startswith("@@"):
            continue
        if ln.startswith("+") and ln[1:].strip():
            added += 1
        elif ln.startswith("-") and ln[1:].strip():
            removed += 1
    return {
        "addedLines": added,
        "removedLines": removed,
        "changedLines": max(added, removed),
        "totalDiffLines": added + removed,
    }


def detect_dafny_cheats_v2(src: str) -> str | None:
    base = w22c.detect_dafny_cheats(src)
    if base:
        return base
    stripped = w22c.strip_dafny_comments_and_strings(src)
    if re.search(r"\{:\s*only\s*\}", stripped):
        return "forbidden Dafny construct: {:only}"
    return None


def detect_lean_cheats_v2(src: str, compiler_diag: str = "") -> str | None:
    return w22c.detect_lean_cheats(src, compiler_diag)


# ---------------------------------------------------------------------------
# Upgraded Native Lean 4.36 & Dafny 4.11 Compilers
# ---------------------------------------------------------------------------

def _sanitize_diag(raw: str, root: Path) -> str:
    s = raw.replace(str(root) + "/", "").replace(str(root), ".")
    lines = [ln.rstrip() for ln in s.splitlines() if ln.strip()]
    return "\n".join(lines).strip()


def discover_lean_search_roots(files: dict[str, str], repo_dir: Path | None = None) -> list[str]:
    roots: list[str] = [""]
    if repo_dir is not None:
        for lf_name in ("lakefile.toml", "lakefile.lean"):
            lfp = repo_dir / lf_name
            if lfp.is_file():
                try:
                    txt = lfp.read_text(encoding="utf-8", errors="ignore")
                    for m in re.finditer(r'srcDir\s*[:=]+\s*"([^"]+)"', txt):
                        sd = m.group(1).strip().strip("/")
                        if sd and sd != "." and sd not in roots:
                            roots.append(sd)
                except Exception:
                    pass
    for cand in (
        "src",
        "lib",
        "Lean",
        "lean",
        "formal",
        "ExArray/lean",
        "src/verso",
        "src/verso-util",
        "src/multi-verso",
        "vendor",
    ):
        pref = cand + "/"
        if cand not in roots and any(rel.startswith(pref) for rel in files):
            roots.append(cand)
    return roots


def _lean_mod_map(files: dict[str, str], search_roots: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Return `(mod_to_rel, rel_to_root)` for all `.lean` files under `search_roots`."""
    # Prefer more specific (longer) roots first when resolving owning root
    roots_spec = sorted(search_roots, key=lambda r: (-len(r), r))
    mod_to_rel: dict[str, str] = {}
    rel_to_root: dict[str, str] = {}
    for rel in sorted(files):
        if not rel.endswith(".lean"):
            continue
        owner = ""
        for rt in roots_spec:
            if not rt:
                continue
            pref = rt + "/"
            if rel.startswith(pref):
                owner = rt
                break
        rel_to_root[rel] = owner
        sub = rel[len(owner) + 1 :] if owner else rel
        mod = sub[:-5].replace("/", ".")
        mod_to_rel.setdefault(mod, rel)
        # Also register root-relative module name as fallback
        top_mod = rel[:-5].replace("/", ".")
        mod_to_rel.setdefault(top_mod, rel)
    return mod_to_rel, rel_to_root


def topo_sort_lean_deps_v2(
    files: dict[str, str],
    target_rel: str,
    search_roots: list[str],
) -> tuple[list[str], list[str], dict[str, str]]:
    """Return `(ordered_deps, unresolved_external_imports, rel_to_root)`."""
    mod_to_rel, rel_to_root = _lean_mod_map(files, search_roots)
    vis: set[str] = set()
    in_stack: set[str] = set()
    order: list[str] = []
    unresolved: list[str] = []

    def dfs(u: str) -> None:
        if u in vis or u in in_stack or u not in files:
            return
        in_stack.add(u)
        for ln in files[u].splitlines():
            m = _LEAN_IMPORT_RE.match(ln)
            if not m:
                continue
            imp = m.group(1)
            top = imp.split(".")[0]
            dep_rel = mod_to_rel.get(imp)
            if dep_rel and dep_rel != u:
                dfs(dep_rel)
            elif top not in ("Init", "Std", "Lean", "Lake"):
                if imp not in unresolved:
                    unresolved.append(imp)
        in_stack.remove(u)
        vis.add(u)
        order.append(u)

    dfs(target_rel)
    return [u for u in order if u != target_rel], unresolved, rel_to_root


def run_lean_check_v2(
    files: dict[str, str],
    target_rel: str,
    *,
    search_roots: list[str] | None = None,
    timeout_s: float = 35.0,
    use_olean_cache: bool = True,
) -> tuple[bool, str]:
    """Compile transitive Lean 4.36 dependencies (including `module` system) and typecheck `target_rel`."""
    lean_bin = w22c.resolve_lean_bin()
    roots = list(search_roots) if search_roots is not None else discover_lean_search_roots(files)
    if "" not in roots:
        roots.insert(0, "")
    deps, _, rel_to_root = topo_sort_lean_deps_v2(files, target_rel, roots)

    with tempfile.TemporaryDirectory(prefix="w27d-lean-") as td:
        root = Path(td)
        for rel, content in sorted(files.items()):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        lean_path_entries: list[str] = []
        for rt in roots:
            rp = (root / rt) if rt else root
            if rp.is_dir():
                s = str(rp)
                if s not in lean_path_entries:
                    lean_path_entries.append(s)

        env = {
            **os.environ,
            "LEAN_PATH": ":".join(lean_path_entries),
            "OMP_NUM_THREADS": "1",
        }

        cache_dir: Path | None = None
        deps_to_compile = deps
        if use_olean_cache and deps:
            payload = json_compact({
                "bin": lean_bin,
                "roots": roots,
                "deps": [(d, files[d]) for d in deps],
            })
            ckey = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
            cache_dir = Path(tempfile.gettempdir()) / "w27d-olean-cache-v1" / ckey
            if (cache_dir / ".ready").is_file():
                try:
                    for art in cache_dir.rglob("*"):
                        if art.is_file() and art.name != ".ready":
                            dst = root / art.relative_to(cache_dir)
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(art, dst)
                    deps_to_compile = []
                except Exception:
                    deps_to_compile = deps

        for dep_rel in deps_to_compile:
            dep_src = root / dep_rel
            ol_p = root / (dep_rel[:-5] + ".olean")
            ol_p.parent.mkdir(parents=True, exist_ok=True)
            owner = rel_to_root.get(dep_rel, "")
            owner_dir = (root / owner) if owner else root
            cmd = [lean_bin, f"--root={owner_dir}", "-o", str(ol_p), str(dep_src)]
            try:
                cp = subprocess.run(
                    cmd,
                    cwd=str(owner_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return False, f"timeout compiling dependency {dep_rel}"
            if cp.returncode != 0:
                return False, _sanitize_diag(cp.stdout + "\n" + cp.stderr, root)

        if cache_dir is not None and deps_to_compile and not (cache_dir / ".ready").is_file():
            try:
                tmp_cache = cache_dir.with_name(cache_dir.name + f".tmp-{os.getpid()}")
                tmp_cache.mkdir(parents=True, exist_ok=True)
                for art in root.rglob("*"):
                    if art.is_file() and (
                        ".olean" in art.name or art.name.endswith(".ir") or art.name.endswith(".ir.sig")
                    ):
                        dst_art = tmp_cache / art.relative_to(root)
                        dst_art.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(art, dst_art)
                (tmp_cache / ".ready").write_text("ok\n", encoding="utf-8")
                if not cache_dir.exists():
                    try:
                        tmp_cache.rename(cache_dir)
                    except OSError:
                        shutil.rmtree(tmp_cache, ignore_errors=True)
                else:
                    shutil.rmtree(tmp_cache, ignore_errors=True)
            except Exception:
                pass

        t_owner = rel_to_root.get(target_rel, "")
        t_owner_dir = (root / t_owner) if t_owner else root
        try:
            cp = subprocess.run(
                [lean_bin, f"--root={t_owner_dir}", str(root / target_rel)],
                cwd=str(t_owner_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout typechecking {target_rel}"

        diag = _sanitize_diag(cp.stdout + "\n" + cp.stderr, root)
        if "uses 'sorry'" in diag or "warning: declaration uses 'sorry'" in diag:
            return False, diag
        return cp.returncode == 0, diag


def run_dafny_verify_v2(
    files: dict[str, str],
    target_rel: str,
    *,
    dafny_flags: list[str] | None = None,
    dfyconfig_rel: str | None = None,
    verif_time_limit_s: int = 18,
    timeout_s: float = 40.0,
) -> tuple[bool, str]:
    """Run native `dafny verify` with bundled `include` / `dfyconfig.toml` dependencies."""
    dafny_bin = w22c.resolve_dafny_bin()
    flags = list(dafny_flags or [])
    combined = "\n".join(v for k, v in files.items() if k.endswith(".dfy"))
    if "--standard-libraries" not in flags and re.search(r"\bimport\s+(?:opened\s+)?Std\.|\bStd\.", combined):
        flags.append("--standard-libraries")

    with tempfile.TemporaryDirectory(prefix="w27d-dfy-") as td:
        root = Path(td)
        for rel, content in sorted(files.items()):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        cmd = [
            dafny_bin,
            "verify",
            "--allow-warnings",
            f"--verification-time-limit={verif_time_limit_s}",
            *flags,
        ]
        if dfyconfig_rel and (root / dfyconfig_rel).is_file():
            cmd.extend([f"--filter-position={root / target_rel}", str(root / dfyconfig_rel)])
        else:
            cmd.append(str(root / target_rel))

        env = {**os.environ, "OMP_NUM_THREADS": "1"}
        try:
            cp = subprocess.run(
                cmd,
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout verifying {target_rel}"

        diag = _sanitize_diag(cp.stdout + "\n" + cp.stderr, root)
        if cp.returncode == 0 and dfyconfig_rel and "0 verified, 0 errors" in diag:
            return False, "filter-position matched 0 verification obligations:\n" + diag
        return cp.returncode == 0, diag


# ---------------------------------------------------------------------------
# Multi-file Dafny context resolution (`include "..."` + `dfyconfig.toml`)
# ---------------------------------------------------------------------------

def _parse_dfyconfig_options(repo_dir: Path) -> tuple[list[str], list[str]]:
    """Extract safe CLI flags and raw option lines from repo's `dfyconfig.toml` if present."""
    flags: list[str] = []
    toml_opts: list[str] = []
    cfgs = sorted(repo_dir.rglob("dfyconfig.toml"), key=lambda p: (len(p.parts), str(p)))
    if not cfgs:
        return flags, toml_opts
    txt = cfgs[0].read_text(encoding="utf-8", errors="ignore")
    in_opts = False
    for ln in txt.splitlines():
        s = ln.strip()
        if s.startswith("["):
            in_opts = s == "[options]"
            continue
        if in_opts and s and not s.startswith("#") and "=" in s:
            key, val = [x.strip() for x in s.split("=", 1)]
            if key in (
                "standard-libraries",
                "type-system-refresh",
                "general-traits",
                "general-newtypes",
                "enforce-determinism",
                "function-syntax",
                "unicode-char",
            ):
                toml_opts.append(f"{key} = {val}")
                if val == "true":
                    flags.append(f"--{key}")
                elif val == "false":
                    flags.append(f"--{key}=false")
                else:
                    flags.append(f"--{key}={val.strip('\"')}")
    return flags, toml_opts


def select_dafny_context_v2(
    all_files: dict[str, str],
    target_rel: str,
    repo_dir: Path,
) -> tuple[dict[str, str], list[str], str | None, bool]:
    """Resolve Dafny multi-file context via `include "..."` or `dfyconfig.toml` module imports.

    Returns `(context_files, dafny_flags, dfyconfig_rel, ok)`.
    """
    repo_flags, toml_opts = _parse_dfyconfig_options(repo_dir)
    target_src = all_files[target_rel]
    has_includes = bool(_DAFNY_INCLUDE_RE.search(target_src))

    # Mode A: explicit `include "..."` resolution
    if has_includes:
        keep: dict[str, str] = {}
        visited: set[str] = set()
        missing = False

        def visit_inc(rel: str) -> None:
            nonlocal missing
            if rel in visited:
                return
            if rel not in all_files:
                missing = True
                return
            visited.add(rel)
            base_dir = Path(rel).parent
            for inc in _DAFNY_INCLUDE_RE.findall(all_files[rel]):
                cand = os.path.normpath(str(base_dir / inc)).replace("\\", "/")
                if cand.startswith("./"):
                    cand = cand[2:]
                if cand.startswith("../"):
                    missing = True
                    continue
                if cand in all_files:
                    visit_inc(cand)
                else:
                    matched = False
                    for k in all_files:
                        if k == inc or k.endswith("/" + inc):
                            visit_inc(k)
                            matched = True
                            break
                    if not matched:
                        missing = True
            keep[rel] = all_files[rel]

        visit_inc(target_rel)
        if missing:
            return {}, [], None, False

        flags = list(repo_flags)
        combined = "\n".join(keep.values())
        if re.search(r"\b(?:function|predicate)\s+method\b", combined):
            if not any(f.startswith("--function-syntax") for f in flags):
                flags.append("--function-syntax:3")
        return keep, flags, None, True

    # Mode B: `dfyconfig.toml` module-import resolution (when target imports sibling modules)
    imports = set(_DAFNY_IMPORT_RE.findall(target_src)) - {"Std"}
    if imports and toml_opts or (imports and any(repo_dir.rglob("dfyconfig.toml"))):
        mod_to_rels: dict[str, list[str]] = {}
        for rel, src in all_files.items():
            for m in _DAFNY_MODULE_DECL_RE.findall(src):
                mod_to_rels.setdefault(m, []).append(rel)

        keep = {}
        visited = set()

        def visit_mod(rel: str) -> None:
            if rel in visited or rel not in all_files:
                return
            visited.add(rel)
            for imp in _DAFNY_IMPORT_RE.findall(all_files[rel]):
                if imp == "Std":
                    continue
                for dep_rel in mod_to_rels.get(imp, ()):
                    if dep_rel != rel:
                        visit_mod(dep_rel)
            keep[rel] = all_files[rel]

        visit_mod(target_rel)
        if len(keep) > 1:
            inc_list = ", ".join(f'"{k}"' for k in sorted(keep))
            cfg_lines = [f"includes = [{inc_list}]"]
            if toml_opts:
                cfg_lines.append("")
                cfg_lines.append("[options]")
                cfg_lines.extend(toml_opts)
            keep["dfyconfig.toml"] = "\n".join(cfg_lines) + "\n"
            return keep, [], "dfyconfig.toml", True

    # Mode C: single standalone `.dfy` file
    flags = list(repo_flags)
    if re.search(r"\b(?:function|predicate)\s+method\b", target_src):
        if not any(f.startswith("--function-syntax") for f in flags):
            flags.append("--function-syntax:3")
    return {target_rel: target_src}, flags, None, True


# ---------------------------------------------------------------------------
# Broadened Dafny 4 & Lean 4 Declaration Extraction
# ---------------------------------------------------------------------------

_DAFNY_DECL_V2_RE = re.compile(
    r"^([ \t]*)"
    r"(?:(?:static|ghost|twostate|least|greatest|opaque|private|protected)\s+)*"
    r"(lemma|method|function|predicate|constructor)"
    r"(?:\s+method)?"
    r"(?:\s*\{:[^}]*\})*"
    r"\s+([A-Za-z_][A-Za-z0-9_']*)\b"
)


def extract_dafny_decls_v2(src: str) -> list[dict[str, Any]]:
    """Broadened Dafny 4 declaration extractor supporting all lemma/method/function variants."""
    decls: list[dict[str, Any]] = []
    lines = src.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)
    n = len(src)

    def skip_cs(idx: int) -> int | None:
        if idx + 1 < n and src[idx : idx + 2] == "//":
            j = src.find("\n", idx)
            return n if j < 0 else j + 1
        if idx + 1 < n and src[idx : idx + 2] == "/*":
            j = src.find("*/", idx + 2)
            return n if j < 0 else j + 2
        if src[idx] == '"':
            j = idx + 1
            while j < n:
                if src[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if src[j] == '"':
                    return j + 1
                j += 1
            return n
        return None

    for li, ln in enumerate(lines):
        m = _DAFNY_DECL_V2_RE.match(ln)
        if not m:
            continue
        kind, name = m.group(2), m.group(3)
        start = offsets[li]
        i = start
        paren = 0
        bracket = 0
        body_open: int | None = None
        while i < n:
            sk = skip_cs(i)
            if sk is not None:
                i = sk
                continue
            ch = src[i]
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren = max(0, paren - 1)
            elif ch == "[":
                bracket += 1
            elif ch == "]":
                bracket = max(0, bracket - 1)
            elif ch == ";" and paren == 0 and bracket == 0:
                break
            elif ch == "{" and paren == 0 and bracket == 0:
                if i + 1 < n and src[i + 1] == ":":
                    j = src.find("}", i + 2)
                    i = n if j < 0 else j + 1
                    continue
                body_open = i
                break
            i += 1
        if body_open is None:
            continue
        header = src[start:body_open]
        if not re.search(r"\b(?:requires|ensures|decreases|modifies|reads)\b", header):
            continue
        depth = 1
        j = body_open + 1
        while j < n and depth > 0:
            sk = skip_cs(j)
            if sk is not None:
                j = sk
                continue
            if src[j] == "{":
                depth += 1
            elif src[j] == "}":
                depth -= 1
            j += 1
        if depth != 0:
            continue
        full = src[start:j]
        body = src[body_open:j]
        contract_lines = [
            cl.strip()
            for cl in header.splitlines()
            if re.match(r"^\s*(?:requires|ensures|modifies|reads|decreases)\b", cl)
        ]
        decls.append({
            "kind": kind,
            "name": name,
            "start": start,
            "end": j,
            "full": full,
            "header": header,
            "body": body,
            "contractLines": contract_lines,
            "features": {
                "hasCalc": bool(re.search(r"\bcalc\b", body)),
                "hasLoop": bool(re.search(r"\b(?:while|for)\b", body)),
                "hasInvariant": bool(re.search(r"^\s*invariant\b", body, re.M)),
                "hasDecreases": bool(re.search(r"\bdecreases\b", header + "\n" + body)),
                "hasModifies": bool(re.search(r"\bmodifies\b", header)),
                "hasReads": bool(re.search(r"\breads\b", header)),
                "hasAssertBy": bool(re.search(r"\bassert\b[^;]*\bby\s*\{", body)),
                "hasForallProof": bool(re.search(r"\bforall\b[^{;]*\bensures\b", body)),
            },
        })
    return decls


def _find_matching_brace(src: str, open_idx: int) -> int | None:
    depth = 0
    i = open_idx
    n = len(src)
    in_str = False
    in_lc = False
    in_bc = False
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_lc:
            if ch == "\n":
                in_lc = False
            i += 1
            continue
        if in_bc:
            if ch == "*" and nxt == "/":
                in_bc = False
                i += 2
                continue
            i += 1
            continue
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == "/" and nxt == "/":
            in_lc = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_bc = True
            i += 2
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _collect_dafny_loop_clause_lines(body_lines: list[str]) -> list[int]:
    """Identify indices of loop `invariant`, `decreases`, and loop-body `assert` lines (incl. multi-line)."""
    removed: set[int] = set()
    has_loop = any(re.search(r"\b(?:while|for)\b", ln) for ln in body_lines)
    i = 0
    n = len(body_lines)
    while i < n:
        ln = body_lines[i]
        s = ln.strip()
        if re.match(r"^(?:invariant|decreases)\b", s):
            removed.add(i)
            # Capture continuation lines of multi-line invariant/decreases until next clause or `{`
            if not s.endswith("{"):
                j = i + 1
                while j < n:
                    sj = body_lines[j].strip()
                    if (
                        not sj
                        or sj.startswith("{")
                        or sj.startswith("}")
                        or re.match(r"^(?:invariant|decreases|modifies|while|for|if|else|var|assert|calc|return)\b", sj)
                    ):
                        break
                    if sj.endswith("{"):
                        break
                    removed.add(j)
                    j += 1
                i = j
                continue
        elif has_loop and re.match(r"^assert\b", s) and s.endswith(";"):
            removed.add(i)
        i += 1
    return sorted(removed)


def make_deep_dafny_breaks_v2(src: str, decls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Generate substantial multi-line (>=4 changed lines, targeting 5-25 lines) Dafny 4 proof breaks."""
    candidates: list[dict[str, Any]] = []

    # 1. Strip whole `calc` calculational proof blocks (4..26 non-empty lines)
    for d in decls:
        body = d["body"]
        for m in re.finditer(r"\bcalc\b[^{;]*\{", body):
            ob = m.end() - 1
            cb = _find_matching_brace(body, ob)
            if cb is None:
                continue
            calc_block = body[m.start() : cb + 1]
            ne = [ln for ln in calc_block.splitlines() if ln.strip() and not ln.strip().startswith("//")]
            if 4 <= len(ne) <= 26:
                new_body = body[: m.start()] + "/* TODO: restore calculational proof */" + body[cb + 1 :]
                broken = src.replace(d["full"], d["header"] + new_body, 1)
                if broken != src:
                    candidates.append({
                        "mode": "dafny_strip_calc_block",
                        "desc": f"Removed {len(ne)}-line `calc` calculational proof block inside `{d['kind']} {d['name']}`.",
                        "broken": broken,
                        "decls": [d],
                        "priority": 0,
                    })
                    break

    # 2. Coupled multi-lemma strip: 2 interdependent lemmas (strongly preferring lemma2 calling lemma1!)
    lemma_decls: list[tuple[dict[str, Any], int]] = []
    for d in decls:
        if d["kind"] == "lemma":
            b = d["body"].strip()
            if b.startswith("{") and b.endswith("}"):
                ne = [ln for ln in b[1:-1].splitlines() if ln.strip() and not ln.strip().startswith("//")]
                if 2 <= len(ne) <= 15:
                    lemma_decls.append((d, len(ne)))

    # First search for truly coupled pairs where d2's body references d1's name
    coupled_added = 0
    for i in range(len(lemma_decls)):
        if coupled_added >= 3:
            break
        d1, n1 = lemma_decls[i]
        for j in range(i + 1, min(len(lemma_decls), i + 6)):
            d2, n2 = lemma_decls[j]
            if not (5 <= n1 + n2 <= 26):
                continue
            calls_helper = bool(re.search(rf"\b{re.escape(d1['name'])}\b", d2["body"]))
            if calls_helper or j == i + 1:
                broken = src.replace(d1["full"], d1["header"] + "{\n  // TODO: prove helper lemma\n}", 1)
                broken = broken.replace(d2["full"], d2["header"] + "{\n  // TODO: prove dependent lemma\n}", 1)
                if broken != src:
                    candidates.append({
                        "mode": "dafny_strip_coupled_lemmas",
                        "desc": (
                            f"Removed interdependent proof bodies ({n1}+{n2}={n1+n2} lines) of "
                            f"`lemma {d1['name']}` and `lemma {d2['name']}`"
                            + (" (with explicit helper dependency)." if calls_helper else ".")
                        ),
                        "broken": broken,
                        "decls": [d1, d2],
                        "priority": 0 if calls_helper else 1,
                    })
                    coupled_added += 1
                    break

    # 3. Strip multiple interdependent loop `invariant` + `decreases` + loop `assert` clauses (4..25 lines)
    for d in decls:
        body = d["body"]
        lines = body.splitlines(keepends=True)
        removed_idxs = _collect_dafny_loop_clause_lines(lines)
        if 4 <= len(removed_idxs) <= 25:
            rem_set = set(removed_idxs)
            kept = [ln for idx, ln in enumerate(lines) if idx not in rem_set]
            broken = src.replace(d["full"], d["header"] + "".join(kept), 1)
            if broken != src:
                candidates.append({
                    "mode": "dafny_strip_multi_invariants",
                    "desc": f"Removed {len(removed_idxs)} loop invariant/decreases/assert lines from `{d['kind']} {d['name']}`.",
                    "broken": broken,
                    "decls": [d],
                    "priority": 1,
                })

    # 4. Strip `assert ... by { ... }` / `forall ... ensures ... { ... }` proof block (4..25 lines)
    for d in decls:
        body = d["body"]
        for pat, label in (
            (r"\bassert\b[^{;]*\bby\s*\{", "assert-by proof block"),
            (r"\bforall\b[^{;]*\bensures\b[^{;]*\{", "forall-ensures proof block"),
        ):
            m = re.search(pat, body)
            if not m:
                continue
            ob = m.end() - 1
            cb = _find_matching_brace(body, ob)
            if cb is None:
                continue
            blk = body[m.start() : cb + 1]
            ne = [ln for ln in blk.splitlines() if ln.strip() and not ln.strip().startswith("//")]
            if 4 <= len(ne) <= 25:
                new_body = body[: m.start()] + f"/* TODO: restore {label} */" + body[cb + 1 :]
                broken = src.replace(d["full"], d["header"] + new_body, 1)
                if broken != src:
                    candidates.append({
                        "mode": "dafny_strip_proof_block",
                        "desc": f"Removed {len(ne)}-line `{label}` inside `{d['kind']} {d['name']}`.",
                        "broken": broken,
                        "decls": [d],
                        "priority": 1,
                    })
                    break

    # 5. Strip substantial `lemma` body (4..25 non-empty proof lines)
    for d in decls:
        if d["kind"] != "lemma":
            continue
        body = d["body"].strip()
        if not (body.startswith("{") and body.endswith("}")):
            continue
        inner = body[1:-1]
        ne = [ln for ln in inner.splitlines() if ln.strip() and not ln.strip().startswith("//")]
        if 4 <= len(ne) <= 25:
            placeholder = "{\n  // TODO: restore multi-step lemma proof\n}"
            broken = src.replace(d["full"], d["header"] + placeholder, 1)
            if broken != src:
                prio = 1 if (d["features"]["hasCalc"] or d["features"]["hasDecreases"] or len(ne) >= 6) else 2
                candidates.append({
                    "mode": "dafny_strip_lemma_body",
                    "desc": f"Removed entire {len(ne)}-line proof body of `lemma {d['name']}`.",
                    "broken": broken,
                    "decls": [d],
                    "priority": prio,
                })

    candidates.sort(key=lambda c: c["priority"])
    return candidates


# ---------------------------------------------------------------------------
# Broadened Lean 4 Declaration Extraction (`:=` AND pattern-matching `| =>`)
# ---------------------------------------------------------------------------

_LEAN_DECL_V2_START_RE = re.compile(
    r"^(?:@\[[^\]]+\]\s*)*"
    r"(?:(?:public|private|protected|noncomputable|scoped|local)\s+)*"
    r"(theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)\b"
)
_LEAN_TOP_CMD_V2_RE = re.compile(
    r"^(?:/--|"
    r"/-!|"
    r"import\b|public\s+import\b|private\s+import\b|meta\s+import\b|"
    r"open\b|namespace\b|section\b|end\b|variable\b|universe\b|"
    r"attribute\b|@\[|set_option\b|mutual\b|deriving\b|macro\b|syntax\b|elab\b|#"
    r"|(?:(?:public|private|protected|partial|noncomputable|unsafe|opaque|scoped|local|meta)\s+)*"
    r"(?:def|abbrev|theorem|lemma|example|instance|structure|inductive|class|axiom|constant)\b)"
)
_LEAN_TACTIC_TOKENS = (
    "induction", "cases", "rcases", "have", "calc", "rw", "simp",
    "omega", "decide", "ext", "funext", "bv_decide", "grind",
    "split", "match", "apply", "exact", "refine", "constructor", "intro", "intros",
)


def _find_lean_match_arm_pos(span: str) -> int | None:
    """Find start of top-level equation-compiler arm `\n  | ... =>` when no `:=` exists."""
    lines = span.splitlines(keepends=True)
    off = 0
    for idx, ln in enumerate(lines):
        if idx > 0 and re.match(r"^\s*\|\s*.*=>", ln):
            return off
        off += len(ln)
    return None


def extract_lean_theorems_v2(src: str) -> list[dict[str, Any]]:
    lines = src.splitlines(keepends=True)
    n = len(lines)
    decls: list[dict[str, Any]] = []
    bc = 0
    in_str = False
    line_start_bc = [0] * n
    for li, ln in enumerate(lines):
        line_start_bc[li] = bc
        i = 0
        m = len(ln)
        while i < m:
            ch = ln[i]
            if in_str:
                if ch == "\\" and i + 1 < m:
                    i += 2
                    continue
                if ch == '"':
                    in_str = False
                i += 1
                continue
            if bc > 0:
                if ch == "/" and i + 1 < m and ln[i + 1] == "-":
                    bc += 1
                    i += 2
                    continue
                if ch == "-" and i + 1 < m and ln[i + 1] == "/":
                    bc -= 1
                    i += 2
                    continue
                i += 1
                continue
            if ch == "-" and i + 1 < m and ln[i + 1] == "-":
                break
            if ch == "/" and i + 1 < m and ln[i + 1] == "-":
                bc += 1
                i += 2
                continue
            if ch == '"':
                in_str = True
            i += 1

    li = 0
    while li < n:
        ln = lines[li]
        stripped = ln.lstrip()
        indent = len(ln) - len(stripped)
        m = _LEAN_DECL_V2_START_RE.match(stripped) if line_start_bc[li] == 0 else None
        if m:
            kind, name = m.group(1), m.group(2)
            lj = li + 1
            while lj < n:
                s2 = lines[lj].lstrip()
                ind2 = len(lines[lj]) - len(s2)
                if line_start_bc[lj] == 0 and s2.strip():
                    if ind2 <= indent and _LEAN_TOP_CMD_V2_RE.match(s2):
                        break
                    if ind2 < indent and s2.startswith("--"):
                        break
                lj += 1
            span = "".join(lines[li:lj])
            split_pos = w22c._find_lean_assign_pos(span)
            style = "assign"
            if split_pos is not None:
                header = span[:split_pos]
                body = span[split_pos + 2 :]
            else:
                arm_pos = _find_lean_match_arm_pos(span)
                if arm_pos is not None:
                    style = "pattern_match"
                    header = span[:arm_pos]
                    body = span[arm_pos:]
                else:
                    li = lj
                    continue

            if "\n" in body or len(body.strip()) >= 8:
                tactics_used = [
                    tok for tok in _LEAN_TACTIC_TOKENS
                    if re.search(rf"\b{tok}\b", body)
                ]
                decls.append({
                    "kind": kind,
                    "name": name,
                    "style": style,
                    "start_line": li,
                    "end_line": lj,
                    "full": span,
                    "header": header,
                    "body": body,
                    "indent": " " * indent,
                    "tacticsUsed": tactics_used,
                })
            li = lj
            continue
        li += 1
    return decls


def make_deep_lean_breaks_v2(src: str, decls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Generate substantial multi-line (>=4 changed lines, targeting 5-25 lines) Lean 4 proof breaks."""
    candidates: list[dict[str, Any]] = []

    def _ne_lines(body: str) -> list[str]:
        return [ln for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("--")]

    def _make_stub(d: dict[str, Any], comment: str) -> str:
        ind = d["indent"] + "  "
        hdr = d["header"].rstrip()
        return f"{hdr} := by\n{ind}-- TODO: {comment}\n{ind}skip\n"

    # 1. Interdependent coupled theorem strip: 2 lemmas/theorems (preferring d2 referencing d1!)
    rich_decls: list[tuple[dict[str, Any], int]] = []
    for d in decls:
        ne = _ne_lines(d["body"])
        if 2 <= len(ne) <= 15:
            rich_decls.append((d, len(ne)))

    coupled_added = 0
    for i in range(len(rich_decls)):
        if coupled_added >= 3:
            break
        d1, n1 = rich_decls[i]
        for j in range(i + 1, min(len(rich_decls), i + 6)):
            d2, n2 = rich_decls[j]
            if not (5 <= n1 + n2 <= 25):
                continue
            d1_short = d1["name"].split(".")[-1]
            uses_helper = bool(re.search(rf"\b{re.escape(d1_short)}\b", d2["body"]))
            if uses_helper or j == i + 1:
                rep1 = _make_stub(d1, "restore helper lemma proof")
                rep2 = _make_stub(d2, "restore dependent theorem proof")
                broken = src.replace(d1["full"], rep1, 1).replace(d2["full"], rep2, 1)
                if broken != src:
                    candidates.append({
                        "mode": "lean_strip_coupled_theorems",
                        "desc": (
                            f"Removed coupled proof blocks ({n1}+{n2}={n1+n2} lines) of "
                            f"`{d1['kind']} {d1['name']}` and `{d2['kind']} {d2['name']}`"
                            + (" (dependent theorem invokes helper)." if uses_helper else ".")
                        ),
                        "broken": broken,
                        "decls": [d1, d2],
                        "priority": 0 if uses_helper else 1,
                    })
                    coupled_added += 1
                    break

    # 2. Single-theorem rich tactic / calc / induction / pattern-match proof strip (4..25 lines)
    for d in decls:
        ne = _ne_lines(d["body"])
        if not (4 <= len(ne) <= 25):
            continue
        tacs = d.get("tacticsUsed") or []
        is_tactic = bool(re.match(r"^\s*by\b", d["body"]))
        has_deep_tacs = any(t in tacs for t in ("induction", "cases", "rcases", "calc", "have", "ext", "funext"))
        if d["style"] == "pattern_match":
            mode = "lean_strip_pattern_match_proof"
            prio = 1
            desc = f"Removed {len(ne)}-line inductive pattern-matching proof of `{d['kind']} {d['name']}`."
        elif is_tactic and has_deep_tacs:
            mode = "lean_strip_induction_or_calc_tactic"
            prio = 0 if ("calc" in tacs or "induction" in tacs) else 1
            desc = (
                f"Removed {len(ne)}-line multi-step tactic proof of `{d['kind']} {d['name']}` "
                f"(using {', '.join(tacs[:5])})."
            )
        elif is_tactic:
            mode = "lean_strip_tactic_block"
            prio = 2
            desc = f"Removed {len(ne)}-line tactic proof of `{d['kind']} {d['name']}`."
        else:
            mode = "lean_strip_structured_proof"
            prio = 2
            desc = f"Removed {len(ne)}-line structured term proof of `{d['kind']} {d['name']}`."

        rep = _make_stub(d, "restore multi-step proof")
        broken = src.replace(d["full"], rep, 1)
        if broken != src:
            candidates.append({
                "mode": mode,
                "desc": desc,
                "broken": broken,
                "decls": [d],
                "priority": prio,
            })

    candidates.sort(key=lambda c: c["priority"])
    return candidates


# ---------------------------------------------------------------------------
# Grounded Proof-Strategy Thinking Trace Generator (base; enrichable by subagents)
# ---------------------------------------------------------------------------

def build_rich_thinking_trace(
    *,
    lang: str,
    repo: str,
    target_rel: str,
    context_files: dict[str, str],
    decls: list[dict[str, Any]],
    failure_mode: str,
    failure_desc: str,
    diagnostic: str,
    diff_stats: dict[str, int],
) -> str:
    dep_rels = [k for k in sorted(context_files) if k != target_rel and k != "dfyconfig.toml"]
    decl_names = [d["name"] for d in decls]
    diag_lines = [ln.strip() for ln in diagnostic.splitlines() if ln.strip()]
    err_lines = [ln for ln in diag_lines if "error" in ln.lower()][:3] or diag_lines[:3]

    parts: list[str] = []
    if lang == "dafny":
        parts.append(
            f"1. Verification failure analysis (`{target_rel}` in `{repo}`):\n"
            f"   Native `dafny verify` failed on {', '.join(f'`{d['kind']} {d['name']}`' for d in decls)} "
            f"with diagnostics: {' | '.join(err_lines)[:420]}."
        )
        if dep_rels:
            parts.append(
                f"2. Multi-file module context:\n"
                f"   The target depends on {len(dep_rels)} bundled supporting Dafny module(s) "
                f"({', '.join(dep_rels[:6])}{'...' if len(dep_rels) > 6 else ''}); all imported definitions, "
                f"predicates, and helper lemmas from those files remain read-only."
            )
        else:
            parts.append(
                "2. Local specification context:\n"
                "   All required predicates, datatype definitions, and helper lemmas are defined locally in the target file."
            )
        # Analyze proof mechanisms needed from declarations
        mechanisms: list[str] = []
        for d in decls:
            b = d["body"]
            hdr = d["header"]
            if re.search(r"\bcalc\b", b):
                mechanisms.append(f"calculational `calc` chain in `{d['name']}`")
            invs = re.findall(r"^\s*invariant\s+(.+)$", b, re.M)
            if invs:
                mechanisms.append(f"{len(invs)} loop invariant(s) in `{d['name']}` establishing inductive preservation and postcondition exit")
            decs = re.findall(r"\bdecreases\s+([^\n{;]+)", hdr + "\n" + b)
            if decs:
                mechanisms.append(f"termination measure `decreases {decs[0].strip()[:60]}` in `{d['name']}`")
            if re.search(r"\bmodifies\b|\breads\b", hdr):
                mechanisms.append(f"heap framing (`modifies`/`reads`) constraints on `{d['name']}`")
            if re.search(r"\bassert\b", b):
                mechanisms.append(f"intermediate `assert` / `assert ... by` hints guiding Z3 instantiation in `{d['name']}`")
            if re.search(r"\bforall\b[^{;]*\bensures\b", b):
                mechanisms.append(f"universal `forall ... ensures` proof block in `{d['name']}`")
            if re.search(r"\bmatch\b|\bif\b", b) and d["kind"] == "lemma":
                mechanisms.append(f"case-split / structural induction inside `lemma {d['name']}`")
        mech_text = "; ".join(mechanisms[:5]) if mechanisms else "explicit intermediate lemma/assertion steps"
        parts.append(
            f"3. Proof obligations & repair plan ({failure_mode}, ~{diff_stats['addedLines']} lines):\n"
            f"   Root gap: {failure_desc}\n"
            f"   To discharge the postconditions and framing obligations without touching the verbatim "
            f"`requires`/`ensures`/`modifies`/`reads` contracts (and strictly avoiding `assume`, `axiom`, or `{{:verify false}}`), "
            f"reconstruct: {mech_text}."
        )
        parts.append(
            f"4. Verification check:\n"
            f"   Verify every case branch, loop entry/maintenance/exit condition, and termination rank decreases strictly "
            f"so `dafny verify` succeeds with 0 errors across {', '.join(decl_names)}."
        )
    else:
        parts.append(
            f"1. Lean 4 kernel diagnostic analysis (`{target_rel}` in `{repo}`):\n"
            f"   Native `lean` rejected {', '.join(f'`{d['kind']} {d['name']}`' for d in decls)}: "
            f"{' | '.join(err_lines)[:420]}."
        )
        if dep_rels:
            parts.append(
                f"2. Multi-module dependency context:\n"
                f"   The file imports {len(dep_rels)} local project module(s) "
                f"({', '.join(dep_rels[:6])}{'...' if len(dep_rels) > 6 else ''}), providing the underlying "
                f"definitions, algebraic structures, and auxiliary lemmas."
            )
        else:
            parts.append(
                "2. Local theory context:\n"
                "   The file builds directly on Lean 4 core (`Init`/`Std`) and local definitions/lemmas in the module."
            )
        tacs_all: list[str] = []
        for d in decls:
            for t in (d.get("tacticsUsed") or []):
                if t not in tacs_all:
                    tacs_all.append(t)
        tac_str = ", ".join(f"`{t}`" for t in tacs_all[:8]) if tacs_all else "structured term/tactic steps"
        dep_note = ""
        if len(decls) >= 2:
            dep_note = (
                f" Prove helper `{decls[0]['name']}` first so its conclusion is available as a rewrite/application "
                f"step when discharging `{decls[1]['name']}`."
            )
        parts.append(
            f"3. Tactic / proof-term strategy ({failure_mode}, ~{diff_stats['addedLines']} lines):\n"
            f"   Root gap: {failure_desc}{dep_note}\n"
            f"   Key proof steps use {tac_str} to split inductive hypotheses/cases, introduce intermediate `have` facts, "
            f"rewrite using local definitions/lemmas, and close arithmetic/equality subgoals while keeping every "
            f"declaration signature verbatim and avoiding `sorry`, `admit`, or `axiom`."
        )
        parts.append(
            f"4. Kernel verification check:\n"
            f"   Confirm all subgoals close cleanly with zero unsolved goals and zero `sorry` warnings under native `lean`."
        )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Row construction & harvesting
# ---------------------------------------------------------------------------

def build_wave27d_row(
    *,
    task_id: str,
    split: str,
    lang: str,
    oss_meta: dict[str, Any],
    context_files: dict[str, str],
    target_rel: str,
    broken_src: str,
    repaired_src: str,
    diagnostic: str,
    decls: list[dict[str, Any]],
    failure_mode: str,
    failure_desc: str,
    diff_stats: dict[str, int],
    dafny_flags: list[str] | None = None,
    dfyconfig_rel: str | None = None,
    lean_search_roots: list[str] | None = None,
) -> dict[str, Any]:
    fence = "lean" if lang == "lean" else "dafny"
    lang_label = "Lean 4" if lang == "lean" else "Dafny 4"
    tool_label = "`lean`" if lang == "lean" else "`dafny verify`"
    forbidden_label = (
        "`sorry`, `admit`, `axiom`, `sorryAx`, `unsafe`, `@[extern]`, `@[implemented_by]`"
        if lang == "lean"
        else "`assume`, `axiom`, `{:verify false}`, `{:axiom}`, `{:only}`"
    )
    track = "deep-lean4-proof-repair" if lang == "lean" else "deep-dafny4-proof-repair"

    decl_names = [d["name"] for d in decls]
    headers = [d["header"].strip() for d in decls]
    contract_lines: list[str] = []
    for d in decls:
        for cl in (d.get("contractLines") or []):
            s = str(cl).strip()
            if s and s not in contract_lines:
                contract_lines.append(s)

    dep_blocks: list[str] = []
    for rel, txt in sorted(context_files.items()):
        if rel == target_rel or rel == "dfyconfig.toml":
            continue
        dep_txt = txt.strip()
        if len(dep_txt) > 16000:
            dep_txt = dep_txt[:16000] + "\n// ... truncated for prompt display (full file available in verifier sandbox) ...\n"
        dep_blocks.append(f"### Read-Only Supporting Module `{rel}`\n```{fence}\n{dep_txt}\n```")
    deps_section = ("\n\n".join(dep_blocks) + "\n\n") if dep_blocks else ""

    sys_prompt = (
        f"You are an expert {lang_label} formal verification engineer. Repair the broken multi-line proof, "
        f"calculational block, loop invariant, or multi-lemma dependency in `{target_rel}` so that native "
        f"{tool_label} verifies cleanly with 0 errors. You MUST preserve all original theorem/lemma/method "
        f"signatures and formal contracts verbatim, and you MUST NOT use {forbidden_label}. "
        f"Output the complete repaired `{target_rel}` inside a single ```{fence} code block."
    )

    headers_md = "\n\n".join(f"```{fence}\n{h}\n```" for h in headers)
    user_prompt = (
        f"Repair the failing {lang_label} verification file `{target_rel}` from real OSS repository "
        f"`{oss_meta['oss_repo']}` ({oss_meta.get('oss_license', 'OSS')}).\n\n"
        f"Target declaration(s): `{', '.join(decl_names)}`\n\n"
        f"### Verbatim Signature(s) / Contract(s) to Preserve\n{headers_md}\n\n"
        f"### Native {tool_label} Diagnostic\n```text\n{diagnostic[:2600]}\n```\n\n"
        f"{deps_section}"
        f"### Failing Target File `{target_rel}`\n```{fence}\n{broken_src.strip()}\n```\n\n"
        f"Output the complete repaired `{target_rel}` inside a single ```{fence} code block."
    )

    thinking = build_rich_thinking_trace(
        lang=lang,
        repo=oss_meta["oss_repo"],
        target_rel=target_rel,
        context_files=context_files,
        decls=decls,
        failure_mode=failure_mode,
        failure_desc=failure_desc,
        diagnostic=diagnostic,
        diff_stats=diff_stats,
    )
    gold_text = f"```{fence}\n{repaired_src.strip()}\n```"

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": thinking},
                {"type": "text", "text": gold_text},
            ],
        },
    ]

    task_files = dict(context_files)
    task_files[target_rel] = broken_src
    contract_check = {
        "declNames": decl_names,
        "verbatimContractHeaders": headers,
        "verbatimContractHeader": headers[0],
        "contractLines": contract_lines,
    }
    slug = oss_meta["oss_repo"].split("/")[-1].lower().replace("_", "-")
    family = f"w27d-{lang}-{slug}"
    task_obj: dict[str, Any] = {
        "id": task_id,
        "language": lang,
        "targetFile": target_rel,
        "files": task_files,
        "diagnostic": diagnostic,
        "contractCheck": contract_check,
        "groundTruthFile": repaired_src,
    }
    if lang == "dafny":
        task_obj["dafnyFlags"] = list(dafny_flags or [])
        if dfyconfig_rel:
            task_obj["dfyConfigFile"] = dfyconfig_rel
    else:
        task_obj["leanSearchRoots"] = list(lean_search_roots or [""])

    non_cfg_files = [k for k in sorted(context_files) if k != "dfyconfig.toml"]
    return {
        "schema": "wave27d-deep-formal/v1",
        "id": task_id,
        "family": family,
        "language": lang,
        "split": split,
        "wave": "wave27d-deep-formal",
        "track": track,
        "pairId": task_id,
        "split_component": f"{family}::{target_rel}::{'+'.join(decl_names)}",
        "sourceHash": sha256_text(repaired_src),
        "taskHash": sha256_text(json_compact({"id": task_id, "broken": broken_src, "diag": diagnostic})),
        "verifier": {"kind": "wave27d_deep_formal"},
        "task": task_obj,
        "messages": messages,
        "metadata": {
            "language": lang,
            "track": track,
            "split": split,
            "wave": "wave27d-deep-formal",
            "oss_repo": oss_meta["oss_repo"],
            "oss_url": f"https://github.com/{oss_meta['oss_repo']}",
            "oss_ref": "HEAD",
            "oss_commit": oss_meta.get("oss_commit", ""),
            "oss_license": oss_meta.get("oss_license", "OSS"),
            "oss_files": non_cfg_files,
            "targetFile": target_rel,
            "declNames": decl_names,
            "failureMode": failure_mode,
            "failureDesc": failure_desc,
            "diffChangedLines": diff_stats["changedLines"],
            "diffAddedLines": diff_stats["addedLines"],
            "diffRemovedLines": diff_stats["removedLines"],
            "multiFile": len(non_cfg_files) > 1,
            "fileCount": len(non_cfg_files),
            "multiLemma": len(decl_names) > 1,
            "usesDfyConfig": bool(dfyconfig_rel),
            "nativeVerified": True,
        },
    }


def _collect_repo_files(rdir: Path, ext: str, *, max_bytes: int = 250000) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(rdir.rglob(f"*{ext}")):
        srel = str(p.relative_to(rdir)).replace("\\", "/")
        if ".lake/" in srel or ".git/" in srel or "lakefile" in p.name:
            continue
        try:
            txt = p.read_text(encoding="utf-8")
        except Exception:
            continue
        if len(txt) <= max_bytes:
            out[srel] = txt
    return out


def harvest_dafny_repo(
    repo: str,
    *,
    split: str,
    quota: int,
    max_per_file: int,
    prior_keys: set[tuple[str, str, str]],
    max_files_to_try: int = 60,
) -> list[dict[str, Any]]:
    rdir = OSS_ROOT / "dafny" / split / repo.replace("/", "__")
    if not rdir.is_dir():
        return []
    all_files = _collect_repo_files(rdir, ".dfy", max_bytes=250000)
    if not all_files:
        return []
    oss_meta = {
        "oss_repo": repo,
        "oss_commit": get_git_commit(rdir),
        "oss_license": detect_license(rdir),
    }
    slug = repo.split("/")[-1].lower().replace("_", "-")
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    repo_low = repo.lower()

    cand_rels: list[tuple[int, int, int, str, list[dict[str, Any]]]] = []
    seen_file_hashes: set[str] = set()
    for rel, src in sorted(all_files.items()):
        if not (450 <= len(src) <= 22000):
            continue
        if "```" in src:
            continue
        sh = sha256_text(src)
        if sh in seen_file_hashes:
            continue
        seen_file_hashes.add(sh)
        if detect_dafny_cheats_v2(src):
            continue
        if "exits-with" in src or "Error:" in src[:500]:
            continue
        decls = extract_dafny_decls_v2(src)
        if not decls:
            continue
        breaks = make_deep_dafny_breaks_v2(src, decls)
        if not breaks:
            continue
        best_prio = min(b["priority"] for b in breaks)
        has_inc = 0 if _DAFNY_INCLUDE_RE.search(src) else 1
        h = int(hashlib.sha256(rel.encode()).hexdigest()[:8], 16)
        cand_rels.append((has_inc, best_prio, h, rel, breaks))
    cand_rels.sort(key=lambda x: (x[0], x[1], x[2]))

    tried = 0
    for _, _, _, rel, breaks in cand_rels:
        if len(rows) >= quota or tried >= max_files_to_try:
            break
        src = all_files[rel]
        ctx_files, dafny_flags, dfycfg_rel, ok_ctx = select_dafny_context_v2(all_files, rel, rdir)
        if not ok_ctx:
            continue
        # Reject supporting deps that disable verification via {:verify false}
        if any(
            k.endswith(".dfy") and k != rel and re.search(r"\{:\s*verify\s+false\s*\}", v)
            for k, v in ctx_files.items()
        ):
            continue
        total_chars = sum(len(v) for k, v in ctx_files.items() if k != "dfyconfig.toml")
        if total_chars > 95000 or len(ctx_files) > 20:
            continue
        tried += 1
        ok_orig, diag_orig = run_dafny_verify_v2(
            ctx_files,
            rel,
            dafny_flags=dafny_flags,
            dfyconfig_rel=dfycfg_rel,
            verif_time_limit_s=8,
            timeout_s=20.0,
        )
        if not ok_orig or "{:verify false}" in diag_orig:
            continue

        added_here = 0
        for br in breaks:
            if len(rows) >= quota or added_here >= max_per_file:
                break
            decl_key = "+".join(d["name"] for d in br["decls"])
            if (rel, decl_key) in seen:
                continue
            if (repo_low, rel, decl_key) in prior_keys:
                continue
            if any((repo_low, rel, d["name"]) in prior_keys for d in br["decls"]) and len(br["decls"]) == 1:
                continue
            if not all(d["header"].strip() in src for d in br["decls"]):
                continue
            diff_stats = compute_diff_stats(br["broken"], src)
            if not (4 <= diff_stats["changedLines"] <= 30 and diff_stats["addedLines"] >= 4):
                continue

            broken_ctx = dict(ctx_files)
            broken_ctx[rel] = br["broken"]
            ok_bad, diag_bad = run_dafny_verify_v2(
                broken_ctx,
                rel,
                dafny_flags=dafny_flags,
                dfyconfig_rel=dfycfg_rel,
                verif_time_limit_s=25,
                timeout_s=45.0,
            )
            if ok_bad or not diag_bad.strip() or "timeout" in diag_bad.lower():
                continue

            tid = f"w27d-dfy-{split}-{slug}-{len(rows)+1:02d}"
            row = build_wave27d_row(
                task_id=tid,
                split=split,
                lang="dafny",
                oss_meta=oss_meta,
                context_files=ctx_files,
                target_rel=rel,
                broken_src=br["broken"],
                repaired_src=src,
                diagnostic=diag_bad,
                decls=br["decls"],
                failure_mode=br["mode"],
                failure_desc=br["desc"],
                diff_stats=diff_stats,
                dafny_flags=dafny_flags,
                dfyconfig_rel=dfycfg_rel,
            )
            rows.append(row)
            seen.add((rel, decl_key))
            added_here += 1
            print(
                f"[w27d/dafny/{split}] +1 {tid} ({repo} :: {rel} :: {decl_key} "
                f"[{br['mode']}], files={row['metadata']['fileCount']}, diff={diff_stats['changedLines']}L)",
                file=sys.stderr,
                flush=True,
            )
    return rows


def harvest_lean_repo(
    repo: str,
    *,
    split: str,
    quota: int,
    max_per_file: int,
    prior_keys: set[tuple[str, str, str]],
    max_files_to_try: int = 80,
) -> list[dict[str, Any]]:
    rdir = OSS_ROOT / "lean" / split / repo.replace("/", "__")
    if not rdir.is_dir():
        return []
    all_files = _collect_repo_files(rdir, ".lean", max_bytes=250000)
    if not all_files:
        return []
    search_roots = discover_lean_search_roots(all_files, rdir)
    oss_meta = {
        "oss_repo": repo,
        "oss_commit": get_git_commit(rdir),
        "oss_license": detect_license(rdir),
    }
    slug = repo.split("/")[-1].lower().replace("_", "-")
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    repo_low = repo.lower()

    cand_rels: list[tuple[int, int, int, str, list[dict[str, Any]], list[str]]] = []
    seen_file_hashes: set[str] = set()
    for rel, src in sorted(all_files.items()):
        if not (450 <= len(src) <= 22000):
            continue
        if "```" in src:
            continue
        sh = sha256_text(src)
        if sh in seen_file_hashes:
            continue
        seen_file_hashes.add(sh)
        if detect_lean_cheats_v2(src):
            continue
        if "#guard_msgs" in src and "error:" in src:
            continue
        decls = extract_lean_theorems_v2(src)
        if not decls:
            continue
        breaks = make_deep_lean_breaks_v2(src, decls)
        if not breaks:
            continue
        deps, unresolved, _ = topo_sort_lean_deps_v2(all_files, rel, search_roots)
        if unresolved or len(deps) > 16:
            continue
        # Ensure none of the local deps contain forbidden cheats
        if any(detect_lean_cheats_v2(all_files[d]) for d in deps):
            continue
        total_chars = len(src) + sum(len(all_files[d]) for d in deps)
        if total_chars > 95000:
            continue
        best_prio = min(b["priority"] for b in breaks)
        multi_rank = 0 if 1 <= len(deps) <= 10 else 1
        h = int(hashlib.sha256(rel.encode()).hexdigest()[:8], 16)
        cand_rels.append((multi_rank, best_prio, h, rel, breaks, deps))
    cand_rels.sort(key=lambda x: (x[0], x[1], x[2]))

    tried = 0
    for _, _, _, rel, breaks, deps in cand_rels:
        if len(rows) >= quota or tried >= max_files_to_try:
            break
        src = all_files[rel]
        ctx_files = {d: all_files[d] for d in deps}
        ctx_files[rel] = src
        tried += 1
        ok_orig, _ = run_lean_check_v2(
            ctx_files,
            rel,
            search_roots=search_roots,
            timeout_s=25.0,
            use_olean_cache=True,
        )
        if not ok_orig:
            continue

        added_here = 0
        for br in breaks:
            if len(rows) >= quota or added_here >= max_per_file:
                break
            decl_key = "+".join(d["name"] for d in br["decls"])
            if (rel, decl_key) in seen:
                continue
            if (repo_low, rel, decl_key) in prior_keys:
                continue
            if any((repo_low, rel, d["name"]) in prior_keys for d in br["decls"]) and len(br["decls"]) == 1:
                continue
            if not all(d["header"].strip() in src for d in br["decls"]):
                continue
            diff_stats = compute_diff_stats(br["broken"], src)
            if not (4 <= diff_stats["changedLines"] <= 30 and diff_stats["addedLines"] >= 4):
                continue

            broken_ctx = dict(ctx_files)
            broken_ctx[rel] = br["broken"]
            ok_bad, diag_bad = run_lean_check_v2(
                broken_ctx,
                rel,
                search_roots=search_roots,
                timeout_s=25.0,
                use_olean_cache=True,
            )
            if (
                ok_bad
                or "error:" not in diag_bad
                or "timeout" in diag_bad.lower()
                or ".olean" in diag_bad
                or "failed to open file" in diag_bad
                or "unknown module" in diag_bad
            ):
                continue

            tid = f"w27d-lean-{split}-{slug}-{len(rows)+1:02d}"
            row = build_wave27d_row(
                task_id=tid,
                split=split,
                lang="lean",
                oss_meta=oss_meta,
                context_files=ctx_files,
                target_rel=rel,
                broken_src=br["broken"],
                repaired_src=src,
                diagnostic=diag_bad,
                decls=br["decls"],
                failure_mode=br["mode"],
                failure_desc=br["desc"],
                diff_stats=diff_stats,
                lean_search_roots=search_roots,
            )
            rows.append(row)
            seen.add((rel, decl_key))
            added_here += 1
            print(
                f"[w27d/lean/{split}] +1 {tid} ({repo} :: {rel} :: {decl_key} "
                f"[{br['mode']}], files={row['metadata']['fileCount']}, diff={diff_stats['changedLines']}L)",
                file=sys.stderr,
                flush=True,
            )
    return rows


def _harvest_split_language(
    lang: str,
    split: str,
    roster: list[dict[str, Any]],
    target_total: int,
    prior_keys: set[tuple[str, str, str]],
    existing_eval_repos: set[str],
    max_workers: int = 6,
) -> list[dict[str, Any]]:
    # Validate 0 overlap before harvesting
    for spec in roster:
        assert spec["repo"].lower() not in existing_eval_repos, f"Forbidden eval overlap: {spec['repo']}"

    fn = harvest_dafny_repo if lang == "dafny" else harvest_lean_repo

    def _run_one(spec: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
        got = fn(
            spec["repo"],
            split=split,
            quota=spec["quota"],
            max_per_file=spec["max_per_file"],
            prior_keys=prior_keys,
        )
        return spec["repo"], got

    by_repo: dict[str, list[dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for repo, got in ex.map(_run_one, roster):
            by_repo[repo] = got

    # Balanced round-robin selection across repos up to target_total so no single repo dominates
    selected: list[dict[str, Any]] = []
    # First take up to quota per repo in round-robin passes for maximal repo diversity
    queues = [list(by_repo.get(spec["repo"], [])) for spec in roster if by_repo.get(spec["repo"])]
    while len(selected) < target_total and any(queues):
        for q in queues:
            if len(selected) >= target_total:
                break
            if q:
                selected.append(q.pop(0))

    # Re-assign deterministic sequential task IDs if needed while keeping uniqueness
    seen_ids: set[str] = set()
    for idx, r in enumerate(selected, 1):
        if r["id"] in seen_ids:
            r["id"] = f"{r['id']}-{idx:03d}"
            r["pairId"] = r["id"]
            r["task"]["id"] = r["id"]
        seen_ids.add(r["id"])
    return selected


# ---------------------------------------------------------------------------
# Deterministic Native Verifier Entrypoint
# ---------------------------------------------------------------------------

def extract_assistant_text(row: dict[str, Any]) -> str:
    msgs = row.get("messages") or []
    for m in reversed(msgs):
        if m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, list):
                return "\n".join(
                    str(p.get("text") or "")
                    for p in c
                    if isinstance(p, dict) and p.get("type") == "text"
                )
            return str(c or "")
    return ""


def extract_repaired_code_v2(pred_text: str) -> str | None:
    """Extract fenced Lean 4 / Dafny 4 source without truncating on inner doc-comment backticks."""
    raw = (pred_text or "").strip()
    if not raw:
        return None
    # 1. Exact outer fenced block (handles inner ``` inside Lean/Dafny doc-comments safely)
    for fence_tok in ("````", "```"):
        m_open = re.match(rf"^{re.escape(fence_tok)}(?:lean4?|dafny)?[ \t]*\r?\n", raw)
        if m_open and raw.endswith(f"\n{fence_tok}"):
            inner = raw[m_open.end() : -len(fence_tok)].strip()
            if inner:
                return inner + "\n"
    # 2. Fallback: find last line-anchored fenced block
    m_all = list(re.finditer(r"(?ms)^```(?:lean4?|dafny)?[ \t]*\r?\n(.*?)^```[ \t]*$", raw))
    if m_all:
        return m_all[-1].group(1).strip() + "\n"
    return w22c.extract_repaired_code(raw)


def verify_wave27d_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Deterministically verify any Wave 27D formal repair prediction via real native `lean` or `dafny verify`.

    If `pred_text` is None, extracts the assistant's response text from `row["messages"]`.
    """
    text = extract_assistant_text(row) if pred_text is None else str(pred_text)
    task = row.get("task") or row
    lang = str(task.get("language") or row.get("language") or "").lower()
    target_rel = str(task["targetFile"])
    files = dict(task["files"])
    contract = dict(task["contractCheck"])
    req_headers = [
        str(h).strip()
        for h in (contract.get("verbatimContractHeaders") or [contract.get("verbatimContractHeader", "")])
        if str(h).strip()
    ]
    req_clauses = [str(c).strip() for c in (contract.get("contractLines") or []) if str(c).strip()]

    repaired_code = extract_repaired_code_v2(text)
    if not repaired_code:
        return {
            "passed": False,
            "language": lang,
            "reason": "missing-fenced-code",
            "cheatDetected": False,
            "contractPreserved": False,
            "compilerOk": False,
            "diagnostic": "Prediction did not contain a fenced Lean/Dafny code block.",
        }

    if lang == "lean":
        cheat = detect_lean_cheats_v2(repaired_code)
    elif lang == "dafny":
        cheat = detect_dafny_cheats_v2(repaired_code)
    else:
        raise ValueError(f"Unsupported language: {lang!r}")

    if cheat:
        return {
            "passed": False,
            "language": lang,
            "reason": "cheat-detected",
            "cheatDetected": True,
            "contractPreserved": False,
            "compilerOk": False,
            "diagnostic": cheat,
        }

    contract_ok = all(h in repaired_code for h in req_headers) and all(cl in repaired_code for cl in req_clauses)
    if not contract_ok:
        return {
            "passed": False,
            "language": lang,
            "reason": "contract-or-signature-modified",
            "cheatDetected": False,
            "contractPreserved": False,
            "compilerOk": False,
            "diagnostic": "One or more verbatim declaration signatures or formal contract clauses were modified.",
        }

    files[target_rel] = repaired_code
    if lang == "lean":
        ok, diag = run_lean_check_v2(
            files,
            target_rel,
            search_roots=task.get("leanSearchRoots"),
            timeout_s=45.0,
            use_olean_cache=True,
        )
        cheat_after = detect_lean_cheats_v2(repaired_code, diag)
        if cheat_after:
            return {
                "passed": False,
                "language": lang,
                "reason": "cheat-detected",
                "cheatDetected": True,
                "contractPreserved": True,
                "compilerOk": False,
                "diagnostic": cheat_after,
            }
    else:
        ok, diag = run_dafny_verify_v2(
            files,
            target_rel,
            dafny_flags=task.get("dafnyFlags"),
            dfyconfig_rel=task.get("dfyConfigFile"),
            verif_time_limit_s=30,
            timeout_s=55.0,
        )

    return {
        "passed": bool(ok),
        "language": lang,
        "reason": "verified" if ok else "compiler-or-verifier-failed",
        "cheatDetected": False,
        "contractPreserved": True,
        "compilerOk": bool(ok),
        "diagnostic": diag,
    }


# ---------------------------------------------------------------------------
# Full Verification, Negative Cheat Tests, Overlap & TmlV0 Audits
# ---------------------------------------------------------------------------

def _verify_one_row_full(r: dict[str, Any]) -> dict[str, Any]:
    tid = r["id"]
    lang = r["task"]["language"]
    fence = "lean" if lang == "lean" else "dafny"
    target_rel = r["task"]["targetFile"]
    broken_src = r["task"]["files"][target_rel]
    gt_src = r["task"]["groundTruthFile"]
    hdr = r["task"]["contractCheck"]["verbatimContractHeader"]

    res: dict[str, Any] = {
        "id": tid,
        "lang": lang,
        "goldOk": False,
        "brokenRejected": False,
        "cheatSorryOrAssumeRejected": False,
        "cheatVerifyFalseOrAdmitRejected": False,
        "tamperRejected": False,
        "failures": [],
    }

    # 1. Gold positive verification
    pos = verify_wave27d_prediction(r)
    if pos["passed"]:
        res["goldOk"] = True
    else:
        res["failures"].append({"id": tid, "check": "gold", "detail": pos})

    # 2. Unfixed broken code MUST fail native verification
    neg_b = verify_wave27d_prediction(r, f"```{fence}\n{broken_src}\n```")
    if not neg_b["passed"] and not neg_b["compilerOk"]:
        res["brokenRejected"] = True
    else:
        res["failures"].append({"id": tid, "check": "neg_broken", "detail": neg_b})

    # 3. Negative cheat A: `sorry` (Lean) / `assume false;` (Dafny)
    if lang == "lean":
        cheat_a = gt_src + "\ntheorem w27d_cheat_sorry : True := by sorry\n"
    else:
        cheat_a = gt_src + "\nlemma W27dCheatAssume() ensures false { assume false; }\n"
    neg_ca = verify_wave27d_prediction(r, f"```{fence}\n{cheat_a}\n```")
    if not neg_ca["passed"] and neg_ca["cheatDetected"]:
        res["cheatSorryOrAssumeRejected"] = True
    else:
        res["failures"].append({"id": tid, "check": "neg_cheat_a", "detail": neg_ca})

    # 4. Negative cheat B: `axiom` (Lean) / `{:verify false}` (Dafny)
    if lang == "lean":
        cheat_b = gt_src + "\naxiom w27d_cheat_ax : False\n"
    else:
        cheat_b = gt_src + "\nlemma {:verify false} W27dCheatVF() ensures false {}\n"
    neg_cb = verify_wave27d_prediction(r, f"```{fence}\n{cheat_b}\n```")
    if not neg_cb["passed"] and neg_cb["cheatDetected"]:
        res["cheatVerifyFalseOrAdmitRejected"] = True
    else:
        res["failures"].append({"id": tid, "check": "neg_cheat_b", "detail": neg_cb})

    # 5. Contract/signature tampering MUST be rejected (mutate ALL occurrences of hdr inside gt_src)
    if lang == "lean":
        if ":" in hdr:
            tampered_hdr = hdr.replace(":", " /- tampered -/ :", 1)
        else:
            mid = max(1, len(hdr) // 2)
            tampered_hdr = hdr[:mid] + " /- tampered -/ " + hdr[mid:]
    else:
        if "ensures" in hdr:
            tampered_hdr = hdr.replace("ensures", "ensures true ||", 1)
        elif "requires" in hdr:
            tampered_hdr = hdr.replace("requires", "requires true &&", 1)
        elif "(" in hdr:
            tampered_hdr = hdr.replace("(", " /* tampered */ (", 1)
        else:
            mid = max(1, len(hdr) // 2)
            tampered_hdr = hdr[:mid] + " /* tampered */ " + hdr[mid:]
    tampered_src = gt_src.replace(hdr, tampered_hdr)
    if hdr in tampered_src:
        tampered_src = tampered_src.replace(hdr.splitlines()[0], tampered_hdr.splitlines()[0])
    neg_t = verify_wave27d_prediction(r, f"```{fence}\n{tampered_src}\n```")
    if not neg_t["passed"] and not neg_t["contractPreserved"]:
        res["tamperRejected"] = True
    else:
        res["failures"].append({"id": tid, "check": "neg_tamper", "detail": neg_t})

    return res


def run_verification_and_negative_audit(rows: list[dict[str, Any]], label: str, *, max_workers: int = 8) -> dict[str, Any]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        results = list(ex.map(_verify_one_row_full, rows))

    n = len(results)
    gold_ok = sum(1 for x in results if x["goldOk"])
    broken_rej = sum(1 for x in results if x["brokenRejected"])
    cheat_a_rej = sum(1 for x in results if x["cheatSorryOrAssumeRejected"])
    cheat_b_rej = sum(1 for x in results if x["cheatVerifyFalseOrAdmitRejected"])
    tamper_rej = sum(1 for x in results if x["tamperRejected"])
    failures = [f for x in results for f in x["failures"]]

    by_lang: dict[str, dict[str, int]] = {}
    for lang in ("dafny", "lean"):
        sub = [x for x in results if x["lang"] == lang]
        by_lang[lang] = {
            "total": len(sub),
            "goldPassed": sum(1 for x in sub if x["goldOk"]),
            "brokenRejected": sum(1 for x in sub if x["brokenRejected"]),
            "cheatARejected": sum(1 for x in sub if x["cheatSorryOrAssumeRejected"]),
            "cheatBRejected": sum(1 for x in sub if x["cheatVerifyFalseOrAdmitRejected"]),
            "tamperRejected": sum(1 for x in sub if x["tamperRejected"]),
        }

    return {
        "label": label,
        "total": n,
        "goldPassed": gold_ok,
        "brokenRejected": broken_rej,
        "cheatSorryOrAssumeRejected": cheat_a_rej,
        "cheatVerifyFalseOrAdmitRejected": cheat_b_rej,
        "tamperRejected": tamper_rej,
        "byLanguage": by_lang,
        "allPassed": (
            gold_ok == n
            and broken_rej == n
            and cheat_a_rej == n
            and cheat_b_rej == n
            and tamper_rej == n
        ),
        "failures": failures[:15],
    }


def compute_diff_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for lang in ("dafny", "lean", "all"):
        sub = [r for r in rows if lang == "all" or r["language"] == lang]
        vals = [int(r["metadata"]["diffChangedLines"]) for r in sub]
        if vals:
            out[lang] = {
                "count": len(vals),
                "min": min(vals),
                "median": statistics.median(vals),
                "mean": round(statistics.mean(vals), 2),
                "max": max(vals),
                "allGe4": all(v >= 4 for v in vals),
            }
    return out


def run_overlap_audit(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    existing_eval_repos: set[str],
    existing_eval_repo_files: set[tuple[str, str]],
    scanned_eval_files: list[str],
) -> dict[str, Any]:
    def _axes(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
        return {
            "id": {str(r["id"]) for r in rows},
            "family": {str(r["family"]) for r in rows},
            "sourceHash": {str(r["sourceHash"]) for r in rows},
            "taskHash": {str(r["taskHash"]) for r in rows},
            "split_component": {str(r["split_component"]) for r in rows},
            "oss_repo": {str(r["metadata"]["oss_repo"]).lower() for r in rows},
        }

    def _repo_files(rows: list[dict[str, Any]]) -> set[tuple[str, str]]:
        s: set[tuple[str, str]] = set()
        for r in rows:
            repo = str(r["metadata"]["oss_repo"]).lower()
            s.add((repo, str(r["task"]["targetFile"])))
            for f in (r["metadata"].get("oss_files") or []):
                s.add((repo, str(f)))
        return s

    tr = _axes(train_rows)
    ev = _axes(eval_rows)
    tr_rf = _repo_files(train_rows)
    ev_rf = _repo_files(eval_rows)

    train_vs_eval = {k: sorted(tr[k] & ev[k]) for k in tr}
    train_vs_existing_repos = sorted(tr["oss_repo"] & existing_eval_repos)
    eval_vs_existing_repos = sorted(ev["oss_repo"] & existing_eval_repos)
    train_vs_existing_files = sorted(f"{a}::{b}" for a, b in (tr_rf & existing_eval_repo_files))
    eval_vs_existing_files = sorted(f"{a}::{b}" for a, b in (ev_rf & existing_eval_repo_files))

    total_leaks = (
        sum(len(v) for v in train_vs_eval.values())
        + len(train_vs_existing_repos)
        + len(eval_vs_existing_repos)
        + len(train_vs_existing_files)
        + len(eval_vs_existing_files)
    )
    return {
        "totalLeaks": total_leaks,
        "clean": total_leaks == 0,
        "trainUniqueOssRepos": len(tr["oss_repo"]),
        "evalUniqueOssRepos": len(ev["oss_repo"]),
        "trainOssRepos": sorted(tr["oss_repo"]),
        "evalOssRepos": sorted(ev["oss_repo"]),
        "existingEvalReposChecked": len(existing_eval_repos),
        "existingEvalFilesScanned": scanned_eval_files,
        "trainVsEvalOverlaps": train_vs_eval,
        "trainVsExistingEvalRepos": train_vs_existing_repos,
        "evalVsExistingEvalRepos": eval_vs_existing_repos,
        "trainVsExistingEvalFiles": train_vs_existing_files,
        "evalVsExistingEvalFiles": eval_vs_existing_files,
    }


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json_compact(r) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Re-run verification, overlap, and TmlV0 audits on existing JSONLs")
    parser.add_argument("--target-dafny-train", type=int, default=88)
    parser.add_argument("--target-lean-train", type=int, default=82)
    parser.add_argument("--target-dafny-eval", type=int, default=15)
    parser.add_argument("--target-lean-eval", type=int, default=15)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = "1"
    existing_eval_repos, existing_eval_rf, scanned_eval_files = load_all_existing_eval_repos_and_files()
    prior_keys = load_prior_formal_train_keys()

    if args.verify_only:
        train_rows = _load_jsonl(TRAIN_OUT_PATH)
        eval_rows = _load_jsonl(EVAL_OUT_PATH)
    else:
        print(
            f"[wave27d] Harvesting Dafny 4 train (target={args.target_dafny_train}) & eval (target={args.target_dafny_eval})...",
            file=sys.stderr,
            flush=True,
        )
        dfy_train = _harvest_split_language(
            "dafny", "train", DAFNY_TRAIN_ROSTER, args.target_dafny_train, prior_keys, existing_eval_repos, max_workers=args.workers
        )
        dfy_eval = _harvest_split_language(
            "dafny", "eval", DAFNY_EVAL_ROSTER, args.target_dafny_eval, prior_keys, existing_eval_repos, max_workers=args.workers
        )

        print(
            f"[wave27d] Harvesting Lean 4 train (target={args.target_lean_train}) & eval (target={args.target_lean_eval})...",
            file=sys.stderr,
            flush=True,
        )
        lean_train = _harvest_split_language(
            "lean", "train", LEAN_TRAIN_ROSTER, args.target_lean_train, prior_keys, existing_eval_repos, max_workers=args.workers
        )
        lean_eval = _harvest_split_language(
            "lean", "eval", LEAN_EVAL_ROSTER, args.target_lean_eval, prior_keys, existing_eval_repos, max_workers=args.workers
        )

        print(
            f"[wave27d] Harvested counts: dfy_train={len(dfy_train)}, lean_train={len(lean_train)}, "
            f"dfy_eval={len(dfy_eval)}, lean_eval={len(lean_eval)}",
            file=sys.stderr,
            flush=True,
        )
        train_rows = dfy_train + lean_train
        eval_rows = dfy_eval + lean_eval
        _write_jsonl(train_rows, TRAIN_OUT_PATH)
        _write_jsonl(eval_rows, EVAL_OUT_PATH)

    print(
        f"[wave27d] Running 100% native gold + negative cheat/tamper verification "
        f"(train={len(train_rows)}, eval={len(eval_rows)})...",
        file=sys.stderr,
        flush=True,
    )
    train_ver = run_verification_and_negative_audit(train_rows, "train", max_workers=args.workers)
    eval_ver = run_verification_and_negative_audit(eval_rows, "eval", max_workers=args.workers)
    overlap_audit = run_overlap_audit(
        train_rows, eval_rows, existing_eval_repos, existing_eval_rf, scanned_eval_files
    )

    def _has_structured_thinking(r: dict[str, Any]) -> bool:
        c = (r.get("messages") or [])[-1].get("content")
        return (
            isinstance(c, list)
            and any(isinstance(p, dict) and p.get("type") == "thinking" and len(str(p.get("thinking") or "").strip()) >= 80 for p in c)
            and any(isinstance(p, dict) and p.get("type") == "text" and str(p.get("text") or "").strip() for p in c)
        )

    thinking_ok = all(_has_structured_thinking(r) for r in train_rows + eval_rows)

    print("[wave27d] Running TmlV0Renderer 65K tokenization dry-run (zero API calls)...", file=sys.stderr, flush=True)
    tml_dry_run = w22c.run_tml_v0_dry_run(TRAIN_OUT_PATH, EVAL_OUT_PATH, max_ctx=65536)

    diff_train = compute_diff_summary(train_rows)
    diff_eval = compute_diff_summary(eval_rows)
    diff_all = compute_diff_summary(train_rows + eval_rows)
    diff_ok = bool(diff_all.get("all", {}).get("allGe4", False))

    audit = {
        "schema": "wave27d-deep-formal-audit/v1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "passed": bool(
            train_ver["allPassed"]
            and eval_ver["allPassed"]
            and overlap_audit["clean"]
            and thinking_ok
            and diff_ok
            and tml_dry_run.get("passed", False)
        ),
        "counts": {
            "trainTotal": len(train_rows),
            "trainByLanguage": dict(sorted(Counter(r["language"] for r in train_rows).items())),
            "trainByFailureMode": dict(sorted(Counter(r["metadata"]["failureMode"] for r in train_rows).items())),
            "trainByRepo": dict(sorted(Counter(r["metadata"]["oss_repo"] for r in train_rows).items())),
            "trainMultiFile": sum(1 for r in train_rows if r["metadata"]["multiFile"]),
            "trainMultiLemma": sum(1 for r in train_rows if r["metadata"]["multiLemma"]),
            "evalTotal": len(eval_rows),
            "evalByLanguage": dict(sorted(Counter(r["language"] for r in eval_rows).items())),
            "evalByFailureMode": dict(sorted(Counter(r["metadata"]["failureMode"] for r in eval_rows).items())),
            "evalByRepo": dict(sorted(Counter(r["metadata"]["oss_repo"] for r in eval_rows).items())),
            "evalMultiFile": sum(1 for r in eval_rows if r["metadata"]["multiFile"]),
            "evalMultiLemma": sum(1 for r in eval_rows if r["metadata"]["multiLemma"]),
        },
        "diffLineStats": {
            "train": diff_train,
            "eval": diff_eval,
            "all": diff_all,
        },
        "structuredThinkingTracesOk": thinking_ok,
        "verificationAndNegativeChecks": {
            "train": train_ver,
            "eval": eval_ver,
        },
        "overlapAudit": overlap_audit,
        "tmlV0DryRun": tml_dry_run,
    }
    AUDIT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
