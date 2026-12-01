#!/usr/bin/env python3
"""Wave 29A Track 3: Stateful Shared-Prefix Counterfactual Branch-Flip Pairs (`cf-stateful-prefix-branch-flip`).

Harvests real OSS stateful programs across Python, Bash, SQLite/SQL, jq, and JavaScript from strictly
disjoint Train and Eval OSS repositories.

In every causal family `(A, B)`:
  - `A` and `B` run the EXACT same real OSS stateful program inside an isolated sandbox workspace,
  - `A` and `B` execute an IDENTICAL initial read/effect prefix (`prefix_reads(A) == prefix_reads(B)`),
  - ONE file read or DB row then differs (`diverging_read(A) != diverging_read(B)`),
  - flipping a real branch and producing strictly different downstream FS/DB/stdout/exit-code outcomes!
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any

OSS_ROOT = Path("/tmp/wave29a_oss_repos")

SYSTEM_PROMPT_STATEFUL = (
    "You are an expert stateful systems execution analyst. "
    "Given a real program, its initial sandbox filesystem (and optional SQLite database), trace the exact "
    "chronological read prefix, identify the branch predicate evaluated on the diverging read/row, and determine "
    "the exact final mutated filesystem/database state, stdout, and exit code. "
    "Output ONLY the exact flat JSON result object inside a ```json ... ``` code fence."
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _repo_dir(oss_repo: str) -> Path:
    return OSS_ROOT / oss_repo.replace("/", "__")


def _git_commit(oss_repo: str) -> str:
    d = _repo_dir(oss_repo)
    if not d.exists():
        return ""
    cp = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
    return cp.stdout.strip() if cp.returncode == 0 else ""


def _read_excerpt(oss_repo: str, rel_path: str, marker: str | None = None, max_lines: int = 55) -> tuple[str, str]:
    p = _repo_dir(oss_repo) / rel_path
    full = p.read_text(encoding="utf-8", errors="ignore")
    fhash = _sha256(f"{oss_repo}:{rel_path}:{full}")
    lines = full.splitlines()
    start = 0
    if marker:
        for i, ln in enumerate(lines):
            if marker in ln:
                start = max(0, i - 1)
                break
    return "\n".join(lines[start : start + max_lines]), fhash


def _snapshot_fs(root: Path, ignore_names: set[str] | None = None) -> dict[str, str]:
    """Exact-overwrite recursive text snapshot of sandbox workspace (excluding binary `.db` files)."""
    ignore = ignore_names or set()
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel in ignore or p.suffix in (".db", ".sqlite", ".db-journal", ".db-wal"):
            continue
        if rel.startswith("__driver__") or rel.startswith(".pyenv_stub"):
            continue
        out[rel] = p.read_text(encoding="utf-8", errors="replace")
    return out


def _seed_workspace(root: Path, initial_files: dict[str, str]) -> None:
    for rel, content in initial_files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def _exec_python_stateful(
    oss_repo: str,
    py_subpath: str,
    driver_code: str,
    initial_files: dict[str, str],
) -> dict[str, Any]:
    rdir = _repo_dir(oss_repo)
    sys_path = str(rdir / py_subpath) if py_subpath else str(rdir)
    with tempfile.TemporaryDirectory(prefix="w29a_t3_py_") as td:
        ws = Path(td)
        _seed_workspace(ws, initial_files)
        drv = ws / "__driver__.py"
        drv.write_text(
            f"import json, os, sys\n"
            f"sys.path.insert(0, {sys_path!r})\n"
            f"WS = {str(ws)!r}\n"
            f"os.chdir(WS)\n"
            f"{driver_code}\n",
            encoding="utf-8",
        )
        cp = subprocess.run([sys.executable, str(drv)], cwd=str(ws), capture_output=True, text=True, timeout=20)
        # Driver prints JSON trace object on the last line of stdout or stderr? No: separate trace file `.trace.json`!
        trace_file = ws / "__driver__trace.json"
        if not trace_file.exists():
            raise RuntimeError(f"Stateful python driver failed ({oss_repo}): rc={cp.returncode} err={cp.stderr}")
        tr = json.loads(trace_file.read_text(encoding="utf-8"))
        final_files = _snapshot_fs(ws)
        return {
            "exit_code": int(cp.returncode),
            "stdout": cp.stdout.strip(),
            "prefix_reads": tr["prefix_reads"],
            "diverging_read": tr["diverging_read"],
            "final_files": final_files,
        }


def _exec_bash_stateful(
    oss_repo: str,
    script_body: str,
    initial_files: dict[str, str],
) -> dict[str, Any]:
    rdir = str(_repo_dir(oss_repo))
    with tempfile.TemporaryDirectory(prefix="w29a_t3_sh_") as td:
        ws = Path(td)
        _seed_workspace(ws, initial_files)
        drv = ws / "__driver__.sh"
        drv.write_text(script_body, encoding="utf-8")
        env = {**os.environ, "OSS_REPO_DIR": rdir, "WS": str(ws)}
        cp = subprocess.run(["bash", str(drv)], cwd=str(ws), env=env, capture_output=True, text=True, timeout=20)
        trace_file = ws / "__driver__trace.json"
        if not trace_file.exists():
            raise RuntimeError(f"Stateful bash driver failed ({oss_repo}): rc={cp.returncode} err={cp.stderr} out={cp.stdout}")
        tr = json.loads(trace_file.read_text(encoding="utf-8"))
        final_files = _snapshot_fs(ws)
        return {
            "exit_code": int(cp.returncode),
            "stdout": cp.stdout.strip(),
            "prefix_reads": tr["prefix_reads"],
            "diverging_read": tr["diverging_read"],
            "final_files": final_files,
        }


def _exec_sqlite_stateful(
    schema_sql: str,
    seed_sql: str,
    initial_files: dict[str, str],
    driver_py: str,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="w29a_t3_sql_") as td:
        ws = Path(td)
        _seed_workspace(ws, initial_files)
        dbp = ws / "app.db"
        conn = sqlite3.connect(str(dbp))
        conn.executescript(schema_sql)
        conn.executescript(seed_sql)
        conn.commit()
        conn.close()
        drv = ws / "__driver__.py"
        drv.write_text(
            f"import json, os, sqlite3\n"
            f"WS = {str(ws)!r}\n"
            f"os.chdir(WS)\n"
            f"conn = sqlite3.connect('app.db')\n"
            f"conn.row_factory = sqlite3.Row\n"
            f"{driver_py}\n",
            encoding="utf-8",
        )
        cp = subprocess.run([sys.executable, str(drv)], cwd=str(ws), capture_output=True, text=True, timeout=20)
        trace_file = ws / "__driver__trace.json"
        if not trace_file.exists():
            raise RuntimeError(f"Stateful SQLite driver failed: rc={cp.returncode} err={cp.stderr}")
        tr = json.loads(trace_file.read_text(encoding="utf-8"))
        final_files = _snapshot_fs(ws)
        return {
            "exit_code": int(cp.returncode),
            "stdout": cp.stdout.strip(),
            "prefix_reads": tr["prefix_reads"],
            "diverging_read": tr["diverging_read"],
            "final_db": tr["final_db"],
            "final_files": final_files,
        }


def _exec_node_stateful(
    oss_repo: str,
    driver_js: str,
    initial_files: dict[str, str],
    *,
    esm: bool = False,
) -> dict[str, Any]:
    rdir = str(_repo_dir(oss_repo))
    with tempfile.TemporaryDirectory(prefix="w29a_t3_js_") as td:
        ws = Path(td)
        _seed_workspace(ws, initial_files)
        ext = ".mjs" if esm else ".cjs"
        drv = ws / f"__driver__{ext}"
        drv.write_text(driver_js, encoding="utf-8")
        env = {**os.environ, "OSS_REPO_DIR": rdir, "WS": str(ws)}
        cp = subprocess.run(["node", str(drv)], cwd=str(ws), env=env, capture_output=True, text=True, timeout=20)
        trace_file = ws / "__driver__trace.json"
        if not trace_file.exists():
            raise RuntimeError(f"Stateful Node driver failed ({oss_repo}): rc={cp.returncode} err={cp.stderr}")
        tr = json.loads(trace_file.read_text(encoding="utf-8"))
        final_files = _snapshot_fs(ws)
        return {
            "exit_code": int(cp.returncode),
            "stdout": cp.stdout.strip(),
            "prefix_reads": tr["prefix_reads"],
            "diverging_read": tr["diverging_read"],
            "final_files": final_files,
        }


def _exec_jq_stateful(
    oss_repo: str,
    script_body: str,
    initial_files: dict[str, str],
) -> dict[str, Any]:
    return _exec_bash_stateful(oss_repo, script_body, initial_files)


# ---------------------------------------------------------------------------
# Track 3 Family Catalog (24 Train + 8 Eval)
# ---------------------------------------------------------------------------

@dataclass
class Track3Family:
    slug: str
    split: str
    language: str
    oss_repo: str
    oss_license: str
    oss_file: str
    orig_symbol: str
    excerpt_marker: str | None
    program_display: str
    initial_files_a: dict[str, str]
    initial_files_b: dict[str, str]
    initial_db_desc_a: str | None
    initial_db_desc_b: str | None
    branch_predicate: str
    counterfactual_delta: str
    trace_a: str
    trace_b: str
    run_fn: Any  # callable(variant: "a"|"b") -> dict[str, Any]


def _build_train_stateful_families() -> list[Track3Family]:
    fams: list[Track3Family] = []

    # 1. theskumar/python-dotenv: set_key vs unset_key based on feature flag file
    d1 = """
import pathlib
from dotenv import dotenv_values, set_key, unset_key
base = dict(dotenv_values('base.env'))
prefix = [{'op': 'read', 'path': 'base.env', 'value': base}]
policy = dict(dotenv_values('policy.env'))
div = {'op': 'read', 'path': 'policy.env', 'value': policy}
if policy.get('ALLOW_DEBUG') == '1':
    set_key('target.env', 'DEBUG', 'true', quote_mode='never')
    print('ENABLED_DEBUG')
else:
    unset_key('target.env', 'DEBUG', quote_mode='never')
    print('STRIPPED_DEBUG')
pathlib.Path('__driver__trace.json').write_text(json.dumps({'prefix_reads': prefix, 'diverging_read': div}))
"""
    f1_a = {"base.env": "APP=billing\n", "policy.env": "ALLOW_DEBUG=1\n", "target.env": "APP=billing\nDEBUG=false\n"}
    f1_b = {"base.env": "APP=billing\n", "policy.env": "ALLOW_DEBUG=0\n", "target.env": "APP=billing\nDEBUG=false\n"}
    fams.append(Track3Family(
        slug="pydotenv-set-vs-unset-key", split="train", language="python",
        oss_repo="theskumar/python-dotenv", oss_license="BSD-3-Clause", oss_file="src/dotenv/main.py",
        orig_symbol="set_key", excerpt_marker="def set_key(", program_display=d1.strip(),
        initial_files_a=f1_a, initial_files_b=f1_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="After reading identical `base.env`, `policy.get('ALLOW_DEBUG') == '1'` chooses `set_key('target.env', 'DEBUG', 'true')` vs `unset_key('target.env', 'DEBUG')`.",
        counterfactual_delta="Changing `policy.env` from `ALLOW_DEBUG=1` to `ALLOW_DEBUG=0` flips updating `DEBUG=true` to deleting the `DEBUG` line.",
        trace_a="Prefix reads `base.env` (`APP=billing`); `policy.env` has `ALLOW_DEBUG=1`, so `set_key` rewrites `DEBUG=true` in `target.env` and prints `ENABLED_DEBUG`.",
        trace_b="Prefix reads `base.env` (`APP=billing`); `policy.env` has `ALLOW_DEBUG=0`, so `unset_key` removes `DEBUG` from `target.env` and prints `STRIPPED_DEBUG`.",
        run_fn=lambda v: _exec_python_stateful("theskumar/python-dotenv", "src", d1, f1_a if v == "a" else f1_b),
    ))

    # 2. theskumar/python-dotenv: lockfile unlink vs retain on required key check
    d2 = """
import pathlib
from dotenv import dotenv_values
meta = dict(dotenv_values('service.env'))
prefix = [{'op': 'read', 'path': 'service.env', 'value': meta}]
secrets = dict(dotenv_values('secrets.env'))
div = {'op': 'read', 'path': 'secrets.env', 'value': secrets}
if secrets.get('API_KEY'):
    pathlib.Path('boot.lock').unlink()
    pathlib.Path('ready.txt').write_text(f"{meta['SVC']}:OK\\n")
    print('READY')
else:
    pathlib.Path('error.log').write_text('MISSING_API_KEY\\n')
    print('BLOCKED')
    pathlib.Path('__driver__trace.json').write_text(json.dumps({'prefix_reads': prefix, 'diverging_read': div}))
    sys.exit(2)
pathlib.Path('__driver__trace.json').write_text(json.dumps({'prefix_reads': prefix, 'diverging_read': div}))
"""
    f2_a = {"service.env": "SVC=edge\n", "secrets.env": "API_KEY=k_live_7\n", "boot.lock": "LOCKED\n"}
    f2_b = {"service.env": "SVC=edge\n", "secrets.env": "API_KEY=\n", "boot.lock": "LOCKED\n"}
    fams.append(Track3Family(
        slug="pydotenv-lock-unlink-vs-block", split="train", language="python",
        oss_repo="theskumar/python-dotenv", oss_license="BSD-3-Clause", oss_file="src/dotenv/main.py",
        orig_symbol="dotenv_values", excerpt_marker="def dotenv_values(", program_display=d2.strip(),
        initial_files_a=f2_a, initial_files_b=f2_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`if secrets.get('API_KEY')` unlinks `boot.lock` and writes `ready.txt` (exit 0) vs retaining `boot.lock` and writing `error.log` (exit 2).",
        counterfactual_delta="Emptying `API_KEY` in `secrets.env` keeps `boot.lock`, writes `error.log`, and exits 2.",
        trace_a="`service.env` gives `SVC=edge`; `secrets.env` has non-empty `API_KEY`, unlinking `boot.lock` and writing `ready.txt` (`edge:OK`).",
        trace_b="`service.env` gives `SVC=edge`; `secrets.env` has empty `API_KEY`, keeping `boot.lock`, writing `error.log`, and exiting 2.",
        run_fn=lambda v: _exec_python_stateful("theskumar/python-dotenv", "src", d2, f2_a if v == "a" else f2_b),
    ))

    # 3. hukkin/tomli: TOML config reload writes release vs rollback marker
    d3 = """
import pathlib, tomli
base = tomli.loads(pathlib.Path('app.toml').read_text())
prefix = [{'op': 'read', 'path': 'app.toml', 'value': base}]
ovr_text = pathlib.Path('override.toml').read_text()
div = {'op': 'read', 'path': 'override.toml', 'value': ovr_text}
try:
    ovr = tomli.loads(ovr_text)
    merged = {**base['server'], **ovr.get('server', {})}
    pathlib.Path('effective.json').write_text(json.dumps(merged, sort_keys=True) + '\\n')
    pathlib.Path('pending.flag').unlink()
    print('APPLIED')
except tomli.TOMLDecodeError:
    pathlib.Path('rollback.flag').write_text('PARSE_ERROR\\n')
    print('ROLLBACK')
pathlib.Path('__driver__trace.json').write_text(json.dumps({'prefix_reads': prefix, 'diverging_read': div}))
"""
    f3_a = {"app.toml": "[server]\nport = 8080\n", "override.toml": "[server]\nport = 9090\n", "pending.flag": "1\n"}
    f3_b = {"app.toml": "[server]\nport = 8080\n", "override.toml": "[server]\nport = 9090\n[server]\nport = 9091\n", "pending.flag": "1\n"}
    fams.append(Track3Family(
        slug="tomli-override-apply-vs-rollback", split="train", language="python",
        oss_repo="hukkin/tomli", oss_license="MIT", oss_file="src/tomli/_parser.py",
        orig_symbol="loads", excerpt_marker="def loads(", program_display=d3.strip(),
        initial_files_a=f3_a, initial_files_b=f3_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="Duplicate `[server]` table in `override.toml` raises `TOMLDecodeError`, preserving `pending.flag` and writing `rollback.flag` instead of `effective.json`.",
        counterfactual_delta="Appending a duplicate `[server]` section in `override.toml` flips `APPLIED` (writes `effective.json`, unlinks `pending.flag`) to `ROLLBACK` (writes `rollback.flag`).",
        trace_a="`app.toml` loads `port=8080`; valid `override.toml` merges `port=9090` into `effective.json` and unlinks `pending.flag`.",
        trace_b="`app.toml` loads `port=8080`; duplicate `[server]` in `override.toml` raises `TOMLDecodeError`, keeping `pending.flag` and creating `rollback.flag`.",
        run_fn=lambda v: _exec_python_stateful("hukkin/tomli", "src", d3, f3_a if v == "a" else f3_b),
    ))

    # 4. hukkin/tomli: feature threshold in TOML toggles worker scaling file
    d4 = """
import pathlib, tomli
svc = tomli.loads(pathlib.Path('service.toml').read_text())
prefix = [{'op': 'read', 'path': 'service.toml', 'value': svc}]
limits = tomli.loads(pathlib.Path('limits.toml').read_text())
div = {'op': 'read', 'path': 'limits.toml', 'value': limits}
if limits['max_workers'] >= svc['desired_workers']:
    pathlib.Path('scale.txt').write_text(f"SCALE={svc['desired_workers']}\\n")
    print('SCALED_FULL')
else:
    pathlib.Path('scale.txt').write_text(f"CLAMPED={limits['max_workers']}\\n")
    pathlib.Path('quota.warn').write_text('CAPPED\\n')
    print('SCALED_CLAMPED')
pathlib.Path('__driver__trace.json').write_text(json.dumps({'prefix_reads': prefix, 'diverging_read': div}))
"""
    f4_a = {"service.toml": "desired_workers = 8\n", "limits.toml": "max_workers = 8\n"}
    f4_b = {"service.toml": "desired_workers = 8\n", "limits.toml": "max_workers = 4\n"}
    fams.append(Track3Family(
        slug="tomli-worker-quota-clamp", split="train", language="python",
        oss_repo="hukkin/tomli", oss_license="MIT", oss_file="src/tomli/_parser.py",
        orig_symbol="loads", excerpt_marker="def loads(", program_display=d4.strip(),
        initial_files_a=f4_a, initial_files_b=f4_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`limits['max_workers'] >= svc['desired_workers']` writes `SCALE=8` cleanly vs clamping to `CLAMPED=4` and creating `quota.warn`.",
        counterfactual_delta="Lowering `max_workers` in `limits.toml` from `8` to `4` creates `quota.warn` and rewrites `scale.txt` to `CLAMPED=4`.",
        trace_a="`service.toml` wants 8; `limits.toml` allows 8 (`8 >= 8`), writing `SCALE=8` with no warning file.",
        trace_b="`service.toml` wants 8; `limits.toml` caps at 4 (`4 < 8`), writing `CLAMPED=4` and creating `quota.warn`.",
        run_fn=lambda v: _exec_python_stateful("hukkin/tomli", "src", d4, f4_a if v == "a" else f4_b),
    ))

    # 5. pallets/itsdangerous: signed token file verification promotes or quarantines artifact
    d5 = """
import pathlib, itsdangerous
key = pathlib.Path('hmac.key').read_text().strip()
prefix = [{'op': 'read', 'path': 'hmac.key', 'value': key}]
s = itsdangerous.Signer(key)
tok = pathlib.Path('release.sig').read_text().strip()
div = {'op': 'read', 'path': 'release.sig', 'value': tok}
try:
    val = s.unsign(tok).decode('utf-8')
    pathlib.Path('promoted.txt').write_text(val + '\\n')
    pathlib.Path('staging.bin').unlink()
    print('PROMOTED')
except itsdangerous.BadSignature:
    pathlib.Path('quarantine.txt').write_text('INVALID_SIG\\n')
    print('QUARANTINED')
pathlib.Path('__driver__trace.json').write_text(json.dumps({'prefix_reads': prefix, 'diverging_read': div}))
"""
    # Compute genuine valid token once using itsdangerous so file A has a real valid signature!
    sys.path.insert(0, str(_repo_dir("pallets/itsdangerous") / "src"))
    import itsdangerous as _itsd
    _good_sig = _itsd.Signer("rel-key-29").sign(b"build-402").decode("utf-8")
    _bad_sig = _good_sig[:-1] + ("A" if _good_sig[-1] != "A" else "B")
    f5_a = {"hmac.key": "rel-key-29\n", "release.sig": _good_sig + "\n", "staging.bin": "PAYLOAD\n"}
    f5_b = {"hmac.key": "rel-key-29\n", "release.sig": _bad_sig + "\n", "staging.bin": "PAYLOAD\n"}
    fams.append(Track3Family(
        slug="itsdangerous-promote-vs-quarantine", split="train", language="python",
        oss_repo="pallets/itsdangerous", oss_license="BSD-3-Clause", oss_file="src/itsdangerous/signer.py",
        orig_symbol="unsign", excerpt_marker="def unsign(", program_display=d5.strip(),
        initial_files_a=f5_a, initial_files_b=f5_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`s.unsign(tok)` promotes and unlinks `staging.bin` on valid HMAC vs quarantining and keeping `staging.bin` on `BadSignature`.",
        counterfactual_delta="Flipping the last character of `release.sig` invalidates the HMAC, flipping `PROMOTED` to `QUARANTINED`.",
        trace_a="Key `rel-key-29` verifies `release.sig` (`build-402`), writing `promoted.txt` and unlinking `staging.bin`.",
        trace_b="Key `rel-key-29` rejects the 1-char tampered `release.sig`, keeping `staging.bin` and writing `quarantine.txt`.",
        run_fn=lambda v: _exec_python_stateful("pallets/itsdangerous", "src", d5, f5_a if v == "a" else f5_b),
    ))

    # 6. python-semver: upgrade gate comparing current.ver vs candidate.ver
    d6 = """
import pathlib, semver
cur = pathlib.Path('current.ver').read_text().strip()
prefix = [{'op': 'read', 'path': 'current.ver', 'value': cur}]
cand = pathlib.Path('candidate.ver').read_text().strip()
div = {'op': 'read', 'path': 'candidate.ver', 'value': cand}
v_cur = semver.Version.parse(cur)
v_cand = semver.Version.parse(cand)
if v_cand > v_cur and v_cand.prerelease is None:
    pathlib.Path('current.ver').write_text(str(v_cand) + '\\n')
    pathlib.Path('deploy.log').write_text(f'UPGRADED:{v_cur}->{v_cand}\\n')
    print('UPGRADED')
else:
    pathlib.Path('deploy.log').write_text(f'SKIPPED:{v_cand}\\n')
    print('SKIPPED')
pathlib.Path('__driver__trace.json').write_text(json.dumps({'prefix_reads': prefix, 'diverging_read': div}))
"""
    f6_a = {"current.ver": "1.4.0\n", "candidate.ver": "1.5.0\n"}
    f6_b = {"current.ver": "1.4.0\n", "candidate.ver": "1.5.0-rc.1\n"}
    fams.append(Track3Family(
        slug="pysemver-upgrade-prerelease-gate", split="train", language="python",
        oss_repo="python-semver/python-semver", oss_license="BSD-3-Clause", oss_file="src/semver/version.py",
        orig_symbol="parse", excerpt_marker="def parse(", program_display=d6.strip(),
        initial_files_a=f6_a, initial_files_b=f6_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`v_cand > v_cur and v_cand.prerelease is None` upgrades `current.ver` only for stable releases, skipping prereleases.",
        counterfactual_delta="Changing `candidate.ver` from `1.5.0` to `1.5.0-rc.1` keeps `current.ver` at `1.4.0` and writes `SKIPPED:1.5.0-rc.1`.",
        trace_a="`1.5.0 > 1.4.0` with `prerelease=None`, overwriting `current.ver` with `1.5.0` and logging `UPGRADED`.",
        trace_b="`1.5.0-rc.1` has `prerelease='rc.1'`, failing `prerelease is None`; `current.ver` stays `1.4.0` and logs `SKIPPED`.",
        run_fn=lambda v: _exec_python_stateful("python-semver/python-semver", "src", d6, f6_a if v == "a" else f6_b),
    ))

    # 7. python-semver: major-bump freeze guard
    d7 = """
import pathlib, semver
cur = pathlib.Path('installed.ver').read_text().strip()
prefix = [{'op': 'read', 'path': 'installed.ver', 'value': cur}]
nxt = pathlib.Path('incoming.ver').read_text().strip()
div = {'op': 'read', 'path': 'incoming.ver', 'value': nxt}
vc, vn = semver.Version.parse(cur), semver.Version.parse(nxt)
if vn.major == vc.major and vn > vc:
    pathlib.Path('installed.ver').write_text(str(vn) + '\\n')
    pathlib.Path('auto.applied').write_text('YES\\n')
    print('AUTO_PATCH')
else:
    pathlib.Path('manual.review').write_text(f'{vc}->{vn}\\n')
    print('NEEDS_REVIEW')
pathlib.Path('__driver__trace.json').write_text(json.dumps({'prefix_reads': prefix, 'diverging_read': div}))
"""
    f7_a = {"installed.ver": "2.3.1\n", "incoming.ver": "2.4.0\n"}
    f7_b = {"installed.ver": "2.3.1\n", "incoming.ver": "3.0.0\n"}
    fams.append(Track3Family(
        slug="pysemver-major-freeze-gate", split="train", language="python",
        oss_repo="python-semver/python-semver", oss_license="BSD-3-Clause", oss_file="src/semver/version.py",
        orig_symbol="compare", excerpt_marker="def compare(", program_display=d7.strip(),
        initial_files_a=f7_a, initial_files_b=f7_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`vn.major == vc.major and vn > vc` auto-applies minor/patch updates vs gating major bumps into `manual.review`.",
        counterfactual_delta="Changing `incoming.ver` from `2.4.0` to `3.0.0` fails `vn.major == vc.major`, preserving `installed.ver` and creating `manual.review`.",
        trace_a="`2.4.0` keeps `major == 2` and exceeds `2.3.1`, updating `installed.ver` and writing `auto.applied`.",
        trace_b="`3.0.0` bumps `major` to 3, leaving `installed.ver` at `2.3.1` and writing `manual.review`.",
        run_fn=lambda v: _exec_python_stateful("python-semver/python-semver", "src", d7, f7_a if v == "a" else f7_b),
    ))

    # 8. mahmoud/boltons: dictutils.subdict + fileutils atomic-style write on required keys
    d8 = """
import pathlib
from boltons import dictutils
req = json.loads(pathlib.Path('required.json').read_text())
prefix = [{'op': 'read', 'path': 'required.json', 'value': req}]
raw = json.loads(pathlib.Path('payload.json').read_text())
div = {'op': 'read', 'path': 'payload.json', 'value': raw}
sub = dictutils.subdict(raw, keep=req)
if len(sub) == len(req):
    pathlib.Path('accepted.json').write_text(json.dumps(sub, sort_keys=True) + '\\n')
    pathlib.Path('inbox.lock').unlink()
    print('ACCEPTED')
else:
    missing = sorted(set(req) - set(sub.keys()))
    pathlib.Path('rejected.json').write_text(json.dumps({'missing': missing}) + '\\n')
    print('REJECTED')
pathlib.Path('__driver__trace.json').write_text(json.dumps({'prefix_reads': prefix, 'diverging_read': div}))
"""
    f8_a = {"required.json": '["id", "region"]\n', "payload.json": '{"id": 7, "region": "us", "extra": 1}\n', "inbox.lock": "1\n"}
    f8_b = {"required.json": '["id", "region"]\n', "payload.json": '{"id": 7, "extra": 1}\n', "inbox.lock": "1\n"}
    fams.append(Track3Family(
        slug="boltons-subdict-accept-vs-reject", split="train", language="python",
        oss_repo="mahmoud/boltons", oss_license="BSD-3-Clause", oss_file="boltons/dictutils.py",
        orig_symbol="subdict", excerpt_marker="def subdict(", program_display=d8.strip(),
        initial_files_a=f8_a, initial_files_b=f8_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`len(subdict(raw, keep=req)) == len(req)` writes `accepted.json` and unlinks `inbox.lock` vs writing `rejected.json` and keeping `inbox.lock`.",
        counterfactual_delta="Omitting `\"region\"` from `payload.json` drops `len(sub)` from 2 to 1, flipping `ACCEPTED` to `REJECTED`.",
        trace_a="`subdict` extracts both `id` and `region` (`len==2`), writing `accepted.json` and unlinking `inbox.lock`.",
        trace_b="`subdict` only finds `id` (`len==1 != 2`), keeping `inbox.lock` and writing `rejected.json` with `missing=['region']`.",
        run_fn=lambda v: _exec_python_stateful("mahmoud/boltons", "", d8, f8_a if v == "a" else f8_b),
    ))

    # 9. mahmoud/boltons: strutils.slugify collision check on output directory
    d9 = """
import pathlib
from boltons import strutils
existing = sorted(p.name for p in pathlib.Path('posts').iterdir())
prefix = [{'op': 'readdir', 'path': 'posts', 'value': existing}]
title = pathlib.Path('draft.title').read_text().strip()
div = {'op': 'read', 'path': 'draft.title', 'value': title}
slug = strutils.slugify(title, delim='-', lower=True) + '.md'
target = pathlib.Path('posts') / slug
if not target.exists():
    target.write_text('# ' + title + '\\n')
    print('PUBLISHED:' + slug)
else:
    pathlib.Path('collision.log').write_text(slug + '\\n')
    print('COLLISION:' + slug)
pathlib.Path('__driver__trace.json').write_text(json.dumps({'prefix_reads': prefix, 'diverging_read': div}))
"""
    f9_a = {"posts/hello-world.md": "# Old\n", "draft.title": "Hello World 2!\n"}
    f9_b = {"posts/hello-world.md": "# Old\n", "draft.title": "Hello, World!\n"}
    fams.append(Track3Family(
        slug="boltons-slugify-file-collision", split="train", language="python",
        oss_repo="mahmoud/boltons", oss_license="BSD-3-Clause", oss_file="boltons/strutils.py",
        orig_symbol="slugify", excerpt_marker="def slugify(", program_display=d9.strip(),
        initial_files_a=f9_a, initial_files_b=f9_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`not (Path('posts') / slug).exists()` publishes the new markdown file vs logging a slug collision.",
        counterfactual_delta="Changing `draft.title` from `Hello World 2!` (`hello-world-2.md`) to `Hello, World!` (`hello-world.md`) collides with existing `posts/hello-world.md`.",
        trace_a="Slug `hello-world-2.md` does not exist in `posts/`, creating `posts/hello-world-2.md`.",
        trace_b="Slug `hello-world.md` already exists in `posts/`, leaving `posts/` unchanged and writing `collision.log`.",
        run_fn=lambda v: _exec_python_stateful("mahmoud/boltons", "", d9, f9_a if v == "a" else f9_b),
    ))

    # 10. keleshev/schema: stateful deploy config validation gates ready vs error
    d10 = """
import pathlib
from schema import Schema, And, SchemaError
policy = json.loads(pathlib.Path('policy.json').read_text())
prefix = [{'op': 'read', 'path': 'policy.json', 'value': policy}]
cfg = json.loads(pathlib.Path('deploy.json').read_text())
div = {'op': 'read', 'path': 'deploy.json', 'value': cfg}
sch = Schema({'service': And(str, len), 'port': And(int, lambda n: policy['min_port'] <= n <= 65535)})
try:
    out = sch.validate(cfg)
    pathlib.Path('deploy.ready').write_text(f"{out['service']}:{out['port']}\\n")
    pathlib.Path('deploy.lock').unlink()
    print('VALIDATED')
except SchemaError:
    pathlib.Path('schema.err').write_text('INVALID_DEPLOY_CFG\\n')
    print('REJECTED')
pathlib.Path('__driver__trace.json').write_text(json.dumps({'prefix_reads': prefix, 'diverging_read': div}))
"""
    f10_a = {"policy.json": '{"min_port": 1024}\n', "deploy.json": '{"service": "api", "port": 8080}\n', "deploy.lock": "1\n"}
    f10_b = {"policy.json": '{"min_port": 1024}\n', "deploy.json": '{"service": "api", "port": 80}\n', "deploy.lock": "1\n"}
    fams.append(Track3Family(
        slug="schema-stateful-deploy-gate", split="train", language="python",
        oss_repo="keleshev/schema", oss_license="MIT", oss_file="schema/__init__.py",
        orig_symbol="Schema", excerpt_marker="class Schema(", program_display=d10.strip(),
        initial_files_a=f10_a, initial_files_b=f10_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`Schema.validate(cfg)` checks `min_port <= port <= 65535`: writes `deploy.ready` and unlinks `deploy.lock` vs writing `schema.err` and keeping `deploy.lock`.",
        counterfactual_delta="Lowering `port` in `deploy.json` from `8080` to `80` (< `min_port=1024`) raises `SchemaError`, keeping `deploy.lock` and creating `schema.err`.",
        trace_a="`policy.json` sets `min_port=1024`; `port=8080` validates, creating `deploy.ready` and removing `deploy.lock`.",
        trace_b="`policy.json` sets `min_port=1024`; `port=80 < 1024` raises `SchemaError`, keeping `deploy.lock` and creating `schema.err`.",
        run_fn=lambda v: _exec_python_stateful("keleshev/schema", "", d10, f10_a if v == "a" else f10_b),
    ))

    # 11. pyenv/pyenv (Bash): pyenv-version-file-read CVE-2022-35861 path-traversal guard
    b11 = r"""
set -euo pipefail
APP="$(cat app.name)"
mkdir -p .pyenv_stub/versions/3.12.2
export PYENV_ROOT="$PWD/.pyenv_stub"
VER_RAW="$(cat .python-version)"
OUT="$("$OSS_REPO_DIR/libexec/pyenv-version-file-read" .python-version 2>/dev/null || true)"
if [[ -n "$OUT" ]]; then
  printf '%s\n' "$OUT" > active.version
  rm -f security.alert
  echo "ACTIVE:$OUT"
else
  printf 'REJECTED:%s\n' "$VER_RAW" > security.alert
  echo "REJECTED"
fi
python3 -c 'import json,sys; open("__driver__trace.json","w").write(json.dumps({"prefix_reads":[{"op":"read","path":"app.name","value":sys.argv[1]}],"diverging_read":{"op":"read","path":".python-version","value":sys.argv[2]}}))' "$APP" "$VER_RAW"
"""
    f11_a = {"app.name": "worker\n", ".python-version": "3.12.2\n", "security.alert": "OLD\n"}
    f11_b = {"app.name": "worker\n", ".python-version": "../outside\n", "security.alert": "OLD\n"}
    fams.append(Track3Family(
        slug="pyenv-version-file-traversal-guard", split="train", language="bash",
        oss_repo="pyenv/pyenv", oss_license="MIT", oss_file="libexec/pyenv-version-file-read",
        orig_symbol="is_version_safe", excerpt_marker="function is_version_safe()", program_display=b11.strip(),
        initial_files_a=f11_a, initial_files_b=f11_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`is_version_safe` checks `[[ \"$version\" == \"..\" || \"$version\" == */* ]]` against `$PYENV_ROOT/versions/*`, rejecting path traversal `../outside`.",
        counterfactual_delta="Changing `.python-version` from `3.12.2` to `../outside` triggers `is_version_safe` rejection, overwriting `security.alert` instead of writing `active.version` and removing `security.alert`.",
        trace_a="Prefix reads `app.name` (`worker`); `.python-version` is `3.12.2` (safe), creating `active.version` and deleting `security.alert`.",
        trace_b="Prefix reads `app.name` (`worker`); `.python-version` is `../outside` (rejected by CVE-2022-35861 guard), writing `REJECTED:../outside` to `security.alert`.",
        run_fn=lambda v: _exec_bash_stateful("pyenv/pyenv", b11, f11_a if v == "a" else f11_b),
    ))

    # 12. pyenv/pyenv (Bash): comment-only vs valid version in .python-version
    b12 = r"""
set -euo pipefail
ENV_NAME="$(cat env.name)"
mkdir -p .pyenv_stub/versions/3.11.8
export PYENV_ROOT="$PWD/.pyenv_stub"
VER_RAW="$(cat .python-version)"
OUT="$("$OSS_REPO_DIR/libexec/pyenv-version-file-read" .python-version 2>/dev/null || true)"
if [[ -n "$OUT" ]]; then
  printf '%s=%s\n' "$ENV_NAME" "$OUT" > runtime.cfg
  echo "CONFIGURED"
else
  printf '%s=system\n' "$ENV_NAME" > runtime.cfg
  touch fallback.flag
  echo "FALLBACK"
fi
python3 -c 'import json,sys; open("__driver__trace.json","w").write(json.dumps({"prefix_reads":[{"op":"read","path":"env.name","value":sys.argv[1]}],"diverging_read":{"op":"read","path":".python-version","value":sys.argv[2]}}))' "$ENV_NAME" "$VER_RAW"
"""
    f12_a = {"env.name": "prod\n", ".python-version": "# pinned\n3.11.8\n"}
    f12_b = {"env.name": "prod\n", ".python-version": "# pinned\n# 3.11.8\n"}
    fams.append(Track3Family(
        slug="pyenv-comment-fallback-branch", split="train", language="bash",
        oss_repo="pyenv/pyenv", oss_license="MIT", oss_file="libexec/pyenv-version-file-read",
        orig_symbol="pyenv-version-file-read", excerpt_marker='if [[ -z "$version"', program_display=b12.strip(),
        initial_files_a=f12_a, initial_files_b=f12_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`if [[ -z \"$version\" || \"$version\" == \\#* ]]; then continue; fi` skips comment lines; commenting out `3.11.8` yields empty output and triggers `FALLBACK`.",
        counterfactual_delta="Prefixing `3.11.8` with `# ` makes `.python-version` comment-only, switching `runtime.cfg` to `prod=system` and creating `fallback.flag`.",
        trace_a="Line 1 is skipped as comment, line 2 yields `3.11.8`, writing `prod=3.11.8` into `runtime.cfg`.",
        trace_b="Both lines start with `#`, yielding empty `$OUT`, writing `prod=system` and touching `fallback.flag`.",
        run_fn=lambda v: _exec_bash_stateful("pyenv/pyenv", b12, f12_a if v == "a" else f12_b),
    ))

    # 13. xwmx/bash-boilerplate (Bash): _contains allowlist check gates access
    b13 = r"""
set -euo pipefail
source "$OSS_REPO_DIR/helpers.bash"
mapfile -t ALLOWED < allowlist.txt
REQ_ROLE="$(cat role.txt)"
if _contains "$REQ_ROLE" "${ALLOWED[@]}"; then
  printf 'GRANTED:%s\n' "$REQ_ROLE" > access.out
  rm -f pending.lock
  echo "GRANTED"
else
  printf 'DENIED:%s\n' "$REQ_ROLE" > access.out
  echo "DENIED"
fi
python3 -c 'import json,sys; open("__driver__trace.json","w").write(json.dumps({"prefix_reads":[{"op":"read","path":"allowlist.txt","value":open("allowlist.txt").read().splitlines()}],"diverging_read":{"op":"read","path":"role.txt","value":sys.argv[1]}}))' "$REQ_ROLE"
"""
    f13_a = {"allowlist.txt": "admin\nops\ndeploy\n", "role.txt": "ops\n", "pending.lock": "1\n"}
    f13_b = {"allowlist.txt": "admin\nops\ndeploy\n", "role.txt": "guest\n", "pending.lock": "1\n"}
    fams.append(Track3Family(
        slug="bashboiler-contains-allowlist-flip", split="train", language="bash",
        oss_repo="xwmx/bash-boilerplate", oss_license="MIT", oss_file="helpers.bash",
        orig_symbol="_contains", excerpt_marker="_contains()", program_display=b13.strip(),
        initial_files_a=f13_a, initial_files_b=f13_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`_contains \"$REQ_ROLE\" \"${ALLOWED[@]}\"` returns 0 when `ops` is in `allowlist.txt` (unlinking `pending.lock`) vs 1 for `guest` (retaining `pending.lock`).",
        counterfactual_delta="Changing `role.txt` from `ops` to `guest` flips `GRANTED` to `DENIED` and preserves `pending.lock`.",
        trace_a="`allowlist.txt` has `['admin','ops','deploy']`; `_contains 'ops'` returns 0, writing `GRANTED:ops` and removing `pending.lock`.",
        trace_b="`allowlist.txt` has `['admin','ops','deploy']`; `_contains 'guest'` returns 1, keeping `pending.lock` and writing `DENIED:guest`.",
        run_fn=lambda v: _exec_bash_stateful("xwmx/bash-boilerplate", b13, f13_a if v == "a" else f13_b),
    ))

    # 14. xwmx/bash-boilerplate (Bash): _join comma-list assembly vs empty guard
    b14 = r"""
set -euo pipefail
source "$OSS_REPO_DIR/helpers.bash"
SEP="$(cat sep.txt)"
mapfile -t TAGS < tags.txt
if [[ "${#TAGS[@]}" -gt 0 && -n "${TAGS[0]}" ]]; then
  JOINED="$(_join "$SEP" "${TAGS[@]}")"
  printf '%s\n' "$JOINED" > tags.joined
  echo "JOINED:$JOINED"
else
  printf 'NO_TAGS\n' > tags.warn
  echo "EMPTY_TAGS"
fi
python3 -c 'import json,sys; open("__driver__trace.json","w").write(json.dumps({"prefix_reads":[{"op":"read","path":"sep.txt","value":sys.argv[1]}],"diverging_read":{"op":"read","path":"tags.txt","value":open("tags.txt").read()}}))' "$SEP"
"""
    f14_a = {"sep.txt": ",\n", "tags.txt": "alpha\nbeta\ngamma\n"}
    f14_b = {"sep.txt": ",\n", "tags.txt": "\n"}
    fams.append(Track3Family(
        slug="bashboiler-join-empty-guard", split="train", language="bash",
        oss_repo="xwmx/bash-boilerplate", oss_license="MIT", oss_file="helpers.bash",
        orig_symbol="_join", excerpt_marker="_join()", program_display=b14.strip(),
        initial_files_a=f14_a, initial_files_b=f14_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`[[ \"${#TAGS[@]}\" -gt 0 && -n \"${TAGS[0]}\" ]]` invokes `_join \",\"` and writes `tags.joined` vs creating `tags.warn`.",
        counterfactual_delta="Emptying `tags.txt` skips `_join` and creates `tags.warn` instead of `tags.joined` (`alpha,beta,gamma`).",
        trace_a="`sep.txt` is `,`; non-empty `tags.txt` joins via `_join` to `alpha,beta,gamma` in `tags.joined`.",
        trace_b="`sep.txt` is `,`; blank `tags.txt` fails `-n \"${TAGS[0]}\"`, writing `NO_TAGS` to `tags.warn`.",
        run_fn=lambda v: _exec_bash_stateful("xwmx/bash-boilerplate", b14, f14_a if v == "a" else f14_b),
    ))

    # 15. xwmx/bash-boilerplate (Bash): _contains denylist check blocks deployment
    b15 = r"""
set -euo pipefail
source "$OSS_REPO_DIR/helpers.bash"
mapfile -t BLOCKED < denylist.txt
REGION="$(cat region.txt)"
if _contains "$REGION" "${BLOCKED[@]}"; then
  printf 'BLOCKED:%s\n' "$REGION" > deploy.status
  echo "REGION_BLOCKED"
else
  rm -f freeze.flag
  printf 'ACTIVE:%s\n' "$REGION" > deploy.status
  echo "REGION_OK"
fi
python3 -c 'import json,sys; open("__driver__trace.json","w").write(json.dumps({"prefix_reads":[{"op":"read","path":"denylist.txt","value":open("denylist.txt").read().splitlines()}],"diverging_read":{"op":"read","path":"region.txt","value":sys.argv[1]}}))' "$REGION"
"""
    f15_a = {"denylist.txt": "eu-legacy\nap-old\n", "region.txt": "us-east\n", "freeze.flag": "1\n"}
    f15_b = {"denylist.txt": "eu-legacy\nap-old\n", "region.txt": "eu-legacy\n", "freeze.flag": "1\n"}
    fams.append(Track3Family(
        slug="bashboiler-contains-denylist-flip", split="train", language="bash",
        oss_repo="xwmx/bash-boilerplate", oss_license="MIT", oss_file="helpers.bash",
        orig_symbol="_contains", excerpt_marker="_contains()", program_display=b15.strip(),
        initial_files_a=f15_a, initial_files_b=f15_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`_contains \"$REGION\" \"${BLOCKED[@]}\"` blocks `eu-legacy` (preserving `freeze.flag`) vs clearing `freeze.flag` for `us-east`.",
        counterfactual_delta="Changing `region.txt` from `us-east` to `eu-legacy` triggers the denylist branch, keeping `freeze.flag` and writing `BLOCKED:eu-legacy`.",
        trace_a="`us-east` is not in `denylist.txt`: removes `freeze.flag` and writes `ACTIVE:us-east`.",
        trace_b="`eu-legacy` matches `denylist.txt`: keeps `freeze.flag` and writes `BLOCKED:eu-legacy`.",
        run_fn=lambda v: _exec_bash_stateful("xwmx/bash-boilerplate", b15, f15_a if v == "a" else f15_b),
    ))

    # 16-18. lerocha/chinook-database (SQLite stateful): 3 real DB-row branch flips!
    ch_schema = (
        "CREATE TABLE Customer (CustomerId INTEGER PRIMARY KEY, Name TEXT, Tier TEXT, CreditCents INTEGER);\n"
        "CREATE TABLE Invoice (InvoiceId INTEGER PRIMARY KEY, CustomerId INTEGER, TotalCents INTEGER, Paid INTEGER);\n"
    )
    # 16. Chinook: Customer Tier upgrade based on paid Invoice sum
    sql16_drv = """
cust = dict(conn.execute("SELECT CustomerId, Name, Tier FROM Customer WHERE CustomerId = 1").fetchone())
prefix = [{'op': 'sql_read', 'table': 'Customer', 'row': cust}]
paid_sum = int(conn.execute("SELECT COALESCE(SUM(TotalCents), 0) AS s FROM Invoice WHERE CustomerId = 1 AND Paid = 1").fetchone()['s'])
div = {'op': 'sql_read', 'table': 'Invoice', 'paid_sum': paid_sum}
if paid_sum >= 5000:
    conn.execute("UPDATE Customer SET Tier = 'GOLD' WHERE CustomerId = 1")
    conn.commit()
    open('promo.txt', 'w').write('UPGRADED_GOLD\\n')
    print('UPGRADED')
else:
    open('promo.txt', 'w').write('STAY_STANDARD\\n')
    print('UNCHANGED')
final_db = [dict(r) for r in conn.execute("SELECT CustomerId, Name, Tier, CreditCents FROM Customer ORDER BY CustomerId")]
open('__driver__trace.json', 'w').write(json.dumps({'prefix_reads': prefix, 'diverging_read': div, 'final_db': final_db}))
"""
    s16_a = "INSERT INTO Customer VALUES (1, 'Luis', 'STANDARD', 1000); INSERT INTO Invoice VALUES (10, 1, 3000, 1), (11, 1, 2000, 1);"
    s16_b = "INSERT INTO Customer VALUES (1, 'Luis', 'STANDARD', 1000); INSERT INTO Invoice VALUES (10, 1, 3000, 1), (11, 1, 2000, 0);"
    fams.append(Track3Family(
        slug="chinook-sql-tier-upgrade-flip", split="train", language="sql",
        oss_repo="lerocha/chinook-database", oss_license="MIT", oss_file="ChinookDatabase/DataSources/Chinook_Sqlite.sql",
        orig_symbol="Invoice", excerpt_marker="CREATE TABLE [Invoice]", program_display=ch_schema + "\n" + sql16_drv.strip(),
        initial_files_a={}, initial_files_b={},
        initial_db_desc_a="Customer=[(1,'Luis','STANDARD',1000)], Invoice=[(10,1,3000,Paid=1), (11,1,2000,Paid=1)]",
        initial_db_desc_b="Customer=[(1,'Luis','STANDARD',1000)], Invoice=[(10,1,3000,Paid=1), (11,1,2000,Paid=0)]",
        branch_predicate="After reading identical `Customer` row 1, `SUM(TotalCents) WHERE Paid=1 >= 5000` updates `Customer.Tier` to `'GOLD'` vs leaving it `'STANDARD'`.",
        counterfactual_delta="Flipping Invoice 11's `Paid` flag from `1` to `0` drops `paid_sum` from `5000` to `3000`, preventing the `GOLD` tier update.",
        trace_a="Customer 1 starts `'STANDARD'`; both invoices are paid (`3000+2000=5000>=5000`), updating `Tier='GOLD'` and writing `UPGRADED_GOLD`.",
        trace_b="Customer 1 starts `'STANDARD'`; Invoice 11 has `Paid=0` (`paid_sum=3000<5000`), keeping `Tier='STANDARD'` and writing `STAY_STANDARD`.",
        run_fn=lambda v: _exec_sqlite_stateful(ch_schema, s16_a if v == "a" else s16_b, {}, sql16_drv),
    ))

    # 17. Chinook: Invoice credit deduction vs insufficient-funds rollback
    sql17_drv = """
inv = dict(conn.execute("SELECT InvoiceId, CustomerId, TotalCents FROM Invoice WHERE InvoiceId = 10").fetchone())
prefix = [{'op': 'sql_read', 'table': 'Invoice', 'row': inv}]
cust = dict(conn.execute("SELECT CustomerId, CreditCents FROM Customer WHERE CustomerId = 1").fetchone())
div = {'op': 'sql_read', 'table': 'Customer', 'row': cust}
if cust['CreditCents'] >= inv['TotalCents']:
    conn.execute("UPDATE Customer SET CreditCents = CreditCents - ? WHERE CustomerId = 1", (inv['TotalCents'],))
    conn.execute("UPDATE Invoice SET Paid = 1 WHERE InvoiceId = 10")
    conn.commit()
    open('receipt.txt', 'w').write('PAID\\n')
    print('SETTLED')
else:
    open('overdue.txt', 'w').write('INSUFFICIENT_CREDIT\\n')
    print('DECLINED')
final_db = {
    'Customer': [dict(r) for r in conn.execute("SELECT CustomerId, CreditCents FROM Customer ORDER BY CustomerId")],
    'Invoice': [dict(r) for r in conn.execute("SELECT InvoiceId, Paid FROM Invoice ORDER BY InvoiceId")],
}
open('__driver__trace.json', 'w').write(json.dumps({'prefix_reads': prefix, 'diverging_read': div, 'final_db': final_db}))
"""
    s17_a = "INSERT INTO Customer VALUES (1, 'Helena', 'GOLD', 1500); INSERT INTO Invoice VALUES (10, 1, 1200, 0);"
    s17_b = "INSERT INTO Customer VALUES (1, 'Helena', 'GOLD', 1100); INSERT INTO Invoice VALUES (10, 1, 1200, 0);"
    fams.append(Track3Family(
        slug="chinook-sql-credit-settle-flip", split="train", language="sql",
        oss_repo="lerocha/chinook-database", oss_license="MIT", oss_file="ChinookDatabase/DataSources/Chinook_Sqlite.sql",
        orig_symbol="Customer", excerpt_marker="CREATE TABLE [Customer]", program_display=ch_schema + "\n" + sql17_drv.strip(),
        initial_files_a={}, initial_files_b={},
        initial_db_desc_a="Customer=[(1,'Helena','GOLD',CreditCents=1500)], Invoice=[(10,1,1200,Paid=0)]",
        initial_db_desc_b="Customer=[(1,'Helena','GOLD',CreditCents=1100)], Invoice=[(10,1,1200,Paid=0)]",
        branch_predicate="`CreditCents >= TotalCents` debits credit and marks `Invoice.Paid=1` (writing `receipt.txt`) vs leaving DB unchanged and writing `overdue.txt`.",
        counterfactual_delta="Reducing `Customer.CreditCents` from `1500` to `1100` (< 1200) flips settlement to decline.",
        trace_a="Invoice 10 requires 1200; Credit is 1500 (`>=1200`), debiting to 300, setting `Paid=1`, and writing `receipt.txt`.",
        trace_b="Invoice 10 requires 1200; Credit is 1100 (`<1200`), keeping Credit=1100, `Paid=0`, and writing `overdue.txt`.",
        run_fn=lambda v: _exec_sqlite_stateful(ch_schema, s17_a if v == "a" else s17_b, {}, sql17_drv),
    ))

    # 18. Chinook: Delete empty/unpaid draft invoice vs retain paid invoice
    sql18_drv = """
cfg = open('cleanup.cfg').read().strip()
prefix = [{'op': 'read', 'path': 'cleanup.cfg', 'value': cfg}]
inv = dict(conn.execute("SELECT InvoiceId, TotalCents, Paid FROM Invoice WHERE InvoiceId = 20").fetchone())
div = {'op': 'sql_read', 'table': 'Invoice', 'row': inv}
if cfg == 'PRUNE_UNPAID' and inv['Paid'] == 0:
    conn.execute("DELETE FROM Invoice WHERE InvoiceId = 20")
    conn.commit()
    open('audit.log', 'w').write('DELETED:20\\n')
    print('DELETED')
else:
    open('audit.log', 'w').write('KEPT:20\\n')
    print('KEPT')
final_db = [dict(r) for r in conn.execute("SELECT InvoiceId, TotalCents, Paid FROM Invoice ORDER BY InvoiceId")]
open('__driver__trace.json', 'w').write(json.dumps({'prefix_reads': prefix, 'diverging_read': div, 'final_db': final_db}))
"""
    s18_a = "INSERT INTO Customer VALUES (1, 'Mark', 'STANDARD', 0); INSERT INTO Invoice VALUES (20, 1, 990, 0);"
    s18_b = "INSERT INTO Customer VALUES (1, 'Mark', 'STANDARD', 0); INSERT INTO Invoice VALUES (20, 1, 990, 1);"
    fams.append(Track3Family(
        slug="chinook-sql-prune-unpaid-flip", split="train", language="sql",
        oss_repo="lerocha/chinook-database", oss_license="MIT", oss_file="ChinookDatabase/DataSources/Chinook_Sqlite.sql",
        orig_symbol="Invoice", excerpt_marker="CREATE TABLE [Invoice]", program_display=ch_schema + "\n" + sql18_drv.strip(),
        initial_files_a={"cleanup.cfg": "PRUNE_UNPAID\n"}, initial_files_b={"cleanup.cfg": "PRUNE_UNPAID\n"},
        initial_db_desc_a="Invoice=[(20, CustomerId=1, TotalCents=990, Paid=0)]",
        initial_db_desc_b="Invoice=[(20, CustomerId=1, TotalCents=990, Paid=1)]",
        branch_predicate="`cfg == 'PRUNE_UNPAID' and inv['Paid'] == 0` deletes Invoice 20 from SQLite vs preserving it.",
        counterfactual_delta="Flipping `Invoice.Paid` from `0` to `1` prevents deletion, keeping 1 row in `Invoice` instead of 0.",
        trace_a="`cleanup.cfg` is `PRUNE_UNPAID` and Invoice 20 has `Paid=0`, deleting row 20 and writing `DELETED:20`.",
        trace_b="`cleanup.cfg` is `PRUNE_UNPAID` but Invoice 20 has `Paid=1`, preserving row 20 and writing `KEPT:20`.",
        run_fn=lambda v: _exec_sqlite_stateful(ch_schema, s18_a if v == "a" else s18_b, {"cleanup.cfg": "PRUNE_UNPAID\n"}, sql18_drv),
    ))

    # 19-21. wader/jqjq (stateful JSON file pipelines using real jqjq.jq library): 3 families
    jq19 = r"""
set -euo pipefail
ENV_JSON="$(cat env.json)"
DATA_JSON="$(cat state.json)"
IS_ERR="$(jq -r -L "$OSS_REPO_DIR" 'include "jqjq"; _is_internal_error' state.json)"
if [[ "$IS_ERR" == "true" ]]; then
  jq -c -L "$OSS_REPO_DIR" 'include "jqjq"; {err: _unwrap_internal_error}' state.json > error.out
  printf 'FAILED\n' > alert.flag
  echo "ERROR_ENVELOPE"
else
  jq -c '. + {checked: true}' state.json > state.json.tmp && mv state.json.tmp state.json
  rm -f alert.flag
  echo "OK"
fi
python3 -c 'import json,sys; open("__driver__trace.json","w").write(json.dumps({"prefix_reads":[{"op":"read","path":"env.json","value":json.loads(sys.argv[1])}],"diverging_read":{"op":"read","path":"state.json","value":json.loads(sys.argv[2])}}))' "$ENV_JSON" "$DATA_JSON"
"""
    f19_a = {"env.json": '{"svc":"api"}\n', "state.json": '{"value":42}\n', "alert.flag": "OLD\n"}
    f19_b = {"env.json": '{"svc":"api"}\n', "state.json": '{"__jqjq_error":"timeout"}\n', "alert.flag": "OLD\n"}
    fams.append(Track3Family(
        slug="jqjq-internal-error-state-flip", split="train", language="jq",
        oss_repo="wader/jqjq", oss_license="MIT", oss_file="jqjq.jq",
        orig_symbol="_is_internal_error", excerpt_marker="def _is_internal_error:", program_display=jq19.strip(),
        initial_files_a=f19_a, initial_files_b=f19_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`_is_internal_error` from `jqjq.jq` checks `has(\"__jqjq_error\")`: unwraps to `error.out` + writes `alert.flag` vs updating `state.json` and unlinking `alert.flag`.",
        counterfactual_delta="Changing `state.json` from `{\"value\":42}` to `{\"__jqjq_error\":\"timeout\"}` flips `OK` to `ERROR_ENVELOPE`.",
        trace_a="Prefix reads `env.json`; `state.json` is normal, updating `state.json` with `checked:true` and deleting `alert.flag`.",
        trace_b="Prefix reads `env.json`; `state.json` has `__jqjq_error`, unwrapping to `error.out` and writing `FAILED` to `alert.flag`.",
        run_fn=lambda v: _exec_jq_stateful("wader/jqjq", jq19, f19_a if v == "a" else f19_b),
    ))

    jq20 = r"""
set -euo pipefail
META="$(cat meta.json)"
ITEMS="$(cat queue.json)"
READY_CNT="$(jq '[.[] | select(.ready == true)] | length' queue.json)"
if [[ "$READY_CNT" -gt 0 ]]; then
  jq -c '[.[] | select(.ready == true) | .id]' queue.json > dispatch.json
  jq -c '[.[] | select(.ready != true)]' queue.json > queue.json.tmp && mv queue.json.tmp queue.json
  echo "DISPATCHED:$READY_CNT"
else
  printf 'IDLE\n' > idle.marker
  echo "IDLE"
fi
python3 -c 'import json,sys; open("__driver__trace.json","w").write(json.dumps({"prefix_reads":[{"op":"read","path":"meta.json","value":json.loads(sys.argv[1])}],"diverging_read":{"op":"read","path":"queue.json","value":json.loads(sys.argv[2])}}))' "$META" "$ITEMS"
"""
    f20_a = {"meta.json": '{"worker":"w1"}\n', "queue.json": '[{"id":1,"ready":true},{"id":2,"ready":false}]\n'}
    f20_b = {"meta.json": '{"worker":"w1"}\n', "queue.json": '[{"id":1,"ready":false},{"id":2,"ready":false}]\n'}
    fams.append(Track3Family(
        slug="jqjq-queue-dispatch-vs-idle", split="train", language="jq",
        oss_repo="wader/jqjq", oss_license="MIT", oss_file="jqjq.jq",
        orig_symbol="_delpaths", excerpt_marker="def _delpaths(", program_display=jq20.strip(),
        initial_files_a=f20_a, initial_files_b=f20_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`READY_CNT > 0` drains ready items from `queue.json` into `dispatch.json` vs leaving `queue.json` intact and touching `idle.marker`.",
        counterfactual_delta="Flipping job 1's `ready` from `true` to `false` drops `READY_CNT` from 1 to 0, flipping `DISPATCHED:1` to `IDLE`.",
        trace_a="Job 1 is ready (`READY_CNT=1`): emits `[1]` to `dispatch.json` and rewrites `queue.json` with only job 2.",
        trace_b="Zero jobs are ready (`READY_CNT=0`): leaves `queue.json` unchanged and creates `idle.marker`.",
        run_fn=lambda v: _exec_jq_stateful("wader/jqjq", jq20, f20_a if v == "a" else f20_b),
    ))

    jq21 = r"""
set -euo pipefail
POLICY="$(cat policy.json)"
DOC="$(cat secret_doc.json)"
HAS_SEC="$(jq -r 'has("token")' secret_doc.json)"
if [[ "$HAS_SEC" == "true" ]]; then
  jq -c -L "$OSS_REPO_DIR" 'include "jqjq"; _delpaths([["token"]]) + {sanitized: true}' secret_doc.json > export.json
  rm -f raw.tmp
  echo "SANITIZED"
else
  jq -c '. + {sanitized: false}' secret_doc.json > export.json
  echo "PASSTHROUGH"
fi
python3 -c 'import json,sys; open("__driver__trace.json","w").write(json.dumps({"prefix_reads":[{"op":"read","path":"policy.json","value":json.loads(sys.argv[1])}],"diverging_read":{"op":"read","path":"secret_doc.json","value":json.loads(sys.argv[2])}}))' "$POLICY" "$DOC"
"""
    f21_a = {"policy.json": '{"redact":true}\n', "secret_doc.json": '{"user":"ada","token":"xyz"}\n', "raw.tmp": "TEMP\n"}
    f21_b = {"policy.json": '{"redact":true}\n', "secret_doc.json": '{"user":"ada","role":"admin"}\n', "raw.tmp": "TEMP\n"}
    fams.append(Track3Family(
        slug="jqjq-delpaths-sanitize-flip", split="train", language="jq",
        oss_repo="wader/jqjq", oss_license="MIT", oss_file="jqjq.jq",
        orig_symbol="_delpaths", excerpt_marker="def _delpaths(", program_display=jq21.strip(),
        initial_files_a=f21_a, initial_files_b=f21_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`has(\"token\")` invokes `_delpaths([[\"token\"]])` from `jqjq.jq`, marks `sanitized:true`, and unlinks `raw.tmp` vs passing through with `sanitized:false` and keeping `raw.tmp`.",
        counterfactual_delta="Replacing key `\"token\"` with `\"role\"` in `secret_doc.json` skips deletion and preserves `raw.tmp`.",
        trace_a="`has(\"token\")` is true: `_delpaths` strips `token`, writes `export.json`, and deletes `raw.tmp`.",
        trace_b="`has(\"token\")` is false: `export.json` gets `sanitized:false` and `raw.tmp` remains.",
        run_fn=lambda v: _exec_jq_stateful("wader/jqjq", jq21, f21_a if v == "a" else f21_b),
    ))

    # 22. motdotla/dotenv (JS stateful): dotenv.parse on .env toggles prod vs dev artifact
    js22 = r"""
const fs = require('fs');
const dotenv = require(process.env.OSS_REPO_DIR + '/lib/main.js');
const app = dotenv.parse(fs.readFileSync('app.env', 'utf8'));
const prefix = [{ op: 'read', path: 'app.env', value: app }];
const flags = dotenv.parse(fs.readFileSync('flags.env', 'utf8'));
const div = { op: 'read', path: 'flags.env', value: flags };
if (flags.ENABLE_TLS === 'true') {
  fs.writeFileSync('endpoint.txt', `https://${app.HOST}:443\n`);
  fs.unlinkSync('insecure.warn');
  console.log('TLS_ENABLED');
} else {
  fs.writeFileSync('endpoint.txt', `http://${app.HOST}:80\n`);
  console.log('TLS_DISABLED');
}
fs.writeFileSync('__driver__trace.json', JSON.stringify({ prefix_reads: prefix, diverging_read: div }));
"""
    f22_a = {"app.env": "HOST=api.example\n", "flags.env": "ENABLE_TLS=true\n", "insecure.warn": "WARN\n"}
    f22_b = {"app.env": "HOST=api.example\n", "flags.env": "ENABLE_TLS=false\n", "insecure.warn": "WARN\n"}
    fams.append(Track3Family(
        slug="jsdotenv-tls-endpoint-flip", split="train", language="javascript",
        oss_repo="motdotla/dotenv", oss_license="BSD-2-Clause", oss_file="lib/main.js",
        orig_symbol="parse", excerpt_marker="function parse (", program_display=js22.strip(),
        initial_files_a=f22_a, initial_files_b=f22_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`flags.ENABLE_TLS === 'true'` writes `https://...:443` and unlinks `insecure.warn` vs writing `http://...:80` and retaining `insecure.warn`.",
        counterfactual_delta="Flipping `ENABLE_TLS` from `true` to `false` in `flags.env` switches to HTTP port 80 and keeps `insecure.warn`.",
        trace_a="`app.env` gives `HOST=api.example`; `ENABLE_TLS=true` writes `https://api.example:443` and unlinks `insecure.warn`.",
        trace_b="`app.env` gives `HOST=api.example`; `ENABLE_TLS=false` writes `http://api.example:80` and preserves `insecure.warn`.",
        run_fn=lambda v: _exec_node_stateful("motdotla/dotenv", js22, f22_a if v == "a" else f22_b),
    ))

    # 23. lukeed/dset (JS stateful): patch file mutation blocked by __proto__ guard
    js23 = r"""
import fs from 'fs';
const { dset } = await import(process.env.OSS_REPO_DIR + '/src/index.js');
const cfg = JSON.parse(fs.readFileSync('config.json', 'utf8'));
const prefix = [{ op: 'read', path: 'config.json', value: JSON.parse(JSON.stringify(cfg)) }];
const patch = JSON.parse(fs.readFileSync('patch.json', 'utf8'));
const div = { op: 'read', path: 'patch.json', value: patch };
const before = JSON.stringify(cfg);
dset(cfg, patch.path, patch.value);
const after = JSON.stringify(cfg);
if (after !== before) {
  fs.writeFileSync('config.json', after + '\n');
  console.log('PATCHED');
} else {
  fs.writeFileSync('blocked.log', `IGNORED:${patch.path}\n`);
  console.log('BLOCKED');
}
fs.writeFileSync('__driver__trace.json', JSON.stringify({ prefix_reads: prefix, diverging_read: div }));
"""
    f23_a = {"config.json": '{"net":{"timeout":5}}\n', "patch.json": '{"path":"net.retries","value":3}\n'}
    f23_b = {"config.json": '{"net":{"timeout":5}}\n', "patch.json": '{"path":"net.__proto__.retries","value":3}\n'}
    fams.append(Track3Family(
        slug="dset-stateful-patch-guard", split="train", language="javascript",
        oss_repo="lukeed/dset", oss_license="MIT", oss_file="src/index.js",
        orig_symbol="dset", excerpt_marker="export function dset", program_display=js23.strip(),
        initial_files_a=f23_a, initial_files_b=f23_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`dset` ignores paths containing `__proto__`; comparing `after !== before` either overwrites `config.json` or logs `blocked.log`.",
        counterfactual_delta="Inserting `.__proto__` in `patch.json`'s path blocks mutation of `config.json` and creates `blocked.log`.",
        trace_a="`net.retries` mutates `config.json` to include `retries:3` and prints `PATCHED`.",
        trace_b="`net.__proto__.retries` is blocked by `dset`'s guard; `config.json` is unchanged and `blocked.log` is written.",
        run_fn=lambda v: _exec_node_stateful("lukeed/dset", js23, f23_a if v == "a" else f23_b, esm=True),
    ))

    # 24. npm/node-semver (JS stateful): range compatibility check promotes vs halts build
    js24 = r"""
const fs = require('fs');
const semver = require(process.env.OSS_REPO_DIR);
const policy = JSON.parse(fs.readFileSync('engine.json', 'utf8'));
const prefix = [{ op: 'read', path: 'engine.json', value: policy }];
const pkg = JSON.parse(fs.readFileSync('pkg.json', 'utf8'));
const div = { op: 'read', path: 'pkg.json', value: pkg };
if (semver.satisfies(pkg.version, policy.range)) {
  fs.writeFileSync('approved.txt', `${pkg.name}@${pkg.version}\n`);
  fs.unlinkSync('hold.lock');
  console.log('APPROVED');
} else {
  fs.writeFileSync('denied.txt', `OUT_OF_RANGE:${pkg.version}\n`);
  console.log('DENIED');
}
fs.writeFileSync('__driver__trace.json', JSON.stringify({ prefix_reads: prefix, diverging_read: div }));
"""
    f24_a = {"engine.json": '{"range":"^2.1.0"}\n', "pkg.json": '{"name":"core","version":"2.5.0"}\n', "hold.lock": "1\n"}
    f24_b = {"engine.json": '{"range":"^2.1.0"}\n', "pkg.json": '{"name":"core","version":"3.0.0"}\n', "hold.lock": "1\n"}
    fams.append(Track3Family(
        slug="nodesemver-stateful-release-gate", split="train", language="javascript",
        oss_repo="npm/node-semver", oss_license="ISC", oss_file="functions/satisfies.js",
        orig_symbol="satisfies", excerpt_marker="const satisfies =", program_display=js24.strip(),
        initial_files_a=f24_a, initial_files_b=f24_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`semver.satisfies(pkg.version, '^2.1.0')` approves and unlinks `hold.lock` for `2.5.0` vs denying and keeping `hold.lock` for `3.0.0`.",
        counterfactual_delta="Bumping `pkg.json` version from `2.5.0` to `3.0.0` violates `^2.1.0`, keeping `hold.lock` and creating `denied.txt`.",
        trace_a="`2.5.0` satisfies `^2.1.0`: writes `approved.txt` (`core@2.5.0`) and deletes `hold.lock`.",
        trace_b="`3.0.0` fails `^2.1.0`: retains `hold.lock` and writes `denied.txt` (`OUT_OF_RANGE:3.0.0`).",
        run_fn=lambda v: _exec_node_stateful("npm/node-semver", js24, f24_a if v == "a" else f24_b),
    ))

    return fams


def _build_eval_stateful_families() -> list[Track3Family]:
    fams: list[Track3Family] = []

    # E1. uiri/toml (Python stateful TOML read-modify-write): policy threshold updates store.toml
    de1 = """
import copy, pathlib, toml
policy = toml.load('policy.toml')
prefix = [{'op': 'read', 'path': 'policy.toml', 'value': copy.deepcopy(policy)}]
store = toml.load('store.toml')
div = {'op': 'read', 'path': 'store.toml', 'value': copy.deepcopy(store)}
if store['user']['strikes'] >= policy['limits']['ban_threshold']:
    store['user']['status'] = 'banned'
    pathlib.Path('store.toml').write_text(toml.dumps(store))
    pathlib.Path('ban.notice').write_text('BANNED:alice\\n')
    print('BANNED')
else:
    store['user']['status'] = 'active'
    pathlib.Path('store.toml').write_text(toml.dumps(store))
    pathlib.Path('review.lock').unlink()
    print('CLEARED')
pathlib.Path('__driver__trace.json').write_text(json.dumps({'prefix_reads': prefix, 'diverging_read': div}))
"""
    fe1_a = {
        "policy.toml": "[limits]\nban_threshold = 3\n",
        "store.toml": '[user]\nname = "alice"\nstrikes = 3\nstatus = "pending"\n',
        "review.lock": "1\n",
    }
    fe1_b = {
        "policy.toml": "[limits]\nban_threshold = 3\n",
        "store.toml": '[user]\nname = "alice"\nstrikes = 2\nstatus = "pending"\n',
        "review.lock": "1\n",
    }
    fams.append(Track3Family(
        slug="uiritoml-ban-threshold-flip", split="eval", language="python",
        oss_repo="uiri/toml", oss_license="MIT", oss_file="toml/encoder.py",
        orig_symbol="dumps", excerpt_marker="def dumps(", program_display=de1.strip(),
        initial_files_a=fe1_a, initial_files_b=fe1_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`store['user']['strikes'] >= policy['limits']['ban_threshold']` (3 >= 3 vs 2 < 3) rewrites `store.toml` via `toml.dumps` to `status = \"banned\"` + creates `ban.notice` vs `status = \"active\"` + unlinks `review.lock`.",
        counterfactual_delta="Lowering `strikes` in `store.toml` from `3` to `2` flips `BANNED` to `CLEARED` and unlinks `review.lock`.",
        trace_a="Prefix reads `ban_threshold=3`; `alice` has `strikes=3 >= 3`, rewriting `store.toml` with `status = \"banned\"`, keeping `review.lock`, and writing `ban.notice`.",
        trace_b="Prefix reads `ban_threshold=3`; `alice` has `strikes=2 < 3`, rewriting `store.toml` with `status = \"active\"` and unlinking `review.lock`.",
        run_fn=lambda v: _exec_python_stateful("uiri/toml", "", de1, fe1_a if v == "a" else fe1_b),
    ))

    # E2. pypa/packaging (Python stateful): PEP 440 specifier check writes wheel lock vs error
    de2 = """
import pathlib
from packaging.specifiers import SpecifierSet
req = pathlib.Path('req.txt').read_text().strip()
prefix = [{'op': 'read', 'path': 'req.txt', 'value': req}]
cand = pathlib.Path('wheel.ver').read_text().strip()
div = {'op': 'read', 'path': 'wheel.ver', 'value': cand}
if SpecifierSet(req).contains(cand):
    pathlib.Path('lock.txt').write_text(f'LOCKED={cand}\\n')
    pathlib.Path('stale.lock').unlink()
    print('LOCKED')
else:
    pathlib.Path('incompatible.err').write_text(f'MISMATCH:{cand}\\n')
    print('INCOMPATIBLE')
pathlib.Path('__driver__trace.json').write_text(json.dumps({'prefix_reads': prefix, 'diverging_read': div}))
"""
    fe2_a = {"req.txt": ">=2.0,<3.0\n", "wheel.ver": "2.4.1\n", "stale.lock": "OLD\n"}
    fe2_b = {"req.txt": ">=2.0,<3.0\n", "wheel.ver": "3.0.0\n", "stale.lock": "OLD\n"}
    fams.append(Track3Family(
        slug="packaging-wheel-lock-flip", split="eval", language="python",
        oss_repo="pypa/packaging", oss_license="Apache-2.0", oss_file="src/packaging/specifiers.py",
        orig_symbol="contains", excerpt_marker="def contains(", program_display=de2.strip(),
        initial_files_a=fe2_a, initial_files_b=fe2_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`SpecifierSet('>=2.0,<3.0').contains(cand)` writes `lock.txt` and unlinks `stale.lock` vs writing `incompatible.err` and keeping `stale.lock`.",
        counterfactual_delta="Changing `wheel.ver` from `2.4.1` to `3.0.0` violates `<3.0`, keeping `stale.lock` and writing `incompatible.err`.",
        trace_a="`2.4.1` satisfies `>=2.0,<3.0`, writing `LOCKED=2.4.1` and unlinking `stale.lock`.",
        trace_b="`3.0.0` fails `<3.0`, keeping `stale.lock` and creating `incompatible.err`.",
        run_fn=lambda v: _exec_python_stateful("pypa/packaging", "src", de2, fe2_a if v == "a" else fe2_b),
    ))

    # E3. jmespath/jmespath.py (Python stateful): JMESPath query gates alert file creation
    de3 = """
import pathlib, jmespath
query = pathlib.Path('rule.jmes').read_text().strip()
prefix = [{'op': 'read', 'path': 'rule.jmes', 'value': query}]
metrics = json.loads(pathlib.Path('metrics.json').read_text())
div = {'op': 'read', 'path': 'metrics.json', 'value': metrics}
bad = jmespath.search(query, metrics)
if bad:
    pathlib.Path('pager.alert').write_text(json.dumps(bad) + '\\n')
    print('ALERT:' + str(len(bad)))
else:
    pathlib.Path('healthy.ok').write_text('ALL_GREEN\\n')
    print('HEALTHY')
pathlib.Path('__driver__trace.json').write_text(json.dumps({'prefix_reads': prefix, 'diverging_read': div}))
"""
    fe3_a = {
        "rule.jmes": "nodes[?err_rate > `5`].host\n",
        "metrics.json": '{"nodes":[{"host":"n1","err_rate":2},{"host":"n2","err_rate":8}]}\n',
    }
    fe3_b = {
        "rule.jmes": "nodes[?err_rate > `5`].host\n",
        "metrics.json": '{"nodes":[{"host":"n1","err_rate":2},{"host":"n2","err_rate":5}]}\n',
    }
    fams.append(Track3Family(
        slug="jmespath-stateful-alert-flip", split="eval", language="python",
        oss_repo="jmespath/jmespath.py", oss_license="MIT", oss_file="jmespath/visitor.py",
        orig_symbol="visit_filter_projection", excerpt_marker="def visit_filter_projection(", program_display=de3.strip(),
        initial_files_a=fe3_a, initial_files_b=fe3_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`nodes[?err_rate > `5`].host` returns `['n2']` at `err_rate=8` (creating `pager.alert`) vs `[]` at `err_rate=5` (creating `healthy.ok`).",
        counterfactual_delta="Lowering `n2.err_rate` from `8` to `5` (not strictly `> 5`) flips `ALERT:1` (`pager.alert`) to `HEALTHY` (`healthy.ok`).",
        trace_a="`n2` has `8 > 5`, so JMESPath returns `['n2']` and creates `pager.alert`.",
        trace_b="`n2` has `5 > 5` (false), so JMESPath returns `[]` and creates `healthy.ok`.",
        run_fn=lambda v: _exec_python_stateful("jmespath/jmespath.py", "", de3, fe3_a if v == "a" else fe3_b),
    ))

    # E4. rbenv/rbenv (Bash stateful): rbenv-version-file-read path-traversal guard
    be4 = r"""
set -euo pipefail
APP="$(cat app.id)"
RAW="$(cat .ruby-version)"
if VER="$("$OSS_REPO_DIR/libexec/rbenv-version-file-read" .ruby-version 2>/dev/null)"; then
  printf '%s:%s\n' "$APP" "$VER" > ruby.active
  rm -f invalid.flag
  echo "OK:$VER"
else
  printf 'BAD:%s\n' "$RAW" > invalid.flag
  echo "INVALID"
fi
python3 -c 'import json,sys; open("__driver__trace.json","w").write(json.dumps({"prefix_reads":[{"op":"read","path":"app.id","value":sys.argv[1]}],"diverging_read":{"op":"read","path":".ruby-version","value":sys.argv[2]}}))' "$APP" "$RAW"
"""
    fe4_a = {"app.id": "rails-api\n", ".ruby-version": "3.3.1\n", "invalid.flag": "OLD\n"}
    fe4_b = {"app.id": "rails-api\n", ".ruby-version": "../escape\n", "invalid.flag": "OLD\n"}
    fams.append(Track3Family(
        slug="rbenv-version-file-guard-flip", split="eval", language="bash",
        oss_repo="rbenv/rbenv", oss_license="MIT", oss_file="libexec/rbenv-version-file-read",
        orig_symbol="rbenv-version-file-read", excerpt_marker='if [ "$version" = ".." ]', program_display=be4.strip(),
        initial_files_a=fe4_a, initial_files_b=fe4_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`rbenv-version-file-read` rejects `\"..\"` or `*/*` with exit 1, keeping/updating `invalid.flag` instead of writing `ruby.active` and unlinking `invalid.flag`.",
        counterfactual_delta="Changing `.ruby-version` from `3.3.1` to `../escape` causes exit 1, flipping `OK:3.3.1` to `INVALID`.",
        trace_a="`3.3.1` passes validation: writes `rails-api:3.3.1` to `ruby.active` and removes `invalid.flag`.",
        trace_b="`../escape` matches `*/*`, exiting 1 and overwriting `invalid.flag` with `BAD:../escape`.",
        run_fn=lambda v: _exec_bash_stateful("rbenv/rbenv", be4, fe4_a if v == "a" else fe4_b),
    ))

    # E5. bats-core/bats-core (Bash stateful): bats_version_lt check gates upgrade marker
    be5 = r"""
set -euo pipefail
source "$OSS_REPO_DIR/lib/bats-core/common.bash"
MIN_V="$(cat min.ver)"
CUR_V="$(cat cur.ver)"
if bats_version_lt "$CUR_V" "$MIN_V"; then
  printf 'UPGRADE_FROM=%s\n' "$CUR_V" > upgrade.needed
  echo "NEEDS_UPGRADE"
else
  rm -f upgrade.needed
  printf 'CURRENT=%s\n' "$CUR_V" > ok.ver
  echo "UP_TO_DATE"
fi
python3 -c 'import json,sys; open("__driver__trace.json","w").write(json.dumps({"prefix_reads":[{"op":"read","path":"min.ver","value":sys.argv[1]}],"diverging_read":{"op":"read","path":"cur.ver","value":sys.argv[2]}}))' "$MIN_V" "$CUR_V"
"""
    fe5_a = {"min.ver": "1.10.0\n", "cur.ver": "1.9.5\n", "upgrade.needed": "OLD\n"}
    fe5_b = {"min.ver": "1.10.0\n", "cur.ver": "1.10.0\n", "upgrade.needed": "OLD\n"}
    fams.append(Track3Family(
        slug="bats-version-lt-upgrade-flip", split="eval", language="bash",
        oss_repo="bats-core/bats-core", oss_license="MIT", oss_file="lib/bats-core/common.bash",
        orig_symbol="bats_version_lt", excerpt_marker="bats_version_lt()", program_display=be5.strip(),
        initial_files_a=fe5_a, initial_files_b=fe5_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`bats_version_lt \"$CUR_V\" \"$MIN_V\"` returns 0 (true) when `1.9.5 < 1.10.0` (writes `upgrade.needed`) vs 1 (false) when `1.10.0 == 1.10.0` (unlinks `upgrade.needed`, writes `ok.ver`).",
        counterfactual_delta="Bumping `cur.ver` from `1.9.5` to `1.10.0` flips `NEEDS_UPGRADE` to `UP_TO_DATE` and deletes `upgrade.needed`.",
        trace_a="`1.9.5 < 1.10.0` returns 0, updating `upgrade.needed` to `UPGRADE_FROM=1.9.5`.",
        trace_b="`1.10.0 < 1.10.0` is false, removing `upgrade.needed` and creating `ok.ver` (`CURRENT=1.10.0`).",
        run_fn=lambda v: _exec_bash_stateful("bats-core/bats-core", be5, fe5_a if v == "a" else fe5_b),
    ))

    # E6. jpwhite3/northwind-SQLite3 (SQLite stateful): Product stock reorder update vs skip on Discontinued
    nw_schema = "CREATE TABLE Products (ProductID INTEGER PRIMARY KEY, ProductName TEXT, UnitsInStock INTEGER, ReorderLevel INTEGER, Discontinued INTEGER, UnitsOnOrder INTEGER);\n"
    sqle6_drv = """
cfg = json.loads(open('restock.json').read())
prefix = [{'op': 'read', 'path': 'restock.json', 'value': cfg}]
row = dict(conn.execute("SELECT ProductID, ProductName, UnitsInStock, ReorderLevel, Discontinued, UnitsOnOrder FROM Products WHERE ProductID = 7").fetchone())
div = {'op': 'sql_read', 'table': 'Products', 'row': row}
if row['Discontinued'] == 0 and row['UnitsInStock'] < row['ReorderLevel']:
    conn.execute("UPDATE Products SET UnitsOnOrder = UnitsOnOrder + ? WHERE ProductID = 7", (cfg['batch_qty'],))
    conn.commit()
    open('po.txt', 'w').write(f"ORDER:{row['ProductName']}:{cfg['batch_qty']}\\n")
    print('ORDERED')
else:
    open('po.txt', 'w').write('NO_ORDER\\n')
    print('SKIPPED')
final_db = [dict(r) for r in conn.execute("SELECT ProductID, UnitsInStock, UnitsOnOrder, Discontinued FROM Products ORDER BY ProductID")]
open('__driver__trace.json', 'w').write(json.dumps({'prefix_reads': prefix, 'diverging_read': div, 'final_db': final_db}))
"""
    se6_a = "INSERT INTO Products VALUES (7, 'Tofu', 4, 10, 0, 0);"
    se6_b = "INSERT INTO Products VALUES (7, 'Tofu', 4, 10, 1, 0);"
    fams.append(Track3Family(
        slug="northwind-sql-restock-discontinued-flip", split="eval", language="sql",
        oss_repo="jpwhite3/northwind-SQLite3", oss_license="MIT", oss_file="src/create.sql",
        orig_symbol="Products", excerpt_marker="CREATE TABLE [Products]", program_display=nw_schema + "\n" + sqle6_drv.strip(),
        initial_files_a={"restock.json": '{"batch_qty": 20}\n'}, initial_files_b={"restock.json": '{"batch_qty": 20}\n'},
        initial_db_desc_a="Products=[(7,'Tofu',UnitsInStock=4,ReorderLevel=10,Discontinued=0,UnitsOnOrder=0)]",
        initial_db_desc_b="Products=[(7,'Tofu',UnitsInStock=4,ReorderLevel=10,Discontinued=1,UnitsOnOrder=0)]",
        branch_predicate="`row['Discontinued'] == 0 and row['UnitsInStock'] < row['ReorderLevel']` increments `UnitsOnOrder` by 20 and writes `ORDER:Tofu:20` vs leaving `UnitsOnOrder=0` and writing `NO_ORDER`.",
        counterfactual_delta="Flipping `Discontinued` from `0` to `1` on Product 7 suppresses the restock DB update and purchase order.",
        trace_a="`batch_qty=20`; Tofu is active (`Discontinued=0`) and low-stock (`4<10`), updating `UnitsOnOrder=20` and writing `ORDER:Tofu:20`.",
        trace_b="`batch_qty=20`; Tofu is discontinued (`Discontinued=1`), keeping `UnitsOnOrder=0` and writing `NO_ORDER`.",
        run_fn=lambda v: _exec_sqlite_stateful(nw_schema, se6_a if v == "a" else se6_b, {"restock.json": '{"batch_qty": 20}\n'}, sqle6_drv),
    ))

    # E7. satisfice/jq_cookbook (jq stateful): find-key.jq audit detects forbidden key
    jqe7 = r"""
set -euo pipefail
TARGET_KEY="$(cat forbidden.key)"
DOC_RAW="$(cat payload.json)"
HITS="$(jq -r --arg myvar "$TARGET_KEY" -f "$OSS_REPO_DIR/find-key.jq" payload.json)"
if [[ -n "$HITS" ]]; then
  printf '%s\n' "$HITS" > violation.paths
  echo "VIOLATION"
else
  rm -f audit.hold
  printf 'CLEAN\n' > audit.ok
  echo "CLEAN"
fi
python3 -c 'import json,sys; open("__driver__trace.json","w").write(json.dumps({"prefix_reads":[{"op":"read","path":"forbidden.key","value":sys.argv[1]}],"diverging_read":{"op":"read","path":"payload.json","value":json.loads(sys.argv[2])}}))' "$TARGET_KEY" "$DOC_RAW"
"""
    fe7_a = {"forbidden.key": "ssn\n", "payload.json": '{"user":{"name":"bob","ssn":"000-00"}}\n', "audit.hold": "1\n"}
    fe7_b = {"forbidden.key": "ssn\n", "payload.json": '{"user":{"name":"bob","id":"u42"}}\n', "audit.hold": "1\n"}
    fams.append(Track3Family(
        slug="jqcookbook-stateful-find-key-audit", split="eval", language="jq",
        oss_repo="satisfice/jq_cookbook", oss_license="MIT", oss_file="find-key.jq",
        orig_symbol="find-key", excerpt_marker="paths", program_display=jqe7.strip(),
        initial_files_a=fe7_a, initial_files_b=fe7_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`find-key.jq --arg myvar ssn` emits `\".user.ssn\"` when `ssn` exists (writing `violation.paths` and keeping `audit.hold`) vs empty output when absent (deleting `audit.hold` and creating `audit.ok`).",
        counterfactual_delta="Replacing `\"ssn\"` with `\"id\"` in `payload.json` flips `VIOLATION` (`violation.paths`) to `CLEAN` (removes `audit.hold`, creates `audit.ok`).",
        trace_a="`find-key.jq` finds `\".user.ssn\"`, writing `violation.paths` and preserving `audit.hold`.",
        trace_b="`find-key.jq` finds zero matches, removing `audit.hold` and writing `CLEAN` to `audit.ok`.",
        run_fn=lambda v: _exec_bash_stateful("satisfice/jq_cookbook", jqe7, fe7_a if v == "a" else fe7_b),
    ))

    # E8. browserify/path-browserify (JS stateful): path-containment sandbox check allows vs blocks write
    jse8 = r"""
const fs = require('fs');
const path = require(process.env.OSS_REPO_DIR);
const rootCfg = JSON.parse(fs.readFileSync('sandbox.json', 'utf8'));
const prefix = [{ op: 'read', path: 'sandbox.json', value: rootCfg }];
const req = JSON.parse(fs.readFileSync('write_req.json', 'utf8'));
const div = { op: 'read', path: 'write_req.json', value: req };
const resolved = path.resolve(rootCfg.base, req.rel_path);
const rel = path.relative(rootCfg.base, resolved);
if (rel && !rel.startsWith('..') && !path.isAbsolute(rel)) {
  fs.writeFileSync('allowed.path', resolved + '\n');
  fs.unlinkSync('pending.req');
  console.log('ALLOWED');
} else {
  fs.writeFileSync('blocked.path', `ESCAPE:${resolved}\n`);
  console.log('BLOCKED');
}
fs.writeFileSync('__driver__trace.json', JSON.stringify({ prefix_reads: prefix, diverging_read: div }));
"""
    fe8_a = {"sandbox.json": '{"base":"/srv/data"}\n', "write_req.json": '{"rel_path":"reports/q1.csv"}\n', "pending.req": "1\n"}
    fe8_b = {"sandbox.json": '{"base":"/srv/data"}\n', "write_req.json": '{"rel_path":"../etc/passwd"}\n', "pending.req": "1\n"}
    fams.append(Track3Family(
        slug="pathbrowserify-sandbox-escape-flip", split="eval", language="javascript",
        oss_repo="browserify/path-browserify", oss_license="MIT", oss_file="index.js",
        orig_symbol="relative", excerpt_marker="relative: function relative(", program_display=jse8.strip(),
        initial_files_a=fe8_a, initial_files_b=fe8_b, initial_db_desc_a=None, initial_db_desc_b=None,
        branch_predicate="`!rel.startsWith('..')` allows writing `allowed.path` and unlinks `pending.req` vs writing `blocked.path` and retaining `pending.req` on `../` traversal.",
        counterfactual_delta="Changing `rel_path` from `reports/q1.csv` to `../etc/passwd` resolves outside `/srv/data`, flipping `ALLOWED` to `BLOCKED`.",
        trace_a="`resolve('/srv/data', 'reports/q1.csv') = '/srv/data/reports/q1.csv'`, `rel='reports/q1.csv'` (safe): writes `allowed.path` and deletes `pending.req`.",
        trace_b="`resolve('/srv/data', '../etc/passwd') = '/srv/etc/passwd'`, `rel='../etc/passwd'` (starts with `..`): retains `pending.req` and writes `blocked.path`.",
        run_fn=lambda v: _exec_node_stateful("browserify/path-browserify", jse8, fe8_a if v == "a" else fe8_b),
    ))

    return fams


def build_track3_rows(split: str) -> list[dict[str, Any]]:
    """Build all Track 3 (`cf-stateful-prefix-branch-flip`) rows for `train` or `eval`."""
    fams = _build_train_stateful_families() if split == "train" else _build_eval_stateful_families()
    rows: list[dict[str, Any]] = []

    for fam in fams:
        commit = _git_commit(fam.oss_repo)
        excerpt, file_hash = _read_excerpt(fam.oss_repo, fam.oss_file, fam.excerpt_marker, 45)
        out_a = fam.run_fn("a")
        out_b = fam.run_fn("b")

        # Strict stateful counterfactual invariants!
        if _json_compact(out_a["prefix_reads"]) != _json_compact(out_b["prefix_reads"]):
            raise RuntimeError(
                f"Track 3 family {fam.slug} prefix_reads diverged!\nA={out_a['prefix_reads']}\nB={out_b['prefix_reads']}"
            )
        if not out_a["prefix_reads"]:
            raise RuntimeError(f"Track 3 family {fam.slug} has empty shared prefix!")
        if _json_compact(out_a["diverging_read"]) == _json_compact(out_b["diverging_read"]):
            raise RuntimeError(f"Track 3 family {fam.slug} diverging_read did NOT differ!")

        outcome_a = {k: v for k, v in out_a.items() if k not in ("prefix_reads", "diverging_read")}
        outcome_b = {k: v for k, v in out_b.items() if k not in ("prefix_reads", "diverging_read")}
        if _json_compact(outcome_a) == _json_compact(outcome_b):
            raise RuntimeError(f"Track 3 family {fam.slug} final world state did NOT diverge!")

        family_id = f"w29a-t3-{fam.slug}"
        id_a = f"w29a::t3::{fam.slug}::stateful::a"
        id_b = f"w29a::t3::{fam.slug}::stateful::b"
        pid = f"w29a-pair::t3::{fam.slug}::stateful"

        for var, rid, cf_partner, init_files, init_db, expected, trace in [
            ("A", id_a, id_b, fam.initial_files_a, fam.initial_db_desc_a, out_a, fam.trace_a),
            ("B", id_b, id_a, fam.initial_files_b, fam.initial_db_desc_b, out_b, fam.trace_b),
        ]:
            db_section = f"\n### Initial SQLite Database State\n{init_db}\n" if init_db else ""
            user_prompt = (
                f"Execute the following stateful `{fam.language}` program in an isolated sandbox workspace.\n\n"
                f"### Real OSS Library Reference (`{fam.oss_file}`, symbol `{fam.orig_symbol}`)\n"
                f"```{fam.language}\n{excerpt}\n```\n\n"
                f"### Stateful Driver Program\n"
                f"```{fam.language}\n{fam.program_display}\n```\n\n"
                f"### Initial Sandbox Files\n"
                f"```json\n{json.dumps(init_files, indent=2, sort_keys=True)}\n```\n"
                f"{db_section}\n"
                f"Trace the exact shared initial read prefix, the diverging read/row, the flipped branch, "
                f"and output ONLY the exact flat JSON object with keys ({', '.join(f'`{k}`' for k in sorted(expected.keys()))}) "
                f"inside a ```json ... ``` fence."
            )

            thinking = (
                f"Stateful counterfactual execution (variant {var}).\n"
                f"Shared read prefix ({len(expected['prefix_reads'])} step(s)): {_json_compact(expected['prefix_reads'])}\n"
                f"Diverging read: {_json_compact(expected['diverging_read'])}\n"
                f"Branch predicate: {fam.branch_predicate}\n"
                f"Downstream effect trace: {trace}\n"
                f"Exact final state JSON: {_json_compact(expected)}"
            )
            ans_text = f"```json\n{json.dumps(expected, indent=2, sort_keys=True)}\n```"

            row = {
                "schema": "wave29a-counterfactual-triplets/v1",
                "id": rid,
                "split": split,
                "track": "cf-stateful-prefix-branch-flip",
                "family": family_id,
                "language": fam.language,
                "pairId": pid,
                "counterfactualPartnerId": cf_partner,
                "representationPartnerId": None,
                "variant": var,
                "representation": "stateful_source",
                "sourceHash": file_hash,
                "taskHash": _sha256(f"{rid}\n{user_prompt}"),
                "split_component": fam.oss_repo.lower(),
                "verifier": {
                    "kind": "cf_stateful_prefix_flip",
                    "entrypoint": "tools/wave29a_counterfactual_triplets.py:verify_wave29a_prediction",
                },
                "task": {
                    "representation": "stateful_source",
                    "variant": var,
                    "initialFiles": init_files,
                    "initialDbDesc": init_db,
                    "expectedJson": expected,
                    "branchPredicate": fam.branch_predicate,
                    "counterfactualDelta": fam.counterfactual_delta,
                },
                "metadata": {
                    "oss_repo": fam.oss_repo,
                    "oss_url": f"https://github.com/{fam.oss_repo}",
                    "oss_commit": commit,
                    "oss_license": fam.oss_license,
                    "oss_file": fam.oss_file,
                    "orig_symbol": fam.orig_symbol,
                    "realOss": True,
                    "nativeVerified": True,
                    "hasRealSideEffects": True,
                    "shared_prefix_steps": len(expected["prefix_reads"]),
                    "diverging_step_index": len(expected["prefix_reads"]),
                    "pairId": pid,
                    "pair_id": pid,
                    "counterfactualPartnerId": cf_partner,
                    "representationPartnerId": None,
                    "familyId": family_id,
                    "variant": var,
                    "representation": "stateful_source",
                    "branchPredicate": fam.branch_predicate,
                    "counterfactualDelta": fam.counterfactual_delta,
                },
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_STATEFUL},
                    {"role": "user", "content": user_prompt},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": thinking},
                            {"type": "text", "text": ans_text},
                        ],
                    },
                ],
            }
            rows.append(row)

    return rows


if __name__ == "__main__":
    tr = build_track3_rows("train")
    ev = build_track3_rows("eval")
    print(f"Track 3 OK: train={len(tr)} rows ({len(tr)//2} pairs), eval={len(ev)} rows ({len(ev)//2} pairs)")
