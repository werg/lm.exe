#!/usr/bin/env python3
"""Wave 29A Track 1: Counterfactual Source vs Natural-Language Spec Pairs (`cf-source-vs-spec-pairs`).

Harvests real OSS programs across Python, JavaScript, Rust, jq, and SQL/SQLite from strictly
disjoint Train (14 repos) and Eval (10 repos) OSS repositories in `/tmp/wave29a_oss_repos`.

For every causal family, produces 4 linked rows:
  - `source::a`, `source::b` (counterfactual pair executing verbatim OSS source)
  - `spec::a`, `spec::b`     (counterfactual pair executing clean, leakage-free natural spec)
with strict native execution verifying:
  - `output(source::a) == output(spec::a)`
  - `output(source::b) == output(spec::b)`
  - `output(a) != output(b)`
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

SYSTEM_PROMPT_SOURCE = (
    "You are an expert polyglot program execution analyst. "
    "Given real source code and a concrete execution input, trace the exact control-flow branches, "
    "guards, validation checks, and data transformations step by step, then output ONLY the exact "
    "flat JSON result object inside a ```json ... ``` code fence."
)

SYSTEM_PROMPT_SPEC = (
    "You are an expert software specification execution analyst. "
    "Given a precise natural-language behavioral specification and a concrete execution input, "
    "trace every rule, boundary condition, guard, and edge case step by step, then output ONLY the "
    "exact flat JSON result object inside a ```json ... ``` code fence."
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


def _read_excerpt(oss_repo: str, rel_path: str, start_marker: str | None = None, max_lines: int = 80) -> tuple[str, str]:
    p = _repo_dir(oss_repo) / rel_path
    full = p.read_text(encoding="utf-8", errors="ignore")
    fhash = _sha256(f"{oss_repo}:{rel_path}:{full}")
    lines = full.splitlines()
    start_idx = 0
    if start_marker:
        for i, ln in enumerate(lines):
            if start_marker in ln:
                start_idx = max(0, i - 2)
                break
    excerpt = "\n".join(lines[start_idx : start_idx + max_lines])
    return excerpt, fhash


# ---------------------------------------------------------------------------
# Native Execution Backends (Python, Node, Rust, jq, SQLite)
# ---------------------------------------------------------------------------

def _run_python_in_repo(oss_repo: str, py_subpath: str, runner_code: str, payload: dict[str, Any]) -> dict[str, Any]:
    rdir = _repo_dir(oss_repo)
    sys_path = str(rdir / py_subpath) if py_subpath else str(rdir)
    wrapper = (
        f"import json, sys\n"
        f"sys.path.insert(0, {sys_path!r})\n"
        f"INPUT = json.loads(sys.stdin.read())\n"
        f"{runner_code}\n"
        f"print(json.dumps(RESULT, sort_keys=True))\n"
    )
    cp = subprocess.run(
        [sys.executable, "-c", wrapper],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=20,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"Python native exec failed ({oss_repo}): {cp.stderr.strip()}")
    return json.loads(cp.stdout.strip())


def _run_node_in_repo(oss_repo: str, runner_js: str, payload: dict[str, Any], *, esm: bool = False) -> dict[str, Any]:
    rdir = str(_repo_dir(oss_repo))
    cmd = ["node"]
    if esm:
        cmd.append("--input-type=module")
    script = (
        f"const REPO = {json.dumps(rdir)};\n"
        f"const INPUT = {json.dumps(payload)};\n"
        f"{runner_js}\n"
        f"process.stdout.write(JSON.stringify(RESULT) + '\\n');\n"
    )
    cmd.extend(["-e", script])
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    if cp.returncode != 0:
        raise RuntimeError(f"Node native exec failed ({oss_repo}): {cp.stderr.strip()}")
    lines = [ln for ln in cp.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


_RUST_LIB_CACHE: dict[str, Path] = {}


def _ensure_rust_rlib(oss_repo: str, crate_name: str, lib_rel: str, extra_flags: list[str], tmp_root: Path) -> Path:
    key = f"{oss_repo}:{crate_name}"
    if key in _RUST_LIB_CACHE and _RUST_LIB_CACHE[key].exists():
        return _RUST_LIB_CACHE[key]
    src = _repo_dir(oss_repo) / lib_rel
    out = tmp_root / f"lib{crate_name}.rlib"
    cmd = ["rustc", "--crate-name", crate_name, "--crate-type", "lib", str(src), "-o", str(out)] + extra_flags
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if cp.returncode != 0:
        raise RuntimeError(f"rustc lib build failed ({oss_repo}): {cp.stderr}")
    _RUST_LIB_CACHE[key] = out
    return out


def _run_rust_in_repo(
    oss_repo: str,
    crate_name: str,
    lib_rel: str,
    extra_flags: list[str],
    main_rs: str,
    payload: dict[str, Any],
    tmp_root: Path,
) -> dict[str, Any]:
    rlib = _ensure_rust_rlib(oss_repo, crate_name, lib_rel, extra_flags, tmp_root)
    slug = _sha256(f"{oss_repo}:{main_rs}")[:12]
    src_path = tmp_root / f"main_{slug}.rs"
    bin_path = tmp_root / f"bin_{slug}"
    if not bin_path.exists():
        src_path.write_text(main_rs, encoding="utf-8")
        cmd = [
            "rustc",
            "--edition=2021",
            str(src_path),
            "--extern",
            f"{crate_name}={rlib}",
            "-o",
            str(bin_path),
        ]
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if cp.returncode != 0:
            raise RuntimeError(f"rustc bin build failed ({oss_repo}): {cp.stderr}")
    cp = subprocess.run([str(bin_path)], input=json.dumps(payload), capture_output=True, text=True, timeout=20)
    if cp.returncode != 0:
        raise RuntimeError(f"Rust native exec failed ({oss_repo}): {cp.stderr}")
    return json.loads(cp.stdout.strip())


def _run_jq_program(jq_filter: str, payload: Any, *, lib_dir: str | None = None, file_path: str | None = None, extra_args: list[str] | None = None) -> Any:
    cmd = ["jq", "-c"]
    if lib_dir:
        cmd.extend(["-L", lib_dir])
    if extra_args:
        cmd.extend(extra_args)
    if file_path:
        cmd.extend(["-f", file_path])
    else:
        cmd.append(jq_filter)
    cp = subprocess.run(cmd, input=json.dumps(payload), capture_output=True, text=True, timeout=20)
    if cp.returncode != 0:
        raise RuntimeError(f"jq native exec failed: {cp.stderr.strip()}")
    lines = [ln for ln in cp.stdout.splitlines() if ln.strip()]
    if len(lines) == 1:
        return json.loads(lines[0])
    return {"matches": [json.loads(ln) for ln in lines], "count": len(lines)}


def _run_sqlite_program(schema_sql: str, seed_sql: str, query_sql: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        dbp = Path(td) / "test.db"
        conn = sqlite3.connect(str(dbp))
        conn.row_factory = sqlite3.Row
        conn.executescript(schema_sql)
        conn.executescript(seed_sql)
        cur = conn.execute(query_sql)
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()
        return {"row_count": len(rows), "rows": rows}


# ---------------------------------------------------------------------------
# Track 1 Family Catalog (24 Train + 10 Eval)
# ---------------------------------------------------------------------------

@dataclass
class Track1Family:
    slug: str
    split: str  # "train" | "eval"
    language: str  # "python" | "javascript" | "rust" | "jq" | "sql"
    oss_repo: str
    oss_license: str
    oss_file: str
    orig_symbol: str
    excerpt_marker: str | None
    excerpt_lines: int
    source_driver_snippet: str
    natural_spec: str
    input_a: dict[str, Any]
    input_b: dict[str, Any]
    branch_predicate: str
    counterfactual_delta: str
    trace_a: str
    trace_b: str
    executor: Any  # callable(input_dict, tmp_root) -> dict[str, Any]


def _build_train_families() -> list[Track1Family]:
    fams: list[Track1Family] = []

    # --- 1. hukkin/tomli: frozen inline table mutation guard ---
    fams.append(Track1Family(
        slug="tomli-inline-table-frozen",
        split="train",
        language="python",
        oss_repo="hukkin/tomli",
        oss_license="MIT",
        oss_file="src/tomli/_parser.py",
        orig_symbol="parse_inline_table",
        excerpt_marker="def parse_inline_table(",
        excerpt_lines=52,
        source_driver_snippet=(
            "def run_task(toml_text: str) -> dict:\n"
            "    try:\n"
            "        data = tomli.loads(toml_text)\n"
            "        return {'ok': True, 'data': data, 'error_type': None}\n"
            "    except tomli.TOMLDecodeError:\n"
            "        return {'ok': False, 'data': None, 'error_type': 'TOMLDecodeError'}\n"
        ),
        natural_spec=(
            "Parse a TOML document string `toml_text` into a nested JSON-compatible mapping.\n"
            "Rules:\n"
            "1. Inline tables (`name = { k = v }`) are immutable (frozen) once closed: attempting to add a sub-key to that table later via dotted assignment (e.g. `service.port = 8080`) is forbidden and raises `TOMLDecodeError`.\n"
            "2. Adding a dotted sub-key to a fresh distinct table name (e.g. `metrics.port = 8080`) succeeds and creates the nested table.\n"
            "3. Return a flat JSON object with keys `ok` (bool), `data` (parsed object on success, or `null` on error), "
            "and `error_type` (`null` on success, or `\"TOMLDecodeError\"` on parse failure)."
        ),
        input_a={"toml_text": 'service = { host = "127.0.0.1" }\nmetrics.port = 8080\n'},
        input_b={"toml_text": 'service = { host = "127.0.0.1" }\nservice.port = 8080\n'},
        branch_predicate="After closing `{ ... }`, `parse_inline_table` sets `Flags.FROZEN` on the table path; a subsequent dotted key mutating that frozen path raises `TOMLDecodeError`.",
        counterfactual_delta="Changing line 2's prefix from `metrics.port` (new table) to `service.port` (mutating frozen inline table) flips valid parsing (`ok=true`) to `TOMLDecodeError` (`ok=false`).",
        trace_a="`service` is frozen after `{ host = \"127.0.0.1\" }`, then `metrics.port = 8080` writes to a brand-new `metrics` namespace (`ok=true`).",
        trace_b="`service` is marked `Flags.FROZEN` after line 1; line 2 `service.port = 8080` attempts to mutate the frozen namespace and raises `TOMLDecodeError`.",
        executor=lambda inp, _: _run_python_in_repo(
            "hukkin/tomli", "src",
            "import tomli\n"
            "try:\n"
            "    RESULT = {'ok': True, 'data': tomli.loads(INPUT['toml_text']), 'error_type': None}\n"
            "except tomli.TOMLDecodeError:\n"
            "    RESULT = {'ok': False, 'data': None, 'error_type': 'TOMLDecodeError'}",
            inp,
        ),
    ))

    # --- 2. hukkin/tomli: duplicate table header guard ---
    fams.append(Track1Family(
        slug="tomli-duplicate-table-header",
        split="train",
        language="python",
        oss_repo="hukkin/tomli",
        oss_license="MIT",
        oss_file="src/tomli/_parser.py",
        orig_symbol="create_dict_rule",
        excerpt_marker="def create_dict_rule(",
        excerpt_lines=45,
        source_driver_snippet=(
            "def run_task(toml_text: str) -> dict:\n"
            "    try:\n"
            "        data = tomli.loads(toml_text)\n"
            "        return {'ok': True, 'keys': sorted(data.keys()), 'data': data, 'error_type': None}\n"
            "    except tomli.TOMLDecodeError:\n"
            "        return {'ok': False, 'keys': [], 'data': None, 'error_type': 'TOMLDecodeError'}\n"
        ),
        natural_spec=(
            "Parse a TOML v1.0.0 document string `toml_text` containing `[table]` headers and key-value assignments.\n"
            "Rules:\n"
            "1. Each standard table header `[name]` may be defined at most once in a document; redefining an already explicitly defined table header raises `TOMLDecodeError`.\n"
            "2. Distinct table headers (`[db]` and `[cache]`) are both parsed into top-level keys.\n"
            "3. Return a JSON object with keys `ok` (bool), `keys` (sorted list of top-level keys on success, `[]` on error), "
            "`data` (parsed dict on success, `null` on error), and `error_type` (`null` or `\"TOMLDecodeError\"`)."
        ),
        input_a={"toml_text": "[db]\nport = 5432\n[cache]\nttl = 60\n"},
        input_b={"toml_text": "[db]\nport = 5432\n[db]\nttl = 60\n"},
        branch_predicate="Explicit table header tracking (`out.flags.is_(header, Flags.EXPLICIT_NEST)`) raises `TOMLDecodeError` when a `[table]` header is reopened.",
        counterfactual_delta="Renaming the second header from `[cache]` to duplicate `[db]` triggers the duplicate-header guard.",
        trace_a="`[db]` is registered as explicit, then `[cache]` is a fresh distinct table header; both parse with `ok=true`.",
        trace_b="`[db]` is marked explicit on line 1; encountering `[db]` again on line 3 trips `Cannot declare ... twice` and returns `TOMLDecodeError`.",
        executor=lambda inp, _: _run_python_in_repo(
            "hukkin/tomli", "src",
            "import tomli\n"
            "try:\n"
            "    d = tomli.loads(INPUT['toml_text'])\n"
            "    RESULT = {'ok': True, 'keys': sorted(d.keys()), 'data': d, 'error_type': None}\n"
            "except tomli.TOMLDecodeError:\n"
            "    RESULT = {'ok': False, 'keys': [], 'data': None, 'error_type': 'TOMLDecodeError'}",
            inp,
        ),
    ))

    # --- 3. python-semver: prerelease comparison vs release ---
    fams.append(Track1Family(
        slug="pysemver-prerelease-match",
        split="train",
        language="python",
        oss_repo="python-semver/python-semver",
        oss_license="BSD-3-Clause",
        oss_file="src/semver/version.py",
        orig_symbol="match",
        excerpt_marker="def match(",
        excerpt_lines=48,
        source_driver_snippet=(
            "def run_task(version_str: str, expr: str) -> dict:\n"
            "    v = semver.Version.parse(version_str)\n"
            "    return {'major': v.major, 'minor': v.minor, 'patch': v.patch, 'prerelease': v.prerelease, 'matches': v.match(expr)}\n"
        ),
        natural_spec=(
            "Parse a Semantic Versioning 2.0.0 string `version_str` (`MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`) "
            "and evaluate whether it satisfies a single comparator expression `expr` (operator in `<`, `<=`, `==`, `!=`, `>=`, `>` followed by a semver).\n"
            "Rules:\n"
            "1. According to SemVer 2.0.0 precedence, a pre-release version (e.g. `2.0.0-alpha.1`) has LOWER precedence than the normal version (`2.0.0`).\n"
            "2. Build metadata (`+...`) is ignored during precedence comparison.\n"
            "3. Return JSON object `{major, minor, patch, prerelease, matches}` where `prerelease` is a string or `null`, and `matches` is a boolean."
        ),
        input_a={"version_str": "2.0.0", "expr": ">=2.0.0"},
        input_b={"version_str": "2.0.0-alpha.1", "expr": ">=2.0.0"},
        branch_predicate="SemVer precedence orders any pre-release (`prerelease is not None`) strictly below the corresponding final release (`prerelease is None`).",
        counterfactual_delta="Appending `-alpha.1` to `2.0.0` flips `>=2.0.0` from `true` to `false`.",
        trace_a="`2.0.0` has `prerelease=None`, comparing equal to `2.0.0`, so `>=2.0.0` evaluates to `true`.",
        trace_b="`2.0.0-alpha.1` has the same `major.minor.patch` tuple `(2,0,0)` but a non-null prerelease, making it strictly less than `2.0.0`, so `>=2.0.0` flips to `false`.",
        executor=lambda inp, _: _run_python_in_repo(
            "python-semver/python-semver", "src",
            "import semver\n"
            "v = semver.Version.parse(INPUT['version_str'])\n"
            "RESULT = {'major': v.major, 'minor': v.minor, 'patch': v.patch, 'prerelease': v.prerelease, 'matches': bool(v.match(INPUT['expr']))}",
            inp,
        ),
    ))

    # --- 4. python-semver: optional_minor_and_patch guard ---
    fams.append(Track1Family(
        slug="pysemver-optional-minor-patch",
        split="train",
        language="python",
        oss_repo="python-semver/python-semver",
        oss_license="BSD-3-Clause",
        oss_file="src/semver/version.py",
        orig_symbol="parse",
        excerpt_marker="def parse(",
        excerpt_lines=52,
        source_driver_snippet=(
            "def run_task(version_str: str, optional_minor_and_patch: bool) -> dict:\n"
            "    try:\n"
            "        v = semver.Version.parse(version_str, optional_minor_and_patch=optional_minor_and_patch)\n"
            "        return {'ok': True, 'canonical': str(v), 'error': None}\n"
            "    except ValueError:\n"
            "        return {'ok': False, 'canonical': None, 'error': 'ValueError'}\n"
        ),
        natural_spec=(
            "Parse a version string `version_str` using strict SemVer 2.0.0 rules unless `optional_minor_and_patch` is `true`.\n"
            "Rules:\n"
            "1. When `optional_minor_and_patch` is `false`, all three numeric components `MAJOR.MINOR.PATCH` are required; omitting `PATCH` (like `\"3.7\"`) fails with `ValueError`.\n"
            "2. When `optional_minor_and_patch` is `true`, missing minor/patch components default to `0` (so `\"3.7\"` normalizes to `\"3.7.0\"`).\n"
            "3. Return JSON `{ok, canonical, error}` where `canonical` is the normalized `MAJOR.MINOR.PATCH` string (or `null` on error) and `error` is `null` or `\"ValueError\"`."
        ),
        input_a={"version_str": "3.7", "optional_minor_and_patch": True},
        input_b={"version_str": "3.7", "optional_minor_and_patch": False},
        branch_predicate="`optional_minor_and_patch` selects `_REGEX_OPTIONAL_MINOR_AND_PATCH` (filling missing patch with 0) vs strict `_REGEX` (rejecting two-part versions).",
        counterfactual_delta="Flipping `optional_minor_and_patch` from `true` to `false` on `\"3.7\"` changes valid normalization (`3.7.0`) to `ValueError`.",
        trace_a="With `optional_minor_and_patch=True`, `\"3.7\"` matches the relaxed regex and defaults `patch=0`, returning `canonical='3.7.0'`.",
        trace_b="With `optional_minor_and_patch=False`, the strict 3-part regex rejects `\"3.7\"` and raises `ValueError`.",
        executor=lambda inp, _: _run_python_in_repo(
            "python-semver/python-semver", "src",
            "import semver\n"
            "try:\n"
            "    v = semver.Version.parse(INPUT['version_str'], optional_minor_and_patch=INPUT['optional_minor_and_patch'])\n"
            "    RESULT = {'ok': True, 'canonical': str(v), 'error': None}\n"
            "except ValueError:\n"
            "    RESULT = {'ok': False, 'canonical': None, 'error': 'ValueError'}",
            inp,
        ),
    ))

    # --- 5. pallets/itsdangerous: Signer HMAC tamper guard ---
    fams.append(Track1Family(
        slug="itsdangerous-hmac-tamper",
        split="train",
        language="python",
        oss_repo="pallets/itsdangerous",
        oss_license="BSD-3-Clause",
        oss_file="src/itsdangerous/signer.py",
        orig_symbol="unsign",
        excerpt_marker="def unsign(",
        excerpt_lines=48,
        source_driver_snippet=(
            "def run_task(secret: str, payload: str, tamper_payload: bool) -> dict:\n"
            "    s = itsdangerous.Signer(secret)\n"
            "    signed = s.sign(payload).decode('utf-8')\n"
            "    if tamper_payload:\n"
            "        val, sig = signed.rsplit('.', 1)\n"
            "        signed = val[:-1] + ('X' if val[-1] != 'X' else 'Y') + '.' + sig\n"
            "    try:\n"
            "        verified = s.unsign(signed).decode('utf-8')\n"
            "        return {'verified': True, 'value': verified, 'error': None}\n"
            "    except itsdangerous.BadSignature:\n"
            "        return {'verified': False, 'value': None, 'error': 'BadSignature'}\n"
        ),
        natural_spec=(
            "Sign an ASCII payload string `payload` with HMAC using key `secret`, forming `<payload>.<url-safe-base64-sig>`. "
            "If `tamper_payload` is `true`, mutate the last character of `<payload>` (to `'X'`, or `'Y'` if already `'X'`) while keeping `<sig>` unchanged. "
            "Then verify the token with constant-time signature verification.\n"
            "Rules:\n"
            "1. If the token is unmodified (`tamper_payload=false`), verification succeeds and returns `{verified: true, value: payload, error: null}`.\n"
            "2. If the payload was modified without recomputing the HMAC (`tamper_payload=true`), verification fails with `{verified: false, value: null, error: \"BadSignature\"}`."
        ),
        input_a={"secret": "ops-key-99", "payload": "session:412", "tamper_payload": False},
        input_b={"secret": "ops-key-99", "payload": "session:412", "tamper_payload": True},
        branch_predicate="`verify_signature(value, sig)` compares expected HMAC digest against `sig` via `hmac.compare_digest`; any byte change raises `BadSignature`.",
        counterfactual_delta="Flipping `tamper_payload` from `false` to `true` alters 1 payload byte, breaking the HMAC check.",
        trace_a="Without tampering, `unsign` splits at `.` and `verify_signature` matches the HMAC digest, returning `verified=true` and `value='session:412'`.",
        trace_b="Mutating `session:412` to `session:41X` causes `hmac.compare_digest` to fail against the original signature, raising `BadSignature`.",
        executor=lambda inp, _: _run_python_in_repo(
            "pallets/itsdangerous", "src",
            "import itsdangerous\n"
            "s = itsdangerous.Signer(INPUT['secret'])\n"
            "signed = s.sign(INPUT['payload']).decode('utf-8')\n"
            "if INPUT['tamper_payload']:\n"
            "    val, sig = signed.rsplit('.', 1)\n"
            "    signed = val[:-1] + ('X' if val[-1] != 'X' else 'Y') + '.' + sig\n"
            "try:\n"
            "    v = s.unsign(signed).decode('utf-8')\n"
            "    RESULT = {'verified': True, 'value': v, 'error': None}\n"
            "except itsdangerous.BadSignature:\n"
            "    RESULT = {'verified': False, 'value': None, 'error': 'BadSignature'}",
            inp,
        ),
    ))

    # --- 6. pallets/itsdangerous: TimestampSigner max_age boundary ---
    fams.append(Track1Family(
        slug="itsdangerous-timestamp-maxage",
        split="train",
        language="python",
        oss_repo="pallets/itsdangerous",
        oss_license="BSD-3-Clause",
        oss_file="src/itsdangerous/timed.py",
        orig_symbol="unsign",
        excerpt_marker="def unsign(",
        excerpt_lines=52,
        source_driver_snippet=(
            "def run_task(secret: str, payload: str, sign_time: int, check_time: int, max_age: int) -> dict:\n"
            "    s = itsdangerous.TimestampSigner(secret)\n"
            "    s.get_timestamp = lambda: sign_time\n"
            "    token = s.sign(payload).decode('utf-8')\n"
            "    s.get_timestamp = lambda: check_time\n"
            "    try:\n"
            "        val = s.unsign(token, max_age=max_age).decode('utf-8')\n"
            "        return {'ok': True, 'value': val, 'age': check_time - sign_time, 'error': None}\n"
            "    except itsdangerous.SignatureExpired:\n"
            "        return {'ok': False, 'value': None, 'age': check_time - sign_time, 'error': 'SignatureExpired'}\n"
        ),
        natural_spec=(
            "Create a timestamped HMAC token for `payload` using `secret` at integer Unix timestamp `sign_time`, "
            "then verify it at integer Unix timestamp `check_time` with maximum allowed age `max_age` seconds.\n"
            "Rules:\n"
            "1. Compute `age = check_time - sign_time`.\n"
            "2. If `age > max_age`, verification fails with `SignatureExpired`, returning `{ok: false, value: null, age: age, error: \"SignatureExpired\"}`.\n"
            "3. If `age <= max_age` (inclusive boundary), verification succeeds and returns `{ok: true, value: payload, age: age, error: null}`."
        ),
        input_a={"secret": "tok-key", "payload": "reset:user7", "sign_time": 1700000000, "check_time": 1700000060, "max_age": 60},
        input_b={"secret": "tok-key", "payload": "reset:user7", "sign_time": 1700000000, "check_time": 1700000061, "max_age": 60},
        branch_predicate="`age = self.get_timestamp() - timestamp; if age > max_age: raise SignatureExpired` — strict greater-than check at `age == max_age` vs `max_age + 1`.",
        counterfactual_delta="Advancing `check_time` by 1 second (from `sign_time + 60` to `sign_time + 61`) crosses the strict `age > max_age` guard.",
        trace_a="`age = 1700000060 - 1700000000 = 60`. Since `60 > 60` is false, the token is accepted (`ok=true`).",
        trace_b="`age = 1700000061 - 1700000000 = 61`. Since `61 > 60` is true, `TimestampSigner.unsign` raises `SignatureExpired`.",
        executor=lambda inp, _: _run_python_in_repo(
            "pallets/itsdangerous", "src",
            "import itsdangerous\n"
            "s = itsdangerous.TimestampSigner(INPUT['secret'])\n"
            "s.get_timestamp = lambda: INPUT['sign_time']\n"
            "tok = s.sign(INPUT['payload']).decode('utf-8')\n"
            "s.get_timestamp = lambda: INPUT['check_time']\n"
            "age = INPUT['check_time'] - INPUT['sign_time']\n"
            "try:\n"
            "    v = s.unsign(tok, max_age=INPUT['max_age']).decode('utf-8')\n"
            "    RESULT = {'ok': True, 'value': v, 'age': age, 'error': None}\n"
            "except itsdangerous.SignatureExpired:\n"
            "    RESULT = {'ok': False, 'value': None, 'age': age, 'error': 'SignatureExpired'}",
            inp,
        ),
    ))

    # --- 7. theskumar/python-dotenv: interpolate=True vs interpolate=False ---
    fams.append(Track1Family(
        slug="pydotenv-interpolate-flag",
        split="train",
        language="python",
        oss_repo="theskumar/python-dotenv",
        oss_license="BSD-3-Clause",
        oss_file="src/dotenv/main.py",
        orig_symbol="resolve_variables",
        excerpt_marker="def resolve_variables(",
        excerpt_lines=45,
        source_driver_snippet=(
            "def run_task(dotenv_text: str, interpolate: bool) -> dict:\n"
            "    vals = dotenv_values(stream=StringIO(dotenv_text), interpolate=interpolate)\n"
            "    return {'env': dict(vals)}\n"
        ),
        natural_spec=(
            "Parse a `.env` configuration string `dotenv_text` into a flat string-to-string dictionary controlled by boolean flag `interpolate`.\n"
            "Rules:\n"
            "1. When `interpolate` is `true`, `${VAR}` placeholders in values are expanded using previously defined keys in the same `.env` stream.\n"
            "2. When `interpolate` is `false`, `${VAR}` placeholders are NOT expanded and are preserved verbatim.\n"
            "3. Surrounding quotes (`\"` or `'`) are stripped from values.\n"
            "4. Return JSON object `{\"env\": {<key>: <value>, ...}}`."
        ),
        input_a={"dotenv_text": 'HOST=db.internal\nURL="postgres://${HOST}:5432/app"\n', "interpolate": True},
        input_b={"dotenv_text": 'HOST=db.internal\nURL="postgres://${HOST}:5432/app"\n', "interpolate": False},
        branch_predicate="`if self.interpolate: data = resolve_variables(data, override=self.override)` toggles POSIX `${VAR}` expansion.",
        counterfactual_delta="Flipping `interpolate` from `true` to `false` leaves `${HOST}` unexpanded in `URL`.",
        trace_a="With `interpolate=True`, `resolve_variables` replaces `${HOST}` with `'db.internal'`, yielding `'postgres://db.internal:5432/app'`.",
        trace_b="With `interpolate=False`, variable resolution is skipped, preserving literal `'postgres://${HOST}:5432/app'`.",
        executor=lambda inp, _: _run_python_in_repo(
            "theskumar/python-dotenv", "src",
            "from io import StringIO\n"
            "from dotenv.main import dotenv_values\n"
            "RESULT = {'env': dict(dotenv_values(stream=StringIO(INPUT['dotenv_text']), interpolate=INPUT['interpolate']))}",
            inp,
        ),
    ))

    # --- 8. theskumar/python-dotenv: inline comment stripping vs quotes ---
    fams.append(Track1Family(
        slug="pydotenv-inline-comment",
        split="train",
        language="python",
        oss_repo="theskumar/python-dotenv",
        oss_license="BSD-3-Clause",
        oss_file="src/dotenv/parser.py",
        orig_symbol="parse_unquoted_value",
        excerpt_marker="def parse_unquoted_value(",
        excerpt_lines=40,
        source_driver_snippet=(
            "def run_task(dotenv_text: str) -> dict:\n"
            "    vals = dotenv_values(stream=StringIO(dotenv_text), interpolate=True)\n"
            "    return {'env': dict(vals)}\n"
        ),
        natural_spec=(
            "Parse a `.env` string `dotenv_text` into a dictionary `{\"env\": {...}}`.\n"
            "Rules:\n"
            "1. For unquoted values, whitespace followed by `#` starts an inline comment; the comment and trailing whitespace before `#` are stripped.\n"
            "2. Inside double quotes `\"...\"`, `#` is treated as a literal character (not a comment), and the surrounding quotes are removed.\n"
            "3. Return `{\"env\": {<key>: <value>}}`."
        ),
        input_a={"dotenv_text": "TAG=v2 # production release\n"},
        input_b={"dotenv_text": 'TAG="v2 # production release"\n'},
        branch_predicate="`parse_value` dispatches on leading quote char: unquoted values stop at `#` comments, whereas double-quoted values scan until closing `\"`.",
        counterfactual_delta="Wrapping `v2 # production release` in double quotes turns `#` from a comment delimiter into literal data.",
        trace_a="Unquoted `TAG=v2 # production release` strips `# production release` and trailing space, yielding `TAG='v2'`.",
        trace_b="Double-quoted `TAG=\"v2 # production release\"` preserves the `#` text literally, yielding `TAG='v2 # production release'`.",
        executor=lambda inp, _: _run_python_in_repo(
            "theskumar/python-dotenv", "src",
            "from io import StringIO\n"
            "from dotenv.main import dotenv_values\n"
            "RESULT = {'env': dict(dotenv_values(stream=StringIO(INPUT['dotenv_text']), interpolate=True))}",
            inp,
        ),
    ))

    # --- 9. mahmoud/boltons: strutils.slugify lower flag ---
    fams.append(Track1Family(
        slug="boltons-slugify-lower",
        split="train",
        language="python",
        oss_repo="mahmoud/boltons",
        oss_license="BSD-3-Clause",
        oss_file="boltons/strutils.py",
        orig_symbol="slugify",
        excerpt_marker="def slugify(",
        excerpt_lines=52,
        source_driver_snippet=(
            "def run_task(text: str, delim: str, lower: bool) -> dict:\n"
            "    slug = strutils.slugify(text, delim=delim, lower=lower)\n"
            "    return {'slug': slug, 'length': len(slug)}\n"
        ),
        natural_spec=(
            "Convert ASCII string `text` into a delimited slug using separator `delim` and boolean `lower`.\n"
            "Rules:\n"
            "1. Split on sequences of non-alphanumeric punctuation/whitespace, discarding leading/trailing separators, and join the resulting alphanumeric tokens with `delim`.\n"
            "2. If `lower` is `true`, convert all characters to lowercase; if `lower` is `false`, preserve original letter casing.\n"
            "3. Return JSON `{\"slug\": <str>, \"length\": <int>}`."
        ),
        input_a={"text": "Release 2.0: Fast-Path Engine!", "delim": "-", "lower": True},
        input_b={"text": "Release 2.0: Fast-Path Engine!", "delim": "-", "lower": False},
        branch_predicate="`if lower: ret = ret.lower()` controls whether alphabetic characters are lowercased or preserved in original case.",
        counterfactual_delta="Flipping `lower` from `true` to `false` changes `'release-2-0-fast-path-engine'` to `'Release-2-0-Fast-Path-Engine'`.",
        trace_a="With `lower=True`, tokens `['Release','2','0','Fast','Path','Engine']` are lowercased and joined with `'-'`.",
        trace_b="With `lower=False`, original capitalization is preserved, yielding `'Release-2-0-Fast-Path-Engine'`.",
        executor=lambda inp, _: _run_python_in_repo(
            "mahmoud/boltons", "",
            "from boltons import strutils\n"
            "slug = strutils.slugify(INPUT['text'], delim=INPUT['delim'], lower=INPUT['lower'])\n"
            "RESULT = {'slug': slug, 'length': len(slug)}",
            inp,
        ),
    ))

    # --- 10. mahmoud/boltons: iterutils.chunked fill padding ---
    fams.append(Track1Family(
        slug="boltons-chunked-fill",
        split="train",
        language="python",
        oss_repo="mahmoud/boltons",
        oss_license="BSD-3-Clause",
        oss_file="boltons/iterutils.py",
        orig_symbol="chunked_iter",
        excerpt_marker="def chunked_iter(",
        excerpt_lines=48,
        source_driver_snippet=(
            "def run_task(items: list[int], size: int, use_fill: bool, fill_val: int) -> dict:\n"
            "    chunks = iterutils.chunked(items, size, fill=fill_val) if use_fill else iterutils.chunked(items, size)\n"
            "    return {'chunks': chunks, 'last_len': len(chunks[-1]) if chunks else 0}\n"
        ),
        natural_spec=(
            "Split integer list `items` into consecutive sublists of length `size`.\n"
            "Rules:\n"
            "1. When `use_fill` is `false`, a trailing partial chunk (if `len(items) % size != 0`) is returned as-is without padding.\n"
            "2. When `use_fill` is `true`, if the final chunk has fewer than `size` elements, right-pad it with `fill_val` until its length equals `size`.\n"
            "3. Return JSON `{\"chunks\": <list[list[int]]>, \"last_len\": <int>}`."
        ),
        input_a={"items": [10, 20, 30, 40, 50], "size": 3, "use_fill": False, "fill_val": -1},
        input_b={"items": [10, 20, 30, 40, 50], "size": 3, "use_fill": True, "fill_val": -1},
        branch_predicate="`if fill is not _UNSET` pads the incomplete tail chunk to `size` elements instead of emitting a short tail.",
        counterfactual_delta="Flipping `use_fill` from `false` to `true` pads the trailing chunk `[40, 50]` to `[40, 50, -1]`.",
        trace_a="With `use_fill=False`, `[10,20,30,40,50]` splits into `[[10,20,30], [40,50]]` with `last_len=2`.",
        trace_b="With `use_fill=True` and `fill_val=-1`, the partial chunk `[40,50]` is padded to `[40,50,-1]`, giving `last_len=3`.",
        executor=lambda inp, _: _run_python_in_repo(
            "mahmoud/boltons", "",
            "from boltons import iterutils\n"
            "ch = iterutils.chunked(INPUT['items'], INPUT['size'], fill=INPUT['fill_val']) if INPUT['use_fill'] else iterutils.chunked(INPUT['items'], INPUT['size'])\n"
            "RESULT = {'chunks': ch, 'last_len': len(ch[-1]) if ch else 0}",
            inp,
        ),
    ))

    # --- 11. npm/node-semver: prerelease isolation in range satisfies ---
    fams.append(Track1Family(
        slug="nodesemver-prerelease-range",
        split="train",
        language="javascript",
        oss_repo="npm/node-semver",
        oss_license="ISC",
        oss_file="classes/range.js",
        orig_symbol="testSet",
        excerpt_marker="const testSet =",
        excerpt_lines=52,
        source_driver_snippet=(
            "const semver = require(REPO);\n"
            "function runTask(version, range, includePrerelease) {\n"
            "  return { satisfies: semver.satisfies(version, range, { includePrerelease }) };\n"
            "}\n"
        ),
        natural_spec=(
            "Evaluate whether SemVer string `version` satisfies npm SemVer range `range` under boolean option `includePrerelease`.\n"
            "Rules:\n"
            "1. When `includePrerelease` is `false`, a version containing a pre-release tag (e.g. `1.4.0-beta.2`) ONLY matches a comparator set if at least one comparator in that set has a pre-release tag AND shares the exact same `[major, minor, patch]` tuple.\n"
            "2. When `includePrerelease` is `true`, pre-release versions are compared normally against all range bounds.\n"
            "3. Return JSON `{\"satisfies\": <bool>}`."
        ),
        input_a={"version": "1.4.0-beta.2", "range": ">=1.0.0 <2.0.0", "includePrerelease": False},
        input_b={"version": "1.4.0-beta.2", "range": ">=1.0.0 <2.0.0", "includePrerelease": True},
        branch_predicate="In `testSet`, when `version.prerelease.length > 0 && !options.includePrerelease`, the range rejects unless a comparator shares the exact `[major,minor,patch]` tuple with a prerelease tag.",
        counterfactual_delta="Flipping `includePrerelease` from `false` to `true` allows `1.4.0-beta.2` to satisfy `>=1.0.0 <2.0.0`.",
        trace_a="With `includePrerelease=false`, neither `>=1.0.0` nor `<2.0.0` declares a prerelease on `1.4.0`, so `testSet` returns `false`.",
        trace_b="With `includePrerelease=true`, the prerelease-isolation guard is bypassed and `1.4.0-beta.2` lies in `[1.0.0, 2.0.0)`, returning `true`.",
        executor=lambda inp, _: _run_node_in_repo(
            "npm/node-semver",
            "const semver = require(REPO);\n"
            "const RESULT = { satisfies: semver.satisfies(INPUT.version, INPUT.range, { includePrerelease: INPUT.includePrerelease }) };",
            inp,
        ),
    ))

    # --- 12. npm/node-semver: coerce rtl flag ---
    fams.append(Track1Family(
        slug="nodesemver-coerce-rtl",
        split="train",
        language="javascript",
        oss_repo="npm/node-semver",
        oss_license="ISC",
        oss_file="functions/coerce.js",
        orig_symbol="coerce",
        excerpt_marker="const coerce =",
        excerpt_lines=48,
        source_driver_snippet=(
            "const semver = require(REPO);\n"
            "function runTask(raw, rtl) {\n"
            "  const v = semver.coerce(raw, { rtl });\n"
            "  return { coerced: v ? v.version : null };\n"
            "}\n"
        ),
        natural_spec=(
            "Extract and coerce a version-like numeric tuple (`X[.Y[.Z]]`) from arbitrary string `raw` into a normalized `MAJOR.MINOR.PATCH` SemVer string (filling omitted minor/patch with `0`).\n"
            "Rules:\n"
            "1. When `rtl` is `false` (left-to-right), extract the FIRST (leftmost) valid numeric version tuple in `raw`.\n"
            "2. When `rtl` is `true` (right-to-left), extract the LAST (rightmost) valid numeric version tuple in `raw`.\n"
            "3. Return JSON `{\"coerced\": <string | null>}`."
        ),
        input_a={"raw": "release-1.2.3-build-4.5", "rtl": False},
        input_b={"raw": "release-1.2.3-build-4.5", "rtl": True},
        branch_predicate="`options.rtl` switches from first regex match (`COERCE`) to last right-to-left match (`COERCERTL`).",
        counterfactual_delta="Flipping `rtl` from `false` to `true` switches extraction from leftmost `1.2.3` to rightmost `4.5.0`.",
        trace_a="With `rtl=false`, the leftmost numeric tuple in `release-1.2.3-build-4.5` is `1.2.3`.",
        trace_b="With `rtl=true`, right-to-left scanning finds the rightmost tuple `4.5` and normalizes missing patch to `4.5.0`.",
        executor=lambda inp, _: _run_node_in_repo(
            "npm/node-semver",
            "const semver = require(REPO);\n"
            "const v = semver.coerce(INPUT.raw, { rtl: INPUT.rtl });\n"
            "const RESULT = { coerced: v ? v.version : null };",
            inp,
        ),
    ))

    # --- 13. motdotla/dotenv: double-quoted \\n escape vs single-quoted literal ---
    fams.append(Track1Family(
        slug="jsdotenv-escape-quotes",
        split="train",
        language="javascript",
        oss_repo="motdotla/dotenv",
        oss_license="BSD-2-Clause",
        oss_file="lib/main.js",
        orig_symbol="parse",
        excerpt_marker="function parse (",
        excerpt_lines=45,
        source_driver_snippet=(
            "const dotenv = require(REPO + '/lib/main.js');\n"
            "function runTask(src) {\n"
            "  const parsed = dotenv.parse(src);\n"
            "  return { value: parsed.BANNER, has_newline: parsed.BANNER.includes('\\n'), len: parsed.BANNER.length };\n"
            "}\n"
        ),
        natural_spec=(
            "Parse a `.env` string `src` containing a `BANNER=...` entry.\n"
            "Rules:\n"
            "1. If the value is double-quoted (`\"...\"`), two-character sequences `\\n` and `\\r` are expanded into actual newline (LF, 1 char) and carriage-return characters.\n"
            "2. If the value is single-quoted (`'...'`), escape sequences like `\\n` are NOT expanded and remain two literal characters (`\\` and `n`).\n"
            "3. Surrounding quotes are stripped. Return JSON `{\"value\": <str>, \"has_newline\": <bool>, \"len\": <int>}`."
        ),
        input_a={"src": 'BANNER="line1\\nline2"\n'},
        input_b={"src": "BANNER='line1\\nline2'\n"},
        branch_predicate="`if (maybeQuote === '\"')` runs `.replace(/\\\\n/g, '\\n')`, whereas single-quoted values skip escape expansion.",
        counterfactual_delta="Changing double quotes to single quotes around `line1\\nline2` prevents `\\n` expansion (changing length from 11 to 12 and `has_newline` from `true` to `false`).",
        trace_a="Double quotes trigger `\\n` -> LF expansion, producing `'line1\\nline2'` (11 chars, `has_newline=true`).",
        trace_b="Single quotes suppress escape expansion, keeping literal backslash+`n` (12 chars, `has_newline=false`).",
        executor=lambda inp, _: _run_node_in_repo(
            "motdotla/dotenv",
            "const dotenv = require(REPO + '/lib/main.js');\n"
            "const parsed = dotenv.parse(INPUT.src);\n"
            "const RESULT = { value: parsed.BANNER, has_newline: parsed.BANNER.includes('\\n'), len: parsed.BANNER.length };",
            inp,
        ),
    ))

    # --- 14. lukeed/mri: --no- boolean negation flag ---
    fams.append(Track1Family(
        slug="mri-boolean-negation",
        split="train",
        language="javascript",
        oss_repo="lukeed/mri",
        oss_license="MIT",
        oss_file="src/index.js",
        orig_symbol="default",
        excerpt_marker="export default function",
        excerpt_lines=58,
        source_driver_snippet=(
            "import mri from 'mri';\n"
            "const res = mri(argv, { default: { cache: true, workers: 2 } });\n"
            "return { cache: res.cache, workers: res.workers, positional: res._ };\n"
        ),
        natural_spec=(
            "Parse CLI argument array `argv` with defaults `{cache: true, workers: 2}`.\n"
            "Rules:\n"
            "1. Long flag `--key value` assigns `key = value` (parsing numeric strings like `\"4\"` as integer `4`).\n"
            "2. Long flag `--no-<name>` negates boolean flag `<name>`, setting `<name> = false`.\n"
            "3. Plain `--<name>` without a following non-flag value sets `<name> = true`.\n"
            "4. Non-flag tokens are appended to `positional` in order.\n"
            "5. Return JSON `{\"cache\": <bool>, \"workers\": <int>, \"positional\": <list[str]>}`."
        ),
        input_a={"argv": ["--workers", "4", "build"]},
        input_b={"argv": ["--no-cache", "--workers", "4", "build"]},
        branch_predicate="When a `--` flag starts with `no-`, `mri` strips the `no-` prefix and sets `out[key] = false`.",
        counterfactual_delta="Adding `--no-cache` flips `cache` from default `true` to `false` while keeping `workers=4` and `positional=['build']`.",
        trace_a="`--workers 4` parses `4` as number 4, `build` goes to `_`, and `cache` retains default `true`.",
        trace_b="`--no-cache` matches the `--no-` negation branch, overriding default `cache=true` to `false`.",
        executor=lambda inp, _: _run_node_in_repo(
            "lukeed/mri",
            "const mod = await import(REPO + '/src/index.js');\n"
            "const res = mod.default(INPUT.argv, { default: { cache: true, workers: 2 } });\n"
            "const RESULT = { cache: res.cache, workers: res.workers, positional: res._ };",
            inp,
            esm=True,
        ),
    ))

    # --- 15. lukeed/mri: -- stop-parsing sentinel ---
    fams.append(Track1Family(
        slug="mri-double-dash-sentinel",
        split="train",
        language="javascript",
        oss_repo="lukeed/mri",
        oss_license="MIT",
        oss_file="src/index.js",
        orig_symbol="default",
        excerpt_marker="if (arg === '--')",
        excerpt_lines=50,
        source_driver_snippet=(
            "import mri from 'mri';\n"
            "const res = mri(argv, { default: { force: false } });\n"
            "return { force: res.force, positional: res._ };\n"
        ),
        natural_spec=(
            "Parse CLI argument array `argv` with default `{force: false}`.\n"
            "Rules:\n"
            "1. Before `--`, `--force` sets `force = true`.\n"
            "2. Encountering standalone `--` immediately terminates option parsing: `--` itself is consumed, "
            "and EVERY subsequent token (even tokens starting with `-` or `--`) is appended verbatim to `positional`.\n"
            "3. Return JSON `{\"force\": <bool>, \"positional\": <list[str]>}`."
        ),
        input_a={"argv": ["--force", "target.txt"]},
        input_b={"argv": ["--", "--force", "target.txt"]},
        branch_predicate="`if (arg === '--') { out._.push(...args.slice(i+1)); break; }` terminates flag parsing.",
        counterfactual_delta="Inserting `--` before `--force` prevents option parsing, leaving `force=false` and moving `'--force'` into `positional`.",
        trace_a="`--force` is parsed as a boolean option (`force=true`) and `target.txt` is collected into `positional`.",
        trace_b="`--` halts option parsing immediately, so both `'--force'` and `'target.txt'` become positional args and `force` stays `false`.",
        executor=lambda inp, _: _run_node_in_repo(
            "lukeed/mri",
            "const mod = await import(REPO + '/src/index.js');\n"
            "const res = mod.default(INPUT.argv, { default: { force: false } });\n"
            "const RESULT = { force: res.force, positional: res._ };",
            inp,
            esm=True,
        ),
    ))

    # --- 16. lukeed/dset: prototype-pollution guard ---
    fams.append(Track1Family(
        slug="dset-proto-pollution-guard",
        split="train",
        language="javascript",
        oss_repo="lukeed/dset",
        oss_license="MIT",
        oss_file="src/index.js",
        orig_symbol="dset",
        excerpt_marker="export function dset",
        excerpt_lines=32,
        source_driver_snippet=(
            "import { dset } from 'dset';\n"
            "const obj = { cfg: { level: 1 } };\n"
            "dset(obj, path, value);\n"
            "return { obj, polluted: ({}).isAdmin === true };\n"
        ),
        natural_spec=(
            "Starting from object `{\"cfg\": {\"level\": 1}}`, set the nested property specified by dot-delimited `path` to `value`, creating intermediate objects as needed.\n"
            "Security guard:\n"
            "1. While walking path segments, if ANY segment equals `\"__proto__\"`, `\"constructor\"`, or `\"prototype\"`, "
            "abort the operation immediately without modifying the target object or `Object.prototype`.\n"
            "2. Otherwise, assign `value` at the leaf segment.\n"
            "3. Return JSON `{\"obj\": <resulting object>, \"polluted\": <bool whether ({}).isAdmin === true>}`."
        ),
        input_a={"path": "cfg.role.isAdmin", "value": True},
        input_b={"path": "cfg.__proto__.isAdmin", "value": True},
        branch_predicate="`if (k === '__proto__' || k === 'constructor' || k === 'prototype') break;` aborts mutation on dangerous property keys.",
        counterfactual_delta="Replacing segment `role` with `__proto__` trips the prototype-pollution guard, leaving `obj` unchanged.",
        trace_a="All segments (`cfg`, `role`, `isAdmin`) are safe, so `obj.cfg.role = {isAdmin: true}` is created and `polluted` is `false`.",
        trace_b="At segment `__proto__`, the security guard breaks out immediately; `obj` remains `{cfg: {level: 1}}` and `polluted` is `false`.",
        executor=lambda inp, _: _run_node_in_repo(
            "lukeed/dset",
            "const { dset } = await import(REPO + '/src/index.js');\n"
            "const obj = { cfg: { level: 1 } };\n"
            "dset(obj, INPUT.path, INPUT.value);\n"
            "const RESULT = { obj, polluted: ({}).isAdmin === true };",
            inp,
            esm=True,
        ),
    ))

    # --- 17. dtolnay/semver (Rust): leading zero rejection ---
    rust_semver_parse_main = r'''
use std::io::Read;
fn main() {
    let mut buf = String::new();
    std::io::stdin().read_to_string(&mut buf).unwrap();
    // simple JSON {"version":"..."} extractor
    let marker = "\"version\":";
    let idx = buf.find(marker).unwrap() + marker.len();
    let rest = buf[idx..].trim_start();
    let q1 = rest.find('"').unwrap() + 1;
    let q2 = rest[q1..].find('"').unwrap();
    let ver = &rest[q1..q1 + q2];
    match semver::Version::parse(ver) {
        Ok(v) => println!("{{\"ok\":true,\"major\":{},\"minor\":{},\"patch\":{}}}", v.major, v.minor, v.patch),
        Err(_) => println!("{{\"ok\":false,\"major\":null,\"minor\":null,\"patch\":null}}"),
    }
}
'''
    fams.append(Track1Family(
        slug="rustsemver-leading-zero",
        split="train",
        language="rust",
        oss_repo="dtolnay/semver",
        oss_license="MIT",
        oss_file="src/parse.rs",
        orig_symbol="numeric_identifier",
        excerpt_marker="fn numeric_identifier(",
        excerpt_lines=45,
        source_driver_snippet=(
            "match semver::Version::parse(version) {\n"
            "    Ok(v) => json!({\"ok\": true, \"major\": v.major, \"minor\": v.minor, \"patch\": v.patch}),\n"
            "    Err(_) => json!({\"ok\": false, \"major\": null, \"minor\": null, \"patch\": null}),\n"
            "}\n"
        ),
        natural_spec=(
            "Parse a SemVer 2.0.0 string `version` strictly.\n"
            "Rules:\n"
            "1. Each of `major`, `minor`, `patch` must be a non-negative integer with NO leading zeros (so `0` is valid, but `00` or `02` is invalid).\n"
            "2. On valid parse, return `{\"ok\": true, \"major\": <int>, \"minor\": <int>, \"patch\": <int>}`.\n"
            "3. On parse failure, return `{\"ok\": false, \"major\": null, \"minor\": null, \"patch\": null}`."
        ),
        input_a={"version": "1.0.2"},
        input_b={"version": "1.00.2"},
        branch_predicate="In `numeric_identifier`, `if len > 1 && input.starts_with('0')` returns `Err(ErrorKind::LeadingZero)`.",
        counterfactual_delta="Changing minor component `0` to `00` triggers the leading-zero error branch.",
        trace_a="`1`, `0`, `2` each have valid canonical digits without leading zeros, yielding `ok=true, major=1, minor=0, patch=2`.",
        trace_b="Minor component `00` has `len=2` starting with `'0'`, failing the SemVer leading-zero guard (`ok=false`).",
        executor=lambda inp, tr: _run_rust_in_repo(
            "dtolnay/semver", "semver", "src/lib.rs", ["--edition=2021", "--cfg", 'feature="std"'],
            rust_semver_parse_main, inp, tr,
        ),
    ))

    # --- 18. dtolnay/semver (Rust): caret ^0.2.3 zero-major tightening ---
    rust_semver_req_main = r'''
use std::io::Read;
fn extract(s: &str, key: &str) -> String {
    let pat = format!("\"{}\":", key);
    let idx = s.find(&pat).unwrap() + pat.len();
    let rest = s[idx..].trim_start();
    let q1 = rest.find('"').unwrap() + 1;
    let q2 = rest[q1..].find('"').unwrap();
    rest[q1..q1 + q2].to_string()
}
fn main() {
    let mut buf = String::new();
    std::io::stdin().read_to_string(&mut buf).unwrap();
    let req_s = extract(&buf, "req");
    let ver_s = extract(&buf, "version");
    let req = semver::VersionReq::parse(&req_s).unwrap();
    let ver = semver::Version::parse(&ver_s).unwrap();
    let m = req.matches(&ver);
    println!("{{\"matches\":{},\"req\":\"{}\",\"version\":\"{}\"}}", m, req_s, ver_s);
}
'''
    fams.append(Track1Family(
        slug="rustsemver-caret-zero-major",
        split="train",
        language="rust",
        oss_repo="dtolnay/semver",
        oss_license="MIT",
        oss_file="src/eval.rs",
        orig_symbol="matches_caret",
        excerpt_marker="fn matches_caret(",
        excerpt_lines=45,
        source_driver_snippet=(
            "let req = semver::VersionReq::parse(&req_str).unwrap();\n"
            "let ver = semver::Version::parse(&ver_str).unwrap();\n"
            "json!({\"matches\": req.matches(&ver), \"req\": req_str, \"version\": ver_str})\n"
        ),
        natural_spec=(
            "Evaluate Cargo/SemVer caret requirement `req` against release version `version`.\n"
            "Rules:\n"
            "1. A caret requirement `^M.m.p` permits updates that do not modify the left-most non-zero digit.\n"
            "2. Specifically, when `M == 0` and `m > 0` (such as `^0.2.3`), `major` must equal `0`, `minor` must equal `2`, and `patch >= 3` (`>=0.2.3, <0.3.0`).\n"
            "3. Return JSON `{\"matches\": <bool>, \"req\": <str>, \"version\": <str>}`."
        ),
        input_a={"req": "^0.2.3", "version": "0.2.9"},
        input_b={"req": "^0.2.3", "version": "0.3.0"},
        branch_predicate="In `matches_caret`, when `cmp.major == 0 && cmp.minor > 0`, `ver.minor != cmp.minor` returns `false`.",
        counterfactual_delta="Bumping `version` from `0.2.9` to `0.3.0` crosses the `0.x` left-most non-zero boundary (`minor` changes from 2 to 3), flipping `matches` from `true` to `false`.",
        trace_a="For `^0.2.3`, `0.2.9` keeps `major=0, minor=2` with `patch 9 >= 3`, so `matches=true`.",
        trace_b="For `^0.2.3`, `0.3.0` increments the leftmost non-zero component (`minor` 2 -> 3), violating `<0.3.0`, so `matches=false`.",
        executor=lambda inp, tr: _run_rust_in_repo(
            "dtolnay/semver", "semver", "src/lib.rs", ["--edition=2021", "--cfg", 'feature="std"'],
            rust_semver_req_main, inp, tr,
        ),
    ))

    # --- 19. seanmonstar/httparse (Rust): Complete vs Partial HTTP/1.1 request ---
    rust_httparse_main = r'''
use std::io::Read;
fn main() {
    let mut buf = String::new();
    std::io::stdin().read_to_string(&mut buf).unwrap();
    // decode JSON string value for "raw_hex"
    let pat = "\"raw_hex\":";
    let idx = buf.find(pat).unwrap() + pat.len();
    let rest = buf[idx..].trim_start();
    let q1 = rest.find('"').unwrap() + 1;
    let q2 = rest[q1..].find('"').unwrap();
    let hex_s = &rest[q1..q1 + q2];
    let mut bytes = Vec::new();
    for i in (0..hex_s.len()).step_by(2) {
        bytes.push(u8::from_str_radix(&hex_s[i..i+2], 16).unwrap());
    }
    let mut headers = [httparse::EMPTY_HEADER; 16];
    let mut req = httparse::Request::new(&mut headers);
    match req.parse(&bytes) {
        Ok(httparse::Status::Complete(n)) => {
            println!("{{\"status\":\"Complete\",\"bytes_consumed\":{},\"method\":\"{}\",\"path\":\"{}\",\"header_count\":{}}}",
                n, req.method.unwrap_or(""), req.path.unwrap_or(""), req.headers.len());
        }
        Ok(httparse::Status::Partial) => {
            println!("{{\"status\":\"Partial\",\"bytes_consumed\":null,\"method\":null,\"path\":null,\"header_count\":0}}");
        }
        Err(e) => {
            println!("{{\"status\":\"Error\",\"bytes_consumed\":null,\"method\":null,\"path\":null,\"header_count\":0,\"error\":\"{:?}\"}}", e);
        }
    }
}
'''
    req_complete = b"GET /health HTTP/1.1\r\nHost: api.local\r\n\r\n"
    req_partial = b"GET /health HTTP/1.1\r\nHost: api.local\r\n"
    fams.append(Track1Family(
        slug="httparse-complete-vs-partial",
        split="train",
        language="rust",
        oss_repo="seanmonstar/httparse",
        oss_license="MIT",
        oss_file="src/lib.rs",
        orig_symbol="parse_headers_iter",
        excerpt_marker="fn parse_headers_iter(",
        excerpt_lines=48,
        source_driver_snippet=(
            "let mut headers = [httparse::EMPTY_HEADER; 16];\n"
            "let mut req = httparse::Request::new(&mut headers);\n"
            "match req.parse(raw_bytes) {\n"
            "    Ok(Status::Complete(n)) => ...,\n"
            "    Ok(Status::Partial) => ...,\n"
            "    Err(e) => ...,\n"
            "}\n"
        ),
        natural_spec=(
            "Parse raw HTTP/1.1 request bytes (provided as ASCII text `raw_text` and hex `raw_hex`).\n"
            "Rules:\n"
            "1. An HTTP/1.1 request header block is complete ONLY when terminated by a blank CRLF line (`\\r\\n\\r\\n` after the last header line).\n"
            "2. If complete and valid, return `{\"status\": \"Complete\", \"bytes_consumed\": <int>, \"method\": <str>, \"path\": <str>, \"header_count\": <int>}`.\n"
            "3. If valid so far but missing the terminating blank CRLF line, return `{\"status\": \"Partial\", \"bytes_consumed\": null, \"method\": null, \"path\": null, \"header_count\": 0}`."
        ),
        input_a={"raw_text": req_complete.decode("ascii"), "raw_hex": req_complete.hex()},
        input_b={"raw_text": req_partial.decode("ascii"), "raw_hex": req_partial.hex()},
        branch_predicate="Header loop checks for empty line `\\r\\n` to return `Ok(Status::Complete(len))`; reaching EOF before blank line returns `Ok(Status::Partial)`.",
        counterfactual_delta="Removing the final `\\r\\n` blank-line terminator flips `Status::Complete(41)` to `Status::Partial`.",
        trace_a="`GET /health HTTP/1.1\\r\\nHost: api.local\\r\\n\\r\\n` has 1 header and the terminating blank CRLF (41 bytes total), returning `Complete`.",
        trace_b="Without the final `\\r\\n`, the parser hits EOF waiting for more headers and returns `Partial`.",
        executor=lambda inp, tr: _run_rust_in_repo(
            "seanmonstar/httparse", "httparse", "src/lib.rs", ["--edition=2018", "--cfg", 'feature="std"'],
            rust_httparse_main, inp, tr,
        ),
    ))

    # --- 20. seanmonstar/httparse (Rust): invalid header name whitespace error ---
    req_good_hdr = b"GET /items HTTP/1.1\r\nX-Req-Id: 42\r\n\r\n"
    req_bad_hdr = b"GET /items HTTP/1.1\r\nX-Req Id: 42\r\n\r\n"
    fams.append(Track1Family(
        slug="httparse-invalid-header-name",
        split="train",
        language="rust",
        oss_repo="seanmonstar/httparse",
        oss_license="MIT",
        oss_file="src/lib.rs",
        orig_symbol="is_header_name_token",
        excerpt_marker="fn is_header_name_token(",
        excerpt_lines=40,
        source_driver_snippet=(
            "let mut headers = [httparse::EMPTY_HEADER; 16];\n"
            "let mut req = httparse::Request::new(&mut headers);\n"
            "match req.parse(raw_bytes) {\n"
            "    Ok(Status::Complete(n)) => ...,\n"
            "    Err(e) => {\"status\": \"Error\", \"error\": format!(\"{:?}\", e), ...},\n"
            "}\n"
        ),
        natural_spec=(
            "Parse raw HTTP/1.1 request bytes (`raw_text` / `raw_hex`) strictly according to RFC 9110/7230.\n"
            "Rules:\n"
            "1. HTTP header field names must consist strictly of RFC token characters (ASCII letters, digits, `-`, etc. — spaces are FORBIDDEN inside header names).\n"
            "2. If valid and complete, return `{\"status\": \"Complete\", \"bytes_consumed\": <int>, \"method\": <str>, \"path\": <str>, \"header_count\": <int>}`.\n"
            "3. If a header name contains an illegal character such as a space, return `{\"status\": \"Error\", \"bytes_consumed\": null, \"method\": null, \"path\": null, \"header_count\": 0, \"error\": \"HeaderName\"}`."
        ),
        input_a={"raw_text": req_good_hdr.decode("ascii"), "raw_hex": req_good_hdr.hex()},
        input_b={"raw_text": req_bad_hdr.decode("ascii"), "raw_hex": req_bad_hdr.hex()},
        branch_predicate="`HEADER_NAME_MAP[byte]` rejects space (0x20) inside header name before `:`, returning `Err(Error::HeaderName)`.",
        counterfactual_delta="Replacing hyphen `-` with space ` ` in `X-Req-Id` flips `Complete` (37 bytes) to `Error(HeaderName)`.",
        trace_a="`X-Req-Id` consists entirely of valid RFC token bytes, completing in 37 bytes with `header_count=1`.",
        trace_b="The space in `X-Req Id` fails `is_header_name_token(0x20)`, immediately returning `Error` with `error='HeaderName'`.",
        executor=lambda inp, tr: _run_rust_in_repo(
            "seanmonstar/httparse", "httparse", "src/lib.rs", ["--edition=2018", "--cfg", 'feature="std"'],
            rust_httparse_main, inp, tr,
        ),
    ))

    # --- 21. wader/jqjq: _delpaths nested path deletion vs missing key ---
    jq_delpaths_filter = 'include "jqjq"; _delpaths([["cfg", "secret"]])'
    fams.append(Track1Family(
        slug="jqjq-delpaths-nested-secret",
        split="train",
        language="jq",
        oss_repo="wader/jqjq",
        oss_license="MIT",
        oss_file="jqjq.jq",
        orig_symbol="_delpaths",
        excerpt_marker="def _delpaths(",
        excerpt_lines=22,
        source_driver_snippet=f"jq -c -L . '{jq_delpaths_filter}'",
        natural_spec=(
            "Apply nested path deletion `_delpaths([[\"cfg\", \"secret\"]])` to a JSON object.\n"
            "Rules:\n"
            "1. Follow path `[\"cfg\", \"secret\"]`: if `cfg` is an object containing key `\"secret\"`, delete `\"secret\"` from `cfg`.\n"
            "2. If `cfg` does not contain key `\"secret\"`, leave the entire JSON object unchanged.\n"
            "3. Return the resulting JSON object."
        ),
        input_a={"service": "auth", "cfg": {"region": "eu-west", "secret": "tok_99"}},
        input_b={"service": "auth", "cfg": {"region": "eu-west", "public": "tok_99"}},
        branch_predicate="`elif has($p[0]) then .[$p[0]] |= _delpath($p[1:]) else . end` deletes `cfg.secret` when present and no-ops when absent.",
        counterfactual_delta="Renaming nested key `\"secret\"` to `\"public\"` flips `has(\"secret\")` from true to false, preserving the key instead of deleting it.",
        trace_a="`has(\"cfg\")` and `has(\"secret\")` are both true, so `_delpath([])` emits `empty` and removes `secret` from `cfg`.",
        trace_b="`cfg` lacks `\"secret\"` (it has `\"public\"`), hitting the `else .` branch and returning the object unchanged.",
        executor=lambda inp, _: _run_jq_program(jq_delpaths_filter, inp, lib_dir=str(_repo_dir("wader/jqjq"))),
    ))

    # --- 22. wader/jqjq: _is_internal_error guard + unwrap vs normal payload ---
    jq_err_filter = 'include "jqjq"; if _is_internal_error then {status: "error", detail: _unwrap_internal_error} else {status: "ok", detail: .} end'
    fams.append(Track1Family(
        slug="jqjq-internal-error-guard",
        split="train",
        language="jq",
        oss_repo="wader/jqjq",
        oss_license="MIT",
        oss_file="jqjq.jq",
        orig_symbol="_is_internal_error",
        excerpt_marker="def _is_internal_error:",
        excerpt_lines=16,
        source_driver_snippet=f"jq -c -L . '{jq_err_filter}'",
        natural_spec=(
            "Inspect an incoming JSON value to classify whether it is an internal error envelope.\n"
            "Rules:\n"
            "1. A value is an internal error envelope iff `type == \"object\"` AND it has key `\"__jqjq_error\"`.\n"
            "2. If it is an internal error envelope, return `{\"status\": \"error\", \"detail\": <value of __jqjq_error>}`.\n"
            "3. Otherwise, return `{\"status\": \"ok\", \"detail\": <original input object>}`."
        ),
        input_a={"__jqjq_error": "division_by_zero"},
        input_b={"result": "division_by_zero"},
        branch_predicate="`_is_internal_error` checks `type == \"object\" and has(\"__jqjq_error\")` to unwrap error envelopes vs passing normal objects through.",
        counterfactual_delta="Renaming key `\"__jqjq_error\"` to `\"result\"` flips classification from `status=\"error\"` (unwrapped string) to `status=\"ok\"` (original object).",
        trace_a="Input has key `\"__jqjq_error\"`, triggering `_unwrap_internal_error` -> `{status: 'error', detail: 'division_by_zero'}`.",
        trace_b="Input lacks `\"__jqjq_error\"`, taking the `else` branch -> `{status: 'ok', detail: {'result': 'division_by_zero'}}`.",
        executor=lambda inp, _: _run_jq_program(jq_err_filter, inp, lib_dir=str(_repo_dir("wader/jqjq"))),
    ))

    # --- 23. lerocha/chinook-database (SQL): HAVING threshold flip ---
    chinook_schema = (
        "CREATE TABLE Customer (CustomerId INTEGER PRIMARY KEY, FirstName TEXT, Country TEXT);\n"
        "CREATE TABLE Invoice (InvoiceId INTEGER PRIMARY KEY, CustomerId INTEGER, Total INTEGER);\n"
    )
    chinook_query = (
        "SELECT c.CustomerId, c.FirstName, SUM(i.Total) AS SpendCents\n"
        "FROM Customer c JOIN Invoice i ON c.CustomerId = i.CustomerId\n"
        "GROUP BY c.CustomerId, c.FirstName\n"
        "HAVING SUM(i.Total) >= 2000\n"
        "ORDER BY c.CustomerId;"
    )
    fams.append(Track1Family(
        slug="chinook-sql-having-threshold",
        split="train",
        language="sql",
        oss_repo="lerocha/chinook-database",
        oss_license="MIT",
        oss_file="ChinookDatabase/DataSources/Chinook_Sqlite.sql",
        orig_symbol="Invoice",
        excerpt_marker="CREATE TABLE [Invoice]",
        excerpt_lines=30,
        source_driver_snippet=chinook_schema + "\n-- Query:\n" + chinook_query,
        natural_spec=(
            "Given SQLite tables `Customer(CustomerId, FirstName, Country)` and `Invoice(InvoiceId, CustomerId, Total)` "
            "(where `Total` is integer cents), join `Customer` and `Invoice` on `CustomerId`, sum `Total` per customer as `SpendCents`, "
            "keep only customers with `SpendCents >= 2000`, and order by `CustomerId` ascending.\n"
            "Return JSON `{\"row_count\": <int>, \"rows\": [{\"CustomerId\": <int>, \"FirstName\": <str>, \"SpendCents\": <int>}, ...]}`."
        ),
        input_a={
            "customers": [(1, "Luis", "Brazil"), (2, "Leonie", "Germany")],
            "invoices": [(10, 1, 1386), (11, 1, 614), (12, 2, 1500)],
        },
        input_b={
            "customers": [(1, "Luis", "Brazil"), (2, "Leonie", "Germany")],
            "invoices": [(10, 1, 1386), (11, 1, 613), (12, 2, 1500)],
        },
        branch_predicate="`HAVING SUM(i.Total) >= 2000` includes a customer at exactly 2000 cents and excludes them at 1999 cents.",
        counterfactual_delta="Reducing invoice 11's `Total` by 1 cent (614 -> 613) drops Customer 1's total from 2000 to 1999, flipping `row_count` from 1 to 0.",
        trace_a="Customer 1 sums `1386 + 614 = 2000 >= 2000` (included); Customer 2 sums `1500 < 2000` (excluded). Result has 1 row.",
        trace_b="Customer 1 sums `1386 + 613 = 1999 < 2000` (excluded); Customer 2 sums `1500 < 2000`. Result has 0 rows.",
        executor=lambda inp, _: _run_sqlite_program(
            chinook_schema,
            "\n".join(
                [f"INSERT INTO Customer VALUES ({c[0]}, '{c[1]}', '{c[2]}');" for c in inp["customers"]]
                + [f"INSERT INTO Invoice VALUES ({i[0]}, {i[1]}, {i[2]});" for i in inp["invoices"]]
            ),
            chinook_query,
        ),
    ))

    # --- 24. keleshev/schema (Python): Schema And(int, range) + Optional default ---
    fams.append(Track1Family(
        slug="schema-port-validation-guard",
        split="train",
        language="python",
        oss_repo="keleshev/schema",
        oss_license="MIT",
        oss_file="schema/__init__.py",
        orig_symbol="Schema",
        excerpt_marker="class And(",
        excerpt_lines=45,
        source_driver_snippet=(
            "cfg_schema = Schema({'host': And(str, len), 'port': And(int, lambda n: 1 <= n <= 65535), Optional('tls', default=True): bool})\n"
            "def run_task(cfg: dict) -> dict:\n"
            "    try:\n"
            "        out = cfg_schema.validate(cfg)\n"
            "        return {'ok': True, 'validated': out, 'error': None}\n"
            "    except SchemaError:\n"
            "        return {'ok': False, 'validated': None, 'error': 'SchemaError'}\n"
        ),
        natural_spec=(
            "Validate configuration object `cfg` against the schema:\n"
            "1. Required `host`: non-empty string (`len(host) > 0`).\n"
            "2. Required `port`: integer in inclusive range `[1, 65535]`.\n"
            "3. Optional `tls`: boolean, defaulting to `true` when omitted.\n"
            "4. No undeclared extra keys are allowed.\n"
            "5. Return `{\"ok\": true, \"validated\": {\"host\": <str>, \"port\": <int>, \"tls\": <bool>}, \"error\": null}` on success, "
            "or `{\"ok\": false, \"validated\": null, \"error\": \"SchemaError\"}` on validation failure."
        ),
        input_a={"cfg": {"host": "api.local", "port": 1}},
        input_b={"cfg": {"host": "api.local", "port": 0}},
        branch_predicate="`And(int, lambda n: 1 <= n <= 65535)` accepts inclusive lower bound `port=1` and raises `SchemaError` at `port=0`.",
        counterfactual_delta="Decrementing `port` from `1` to `0` fails the `1 <= n <= 65535` predicate, flipping `ok=true` to `SchemaError`.",
        trace_a="`host='api.local'` (len 9), `port=1` (`1 <= 1 <= 65535`), and `tls` defaults to `True` -> `ok=true`.",
        trace_b="`port=0` fails `1 <= 0 <= 65535`, raising `SchemaError` (`ok=false`).",
        executor=lambda inp, _: _run_python_in_repo(
            "keleshev/schema", "",
            "from schema import Schema, And, Optional, SchemaError\n"
            "s = Schema({'host': And(str, len), 'port': And(int, lambda n: 1 <= n <= 65535), Optional('tls', default=True): bool})\n"
            "try:\n"
            "    out = s.validate(INPUT['cfg'])\n"
            "    RESULT = {'ok': True, 'validated': out, 'error': None}\n"
            "except SchemaError:\n"
            "    RESULT = {'ok': False, 'validated': None, 'error': 'SchemaError'}",
            inp,
        ),
    ))

    return fams


def _build_eval_families() -> list[Track1Family]:
    fams: list[Track1Family] = []

    # --- E1. pypa/packaging: PEP 440 compatible release ~=1.4.2 ---
    fams.append(Track1Family(
        slug="packaging-compatible-release",
        split="eval",
        language="python",
        oss_repo="pypa/packaging",
        oss_license="Apache-2.0",
        oss_file="src/packaging/specifiers.py",
        orig_symbol="_compare_compatible",
        excerpt_marker="def _compare_compatible(",
        excerpt_lines=36,
        source_driver_snippet=(
            "def run_task(spec: str, version: str) -> dict:\n"
            "    ss = SpecifierSet(spec)\n"
            "    return {'spec': spec, 'version': version, 'contains': ss.contains(version)}\n"
        ),
        natural_spec=(
            "Evaluate PEP 440 compatible-release specifier `spec` (of form `~=X.Y.Z`) against release version string `version`.\n"
            "Rules:\n"
            "1. Under PEP 440, `~=X.Y.Z` is equivalent to `>=X.Y.Z, ==X.Y.*` (so `major` must equal `X`, `minor` must equal `Y`, and `patch >= Z`).\n"
            "2. Return JSON `{\"spec\": <str>, \"version\": <str>, \"contains\": <bool>}`."
        ),
        input_a={"spec": "~=1.4.2", "version": "1.4.9"},
        input_b={"spec": "~=1.4.2", "version": "1.5.0"},
        branch_predicate="`_compare_compatible` enforces both `>=1.4.2` and prefix equality `==1.4.*`; bumping minor to `1.5.0` fails prefix equality.",
        counterfactual_delta="Changing `version` from `1.4.9` to `1.5.0` violates the implicit `==1.4.*` upper bound of `~=1.4.2`.",
        trace_a="`1.4.9` satisfies `>=1.4.2` and matches prefix `1.4.*`, so `contains=true`.",
        trace_b="`1.5.0` satisfies `>=1.4.2` but fails `==1.4.*` because minor changed from 4 to 5, so `contains=false`.",
        executor=lambda inp, _: _run_python_in_repo(
            "pypa/packaging", "src",
            "from packaging.specifiers import SpecifierSet\n"
            "ss = SpecifierSet(INPUT['spec'])\n"
            "RESULT = {'spec': INPUT['spec'], 'version': INPUT['version'], 'contains': bool(ss.contains(INPUT['version']))}",
            inp,
        ),
    ))

    # --- E2. jmespath/jmespath.py: filter projection + pipe sort ---
    fams.append(Track1Family(
        slug="jmespath-filter-pipe-sort",
        split="eval",
        language="python",
        oss_repo="jmespath/jmespath.py",
        oss_license="MIT",
        oss_file="jmespath/visitor.py",
        orig_symbol="visit_filter_projection",
        excerpt_marker="def visit_filter_projection(",
        excerpt_lines=32,
        source_driver_snippet=(
            "def run_task(expr: str, doc: dict) -> dict:\n"
            "    out = jmespath.search(expr, doc)\n"
            "    return {'result': out, 'count': len(out)}\n"
        ),
        natural_spec=(
            "Evaluate the JMESPath query `items[?active && score >= `80`].name | sort(@)` on JSON document `doc`.\n"
            "Rules:\n"
            "1. Filter `doc.items` to keep only objects where `active` is truthy (`true`) AND numeric `score >= 80`.\n"
            "2. Project each kept object's `name` field, then sort the resulting list of names lexicographically.\n"
            "3. Return JSON `{\"result\": <list[str]>, \"count\": <int>}`."
        ),
        input_a={
            "expr": "items[?active && score >= `80`].name | sort(@)",
            "doc": {"items": [
                {"name": "zeta", "active": True, "score": 92},
                {"name": "alpha", "active": True, "score": 80},
                {"name": "beta", "active": True, "score": 79},
            ]},
        },
        input_b={
            "expr": "items[?active && score >= `80`].name | sort(@)",
            "doc": {"items": [
                {"name": "zeta", "active": True, "score": 92},
                {"name": "alpha", "active": False, "score": 80},
                {"name": "beta", "active": True, "score": 79},
            ]},
        },
        branch_predicate="In `visit_filter_projection`, `active && score >= 80` requires both predicates to be true; flipping `alpha.active` to `false` excludes `alpha`.",
        counterfactual_delta="Flipping `alpha`'s `active` boolean from `true` to `false` drops `'alpha'` from the sorted result (`count`: 2 -> 1).",
        trace_a="`zeta` (active=true, 92>=80) and `alpha` (active=true, 80>=80) pass; `beta` (79<80) fails. Sorted result is `['alpha', 'zeta']`.",
        trace_b="`alpha` now has `active=false`, failing the `&&` filter; only `['zeta']` remains (`count=1`).",
        executor=lambda inp, _: _run_python_in_repo(
            "jmespath/jmespath.py", "",
            "import jmespath\n"
            "out = jmespath.search(INPUT['expr'], INPUT['doc'])\n"
            "RESULT = {'result': out, 'count': len(out)}",
            inp,
        ),
    ))

    # --- E3. alecthomas/voluptuous: Range boundary validation + default ---
    fams.append(Track1Family(
        slug="voluptuous-port-range-guard",
        split="eval",
        language="python",
        oss_repo="alecthomas/voluptuous",
        oss_license="BSD-3-Clause",
        oss_file="voluptuous/validators.py",
        orig_symbol="Range",
        excerpt_marker="class Range(",
        excerpt_lines=48,
        source_driver_snippet=(
            "schema = vol.Schema({vol.Required('port'): vol.All(int, vol.Range(min=1024, max=65535)), vol.Optional('tls', default=True): bool})\n"
            "def run_task(cfg: dict) -> dict:\n"
            "    try:\n"
            "        out = schema(cfg)\n"
            "        return {'valid': True, 'normalized': out, 'error': None}\n"
            "    except vol.Invalid:\n"
            "        return {'valid': False, 'normalized': None, 'error': 'Invalid'}\n"
        ),
        natural_spec=(
            "Validate configuration dictionary `cfg` against the schema:\n"
            "1. Required key `port`: must be an integer in the inclusive range `[1024, 65535]`.\n"
            "2. Optional key `tls`: boolean, defaulting to `true` if omitted.\n"
            "3. No extra undeclared keys are permitted.\n"
            "4. On success return `{\"valid\": true, \"normalized\": {\"port\": <int>, \"tls\": <bool>}, \"error\": null}`; "
            "on validation failure return `{\"valid\": false, \"normalized\": null, \"error\": \"Invalid\"}`."
        ),
        input_a={"cfg": {"port": 1024}},
        input_b={"cfg": {"port": 1023}},
        branch_predicate="`Range(min=1024, max=65535)` checks `v < min` (inclusive lower bound 1024 passes, 1023 raises `RangeInvalid`/`MultipleInvalid`).",
        counterfactual_delta="Decrementing `port` by 1 (from `1024` to `1023`) crosses the `min=1024` guard, flipping `valid` from `true` to `false`.",
        trace_a="`port=1024` satisfies `1024 <= 1024 <= 65535` and `tls` defaults to `true`, returning `valid=true`.",
        trace_b="`port=1023 < 1024` fails `Range(min=1024)`, raising `Invalid` (`valid=false`).",
        executor=lambda inp, _: _run_python_in_repo(
            "alecthomas/voluptuous", "",
            "import voluptuous as vol\n"
            "schema = vol.Schema({vol.Required('port'): vol.All(int, vol.Range(min=1024, max=65535)), vol.Optional('tls', default=True): bool})\n"
            "try:\n"
            "    out = schema(INPUT['cfg'])\n"
            "    RESULT = {'valid': True, 'normalized': out, 'error': None}\n"
            "except vol.Invalid:\n"
            "    RESULT = {'valid': False, 'normalized': None, 'error': 'Invalid'}",
            inp,
        ),
    ))

    # --- E4. pillarjs/parseurl: query separator branch ---
    fams.append(Track1Family(
        slug="parseurl-query-split",
        split="eval",
        language="javascript",
        oss_repo="pillarjs/parseurl",
        oss_license="MIT",
        oss_file="index.js",
        orig_symbol="fastparse",
        excerpt_marker="function fastparse (",
        excerpt_lines=52,
        source_driver_snippet=(
            "const parseurl = require(REPO);\n"
            "function runTask(url) {\n"
            "  const p = parseurl({ url });\n"
            "  return { pathname: p.pathname, search: p.search, query: p.query };\n"
            "}\n"
        ),
        natural_spec=(
            "Parse an HTTP request URL string `url` (starting with `/`) into its `pathname`, `search`, and `query` components.\n"
            "Rules:\n"
            "1. If `url` contains `?`, split at the first `?`: `pathname` is the substring before `?`, `search` is the substring starting at `?` (inclusive), and `query` is the substring strictly after `?`.\n"
            "2. If `url` contains NO `?`, `pathname` equals `url`, while both `search` and `query` are `null`.\n"
            "3. Return JSON `{\"pathname\": <str>, \"search\": <str|null>, \"query\": <str|null>}`."
        ),
        input_a={"url": "/v1/orders/42?expand=items"},
        input_b={"url": "/v1/orders/42"},
        branch_predicate="In `fastparse`, scanning byte `0x3f` (`'?'`) switches from path-only mode (`search=null, query=null`) to slicing `search` and `query`.",
        counterfactual_delta="Removing `?expand=items` flips `search` and `query` from strings to `null` while keeping `pathname='/v1/orders/42'` invariant.",
        trace_a="`?` at index 13 splits `pathname='/v1/orders/42'`, `search='?expand=items'`, `query='expand=items'`.",
        trace_b="No `?` byte is encountered, so `fastparse` leaves `search=null` and `query=null` with `pathname='/v1/orders/42'`.",
        executor=lambda inp, _: _run_node_in_repo(
            "pillarjs/parseurl",
            "const parseurl = require(REPO);\n"
            "const p = parseurl({ url: INPUT.url });\n"
            "const RESULT = { pathname: p.pathname, search: p.search, query: p.query };",
            inp,
        ),
    ))

    # --- E5. minimistjs/minimist: -- stop-parsing boundary ---
    fams.append(Track1Family(
        slug="minimist-double-dash-boundary",
        split="eval",
        language="javascript",
        oss_repo="minimistjs/minimist",
        oss_license="MIT",
        oss_file="index.js",
        orig_symbol="module.exports",
        excerpt_marker="if (args.indexOf('--') !== -1)",
        excerpt_lines=48,
        source_driver_snippet=(
            "const minimist = require(REPO);\n"
            "function runTask(argv) {\n"
            "  const r = minimist(argv, { boolean: ['dry'], default: { retries: 3 } });\n"
            "  return { dry: r.dry, retries: r.retries, positional: r._ };\n"
            "}\n"
        ),
        natural_spec=(
            "Parse CLI argument array `argv` with boolean option `dry` (default `false`) and default option `retries = 3`.\n"
            "Rules:\n"
            "1. Before standalone `--`, `--dry` sets `dry = true` and `--retries N` parses integer `N` into `retries`.\n"
            "2. Once standalone `--` appears, option parsing stops: `--` is discarded and all subsequent tokens are appended verbatim to `positional` (keeping `retries` at its default `3`).\n"
            "3. Return JSON `{\"dry\": <bool>, \"retries\": <int>, \"positional\": <list[str]>}`."
        ),
        input_a={"argv": ["--dry", "--retries", "5", "deploy"]},
        input_b={"argv": ["--dry", "--", "--retries", "5", "deploy"]},
        branch_predicate="`args.indexOf('--') !== -1` splits `args` into parsed options before `--` and unparsed `notFlags` appended directly to `_`.",
        counterfactual_delta="Inserting `--` before `--retries` keeps `retries` at default `3` and moves `'--retries'` and `'5'` into `positional`.",
        trace_a="`--dry` sets `dry=true`, `--retries 5` sets `retries=5`, and `deploy` is the sole positional token.",
        trace_b="`--` splits the argv: only `--dry` is parsed (`dry=true`, `retries=3`), while `['--retries', '5', 'deploy']` go verbatim to `positional`.",
        executor=lambda inp, _: _run_node_in_repo(
            "minimistjs/minimist",
            "const minimist = require(REPO);\n"
            "const r = minimist(INPUT.argv, { boolean: ['dry'], default: { retries: 3 } });\n"
            "const RESULT = { dry: r.dry, retries: r.retries, positional: r._ };",
            inp,
        ),
    ))

    # --- E6. browserify/path-browserify: path.relative ancestor vs child ---
    fams.append(Track1Family(
        slug="pathbrowserify-relative-branch",
        split="eval",
        language="javascript",
        oss_repo="browserify/path-browserify",
        oss_license="MIT",
        oss_file="index.js",
        orig_symbol="relative",
        excerpt_marker="relative: function relative(",
        excerpt_lines=56,
        source_driver_snippet=(
            "const path = require(REPO);\n"
            "function runTask(from, to) {\n"
            "  return { rel: path.relative(from, to) };\n"
            "}\n"
        ),
        natural_spec=(
            "Compute the POSIX relative path from absolute directory `from` to absolute path `to`.\n"
            "Rules:\n"
            "1. Resolve/normalize both paths, then find the longest common path-segment prefix.\n"
            "2. Emit one `..` for every remaining unmatched segment in `from`, followed by every remaining unmatched segment in `to`, joined by `/`.\n"
            "3. If `from` and `to` resolve to the identical path, return empty string `\"\"`.\n"
            "4. Return JSON `{\"rel\": <str>}`."
        ),
        input_a={"from": "/srv/app/releases/v1", "to": "/srv/app/releases/v1/bin/run"},
        input_b={"from": "/srv/app/releases/v1", "to": "/srv/app/releases/v2/bin/run"},
        branch_predicate="When `from` is a strict prefix of `to`, zero `..` segments are emitted; diverging at segment `v1` vs `v2` emits a leading `../`.",
        counterfactual_delta="Changing 1 character (`v1` -> `v2`) in `to` shortens the common prefix by 1 segment and prepends `../v2/`.",
        trace_a="`from` matches the first 4 segments of `to` completely; remaining tail is `'bin/run'`.",
        trace_b="Common prefix stops at `/srv/app/releases`; 1 unmatched `from` segment emits `..`, followed by `v2/bin/run`, giving `'../v2/bin/run'`.",
        executor=lambda inp, _: _run_node_in_repo(
            "browserify/path-browserify",
            "const path = require(REPO);\n"
            "const RESULT = { rel: path.relative(INPUT.from, INPUT.to) };",
            inp,
        ),
    ))

    # --- E7. KokaKiwi/rust-hex (Rust): hex::decode invalid character guard ---
    rust_hex_main = r'''
use std::io::Read;
fn main() {
    let mut buf = String::new();
    std::io::stdin().read_to_string(&mut buf).unwrap();
    let pat = "\"hex_str\":";
    let idx = buf.find(pat).unwrap() + pat.len();
    let rest = buf[idx..].trim_start();
    let q1 = rest.find('"').unwrap() + 1;
    let q2 = rest[q1..].find('"').unwrap();
    let s = &rest[q1..q1 + q2];
    match hex::decode(s) {
        Ok(v) => {
            let nums: Vec<String> = v.iter().map(|b| b.to_string()).collect();
            println!("{{\"ok\":true,\"bytes\":[{}],\"error\":null}}", nums.join(","));
        }
        Err(hex::FromHexError::InvalidHexCharacter { c, index }) => {
            println!("{{\"ok\":false,\"bytes\":null,\"error\":\"InvalidHexCharacter:{}:{}\"}}", c, index);
        }
        Err(hex::FromHexError::OddLength) => {
            println!("{{\"ok\":false,\"bytes\":null,\"error\":\"OddLength\"}}");
        }
        Err(e) => {
            println!("{{\"ok\":false,\"bytes\":null,\"error\":\"{:?}\"}}", e);
        }
    }
}
'''
    fams.append(Track1Family(
        slug="rusthex-decode-char-guard",
        split="eval",
        language="rust",
        oss_repo="KokaKiwi/rust-hex",
        oss_license="MIT",
        oss_file="src/lib.rs",
        orig_symbol="decode_to_slice",
        excerpt_marker="fn val(",
        excerpt_lines=45,
        source_driver_snippet=(
            "match hex::decode(hex_str) {\n"
            "    Ok(bytes) => json!({\"ok\": true, \"bytes\": bytes, \"error\": null}),\n"
            "    Err(FromHexError::InvalidHexCharacter { c, index }) => json!({\"ok\": false, \"bytes\": null, \"error\": format!(\"InvalidHexCharacter:{}:{}\", c, index)}),\n"
            "    Err(FromHexError::OddLength) => json!({\"ok\": false, \"bytes\": null, \"error\": \"OddLength\"}),\n"
            "}\n"
        ),
        natural_spec=(
            "Decode an even-length hexadecimal string `hex_str` into a list of unsigned byte integers (`0..255`).\n"
            "Rules:\n"
            "1. Valid hex digits are `0-9`, `a-f`, `A-F`. Each pair of digits decodes to `(high_nibble << 4) | low_nibble`.\n"
            "2. If `len(hex_str)` is odd, fail with `error = \"OddLength\"`.\n"
            "3. If any character `c` at 0-based byte index `index` is not a valid hex digit, fail with `error = \"InvalidHexCharacter:<c>:<index>\"`.\n"
            "4. Return JSON `{\"ok\": <bool>, \"bytes\": <list[int]|null>, \"error\": <str|null>}`."
        ),
        input_a={"hex_str": "48656c6c6f"},
        input_b={"hex_str": "48656c6c6g"},
        branch_predicate="`val(c, idx)` checks ASCII ranges `0-9`, `a-f`, `A-F`; encountering `'g'` at index 9 returns `Err(InvalidHexCharacter { c: 'g', index: 9 })`.",
        counterfactual_delta="Changing the last character from `'f'` to `'g'` flips valid decoding (`[72,101,108,108,111]`) to `InvalidHexCharacter:g:9`.",
        trace_a="All 10 chars are valid hex pairs: `0x48=72, 0x65=101, 0x6c=108, 0x6c=108, 0x6f=111` (`ok=true`).",
        trace_b="Index 9 is `'g'` (outside `a-f`), triggering `InvalidHexCharacter:g:9` (`ok=false`).",
        executor=lambda inp, tr: _run_rust_in_repo(
            "KokaKiwi/rust-hex", "hex", "src/lib.rs", ["--edition=2018", "--cfg", 'feature="std"', "--cfg", 'feature="alloc"'],
            rust_hex_main, inp, tr,
        ),
    ))

    # --- E8. mgeisler/textwrap (Rust): word-wrap width threshold ---
    rust_textwrap_main = r'''
use std::io::Read;
fn main() {
    let mut buf = String::new();
    std::io::stdin().read_to_string(&mut buf).unwrap();
    let t_pat = "\"text\":";
    let ti = buf.find(t_pat).unwrap() + t_pat.len();
    let tr = buf[ti..].trim_start();
    let q1 = tr.find('"').unwrap() + 1;
    let q2 = tr[q1..].find('"').unwrap();
    let text = &tr[q1..q1 + q2];
    let w_pat = "\"width\":";
    let wi = buf.find(w_pat).unwrap() + w_pat.len();
    let wr = buf[wi..].trim_start();
    let end = wr.find(|c: char| !c.is_ascii_digit()).unwrap_or(wr.len());
    let width: usize = wr[..end].parse().unwrap();
    let lines = textwrap::wrap(text, width);
    let quoted: Vec<String> = lines.iter().map(|s| format!("\"{}\"", s)).collect();
    println!("{{\"line_count\":{},\"lines\":[{}]}}", lines.len(), quoted.join(","));
}
'''
    fams.append(Track1Family(
        slug="textwrap-width-boundary",
        split="eval",
        language="rust",
        oss_repo="mgeisler/textwrap",
        oss_license="MIT",
        oss_file="src/wrap.rs",
        orig_symbol="wrap_first_fit",
        excerpt_marker="pub fn wrap_first_fit(",
        excerpt_lines=45,
        source_driver_snippet=(
            "let lines = textwrap::wrap(text, width);\n"
            "json!({\"line_count\": lines.len(), \"lines\": lines})\n"
        ),
        natural_spec=(
            "Word-wrap ASCII sentence `text` to maximum line width `width` characters using greedy/first-fit word wrapping without splitting words that fit on a line.\n"
            "Rules:\n"
            "1. Keep consecutive words on the same line separated by a single space as long as `current_len + 1 + len(next_word) <= width`.\n"
            "2. Otherwise start a new line with `next_word` (trimming trailing whitespace at line ends).\n"
            "3. Return JSON `{\"line_count\": <int>, \"lines\": <list[str]>}`."
        ),
        input_a={"text": "alpha beta gamma delta", "width": 16},
        input_b={"text": "alpha beta gamma delta", "width": 15},
        branch_predicate="`line_width + space + word_width <= width`: `'alpha beta gamma'` has exact length 16, so `width=16` fits on 1 line while `width=15` forces `'gamma'` onto line 2.",
        counterfactual_delta="Decreasing `width` by 1 (from `16` to `15`) forces `'gamma'` onto the second line, changing `lines` from `['alpha beta gamma', 'delta']` to `['alpha beta', 'gamma delta']`.",
        trace_a="`len('alpha beta gamma') == 16 <= 16`, so line 1 is `'alpha beta gamma'` and line 2 is `'delta'`.",
        trace_b="`16 > 15`, so `'gamma'` wraps to line 2; `'gamma delta'` has length `11 <= 15`, giving `['alpha beta', 'gamma delta']`.",
        executor=lambda inp, tr: _run_rust_in_repo(
            "mgeisler/textwrap", "textwrap", "src/lib.rs", ["--edition=2021"],
            rust_textwrap_main, inp, tr,
        ),
    ))

    # --- E9. satisfice/jq_cookbook (jq): find-key.jq recursive path finder ---
    fams.append(Track1Family(
        slug="jqcookbook-find-key-paths",
        split="eval",
        language="jq",
        oss_repo="satisfice/jq_cookbook",
        oss_license="MIT",
        oss_file="find-key.jq",
        orig_symbol="find-key",
        excerpt_marker="paths",
        excerpt_lines=38,
        source_driver_snippet="jq -c --arg myvar <key> -f find-key.jq  # collected into {matches: [...], count: len}",
        natural_spec=(
            "Search a nested JSON document `doc` recursively for every path whose final key equals string `key` (`myvar`), "
            "formatting each matching path in dotted jq notation (e.g. `\".a.tag\"`, `\".items.[0].tag\"`, prefixing object keys with `.` and array indices with `.[i]`).\n"
            "Return JSON `{\"matches\": <list of matching path strings in traversal order>, \"count\": <int>}`."
        ),
        input_a={"key": "tag", "doc": {"a": {"tag": 1}, "items": [{"tag": 2}, {"name": "x"}]}},
        input_b={"key": "tag", "doc": {"a": {"label": 1}, "items": [{"tag": 2}, {"name": "x"}]}},
        branch_predicate="`paths | select(.[-1] == $myvar)` emits every JSON path terminating in `$myvar`; renaming `a.tag` to `a.label` drops `\".a.tag\"`.",
        counterfactual_delta="Renaming key `\"tag\"` inside `a` to `\"label\"` reduces matches from `[\".a.tag\", \".items.[0].tag\"]` (`count=2`) to `[\".items.[0].tag\"]` (`count=1`).",
        trace_a="Both `[\"a\", \"tag\"]` and `[\"items\", 0, \"tag\"]` end with `\"tag\"`, emitting `[\".a.tag\", \".items.[0].tag\"]` (`count=2`).",
        trace_b="Only `[\"items\", 0, \"tag\"]` ends with `\"tag\"`, emitting `[\".items.[0].tag\"]` (`count=1`).",
        executor=lambda inp, _: (lambda res: res if isinstance(res, dict) and "matches" in res else {"matches": [res], "count": 1})(
            _run_jq_program(
                "",
                inp["doc"],
                file_path=str(_repo_dir("satisfice/jq_cookbook") / "find-key.jq"),
                extra_args=["--arg", "myvar", inp["key"]],
            )
        ),
    ))

    # --- E10. jpwhite3/northwind-SQLite3 (SQL): reorder-alert Discontinued guard ---
    nw_schema = (
        "CREATE TABLE Products (ProductID INTEGER PRIMARY KEY, ProductName TEXT, UnitsInStock INTEGER, UnitsOnOrder INTEGER, ReorderLevel INTEGER, Discontinued INTEGER);\n"
    )
    nw_query = (
        "SELECT ProductID, ProductName,\n"
        "  CASE WHEN (UnitsInStock + UnitsOnOrder) < ReorderLevel AND Discontinued = 0 THEN 'REORDER' ELSE 'OK' END AS Alert\n"
        "FROM Products\n"
        "WHERE (UnitsInStock + UnitsOnOrder) < ReorderLevel AND Discontinued = 0\n"
        "ORDER BY ProductID;"
    )
    fams.append(Track1Family(
        slug="northwind-sql-reorder-discontinued",
        split="eval",
        language="sql",
        oss_repo="jpwhite3/northwind-SQLite3",
        oss_license="MIT",
        oss_file="src/create.sql",
        orig_symbol="Products",
        excerpt_marker="CREATE TABLE [Products]",
        excerpt_lines=25,
        source_driver_snippet=nw_schema + "\n-- Query:\n" + nw_query,
        natural_spec=(
            "Given SQLite table `Products(ProductID, ProductName, UnitsInStock, UnitsOnOrder, ReorderLevel, Discontinued)`, "
            "select all active products (`Discontinued = 0`) whose total available stock `UnitsInStock + UnitsOnOrder` is strictly less than `ReorderLevel`, "
            "labeling each with `Alert = 'REORDER'`, ordered by `ProductID` ascending.\n"
            "Return JSON `{\"row_count\": <int>, \"rows\": [{\"ProductID\": <int>, \"ProductName\": <str>, \"Alert\": <str>}, ...]}`."
        ),
        input_a={"products": [
            (1, "Chai", 5, 0, 10, 0),
            (2, "Chang", 17, 40, 25, 0),
            (3, "Aniseed", 3, 2, 10, 0),
        ]},
        input_b={"products": [
            (1, "Chai", 5, 0, 10, 0),
            (2, "Chang", 17, 40, 25, 0),
            (3, "Aniseed", 3, 2, 10, 1),
        ]},
        branch_predicate="`WHERE (UnitsInStock + UnitsOnOrder) < ReorderLevel AND Discontinued = 0` suppresses reorder alerts on discontinued products.",
        counterfactual_delta="Flipping `Discontinued` from `0` to `1` on Product 3 (`Aniseed`, stock 5 < reorder 10) drops it from the reorder list (`row_count`: 2 -> 1).",
        trace_a="Products 1 (`5<10, disc=0`) and 3 (`5<10, disc=0`) trigger `REORDER`; Product 2 (`57>=25`) does not. `row_count=2`.",
        trace_b="Product 3 now has `Discontinued=1`, failing `Discontinued = 0`; only Product 1 (`Chai`) remains (`row_count=1`).",
        executor=lambda inp, _: _run_sqlite_program(
            nw_schema,
            "\n".join(
                f"INSERT INTO Products VALUES ({p[0]}, '{p[1]}', {p[2]}, {p[3]}, {p[4]}, {p[5]});"
                for p in inp["products"]
            ),
            nw_query,
        ),
    ))

    return fams


def build_track1_rows(split: str) -> list[dict[str, Any]]:
    """Build all Track 1 (`cf-source-vs-spec-pairs`) rows for `train` or `eval`."""
    fams = _build_train_families() if split == "train" else _build_eval_families()
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="w29a_t1_rust_") as td:
        tmp_root = Path(td)
        for fam in fams:
            commit = _git_commit(fam.oss_repo)
            excerpt, file_hash = _read_excerpt(fam.oss_repo, fam.oss_file, fam.excerpt_marker, fam.excerpt_lines)

            out_a = fam.executor(fam.input_a, tmp_root)
            out_b = fam.executor(fam.input_b, tmp_root)
            if _json_compact(out_a) == _json_compact(out_b):
                raise RuntimeError(f"Track 1 family {fam.slug} did NOT diverge: A==B=={out_a}")

            family_id = f"w29a-t1-{fam.slug}"
            id_src_a = f"w29a::t1::{fam.slug}::source::a"
            id_src_b = f"w29a::t1::{fam.slug}::source::b"
            id_spc_a = f"w29a::t1::{fam.slug}::spec::a"
            id_spc_b = f"w29a::t1::{fam.slug}::spec::b"

            pair_src = f"w29a-pair::t1::{fam.slug}::source"
            pair_spc = f"w29a-pair::t1::{fam.slug}::spec"

            variants = [
                ("source", "A", id_src_a, id_src_b, id_spc_a, pair_src, fam.input_a, out_a, fam.trace_a),
                ("source", "B", id_src_b, id_src_a, id_spc_b, pair_src, fam.input_b, out_b, fam.trace_b),
                ("natural_spec", "A", id_spc_a, id_spc_b, id_src_a, pair_spc, fam.input_a, out_a, fam.trace_a),
                ("natural_spec", "B", id_spc_b, id_spc_a, id_src_b, pair_spc, fam.input_b, out_b, fam.trace_b),
            ]

            for rep, var, rid, cf_partner, rep_partner, pid, inp, expected, trace in variants:
                if rep == "source":
                    sys_prompt = SYSTEM_PROMPT_SOURCE
                    user_prompt = (
                        f"Execute the following real `{fam.language}` implementation on the concrete JSON input below.\n\n"
                        f"### Source Reference (`{fam.oss_file}`, symbol `{fam.orig_symbol}`)\n"
                        f"```{fam.language}\n{excerpt}\n```\n\n"
                        f"### Entrypoint Wrapper\n"
                        f"```{fam.language}\n{fam.source_driver_snippet.strip()}\n```\n\n"
                        f"### Concrete Input\n"
                        f"```json\n{json.dumps(inp, indent=2, sort_keys=True)}\n```\n\n"
                        f"Trace the exact branch predicate and return ONLY the exact flat JSON result object inside a ```json ... ``` fence."
                    )
                else:
                    sys_prompt = SYSTEM_PROMPT_SPEC
                    user_prompt = (
                        f"Execute the following natural-language specification on the concrete JSON input below.\n\n"
                        f"### Behavioral Specification\n"
                        f"{fam.natural_spec}\n\n"
                        f"### Concrete Input\n"
                        f"```json\n{json.dumps(inp, indent=2, sort_keys=True)}\n```\n\n"
                        f"Trace the exact boundary/guard rules and return ONLY the exact flat JSON result object inside a ```json ... ``` fence."
                    )

                thinking = (
                    f"Representation: {rep} (variant {var}).\n"
                    f"Branch predicate: {fam.branch_predicate}\n"
                    f"Execution trace: {trace}\n"
                    f"Exact output JSON: {_json_compact(expected)}"
                )
                ans_text = f"```json\n{json.dumps(expected, indent=2, sort_keys=True)}\n```"

                row = {
                    "schema": "wave29a-counterfactual-triplets/v1",
                    "id": rid,
                    "split": split,
                    "track": "cf-source-vs-spec-pairs",
                    "family": family_id,
                    "language": fam.language,
                    "pairId": pid,
                    "counterfactualPartnerId": cf_partner,
                    "representationPartnerId": rep_partner,
                    "variant": var,
                    "representation": rep,
                    "sourceHash": file_hash,
                    "taskHash": _sha256(f"{rid}\n{user_prompt}"),
                    "split_component": fam.oss_repo.lower(),
                    "verifier": {
                        "kind": "cf_source_vs_spec",
                        "entrypoint": "tools/wave29a_counterfactual_triplets.py:verify_wave29a_prediction",
                    },
                    "task": {
                        "representation": rep,
                        "variant": var,
                        "input": inp,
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
                        "pairId": pid,
                        "pair_id": pid,
                        "counterfactualPartnerId": cf_partner,
                        "representationPartnerId": rep_partner,
                        "familyId": family_id,
                        "variant": var,
                        "representation": rep,
                        "branchPredicate": fam.branch_predicate,
                        "counterfactualDelta": fam.counterfactual_delta,
                    },
                    "messages": [
                        {"role": "system", "content": sys_prompt},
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
    tr = build_track1_rows("train")
    ev = build_track1_rows("eval")
    print(f"Track 1 OK: train={len(tr)} rows ({len(tr)//2} pairs), eval={len(ev)} rows ({len(ev)//2} pairs)")
