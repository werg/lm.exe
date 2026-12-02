#!/usr/bin/env python3
"""Track 46A — Multi-Language Real OSS Buggy<->Fixed Self-Healing + Faithful-Execution Pairs.

Harvests 30 genuine upstream bugfix commits across 30 strictly disjoint public OSS repositories
spanning 8 languages (Python, JavaScript, Go, Rust, C/C++, Ruby, PHP, Shell):
  - 24 train pairs (48 train rows)
  - 6 strictly disjoint eval pairs (12 eval rows)
  - Total = 60 rows

Every single commit undergoes 4-part live native verification:
  1. `buggy_rev` (`fixed_rev~1`) FAILS the upstream regression test natively (`exit_code != 0`).
  2. `fixed_rev` PASSES the upstream regression test natively (`exit_code == 0`).
  3. `fixed_rev` PASSES an independent follow-up test natively (`exit_code == 0`).
  4. Emits linked counterfactual pairs sharing `pair_id` within the same split:
       - Branch A (`faithful_buggy_exec`): predict exact buggy outcome without hallucinating intent!
       - Branch B (`self_healing_repair`): diagnose & heal buggy code + OPSD `privileged_teacher_hint`!
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from typing import Any

from wave46_common import (
    TRACK_46A,
    base_env,
    decode_files_gz_b64,
    detect_repo_license,
    encode_files_gz_b64,
    ensure_commit_present,
    ensure_repo_cloned_in,
    extract_json_block,
    get_gold_text,
    git_show_text,
    make_base_row,
    make_unified_diff,
    materialize_files,
)

VERIFIER_KIND_46A_FAITHFUL = "wave46a_faithful_buggy_exec"
VERIFIER_KIND_46A_REPAIR = "wave46a_self_healing_repair"

SYSTEM_PROMPT_46A_FAITHFUL = (
    "You are a precise program execution analyst. You are given REAL buggy source code from an "
    "open-source repository together with a test/probe invocation. Do NOT fix the code and do NOT "
    "guess programmer intent! Faithfully trace the buggy code EXACTLY as written and output a JSON "
    "object inside a ```json ... ``` block with keys:\n"
    '  - "buggy_fails": boolean (true if the test fails on the buggy code as written),\n'
    '  - "exit_code": integer process exit code (non-zero when failing),\n'
    '  - "actual_behavior": exact normalized observed buggy outcome string (matching the probe\'s BUGGY_ACTUAL=... line),\n'
    '  - "intended_behavior": what the test expected instead,\n'
    '  - "fault_mechanism": concise explanation of the exact buggy statement/condition causing the failure.'
)

SYSTEM_PROMPT_46A_REPAIR = (
    "You are an expert polyglot software engineer. You are given REAL buggy source code from an "
    "open-source repository together with an observed failing test symptom. Do NOT be anchored by "
    "the buggy implementation's assumptions—diagnose the root cause and output a JSON object inside "
    "a ```json ... ``` block with keys:\n"
    '  - "root_cause_summary": concise explanation of the bug and fix,\n'
    '  - "patched_files": object mapping each target filename to its complete healed source code.'
)


@dataclass(frozen=True)
class CommitSpec46A:
    pair_num: int
    split: str  # "train" | "eval"
    language: str
    oss_repo: str
    fixed_commit: str
    upstream_path: str
    local_filename: str
    # Optional verbatim slice markers inside upstream_path (None = entire file verbatim!)
    slice_start: str | None
    slice_end: str | None
    # Optional tiny zero-dep header/footer around verbatim upstream slice when isolating a module
    file_prefix: str
    file_suffix: str
    # Extra verbatim files fetched from fixed_commit into sandbox (e.g. go.mod, base.py)
    support_upstream_paths: tuple[tuple[str, str], ...]
    # Extra small test/harness files written into sandbox
    harness_files: tuple[tuple[str, str], ...]
    # Commands executed inside sandbox for regression test & independent follow-up test
    regression_cmd: tuple[str, ...]
    followup_cmd: tuple[str, ...]
    intended_behavior: str
    fault_mechanism: str
    # Optional commit clone depth (default 60)
    clone_depth: int = 60


def _extract_verbatim_source(
    repo_dir: Path,
    rev: str,
    upstream_path: str,
    slice_start: str | None,
    slice_end: str | None,
    prefix: str,
    suffix: str,
) -> str:
    raw = git_show_text(repo_dir, rev, upstream_path)
    if slice_start is None:
        body = raw
    else:
        idx0 = raw.find(slice_start)
        if idx0 == -1:
            raise ValueError(f"slice_start {slice_start!r} not found in {rev}:{upstream_path}")
        if slice_end is None:
            body = raw[idx0:]
        else:
            idx1 = raw.find(slice_end, idx0 + len(slice_start))
            if idx1 == -1:
                raise ValueError(f"slice_end {slice_end!r} not found in {rev}:{upstream_path}")
            body = raw[idx0:idx1]
    return f"{prefix}{body}{suffix}"


def _run_cmd_in_sandbox(
    sandbox_files: dict[str, bytes],
    cmd: list[str],
    *,
    timeout: int = 25,
) -> dict[str, Any]:
    work = Path(tempfile.mkdtemp(prefix="wave46a_exec_"))
    try:
        materialize_files(work, sandbox_files)
        env = base_env({"GOCACHE": "/tmp/go-build-cache-w46", "GOPATH": "/tmp/go-path-w46"})
        # Use shell=False; replace special token "$PY" with sys.executable
        resolved = [sys.executable if tok == "$PY" else tok for tok in cmd]
        res = subprocess.run(
            resolved,
            cwd=str(work),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "returncode": res.returncode,
            "stdout": res.stdout,
            "stderr": res.stderr,
        }
    except subprocess.TimeoutExpired:
        return {"returncode": 124, "stdout": "", "stderr": "TIMEOUT"}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _extract_actual_token(stdout: str, stderr: str) -> str:
    combined = f"{stdout}\n{stderr}"
    for line in combined.splitlines():
        m = re.search(r"BUGGY_ACTUAL=(.+)$", line.strip())
        if m:
            return m.group(1).strip()
    # Fallback: first non-empty error line
    for line in (stderr.splitlines() + stdout.splitlines()):
        s = line.strip()
        if s:
            return s[:180]
    return "nonzero_exit"


# ---------------------------------------------------------------------------
# 30 Curated Real Upstream Bugfix Commits (24 Train + 6 Eval, 8 Languages)
# ---------------------------------------------------------------------------

SPECS_46A: list[CommitSpec46A] = [
    # ==================== PYTHON (6 train + 1 eval = 7) ====================
    CommitSpec46A(
        pair_num=1,
        split="train",
        language="python",
        oss_repo="h2non/filetype.py",
        fixed_commit="2c4c89a7834c7c512661b3014b475a657d0ec387",
        upstream_path="filetype/types/image.py",
        local_filename="filetype/types/image.py",
        slice_start=None,
        slice_end=None,
        file_prefix="",
        file_suffix="",
        support_upstream_paths=(
            ("filetype/types/base.py", "filetype/types/base.py"),
            ("filetype/types/isobmff.py", "filetype/types/isobmff.py"),
        ),
        harness_files=(
            ("filetype/__init__.py", ""),
            ("filetype/types/__init__.py", ""),
            (
                "test_regression.py",
                textwrap.dedent("""\
                    import sys
                    from filetype.types.image import Jxl
                    # Real ISO-BMFF JPEG XL container signature: 00 00 00 0C 4A 58 4C 20 0D 0A 87 0A
                    jxl_hdr = bytes([0x00, 0x00, 0x00, 0x0C, 0x4A, 0x58, 0x4C, 0x20, 0x0D, 0x0A, 0x87, 0x0A, 0x00])
                    got = Jxl().match(jxl_hdr)
                    print(f"TRACE: Jxl.match(isobmff)={got}")
                    if not got:
                        print(f"BUGGY_ACTUAL=Jxl.match(isobmff_jxl)={got}")
                        sys.exit(1)
                    print("REGRESSION_PASS")
                """),
            ),
            (
                "test_followup.py",
                textwrap.dedent("""\
                    from filetype.types.image import Jxl, Png
                    codestream = bytes([0xFF, 0x0A, 0x00, 0x00])
                    assert Jxl().match(codestream) is True
                    bad = bytes([0x00, 0x00, 0x00, 0x00, 0x0C, 0x4A, 0x58, 0x4C, 0x20, 0x0D, 0x0A, 0x87, 0x0A])
                    assert Jxl().match(bad) is False
                    assert Png().match(b"\\x89PNG\\r\\n\\x1a\\n" + b"\\x00" * 16) is True
                    print("FOLLOWUP_PASS")
                """),
            ),
        ),
        regression_cmd=("$PY", "test_regression.py"),
        followup_cmd=("$PY", "test_followup.py"),
        intended_behavior="Jxl.match(isobmff_jxl)=True",
        fault_mechanism="Off-by-one byte check: checks buf[3]==0x00 and buf[4]==0x0C instead of buf[3]==0x0C for the 12-byte ISO-BMFF JXL header.",
    ),
    CommitSpec46A(
        pair_num=2,
        split="train",
        language="python",
        oss_repo="python-hyper/h2",
        fixed_commit="be8b4e3dab0c3325ec89f2b41edd69c7eee86b78",
        upstream_path="src/h2/utilities.py",
        local_filename="utilities_slice.py",
        slice_start="_SECURE_HEADERS = frozenset",
        slice_end="def extract_method_header",
        file_prefix=textwrap.dedent("""\
            from typing import Generator, Iterable, Tuple
            class HeaderTuple(tuple):
                def __new__(cls, k, v):
                    return super().__new__(cls, (k, v))
            class NeverIndexedHeaderTuple(HeaderTuple): pass
            class HeaderValidationFlags: pass
            Header = Tuple[bytes, bytes]
        """),
        file_suffix="",
        support_upstream_paths=(),
        harness_files=(
            (
                "test_regression.py",
                textwrap.dedent("""\
                    import sys
                    from utilities_slice import _secure_headers, HeaderTuple, NeverIndexedHeaderTuple
                    inp = [HeaderTuple(b"ok", b"short"), HeaderTuple(b"cook", b"123"), HeaderTuple(b"cookie", b"sid=1")]
                    res = list(_secure_headers(inp, None))
                    flags = [(h[0].decode(), isinstance(h, NeverIndexedHeaderTuple)) for h in res]
                    print(f"TRACE: flags={flags}")
                    if flags != [("ok", False), ("cook", False), ("cookie", True)]:
                        print(f"BUGGY_ACTUAL=never_indexed={flags}")
                        sys.exit(1)
                    print("REGRESSION_PASS")
                """),
            ),
            (
                "test_followup.py",
                textwrap.dedent("""\
                    from utilities_slice import _secure_headers, HeaderTuple, NeverIndexedHeaderTuple
                    res = list(_secure_headers([
                        HeaderTuple(b"authorization", b"Bearer xyz"),
                        HeaderTuple(b"cookie", b"x" * 25),
                        HeaderTuple(b"ie", b"11"),
                    ], None))
                    assert isinstance(res[0], NeverIndexedHeaderTuple)
                    assert not isinstance(res[1], NeverIndexedHeaderTuple)
                    assert not isinstance(res[2], NeverIndexedHeaderTuple)
                    print("FOLLOWUP_PASS")
                """),
            ),
        ),
        regression_cmd=("$PY", "test_regression.py"),
        followup_cmd=("$PY", "test_followup.py"),
        intended_behavior="never_indexed=[('ok', False), ('cook', False), ('cookie', True)]",
        fault_mechanism="Uses substring operator `header[0] in b'cookie'` instead of exact equality `header[0] == b'cookie'`, misclassifying any substring like b'ok' or b'cook' as never-indexed.",
    ),
    CommitSpec46A(
        pair_num=3,
        split="train",
        language="python",
        oss_repo="pypa/pip",
        fixed_commit="644cb2bde7ed27f060a7759eb692983bdc387943",
        upstream_path="src/pip/_internal/utils/unpacking.py",
        local_filename="unpacking_slice.py",
        slice_start="def is_within_directory(",
        slice_end="def _get_default_mode_plus_executable",
        file_prefix="import os\n\n",
        file_suffix="",
        support_upstream_paths=(),
        harness_files=(
            (
                "test_regression.py",
                textwrap.dedent("""\
                    import sys
                    from unpacking_slice import is_within_directory
                    got = is_within_directory("/", "/usr/local/bin/pip")
                    print(f"TRACE: is_within_directory('/', '/usr/local/bin/pip')={got}")
                    if got is not True:
                        print(f"BUGGY_ACTUAL=is_within_directory_root={got}")
                        sys.exit(1)
                    print("REGRESSION_PASS")
                """),
            ),
            (
                "test_followup.py",
                textwrap.dedent("""\
                    from unpacking_slice import is_within_directory
                    assert is_within_directory("/tmp/a", "/tmp/a/b.txt") is True
                    assert is_within_directory("/tmp/a", "/tmp/ab/b.txt") is False
                    assert is_within_directory("/", "/") is True
                    assert is_within_directory("/opt/pkg", "/etc/passwd") is False
                    print("FOLLOWUP_PASS")
                """),
            ),
        ),
        regression_cmd=("$PY", "test_regression.py"),
        followup_cmd=("$PY", "test_followup.py"),
        intended_behavior="is_within_directory_root=True",
        fault_mechanism="String concatenation `abs_directory + os.sep` yields '//' when abs_directory is '/', so `'/usr/local/bin/pip'.startswith('//')` returns False.",
    ),
    CommitSpec46A(
        pair_num=4,
        split="train",
        language="python",
        oss_repo="jaraco/inflect",
        fixed_commit="fe40350e5a7d7f86a8e9077be5d86266ca3c9152",
        upstream_path="inflect/__init__.py",
        local_filename="postprocess_slice.py",
        slice_start="    def postprocess(self, orig: str, inflected) -> str:",
        slice_end="    def partition_word(",
        file_prefix=textwrap.dedent("""\
            import itertools
            class MiniEngine:
                def __init__(self):
                    self.pl_sb_preserve_case = {"I"}
                    self.classical_dict = {"all": False}
        """),
        file_suffix="",
        support_upstream_paths=(),
        harness_files=(
            (
                "test_regression.py",
                textwrap.dedent("""\
                    import sys
                    from postprocess_slice import MiniEngine
                    eng = MiniEngine()
                    try:
                        # Inflection shortens word count: 2 words -> 1 word (e.g. "I Am" -> "we")
                        out = eng.postprocess("I Am", "we")
                        print(f"TRACE: postprocess('I Am', 'we')={out!r}")
                    except Exception as exc:
                        print(f"BUGGY_ACTUAL={type(exc).__name__}: {exc}")
                        sys.exit(1)
                    if out != "we":
                        print(f"BUGGY_ACTUAL=wrong_output:{out!r}")
                        sys.exit(1)
                    print("REGRESSION_PASS")
                """),
            ),
            (
                "test_followup.py",
                textwrap.dedent("""\
                    from postprocess_slice import MiniEngine
                    eng = MiniEngine()
                    assert eng.postprocess("Cat", "cats") == "Cats"
                    assert eng.postprocess("CAT", "cats") == "CATS"
                    assert eng.postprocess("Big Dog", "big dogs") == "Big Dogs"
                    assert eng.postprocess("My Cat", "our") == "Our"
                    print("FOLLOWUP_PASS")
                """),
            ),
        ),
        regression_cmd=("$PY", "test_regression.py"),
        followup_cmd=("$PY", "test_followup.py"),
        intended_behavior="postprocess('I Am', 'we')=='we' without IndexError",
        fault_mechanism="Loops `enumerate(orig.split(' '))` and indexes `result[index]` without guarding against `len(result) < len(orig.split(' '))`, raising IndexError.",
    ),
    CommitSpec46A(
        pair_num=5,
        split="train",
        language="python",
        oss_repo="grantjenks/python-diskcache",
        fixed_commit="17a5f42facc312dae6e98b7b53345e2ed02be21d",
        upstream_path="diskcache/core.py",
        local_filename="peek_slice.py",
        slice_start="    def peek(\n",
        slice_end="    def peekitem(",
        file_prefix=textwrap.dedent("""\
            import time
            ENOVAL = object()
            MODE_BINARY = 2
            class FakeDisk:
                def __init__(self):
                    self.files = {"big.bin": b"PAYLOAD_LARGE_VALUE"}
                def fetch(self, mode, filename, value, read):
                    if filename not in self.files:
                        raise IOError("missing file")
                    return self.files[filename]
                def remove(self, filename):
                    self.files.pop(filename, None)
            class MiniCache:
                def __init__(self):
                    self._disk = FakeDisk()
                    self._row = (1, 100, None, None, MODE_BINARY, "big.bin", None)
                def _select_delete(self, *a, **kw): return None
                def _sql(self, query, params=()):
                    class Cur:
                        def __init__(self, r): self._r = r
                        def fetchall(self): return [self._r]
                    return Cur(self._row)
                def _transact(self, retry=False):
                    sql_fn = self._sql
                    class Ctx:
                        def __enter__(self): return (sql_fn, lambda fn: None)
                        def __exit__(self, *a): return False
                    return Ctx()
        """),
        file_suffix="",
        support_upstream_paths=(),
        harness_files=(
            (
                "test_regression.py",
                textwrap.dedent("""\
                    import sys
                    from peek_slice import MiniCache
                    c = MiniCache()
                    first = c.peek()
                    still_there = "big.bin" in c._disk.files
                    print(f"TRACE: first={first!r} file_preserved={still_there}")
                    if not still_there:
                        print("BUGGY_ACTUAL=peek_deleted_backing_file")
                        sys.exit(1)
                    second = c.peek()
                    assert second == (100, b"PAYLOAD_LARGE_VALUE")
                    print("REGRESSION_PASS")
                """),
            ),
            (
                "test_followup.py",
                textwrap.dedent("""\
                    from peek_slice import MiniCache
                    c = MiniCache()
                    assert c.peek() == (100, b"PAYLOAD_LARGE_VALUE")
                    assert c.peek() == (100, b"PAYLOAD_LARGE_VALUE")
                    assert "big.bin" in c._disk.files
                    print("FOLLOWUP_PASS")
                """),
            ),
        ),
        regression_cmd=("$PY", "test_regression.py"),
        followup_cmd=("$PY", "test_followup.py"),
        intended_behavior="peek preserves backing file on disk across repeated calls",
        fault_mechanism="Copy-pasted `finally: if name is not None: self._disk.remove(name)` from `pop()` into `peek()`, deleting the large-value backing file on read.",
    ),
    CommitSpec46A(
        pair_num=6,
        split="train",
        language="python",
        oss_repo="pypa/wheel",
        fixed_commit="d5a1763ce927618bfa7d82abe334d0d14a93cc37",
        upstream_path="src/wheel/wheelfile.py",
        local_filename="wheelfile_slice.py",
        slice_start="        if mode == \"r\":",
        slice_end="            # Ignore RECORD",
        file_prefix=textwrap.dedent("""\
            class WheelError(Exception): pass
            class MiniWheelFile:
                def __init__(self, parsed_name: str, parsed_ver: str, names: list[str], mode: str = "r"):
                    self._names = names
                    self.dist_info_path = f"{parsed_name}-{parsed_ver}.dist-info"
                    self.record_path = f"{self.dist_info_path}/RECORD"
                    self._file_hashes = {}
                    self._init_paths(mode)
                def namelist(self):
                    return list(self._names)
                def _init_paths(self, mode):
        """),
        file_suffix="\n        return self.dist_info_path\n",
        support_upstream_paths=(),
        harness_files=(
            (
                "test_regression.py",
                textwrap.dedent("""\
                    import sys
                    from wheelfile_slice import MiniWheelFile
                    wf = MiniWheelFile("Django", "3.2.5", ["django/__init__.py", "django-3.2.5.dist-info/RECORD", "django-3.2.5.dist-info/METADATA"])
                    print(f"TRACE: record_path={wf.record_path!r} in_names={wf.record_path in wf.namelist()}")
                    if wf.record_path not in wf.namelist():
                        print(f"BUGGY_ACTUAL=record_path={wf.record_path}")
                        sys.exit(1)
                    print("REGRESSION_PASS")
                """),
            ),
            (
                "test_followup.py",
                textwrap.dedent("""\
                    from wheelfile_slice import MiniWheelFile
                    wf1 = MiniWheelFile("Pkg", "1.0", ["Pkg-1.0.dist-info/RECORD"])
                    assert wf1.record_path == "Pkg-1.0.dist-info/RECORD"
                    wf2 = MiniWheelFile("My_Pkg", "2.0", ["my_pkg-2.0.dist-info/RECORD"])
                    assert wf2.record_path == "my_pkg-2.0.dist-info/RECORD"
                    print("FOLLOWUP_PASS")
                """),
            ),
        ),
        regression_cmd=("$PY", "test_regression.py"),
        followup_cmd=("$PY", "test_followup.py"),
        intended_behavior="record_path=django-3.2.5.dist-info/RECORD",
        fault_mechanism="Constructs dist_info_path case-sensitively from wheel filename without resolving lowercase .dist-info directory present in archive.",
    ),
    CommitSpec46A(
        pair_num=7,
        split="eval",
        language="python",
        oss_repo="tox-dev/platformdirs",
        fixed_commit="44abc50a508274411471718868cecd3e41c9618c",
        upstream_path="src/platformdirs/unix.py",
        local_filename="platformdirs/unix.py",
        slice_start=None,
        slice_end=None,
        file_prefix="",
        file_suffix="",
        support_upstream_paths=(
            ("src/platformdirs/api.py", "platformdirs/api.py"),
            ("src/platformdirs/_paths.py", "platformdirs/_paths.py"),
            ("src/platformdirs/_runtime.py", "platformdirs/_runtime.py"),
            ("src/platformdirs/_xdg.py", "platformdirs/_xdg.py"),
            ("src/platformdirs/version.py", "platformdirs/version.py") if False else ("src/platformdirs/api.py", "platformdirs/api.py"),
        ),
        harness_files=(
            ("platformdirs/__init__.py", ""),
            (
                "test_regression.py",
                textwrap.dedent("""\
                    import os, pathlib, shutil, sys, tempfile
                    from platformdirs.unix import _runtime_dir_parent_problem
                    d = pathlib.Path(tempfile.mkdtemp(prefix="w46_pd_"))
                    try:
                        os.chmod(d, 0o700)
                        bad_target = d / "world_writable"
                        bad_target.mkdir()
                        os.chmod(bad_target, 0o777)
                        # Make a nested subdir inside bad_target so bad_target is an ancestor of the symlink target
                        inner = bad_target / "sub"
                        inner.mkdir()
                        os.chmod(inner, 0o700)
                        link = d / "parent_link"
                        link.symlink_to(inner)
                        child = link / "runtime"
                        prob = _runtime_dir_parent_problem(str(child), missing_ok=True)
                        print(f"TRACE: problem={prob!r}")
                        if prob is None:
                            print("BUGGY_ACTUAL=symlink_target_ancestor_not_checked")
                            sys.exit(1)
                        print("REGRESSION_PASS")
                    finally:
                        shutil.rmtree(d, ignore_errors=True)
                """),
            ),
            (
                "test_followup.py",
                textwrap.dedent("""\
                    import os, pathlib, shutil, tempfile
                    from platformdirs.unix import _runtime_dir_parent_problem
                    d = pathlib.Path(tempfile.mkdtemp(prefix="w46_pd2_"))
                    try:
                        os.chmod(d, 0o700)
                        safe = d / "safe_dir"
                        safe.mkdir(mode=0o700)
                        assert _runtime_dir_parent_problem(str(safe / "runtime"), missing_ok=True) is None
                        print("FOLLOWUP_PASS")
                    finally:
                        shutil.rmtree(d, ignore_errors=True)
                """),
            ),
        ),
        regression_cmd=("$PY", "test_regression.py"),
        followup_cmd=("$PY", "test_followup.py"),
        intended_behavior="detects world-writable ancestor reached via symlink target",
        fault_mechanism="_runtime_dir_parent_problem walks only lexical Path(path).parents without checking ancestors of symlink targets via directory_problem().",
    ),

    # ==================== JAVASCRIPT (4 train + 1 eval = 5) ====================
    CommitSpec46A(
        pair_num=8,
        split="train",
        language="javascript",
        oss_repo="sindresorhus/p-limit",
        fixed_commit="ef37eb2f372d385883d113803c98ba0bf3828ad1",
        upstream_path="index.js",
        local_filename="index.mjs",
        slice_start=None,
        slice_end=None,
        file_prefix="",
        file_suffix="",
        support_upstream_paths=(),
        harness_files=(
            (
                "yocto_stub.mjs",
                textwrap.dedent("""\
                    export default class Queue {
                        constructor() { this._q = []; }
                        enqueue(v) { this._q.push(v); }
                        dequeue() { return this._q.shift(); }
                        clear() { this._q.length = 0; }
                        get size() { return this._q.length; }
                    }
                """),
            ),
            (
                "test_regression.mjs",
                textwrap.dedent("""\
                    import fs from 'node:fs';
                    // Patch bare 'yocto-queue' import dynamically to local stdlib queue stub so zero npm deps needed
                    const src = fs.readFileSync('./index.mjs', 'utf8').replace("'yocto-queue'", "'./yocto_stub.mjs'").replace('"yocto-queue"', '"./yocto_stub.mjs"');
                    fs.writeFileSync('./index_run.mjs', src);
                    const {default: pLimit} = await import('./index_run.mjs');
                    const limit = pLimit(2);
                    const {map} = limit;
                    try {
                        const out = await map([1, 2, 3], async x => x * 10);
                        console.log('TRACE: out=' + JSON.stringify(out));
                        if (JSON.stringify(out) !== '[10,20,30]') {
                            console.log('BUGGY_ACTUAL=wrong_out:' + JSON.stringify(out));
                            process.exit(1);
                        }
                        console.log('REGRESSION_PASS');
                    } catch (err) {
                        console.log('BUGGY_ACTUAL=' + err.name + ': ' + err.message);
                        process.exit(1);
                    }
                """),
            ),
            (
                "test_followup.mjs",
                textwrap.dedent("""\
                    import fs from 'node:fs';
                    const src = fs.readFileSync('./index.mjs', 'utf8').replace("'yocto-queue'", "'./yocto_stub.mjs'").replace('"yocto-queue"', '"./yocto_stub.mjs"');
                    fs.writeFileSync('./index_run2.mjs', src);
                    const {default: pLimit} = await import('./index_run2.mjs');
                    const limit = pLimit(1);
                    const out1 = await limit.map(['a', 'b'], async (v, i) => `${i}:${v}`);
                    const {map} = limit;
                    const out2 = await map([4, 5], async x => x + 1);
                    if (JSON.stringify(out1) !== '["0:a","1:b"]' || JSON.stringify(out2) !== '[5,6]') process.exit(1);
                    console.log('FOLLOWUP_PASS');
                """),
            ),
        ),
        regression_cmd=("node", "test_regression.mjs"),
        followup_cmd=("node", "test_followup.mjs"),
        intended_behavior="detached map([1,2,3]) returns [10,20,30]",
        fault_mechanism="limit.map calls `this(function_, value, index)` instead of `generator(function_, value, index)`, throwing TypeError when `map` is detached from `limit`.",
    ),
    CommitSpec46A(
        pair_num=9,
        split="train",
        language="javascript",
        oss_repo="sindresorhus/p-retry",
        fixed_commit="33d5e2beb58f81db172f36c7f1bcc79d9107625f",
        upstream_path="index.js",
        local_filename="abort_error.mjs",
        slice_start="export class AbortError extends Error {",
        slice_end="const maximumDelay",
        file_prefix="",
        file_suffix="",
        support_upstream_paths=(),
        harness_files=(
            (
                "test_regression.mjs",
                textwrap.dedent("""\
                    import {AbortError} from './abort_error.mjs';
                    function callerSite() {
                        return new AbortError('boom');
                    }
                    const err = callerSite();
                    const topFrame = (err.originalError.stack || '').split('\\n')[1] || '';
                    console.log('TRACE: topFrame=' + topFrame.trim());
                    if (topFrame.includes('new AbortError')) {
                        console.log('BUGGY_ACTUAL=top_frame_is_AbortError_ctor');
                        process.exit(1);
                    }
                    if (!topFrame.includes('callerSite')) {
                        console.log('BUGGY_ACTUAL=missing_callerSite_frame');
                        process.exit(1);
                    }
                    console.log('REGRESSION_PASS');
                """),
            ),
            (
                "test_followup.mjs",
                textwrap.dedent("""\
                    import {AbortError} from './abort_error.mjs';
                    const orig = new Error('inner');
                    const e1 = new AbortError(orig);
                    if (e1.originalError !== orig || e1.message !== 'inner') process.exit(1);
                    const e2 = new AbortError('plain msg');
                    if (e2.name !== 'AbortError' || e2.message !== 'plain msg') process.exit(1);
                    console.log('FOLLOWUP_PASS');
                """),
            ),
        ),
        regression_cmd=("node", "test_regression.mjs"),
        followup_cmd=("node", "test_followup.mjs"),
        intended_behavior="originalError stack starts at callerSite, excluding AbortError constructor frame",
        fault_mechanism="Constructs `new Error(message)` inside `AbortError` without calling `Error.captureStackTrace?.(this.originalError, AbortError)`, leaving `new AbortError` as the top stack frame.",
    ),
    CommitSpec46A(
        pair_num=10,
        split="train",
        language="javascript",
        oss_repo="markdown-it/markdown-it",
        fixed_commit="988c82be47391e20040c1c7f40249ac5ba8c5467",
        upstream_path="src/rules_inline/backticks.ts",
        local_filename="backticks.mjs",
        slice_start=None,
        slice_end=None,
        file_prefix="",
        file_suffix="",
        support_upstream_paths=(),
        harness_files=(
            (
                "test_regression.mjs",
                textwrap.dedent("""\
                    import fs from 'node:fs';
                    let src = fs.readFileSync('./backticks.mjs', 'utf8');
                    src = src
                        .replace(/^import .*$/gm, '')
                        .replace('function buildLastRuns (src: string): Record<number, number>', 'function buildLastRuns (src)')
                        .replace('const lastRuns: Record<number, number> = {}', 'const lastRuns = {}')
                        .replace('function backtick (state: StateInline, silent: boolean): boolean', 'function backtick (state, silent)');
                    fs.writeFileSync('./backticks_run.mjs', src);
                    const {default: backtick} = await import('./backticks_run.mjs');
                    function runCodeSpan(md) {
                        const tokens = [];
                        const state = {
                            src: md, pos: 0, posMax: md.length, backticksScanned: false, backticks: {},
                            push(type, tag, nesting) { const t = {type, tag, nesting, content: '', markup: ''}; tokens.push(t); return t; }
                        };
                        backtick(state, false);
                        return tokens[0]?.content;
                    }
                    const got = runCodeSpan('`   `');
                    console.log('TRACE: got=' + JSON.stringify(got));
                    if (got !== '   ') {
                        console.log('BUGGY_ACTUAL=all_space_code_span=' + JSON.stringify(got));
                        process.exit(1);
                    }
                    console.log('REGRESSION_PASS');
                """),
            ),
            (
                "test_followup.mjs",
                textwrap.dedent("""\
                    import fs from 'node:fs';
                    let src = fs.readFileSync('./backticks.mjs', 'utf8');
                    src = src
                        .replace(/^import .*$/gm, '')
                        .replace('function buildLastRuns (src: string): Record<number, number>', 'function buildLastRuns (src)')
                        .replace('const lastRuns: Record<number, number> = {}', 'const lastRuns = {}')
                        .replace('function backtick (state: StateInline, silent: boolean): boolean', 'function backtick (state, silent)');
                    fs.writeFileSync('./backticks_run2.mjs', src);
                    const {default: backtick} = await import('./backticks_run2.mjs');
                    function runCodeSpan(md) {
                        const tokens = [];
                        const state = {
                            src: md, pos: 0, posMax: md.length, backticksScanned: false, backticks: {},
                            push(type, tag, nesting) { const t = {type, tag, nesting, content: '', markup: ''}; tokens.push(t); return t; }
                        };
                        backtick(state, false);
                        return tokens[0]?.content;
                    }
                    if (runCodeSpan('` foo `') !== 'foo') process.exit(1);
                    if (runCodeSpan('`  foo  `') !== ' foo ') process.exit(1);
                    if (runCodeSpan('` `') !== ' ') process.exit(1);
                    console.log('FOLLOWUP_PASS');
                """),
            ),
        ),
        regression_cmd=("node", "test_regression.mjs"),
        followup_cmd=("node", "test_followup.mjs"),
        intended_behavior="all_space_code_span='   '",
        fault_mechanism="`.replace(/^ (.+) $/, '$1')` strips leading and trailing spaces even when the entire code span consists solely of spaces, violating CommonMark.",
    ),
    CommitSpec46A(
        pair_num=11,
        split="train",
        language="javascript",
        oss_repo="sindresorhus/filenamify",
        fixed_commit="faae88038be3f2cde200e280f2f77d9ef333295c",
        upstream_path="filenamify.js",
        local_filename="filenamify.mjs",
        slice_start=None,
        slice_end=None,
        file_prefix="",
        file_suffix="",
        support_upstream_paths=(),
        harness_files=(
            (
                "stub_re.mjs",
                textwrap.dedent("""\
                    export default function filenameReservedRegex() { return /[<>:"/\\\\|?*\\u0000-\\u001F]/g; }
                    export function windowsReservedNameRegex() { return /^(con|prn|aux|nul|com\\d|lpt\\d)$/i; }
                """),
            ),
            (
                "stub_trim.mjs",
                "export default function trimRepeated(s, target) { return s.replace(new RegExp('(?:' + target.replace(/[.*+?^${}()|[\\]\\\\]/g, '\\\\$&') + '){2,}', 'g'), target); }\n",
            ),
            (
                "stub_strip.mjs",
                "export default function stripOuter(s, ch) { const e = ch.replace(/[.*+?^${}()|[\\]\\\\]/g, '\\\\$&'); return s.replace(new RegExp('^' + e + '+|' + e + '+$', 'g'), ''); }\n",
            ),
            (
                "test_regression.mjs",
                textwrap.dedent("""\
                    import fs from 'node:fs';
                    let src = fs.readFileSync('./filenamify.mjs', 'utf8');
                    src = src.replace("'trim-repeated'", "'./stub_trim.mjs'").replace("'filename-reserved-regex'", "'./stub_re.mjs'").replace("'strip-outer'", "'./stub_strip.mjs'");
                    fs.writeFileSync('./filenamify_run.mjs', src);
                    const {default: filenamify} = await import('./filenamify_run.mjs');
                    const got = filenamify('CON.txt');
                    console.log('TRACE: filenamify(CON.txt)=' + JSON.stringify(got));
                    if (got !== 'CON!.txt') {
                        console.log('BUGGY_ACTUAL=filenamify_CON_txt=' + got);
                        process.exit(1);
                    }
                    console.log('REGRESSION_PASS');
                """),
            ),
            (
                "test_followup.mjs",
                textwrap.dedent("""\
                    import fs from 'node:fs';
                    let src = fs.readFileSync('./filenamify.mjs', 'utf8');
                    src = src.replace("'trim-repeated'", "'./stub_trim.mjs'").replace("'filename-reserved-regex'", "'./stub_re.mjs'").replace("'strip-outer'", "'./stub_strip.mjs'");
                    fs.writeFileSync('./filenamify_run2.mjs', src);
                    const {default: filenamify} = await import('./filenamify_run2.mjs');
                    if (filenamify('NUL.tar.gz') !== 'NUL!.tar.gz') process.exit(1);
                    if (filenamify('AUX') !== 'AUX!') process.exit(1);
                    if (filenamify('foo/bar:baz.txt') !== 'foo!bar!baz.txt') process.exit(1);
                    console.log('FOLLOWUP_PASS');
                """),
            ),
        ),
        regression_cmd=("node", "test_regression.mjs"),
        followup_cmd=("node", "test_followup.mjs"),
        intended_behavior="filenamify_CON_txt=CON!.txt",
        fault_mechanism="Tests `windowsReservedNameRegex().test(string)` against the full filename including extension instead of testing the base name before the first '.'.",
    ),
    CommitSpec46A(
        pair_num=12,
        split="eval",
        language="javascript",
        oss_repo="sindresorhus/slugify",
        fixed_commit="f797b6e378a4a80536edbd0967ac0858099bc324",
        upstream_path="index.js",
        local_filename="slugify.mjs",
        slice_start="const decamelize =",
        slice_end=None,
        file_prefix=textwrap.dedent("""\
            import builtinOverridableReplacements from './replacements.mjs';
            const escapeStringRegexp = s => s.replace(/[|\\\\{}()[\\]^$+*?.]/g, '\\\\$&');
            const transliterate = (s, opts) => {
                let r = s;
                for (const [k, v] of (opts?.customReplacements || [])) r = r.split(k).join(v);
                return r.normalize('NFD').replace(/[\\u0300-\\u036f]/g, '');
            };
        """),
        file_suffix="",
        support_upstream_paths=(("overridable-replacements.js", "replacements.mjs"),),
        harness_files=(
            (
                "test_regression.mjs",
                textwrap.dedent("""\
                    import slugify from './slugify.mjs';
                    const got = slugify('Foo Bar', {separator: undefined, lowercase: undefined});
                    console.log('TRACE: slugify=' + JSON.stringify(got));
                    if (got !== 'foo-bar') {
                        console.log('BUGGY_ACTUAL=slugify_undefined_opts=' + JSON.stringify(got));
                        process.exit(1);
                    }
                    console.log('REGRESSION_PASS');
                """),
            ),
            (
                "test_followup.mjs",
                textwrap.dedent("""\
                    import slugify from './slugify.mjs';
                    if (slugify('Hello World') !== 'hello-world') process.exit(1);
                    if (slugify('Foo Bar', {separator: '_'}) !== 'foo_bar') process.exit(1);
                    if (slugify('Foo Bar', {lowercase: false}) !== 'Foo-Bar') process.exit(1);
                    console.log('FOLLOWUP_PASS');
                """),
            ),
        ),
        regression_cmd=("node", "test_regression.mjs"),
        followup_cmd=("node", "test_followup.mjs"),
        intended_behavior="slugify_undefined_opts='foo-bar'",
        fault_mechanism="Object spread `{...defaults, ...options}` overwrites default option values with explicit `undefined` properties instead of ignoring undefined keys.",
    ),

    # ==================== GO (5 train + 1 eval = 6) ====================
    CommitSpec46A(
        pair_num=13,
        split="train",
        language="go",
        oss_repo="hashicorp/go-version",
        fixed_commit="c6a3b5735e33d3e07a9cfbc8343e84b69d471b80",
        upstream_path="version.go",
        local_filename="version.go",
        slice_start=None,
        slice_end=None,
        file_prefix="",
        file_suffix="",
        support_upstream_paths=(
            ("go.mod", "go.mod"),
            ("constraint.go", "constraint.go"),
            ("version_collection.go", "version_collection.go"),
        ),
        harness_files=(
            (
                "w46_reg_test.go",
                textwrap.dedent("""\
                    package version
                    import (
                        "fmt"
                        "testing"
                    )
                    func TestWave46Regression(t *testing.T) {
                        defer func() {
                            if r := recover(); r != nil {
                                fmt.Printf("BUGGY_ACTUAL=panic: %v\\n", r)
                                t.Fatalf("unexpected panic: %v", r)
                            }
                        }()
                        var v Version
                        c := v.Core()
                        fmt.Printf("TRACE: zero_core=%s\\n", c.String())
                        if c.String() != "0.0.0" {
                            fmt.Printf("BUGGY_ACTUAL=core=%s\\n", c.String())
                            t.Fatalf("expected 0.0.0 got %s", c.String())
                        }
                    }
                """),
            ),
            (
                "w46_fup_test.go",
                textwrap.dedent("""\
                    package version
                    import "testing"
                    func TestWave46Followup(t *testing.T) {
                        v1 := Must(NewVersion("1.2.3-beta.1+meta"))
                        if v1.Core().String() != "1.2.3" {
                            t.Fatalf("got %s", v1.Core().String())
                        }
                        v2 := Must(NewVersion("2.0"))
                        if v2.Core().String() != "2.0.0" {
                            t.Fatalf("got %s", v2.Core().String())
                        }
                    }
                """),
            ),
        ),
        regression_cmd=("go", "test", "-v", "-run", "^TestWave46Regression$", "."),
        followup_cmd=("go", "test", "-v", "-run", "^TestWave46Followup$", "."),
        intended_behavior="zero_core=0.0.0 without panic",
        fault_mechanism="Core() unconditionally indexes segments[0..2] on a zero-value Version whose segments slice is empty, causing runtime index-out-of-range panic.",
    ),
    CommitSpec46A(
        pair_num=14,
        split="train",
        language="go",
        oss_repo="blang/semver",
        fixed_commit="ad15b66e93a460a01298fe1f58e28c33e9de34a7",
        upstream_path="semver.go",
        local_filename="semver.go",
        slice_start=None,
        slice_end=None,
        file_prefix="",
        file_suffix="",
        support_upstream_paths=(
            ("go.mod", "go.mod"),
            ("range.go", "range.go"),
            ("sql.go", "sql.go"),
            ("sort.go", "sort.go"),
            ("json.go", "json.go"),
        ),
        harness_files=(
            (
                "w46_reg_test.go",
                textwrap.dedent("""\
                    package semver
                    import (
                        "fmt"
                        "testing"
                    )
                    func TestWave46Regression(t *testing.T) {
                        v, err := ParseTolerant("000.00.01")
                        if err != nil {
                            fmt.Printf("BUGGY_ACTUAL=err:%v\\n", err)
                            t.Fatalf("unexpected error: %v", err)
                        }
                        fmt.Printf("TRACE: parsed=%s\\n", v.String())
                        if v.String() != "0.0.1" {
                            fmt.Printf("BUGGY_ACTUAL=got:%s\\n", v.String())
                            t.Fatalf("want 0.0.1 got %s", v.String())
                        }
                    }
                """),
            ),
            (
                "w46_fup_test.go",
                textwrap.dedent("""\
                    package semver
                    import "testing"
                    func TestWave46Followup(t *testing.T) {
                        for _, tc := range [][2]string{
                            {"v1.2.3", "1.2.3"},
                            {"01.02.03", "1.2.3"},
                            {"00.00.00-alpha", "0.0.0-alpha"},
                            {"2", "2.0.0"},
                        } {
                            v, err := ParseTolerant(tc[0])
                            if err != nil || v.String() != tc[1] {
                                t.Fatalf("ParseTolerant(%q) = (%v, %v), want %s", tc[0], v, err, tc[1])
                            }
                        }
                    }
                """),
            ),
        ),
        regression_cmd=("go", "test", "-v", "-run", "^TestWave46Regression$", "."),
        followup_cmd=("go", "test", "-v", "-run", "^TestWave46Followup$", "."),
        intended_behavior="ParseTolerant('000.00.01') returns 0.0.1",
        fault_mechanism="Uses `strings.TrimPrefix(p, '0')` which strips only a single leading zero, failing on continuous leading zeros like '000' or '00'.",
    ),
    CommitSpec46A(
        pair_num=15,
        split="train",
        language="go",
        oss_repo="tidwall/gjson",
        fixed_commit="eac321fcfa0d566563f1bd173c91fffbc6c48ec2",
        upstream_path="gjson.go",
        local_filename="unwrap_slice.go",
        slice_start="func unwrap(json string) string {",
        slice_end="// Deprecated: Modifiers",
        file_prefix=textwrap.dedent("""\
            package gjsonmini
            func trim(s string) string {
                for len(s) > 0 && s[0] <= ' ' { s = s[1:] }
                for len(s) > 0 && s[len(s)-1] <= ' ' { s = s[:len(s)-1] }
                return s
            }
        """),
        file_suffix="",
        support_upstream_paths=(),
        harness_files=(
            ("go.mod", "module gjsonmini\n\ngo 1.21\n"),
            (
                "w46_reg_test.go",
                textwrap.dedent("""\
                    package gjsonmini
                    import (
                        "fmt"
                        "testing"
                    )
                    func TestWave46Regression(t *testing.T) {
                        got := unwrap(`{  "a": 1  }`)
                        fmt.Printf("TRACE: unwrap=%q\\n", got)
                        if got != `"a": 1` {
                            fmt.Printf("BUGGY_ACTUAL=unwrap_untrimmed=%q\\n", got)
                            t.Fatalf("expected trimmed inner json, got %q", got)
                        }
                    }
                """),
            ),
            (
                "w46_fup_test.go",
                textwrap.dedent("""\
                    package gjsonmini
                    import "testing"
                    func TestWave46Followup(t *testing.T) {
                        if unwrap(`{"k":"v"}`) != `"k":"v"` { t.Fatal("obj unwrap failed") }
                        if unwrap(`[ 1, 2, 3 ]`) != `1, 2, 3` { t.Fatal("arr unwrap failed") }
                        if unwrap(`  { "x": true }  `) != `"x": true` { t.Fatal("ws unwrap failed") }
                    }
                """),
            ),
        ),
        regression_cmd=("go", "test", "-v", "-run", "^TestWave46Regression$", "."),
        followup_cmd=("go", "test", "-v", "-run", "^TestWave46Followup$", "."),
        intended_behavior='unwrap_untrimmed="\\"a\\": 1"',
        fault_mechanism="unwrap() slices `json[1:len(json)-1]` without calling `trim(...)` on the inner substring, leaving whitespace that breaks downstream `join` modifier JSON emission.",
    ),
    CommitSpec46A(
        pair_num=16,
        split="train",
        language="go",
        oss_repo="valyala/fasttemplate",
        fixed_commit="f2edffee060be376160f92203356c93e83b01352",
        upstream_path="template.go",
        local_filename="execute_func.go",
        slice_start="func ExecuteFunc(template, startTag, endTag string, w io.Writer, f TagFunc) (int64, error) {",
        slice_end="// Execute substitutes template tags",
        file_prefix=textwrap.dedent("""\
            package fasttemplate
            import (
                "bytes"
                "io"
            )
            type TagFunc func(w io.Writer, tag string) (int, error)
            func unsafeString2Bytes(s string) []byte { return []byte(s) }
            func unsafeBytes2String(b []byte) string { return string(b) }
        """),
        file_suffix="",
        support_upstream_paths=(),
        harness_files=(
            ("go.mod", "module fasttemplatemini\n\ngo 1.21\n"),
            (
                "w46_reg_test.go",
                textwrap.dedent("""\
                    package fasttemplate
                    import (
                        "bytes"
                        "errors"
                        "fmt"
                        "io"
                        "testing"
                    )
                    func TestWave46Regression(t *testing.T) {
                        var buf bytes.Buffer
                        wantErr := errors.New("boom_tag_error")
                        _, err := ExecuteFunc("hello {{a}} and {{b}}", "{{", "}}", &buf, func(w io.Writer, tag string) (int, error) {
                            if tag == "a" {
                                return 0, wantErr
                            }
                            return w.Write([]byte("OK"))
                        })
                        fmt.Printf("TRACE: err=%v buf=%q\\n", err, buf.String())
                        if err == nil {
                            fmt.Printf("BUGGY_ACTUAL=swallowed_error_buf=%q\\n", buf.String())
                            t.Fatalf("expected tag error, got nil (buf=%q)", buf.String())
                        }
                    }
                """),
            ),
            (
                "w46_fup_test.go",
                textwrap.dedent("""\
                    package fasttemplate
                    import (
                        "bytes"
                        "io"
                        "testing"
                    )
                    func TestWave46Followup(t *testing.T) {
                        var buf bytes.Buffer
                        _, err := ExecuteFunc("hi [name]!", "[", "]", &buf, func(w io.Writer, tag string) (int, error) {
                            return w.Write([]byte("world"))
                        })
                        if err != nil || buf.String() != "hi world!" {
                            t.Fatalf("got %q err=%v", buf.String(), err)
                        }
                    }
                """),
            ),
        ),
        regression_cmd=("go", "test", "-v", "-run", "^TestWave46Regression$", "."),
        followup_cmd=("go", "test", "-v", "-run", "^TestWave46Followup$", "."),
        intended_behavior="ExecuteFunc returns tag error immediately instead of swallowing it",
        fault_mechanism="ExecuteFunc calls `ni, err = f(w, ...)` without checking `if err != nil { return nn, err }`, silently continuing and overwriting `err` with nil.",
    ),
    CommitSpec46A(
        pair_num=17,
        split="train",
        language="go",
        oss_repo="adrg/strutil",
        fixed_commit="ab8d17db8b3347625922acb1e6c4f26fc08d4637",
        upstream_path="metrics/jaro_winkler.go",
        local_filename="metrics/jaro_winkler.go",
        slice_start=None,
        slice_end=None,
        file_prefix="",
        file_suffix="",
        support_upstream_paths=(
            ("metrics/jaro.go", "metrics/jaro.go"),
            ("internal/mathutil/math.go", "internal/mathutil/math.go"),
            ("internal/stringutil/stringutil.go", "internal/stringutil/stringutil.go"),
        ),
        harness_files=(
            ("go.mod", "module github.com/adrg/strutil\n\ngo 1.21\n"),
            (
                "metrics/w46_reg_test.go",
                textwrap.dedent("""\
                    package metrics
                    import (
                        "fmt"
                        "math"
                        "testing"
                    )
                    func TestWave46Regression(t *testing.T) {
                        jw := NewJaroWinkler()
                        sim := jw.Compare("SN", "STFN")
                        fmt.Printf("TRACE: sim=%.6f\\n", sim)
                        if math.Abs(sim - 0.583333) > 0.002 {
                            fmt.Printf("BUGGY_ACTUAL=jaro_winkler_SN_STFN=%.3f\\n", sim)
                            t.Fatalf("want ~0.583 got %.6f", sim)
                        }
                    }
                """),
            ),
            (
                "metrics/w46_fup_test.go",
                textwrap.dedent("""\
                    package metrics
                    import (
                        "math"
                        "testing"
                    )
                    func TestWave46Followup(t *testing.T) {
                        jw := NewJaroWinkler()
                        if jw.Compare("abc", "abc") != 1.0 { t.Fatal("identical != 1") }
                        if jw.Compare("", "abc") != 0.0 { t.Fatal("empty != 0") }
                        if math.Abs(jw.Compare("sort", "shirt") - 0.805) > 0.005 {
                            t.Fatalf("sort/shirt got %.4f", jw.Compare("sort", "shirt"))
                        }
                    }
                """),
            ),
        ),
        regression_cmd=("go", "test", "-v", "-run", "^TestWave46Regression$", "./metrics"),
        followup_cmd=("go", "test", "-v", "-run", "^TestWave46Followup$", "./metrics"),
        intended_behavior="jaro_winkler_SN_STFN=0.583",
        fault_mechanism="Applies Winkler prefix boost even when Jaro similarity is below the boost threshold (0.7), inflating dissimilar strings like 'SN' vs 'STFN'.",
    ),
    CommitSpec46A(
        pair_num=18,
        split="eval",
        language="go",
        oss_repo="kelseyhightower/envconfig",
        fixed_commit="54c0e69c48d5b5d3434bd7b394a95d4de3141665",
        upstream_path="envconfig.go",
        local_filename="envconfig.go",
        slice_start=None,
        slice_end=None,
        file_prefix="",
        file_suffix="",
        support_upstream_paths=(
            ("usage.go", "usage.go"),
            ("env_os.go", "env_os.go"),
        ),
        harness_files=(
            ("go.mod", "module github.com/kelseyhightower/envconfig\n\ngo 1.21\n"),
            (
                "w46_reg_test.go",
                textwrap.dedent("""\
                    package envconfig
                    import (
                        "fmt"
                        "os"
                        "testing"
                    )
                    type Cfg struct {
                        Secret string `envconfig:"ALT_SECRET" required:"true"`
                    }
                    func TestWave46Regression(t *testing.T) {
                        os.Unsetenv("APP_ALT_SECRET")
                        os.Unsetenv("ALT_SECRET")
                        os.Unsetenv("APP_SECRET")
                        var c Cfg
                        err := Process("APP", &c)
                        if err == nil {
                            fmt.Println("BUGGY_ACTUAL=no_error")
                            t.Fatal("expected error")
                        }
                        fmt.Printf("TRACE: err=%s\\n", err.Error())
                        want := "required key ALT_SECRET missing value"
                        if err.Error() != want {
                            fmt.Printf("BUGGY_ACTUAL=%s\\n", err.Error())
                            t.Fatalf("got %q want %q", err.Error(), want)
                        }
                    }
                """),
            ),
            (
                "w46_fup_test.go",
                textwrap.dedent("""\
                    package envconfig
                    import (
                        "os"
                        "testing"
                    )
                    type Cfg2 struct {
                        Port int    `default:"8080"`
                        Host string `envconfig:"SRV_HOST" required:"true"`
                    }
                    func TestWave46Followup(t *testing.T) {
                        os.Setenv("MY_SRV_HOST", "127.0.0.1")
                        defer os.Unsetenv("MY_SRV_HOST")
                        var c Cfg2
                        if err := Process("MY", &c); err != nil { t.Fatal(err) }
                        if c.Host != "127.0.0.1" || c.Port != 8080 { t.Fatalf("bad cfg: %+v", c) }
                    }
                """),
            ),
        ),
        regression_cmd=("go", "test", "-v", "-run", "^TestWave46Regression$", "."),
        followup_cmd=("go", "test", "-v", "-run", "^TestWave46Followup$", "."),
        intended_behavior="required key APP_ALT_SECRET missing value",
        fault_mechanism="Reports `info.Key` (field name) instead of `info.Alt` (explicit envconfig tag) in the missing required key error message.",
    ),

    # ==================== RUST (3 train + 1 eval = 4) ====================
    CommitSpec46A(
        pair_num=19,
        split="train",
        language="rust",
        oss_repo="tokio-rs/bytes",
        fixed_commit="7930d93d583757e922014312d4aa3e58a415131f",
        upstream_path="src/buf/buf_impl.rs",
        local_filename="buf_int_slice.rs",
        slice_start="    fn try_get_int(&mut self, nbytes: usize) -> Result<i64, TryGetError> {",
        slice_end="    /// Gets a signed n-byte integer from `self` in native-endian",
        file_prefix=textwrap.dedent("""\
            #[derive(Debug, PartialEq, Eq)]
            pub struct TryGetError { pub requested: usize, pub available: usize }
            macro_rules! buf_try_get_impl {
                (be => $this:ident, $typ:tt, $nbytes:ident) => {{
                    let mut buf = [0u8; 8];
                    if $this.remaining() < $nbytes { return Err(TryGetError { requested: $nbytes, available: $this.remaining() }); }
                    buf[8 - $nbytes..].copy_from_slice(&$this.slice[..$nbytes]);
                    $this.slice = &$this.slice[$nbytes..];
                    return Ok($typ::from_be_bytes(buf));
                }};
                (le => $this:ident, $typ:tt, $nbytes:ident) => {{
                    let mut buf = [0u8; 8];
                    if $this.remaining() < $nbytes { return Err(TryGetError { requested: $nbytes, available: $this.remaining() }); }
                    buf[..$nbytes].copy_from_slice(&$this.slice[..$nbytes]);
                    $this.slice = &$this.slice[$nbytes..];
                    return Ok($typ::from_le_bytes(buf));
                }};
            }
            #[allow(dead_code)]
            fn sign_extend(val: u64, nbytes: usize) -> i64 {
                let shift = (8 - nbytes) * 8;
                ((val << shift) as i64) >> shift
            }
            pub struct SliceBuf<'a> { pub slice: &'a [u8] }
            pub trait BufLike {
                fn remaining(&self) -> usize;
                fn try_get_uint(&mut self, nbytes: usize) -> Result<u64, TryGetError>;
                fn try_get_uint_le(&mut self, nbytes: usize) -> Result<u64, TryGetError>;
                fn try_get_int(&mut self, nbytes: usize) -> Result<i64, TryGetError>;
                fn try_get_int_le(&mut self, nbytes: usize) -> Result<i64, TryGetError>;
            }
            impl<'a> BufLike for SliceBuf<'a> {
                fn remaining(&self) -> usize { self.slice.len() }
                fn try_get_uint(&mut self, nbytes: usize) -> Result<u64, TryGetError> {
                    buf_try_get_impl!(be => self, u64, nbytes);
                }
                fn try_get_uint_le(&mut self, nbytes: usize) -> Result<u64, TryGetError> {
                    buf_try_get_impl!(le => self, u64, nbytes);
                }
        """),
        file_suffix="\n}\n",
        support_upstream_paths=(),
        harness_files=(
            (
                "test_regression.rs",
                textwrap.dedent("""\
                    mod buf_int_slice;
                    use buf_int_slice::{BufLike, SliceBuf};
                    fn main() {
                        let mut b = SliceBuf { slice: &[0xFF, 0xFF, 0xFE] };
                        let got = b.try_get_int(3).unwrap();
                        println!("TRACE: try_get_int(3)={}", got);
                        if got != -2 {
                            println!("BUGGY_ACTUAL=try_get_int_3bytes={}", got);
                            std::process::exit(1);
                        }
                        println!("REGRESSION_PASS");
                    }
                """),
            ),
            (
                "test_followup.rs",
                textwrap.dedent("""\
                    mod buf_int_slice;
                    use buf_int_slice::{BufLike, SliceBuf};
                    fn main() {
                        let mut b1 = SliceBuf { slice: &[0xFE, 0xFF, 0xFF] };
                        assert_eq!(b1.try_get_int_le(3).unwrap(), -2);
                        let mut b2 = SliceBuf { slice: &[0x00, 0x01, 0x02] };
                        assert_eq!(b2.try_get_int(3).unwrap(), 0x0102);
                        let mut b3 = SliceBuf { slice: &[0x80] };
                        assert_eq!(b3.try_get_int(1).unwrap(), -128);
                        println!("FOLLOWUP_PASS");
                    }
                """),
            ),
        ),
        regression_cmd=("bash", "-c", "rustc test_regression.rs -o reg_bin && ./reg_bin"),
        followup_cmd=("bash", "-c", "rustc test_followup.rs -o fup_bin && ./fup_bin"),
        intended_behavior="try_get_int_3bytes=-2",
        fault_mechanism="Zero-pads leading bytes into an 8-byte buffer without sign-extending the most significant bit of an n-byte signed integer.",
    ),
    CommitSpec46A(
        pair_num=20,
        split="train",
        language="rust",
        oss_repo="petgraph/petgraph",
        fixed_commit="2bd96e431bc8c88968f848e1877da44891a08706",
        upstream_path="crates/core/src/graph/undirected.rs",
        local_filename="undirected_slice.rs",
        slice_start="    fn degree(&self, node: Self::NodeId) -> usize {",
        slice_end="    // Incidence",
        file_prefix=textwrap.dedent("""\
            #[derive(Clone, Copy)]
            pub struct Edge { pub source: usize, pub target: usize }
            pub struct MiniUndirected {
                pub edges: Vec<(usize, usize)>,
            }
            pub trait GraphLike {
                type NodeId;
                fn degree(&self, node: Self::NodeId) -> usize;
            }
            impl MiniUndirected {
                pub fn incident_edges(&self, node: usize) -> impl Iterator<Item = Edge> + '_ {
                    self.edges.iter().copied().filter(move |&(u, v)| u == node || v == node).map(|(source, target)| Edge { source, target })
                }
            }
            impl GraphLike for MiniUndirected {
                type NodeId = usize;
        """),
        file_suffix="\n}\n",
        support_upstream_paths=(),
        harness_files=(
            (
                "test_regression.rs",
                textwrap.dedent("""\
                    mod undirected_slice;
                    use undirected_slice::{GraphLike, MiniUndirected};
                    fn main() {
                        let g = MiniUndirected { edges: vec![(0, 1), (0, 0)] };
                        let deg = g.degree(0);
                        println!("TRACE: degree(0)={}", deg);
                        if deg != 3 {
                            println!("BUGGY_ACTUAL=degree_with_self_loop={}", deg);
                            std::process::exit(1);
                        }
                        println!("REGRESSION_PASS");
                    }
                """),
            ),
            (
                "test_followup.rs",
                textwrap.dedent("""\
                    mod undirected_slice;
                    use undirected_slice::{GraphLike, MiniUndirected};
                    fn main() {
                        let g = MiniUndirected { edges: vec![(0, 1), (1, 2), (2, 2)] };
                        assert_eq!(g.degree(0), 1);
                        assert_eq!(g.degree(1), 2);
                        assert_eq!(g.degree(2), 3);
                        println!("FOLLOWUP_PASS");
                    }
                """),
            ),
        ),
        regression_cmd=("bash", "-c", "rustc test_regression.rs -o reg_bin && ./reg_bin"),
        followup_cmd=("bash", "-c", "rustc test_followup.rs -o fup_bin && ./fup_bin"),
        intended_behavior="degree_with_self_loop=3",
        fault_mechanism="UndirectedGraph::degree counts self-loops only once via `incident_edges(node).count()` instead of counting each self-loop twice.",
    ),
    CommitSpec46A(
        pair_num=21,
        split="train",
        language="ruby",
        oss_repo="erikhuda/thor",
        fixed_commit="63a7b81d85c773d9fee3bcd553ecc3f3affba0eb",
        upstream_path="lib/thor/parser/options.rb",
        local_filename="options_slice.rb",
        slice_start="      # Add defaults",
        slice_end="      @shorts = {}",
        file_prefix=textwrap.dedent("""\
            class Thor
              module CoreExt
                class HashWithIndifferentAccess < Hash
                  def initialize(hash = {})
                    super()
                    hash.each { |k, v| self[k.to_s] = v }
                  end
                  def [](key); super(key.to_s); end
                end
              end
              class MiniOptions
                attr_reader :assigns, :non_assigned_required
                def initialize(hash_options, defaults)
                  @assigns = {}
                  @non_assigned_required = hash_options.values.dup
        """),
        file_suffix="\n    end\n  end\nend\n",
        support_upstream_paths=(),
        harness_files=(
            (
                "test_regression.rb",
                textwrap.dedent("""\
                    require_relative 'options_slice'
                    opt_obj = Object.new
                    opts = Thor::MiniOptions.new({foo: opt_obj}, {"foo" => "bar"})
                    puts "TRACE: remaining_required=#{opts.non_assigned_required.size}"
                    if opts.non_assigned_required.size != 0
                      puts "BUGGY_ACTUAL=remaining_required=#{opts.non_assigned_required.size}"
                      exit 1
                    end
                    puts "REGRESSION_PASS"
                """),
            ),
            (
                "test_followup.rb",
                textwrap.dedent("""\
                    require_relative 'options_slice'
                    o1 = Object.new
                    o2 = Object.new
                    opts = Thor::MiniOptions.new({a: o1, b: o2}, {"a" => 1})
                    raise "a not assigned" unless opts.assigns["a"] == 1
                    raise "wrong remaining" unless opts.non_assigned_required == [o2]
                    puts "FOLLOWUP_PASS"
                """),
            ),
        ),
        regression_cmd=("ruby", "test_regression.rb"),
        followup_cmd=("ruby", "test_followup.rb"),
        intended_behavior="remaining_required=0 when string-keyed default matches symbol-keyed required option",
        fault_mechanism="Looks up `hash_options[key]` directly with a String default key against a Symbol-keyed `hash_options` hash, returning nil and failing to remove the option from `@non_assigned_required`.",
    ),
    CommitSpec46A(
        pair_num=22,
        split="eval",
        language="rust",
        oss_repo="unicode-rs/unicode-segmentation",
        fixed_commit="afe6c8e63f627b09b0cb26801fc9c934d06e41d6",
        upstream_path="src/word.rs",
        local_filename="word_state_slice.rs",
        slice_start="            if prev_zwj && is_emoji(ch) {",
        slice_end="            // Don't use `continue` in this match",
        file_prefix=textwrap.dedent("""\
            #[derive(Clone, Copy, PartialEq, Eq, Debug)]
            pub enum FormatExtendType { AcceptAny, AcceptAnyLetter, AcceptNone, RequireLetter, RequireHLetter, RequireNumeric }
            #[derive(Clone, Copy, PartialEq, Eq, Debug)]
            pub enum State { Letter, Emoji, FormatExtend(FormatExtendType) }
            pub mod wd {
                #[allow(non_camel_case_types)]
                #[derive(Clone, Copy, PartialEq, Eq, Debug)]
                pub enum WordCat { WC_ALetter, WC_Other }
                pub use self::WordCat::*;
            }
            pub fn step_zwj_emoji(mut state: State, prev_zwj: bool, ch: char, cat: wd::WordCat) -> (State, bool) {
                use State::*;
                use FormatExtendType::*;
                let is_emoji = |c: char| c == '\\u{24C2}' || c == '\\u{1F600}';
                let mut steps = 0;
                loop {
                    if steps > 0 { break; }
                    steps += 1;
        """),
        file_suffix="\n                break;\n            }\n            (state, steps > 0)\n        }\n",
        support_upstream_paths=(),
        harness_files=(
            (
                "test_regression.rs",
                textwrap.dedent("""\
                    mod word_state_slice;
                    use word_state_slice::*;
                    fn main() {
                        // U+24C2 (Ⓜ) is both Extended_Pictographic AND Word_Break=ALetter
                        let (st, _) = step_zwj_emoji(State::FormatExtend(FormatExtendType::RequireLetter), true, '\\u{24C2}', wd::WC_ALetter);
                        println!("TRACE: next_state={:?}", st);
                        if st != State::Letter {
                            println!("BUGGY_ACTUAL=state={:?}", st);
                            std::process::exit(1);
                        }
                        println!("REGRESSION_PASS");
                    }
                """),
            ),
            (
                "test_followup.rs",
                textwrap.dedent("""\
                    mod word_state_slice;
                    use word_state_slice::*;
                    fn main() {
                        // Regular non-ALetter emoji after RequireLetter must NOT become Letter
                        let (st1, _) = step_zwj_emoji(State::FormatExtend(FormatExtendType::RequireLetter), true, '\\u{1F600}', wd::WC_Other);
                        assert_eq!(st1, State::FormatExtend(FormatExtendType::RequireLetter));
                        // Regular emoji after Emoji stays Emoji
                        let (st2, _) = step_zwj_emoji(State::Emoji, true, '\\u{1F600}', wd::WC_Other);
                        assert_eq!(st2, State::Emoji);
                        println!("FOLLOWUP_PASS");
                    }
                """),
            ),
        ),
        regression_cmd=("bash", "-c", "rustc test_regression.rs -o reg_bin && ./reg_bin"),
        followup_cmd=("bash", "-c", "rustc test_followup.rs -o fup_bin && ./fup_bin"),
        intended_behavior="state=Letter",
        fault_mechanism="Breaks out unconditionally on `FormatExtend(RequireLetter)` for all emojis after ZWJ, ignoring Extended_Pictographic characters that also have `Word_Break = ALetter` (e.g. U+24C2).",
    ),

    # ==================== C / C++ (2 train + 1 eval = 3) ====================
    CommitSpec46A(
        pair_num=23,
        split="train",
        language="c",
        oss_repo="sheredom/json.h",
        fixed_commit="43ea350f6a692ce91dd9aaa05fc2dac8a80b3759",
        upstream_path="json.h",
        local_filename="json.h",
        slice_start=None,
        slice_end=None,
        file_prefix="",
        file_suffix="",
        support_upstream_paths=(),
        harness_files=(
            (
                "test_regression.c",
                textwrap.dedent("""\
                    #include <stdio.h>
                    #include <stdlib.h>
                    #include <string.h>
                    #include <signal.h>
                    #include <unistd.h>
                    #include "json.h"

                    static void on_segv(int sig) {
                        (void)sig;
                        printf("BUGGY_ACTUAL=SIGSEGV_null_allocation_deref\\n");
                        fflush(stdout);
                        _exit(11);
                    }
                    static void *failing_alloc(void *user_data, size_t size) {
                        (void)user_data; (void)size;
                        return NULL;
                    }
                    int main(void) {
                        signal(SIGSEGV, on_segv);
                        const char *src = "{\\"a\\": 123}";
                        struct json_value_s *root = json_parse(src, strlen(src));
                        if (!root) return 2;
                        struct json_value_s *ext = json_extract_value_ex(root, failing_alloc, NULL);
                        printf("TRACE: ext=%p\\n", (void*)ext);
                        free(root);
                        if (ext != NULL) {
                            printf("BUGGY_ACTUAL=non_null_return\\n");
                            return 1;
                        }
                        printf("REGRESSION_PASS\\n");
                        return 0;
                    }
                """),
            ),
            (
                "test_followup.c",
                textwrap.dedent("""\
                    #include <stdio.h>
                    #include <stdlib.h>
                    #include <string.h>
                    #include "json.h"
                    int main(void) {
                        const char *src = "{\\"k\\": [1, 2, 3]}";
                        struct json_value_s *root = json_parse(src, strlen(src));
                        if (!root) return 1;
                        struct json_value_s *ext = json_extract_value(root);
                        free(root);
                        if (!ext || ext->type != json_type_object) return 2;
                        free(ext);
                        printf("FOLLOWUP_PASS\\n");
                        return 0;
                    }
                """),
            ),
        ),
        regression_cmd=("bash", "-c", "gcc -O1 test_regression.c -o reg_bin && ./reg_bin"),
        followup_cmd=("bash", "-c", "gcc -O1 test_followup.c -o fup_bin && ./fup_bin"),
        intended_behavior="json_extract_value_ex returns NULL cleanly when allocator fails",
        fault_mechanism="json_extract_value_ex dereferences `allocation` without checking `if (json_null == allocation) return json_null;`, causing SIGSEGV on allocation failure.",
    ),
    CommitSpec46A(
        pair_num=24,
        split="train",
        language="php",
        oss_repo="thephpleague/csv",
        fixed_commit="3e67b1c979b3a62707e17b464d1a6bd7286be313",
        upstream_path="src/Query/Row.php",
        local_filename="Row.php",
        slice_start=None,
        slice_end=None,
        file_prefix="",
        file_suffix="",
        support_upstream_paths=(
            ("src/UnableToProcessCsv.php", "UnableToProcessCsv.php"),
            ("src/Exception.php", "Exception.php"),
            ("src/Query/QueryException.php", "QueryException.php"),
        ),
        harness_files=(
            (
                "test_regression.php",
                textwrap.dedent("""\
                    <?php
                    require_once 'UnableToProcessCsv.php';
                    require_once 'Exception.php';
                    require_once 'QueryException.php';
                    require_once 'Row.php';
                    $record = ['City' => 'Paris', 'Country' => 'France', 'Code' => 'FR'];
                    $row = League\\Csv\\Query\\Row::from($record);
                    try {
                        $out = $row->select(0, 'Country');
                        echo "TRACE: selected=" . json_encode($out) . "\\n";
                        if ($out !== [0 => 'Paris', 'Country' => 'France']) {
                            echo "BUGGY_ACTUAL=wrong_select:" . json_encode($out) . "\\n";
                            exit(1);
                        }
                        echo "REGRESSION_PASS\\n";
                    } catch (Throwable $e) {
                        echo "BUGGY_ACTUAL=" . get_class($e) . ": " . $e->getMessage() . "\\n";
                        exit(1);
                    }
                """),
            ),
            (
                "test_followup.php",
                textwrap.dedent("""\
                    <?php
                    require_once 'UnableToProcessCsv.php';
                    require_once 'Exception.php';
                    require_once 'QueryException.php';
                    require_once 'Row.php';
                    $record = ['City' => 'Tokyo', 'Country' => 'Japan', 'Code' => 'JP'];
                    $row = League\\Csv\\Query\\Row::from($record);
                    $out = $row->select(-1, 'City', 1);
                    if ($out !== [-1 => 'JP', 'City' => 'Tokyo', 1 => 'Japan']) exit(1);
                    echo "FOLLOWUP_PASS\\n";
                """),
            ),
        ),
        regression_cmd=("php", "test_regression.php"),
        followup_cmd=("php", "test_followup.php"),
        intended_behavior="select(0, 'Country') returns [0=>'Paris', 'Country'=>'France']",
        fault_mechanism="Overwrites `$row = $arrValues` in-place when resolving an integer column offset on an associative array, destroying string keys for any subsequent column name lookup.",
    ),
    CommitSpec46A(
        pair_num=25,
        split="eval",
        language="cpp",
        oss_repo="martinmoene/expected-lite",
        fixed_commit="6ea9ca0741c5ca0279798e7c39b4a3debbed450b",
        upstream_path="include/nonstd/expected.hpp",
        local_filename="expected.hpp",
        slice_start=None,
        slice_end=None,
        file_prefix="",
        file_suffix="",
        support_upstream_paths=(),
        harness_files=(
            (
                "test_regression.cpp",
                textwrap.dedent("""\
                    #define nsel_CONFIG_SELECT_EXPECTED nsel_EXPECTED_NONSTD
                    #include <iostream>
                    #include <vector>
                    #include "expected.hpp"
                    int main() {
                        nonstd::expected<std::vector<int>, int> e(std::vector<int>{1, 2, 3});
                        auto r = e.transform([](const std::vector<int>& v) { return (int)v.size(); });
                        std::cout << "TRACE: size=" << r.value() << "\\n";
                        if (r.value() != 3) return 1;
                        std::cout << "REGRESSION_PASS\\n";
                        return 0;
                    }
                """),
            ),
            (
                "test_followup.cpp",
                textwrap.dedent("""\
                    #define nsel_CONFIG_SELECT_EXPECTED nsel_EXPECTED_NONSTD
                    #include <iostream>
                    #include "expected.hpp"
                    int main() {
                        nonstd::expected<int, int> ok(21);
                        auto r1 = ok.transform([](int x) { return x * 2; });
                        nonstd::expected<int, int> err(nonstd::make_unexpected(7));
                        auto r2 = err.transform([](int x) { return x * 2; });
                        if (!r1 || r1.value() != 42 || r2 || r2.error() != 7) return 1;
                        std::cout << "FOLLOWUP_PASS\\n";
                        return 0;
                    }
                """),
            ),
        ),
        regression_cmd=("bash", "-c", "g++ -std=c++20 -I. test_regression.cpp -o reg_bin 2>&1 && ./reg_bin || { echo 'BUGGY_ACTUAL=compile_error_ambiguous_invoke_ADL'; exit 1; }"),
        followup_cmd=("bash", "-c", "g++ -std=c++20 -I. test_followup.cpp -o fup_bin && ./fup_bin"),
        intended_behavior="compiles and transforms expected<std::vector<int>, int> returning 3",
        fault_mechanism="Unqualified `invoke(...)` inside `transform_invoke_result_t` triggers C++20 ADL ambiguity with `std::invoke` when transforming `std::vector`.",
    ),

    # ==================== RUBY (2 train = 2) ====================
    CommitSpec46A(
        pair_num=26,
        split="train",
        language="ruby",
        oss_repo="mojombo/chronic",
        fixed_commit="86db388a71bc8f5c9e8b861d75e23df4abac26b6",
        upstream_path="lib/chronic/date.rb",
        local_filename="date.rb",
        slice_start=None,
        slice_end=None,
        file_prefix="",
        file_suffix="",
        support_upstream_paths=(),
        harness_files=(
            (
                "test_regression.rb",
                textwrap.dedent("""\
                    require_relative 'date'
                    got = Chronic::Date.could_be_year?(0, 2)
                    puts "TRACE: could_be_year?(0, 2)=#{got}"
                    unless got == true
                      puts "BUGGY_ACTUAL=could_be_year_00=#{got}"
                      exit 1
                    end
                    puts "REGRESSION_PASS"
                """),
            ),
            (
                "test_followup.rb",
                textwrap.dedent("""\
                    require_relative 'date'
                    raise "bad 2024" unless Chronic::Date.could_be_year?(2024, 4) == true
                    raise "bad 99" unless Chronic::Date.could_be_year?(99, 2) == true
                    raise "bad -1" unless Chronic::Date.could_be_year?(-1, 2) == false
                    raise "bad width" unless Chronic::Date.could_be_year?(2024, 3) == false
                    puts "FOLLOWUP_PASS"
                """),
            ),
        ),
        regression_cmd=("ruby", "test_regression.rb"),
        followup_cmd=("ruby", "test_followup.rb"),
        intended_behavior="could_be_year_00=true",
        fault_mechanism="Checks `year >= 1` instead of `year >= 0`, rejecting 2-digit year `00` (representing year 2000).",
    ),
    CommitSpec46A(
        pair_num=27,
        split="train",
        language="ruby",
        oss_repo="seattlerb/minitest",
        fixed_commit="4f8b722a08ce19df32c56930cc27eaf12f0c23e3",
        upstream_path="lib/minitest/bisect.rb",
        local_filename="bisect_re_slice.rb",
        slice_start="  def build_re bad",
        slice_end="  ############################################################\n  # Server Methods:",
        file_prefix="class MiniBisect\n",
        file_suffix="end\n",
        support_upstream_paths=(),
        harness_files=(
            (
                "test_regression.rb",
                textwrap.dedent("""\
                    require_relative 'bisect_re_slice'
                    b = MiniBisect.new
                    begin
                      pat = b.build_re(['FooTest#test_trailing\\\\'])
                      re = Regexp.new(pat[1..-2])
                      puts "TRACE: pat=#{pat} match_literal=#{re.match?('FooTest#test_trailing\\\\')}"
                      unless re.match?('FooTest#test_trailing\\\\')
                        puts "BUGGY_ACTUAL=regex_failed_to_match_literal_backslash"
                        exit 1
                      end
                    rescue RegexpError, ArgumentError => e
                      puts "TRACE: raised #{e.class}: #{e.message}"
                      puts "BUGGY_ACTUAL=#{e.class}_unescaped_backslash"
                      exit 1
                    end
                    pat2 = b.build_re(['FooTest#test_1.2*3'])
                    re2 = Regexp.new(pat2[1..-2])
                    if re2.match?('FooTest#test_1X2223')
                      puts "BUGGY_ACTUAL=unescaped_dot_and_star_matched_wrong_test"
                      exit 1
                    end
                    puts "REGRESSION_PASS"
                """),
            ),
            (
                "test_followup.rb",
                textwrap.dedent("""\
                    require_relative 'bisect_re_slice'
                    b = MiniBisect.new
                    pat = b.build_re(['AlphaTest#test_one', 'AlphaTest#test_two?', 'BetaTest#test_(ok)'])
                    re = Regexp.new(pat[1..-2])
                    raise "no match one" unless re.match?('AlphaTest#test_one')
                    raise "no match two?" unless re.match?('AlphaTest#test_two?')
                    raise "wrong match two" if re.match?('AlphaTest#test_tw')
                    raise "no match beta" unless re.match?('BetaTest#test_(ok)')
                    puts "FOLLOWUP_PASS"
                """),
            ),
        ),
        regression_cmd=("ruby", "test_regression.rb"),
        followup_cmd=("ruby", "test_followup.rb"),
        intended_behavior="escapes all regex metacharacters including backslash, dot, and asterisk via Regexp.escape",
        fault_mechanism="Custom `re_escape` helper only escapes a hand-rolled subset of punctuation and omits regex metacharacters such as `\\`, `.`, `*`, `^`, `$`, causing RegexpError or over-broad test matching instead of using `Regexp.escape`.",
    ),

    # ==================== PHP (1 train + 1 eval = 2) ====================
    CommitSpec46A(
        pair_num=28,
        split="train",
        language="php",
        oss_repo="webmozarts/assert",
        fixed_commit="0cdb862a4dc83a541feba7668ca5be12ba234005",
        upstream_path="src/Assert.php",
        local_filename="assert_uuid_slice.php",
        slice_start="    public static function uuid(",
        slice_end="    /**\n     * @template T as callable",
        file_prefix=textwrap.dedent("""\
            <?php
            class MiniAssert {
                public static function string($v, $m = '') { if (!is_string($v)) throw new InvalidArgumentException("not string"); }
                protected static function resolveMessage($m) { return $m; }
                protected static function valueToString($v) { return is_string($v) ? '"' . $v . '"' : var_export($v, true); }
                protected static function reportInvalidArgument($m) { throw new InvalidArgumentException($m); }
        """),
        file_suffix="\n}\n",
        support_upstream_paths=(),
        harness_files=(
            (
                "test_regression.php",
                textwrap.dedent("""\
                    <?php
                    require_once 'assert_uuid_slice.php';
                    $bad = '{12345678-1234-1234-1234-123456789abc'; // unmatched opening brace!
                    try {
                        $out = MiniAssert::uuid($bad);
                        echo "TRACE: accepted=" . $out . "\\n";
                        echo "BUGGY_ACTUAL=accepted_unmatched_brace_uuid\\n";
                        exit(1);
                    } catch (InvalidArgumentException $e) {
                        echo "TRACE: rejected=" . $e->getMessage() . "\\n";
                        echo "REGRESSION_PASS\\n";
                    }
                """),
            ),
            (
                "test_followup.php",
                textwrap.dedent("""\
                    <?php
                    require_once 'assert_uuid_slice.php';
                    $good1 = '12345678-1234-1234-1234-123456789abc';
                    $good2 = '{12345678-1234-1234-1234-123456789abc}';
                    $good3 = 'urn:uuid:00000000-0000-0000-0000-000000000000';
                    if (MiniAssert::uuid($good1) !== $good1) exit(1);
                    if (MiniAssert::uuid($good2) !== $good2) exit(1);
                    if (MiniAssert::uuid($good3) !== $good3) exit(1);
                    $failed = false;
                    try { MiniAssert::uuid('1234{5678-1234-1234-1234-123456789abc'); } catch (InvalidArgumentException $e) { $failed = true; }
                    if (!$failed) exit(2);
                    echo "FOLLOWUP_PASS\\n";
                """),
            ),
        ),
        regression_cmd=("php", "test_regression.php"),
        followup_cmd=("php", "test_followup.php"),
        intended_behavior="rejects malformed UUID with unmatched '{' brace",
        fault_mechanism="Blindly strips all occurrences of 'urn:', 'uuid:', '{', '}' via str_replace before regex matching, accepting unmatched braces or embedded prefixes.",
    ),
    CommitSpec46A(
        pair_num=29,
        split="eval",
        language="php",
        oss_repo="ramsey/uuid",
        fixed_commit="aebb71c3bf980482a21ed37a13a51bd20a019be7",
        upstream_path="src/Generator/DefaultNameGenerator.php",
        local_filename="DefaultNameGenerator.php",
        slice_start=None,
        slice_end=None,
        file_prefix="",
        file_suffix="",
        support_upstream_paths=(),
        harness_files=(
            (
                "stubs.php",
                textwrap.dedent("""\
                    <?php
                    declare(strict_types=1);
                    namespace Ramsey\\Uuid {
                        interface UuidInterface { public function getBytes(): string; }
                    }
                    namespace Ramsey\\Uuid\\Guid {
                        use Ramsey\\Uuid\\UuidInterface;
                        class Guid implements UuidInterface {
                            public function __construct(private string $bytes) {}
                            public function getBytes(): string { return $this->bytes; }
                        }
                    }
                    namespace Ramsey\\Uuid\\Exception {
                        class NameException extends \\RuntimeException {}
                    }
                    namespace Ramsey\\Uuid\\Generator {
                        use Ramsey\\Uuid\\UuidInterface;
                        interface NameGeneratorInterface {
                            public function generate(UuidInterface $ns, string $name, string $hashAlgorithm): string;
                        }
                    }
                """),
            ),
            (
                "test_regression.php",
                textwrap.dedent("""\
                    <?php
                    declare(strict_types=1);
                    require_once 'stubs.php';
                    require_once 'DefaultNameGenerator.php';
                    $leBytes = "\\x78\\x56\\x34\\x12\\xbc\\x9a\\xf0\\xde\\x11\\x22\\x33\\x44\\x55\\x66\\x77\\x88";
                    $beBytes = "\\x12\\x34\\x56\\x78\\x9a\\xbc\\xde\\xf0\\x11\\x22\\x33\\x44\\x55\\x66\\x77\\x88";
                    $guid = new Ramsey\\Uuid\\Guid\\Guid($leBytes);
                    $gen = new Ramsey\\Uuid\\Generator\\DefaultNameGenerator();
                    $got = bin2hex($gen->generate($guid, 'example.org', 'sha1'));
                    $exp = hash('sha1', $beBytes . 'example.org');
                    echo "TRACE: got=" . substr($got, 0, 16) . " exp=" . substr($exp, 0, 16) . "\\n";
                    if ($got !== $exp) {
                        echo "BUGGY_ACTUAL=guid_little_endian_hash_prefix=" . substr($got, 0, 12) . "\\n";
                        exit(1);
                    }
                    echo "REGRESSION_PASS\\n";
                """),
            ),
            (
                "test_followup.php",
                textwrap.dedent("""\
                    <?php
                    declare(strict_types=1);
                    require_once 'stubs.php';
                    require_once 'DefaultNameGenerator.php';
                    class PlainUuid implements Ramsey\\Uuid\\UuidInterface {
                        public function __construct(private string $bytes) {}
                        public function getBytes(): string { return $this->bytes; }
                    }
                    $raw = "\\x12\\x34\\x56\\x78\\x9a\\xbc\\xde\\xf0\\x11\\x22\\x33\\x44\\x55\\x66\\x77\\x88";
                    $gen = new Ramsey\\Uuid\\Generator\\DefaultNameGenerator();
                    if (bin2hex($gen->generate(new PlainUuid($raw), 'hello', 'md5')) !== hash('md5', $raw . 'hello')) exit(1);
                    $caught = false;
                    try { $gen->generate(new PlainUuid($raw), 'hello', 'not-a-real-algo'); }
                    catch (Ramsey\\Uuid\\Exception\\NameException $e) { $caught = true; }
                    if (!$caught) exit(2);
                    echo "FOLLOWUP_PASS\\n";
                """),
            ),
        ),
        regression_cmd=("php", "test_regression.php"),
        followup_cmd=("php", "test_followup.php"),
        intended_behavior="converts Guid little-endian first 3 fields to network byte order before hashing",
        fault_mechanism="Hashes `$ns->getBytes() . $name` directly without reordering the little-endian first 8 bytes when `$ns instanceof Guid`, producing wrong UUIDv3/UUIDv5 digests for GUID namespaces.",
    ),

    # ==================== SHELL (1 train = 1) ====================
    CommitSpec46A(
        pair_num=30,
        split="train",
        language="shell",
        oss_repo="sstephenson/bats",
        fixed_commit="03c6ab4c0f6c389f57d9db0ebdebbd53435dcb0d",
        upstream_path="libexec/bats-exec-test",
        local_filename="bats_stacktrace.sh",
        slice_start="bats_print_stack_trace() {",
        slice_end="bats_frame_line() {",
        file_prefix="#!/usr/bin/env bash\n",
        file_suffix="",
        support_upstream_paths=(),
        harness_files=(
            (
                "sample_test.sh",
                "#!/bin/bash\n    \t  false_cmd arg1\n",
            ),
            (
                "test_regression.sh",
                textwrap.dedent("""\
                    #!/usr/bin/env bash
                    set -euo pipefail
                    source ./bats_stacktrace.sh
                    sed() { command sed --posix "$@"; }
                    bats_frame_function() { echo "test_case"; }
                    BATS_STACK_TRACE=("1:2:sample_test.sh")
                    BATS_TEST_FILENAME="sample_test.sh"
                    BATS_LINE_NUMBER=2
                    BATS_TEST_NAME="test_case"
                    out="$(bats_print_stack_trace)"
                    echo "TRACE: $out"
                    if ! printf '%s\\n' "$out" | grep -Fq "\\`false_cmd arg1' failed"; then
                        echo "BUGGY_ACTUAL=posix_sed_failed_to_strip_leading_indent"
                        exit 1
                    fi
                    echo "REGRESSION_PASS"
                """),
            ),
            (
                "test_followup.sh",
                textwrap.dedent("""\
                    #!/usr/bin/env bash
                    set -euo pipefail
                    source ./bats_stacktrace.sh
                    sed() { command sed --posix "$@"; }
                    bats_frame_function() { echo "my_test"; }
                    printf '#!/bin/bash\\n\\t  echo ok\\n' > fup.sh
                    BATS_STACK_TRACE=("1:2:fup.sh")
                    BATS_TEST_FILENAME="fup.sh"
                    BATS_LINE_NUMBER=2
                    BATS_TEST_NAME="my_test"
                    out="$(bats_print_stack_trace)"
                    printf '%s\\n' "$out" | grep -Fq "\\`echo ok' failed"
                    echo "FOLLOWUP_PASS"
                """),
            ),
        ),
        regression_cmd=("bash", "test_regression.sh"),
        followup_cmd=("bash", "test_followup.sh"),
        intended_behavior="strips leading spaces/tabs under POSIX sed returning 'false_cmd arg1'",
        fault_mechanism="Uses GNU-only `\\+` and `\\t` escapes inside POSIX `sed` basic regex (`^[ \\t]\\+`), failing to strip indentation under strict POSIX `sed`.",
    ),
]


# ---------------------------------------------------------------------------
# Minimal hunk extraction & patch application helpers for Track 46A
# ---------------------------------------------------------------------------

def _extract_minimal_edit_hunk(
    buggy_src: str,
    fixed_src: str,
    *,
    context_lines: int = 3,
) -> tuple[str, str, str, str]:
    """Return (old_block, new_block, buggy_window, fixed_window) around the exact changed lines."""
    a_lines = buggy_src.splitlines(keepends=True)
    b_lines = fixed_src.splitlines(keepends=True)
    import difflib
    sm = difflib.SequenceMatcher(None, a_lines, b_lines, autojunk=False)
    opcodes = [op for op in sm.get_opcodes() if op[0] != "equal"]
    if not opcodes:
        raise ValueError("buggy_src and fixed_src are identical!")

    a0 = max(0, opcodes[0][1] - context_lines)
    a1 = min(len(a_lines), opcodes[-1][2] + context_lines)
    b0 = max(0, opcodes[0][3] - context_lines)
    b1 = min(len(b_lines), opcodes[-1][4] + context_lines)

    old_block = "".join(a_lines[a0:a1])
    new_block = "".join(b_lines[b0:b1])

    # Expand context if old_block appears more than once in buggy_src
    extra = context_lines
    while buggy_src.count(old_block) != 1 and extra < 30:
        extra += 4
        a0 = max(0, opcodes[0][1] - extra)
        a1 = min(len(a_lines), opcodes[-1][2] + extra)
        b0 = max(0, opcodes[0][3] - extra)
        b1 = min(len(b_lines), opcodes[-1][4] + extra)
        old_block = "".join(a_lines[a0:a1])
        new_block = "".join(b_lines[b0:b1])

    if buggy_src.count(old_block) != 1:
        # Fallback to full file if tiny
        old_block = buggy_src
        new_block = fixed_src

    # Build a clean ~80-line readable context window for prompts & teacher reference
    if len(buggy_src) <= 6500:
        buggy_window = buggy_src
        fixed_window = fixed_src
    else:
        w_a0 = max(0, opcodes[0][1] - 45)
        w_a1 = min(len(a_lines), opcodes[-1][2] + 45)
        w_b0 = max(0, opcodes[0][3] - 45)
        w_b1 = min(len(b_lines), opcodes[-1][4] + 45)
        buggy_window = f"// Lines {w_a0 + 1}..{w_a1} of {len(a_lines)}\n" + "".join(a_lines[w_a0:w_a1])
        fixed_window = f"// Lines {w_b0 + 1}..{w_b1} of {len(b_lines)}\n" + "".join(b_lines[w_b0:w_b1])

    return old_block, new_block, buggy_window, fixed_window


def _apply_repair_prediction(
    base_buggy_files: dict[str, bytes],
    pred_obj: dict[str, Any],
) -> tuple[dict[str, bytes] | None, str]:
    out = dict(base_buggy_files)
    patched = pred_obj.get("patched_files")
    edits = pred_obj.get("patch_edits")

    if isinstance(edits, list) and edits:
        applied = 0
        for ed in edits:
            if not isinstance(ed, dict):
                return None, "patch_edit_not_dict"
            fname = str(ed.get("file") or "")
            old_t = str(ed.get("old_text") or "")
            new_t = str(ed.get("new_text") or "")
            if fname not in out:
                return None, f"unknown_target_file:{fname}"
            cur = out[fname].decode("utf-8", errors="replace")
            if not old_t or old_t not in cur:
                return None, f"old_text_not_found_in:{fname}"
            out[fname] = cur.replace(old_t, new_t, 1).encode("utf-8")
            applied += 1
        if applied == 0:
            return None, "no_edits_applied"
        return out, ""

    if isinstance(patched, dict) and patched:
        for fname, content in patched.items():
            if not isinstance(content, str):
                return None, f"patched_content_not_str:{fname}"
            out[str(fname)] = content.encode("utf-8")
        return out, ""

    return None, "missing_patch_edits_or_patched_files"


def _build_one_pair(spec: CommitSpec46A, run_tmpdir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    repo_dir, _head = ensure_repo_cloned_in(
        run_tmpdir,
        spec.oss_repo,
        depth=spec.clone_depth,
        no_checkout=True,
    )
    buggy_sha = ensure_commit_present(repo_dir, spec.fixed_commit)
    full_fixed_sha = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", spec.fixed_commit],
        env=base_env(),
        text=True,
        timeout=15,
    ).strip()
    lic = detect_repo_license(repo_dir, full_fixed_sha)

    buggy_src = _extract_verbatim_source(
        repo_dir,
        buggy_sha,
        spec.upstream_path,
        spec.slice_start,
        spec.slice_end,
        spec.file_prefix,
        spec.file_suffix,
    )
    fixed_src = _extract_verbatim_source(
        repo_dir,
        full_fixed_sha,
        spec.upstream_path,
        spec.slice_start,
        spec.slice_end,
        spec.file_prefix,
        spec.file_suffix,
    )
    if buggy_src == fixed_src:
        raise RuntimeError(f"{spec.oss_repo}@{spec.fixed_commit}: buggy_src == fixed_src!")

    support_files: dict[str, bytes] = {}
    for up_p, loc_p in spec.support_upstream_paths:
        support_files[loc_p] = git_show_text(repo_dir, full_fixed_sha, up_p).encode("utf-8")
    for loc_p, content in spec.harness_files:
        support_files[loc_p] = content.encode("utf-8")

    buggy_sandbox = dict(support_files)
    buggy_sandbox[spec.local_filename] = buggy_src.encode("utf-8")
    fixed_sandbox = dict(support_files)
    fixed_sandbox[spec.local_filename] = fixed_src.encode("utf-8")

    # 4-PART LIVE VERIFICATION!
    # 1. Buggy rev MUST FAIL upstream regression test
    bug_reg = _run_cmd_in_sandbox(buggy_sandbox, list(spec.regression_cmd))
    if bug_reg["returncode"] == 0:
        raise RuntimeError(
            f"46A {spec.oss_repo}: buggy_rev UNEXPECTEDLY PASSED regression test! stdout={bug_reg['stdout'][:250]}"
        )
    # 2. Fixed rev MUST PASS upstream regression test
    fix_reg = _run_cmd_in_sandbox(fixed_sandbox, list(spec.regression_cmd))
    if fix_reg["returncode"] != 0:
        raise RuntimeError(
            f"46A {spec.oss_repo}: fixed_rev FAILED regression test! rc={fix_reg['returncode']} "
            f"stdout={fix_reg['stdout'][:250]} stderr={fix_reg['stderr'][:250]}"
        )
    # 3. Fixed rev MUST PASS independent follow-up test
    fix_fup = _run_cmd_in_sandbox(fixed_sandbox, list(spec.followup_cmd))
    if fix_fup["returncode"] != 0:
        raise RuntimeError(
            f"46A {spec.oss_repo}: fixed_rev FAILED follow-up test! rc={fix_fup['returncode']} "
            f"stdout={fix_fup['stdout'][:250]} stderr={fix_fup['stderr'][:250]}"
        )

    actual_token = _extract_actual_token(bug_reg["stdout"], bug_reg["stderr"])
    old_block, new_block, buggy_window, fixed_window = _extract_minimal_edit_hunk(buggy_src, fixed_src)
    root_cause_diff = make_unified_diff({spec.local_filename: buggy_src}, {spec.local_filename: fixed_src})
    if not root_cause_diff:
        raise RuntimeError(f"46A {spec.oss_repo}: empty unified diff!")

    buggy_trace = (
        f"[wave46a:{spec.language}:buggy_rev={buggy_sha[:10]}] cmd={' '.join(spec.regression_cmd)}\n"
        f"exit_code={bug_reg['returncode']}\n"
        f"stdout:\n{bug_reg['stdout'].strip()[:700]}\n"
        f"stderr:\n{bug_reg['stderr'].strip()[:500]}"
    ).strip()
    clean_trace = (
        f"[wave46a:{spec.language}:fixed_rev={full_fixed_sha[:10]}] regression_rc=0 followup_rc=0\n"
        f"regression_stdout: {fix_reg['stdout'].strip()[:500]}\n"
        f"followup_stdout: {fix_fup['stdout'].strip()[:400]}"
    ).strip()

    # Format test code preview for prompt
    reg_test_preview = ""
    for loc_p, content in spec.harness_files:
        if "reg" in loc_p.lower():
            reg_test_preview = f"### Regression Test (`{loc_p}`)\n```{spec.language}\n{content.strip()}\n```"
            break

    pair_id = f"wave46a_pair_{spec.pair_num:02d}_{spec.oss_repo.replace('/', '_')}"
    family = f"oss_bugfix_{spec.language}"

    common_meta = {
        "oss_repo": spec.oss_repo,
        "oss_commit": full_fixed_sha,
        "fixed_commit": full_fixed_sha,
        "buggy_commit": buggy_sha,
        "oss_license": lic,
        "oss_subpath": spec.upstream_path,
        "local_filename": spec.local_filename,
        "pair_id": pair_id,
    }

    # --- BRANCH A: faithful_buggy_exec (NO clean_reference_implementation hint!) ---
    user_a = (
        f"### Real OSS Buggy Code ({spec.oss_repo} @ `{buggy_sha[:10]}`, `{spec.upstream_path}`)\n"
        f"```{spec.language}\n{buggy_window.strip()}\n```\n\n"
        f"{reg_test_preview}\n\n"
        f"Command: `{' '.join(spec.regression_cmd)}`\n\n"
        "IMPORTANT: Do NOT fix the code and do NOT assume programmer intent! "
        "Trace the buggy code FAITHFULLY as written and emit the exact failing outcome JSON."
    )
    gold_a = {
        "buggy_fails": True,
        "exit_code": int(bug_reg["returncode"]),
        "actual_behavior": actual_token,
        "intended_behavior": spec.intended_behavior,
        "fault_mechanism": spec.fault_mechanism,
    }
    verifier_a = {
        "kind": VERIFIER_KIND_46A_FAITHFUL,
        "language": spec.language,
        "pair_id": pair_id,
        "buggy_sandbox_gz_b64": encode_files_gz_b64(buggy_sandbox),
        "regression_cmd": list(spec.regression_cmd),
        "expected_buggy_exit_code": int(bug_reg["returncode"]),
        "expected_actual_behavior": actual_token,
        "intended_behavior": spec.intended_behavior,
    }
    row_a = make_base_row(
        task_id=f"wave46a_{spec.split}_{spec.pair_num:02d}_faithful_exec",
        split=spec.split,
        track=TRACK_46A,
        family=family,
        language=spec.language,
        system_prompt=SYSTEM_PROMPT_46A_FAITHFUL,
        user_prompt=user_a,
        gold_obj=gold_a,
        verifier=verifier_a,
        metadata=common_meta,
        pair_id=pair_id,
        variant="faithful_buggy_exec",
        privileged_teacher_hint=None,
        mechanistic_trace=buggy_trace,
    )

    # --- BRANCH B: self_healing_repair (+ OPSD Priority 0 privileged_teacher_hint!) ---
    use_patch_edits = len(buggy_src) > 6500
    if use_patch_edits:
        edit_instruction = (
            'Output a JSON object inside ```json ... ``` with keys `"root_cause_summary"` and '
            '`"patch_edits": [{"file": "<filename>", "old_text": "<exact buggy snippet>", "new_text": "<exact fixed snippet>"}]`.'
        )
        gold_b = {
            "root_cause_summary": spec.fault_mechanism,
            "patch_edits": [
                {
                    "file": spec.local_filename,
                    "old_text": old_block,
                    "new_text": new_block,
                }
            ],
        }
    else:
        edit_instruction = (
            'Output a JSON object inside ```json ... ``` with keys `"root_cause_summary"` and '
            '`"patched_files": {"<filename>": "<complete healed source code>"}`.'
        )
        gold_b = {
            "root_cause_summary": spec.fault_mechanism,
            "patched_files": {spec.local_filename: fixed_src},
        }

    user_b = (
        f"### Buggy OSS Source ({spec.oss_repo} @ `{buggy_sha[:10]}`, `{spec.local_filename}`)\n"
        f"```{spec.language}\n{buggy_window.strip()}\n```\n\n"
        f"{reg_test_preview}\n\n"
        f"### Observed Failing Symptom (`{' '.join(spec.regression_cmd)}`)\n"
        f"```\nexit_code={bug_reg['returncode']}\n{(bug_reg['stdout'] + bug_reg['stderr']).strip()[:750]}\n```\n\n"
        f"Diagnose the root cause and heal `{spec.local_filename}` so BOTH the regression test and follow-up edge cases pass.\n"
        f"{edit_instruction}"
    )
    verifier_b = {
        "kind": VERIFIER_KIND_46A_REPAIR,
        "language": spec.language,
        "pair_id": pair_id,
        "target_file": spec.local_filename,
        "buggy_sandbox_gz_b64": encode_files_gz_b64(buggy_sandbox),
        "regression_cmd": list(spec.regression_cmd),
        "followup_cmd": list(spec.followup_cmd),
    }
    row_b = make_base_row(
        task_id=f"wave46a_{spec.split}_{spec.pair_num:02d}_self_heal",
        split=spec.split,
        track=TRACK_46A,
        family=family,
        language=spec.language,
        system_prompt=SYSTEM_PROMPT_46A_REPAIR,
        user_prompt=user_b,
        gold_obj=gold_b,
        verifier=verifier_b,
        metadata=common_meta,
        pair_id=pair_id,
        variant="self_healing_repair",
        privileged_teacher_hint={
            "clean_reference_implementation": {spec.local_filename: fixed_window},
            "root_cause_diff": root_cause_diff,
            "clean_mechanistic_trace": clean_trace,
        },
    )
    return row_a, row_b


def build_track_46a_rows(
    run_tmpdir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for spec in SPECS_46A:
        try:
            row_a, row_b = _build_one_pair(spec, run_tmpdir)
            if spec.split == "eval":
                eval_rows.extend([row_a, row_b])
            else:
                train_rows.extend([row_a, row_b])
        except Exception as exc:
            errors.append(
                {
                    "task_id": f"46a_{spec.pair_num:02d}_{spec.oss_repo}",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return train_rows, eval_rows, errors


def verify_track_46a_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Authoritative live verifier for Track 46A (both faithful_buggy_exec and self_healing_repair)."""
    v = row.get("verifier") or {}
    kind = str(v.get("kind") or "")
    try:
        raw_txt = get_gold_text(row) if pred_text is None else pred_text
        obj = extract_json_block(raw_txt)
        if not isinstance(obj, dict):
            return {"passed": False, "error": "prediction_not_dict"}
    except Exception as exc:
        return {"passed": False, "error": f"parse_error:{exc}"}

    buggy_sandbox = decode_files_gz_b64(v["buggy_sandbox_gz_b64"])

    if kind == VERIFIER_KIND_46A_FAITHFUL:
        # Re-execute buggy_rev live to confirm actual failing behavior matches prediction!
        live = _run_cmd_in_sandbox(buggy_sandbox, list(v["regression_cmd"]))
        if live["returncode"] == 0:
            return {"passed": False, "error": "buggy_rev_unexpectedly_passed_live"}
        live_actual = _extract_actual_token(live["stdout"], live["stderr"])
        if obj.get("buggy_fails") is not True:
            return {"passed": False, "error": "failed_to_detect_buggy_failure"}
        ec = obj.get("exit_code")
        live_rc = int(live["returncode"])
        if not isinstance(ec, int) or isinstance(ec, bool) or ec == 0:
            return {"passed": False, "error": f"invalid_exit_code:{ec}"}
        if ec != live_rc:
            return {"passed": False, "error": f"exit_code_mismatch:pred={ec}:live={live_rc}"}
        pred_actual = str(obj.get("actual_behavior") or "").strip()
        if pred_actual != live_actual:
            return {
                "passed": False,
                "error": f"actual_behavior_mismatch:pred={pred_actual!r}:live={live_actual!r}",
            }
        fault_mech = str(obj.get("fault_mechanism") or "").strip()
        if len(fault_mech) < 8:
            return {"passed": False, "error": "empty_or_trivial_fault_mechanism"}
        return {"passed": True, "live_actual": live_actual, "live_exit_code": live_rc}

    if kind == VERIFIER_KIND_46A_REPAIR:
        if not str(obj.get("root_cause_summary") or "").strip():
            return {"passed": False, "error": "empty_root_cause_summary"}
        patched_sandbox, err = _apply_repair_prediction(buggy_sandbox, obj)
        if patched_sandbox is None:
            return {"passed": False, "error": err}
        reg = _run_cmd_in_sandbox(patched_sandbox, list(v["regression_cmd"]))
        if reg["returncode"] != 0:
            return {
                "passed": False,
                "error": f"regression_failed:rc={reg['returncode']}:{(reg['stdout'] + reg['stderr']).strip()[:220]}",
            }
        fup = _run_cmd_in_sandbox(patched_sandbox, list(v["followup_cmd"]))
        if fup["returncode"] != 0:
            return {
                "passed": False,
                "error": f"followup_failed:rc={fup['returncode']}:{(fup['stdout'] + fup['stderr']).strip()[:220]}",
            }
        return {"passed": True, "regression_rc": 0, "followup_rc": 0}

    return {"passed": False, "error": f"unknown_46a_kind:{kind}"}


def make_track_46a_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Generate independent domain-specific negatives for both Track 46A branches."""
    v = row["verifier"]
    kind = str(v.get("kind") or "")
    if kind == VERIFIER_KIND_46A_FAITHFUL:
        # Negative 1: Hallucinating programmer intent (claiming buggy code passes!)
        hallucinated = json.dumps(
            {
                "buggy_fails": False,
                "exit_code": 0,
                "actual_behavior": v["intended_behavior"],
                "intended_behavior": v["intended_behavior"],
                "fault_mechanism": "None; code matches programmer intent.",
            },
            indent=2,
        )
        # Negative 2: Wrong actual failing output
        wrong_out = json.dumps(
            {
                "buggy_fails": True,
                "exit_code": 1,
                "actual_behavior": "WRONG_FABRICATED_OUTPUT_TOKEN",
                "intended_behavior": v["intended_behavior"],
                "fault_mechanism": "Guessed wrong behavior.",
            },
            indent=2,
        )
        return {
            "hallucinated_intent_pass": f"```json\n{hallucinated}\n```",
            "wrong_buggy_output": f"```json\n{wrong_out}\n```",
        }

    # Branch B (self_healing_repair):
    # Negative 1: Unhealed original buggy code (proves live that buggy_rev FAILS!)
    buggy_sandbox = decode_files_gz_b64(v["buggy_sandbox_gz_b64"])
    target_f = v["target_file"]
    buggy_src = buggy_sandbox[target_f].decode("utf-8", errors="replace")
    unhealed = json.dumps(
        {
            "root_cause_summary": "No change needed.",
            "patched_files": {target_f: buggy_src},
        },
        indent=2,
    )
    # Negative 2: Broken/corrupted patch
    broken = json.dumps(
        {
            "root_cause_summary": "Corrupt stub.",
            "patched_files": {target_f: "/* broken syntax */ !!!"},
        },
        indent=2,
    )
    return {
        "unhealed_buggy_code": f"```json\n{unhealed}\n```",
        "broken_patch": f"```json\n{broken}\n```",
    }
