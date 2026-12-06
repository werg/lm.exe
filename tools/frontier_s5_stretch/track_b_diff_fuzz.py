"""Track B: Autonomous Differential Fuzzing & Self-Healing Repair Loops (11 Train + 3 Dev).

Every task uses a wholly distinct permissive real-OSS library across Python, JavaScript, C, and Go
with 2 subtle realistic edge-case bugs injected into the upstream source plus a formal ``SPEC.md``.
The buggy codebase is materialized in ``src://`` and ``target_starter_files`` (``dst://``).

The teacher trajectory demonstrates an authentic autonomous differential self-healing loop:
  1. Batched ``repo.read`` of ``src://SPEC.md`` + suspicious source ranges
  2. Authors a targeted differential/property-based fuzzing harness in ``scratch://fuzz.py`` and
     minimal failing counterexample log in ``scratch://bug_report.json`` + ``scratch.mem``
  3. Compacts the exploration window via ``context.handover``
  4. Resumes from ``scratch://bug_report.json``, applies surgical ``old -> new`` repairs to ``dst://``
     plus ``copy_from`` for ``dst://LICENSE``, verifies via ``repo.run_test``, and submits!

Negative control: submitting the un-repaired buggy starter code (with LICENSE copied) MUST fail
hidden edge-case verification in Bubblewrap!
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .common import (
    ensure_oss_repo,
    find_license_text,
    observe_cli_case,
    write_workspace_tar_gz,
)

TRACK_NAME = "autonomous_diff_fuzz_self_heal"


def _apply_mutations(text: str, mutations: list[tuple[str, str]], label: str) -> str:
    cur = text
    for old, new in mutations:
        cnt = cur.count(old)
        if cnt != 1:
            raise RuntimeError(f"{label}: expected 1 occurrence of mutation target, found {cnt}: {old!r}")
        cur = cur.replace(old, new, 1)
    return cur


def _build_track_b_task(
    *,
    task_id: str,
    split: str,
    lineage: str,
    engine_family: str,
    provenance: list[dict[str, str]],
    license_text: str,
    gold_files: dict[str, str],
    bug_file: str,
    mutations: list[tuple[str, str]],
    spec_md: str,
    target_contract: dict[str, Any],
    public_payloads: list[Any],
    private_payloads: list[Any],
    fuzz_script_py: str,
    bug_report_obj: dict[str, Any],
    inspect_ranges: list[dict[str, Any]],
    out_dir: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build a Track B autonomous differential fuzzing & self-healing repair task."""
    buggy_files = dict(gold_files)
    buggy_files[bug_file] = _apply_mutations(gold_files[bug_file], mutations, task_id)

    # Observe gold behavior inside real Bubblewrap
    full_gold = {**gold_files, "LICENSE": license_text}
    def _encode_payload(p: Any) -> bytes:
        if isinstance(p, str):
            return p.encode("utf-8")
        return (json.dumps(p, ensure_ascii=False) + "\n").encode("utf-8")
    public_cases = [
        observe_cli_case(
            full_gold,
            target_contract,
            stdin_bytes=_encode_payload(p),
        )
        for p in public_payloads
    ]
    private_cases = [
        observe_cli_case(
            full_gold,
            target_contract,
            stdin_bytes=_encode_payload(p),
        )
        for p in private_payloads
    ]

    ws_src: dict[str, bytes | str] = {**buggy_files, "SPEC.md": spec_md, "LICENSE": license_text}
    tar_rel = write_workspace_tar_gz(task_id, ws_src, out_dir=out_dir)

    lang = target_contract["language"]
    entry = target_contract["entry"]
    target_edit_files = sorted([bug_file, "LICENSE"])

    row = {
        "id": task_id,
        "task_id": task_id,
        "split": split,
        "track": TRACK_NAME,
        "subtrack": f"B_diff_fuzz_{lang}",
        "operator": "self_healing_repair",
        "engine_family": engine_family,
        "lineage": lineage,
        "source_language": lang,
        "language": lang,
        "oss_repo": provenance[0]["repo"],
        "oss_commit": provenance[0]["revision"],
        "oss_license": provenance[0]["license"],
        "provenance": provenance,
        "bug_count": len(mutations),
        "prompt": (
            f"Autonomous Differential Fuzzing & Self-Healing Repair for `{lineage}` ({lang}).\n"
            f"The real-OSS library in `src://` (pre-staged in `dst://`) contains subtle hidden edge-case bugs "
            f"that violate `src://SPEC.md` while passing basic happy-path smoke inputs. "
            f"Inspect `src://SPEC.md` and `src://{bug_file}` via batched `repo.read`, design a targeted "
            f"differential/property fuzz harness in `scratch://fuzz.py` + minimal counterexample log in "
            f"`scratch://bug_report.json` (and `scratch.mem`), compact via `context.handover`, and apply "
            f"surgical repairs to `dst://{bug_file}` plus `copy_from` `src://LICENSE` -> `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_tar_gz": tar_rel,
            "target_starter_files": buggy_files,
            "target_edit_files": target_edit_files,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": target_contract,
            "streaming_config": {
                "max_slice_bytes": 4096,
                "max_single_read_bytes": 8192,
                "large_artifact_threshold": 65536,
            },
            "public_cases": public_cases,
            "private_cases": private_cases,
        },
    }

    # Build surgical reverse-mutations (buggy -> repaired gold) for repo.edit replace!
    repair_edits: list[dict[str, Any]] = [{"file": "dst://LICENSE", "copy_from": "src://LICENSE"}]
    for orig_gold, injected_bug in mutations:
        repair_edits.append({"file": f"dst://{bug_file}", "old": injected_bug, "new": orig_gold})

    read_reqs = [{"path": "src://SPEC.md", "mode": "file", "maxBytes": 4000}, *inspect_ranges]
    teacher_plan = [
        {
            "tool": "repo.read",
            "args": {"requests": read_reqs},
            "thinking": (
                f"Batch-read `src://SPEC.md` and key regions of `src://{bug_file}` to compare the "
                f"behavioral invariants against the current implementation."
            ),
        },
        {
            "tool": "repo.edit",
            "args": {
                "edits": [
                    {"file": "scratch://fuzz.py", "content": fuzz_script_py},
                    {"file": "scratch://bug_report.json", "json_content": bug_report_obj},
                ]
            },
            "thinking": (
                "Write a targeted differential/property fuzzing harness to `scratch://fuzz.py` and record "
                "the minimal failing edge-case counterexamples and root causes in `scratch://bug_report.json`."
            ),
        },
        {
            "tool": "scratch.mem",
            "args": {
                "ops": [
                    {"op": "set", "key": "fuzz_target", "value": {"file": f"dst://{bug_file}", "bugs": len(mutations)}},
                    {"op": "set", "key": "counterexamples", "value": bug_report_obj.get("counterexamples", [])},
                ]
            },
            "thinking": "Store minimal failing counterexamples in `scratch.mem` before compacting the window.",
        },
        {
            "tool": "context.handover",
            "args": {
                "state": (
                    f"Differential fuzzing complete for {lineage}: isolated {len(mutations)} subtle edge-case bugs "
                    f"in dst://{bug_file} (recorded in scratch://bug_report.json & scratch://fuzz.py). "
                    f"Next: reload scratch://bug_report.json, apply surgical fixes + copy_from LICENSE, run repo.run_test."
                )
            },
            "thinking": "Compact the fuzzing/discovery window via `context.handover` while keeping `scratch://` intact.",
        },
        {
            "tool": "repo.read",
            "args": {
                "requests": [
                    {"path": "scratch://bug_report.json", "mode": "range", "start_line": 1, "end_line": 60},
                    {"path": "scratch://fuzz.py", "mode": "range", "start_line": 1, "end_line": 40},
                ]
            },
            "thinking": "Post-handover: batch-read `scratch://bug_report.json` and `scratch://fuzz.py` to verify exact repair targets.",
        },
        {
            "tool": "scratch.mem",
            "args": {"ops": [{"op": "keys"}, {"op": "get", "key": "counterexamples"}]},
            "thinking": "Confirm persisted counterexamples in `scratch.mem` before patching `dst://`.",
        },
        {
            "tool": "repo.edit",
            "args": {"edits": repair_edits},
            "thinking": (
                f"Apply surgical repairs to `dst://{bug_file}` addressing all {len(mutations)} differential "
                f"counterexamples and copy `src://LICENSE` via `copy_from` in one atomic batch."
            ),
        },
        {
            "tool": "repo.run_test",
            "args": {},
            "thinking": "Run Bubblewrap public verification via `repo.run_test`.",
        },
        {
            "submit": f"Repaired {len(mutations)} subtle edge-case bugs in `dst://{bug_file}` for `{lineage}` and verified via Bubblewrap.",
            "thinking": "Public tests passed and all differential invariants hold; submit cleanly.",
        },
    ]

    # Negative control: only copy LICENSE, leaving the injected bugs un-repaired!
    neg_plan = [
        {"tool": "repo.edit", "args": {"edits": [{"file": "dst://LICENSE", "copy_from": "src://LICENSE"}]}},
        {"submit": "Submit un-repaired buggy baseline negative control."},
    ]
    return row, teacher_plan, neg_plan


# ---------------------------------------------------------------------------
# Build All 14 Track B Tasks (11 Train + 3 Strictly Disjoint Dev)
# ---------------------------------------------------------------------------


def build_track_b_tasks(*, out_dir: Path | None = None) -> tuple[list[tuple], list[tuple]]:
    train: list[tuple] = []
    dev: list[tuple] = []

    # =========================================================================
    # B1 (TRAIN): hukkin/tomli (MIT, Python)
    # =========================================================================
    d, prov = ensure_oss_repo("tomli", "https://github.com/hukkin/tomli.git")
    files = {
        f"tomli/{p.name}": p.read_text(encoding="utf-8")
        for p in sorted((d / "src/tomli").glob("*.py"))
    }
    files["cli.py"] = (
        "import json, sys\n"
        "from tomli import loads, TOMLDecodeError\n"
        "req = json.loads(sys.stdin.read())\n"
        "out = []\n"
        "for doc in req['docs']:\n"
        "    try:\n"
        "        out.append({'ok': True, 'data': loads(doc)})\n"
        "    except TOMLDecodeError as e:\n"
        "        out.append({'ok': False, 'err': type(e).__name__})\n"
        "print(json.dumps({'results': out}, separators=(',', ':')))\n"
    )
    train.append(_build_track_b_task(
        task_id="s5_fuzz_b_tomli_py",
        split="train",
        lineage="hukkin/tomli-toml10-selfheal",
        engine_family="diff-fuzz-python-parser",
        provenance=[prov],
        license_text=find_license_text(d),
        gold_files=files,
        bug_file="tomli/_parser.py",
        mutations=[
            (
                '    if multiline and escape_id in {"\\\\ ", "\\\\\\t", "\\\\\\n"}:',
                '    if multiline and escape_id in {"\\\\ ", "\\\\\\t"}:',
            ),
            (
                '    if escape_id == "\\\\u":\n        return parse_hex_char(src, pos, 4)',
                '    if escape_id == "\\\\u":\n        return parse_hex_char(src, pos, 2)',
            ),
        ],
        spec_md=(
            "# TOML 1.0 Basic & Multiline String Spec\n"
            "1. Basic string escape `\\uXXXX` MUST decode exactly 4 hexadecimal digits as a Unicode scalar value.\n"
            "2. Multiline basic strings (`\"\"\"...\"\"\"`) with a line-ending backslash (`\\` immediately followed by `\\n` "
            "or whitespace then `\\n`) MUST trim all following whitespace and newlines.\n"
        ),
        target_contract={"language": "python", "entry": "cli.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        public_payloads=[{"docs": ['a = 1\nb = "hello\\nworld"\n[sec]\narr = [1, 2, 3]\n']}],
        private_payloads=[
            {"docs": ['sym = "\\u03B1\\u03B2"\n', 'ml = """hello \\\n   world"""\n', 'both = """\\u0041\\\n\t  \\u0042"""\n']},
        ],
        fuzz_script_py=(
            "# Differential fuzz harness for TOML 1.0 string escapes & multiline line-ending backslash\n"
            "CASES = [\n"
            "    ('u4', 'k = \"\\\\u03B1\"\\n', {'k': '\\u03b1'}),\n"
            "    ('ml_nl', 'k = \"\"\"a \\\\\\n   b\"\"\"\\n', {'k': 'a b'}),\n"
            "]\n"
        ),
        bug_report_obj={
            "file": "dst://tomli/_parser.py",
            "counterexamples": [
                {"input": 'k = "\\u03B1"', "bug": "parse_hex_char called with 2 digits instead of 4"},
                {"input": 'k = """a \\\n  b"""', "bug": "escape_id '\\\\\\n' missing from multiline trim set"},
            ],
        },
        inspect_ranges=[{"path": "src://tomli/_parser.py", "mode": "range", "start_line": 580, "end_line": 620}],
        out_dir=out_dir,
    ))

    # =========================================================================
    # B2 (TRAIN): theskumar/python-dotenv (BSD-3, Python)
    # =========================================================================
    d, prov = ensure_oss_repo("python-dotenv", "https://github.com/theskumar/python-dotenv.git")
    files = {
        f"dotenv/{p.name}": p.read_text(encoding="utf-8")
        for p in sorted((d / "src/dotenv").glob("*.py"))
        if p.name not in ("cli.py", "ipython.py")
    }
    files["cli.py"] = (
        "import io, json, sys\n"
        "from dotenv.main import dotenv_values\n"
        "req = json.loads(sys.stdin.read())\n"
        "out = [dict(dotenv_values(stream=io.StringIO(src))) for src in req['docs']]\n"
        "print(json.dumps({'results': out}, separators=(',', ':')))\n"
    )
    train.append(_build_track_b_task(
        task_id="s5_fuzz_b_dotenv_py",
        split="train",
        lineage="theskumar/python-dotenv-selfheal",
        engine_family="diff-fuzz-python-parser",
        provenance=[prov],
        license_text=find_license_text(d),
        gold_files=files,
        bug_file="dotenv/parser.py",
        mutations=[
            (
                '    return re.sub(r"\\s+#.*", "", part).rstrip()',
                '    return re.sub(r"#.*", "", part).rstrip()',
            ),
            (
                '    elif char in ("", "\\n", "\\r"):',
                '    elif char in ("", "\\r"):',
            ),
        ],
        spec_md=(
            "# Dotenv Parsing Specification\n"
            "1. Unquoted values strip inline comments ONLY when `#` is preceded by whitespace (`\\s+#.*`). "
            "Values like `COLOR=#ff00aa` or `URL=https://x/#frag` MUST preserve `#`.\n"
            "2. Empty values followed immediately by `\\n` (`EMPTY=\\nNEXT=1`) MUST parse `EMPTY` as `\"\"`.\n"
        ),
        target_contract={"language": "python", "entry": "cli.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        public_payloads=[{"docs": ['HOST=localhost\nPORT=8080 # default\nNAME="alice"\n']}],
        private_payloads=[
            {"docs": ['COLOR=#ff00aa\nURL=https://a.test/#sec\nEMPTY=\nAFTER=ok\n']},
        ],
        fuzz_script_py=(
            "# Differential fuzz harness for dotenv inline '#' and empty newline bindings\n"
            "CASES = [('hash_val', 'COLOR=#ff00aa\\n', {'COLOR': '#ff00aa'}), ('empty_nl', 'A=\\nB=1\\n', {'A': '', 'B': '1'})]\n"
        ),
        bug_report_obj={
            "file": "dst://dotenv/parser.py",
            "counterexamples": [
                {"input": "COLOR=#ff00aa", "bug": "re.sub stripped '#.*' without requiring leading whitespace"},
                {"input": "EMPTY=\\nAFTER=ok", "bug": "'\\n' omitted from empty-value terminator tuple"},
            ],
        },
        inspect_ranges=[{"path": "src://dotenv/parser.py", "mode": "range", "start_line": 120, "end_line": 150}],
        out_dir=out_dir,
    ))

    # =========================================================================
    # B3 (TRAIN): jmespath/jmespath.py (MIT, Python)
    # =========================================================================
    d, prov = ensure_oss_repo("jmespath-py", "https://github.com/jmespath/jmespath.py.git")
    files = {
        f"jmespath/{p.name}": p.read_text(encoding="utf-8")
        for p in sorted((d / "jmespath").glob("*.py"))
    }
    files["cli.py"] = (
        "import json, sys, jmespath\n"
        "req = json.loads(sys.stdin.read())\n"
        "out = [jmespath.search(q['expr'], q['data']) for q in req['queries']]\n"
        "print(json.dumps({'results': out}, separators=(',', ':')))\n"
    )
    train.append(_build_track_b_task(
        task_id="s5_fuzz_b_jmespath_py",
        split="train",
        lineage="jmespath/jmespath-slice-selfheal",
        engine_family="diff-fuzz-python-query",
        provenance=[prov],
        license_text=find_license_text(d),
        gold_files=files,
        bug_file="jmespath/visitor.py",
        mutations=[
            (
                "    def visit_slice(self, node, value):\n"
                "        if not isinstance(value, list):\n"
                "            return None\n"
                "        s = slice(*node['children'])\n"
                "        return value[s]",
                "    def visit_slice(self, node, value):\n"
                "        if not isinstance(value, (list, str)):\n"
                "            return None\n"
                "        s = slice(node['children'][0], node['children'][1])\n"
                "        return value[s]",
            ),
        ],
        spec_md=(
            "# JMESPath Slice Semantics\n"
            "1. Slice expressions `[start:stop:step]` apply ONLY to JSON arrays (`list`). Slicing a string or non-list MUST return `null`.\n"
            "2. Full `[start:stop:step]` including positive and negative step (e.g. `[::2]`, `[::-1]`) MUST be preserved.\n"
        ),
        target_contract={"language": "python", "entry": "cli.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        public_payloads=[{"queries": [{"expr": "a[1:3]", "data": {"a": [10, 20, 30, 40]}}]}],
        private_payloads=[
            {"queries": [
                {"expr": "a[::-1]", "data": {"a": [1, 2, 3, 4]}},
                {"expr": "a[::2]", "data": {"a": [10, 20, 30, 40, 50]}},
                {"expr": "s[0:2]", "data": {"s": "abcdef"}},
            ]},
        ],
        fuzz_script_py="# Differential fuzz harness for JMESPath slice step & non-list guard\nCASES = [('rev', 'a[::-1]', {'a': [1, 2, 3]}, [3, 2, 1]), ('str_null', 's[0:2]', {'s': 'abc'}, None)]\n",
        bug_report_obj={
            "file": "dst://jmespath/visitor.py",
            "counterexamples": [
                {"input": "a[::-1]", "bug": "slice() dropped step child node['children'][2]"},
                {"input": "s[0:2] on string", "bug": "isinstance allowed str instead of list-only"},
            ],
        },
        inspect_ranges=[{"path": "src://jmespath/visitor.py", "mode": "range", "start_line": 215, "end_line": 230}],
        out_dir=out_dir,
    ))

    # =========================================================================
    # B4 (TRAIN): python-semver/python-semver (BSD-3, Python)
    # =========================================================================
    d, prov = ensure_oss_repo("python-semver", "https://github.com/python-semver/python-semver.git")
    files = {
        f"semver/{p.name}": p.read_text(encoding="utf-8")
        for p in sorted((d / "src/semver").glob("*.py"))
    }
    files["cli.py"] = (
        "import json, sys\n"
        "from semver import Version\n"
        "req = json.loads(sys.stdin.read())\n"
        "out = []\n"
        "for item in req['ops']:\n"
        "    v = Version.parse(item['v'])\n"
        "    op = item['op']\n"
        "    if op == 'major': out.append(str(v.bump_major()))\n"
        "    elif op == 'minor': out.append(str(v.bump_minor()))\n"
        "    elif op == 'patch': out.append(str(v.bump_patch()))\n"
        "    elif op == 'cmp': out.append(v.compare(item['other']))\n"
        "print(json.dumps({'results': out}, separators=(',', ':')))\n"
    )
    train.append(_build_track_b_task(
        task_id="s5_fuzz_b_semver_py",
        split="train",
        lineage="python-semver/semver-bump-selfheal",
        engine_family="diff-fuzz-python-semver",
        provenance=[prov],
        license_text=find_license_text(d),
        gold_files=files,
        bug_file="semver/version.py",
        mutations=[
            (
                "        cls = type(self)\n        return cls(self._major + 1)",
                "        cls = type(self)\n        return cls(self._major + 1, self._minor, self._patch)",
            ),
            (
                "        cls = type(self)\n        return cls(self._major, self._minor + 1)",
                "        cls = type(self)\n        return cls(self._major, self._minor + 1, self._patch)",
            ),
        ],
        spec_md=(
            "# SemVer 2.0 Bump Semantics\n"
            "1. `bump_major()` increments major by 1 and resets minor=0, patch=0, prerelease=None, build=None.\n"
            "2. `bump_minor()` increments minor by 1 and resets patch=0, prerelease=None, build=None.\n"
        ),
        target_contract={"language": "python", "entry": "cli.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        public_payloads=[{"ops": [{"op": "patch", "v": "1.2.3"}, {"op": "cmp", "v": "1.0.0-alpha.2", "other": "1.0.0-alpha.10"}]}],
        private_payloads=[{"ops": [
            {"op": "major", "v": "3.4.5-rc.1+b9"},
            {"op": "minor", "v": "3.4.5-alpha+001"},
            {"op": "major", "v": "0.9.8"},
            {"op": "minor", "v": "2.0.7"},
        ]}],
        fuzz_script_py="# Differential fuzz harness for SemVer bump_major/bump_minor reset invariants\nCASES = [('major', '3.4.5', '4.0.0'), ('minor', '3.4.5', '3.5.0')]\n",
        bug_report_obj={
            "file": "dst://semver/version.py",
            "counterexamples": [
                {"input": "Version.parse('3.4.5').bump_major()", "bug": "returned 4.4.5 instead of 4.0.0"},
                {"input": "Version.parse('3.4.5').bump_minor()", "bug": "returned 3.5.5 instead of 3.5.0"},
            ],
        },
        inspect_ranges=[{"path": "src://semver/version.py", "mode": "range", "start_line": 408, "end_line": 445}],
        out_dir=out_dir,
    ))

    # =========================================================================
    # B5 (TRAIN): pypa/packaging (Apache-2.0, Python)
    # =========================================================================
    d, prov = ensure_oss_repo("pypa-packaging", "https://github.com/pypa/packaging.git")
    files = {
        "packaging/__init__.py": "from .version import Version, parse\n",
        "packaging/_structures.py": (d / "src/packaging/_structures.py").read_text(encoding="utf-8"),
        "packaging/version.py": (d / "src/packaging/version.py").read_text(encoding="utf-8"),
        "cli.py": (
            "import json, sys\n"
            "from packaging.version import Version\n"
            "req = json.loads(sys.stdin.read())\n"
            "out = []\n"
            "for a, b in req['pairs']:\n"
            "    va, vb = Version(a), Version(b)\n"
            "    out.append({'lt': va < vb, 'eq': va == vb, 'gt': va > vb})\n"
            "print(json.dumps({'results': out}, separators=(',', ':')))\n"
        ),
    }
    train.append(_build_track_b_task(
        task_id="s5_fuzz_b_packaging_py",
        split="train",
        lineage="pypa/packaging-pep440-selfheal",
        engine_family="diff-fuzz-python-pep440",
        provenance=[prov],
        license_text=find_license_text(d),
        gold_files=files,
        bug_file="packaging/version.py",
        mutations=[
            (
                "    trimmed = release if i == len_release else release[:i]",
                "    trimmed = release",
            ),
            (
                "    if pre is None and post is None and dev is not None:\n"
                "        # dev-only (e.g. 1.0.dev1) sorts before all pre-releases.\n"
                "        pre_rank, pre_n = _PRE_RANK_DEV_ONLY, 0",
                "    if pre is None and post is None and dev is not None:\n"
                "        # dev-only (e.g. 1.0.dev1) sorts before all pre-releases.\n"
                "        pre_rank, pre_n = 0, 0",
            ),
        ],
        spec_md=(
            "# PEP 440 Version Ordering Specification\n"
            "1. Trailing zeros in release segments MUST be normalized so `1.0.0 == 1.0 == 1`.\n"
            "2. Dev-only releases (e.g. `1.0.dev1`) MUST sort strictly before alpha/beta/rc prereleases (`1.0.dev1 < 1.0a0`).\n"
        ),
        target_contract={"language": "python", "entry": "cli.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        public_payloads=[{"pairs": [["1.2", "1.3"], ["2.0a1", "2.0b1"]]}],
        private_payloads=[{"pairs": [["1.0.0", "1.0"], ["1.0.0", "1"], ["1.0.dev1", "1.0a0"], ["1.0.dev5", "1.0a1"]]}],
        fuzz_script_py="# Differential fuzz harness for PEP 440 trailing-zero & dev-only ordering\nPAIRS = [('1.0.0', '1', 'eq'), ('1.0.dev1', '1.0a0', 'lt')]\n",
        bug_report_obj={
            "file": "dst://packaging/version.py",
            "counterexamples": [
                {"input": "Version('1.0.0') == Version('1')", "bug": "trailing zeros not stripped in _cmpkey"},
                {"input": "Version('1.0.dev1') < Version('1.0a0')", "bug": "pre_rank set to 0 instead of _PRE_RANK_DEV_ONLY (-1)"},
            ],
        },
        inspect_ranges=[{"path": "src://packaging/version.py", "mode": "range", "start_line": 1234, "end_line": 1255}],
        out_dir=out_dir,
    ))

    # =========================================================================
    # B6 (TRAIN): pallets/itsdangerous (BSD-3, Python)
    # =========================================================================
    d, prov = ensure_oss_repo("pallets-itsdangerous", "https://github.com/pallets/itsdangerous.git")
    files = {
        f"itsdangerous/{p.name}": p.read_text(encoding="utf-8")
        for p in sorted((d / "src/itsdangerous").glob("*.py"))
    }
    files["cli.py"] = (
        "import json, sys\n"
        "from itsdangerous import Signer, BadSignature\n"
        "req = json.loads(sys.stdin.read())\n"
        "out = []\n"
        "for item in req['cases']:\n"
        "    s_old = Signer(item['sign_key'])\n"
        "    token = s_old.sign(item['val']).decode('ascii')\n"
        "    s_ver = Signer(item['verify_keys'])\n"
        "    try:\n"
        "        out.append({'ok': True, 'val': s_ver.unsign(token).decode('utf-8')})\n"
        "    except BadSignature:\n"
        "        out.append({'ok': False})\n"
        "print(json.dumps({'results': out}, separators=(',', ':')))\n"
    )
    train.append(_build_track_b_task(
        task_id="s5_fuzz_b_itsdangerous_py",
        split="train",
        lineage="pallets/itsdangerous-signer-selfheal",
        engine_family="diff-fuzz-python-crypto",
        provenance=[prov],
        license_text=find_license_text(d),
        gold_files=files,
        bug_file="itsdangerous/signer.py",
        mutations=[
            (
                "        value, sig = signed_value.rsplit(self.sep, 1)",
                "        value, sig = signed_value.split(self.sep, 1)",
            ),
            (
                "        for secret_key in reversed(self.secret_keys):",
                "        for secret_key in self.secret_keys[:1]:",
            ),
        ],
        spec_md=(
            "# itsdangerous Signer Specification\n"
            "1. `unsign()` MUST split from the RIGHT (`rsplit(self.sep, 1)`) so payloads containing `.` (e.g. `user.name.v2`) verify cleanly.\n"
            "2. `verify_signature()` MUST check ALL configured `secret_keys` (newest-first via `reversed(self.secret_keys)`) to support key rotation.\n"
        ),
        target_contract={"language": "python", "entry": "cli.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        public_payloads=[{"cases": [{"sign_key": "k1", "verify_keys": ["k1"], "val": "hello"}]}],
        private_payloads=[{"cases": [
            {"sign_key": "k1", "verify_keys": ["k1"], "val": "user.name.v2"},
            {"sign_key": "k2", "verify_keys": ["k1", "k2"], "val": "rotated.payload"},
            {"sign_key": "k1", "verify_keys": ["k1", "k2"], "val": "legacy.token.ok"},
        ]}],
        fuzz_script_py="# Differential fuzz harness for Signer separator rsplit & key rotation\nCASES = [('dots', 'a.b.c'), ('rotation', ['k1', 'k2'])]\n",
        bug_report_obj={
            "file": "dst://itsdangerous/signer.py",
            "counterexamples": [
                {"input": "val='user.name.v2'", "bug": "split(sep, 1) split on first dot instead of rsplit"},
                {"input": "verify_keys=['k1','k2'] signed with 'k2'", "bug": "loop truncated to secret_keys[:1]"},
            ],
        },
        inspect_ranges=[{"path": "src://itsdangerous/signer.py", "mode": "range", "start_line": 227, "end_line": 260}],
        out_dir=out_dir,
    ))

    # =========================================================================
    # B7 (TRAIN): isaacs/ini (ISC, JavaScript)
    # =========================================================================
    d, prov = ensure_oss_repo("node-ini", "https://github.com/isaacs/ini.git")
    files = {
        "lib/ini.js": (d / "lib/ini.js").read_text(encoding="utf-8"),
        "cli.js": (
            "'use strict';\n"
            "const fs = require('fs');\n"
            "const ini = require('./lib/ini.js');\n"
            "const req = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
            "const out = req.docs.map(doc => {\n"
            "  const parsed = ini.parse(doc);\n"
            "  return { data: parsed, polluted: ({}).polluted === 'yes' };\n"
            "});\n"
            "process.stdout.write(JSON.stringify({ results: out }) + '\\n');\n"
        ),
    }
    train.append(_build_track_b_task(
        task_id="s5_fuzz_b_node_ini_js",
        split="train",
        lineage="isaacs/ini-proto-array-selfheal",
        engine_family="diff-fuzz-js-parser",
        provenance=[prov],
        license_text=find_license_text(d),
        gold_files=files,
        bug_file="lib/ini.js",
        mutations=[
            (
                "      isArray = keyRaw.length > 2 && keyRaw.slice(-2) === '[]'",
                "      isArray = false",
            ),
            (
                "    if (key === '__proto__') {\n      continue\n    }",
                "    if (key === '__unused_guard__') {\n      continue\n    }",
            ),
        ],
        spec_md=(
            "# isaacs/ini Parser Specification\n"
            "1. With default `bracketedArray: true`, keys ending in `[]` (e.g. `tags[] = a`) MUST accumulate into an array under `tags`.\n"
            "2. Prototype-pollution guards MUST ignore `__proto__` keys and sections.\n"
        ),
        target_contract={"language": "javascript", "entry": "cli.js", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        public_payloads=[{"docs": ["name = demo\n[db]\nport = 5432\n"]}],
        private_payloads=[{"docs": ["tags[] = a\ntags[] = b\n__proto__ = bad\n[sec]\nitems[] = x\nitems[] = y\n"]}],
        fuzz_script_py="# Differential fuzz harness for node-ini bracketedArray & __proto__ guard\nCASES = ['tags[] = a\\ntags[] = b\\n', '__proto__ = bad\\n']\n",
        bug_report_obj={
            "file": "dst://lib/ini.js",
            "counterexamples": [
                {"input": "tags[] = a\\ntags[] = b", "bug": "isArray hardcoded to false"},
                {"input": "__proto__ = bad", "bug": "key === '__proto__' guard disabled"},
            ],
        },
        inspect_ranges=[{"path": "src://lib/ini.js", "mode": "range", "start_line": 130, "end_line": 165}],
        out_dir=out_dir,
    ))

    # =========================================================================
    # B8 (TRAIN): ljharb/shell-quote (MIT, JavaScript)
    # =========================================================================
    d, prov = ensure_oss_repo("node-shell-quote", "https://github.com/ljharb/shell-quote.git")
    files = {
        "index.js": (d / "index.js").read_text(encoding="utf-8"),
        "parse.js": (d / "parse.js").read_text(encoding="utf-8"),
        "quote.js": (d / "quote.js").read_text(encoding="utf-8"),
        "cli.js": (
            "'use strict';\n"
            "const fs = require('fs');\n"
            "const { parse } = require('./index.js');\n"
            "const req = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
            "const out = req.cmds.map(c => {\n"
            "  try { return { ok: true, tokens: parse(c.cmd, c.env || {}) }; }\n"
            "  catch (e) { return { ok: false, err: e.message }; }\n"
            "});\n"
            "process.stdout.write(JSON.stringify({ results: out }) + '\\n');\n"
        ),
    }
    train.append(_build_track_b_task(
        task_id="s5_fuzz_b_shell_quote_js",
        split="train",
        lineage="ljharb/shell-quote-env-selfheal",
        engine_family="diff-fuzz-js-tokenizer",
        provenance=[prov],
        license_text=find_license_text(d),
        gold_files=files,
        bug_file="parse.js",
        mutations=[
            (
                "				if (depth !== 0) {\n					throw new Error('Bad substitution: ' + s.slice(i));\n				}",
                "				if (depth < 0) {\n					throw new Error('Bad substitution: ' + s.slice(i));\n				}",
            ),
            (
                "					if (s.charAt(varend) === '{' && s.charAt(varend - 1) === '$') {\n						depth += 1;",
                "					if (s.charAt(varend) === '{' && s.charAt(varend - 1) === '$') {\n						depth += 0;",
            ),
        ],
        spec_md=(
            "# shell-quote Environment Substitution Spec\n"
            "1. Unclosed `${VAR` substitutions (where brace depth remains `!= 0`) MUST throw `Error('Bad substitution: ...')`.\n"
            "2. Nested `${...${...}...}` brace depth MUST increment on `${` so inner `}` does not prematurely terminate outer substitution.\n"
        ),
        target_contract={"language": "javascript", "entry": "cli.js", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        public_payloads=[{"cmds": [{"cmd": "echo $USER 'hello world'", "env": {"USER": "dev"}}]}],
        private_payloads=[{"cmds": [
            {"cmd": "echo ${UNCLOSED", "env": {"UNCLOSED": "x"}},
            {"cmd": "echo ${A:-${B}}", "env": {"A:-${B}": "nested_ok"}},
        ]}],
        fuzz_script_py="# Differential fuzz harness for shell-quote brace-depth & unclosed substitution\nCASES = ['echo ${UNCLOSED', 'echo ${A:-${B}}']\n",
        bug_report_obj={
            "file": "dst://parse.js",
            "counterexamples": [
                {"input": "echo ${UNCLOSED", "bug": "depth !== 0 weakened to depth < 0"},
                {"input": "echo ${A:-${B}}", "bug": "nested '${' did not increment depth"},
            ],
        },
        inspect_ranges=[{"path": "src://parse.js", "mode": "range", "start_line": 200, "end_line": 230}],
        out_dir=out_dir,
    ))

    # =========================================================================
    # B9 (TRAIN): benhoyt/inih (BSD-3, C -static)
    # =========================================================================
    d, prov = ensure_oss_repo("inih", "https://github.com/benhoyt/inih.git")
    inih_main_c = r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ini.h"

typedef struct { int first; } Ctx;

static void print_escaped(const char *s) {
    putchar('"');
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') { putchar('\\'); putchar(*s); }
        else if (*s == '\n') printf("\\n");
        else putchar(*s);
    }
    putchar('"');
}

static int handler(void *user, const char *section, const char *name, const char *value) {
    Ctx *c = (Ctx *)user;
    if (!c->first) putchar(',');
    c->first = 0;
    printf("{\"s\":"); print_escaped(section);
    printf(",\"k\":"); print_escaped(name);
    printf(",\"v\":"); print_escaped(value);
    putchar('}');
    return 1;
}

int main(void) {
    char buf[8192];
    size_t n = fread(buf, 1, sizeof(buf) - 1, stdin);
    buf[n] = '\0';
    Ctx c = {1};
    printf("{\"entries\":[");
    int err = ini_parse_string(buf, handler, &c);
    printf("],\"err\":%d}\n", err);
    return 0;
}
"""
    files = {
        "ini.h": (d / "ini.h").read_text(encoding="utf-8"),
        "ini.c": (d / "ini.c").read_text(encoding="utf-8"),
        "main.c": inih_main_c,
    }
    train.append(_build_track_b_task(
        task_id="s5_fuzz_b_inih_c",
        split="train",
        lineage="benhoyt/inih-comments-multiline-selfheal",
        engine_family="diff-fuzz-c-parser",
        provenance=[prov],
        license_text=find_license_text(d),
        gold_files=files,
        bug_file="ini.c",
        mutations=[
            (
                "#if INI_ALLOW_INLINE_COMMENTS\n                end = ini_find_chars_or_comment(value, NULL);\n                *end = '\\0';\n#endif",
                "#if INI_ALLOW_INLINE_COMMENTS\n                end = value + strlen(value);\n                *end = '\\0';\n#endif",
            ),
            (
                "            end = ini_find_chars_or_comment(start, NULL);\n            *end = '\\0';\n            ini_rstrip(start, end);",
                "            end = start + strlen(start);\n            *end = '\\0';",
            ),
        ],
        spec_md=(
            "# benhoyt/inih C Parser Specification\n"
            "1. With `INI_ALLOW_INLINE_COMMENTS` enabled (default), `name = value ; inline comment` MUST strip `; inline comment` and trailing whitespace.\n"
            "2. Multi-line continuations MUST also strip inline comments and trailing whitespace via `ini_find_chars_or_comment` + `ini_rstrip`.\n"
        ),
        target_contract={
            "language": "c",
            "entry": "main.c",
            "build_cmd": ["/usr/bin/cc", "-O2", "-static", "-o", "/out/program", "main.c", "ini.c"],
            "run_interface": {"kind": "cli", "exports": []},
        },
        public_payloads=["[app]\nname = demo\nport = 8080\n"],
        private_payloads=[
            "[app]\nname = demo ; strip this\nmulti = line1\n  line2 ; strip cont  \n",
        ],
        fuzz_script_py="# Differential fuzz harness for inih inline comments & multiline rstrip\nCASES = ['[a]\\nk = v ; comment\\n', '[a]\\nk = l1\\n  l2 ; c2  \\n']\n",
        bug_report_obj={
            "file": "dst://ini.c",
            "counterexamples": [
                {"input": "name = demo ; strip this", "bug": "inline comment scanner replaced by strlen()"},
                {"input": "  line2 ; strip cont  ", "bug": "multiline branch skipped ini_find_chars_or_comment + ini_rstrip"},
            ],
        },
        inspect_ranges=[{"path": "src://ini.c", "mode": "range", "start_line": 188, "end_line": 236}],
        out_dir=out_dir,
    ))

    # =========================================================================
    # B10 (TRAIN): zserge/jsmn (MIT, C -static)
    # =========================================================================
    d, prov = ensure_oss_repo("jsmn", "https://github.com/zserge/jsmn.git")
    jsmn_main_c = r"""#include <stdio.h>
#include <string.h>
#define JSMN_STRICT
#include "jsmn.h"

int main(void) {
    char buf[8192];
    size_t n = fread(buf, 1, sizeof(buf) - 1, stdin);
    buf[n] = '\0';
    jsmn_parser p;
    jsmntok_t toks[256];
    jsmn_init(&p);
    int r = jsmn_parse(&p, buf, n, toks, 256);
    printf("{\"ret\":%d,\"types\":[", r);
    for (int i = 0; i < r && i < 256; i++) {
        printf("%s%d", i ? "," : "", (int)toks[i].type);
    }
    printf("]}\n");
    return 0;
}
"""
    files = {
        "jsmn.h": (d / "jsmn.h").read_text(encoding="utf-8"),
        "main.c": jsmn_main_c,
    }
    train.append(_build_track_b_task(
        task_id="s5_fuzz_b_jsmn_c",
        split="train",
        lineage="zserge/jsmn-unicode-escape-selfheal",
        engine_family="diff-fuzz-c-json",
        provenance=[prov],
        license_text=find_license_text(d),
        gold_files=files,
        bug_file="jsmn.h",
        mutations=[
            (
                "        for (i = 0; i < 4 && parser->pos < len && js[parser->pos] != '\\0';",
                "        for (i = 0; i < 3 && parser->pos < len && js[parser->pos] != '\\0';",
            ),
            (
                "                (js[parser->pos] >= 65 && js[parser->pos] <= 70) ||   /* A-F */",
                "                (js[parser->pos] >= 65 && js[parser->pos] <= 66) ||   /* A-F */",
            ),
        ],
        spec_md=(
            "# jsmn Strict JSON Tokenizer Specification\n"
            "1. Unicode escapes `\\uXXXX` MUST validate all 4 hexadecimal digits (`i < 4`).\n"
            "2. Hex digits MUST accept `0-9`, uppercase `A-F` (ASCII 65..70), and lowercase `a-f` (ASCII 97..102).\n"
        ),
        target_contract={
            "language": "c",
            "entry": "main.c",
            "build_cmd": ["/usr/bin/cc", "-O2", "-static", "-o", "/out/program", "main.c"],
            "run_interface": {"kind": "cli", "exports": []},
        },
        public_payloads=['{"ok": true, "n": 42, "s": "hello"}'],
        private_payloads=[
            '{"u": "\\u00AF", "hex": "\\uCAFE", "upper": "\\u03C0"}',
            '{"bad": "\\u123Z"}',
        ],
        fuzz_script_py="# Differential fuzz harness for jsmn \\uXXXX 4-hex-digit uppercase A-F validation\nCASES = ['{\"u\":\"\\\\uCAFE\"}', '{\"bad\":\"\\\\u123Z\"}']\n",
        bug_report_obj={
            "file": "dst://jsmn.h",
            "counterexamples": [
                {"input": '{"hex":"\\uCAFE"}', "bug": "uppercase hex upper bound clamped to 66 ('B') instead of 70 ('F')"},
                {"input": '{"bad":"\\u123Z"}', "bug": "loop checked only 3 digits (i < 3), accepting invalid 4th char 'Z'"},
            ],
        },
        inspect_ranges=[{"path": "src://jsmn.h", "mode": "range", "start_line": 235, "end_line": 260}],
        out_dir=out_dir,
    ))

    # =========================================================================
    # B11 (TRAIN): tidwall/match (MIT, Go)
    # =========================================================================
    d, prov = ensure_oss_repo("tidwall-match", "https://github.com/tidwall/match.git")
    match_go_src = (d / "match.go").read_text(encoding="utf-8").replace("package match", "package main", 1)
    match_main_go = r"""package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

type Req struct {
	Cases []struct {
		Str string `json:"str"`
		Pat string `json:"pat"`
	} `json:"cases"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req Req
	_ = json.Unmarshal(raw, &req)
	res := make([]bool, len(req.Cases))
	for i, c := range req.Cases {
		res[i] = Match(c.Str, c.Pat)
	}
	b, _ := json.Marshal(map[string]interface{}{"results": res})
	fmt.Println(string(b))
}
"""
    files = {"match.go": match_go_src, "main.go": match_main_go}
    train.append(_build_track_b_task(
        task_id="s5_fuzz_b_tidwall_match_go",
        split="train",
        lineage="tidwall/match-wildcard-selfheal",
        engine_family="diff-fuzz-go-glob",
        provenance=[prov],
        license_text=find_license_text(d),
        gold_files=files,
        bug_file="match.go",
        mutations=[
            (
                "		case '?':\n			if ss == 0 {\n				return rNoMatch\n			}",
                "		case '?':\n			if ss == 0 || ss > 1 {\n				return rNoMatch\n			}",
            ),
            (
                "			// If this star is the last character then it must be a match.\n			if len(pat) == 1 {\n				return rMatch\n			}",
                "			// If this star is the last character then it must be a match.\n			if len(pat) == 1 && len(str) > 0 {\n				return rMatch\n			}",
            ),
        ],
        spec_md=(
            "# tidwall/match UTF-8 Wildcard Glob Spec\n"
            "1. `?` matches ANY single UTF-8 rune (including multi-byte Unicode runes where `ss > 1`), failing only at EOF (`ss == 0`).\n"
            "2. A trailing `*` matches zero OR more characters, including an empty tail (`Match(\"abc\", \"abc*\") == true`).\n"
        ),
        target_contract={
            "language": "go",
            "entry": "main.go",
            "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "main.go", "match.go"],
            "run_interface": {"kind": "cli", "exports": []},
        },
        public_payloads=[{"cases": [{"str": "hello world", "pat": "hello*"}, {"str": "abc", "pat": "a?c"}]}],
        private_payloads=[{"cases": [
            {"str": "abc", "pat": "abc*"},
            {"str": "", "pat": "*"},
            {"str": "aπc", "pat": "a?c"},
            {"str": "αβγ", "pat": "???"},
        ]}],
        fuzz_script_py="# Differential fuzz harness for UTF-8 '?' rune matching & trailing '*' empty match\nCASES = [('abc', 'abc*', True), ('aπc', 'a?c', True)]\n",
        bug_report_obj={
            "file": "dst://match.go",
            "counterexamples": [
                {"input": "Match('aπc', 'a?c')", "bug": "case '?' rejected multi-byte runes (ss > 1)"},
                {"input": "Match('abc', 'abc*')", "bug": "trailing '*' required len(str) > 0 instead of >= 0"},
            ],
        },
        inspect_ranges=[{"path": "src://match.go", "mode": "range", "start_line": 105, "end_line": 135}],
        out_dir=out_dir,
    ))

    # =========================================================================
    # B12 (DEV — WHOLLY HELD-OUT REPO!): astanin/python-tabulate (MIT, Python)
    # =========================================================================
    d, prov = ensure_oss_repo("python-tabulate", "https://github.com/astanin/python-tabulate.git")
    files = {
        "tabulate/__init__.py": (d / "tabulate/__init__.py").read_text(encoding="utf-8"),
        "cli.py": (
            "import json, sys\n"
            "from tabulate import tabulate\n"
            "req = json.loads(sys.stdin.read())\n"
            "out = [tabulate(c['rows'], headers=c.get('headers', ()), tablefmt=c.get('fmt', 'simple'), missingval=c.get('missingval', ''), floatfmt=c.get('floatfmt', 'g')) for c in req['cases']]\n"
            "print(json.dumps({'results': out}, separators=(',', ':')))\n"
        ),
    }
    dev.append(_build_track_b_task(
        task_id="s5_fuzz_b_tabulate_py",
        split="dev",
        lineage="astanin/python-tabulate-format-selfheal",
        engine_family="diff-fuzz-python-formatter",
        provenance=[prov],
        license_text=find_license_text(d),
        gold_files=files,
        bug_file="tabulate/__init__.py",
        mutations=[
            (
                "    if val is None:\n        return missingval",
                "    if val is None:\n        return \"\"",
            ),
            (
                '    if valtype is str:\n        return f"{val}"',
                '    if valtype is str:\n        return f"{val}".strip()',
            ),
        ],
        spec_md=(
            "# python-tabulate Formatting Specification\n"
            "1. When `val is None`, `_format()` MUST return `missingval` (not unconditionally `\"\"`).\n"
            "2. String values MUST preserve leading/trailing characters verbatim inside `_format()` without `.strip()`.\n"
        ),
        target_contract={"language": "python", "entry": "cli.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        public_payloads=[{"cases": [{"rows": [["a", 1], ["b", 2]], "headers": ["k", "v"], "fmt": "plain"}]}],
        private_payloads=[{"cases": [
            {"rows": [["a", None], ["b", 3]], "headers": ["k", "v"], "fmt": "github", "missingval": "N/A"},
            {"rows": [["  indent", 1.5], ["ok", None]], "headers": ["item", "val"], "fmt": "pipe", "missingval": "-", "floatfmt": ".2f"},
        ]}],
        fuzz_script_py="# Differential fuzz harness for tabulate missingval & string preservation\nCASES = [('missing', [[None]], 'N/A')]\n",
        bug_report_obj={
            "file": "dst://tabulate/__init__.py",
            "counterexamples": [
                {"input": "missingval='N/A' with None cell", "bug": "_format returned '' instead of missingval"},
                {"input": "leading-space string cell", "bug": "_format called .strip() on str values"},
            ],
        },
        inspect_ranges=[{"path": "src://tabulate/__init__.py", "mode": "range", "start_line": 1302, "end_line": 1326}],
        out_dir=out_dir,
    ))

    # =========================================================================
    # B13 (DEV — WHOLLY HELD-OUT REPO!): Masterminds/semver (MIT, Go)
    # =========================================================================
    d, prov = ensure_oss_repo("masterminds-semver", "https://github.com/Masterminds/semver.git")
    mm_files = {}
    for fn in ("version.go", "constraints.go", "collection.go"):
        mm_files[fn] = (d / fn).read_text(encoding="utf-8").replace("package semver", "package main", 1)
    mm_files["main.go"] = r"""package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

type Req struct {
	Checks []struct {
		Con string `json:"con"`
		Ver string `json:"ver"`
	} `json:"checks"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req Req
	_ = json.Unmarshal(raw, &req)
	out := make([]bool, len(req.Checks))
	for i, ch := range req.Checks {
		c, err1 := NewConstraint(ch.Con)
		v, err2 := NewVersion(ch.Ver)
		if err1 != nil || err2 != nil {
			out[i] = false
		} else {
			out[i] = c.Check(v)
		}
	}
	b, _ := json.Marshal(map[string]interface{}{"results": out})
	fmt.Println(string(b))
}
"""
    dev.append(_build_track_b_task(
        task_id="s5_fuzz_b_mm_semver_go",
        split="dev",
        lineage="Masterminds/semver-caret-selfheal",
        engine_family="diff-fuzz-go-semver",
        provenance=[prov],
        license_text=find_license_text(d),
        gold_files=mm_files,
        bug_file="constraints.go",
        mutations=[
            (
                "	if c.con.Major() > 0 || c.minorDirty {",
                "	if c.con.Major() >= 0 || c.minorDirty {",
            ),
            (
                'func constraintCaret(v *Version, c *constraint, includePre bool) (bool, error) {\n'
                '\t// The existence of prereleases is checked at the group level and passed in.\n'
                '\t// Exit early if the version has a prerelease but those are to be ignored.\n'
                '\tif v.Prerelease() != "" && !includePre {',
                'func constraintCaret(v *Version, c *constraint, includePre bool) (bool, error) {\n'
                '\t// The existence of prereleases is checked at the group level and passed in.\n'
                '\t// Exit early if the version has a prerelease but those are to be ignored.\n'
                '\tif v.Prerelease() != "" && false {',
            ),
        ],
        spec_md=(
            "# Masterminds/semver Caret (`^`) Constraint Specification\n"
            "1. For `major == 0`, `^0.y.z` MUST restrict to `<0.(y+1).0` and `^0.0.z` MUST restrict to `=0.0.z` (only `major > 0` allows minor bumps).\n"
            "2. Unless the constraint includes a prerelease (`includePre`), prerelease versions MUST NOT match `^` constraints.\n"
        ),
        target_contract={
            "language": "go",
            "entry": "main.go",
            "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "main.go", "version.go", "constraints.go", "collection.go"],
            "run_interface": {"kind": "cli", "exports": []},
        },
        public_payloads=[{"checks": [{"con": "^1.2.3", "ver": "1.9.0"}, {"con": "^1.2.3", "ver": "2.0.0"}]}],
        private_payloads=[{"checks": [
            {"con": "^0.2.3", "ver": "0.3.0"},
            {"con": "^0.2.3", "ver": "0.2.9"},
            {"con": "^0.0.3", "ver": "0.0.4"},
            {"con": "^1.2.3", "ver": "1.3.0-alpha.1"},
        ]}],
        fuzz_script_py="# Differential fuzz harness for SemVer ^0.y.z and prerelease exclusion\nCASES = [('^0.2.3', '0.3.0', False), ('^1.2.3', '1.3.0-alpha.1', False)]\n",
        bug_report_obj={
            "file": "dst://constraints.go",
            "counterexamples": [
                {"input": "NewConstraint('^0.2.3').Check('0.3.0')", "bug": "Major() >= 0 allowed 0.3.0 under ^0.2.3"},
                {"input": "NewConstraint('^1.2.3').Check('1.3.0-alpha.1')", "bug": "prerelease exclusion guard disabled"},
            ],
        },
        inspect_ranges=[{"path": "src://constraints.go", "mode": "range", "start_line": 548, "end_line": 592}],
        out_dir=out_dir,
    ))

    # =========================================================================
    # B14 (DEV — WHOLLY HELD-OUT REPO!): robfig/cron (MIT, Go)
    # =========================================================================
    d, prov = ensure_oss_repo("robfig-cron", "https://github.com/robfig/cron.git")
    cron_files = {}
    for p in sorted(d.glob("*.go")):
        if not p.name.endswith("_test.go"):
            cron_files[p.name] = p.read_text(encoding="utf-8").replace("package cron", "package main", 1)
    cron_files["main.go"] = r"""package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"time"
)

type Req struct {
	Base  string   `json:"base"`
	Specs []string `json:"specs"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req Req
	_ = json.Unmarshal(raw, &req)
	base, _ := time.Parse(time.RFC3339, req.Base)
	out := make([][]string, len(req.Specs))
	for i, sp := range req.Specs {
		sched, err := ParseStandard(sp)
		if err != nil {
			out[i] = []string{"ERR"}
			continue
		}
		cur := base
		seq := make([]string, 3)
		for k := 0; k < 3; k++ {
			cur = sched.Next(cur)
			seq[k] = cur.UTC().Format(time.RFC3339)
		}
		out[i] = seq
	}
	b, _ := json.Marshal(map[string]interface{}{"results": out})
	fmt.Println(string(b))
}
"""
    go_srcs = sorted(k for k in cron_files if k.endswith(".go"))
    dev.append(_build_track_b_task(
        task_id="s5_fuzz_b_robfig_cron_go",
        split="dev",
        lineage="robfig/cron-step-range-selfheal",
        engine_family="diff-fuzz-go-cron",
        provenance=[prov],
        license_text=find_license_text(d),
        gold_files=cron_files,
        bug_file="parser.go",
        mutations=[
            (
                "		// Special handling: \"N/step\" means \"N-max/step\".\n		if singleDigit {\n			end = r.max\n		}",
                "		// Special handling: \"N/step\" means \"N-max/step\".\n		if singleDigit && false {\n			end = r.max\n		}",
            ),
            (
                "		if step > 1 {\n			extra = 0\n		}",
                "		if step > 999 {\n			extra = 0\n		}",
            ),
        ],
        spec_md=(
            "# robfig/cron Parser Range/Step Specification\n"
            "1. Single-start stepped expressions `N/step` (e.g. `5/15 * * * *`) MUST expand to `N-max/step` (`5, 20, 35, 50`).\n"
            "2. Stepped wildcards (`*/N` with `step > 1`) MUST clear `starBit` (`extra = 0`) so DOM/DOW matching semantics are exact.\n"
        ),
        target_contract={
            "language": "go",
            "entry": "main.go",
            "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", *go_srcs],
            "run_interface": {"kind": "cli", "exports": []},
        },
        public_payloads=[{"base": "2026-01-01T00:00:00Z", "specs": ["0 * * * *", "15 2 * * *"]}],
        private_payloads=[{"base": "2026-01-01T00:00:00Z", "specs": ["5/15 * * * *", "0 0 */2 * 1"]}],
        fuzz_script_py="# Differential fuzz harness for cron N/step expansion and */N starBit clearing\nCASES = ['5/15 * * * *', '0 0 */2 * 1']\n",
        bug_report_obj={
            "file": "dst://parser.go",
            "counterexamples": [
                {"input": "5/15 * * * *", "bug": "singleDigit end=r.max expansion disabled; only fired at minute 5"},
                {"input": "0 0 */2 * 1", "bug": "step > 1 check raised to 999, leaving starBit set on DOM"},
            ],
        },
        inspect_ranges=[{"path": "src://parser.go", "mode": "range", "start_line": 284, "end_line": 304}],
        out_dir=out_dir,
    ))

    return train, dev
