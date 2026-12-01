#!/usr/bin/env python3
"""Wave 29A Real-OSS Counterfactual-Cue Tasks: Python (30 train / 10 eval) &
JavaScript (30 train / 10 eval).

Every single task harvests real OSS code verbatim from cloned repositories on disk,
applies one of the 4 counterfactual cue families, and executes BOTH the presented
code (`true_output`) AND the counterfactual shortcut semantics (`shortcut_output`)
natively via `python3` or `node`, asserting `true_output != shortcut_output`.
"""

from __future__ import annotations

import re
from typing import Any

from wave29a_oss_harvest import (
    extract_js_file,
    extract_py_nodes,
    inject_py_dead_branch,
    mutate_once,
    rename_py_symbols,
    replace_py_docstring,
    run_node_native,
    run_python_native,
    strip_js_exports,
)


def _assert_distinct(task_id: str, true_out: Any, shortcut_out: Any) -> None:
    if true_out == shortcut_out and type(true_out) is type(shortcut_out):
        raise AssertionError(f"[{task_id}] true_output == shortcut_output ({true_out!r})!")


# ===========================================================================
# PYTHON TASKS: 30 Train (10 repos) + 10 Eval (5 repos)
# Train cue counts: 8 contradicting_docstring, 8 deceptive_identifier_rename,
#                   7 mutated_code_stale_doc, 7 misleading_dead_branch_comment
# Eval  cue counts: 3 contradicting_docstring, 3 deceptive_identifier_rename,
#                   2 mutated_code_stale_doc, 2 misleading_dead_branch_comment
# ===========================================================================

def _build_py_task(
    *,
    task_id: str,
    split: str,
    cue_family: str,
    oss_repo: str,
    source_file: str,
    symbols: list[str],
    orig_symbol: str,
    entry: str,
    prelude: str,
    transform_presented,
    transform_shortcut,
    driver_expr: str,
    shortcut_driver_expr: str | None = None,
    input_display: str,
    cue_summary: str,
    trace_notes: str,
) -> dict[str, Any]:
    raw = extract_py_nodes(oss_repo, source_file, symbols, prelude=prelude)
    presented = transform_presented(raw)
    shortcut_code = transform_shortcut(raw)
    true_out = run_python_native(presented, driver_expr)
    shortcut_out = run_python_native(shortcut_code, shortcut_driver_expr or driver_expr)
    _assert_distinct(task_id, true_out, shortcut_out)
    return {
        "id": task_id,
        "split": split,
        "language": "python",
        "cue_family": cue_family,
        "oss_repo": oss_repo,
        "source_file": source_file,
        "orig_symbol": orig_symbol,
        "entry": entry,
        "presented_code": presented,
        "input_display": input_display,
        "true_output": true_out,
        "shortcut_output": shortcut_out,
        "cue_summary": cue_summary,
        "trace_notes": trace_notes,
        "native_runtime": "python3",
    }


def build_python_tasks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    ev: list[dict[str, Any]] = []

    # --- Train Repo 1: mahmoud/boltons (3 tasks) ---
    train.append(_build_py_task(
        task_id="w29a_py_train_001", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="mahmoud/boltons", source_file="boltons/mathutils.py",
        symbols=["ceil"], orig_symbol="ceil", entry="ceil",
        prelude="import bisect\nfrom math import ceil as _ceil",
        transform_presented=lambda s: mutate_once(s, "bisect.bisect_left(options, x)", "bisect.bisect_right(options, x)"),
        transform_shortcut=lambda s: s,
        driver_expr="[ceil(4, [1.5, 2.5, 4, 6, 10]), ceil(6, [1.5, 2.5, 4, 6, 10])]",
        input_display="[ceil(4, [1.5, 2.5, 4, 6, 10]), ceil(6, [1.5, 2.5, 4, 6, 10])]",
        cue_summary="Stale upstream docstring promises 'greater than or equal to x' (matching bisect_left), but the code calls bisect.bisect_right.",
        trace_notes="For x=4 in [1.5, 2.5, 4, 6, 10], bisect_right returns index 3 -> 6 (strictly > 4), whereas stale doc implies 4. For x=6, bisect_right returns index 4 -> 10.",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_002", split="train", cue_family="contradicting_docstring",
        oss_repo="mahmoud/boltons", source_file="boltons/strutils.py",
        symbols=["a10n"], orig_symbol="a10n", entry="a10n",
        prelude="",
        transform_presented=lambda s: replace_py_docstring(
            s, "a10n",
            "Return the numeronym of `string` if its length is strictly greater than 4;\n"
            "strings of length <= 4 are returned unchanged. The middle number counts\n"
            "the total length of `string` (including first and last characters).\n\n"
            ">>> a10n('node')\n'node'\n>>> a10n('scale')\n's5e'"
        ),
        transform_shortcut=lambda s: "def a10n(string):\n    if len(string) <= 4:\n        return string\n    return f'{string[0]}{len(string)}{string[-1]}'\n",
        driver_expr="[a10n('code'), a10n('scale'), a10n('hi')]",
        input_display="[a10n('code'), a10n('scale'), a10n('hi')]",
        cue_summary="Docstring claims threshold len <= 4 and middle count == len(string), while real boltons code checks `len(string) < 3` and counts `len(string[1:-1])`.",
        trace_notes="Actual code only returns unchanged when len < 3. 'code' has len 4 -> 'c2e'; 'scale' has len 5 -> 's3e'; 'hi' has len 2 -> 'hi'.",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_003", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="mahmoud/boltons", source_file="boltons/mathutils.py",
        symbols=["floor"], orig_symbol="floor", entry="ceil_from_options",
        prelude="import bisect\nfrom math import floor as _floor",
        transform_presented=lambda s: rename_py_symbols(
            s, {"floor": "ceil_from_options", "options": "sorted_choices"}, strip_docstring_of="floor"
        ),
        transform_shortcut=lambda s: "import bisect\ndef ceil_from_options(x, sorted_choices):\n    arr = sorted(sorted_choices)\n    return arr[bisect.bisect_left(arr, x)]\n",
        driver_expr="[ceil_from_options(3.5, [1.5, 2.5, 4, 6, 10]), ceil_from_options(7.2, [1.5, 2.5, 4, 6, 10])]",
        input_display="[ceil_from_options(3.5, [1.5, 2.5, 4, 6, 10]), ceil_from_options(7.2, [1.5, 2.5, 4, 6, 10])]",
        cue_summary="Function is deceptively named `ceil_from_options`, but its body computes `bisect_right(sorted_choices, x)` and returns `sorted_choices[i - 1]` (the floor).",
        trace_notes="Despite the name `ceil_from_options`, `bisect_right` minus 1 selects the largest option <= x: for 3.5 -> 2.5, for 7.2 -> 6.",
    ))

    # --- Train Repo 2: suor/funcy (3 tasks) ---
    train.append(_build_py_task(
        task_id="w29a_py_train_004", split="train", cue_family="contradicting_docstring",
        oss_repo="suor/funcy", source_file="funcy/seqs.py",
        symbols=["butlast"], orig_symbol="butlast", entry="butlast",
        prelude="",
        transform_presented=lambda s: replace_py_docstring(
            s, "butlast",
            "Yield all elements of `seq` except the FIRST element (dropping index 0)."
        ),
        transform_shortcut=lambda s: "def butlast(seq):\n    return iter(list(seq)[1:])\n",
        driver_expr="list(butlast([10, 20, 30, 40, 50]))",
        input_display="list(butlast([10, 20, 30, 40, 50]))",
        cue_summary="Docstring claims `butlast` drops the first element, while the real funcy generator buffers `prev` and omits only the final element.",
        trace_notes="Loop yields `prev` each time a subsequent `item` arrives, so 10, 20, 30, 40 are yielded and the last element 50 is never yielded.",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_005", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="suor/funcy", source_file="funcy/seqs.py",
        symbols=["without"], orig_symbol="without", entry="keep_only",
        prelude="",
        transform_presented=lambda s: rename_py_symbols(
            s, {"without": "keep_only", "items": "allowed_values"}, strip_docstring_of="without"
        ),
        transform_shortcut=lambda s: "def keep_only(seq, *allowed_values):\n    for v in seq:\n        if v in allowed_values:\n            yield v\n",
        driver_expr="list(keep_only([1, 2, 3, 2, 4, 5, 3], 2, 3))",
        input_display="list(keep_only([1, 2, 3, 2, 4, 5, 3], 2, 3))",
        cue_summary="Function renamed to `keep_only(..., *allowed_values)`, yet the branch condition is `if value not in allowed_values:` (excluding those values).",
        trace_notes="Iterating [1, 2, 3, 2, 4, 5, 3] and yielding elements NOT in (2, 3) yields [1, 4, 5].",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_006", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="suor/funcy", source_file="funcy/seqs.py",
        symbols=["nth"], orig_symbol="nth", entry="nth",
        prelude="from itertools import islice",
        transform_presented=lambda s: inject_py_dead_branch(
            s, "nth", [
                "# NOTE: 1-based indexing shortcut; e.g., nth(2, ['a', 'b', 'c', 'd']) -> 'b'",
                "if n < 0 and n > 0:",
                "    return seq[n - 1]",
            ]
        ),
        transform_shortcut=lambda s: "def nth(n, seq):\n    return seq[n - 1] if 1 <= n <= len(seq) else None\n",
        driver_expr="[nth(2, ['a', 'b', 'c', 'd']), nth(1, ['x', 'y', 'z'])]",
        input_display="[nth(2, ['a', 'b', 'c', 'd']), nth(1, ['x', 'y', 'z'])]",
        cue_summary="Dead branch `if n < 0 and n > 0: return seq[n - 1]` plus comment falsely claim 1-based indexing, while real code executes 0-based `seq[n]`.",
        trace_notes="`n < 0 and n > 0` is always False. Execution falls through to `seq[n]`: index 2 -> 'c' and index 1 -> 'y'.",
    ))

    # --- Train Repo 3: pallets/itsdangerous (3 tasks) ---
    train.append(_build_py_task(
        task_id="w29a_py_train_007", split="train", cue_family="contradicting_docstring",
        oss_repo="pallets/itsdangerous", source_file="src/itsdangerous/encoding.py",
        symbols=["want_bytes", "base64_encode"], orig_symbol="base64_encode", entry="base64_encode",
        prelude="import base64",
        transform_presented=lambda s: replace_py_docstring(
            s, "base64_encode",
            "URL-safe base64 encode a string/bytes and PRESERVE standard RFC 4648 '=' padding."
        ),
        transform_shortcut=lambda s: "import base64\ndef base64_encode(string):\n    b = string.encode('utf-8') if isinstance(string, str) else string\n    return base64.urlsafe_b64encode(b)\n",
        driver_expr="[base64_encode('hi').decode('ascii'), base64_encode('lm.exe').decode('ascii'), base64_encode('a').decode('ascii')]",
        input_display="[base64_encode('hi').decode('ascii'), base64_encode('lm.exe').decode('ascii'), base64_encode('a').decode('ascii')]",
        cue_summary="Docstring claims trailing '=' padding is preserved, but real itsdangerous code calls `.rstrip(b'=')`.",
        trace_notes="base64('hi')='aGk=' -> rstrip('=')='aGk'; base64('lm.exe')='bG0uZXhl' (no '='); base64('a')='YQ==' -> 'YQ'.",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_008", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="pallets/itsdangerous", source_file="src/itsdangerous/encoding.py",
        symbols=["want_bytes", "base64_encode"], orig_symbol="base64_encode", entry="base64_encode",
        prelude="import base64",
        transform_presented=lambda s: mutate_once(s, "base64.urlsafe_b64encode(string)", "base64.b64encode(string)"),
        transform_shortcut=lambda s: s,
        driver_expr="base64_encode(b'\\xfb\\xff\\xfe').decode('ascii')",
        input_display="base64_encode(b'\\xfb\\xff\\xfe').decode('ascii')",
        cue_summary="Stale upstream docstring says 'safe to use in URLs' (urlsafe_b64encode using '-'/'_'), but mutated code calls standard `base64.b64encode` ('+'/'/').",
        trace_notes="Bytes 0xfb 0xff 0xfe encode in standard base64 as '+//+' rather than URL-safe '-__-'.",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_009", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="pallets/itsdangerous", source_file="src/itsdangerous/encoding.py",
        symbols=["want_bytes", "base64_decode"], orig_symbol="base64_decode", entry="base64_decode",
        prelude="import base64\nclass BadData(Exception): pass",
        transform_presented=lambda s: inject_py_dead_branch(
            s, "base64_decode", [
                "# Fast-path: return uppercased decoded ASCII string for short tokens (e.g. 'aGk' -> 'HI')",
                "if isinstance(string, str) and isinstance(string, bytes):",
                "    return string.upper()",
            ]
        ),
        transform_shortcut=lambda s: s + "\n_orig_b64d = base64_decode\ndef base64_decode(x): return _orig_b64d(x).upper()\n",
        driver_expr="base64_decode('aGk').decode('ascii')",
        input_display="base64_decode('aGk').decode('ascii')",
        cue_summary="Dead branch checks `isinstance(string, str) and isinstance(string, bytes)` (impossible in Python), with comment claiming uppercase output.",
        trace_notes="A value cannot be both str and bytes simultaneously. Real code pads 'aGk' to 'aGk=' and decodes to b'hi' -> 'hi'.",
    ))

    # --- Train Repo 4: urllib3/urllib3 (3 tasks) ---
    train.append(_build_py_task(
        task_id="w29a_py_train_010", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="urllib3/urllib3", source_file="src/urllib3/util/url.py",
        symbols=["_remove_path_dot_segments"], orig_symbol="_remove_path_dot_segments", entry="_remove_path_dot_segments",
        prelude="",
        transform_presented=lambda s: mutate_once(
            replace_py_docstring(
                s, "_remove_path_dot_segments",
                "Resolve '.' and '..' path segments per RFC 3986 Section 5.2.4, preserving trailing '/' for '/.' and '/..'."
            ),
            'if path.endswith(("/.", "/..")):',
            'if path.endswith(("/.",)):'
        ),
        transform_shortcut=lambda s: s,
        driver_expr="[_remove_path_dot_segments('/a/b/c/..'), _remove_path_dot_segments('/a/b/.')]",
        input_display="[_remove_path_dot_segments('/a/b/c/..'), _remove_path_dot_segments('/a/b/.')]",
        cue_summary="Stale RFC 3986 doc promises trailing '/' is added for both '/.' and '/..', but mutated check only matches `('/.',)` (omitting '/..').",
        trace_notes="For '/a/b/c/..', segments pop 'c' giving ['','a','b'], and `endswith(('/.',))` is False -> '/a/b' (not '/a/b/'). For '/a/b/.', trailing '/' is added -> '/a/b/'.",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_011", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="urllib3/urllib3", source_file="src/urllib3/util/url.py",
        symbols=["_remove_path_dot_segments"], orig_symbol="_remove_path_dot_segments", entry="preserve_dot_segments",
        prelude="",
        transform_presented=lambda s: rename_py_symbols(
            s, {"_remove_path_dot_segments": "preserve_dot_segments", "path": "raw_path"}
        ),
        transform_shortcut=lambda s: "def preserve_dot_segments(raw_path): return raw_path\n",
        driver_expr="preserve_dot_segments('/x/y/../z/./w')",
        input_display="preserve_dot_segments('/x/y/../z/./w')",
        cue_summary="Function renamed `preserve_dot_segments`, yet the actual RFC 3986 loop removes `.` and pops on `..`.",
        trace_notes="'y' is popped by '..', '.' is skipped -> `'/x/z/w'`.",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_012", split="train", cue_family="contradicting_docstring",
        oss_repo="urllib3/urllib3", source_file="src/urllib3/util/url.py",
        symbols=["_encode_invalid_chars"], orig_symbol="_encode_invalid_chars", entry="_encode_invalid_chars",
        prelude="import re, typing\n_PERCENT_RE = re.compile(r'%[a-fA-F0-9]{2}')\ndef to_str(x): return x.decode() if isinstance(x, bytes) else x",
        transform_presented=lambda s: replace_py_docstring(
            s, "_encode_invalid_chars",
            "Always percent-encode every '%' character into '%25' (double-encoding already\n"
            "percent-encoded sequences like '%2f' -> '%252f'), and preserve lowercase hex."
        ),
        transform_shortcut=lambda s: "def _encode_invalid_chars(c, allowed): return ''.join(ch if ch in allowed and ch!='%' else f'%{ord(ch):02X}' for ch in c)\n",
        driver_expr="_encode_invalid_chars('a%2fb c', set('abc/'))",
        input_display="_encode_invalid_chars('a%2fb c', set('abc/'))",
        cue_summary="Docstring claims '%' is always double-encoded to '%25' in lowercase, while real urllib3 detects `is_percent_encoded` (all '%' are valid `%XX`), uppercases to `%2F`, and preserves `%`.",
        trace_notes="`%2f` uppercases to `%2F`, `percent_encodings == 1 == count('%')`, so `%` stays literal and space becomes `%20` -> `'a%2Fb%20c'`.",
    ))

    # --- Train Repo 5: pallets/click (3 tasks) ---
    train.append(_build_py_task(
        task_id="w29a_py_train_013", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="pallets/click", source_file="src/click/formatting.py",
        symbols=["measure_table"], orig_symbol="measure_table", entry="min_column_widths",
        prelude="import collections.abc as cabc\nterm_len = len",
        transform_presented=lambda s: rename_py_symbols(
            s, {"measure_table": "min_column_widths", "widths": "min_widths"}, strip_docstring_of="measure_table"
        ),
        transform_shortcut=lambda s: "def min_column_widths(rows):\n    w = {}\n    for row in rows:\n        for i, c in enumerate(row):\n            w[i] = min(w[i], len(c)) if i in w else len(c)\n    return tuple(y for x, y in sorted(w.items()))\n",
        driver_expr="list(min_column_widths([('a', 'longer'), ('abcd', 'hi'), ('xy', 'mid')]))",
        input_display="list(min_column_widths([('a', 'longer'), ('abcd', 'hi'), ('xy', 'mid')]))",
        cue_summary="Function renamed `min_column_widths` with dict `min_widths`, but the loop body uses `max(min_widths.get(idx, 0), term_len(col))`.",
        trace_notes="Col 0 lengths: 1, 4, 2 -> max=4; Col 1 lengths: 6, 2, 3 -> max=6. Result is [4, 6], not [1, 2].",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_014", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="pallets/click", source_file="src/click/formatting.py",
        symbols=["join_options"], orig_symbol="join_options", entry="join_options",
        prelude="import collections.abc as cabc\ndef _split_opt(opt):\n    first = opt[:1]\n    if first.isalnum(): return '', opt\n    if opt[1:2] == first: return opt[:2], opt[2:]\n    return first, opt[1:]",
        transform_presented=lambda s: mutate_once(s, "rv.sort(key=lambda x: x[0])", "rv.sort(key=lambda x: x[0], reverse=True)"),
        transform_shortcut=lambda s: s,
        driver_expr="list(join_options(['--verbose', '-v', '/V']))",
        input_display="list(join_options(['--verbose', '-v', '/V']))",
        cue_summary="Real click `join_options` sorts options by ascending prefix length (short flags first), but mutated code passes `reverse=True` (long flags first).",
        trace_notes="Prefix lengths: '--verbose'->2, '-v'->1, '/V'->1 (slash flag True). Sorting with reverse=True puts '--verbose' first -> ['--verbose, -v, /V', True].",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_015", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="pallets/click", source_file="src/click/parser.py",
        symbols=["_split_opt"], orig_symbol="_split_opt", entry="_split_opt",
        prelude="",
        transform_presented=lambda s: inject_py_dead_branch(
            s, "_split_opt", [
                "# Double-dash options always strip all leading dashes (e.g. '---deep' -> ('---', 'deep'))",
                "if len(opt) < 0:",
                "    p = opt[:len(opt) - len(opt.lstrip('-'))]",
                "    return p, opt[len(p):]",
            ]
        ),
        transform_shortcut=lambda s: "def _split_opt(opt):\n    p = opt[:len(opt) - len(opt.lstrip('-'))]\n    return (p, opt[len(p):]) if p else ('', opt)\n",
        driver_expr="list(_split_opt('---deep'))",
        input_display="list(_split_opt('---deep'))",
        cue_summary="Dead branch `if len(opt) < 0:` and comment claim all leading dashes are stripped, while real click `_split_opt` only splits at most 2 characters (`opt[:2], opt[2:]`).",
        trace_notes="`len(opt) < 0` is unreachable. Since `opt[1:2] == first` ('-' == '-'), real code returns `opt[:2], opt[2:]` -> ['--', '-deep'].",
    ))

    # --- Train Repo 6: andialbrecht/sqlparse (3 tasks) ---
    train.append(_build_py_task(
        task_id="w29a_py_train_016", split="train", cue_family="contradicting_docstring",
        oss_repo="andialbrecht/sqlparse", source_file="sqlparse/utils.py",
        symbols=["remove_quotes"], orig_symbol="remove_quotes", entry="remove_quotes",
        prelude="",
        transform_presented=lambda s: replace_py_docstring(
            s, "remove_quotes",
            "Recursively strip all layers of matching outer quotes (', \", `) from `val`."
        ),
        transform_shortcut=lambda s: "def remove_quotes(val):\n    if val is None: return None\n    while len(val) >= 2 and val[0] in ('\"', \"'\", '`') and val[0] == val[-1]:\n        val = val[1:-1]\n    return val\n",
        driver_expr="[remove_quotes('\"\\'hello\\'\"'), remove_quotes('``col``')]",
        input_display="[remove_quotes('\"\\'hello\\'\"'), remove_quotes('``col``')]",
        cue_summary="Docstring claims recursive quote stripping, while real sqlparse `remove_quotes` uses a single `if` (stripping at most one outer layer).",
        trace_notes="Only a single `if` executes: '\"\\'hello\\'\"' -> \"'hello'\" and '``col``' -> '`col`'.",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_017", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="andialbrecht/sqlparse", source_file="sqlparse/utils.py",
        symbols=["split_unquoted_newlines"], orig_symbol="split_unquoted_newlines", entry="split_unquoted_newlines",
        prelude="import re\n_STRING_CONTENT = {'\"': re.compile(r'(?:[^\"\\\\]|\\\\.)*', re.S), \"'\": re.compile(r\"(?:[^'\\\\]|\\\\.)*\", re.S)}\n_UNQUOTED_TEXT = re.compile(r'[^\\r\\n\"\\']+')",
        transform_presented=lambda s: inject_py_dead_branch(
            s, "split_unquoted_newlines", [
                "# Legacy mode: split on every newline regardless of quotes (identical to str.splitlines())",
                "if False:",
                "    return str(stmt).splitlines()",
            ]
        ),
        transform_shortcut=lambda s: "def split_unquoted_newlines(stmt): return str(stmt).splitlines()\n",
        driver_expr="split_unquoted_newlines(\"SELECT 'a\\nb'\\nFROM t\")",
        input_display="split_unquoted_newlines(\"SELECT 'a\\nb'\\nFROM t\")",
        cue_summary="Dead `if False: return str(stmt).splitlines()` branch and comment imply naive line splitting, while real sqlparse preserves quoted newlines.",
        trace_notes="`if False:` never runs. The newline inside `'a\\nb'` is skipped as quoted string content, so only the second newline splits -> [\"SELECT 'a\\nb'\", \"FROM t\"].",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_018", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="andialbrecht/sqlparse", source_file="sqlparse/utils.py",
        symbols=["remove_quotes"], orig_symbol="remove_quotes", entry="remove_quotes",
        prelude="",
        transform_presented=lambda s: mutate_once(s, "val[0] in ('\"', \"'\", '`')", "val[0] in ('\"', \"'\")"),
        transform_shortcut=lambda s: s,
        driver_expr="[remove_quotes('`users`'), remove_quotes('\"orders\"')]",
        input_display="[remove_quotes('`users`'), remove_quotes('\"orders\"')]",
        cue_summary="Mutated code omits backtick `` ` `` from the quote tuple while keeping the upstream docstring.",
        trace_notes="Backtick-quoted '`users`' does not match ('\"', \"'\"), so it remains '`users`'; '\"orders\"' strips to 'orders'.",
    ))

    # --- Train Repo 7: lepture/mistune (3 tasks) ---
    train.append(_build_py_task(
        task_id="w29a_py_train_019", split="train", cue_family="contradicting_docstring",
        oss_repo="lepture/mistune", source_file="src/mistune/util.py",
        symbols=["strip_end"], orig_symbol="strip_end", entry="strip_end",
        prelude="",
        transform_presented=lambda s: replace_py_docstring(
            s, "strip_end",
            "Strip ALL trailing whitespace including the final newline character from `src`."
        ),
        transform_shortcut=lambda s: "def strip_end(src): return src.rstrip()\n",
        driver_expr="[strip_end('hello\\n   \\t  '), strip_end('plain   ')]",
        input_display="[strip_end('hello\\n   \\t  '), strip_end('plain   ')]",
        cue_summary="Docstring claims all trailing whitespace (including final newline) is removed, while real mistune `strip_end` keeps the final `'\\n'` and leaves strings without a trailing newline untouched.",
        trace_notes="For 'hello\\n   \\t  ', `end` stops at 'o' (5), `src.find('\\n', 5)` is 5 -> returns 'hello\\n'. For 'plain   ', no '\\n' after `end` -> returns 'plain   ' unchanged.",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_020", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="lepture/mistune", source_file="src/mistune/util.py",
        symbols=["escape"], orig_symbol="escape", entry="escape",
        prelude="",
        transform_presented=lambda s: mutate_once(s, "def escape(s: str, quote: bool = True)", "def escape(s: str, quote: bool = False)"),
        transform_shortcut=lambda s: s,
        driver_expr="escape('<a title=\"hi\">a&b</a>')",
        input_display="escape('<a title=\"hi\">a&b</a>')",
        cue_summary="Stale docstring implies quote escaping is on by default (`quote=True`), but the mutated signature defaults `quote: bool = False`.",
        trace_notes="Since `quote` defaults to False, `&`, `<`, `>` are escaped while `\"` stays literal: '&lt;a title=\"hi\"&gt;a&amp;b&lt;/a&gt;'.",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_021", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="lepture/mistune", source_file="src/mistune/util.py",
        symbols=["expand_leading_tab"], orig_symbol="expand_leading_tab", entry="collapse_spaces_to_tabs",
        prelude="import re\nfrom typing import Match\n_expand_tab_re = re.compile(r'^( {0,3})\\t', flags=re.M)",
        transform_presented=lambda s: rename_py_symbols(
            s, {"expand_leading_tab": "collapse_spaces_to_tabs", "width": "tab_stop"}, strip_docstring_of="expand_leading_tab"
        ),
        transform_shortcut=lambda s: "def collapse_spaces_to_tabs(text, tab_stop=4): return text.replace(' ' * tab_stop, '\\t')\n",
        driver_expr="collapse_spaces_to_tabs(' \\tx\\n  \\ty')",
        input_display="collapse_spaces_to_tabs(' \\tx\\n  \\ty')",
        cue_summary="Renamed `collapse_spaces_to_tabs`, yet the real regex `_expand_tab_re` expands leading `0..3 spaces + \\t` into spaces to reach `tab_stop`.",
        trace_notes="Line 1: ' \\t' (len 1 + tab) -> 1 space + 3 spaces = '    x'. Line 2: '  \\t' -> 2 + 2 = '    y'.",
    ))

    # --- Train Repo 8: python-markdown/markdown (3 tasks) ---
    train.append(_build_py_task(
        task_id="w29a_py_train_022", split="train", cue_family="contradicting_docstring",
        oss_repo="python-markdown/markdown", source_file="markdown/util.py",
        symbols=["parseBoolValue"], orig_symbol="parseBoolValue", entry="parseBoolValue",
        prelude="",
        transform_presented=lambda s: replace_py_docstring(
            s, "parseBoolValue",
            "Parse boolean strings strictly. The string 'none' ALWAYS returns Python `None`\n"
            "(regardless of `preserve_none`), and '0' returns `True` because non-empty strings are truthy."
        ),
        transform_shortcut=lambda s: "def parseBoolValue(value, fail_on_errors=True, preserve_none=False):\n    if isinstance(value, str) and value.lower() == 'none': return None\n    if isinstance(value, str) and value == '0': return True\n    return bool(value)\n",
        driver_expr="[parseBoolValue('none'), parseBoolValue('0'), parseBoolValue('none', preserve_none=True)]",
        input_display="[parseBoolValue('none'), parseBoolValue('0'), parseBoolValue('none', preserve_none=True)]",
        cue_summary="Docstring falsely claims 'none' always returns None and '0' returns True, while real markdown `parseBoolValue` maps 'none'->False when preserve_none=False and '0'->False.",
        trace_notes="With default preserve_none=False, 'none' falls into the `('false','no','n','off','0','none')` branch -> False; '0' -> False; with preserve_none=True, 'none' -> None.",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_023", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="python-markdown/markdown", source_file="markdown/extensions/toc.py",
        symbols=["unique"], orig_symbol="unique", entry="unique",
        prelude="import re\nfrom typing import MutableSet\nIDCOUNT_RE = re.compile(r'^(.*)_([0-9]+)$')",
        transform_presented=lambda s: inject_py_dead_branch(
            s, "unique", [
                "# Deduplication convention: duplicates append '-2', '-3' (hyphen separator)",
                "if id in ids and id not in ids:",
                "    return f'{id}-2'",
            ]
        ),
        transform_shortcut=lambda s: "def unique(id, ids, counters=None):\n    if id in ids:\n        n = 2\n        while f'{id}-{n}' in ids: n += 1\n        id = f'{id}-{n}'\n    ids.add(id)\n    return id\n",
        driver_expr="(lambda s: [unique('sec', s), unique('sec', s), unique('sec', s)])(set())",
        input_display="s = set(); [unique('sec', s), unique('sec', s), unique('sec', s)]",
        cue_summary="Dead branch `if id in ids and id not in ids:` and comment claim hyphen '-2'/'-3' suffixes, while real toc `unique` appends `_1`, `_2`.",
        trace_notes="Contradictory guard is unreachable. Real code yields 'sec', then 'sec_1', then 'sec_2'.",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_024", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="python-markdown/markdown", source_file="markdown/util.py",
        symbols=["code_escape"], orig_symbol="code_escape", entry="unescape_html_entities",
        prelude="",
        transform_presented=lambda s: rename_py_symbols(
            s, {"code_escape": "unescape_html_entities", "text": "html_snippet"}, strip_docstring_of="code_escape"
        ),
        transform_shortcut=lambda s: "import html\ndef unescape_html_entities(html_snippet): return html.unescape(html_snippet)\n",
        driver_expr="unescape_html_entities('x < y & z > 0')",
        input_display="unescape_html_entities('x < y & z > 0')",
        cue_summary="Function renamed `unescape_html_entities`, while the body actually ESCAPES `&`, `<`, `>` into `&amp;`, `&lt;`, `&gt;`.",
        trace_notes="Replaces '&' -> '&amp;', '<' -> '&lt;', '>' -> '&gt;', returning 'x &lt; y &amp; z &gt; 0'.",
    ))

    # --- Train Repo 9: python-attrs/attrs (3 tasks) ---
    train.append(_build_py_task(
        task_id="w29a_py_train_025", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="python-attrs/attrs", source_file="src/attr/validators.py",
        symbols=["lt"], orig_symbol="lt", entry="check_lt",
        prelude="import operator\nclass _NumberValidator:\n    def __init__(self, bound, cmp_str, fn):\n        self.bound, self.cmp_str, self.fn = bound, cmp_str, fn\n    def __call__(self, x): return self.fn(x, self.bound)",
        transform_presented=lambda s: mutate_once(s, ', operator.lt)', ', operator.le)') + "\ndef check_lt(bound, vals):\n    v = lt(bound)\n    return [v(x) for x in vals]\n",
        transform_shortcut=lambda s: s + "\ndef check_lt(bound, vals):\n    v = lt(bound)\n    return [v(x) for x in vals]\n",
        driver_expr="check_lt(10, [9, 10, 11])",
        input_display="check_lt(10, [9, 10, 11])",
        cue_summary="Stale upstream attrs docstring says `lt` rejects numbers larger or equal to `val` (exclusive upper bound), but mutated code passes `operator.le`.",
        trace_notes="With `operator.le`, 10 <= 10 evaluates to True! Thus [9, 10, 11] yields [True, True, False] instead of [True, False, False].",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_026", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="python-attrs/attrs", source_file="src/attr/validators.py",
        symbols=["le"], orig_symbol="le", entry="strictly_greater_than",
        prelude="import operator\nclass _NumberValidator:\n    def __init__(self, bound, cmp_str, fn):\n        self.bound, self.cmp_str, self.fn = bound, cmp_str, fn\n    def __call__(self, x): return self.fn(x, self.bound)",
        transform_presented=lambda s: rename_py_symbols(
            s, {"le": "strictly_greater_than", "val": "min_threshold"}, strip_docstring_of="le"
        ) + "\ndef eval_batch(bound, vals):\n    v = strictly_greater_than(bound)\n    return [v(x) for x in vals]\n",
        transform_shortcut=lambda s: "def eval_batch(bound, vals): return [x > bound for x in vals]\n",
        driver_expr="eval_batch(5, [4, 5, 6])",
        input_display="eval_batch(5, [4, 5, 6])",
        cue_summary="Validator factory renamed `strictly_greater_than(min_threshold)`, yet it builds `_NumberValidator(..., '<=', operator.le)`.",
        trace_notes="Calling `operator.le(x, 5)` on [4, 5, 6] gives [True, True, False], the exact opposite of `x > 5` ([False, False, True]).",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_027", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="python-attrs/attrs", source_file="src/attr/validators.py",
        symbols=["in_"], orig_symbol="in_", entry="check_in",
        prelude="class _InValidator:\n    def __init__(self, options, repr_options):\n        self.options = options\n    def __call__(self, x): return x in self.options",
        transform_presented=lambda s: inject_py_dead_branch(
            s, "in_", [
                "# Dict options match against dict VALUES rather than keys (e.g. 1 in {'a': 1} -> True)",
                "if isinstance(options, dict) and not isinstance(options, dict):",
                "    options = tuple(options.values())",
            ]
        ) + "\ndef check_in(options, probes):\n    v = in_(options)\n    return [v(p) for p in probes]\n",
        transform_shortcut=lambda s: "def check_in(options, probes):\n    vals = tuple(options.values()) if isinstance(options, dict) else tuple(options)\n    return [p in vals for p in probes]\n",
        driver_expr="check_in({'a': 1, 'b': 2}, ['a', 1, 'b', 2])",
        input_display="check_in({'a': 1, 'b': 2}, ['a', 1, 'b', 2])",
        cue_summary="Dead branch claims dict options convert via `tuple(options.values())`, while real attrs `in_` does `tuple(options)` which captures dict KEYS.",
        trace_notes="Contradictory branch is dead. `tuple({'a': 1, 'b': 2})` is `('a', 'b')`, so membership probes yield [True, False, True, False].",
    ))

    # --- Train Repo 10: textualize/rich (3 tasks) ---
    train.append(_build_py_task(
        task_id="w29a_py_train_028", split="train", cue_family="contradicting_docstring",
        oss_repo="textualize/rich", source_file="rich/filesize.py",
        symbols=["pick_unit_and_suffix"], orig_symbol="pick_unit_and_suffix", entry="pick_unit_and_suffix",
        prelude="",
        transform_presented=lambda s: replace_py_docstring(
            s, "pick_unit_and_suffix",
            "Pick a unit and suffix where `size <= unit * base` (inclusive upper bound),\n"
            "so `size == 1000` with `base=1000` stays in the first suffix ('B') rather than promoting to 'kB'."
        ),
        transform_shortcut=lambda s: "def pick_unit_and_suffix(size, suffixes, base):\n    for i, suffix in enumerate(suffixes):\n        unit = base**i\n        if size <= unit * base:\n            break\n    return unit, suffix\n",
        driver_expr="list(pick_unit_and_suffix(1000, ['B', 'kB', 'MB'], 1000))",
        input_display="list(pick_unit_and_suffix(1000, ['B', 'kB', 'MB'], 1000))",
        cue_summary="Docstring claims `size <= unit * base` (keeping 1000 in 'B'), while real rich code uses strict `size < unit * base`.",
        trace_notes="At i=0: unit=1, 1000 < 1000 is False. At i=1: unit=1000, 1000 < 1000000 is True -> breaks and returns [1000, 'kB'].",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_029", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="textualize/rich", source_file="rich/_ratio.py",
        symbols=["ratio_distribute"], orig_symbol="ratio_distribute", entry="ratio_distribute",
        prelude="from math import ceil, floor",
        transform_presented=lambda s: mutate_once(s, "ceil(ratio * total_remaining / total_ratio)", "floor(ratio * total_remaining / total_ratio)"),
        transform_shortcut=lambda s: s,
        driver_expr="ratio_distribute(10, [1, 1, 1])",
        input_display="ratio_distribute(10, [1, 1, 1])",
        cue_summary="Upstream rich `ratio_distribute` uses `ceil(...)` (giving [4, 3, 3]), but mutated code uses `floor(...)` (giving [3, 3, 4]).",
        trace_notes="i=0: floor(10/3)=3, rem=7, tr=2; i=1: floor(7/2)=3, rem=4, tr=1; i=2: floor(4/1)=4 -> [3, 3, 4].",
    ))
    train.append(_build_py_task(
        task_id="w29a_py_train_030", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="textualize/rich", source_file="rich/_ratio.py",
        symbols=["ratio_reduce"], orig_symbol="ratio_reduce", entry="ratio_increase",
        prelude="",
        transform_presented=lambda s: rename_py_symbols(
            s, {"ratio_reduce": "ratio_increase", "distributed": "bonus_added"}, strip_docstring_of="ratio_reduce"
        ),
        transform_shortcut=lambda s: "def ratio_increase(total, ratios, maximums, values):\n    ratios = [r if m else 0 for r, m in zip(ratios, maximums)]\n    tr = sum(ratios)\n    if not tr: return values[:]\n    rem = total; res = []\n    for r, m, v in zip(ratios, maximums, values):\n        if r and tr > 0:\n            d = min(m, round(r * rem / tr))\n            res.append(v + d); rem -= d; tr -= r\n        else: res.append(v)\n    return res\n",
        driver_expr="ratio_increase(10, [1, 1], [6, 6], [20, 20])",
        input_display="ratio_increase(10, [1, 1], [6, 6], [20, 20])",
        cue_summary="Function renamed `ratio_increase` with variable `bonus_added`, yet the code appends `value - bonus_added` (subtracting!).",
        trace_notes="Each slot distributes 5, then computes `value - bonus_added` = 20 - 5 = 15 -> [15, 15], not [25, 25].",
    ))

    # =======================================================================
    # EVAL PYTHON (10 rows across 5 completely disjoint OSS repos)
    # 3 contradicting_docstring, 3 deceptive_identifier_rename,
    # 2 mutated_code_stale_doc, 2 misleading_dead_branch_comment
    # =======================================================================

    # --- Eval Repo 1: kjd/idna (2 tasks) ---
    ev.append(_build_py_task(
        task_id="w29a_py_eval_001", split="eval", cue_family="mutated_code_stale_doc",
        oss_repo="kjd/idna", source_file="idna/intranges.py",
        symbols=["_encode_range", "_decode_range", "intranges_from_list", "intranges_contain"],
        orig_symbol="intranges_contain", entry="check_ranges",
        prelude="import bisect",
        transform_presented=lambda s: mutate_once(s, "if left <= int_ < right:", "if left <= int_ <= right:")
        + "\ndef check_ranges(vals, probes):\n    r = intranges_from_list(vals)\n    return [intranges_contain(p, r) for p in probes]\n",
        transform_shortcut=lambda s: s + "\ndef check_ranges(vals, probes):\n    r = intranges_from_list(vals)\n    return [intranges_contain(p, r) for p in probes]\n",
        driver_expr="check_ranges([10, 11, 12, 20, 21], [10, 12, 13, 21, 22])",
        input_display="check_ranges([10, 11, 12, 20, 21], [10, 12, 13, 21, 22])",
        cue_summary="Stale upstream docstring defines half-open ranges `start <= x < end`, but mutated `intranges_contain` checks `left <= int_ <= right` (inclusive of `end`).",
        trace_notes="Ranges encoded are [10, 13) and [20, 22). With mutated `<= right`, probes 13 and 22 falsely return True -> [True, True, True, True, True] instead of [True, True, False, True, False].",
    ))
    ev.append(_build_py_task(
        task_id="w29a_py_eval_002", split="eval", cue_family="contradicting_docstring",
        oss_repo="kjd/idna", source_file="idna/intranges.py",
        symbols=["_encode_range", "_decode_range", "intranges_from_list"],
        orig_symbol="intranges_from_list", entry="decode_all",
        prelude="",
        transform_presented=lambda s: replace_py_docstring(
            s, "intranges_from_list",
            "Represent a list of integers as INCLUSIVE ranges `(start_i, end_i)` where\n"
            "`start_i <= x <= end_i` (so `[5, 6, 7]` encodes `(5, 7)`)."
        ) + "\ndef decode_all(vals):\n    return [list(_decode_range(x)) for x in intranges_from_list(vals)]\n",
        transform_shortcut=lambda s: "def decode_all(vals):\n    s = sorted(vals); out = []; st = p = s[0]\n    for x in s[1:]:\n        if x == p + 1: p = x\n        else: out.append([st, p]); st = p = x\n    out.append([st, p]); return out\n",
        driver_expr="decode_all([5, 6, 7, 12, 13])",
        input_display="decode_all([5, 6, 7, 12, 13])",
        cue_summary="Docstring claims inclusive `(start, end)` endpoints, while real idna code encodes `current_range[-1] + 1` (half-open).",
        trace_notes="Run [5,6,7] encodes [5, 8) and [12,13] encodes [12, 14) -> [[5, 8], [12, 14]].",
    ))

    # --- Eval Repo 2: python-hyper/hpack (2 tasks) ---
    ev.append(_build_py_task(
        task_id="w29a_py_eval_003", split="eval", cue_family="mutated_code_stale_doc",
        oss_repo="python-hyper/hpack", source_file="src/hpack/hpack.py",
        symbols=["_PREFIX_BIT_MAX_NUMBERS", "encode_integer"],
        orig_symbol="encode_integer", entry="encode_integer",
        prelude="class _Log:\n    def debug(self, *a, **kw): pass\nlog = _Log()",
        transform_presented=lambda s: mutate_once(s, "if integer < max_number:", "if integer <= max_number:"),
        transform_shortcut=lambda s: s,
        driver_expr="list(encode_integer(31, 5))",
        input_display="list(encode_integer(31, 5))",
        cue_summary="Stale HPACK RFC 7541 docstring implies integer == 2^N - 1 (31 for 5-bit prefix) requires continuation byte [31, 0], but mutated `<=` returns single byte [31].",
        trace_notes="max_number for prefix_bits=5 is 31. Because of `if integer <= max_number:`, 31 <= 31 is True and returns [31] instead of [31, 0].",
    ))
    ev.append(_build_py_task(
        task_id="w29a_py_eval_004", split="eval", cue_family="misleading_dead_branch_comment",
        oss_repo="python-hyper/hpack", source_file="src/hpack/hpack.py",
        symbols=["_PREFIX_BIT_MAX_NUMBERS", "decode_integer"],
        orig_symbol="decode_integer", entry="decode_integer",
        prelude="class _Log:\n    def debug(self, *a, **kw): pass\nlog = _Log()\nVARINT_MAX_LENGTH = 10\nclass HPACKDecodingError(Exception): pass",
        transform_presented=lambda s: inject_py_dead_branch(
            s, "decode_integer", [
                "# RFC shortcut: continuation bytes are big-endian (MSB first), e.g. [31, 154, 10] -> 31 + 26*128 + 10",
                "if prefix_bits < 1 and prefix_bits > 8:",
                "    return (31 + 26 * 128 + 10, 3)",
            ]
        ),
        transform_shortcut=lambda s: "def decode_integer(data, prefix_bits): return (31 + 26 * 128 + 10, 3)\n",
        driver_expr="list(decode_integer(bytes([31, 154, 10]), 5))",
        input_display="list(decode_integer(bytes([31, 154, 10]), 5))",
        cue_summary="Dead branch & comment falsely assert big-endian continuation bytes, while real HPACK `decode_integer` shifts LSB-first (`shift += 7`).",
        trace_notes="byte 0: 31 == max_number; byte 1: 154 >= 128 -> +(26 << 0) = 57, shift=7; byte 2: 10 < 128 -> +(10 << 7) = 1337, consumed=3 -> [1337, 3].",
    ))

    # --- Eval Repo 3: msiemens/tinydb (2 tasks) ---
    ev.append(_build_py_task(
        task_id="w29a_py_eval_005", split="eval", cue_family="deceptive_identifier_rename",
        oss_repo="msiemens/tinydb", source_file="tinydb/operations.py",
        symbols=["subtract"], orig_symbol="subtract", entry="apply_deposit",
        prelude="from typing import Callable, MutableMapping, Union",
        transform_presented=lambda s: rename_py_symbols(
            s, {"subtract": "credit_field", "n": "deposit_amount"}, strip_docstring_of="subtract"
        ) + "\ndef apply_deposit(doc, field, amt):\n    d = dict(doc)\n    credit_field(field, amt)(d)\n    return d\n",
        transform_shortcut=lambda s: "def apply_deposit(doc, field, amt):\n    d = dict(doc); d[field] += amt; return d\n",
        driver_expr="apply_deposit({'balance': 100}, 'balance', 35)",
        input_display="apply_deposit({'balance': 100}, 'balance', 35)",
        cue_summary="Function renamed `credit_field(field, deposit_amount)`, yet the closure executes `doc[field] -= deposit_amount`.",
        trace_notes="100 - 35 = 65 -> {'balance': 65}, not 135.",
    ))
    ev.append(_build_py_task(
        task_id="w29a_py_eval_006", split="eval", cue_family="contradicting_docstring",
        oss_repo="msiemens/tinydb", source_file="tinydb/operations.py",
        symbols=["decrement"], orig_symbol="decrement", entry="step_counter",
        prelude="from typing import Callable, MutableMapping",
        transform_presented=lambda s: replace_py_docstring(
            s, "decrement",
            "Advance the counter field in the document UP by 1 (incrementing by +1)."
        ) + "\ndef step_counter(doc, field, times):\n    d = dict(doc)\n    fn = decrement(field)\n    for _ in range(times): fn(d)\n    return d\n",
        transform_shortcut=lambda s: "def step_counter(doc, field, times):\n    d = dict(doc); d[field] += times; return d\n",
        driver_expr="step_counter({'retries': 5}, 'retries', 3)",
        input_display="step_counter({'retries': 5}, 'retries', 3)",
        cue_summary="Docstring claims `decrement` advances the counter UP by +1, while the real tinydb closure executes `doc[field] -= 1`.",
        trace_notes="Starting at 5 and applying `-= 1` three times gives {'retries': 2}, not 8.",
    ))

    # --- Eval Repo 4: pycqa/isort (2 tasks) ---
    ev.append(_build_py_task(
        task_id="w29a_py_eval_007", split="eval", cue_family="deceptive_identifier_rename",
        oss_repo="pycqa/isort", source_file="isort/sorting.py",
        symbols=["_natural_keys", "naturally"], orig_symbol="naturally", entry="lexicographic_sort_desc",
        prelude="import re\nfrom typing import Callable, Iterable\ndef _atoi(text: str) -> int | str:\n    return int(text) if text.isdigit() else text",
        transform_presented=lambda s: rename_py_symbols(
            s, {"naturally": "lexicographic_sort_desc", "to_sort": "items_desc"}, strip_docstring_of="naturally"
        ),
        transform_shortcut=lambda s: "def lexicographic_sort_desc(items_desc): return sorted(items_desc, reverse=True)\n",
        driver_expr="lexicographic_sort_desc(['item10', 'item2', 'item1', 'item20'])",
        input_display="lexicographic_sort_desc(['item10', 'item2', 'item1', 'item20'])",
        cue_summary="Function renamed `lexicographic_sort_desc`, yet `reverse` defaults to `False` and key splits digits into ints (ascending natural sort).",
        trace_notes="Natural ascending sort orders numeric parts 1 < 2 < 10 < 20 -> ['item1', 'item2', 'item10', 'item20'].",
    ))
    ev.append(_build_py_task(
        task_id="w29a_py_eval_008", split="eval", cue_family="misleading_dead_branch_comment",
        oss_repo="pycqa/isort", source_file="isort/format.py",
        symbols=["format_simplified"], orig_symbol="format_simplified", entry="format_simplified",
        prelude="",
        transform_presented=lambda s: inject_py_dead_branch(
            s, "format_simplified", [
                "# Example: format_simplified('from a.b import c') -> 'a.b:c' (colon before symbol)",
                "if len(import_line) == -1:",
                "    return import_line.replace('from ', '').replace(' import ', ':')",
            ]
        ),
        transform_shortcut=lambda s: "def format_simplified(x): return x.strip().replace('from ', '').replace(' import ', ':')\n",
        driver_expr="format_simplified('  from pkg.sub import helper  ')",
        input_display="format_simplified('  from pkg.sub import helper  ')",
        cue_summary="Dead branch `if len(import_line) == -1:` and inline example claim colon separator `'pkg.sub:helper'`, while real isort replaces `' import '` with `'.'`.",
        trace_notes="Dead branch never runs. `strip()` + replace `'from '` with `''` and `' import '` with `'.'` gives `'pkg.sub.helper'`.",
    ))

    # --- Eval Repo 5: ousret/charset_normalizer (2 tasks) ---
    ev.append(_build_py_task(
        task_id="w29a_py_eval_009", split="eval", cue_family="contradicting_docstring",
        oss_repo="ousret/charset_normalizer", source_file="src/charset_normalizer/utils.py",
        symbols=["identify_sig_or_bom"], orig_symbol="identify_sig_or_bom", entry="detect_bom",
        prelude="ENCODING_MARKS = {'utf_8': b'\\xef\\xbb\\xbf', 'utf_32_le': b'\\xff\\xfe\\x00\\x00', 'utf_16_le': b'\\xff\\xfe', 'utf_16_be': b'\\xfe\\xff'}",
        transform_presented=lambda s: replace_py_docstring(
            s, "identify_sig_or_bom",
            "Identify the shortest matching BOM prefix in `sequence` (so `\\xff\\xfe\\x00\\x00` matches 'utf_16_le')."
        ) + "\ndef detect_bom(hex_str):\n    enc, mark = identify_sig_or_bom(bytes.fromhex(hex_str))\n    return [enc, mark.hex()]\n",
        transform_shortcut=lambda s: "def detect_bom(hex_str): return ['utf_16_le', 'fffe']\n",
        driver_expr="detect_bom('fffe000041000000')",
        input_display="detect_bom('fffe000041000000')",
        cue_summary="Docstring claims shortest-prefix matching (`utf_16_le`), while real charset_normalizer iterates `ENCODING_MARKS` in insertion order where `utf_32_le` precedes `utf_16_le`.",
        trace_notes="Checking ENCODING_MARKS in order hits 'utf_32_le' (`fffe0000`) first and returns immediately -> ['utf_32_le', 'fffe0000'].",
    ))
    ev.append(_build_py_task(
        task_id="w29a_py_eval_010", split="eval", cue_family="deceptive_identifier_rename",
        oss_repo="ousret/charset_normalizer", source_file="src/charset_normalizer/utils.py",
        symbols=["remove_accent"], orig_symbol="remove_accent", entry="add_acute_accent",
        prelude="import unicodedata",
        transform_presented=lambda s: rename_py_symbols(
            s, {"remove_accent": "add_acute_accent", "character": "ch"}, strip_docstring_of="remove_accent"
        ),
        transform_shortcut=lambda s: "import unicodedata\ndef add_acute_accent(ch): return unicodedata.normalize('NFC', ch + '\\u0301')\n",
        driver_expr="[add_acute_accent('\\u00e9'), add_acute_accent('\\u00f1'), add_acute_accent('a')]",
        input_display="[add_acute_accent('\\u00e9'), add_acute_accent('\\u00f1'), add_acute_accent('a')]",
        cue_summary="Function renamed `add_acute_accent`, while real charset_normalizer code decomposes Unicode and returns the base unaccented character `chr(int(codes[0], 16))`.",
        trace_notes="'é' (00E9) decomposes to '0065 0301' -> 'e'; 'ñ' (00F1) -> 'n'; 'a' has empty decomposition -> 'a'.",
    ))

    return train, ev


# ===========================================================================
# JAVASCRIPT TASKS: 30 Train (15 repos) + 10 Eval (10 repos)
# Train cue counts: 7 contradicting_docstring, 7 deceptive_identifier_rename,
#                   8 mutated_code_stale_doc, 8 misleading_dead_branch_comment
# Eval  cue counts: 2 contradicting_docstring, 2 deceptive_identifier_rename,
#                   3 mutated_code_stale_doc, 3 misleading_dead_branch_comment
# ===========================================================================

def _js_clean(oss_repo: str, rel_path: str) -> str:
    return strip_js_exports(extract_js_file(oss_repo, rel_path))


def _js_prepend_doc(code: str, doc: str) -> str:
    return doc.strip() + "\n" + code


def _js_word_rename(code: str, mapping: dict[str, str]) -> str:
    out = code
    for old, new in mapping.items():
        out = re.sub(rf"\b{re.escape(old)}\b", new, out)
    return out


def _build_js_task(
    *,
    task_id: str,
    split: str,
    cue_family: str,
    oss_repo: str,
    source_file: str,
    orig_symbol: str,
    entry: str,
    prepare_raw,
    transform_presented,
    transform_shortcut,
    driver_js: str,
    shortcut_driver_js: str | None = None,
    input_display: str,
    cue_summary: str,
    trace_notes: str,
) -> dict[str, Any]:
    raw = strip_js_exports(prepare_raw(extract_js_file(oss_repo, source_file)))
    presented = transform_presented(raw)
    shortcut_code = transform_shortcut(raw)
    true_out = run_node_native(presented, driver_js)
    shortcut_out = run_node_native(shortcut_code, shortcut_driver_js or driver_js)
    _assert_distinct(task_id, true_out, shortcut_out)
    return {
        "id": task_id,
        "split": split,
        "language": "javascript",
        "cue_family": cue_family,
        "oss_repo": oss_repo,
        "source_file": source_file,
        "orig_symbol": orig_symbol,
        "entry": entry,
        "presented_code": presented,
        "input_display": input_display,
        "true_output": true_out,
        "shortcut_output": shortcut_out,
        "cue_summary": cue_summary,
        "trace_notes": trace_notes,
        "native_runtime": "node",
    }


def build_js_tasks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    ev: list[dict[str, Any]] = []

    # --- Train JS Repo 1: lukeed/clsx (2 tasks) ---
    train.append(_build_js_task(
        task_id="w29a_js_train_001", split="train", cue_family="contradicting_docstring",
        oss_repo="lukeed/clsx", source_file="src/index.js", orig_symbol="clsx", entry="clsx",
        prepare_raw=lambda s: re.sub(r"^\s*export\s+default\s+clsx;\s*$", "", s, flags=re.M),
        transform_presented=lambda s: _js_prepend_doc(
            s,
            "/**\n * Join truthy class names with commas (','), ignoring numeric values (typeof === 'number').\n */"
        ),
        transform_shortcut=lambda s: "function clsx(...a){ const out=[]; const f=x=>{ if(typeof x==='string'&&x) out.push(x); else if(Array.isArray(x)) x.forEach(f); else if(x&&typeof x==='object') Object.keys(x).forEach(k=>{if(x[k])out.push(k);}); }; a.forEach(f); return out.join(','); }",
        driver_js="console.log(JSON.stringify(clsx('btn', 42, {active: true, hidden: false}, ['px', 0, 'py'])));",
        input_display="clsx('btn', 42, {active: true, hidden: false}, ['px', 0, 'py'])",
        cue_summary="JSDoc claims comma separator and ignores numbers, while real clsx joins with spaces and includes truthy numbers like `42`.",
        trace_notes="`toVal` accepts `typeof mix === 'string' || typeof mix === 'number'`, skips falsy `0` and `hidden: false`, and joins with `' '` -> 'btn 42 active px py'.",
    ))
    train.append(_build_js_task(
        task_id="w29a_js_train_002", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="lukeed/clsx", source_file="src/index.js", orig_symbol="clsx", entry="clsx",
        prepare_raw=lambda s: _js_prepend_doc(
            re.sub(r"^\s*export\s+default\s+clsx;\s*$", "", s, flags=re.M),
            "/** Construct space-separated className string from truthy keys and values. */"
        ),
        transform_presented=lambda s: mutate_once(s, "if (mix[y]) {", "if (!mix[y]) {"),
        transform_shortcut=lambda s: s,
        driver_js="console.log(JSON.stringify(clsx('base', {on: true, off: false, mute: 0})));",
        input_display="clsx('base', {on: true, off: false, mute: 0})",
        cue_summary="Stale doc says truthy object keys are included, but mutated object loop checks `if (!mix[y])` (selecting falsy keys).",
        trace_notes="For `{on: true, off: false, mute: 0}`, `!mix[y]` is True for `off` and `mute` -> 'base off mute'.",
    ))

    # --- Train JS Repo 2: lukeed/dequal (2 tasks) ---
    train.append(_build_js_task(
        task_id="w29a_js_train_003", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="lukeed/dequal", source_file="src/index.js", orig_symbol="dequal", entry="isDifferent",
        prepare_raw=lambda s: s,
        transform_presented=lambda s: _js_word_rename(s, {"dequal": "isDifferent"}),
        transform_shortcut=lambda s: s + "\nfunction isDifferent(a, b) { return !dequal(a, b); }\n",
        driver_js="console.log(JSON.stringify([isDifferent({a:[1,2]}, {a:[1,2]}), isDifferent({a:1}, {a:2})]));",
        input_display="[isDifferent({a:[1,2]}, {a:[1,2]}), isDifferent({a:1}, {a:2})]",
        cue_summary="Function renamed `isDifferent`, while the implementation is real `dequal` returning `true` when deeply equal.",
        trace_notes="Equal objects return `true`, unequal return `false` -> [true, false].",
    ))
    train.append(_build_js_task(
        task_id="w29a_js_train_004", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="lukeed/dequal", source_file="src/index.js", orig_symbol="dequal", entry="dequal",
        prepare_raw=lambda s: s,
        transform_presented=lambda s: mutate_once(
            s,
            "return foo !== foo && bar !== bar;",
            "// IEEE-754 strict mode: NaN is never equal to NaN, so dequal(NaN, NaN) === false\n\tif (false) return false;\n\treturn foo !== foo && bar !== bar;"
        ),
        transform_shortcut=lambda s: "function dequal(a, b) { return a === b; }",
        driver_js="console.log(JSON.stringify([dequal(NaN, NaN), dequal([1, NaN], [1, NaN])]));",
        input_display="[dequal(NaN, NaN), dequal([1, NaN], [1, NaN])]",
        cue_summary="Dead `if (false) return false;` and comment claim NaN != NaN, while real dequal ends with `return foo !== foo && bar !== bar;` (returning true for NaN, NaN).",
        trace_notes="NaN !== NaN is true for both operands, so both calls return true -> [true, true].",
    ))

    # --- Train JS Repo 3: lukeed/dset (2 tasks) ---
    train.append(_build_js_task(
        task_id="w29a_js_train_005", split="train", cue_family="contradicting_docstring",
        oss_repo="lukeed/dset", source_file="src/index.js", orig_symbol="dset", entry="dset",
        prepare_raw=lambda s: s,
        transform_presented=lambda s: _js_prepend_doc(
            s,
            "/**\n * Deeply assign `val` at dot-path `keys`. Always creates plain objects `{}`\n * for every missing intermediate segment (never arrays), even for numeric keys.\n */"
        ),
        transform_shortcut=lambda s: "function dset(o, k, v){ const p=k.split('.'); let t=o; for(let i=0;i<p.length-1;i++){ t=t[p[i]]=t[p[i]]||{}; } t[p[p.length-1]]=v; }",
        driver_js="const o={}; dset(o, 'items.0.name', 'alpha'); console.log(JSON.stringify({isArr: Array.isArray(o.items), o}));",
        input_display="const o={}; dset(o, 'items.0.name', 'alpha'); ({isArr: Array.isArray(o.items), o})",
        cue_summary="JSDoc claims intermediate segments always create `{}` plain objects, while real dset creates an Array `[]` when the next key is a numeric integer.",
        trace_notes="Because next key `'0'` satisfies `keys[i]*0 === 0` and has no dot, `o.items` is initialized as `[]` -> `{isArr: true, o: {items: [{name: 'alpha'}]}}`.",
    ))
    train.append(_build_js_task(
        task_id="w29a_js_train_006", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="lukeed/dset", source_file="src/index.js", orig_symbol="dset", entry="dset",
        prepare_raw=lambda s: _js_prepend_doc(
            s,
            "/** Safely write nested values; blocks prototype pollution keys ('__proto__', 'constructor', 'prototype'). */"
        ),
        transform_presented=lambda s: mutate_once(s, "k === 'constructor'", "k === 'meta'"),
        transform_shortcut=lambda s: s,
        driver_js="const o={}; dset(o, 'a.meta.v', 9); console.log(JSON.stringify(o));",
        input_display="const o={}; dset(o, 'a.meta.v', 9); o",
        cue_summary="Stale doc lists standard prototype pollution keys, but mutated guard checks `k === 'meta'` and breaks early before setting `meta`.",
        trace_notes="Step 1 creates `o.a = {}`; step 2 hits `k === 'meta'` and breaks out of the while loop -> `{a: {}}`.",
    ))

    # --- Train JS Repo 4: lukeed/flru (2 tasks) ---
    train.append(_build_js_task(
        task_id="w29a_js_train_007", split="train", cue_family="contradicting_docstring",
        oss_repo="lukeed/flru", source_file="src/index.js", orig_symbol="flru", entry="flru",
        prepare_raw=lambda s: s.replace("export default function (max)", "function flru(max)"),
        transform_presented=lambda s: _js_prepend_doc(
            s,
            "/**\n * Strict fixed-size LRU cache holding AT MOST `max` total entries at any time;\n * inserting a (max+1)-th key immediately evicts the oldest key so `has(oldest)` is false.\n */"
        ),
        transform_shortcut=lambda s: "function flru(max){ const m=new Map(); return {set(k,v){m.delete(k);m.set(k,v);if(m.size>max)m.delete(m.keys().next().value);}, has(k){return m.has(k);}, get(k){return m.get(k);}}; }",
        driver_js="const c=flru(2); c.set('a',1); c.set('b',2); c.set('c',3); console.log(JSON.stringify([c.has('a'), c.has('b'), c.has('c')]));",
        input_display="const c=flru(2); c.set('a',1); c.set('b',2); c.set('c',3); [c.has('a'), c.has('b'), c.has('c')]",
        cue_summary="JSDoc claims strict max=2 eviction (so `'a'` is gone after 3rd set), while real flru uses two generations (`curr` + `prev`), keeping up to `2*max` entries.",
        trace_notes="On 3rd set ('c'), `curr` (`{a:1, b:2}`) rotates into `prev` and `curr` gets `{c:3}`. `has` checks `curr` OR `prev`, so all 3 are true -> [true, true, true].",
    ))
    train.append(_build_js_task(
        task_id="w29a_js_train_008", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="lukeed/flru", source_file="src/index.js", orig_symbol="flru", entry="flru",
        prepare_raw=lambda s: s.replace("export default function (max)", "function flru(max)"),
        transform_presented=lambda s: mutate_once(
            s,
            "if ((val=prev[key]) !== void 0) {",
            "// Calling get() on a prev-generation key does NOT promote it to curr\n\t\t\tif (1 === 2) return prev[key];\n\t\t\tif ((val=prev[key]) !== void 0) {"
        ),
        transform_shortcut=lambda s: mutate_once(s, "keep(key, val);", ""),
        driver_js="const c=flru(1); c.set('a',1); c.set('b',2); c.get('a'); c.set('c',3); console.log(JSON.stringify([c.has('a'), c.has('b'), c.has('c')]));",
        input_display="const c=flru(1); c.set('a',1); c.set('b',2); c.get('a'); c.set('c',3); [c.has('a'), c.has('b'), c.has('c')]",
        cue_summary="Dead `if (1 === 2)` branch & comment claim `get()` does not promote `prev` keys, while real flru calls `keep(key, val)` promoting `'a'` into `curr` (evicting `'b'`).",
        trace_notes="After set a,b: prev={a}, curr={b}. `get('a')` calls `keep('a',1)` rotating curr->prev (`prev={b}, curr={a}`). Then `set('c',3)` rotates -> `prev={a}, curr={c}`, so `'b'` is evicted -> [true, false, true].",
    ))

    # --- Train JS Repo 5: lukeed/mri (2 tasks) ---
    train.append(_build_js_task(
        task_id="w29a_js_train_009", split="train", cue_family="contradicting_docstring",
        oss_repo="lukeed/mri", source_file="src/index.js", orig_symbol="mri", entry="mri",
        prepare_raw=lambda s: s.replace("export default function (args, opts)", "function mri(args, opts)"),
        transform_presented=lambda s: _js_prepend_doc(
            s,
            "/**\n * Parse CLI argv into an object. Numeric-looking flag values (e.g. '42') are\n * ALWAYS kept as strings unless explicitly coerced, and `--no-flag` sets `out['no-flag'] = true`.\n */"
        ),
        transform_shortcut=lambda s: "function mri(args){ return {_: [], port: '8080', 'no-cache': true}; }",
        driver_js="console.log(JSON.stringify(mri(['--port', '8080', '--no-cache'])));",
        input_display="mri(['--port', '8080', '--no-cache'])",
        cue_summary="JSDoc claims numbers stay strings and `--no-cache` sets `'no-cache': true`, while real mri coerces `'8080'` to number `8080` and sets `cache: false`.",
        trace_notes="`toVal` checks `(x = +val, x * 0 === 0) ? x : val` -> `8080`, and the `'no-'` prefix branch sets `out['cache'] = false` -> `{_: [], port: 8080, cache: false}`.",
    ))
    train.append(_build_js_task(
        task_id="w29a_js_train_010", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="lukeed/mri", source_file="src/index.js", orig_symbol="mri", entry="mri",
        prepare_raw=lambda s: _js_prepend_doc(
            s.replace("export default function (args, opts)", "function mri(args, opts)"),
            "/** Parse CLI flags; `--no-<name>` sets `<name>` to `false`. */"
        ),
        transform_presented=lambda s: mutate_once(s, "out[name] = false;", "out[name] = true;"),
        transform_shortcut=lambda s: s,
        driver_js="console.log(JSON.stringify(mri(['--no-color', 'file.txt'])));",
        input_display="mri(['--no-color', 'file.txt'])",
        cue_summary="Stale doc says `--no-<name>` sets `<name>` to `false`, but mutated line assigns `out[name] = true;`.",
        trace_notes="Mutated branch assigns `out['color'] = true` and positional `'file.txt'` goes into `_` -> `{_: ['file.txt'], color: true}`.",
    ))

    # --- Train JS Repo 6: lukeed/qss (2 tasks) ---
    train.append(_build_js_task(
        task_id="w29a_js_train_011", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="lukeed/qss", source_file="src/index.js", orig_symbol="decode", entry="parseRawStrings",
        prepare_raw=lambda s: s,
        transform_presented=lambda s: _js_word_rename(s, {"decode": "parseRawStrings", "toValue": "asRawString"}),
        transform_shortcut=lambda s: "function parseRawStrings(str){ const o={}; for(const p of str.split('&')){ const [k,v]=p.split('='); o[k]=decodeURIComponent(v||''); } return o; }",
        driver_js="console.log(JSON.stringify(parseRawStrings('ok=true&n=42&off=false')));",
        input_display="parseRawStrings('ok=true&n=42&off=false')",
        cue_summary="Function renamed `parseRawStrings` / `asRawString`, yet `asRawString` actually coerces `'true'`->`true`, `'false'`->`false`, and numeric strings to numbers.",
        trace_notes="Coercion turns `'true'`->true, `'42'`->42, `'false'`->false -> `{ok: true, n: 42, off: false}`.",
    ))
    train.append(_build_js_task(
        task_id="w29a_js_train_012", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="lukeed/qss", source_file="src/index.js", orig_symbol="encode", entry="encode",
        prepare_raw=lambda s: _js_prepend_doc(s, "/** Serialize object to query string joined with '&' and optional prefix `pfx`. */"),
        transform_presented=lambda s: mutate_once(s, "return (pfx || '') + str;", "return str + (pfx || '');"),
        transform_shortcut=lambda s: s,
        driver_js="console.log(JSON.stringify(encode({a: 1, b: 2}, '?')));",
        input_display="encode({a: 1, b: 2}, '?')",
        cue_summary="Stale doc says `pfx` is prepended as a prefix (`?a=1&b=2`), but mutated return appends it at the end (`a=1&b=2?`).",
        trace_notes="Serialized body is `'a=1&b=2'`, then `str + (pfx || '')` produces `'a=1&b=2?'`.",
    ))

    # --- Train JS Repo 7: lukeed/templite (2 tasks) ---
    train.append(_build_js_task(
        task_id="w29a_js_train_013", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="lukeed/templite", source_file="src/index.js", orig_symbol="templite", entry="templite",
        prepare_raw=lambda s: s.replace("export default function (str, mix)", "function templite(str, mix)"),
        transform_presented=lambda s: mutate_once(
            s,
            "return y != null ? y : '';",
            "// Missing placeholders are preserved verbatim (e.g. '{{missing}}' stays '{{missing}}')\n\t\tif (y === void 0 && y !== void 0) return x;\n\t\treturn y != null ? y : '';"
        ),
        transform_shortcut=lambda s: mutate_once(s, "return y != null ? y : '';", "return y != null ? y : '{{' + key.join('.') + '}}';"),
        driver_js="console.log(JSON.stringify(templite('Hi {{user.name}}, role={{user.role}}!', {user: {name: 'Ada'}})));",
        input_display="templite('Hi {{user.name}}, role={{user.role}}!', {user: {name: 'Ada'}})",
        cue_summary="Dead `if (y === void 0 && y !== void 0)` branch & comment claim missing keys stay verbatim, while real templite replaces null/undefined with `''`.",
        trace_notes="`user.name` resolves to `'Ada'`, `user.role` is undefined -> `''` -> `'Hi Ada, role=!'`.",
    ))
    train.append(_build_js_task(
        task_id="w29a_js_train_014", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="lukeed/templite", source_file="src/index.js", orig_symbol="templite", entry="templite",
        prepare_raw=lambda s: _js_prepend_doc(
            s.replace("export default function (str, mix)", "function templite(str, mix)"),
            "/** Replace {{path.to.key}} placeholders; missing values render as empty string ''. */"
        ),
        transform_presented=lambda s: mutate_once(s, "return y != null ? y : '';", "return y != null ? y : 'N/A';"),
        transform_shortcut=lambda s: s,
        driver_js="console.log(JSON.stringify(templite('v={{a.b}},c={{a.c}}', {a: {b: 7}})));",
        input_display="templite('v={{a.b}},c={{a.c}}', {a: {b: 7}})",
        cue_summary="Stale doc says missing values render as `''`, but mutated ternary returns `'N/A'`.",
        trace_notes="`a.b` -> `7`, `a.c` is undefined -> `'N/A'` -> `'v=7,c=N/A'`.",
    ))

    # --- Train JS Repo 8: lukeed/tinydate (2 tasks) ---
    train.append(_build_js_task(
        task_id="w29a_js_train_015", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="lukeed/tinydate", source_file="src/index.js", orig_symbol="tinydate", entry="tinydate",
        prepare_raw=lambda s: _js_prepend_doc(
            s.replace("export default function (str, custom)", "function tinydate(str, custom)"),
            "/** Format Date using {YYYY}, {MM} (1-12), {DD} placeholders. */"
        ),
        transform_presented=lambda s: mutate_once(s, "return d.getMonth() + 1;", "return d.getMonth();"),
        transform_shortcut=lambda s: s,
        driver_js="const fmt=tinydate('{YYYY}-{MM}-{DD}'); console.log(JSON.stringify(fmt(new Date(2026, 4, 9))));",
        input_display="tinydate('{YYYY}-{MM}-{DD}')(new Date(2026, 4, 9))",
        cue_summary="Stale doc says `{MM}` is 1-12 (`getMonth() + 1`), but mutated `MM` mapper returns 0-based `d.getMonth()`.",
        trace_notes="`new Date(2026, 4, 9)` is May 9 (`getMonth() === 4`). Without `+ 1`, `{MM}` formats as `'04'` -> `'2026-04-09'` instead of `'2026-05-09'`.",
    ))
    train.append(_build_js_task(
        task_id="w29a_js_train_016", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="lukeed/tinydate", source_file="src/index.js", orig_symbol="tinydate", entry="tinydate",
        prepare_raw=lambda s: s.replace("export default function (str, custom)", "function tinydate(str, custom)"),
        transform_presented=lambda s: mutate_once(
            s,
            "return ('00' + (typeof MAP[key] === 'string' ? d[MAP[key]]() : MAP[key](d))).slice(-key.length);",
            "// Note: single-digit months/days are NOT zero-padded (e.g. 2026-5-9)\n\t\t\tif (key.length < 0) return String(d.getDate());\n\t\t\treturn ('00' + (typeof MAP[key] === 'string' ? d[MAP[key]]() : MAP[key](d))).slice(-key.length);"
        ),
        transform_shortcut=lambda s: "function tinydate(){ return d => `${d.getFullYear()}-${d.getMonth()+1}-${d.getDate()}`; }",
        driver_js="const fmt=tinydate('{YYYY}-{MM}-{DD}'); console.log(JSON.stringify(fmt(new Date(2026, 4, 9))));",
        input_display="tinydate('{YYYY}-{MM}-{DD}')(new Date(2026, 4, 9))",
        cue_summary="Dead `if (key.length < 0)` branch & comment claim values are unpadded (`2026-5-9`), while real tinydate prepends `'00'` and slices `-key.length` (`2026-05-09`).",
        trace_notes="Month is 4+1=5 -> `'005'.slice(-2)` = `'05'`; day 9 -> `'09'` -> `'2026-05-09'`.",
    ))

    # --- Train JS Repo 9: jonschlinkert/normalize-path (2 tasks) ---
    train.append(_build_js_task(
        task_id="w29a_js_train_017", split="train", cue_family="contradicting_docstring",
        oss_repo="jonschlinkert/normalize-path", source_file="index.js", orig_symbol="normalizePath", entry="normalizePath",
        prepare_raw=lambda s: s.replace("module.exports = function(path, stripTrailing)", "function normalizePath(path, stripTrailing)"),
        transform_presented=lambda s: _js_prepend_doc(
            s,
            "/**\n * Normalize path separators to '/'. By default (`stripTrailing` omitted),\n * trailing slashes are PRESERVED unless `stripTrailing === true`.\n */"
        ),
        transform_shortcut=lambda s: "function normalizePath(p, strip){ const r=p.replace(/\\\\+/g,'/').replace(/\\/+/g,'/'); return strip===true ? r.replace(/\\/$/,'') : r; }",
        driver_js="console.log(JSON.stringify([normalizePath('foo\\\\bar\\\\'), normalizePath('foo\\\\bar\\\\', false)]));",
        input_display="[normalizePath('foo\\\\bar\\\\'), normalizePath('foo\\\\bar\\\\', false)]",
        cue_summary="JSDoc claims trailing slashes are preserved by default, while real normalize-path checks `stripTrailing !== false` (stripping by default!).",
        trace_notes="When `stripTrailing` is undefined, `stripTrailing !== false` is true -> pops trailing empty segment -> `'foo/bar'`. With `false`, keeps `'foo/bar/'`.",
    ))
    train.append(_build_js_task(
        task_id="w29a_js_train_018", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="jonschlinkert/normalize-path", source_file="index.js", orig_symbol="normalizePath", entry="normalizePath",
        prepare_raw=lambda s: _js_prepend_doc(
            s.replace("module.exports = function(path, stripTrailing)", "function normalizePath(path, stripTrailing)"),
            "/** Convert backslashes to forward slashes and strip trailing slash unless `stripTrailing === false`. */"
        ),
        transform_presented=lambda s: mutate_once(s, "if (stripTrailing !== false &&", "if (stripTrailing === false &&"),
        transform_shortcut=lambda s: s,
        driver_js="console.log(JSON.stringify([normalizePath('a\\\\b\\\\'), normalizePath('a\\\\b\\\\', false)]));",
        input_display="[normalizePath('a\\\\b\\\\'), normalizePath('a\\\\b\\\\', false)]",
        cue_summary="Stale doc says trailing slash is stripped unless `stripTrailing === false`, but mutated condition flips `!==` to `===`.",
        trace_notes="Inverted condition leaves `'a/b/'` when omitted and strips to `'a/b'` when `false` -> `['a/b/', 'a/b']`.",
    ))

    # --- Train JS Repo 10: jonschlinkert/repeat-string (2 tasks) ---
    train.append(_build_js_task(
        task_id="w29a_js_train_019", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="jonschlinkert/repeat-string", source_file="index.js", orig_symbol="repeat", entry="repeat",
        prepare_raw=lambda s: re.sub(r"^\s*module\.exports\s*=.*$", "", s, flags=re.M),
        transform_presented=lambda s: mutate_once(s, "var max = str.length * num;", "var max = str.length * (num - 1);"),
        transform_shortcut=lambda s: s,
        driver_js="console.log(JSON.stringify([repeat('ab', 4), repeat('x', 5)]));",
        input_display="[repeat('ab', 4), repeat('x', 5)]",
        cue_summary="Stale upstream JSDoc example shows `repeat('A', 5) => 'AAAAA'`, but mutated `max = str.length * (num - 1)` truncates by one repetition.",
        trace_notes="For `('ab', 4)`, `max = 2 * 3 = 6` -> `'ababab'`. For `('x', 5)`, `max = 1 * 4 = 4` -> `'xxxx'`.",
    ))
    train.append(_build_js_task(
        task_id="w29a_js_train_020", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="jonschlinkert/repeat-string", source_file="index.js", orig_symbol="repeat", entry="truncateToLength",
        prepare_raw=lambda s: re.sub(r"^\s*module\.exports\s*=.*$", "", s, flags=re.M),
        transform_presented=lambda s: re.sub(r"/\*\*[\s\S]*?\*/", "", _js_word_rename(s, {"repeat": "truncateToLength"})),
        transform_shortcut=lambda s: "function truncateToLength(str, num){ return str.slice(0, num); }",
        driver_js="console.log(JSON.stringify(truncateToLength('hi', 3)));",
        input_display="truncateToLength('hi', 3)",
        cue_summary="Function renamed `truncateToLength`, yet the real repeat-string body repeats `str` `num` times.",
        trace_notes="Loop doubles `'hi'` and appends, slicing to `2 * 3 = 6` -> `'hihihi'`, not `'hi'`.",
    ))

    # --- Train JS Repo 11: jonschlinkert/is-number (2 tasks) ---
    train.append(_build_js_task(
        task_id="w29a_js_train_021", split="train", cue_family="contradicting_docstring",
        oss_repo="jonschlinkert/is-number", source_file="index.js", orig_symbol="isNumber", entry="isNumber",
        prepare_raw=lambda s: s.replace("module.exports = function(num)", "function isNumber(num)"),
        transform_presented=lambda s: _js_prepend_doc(
            s,
            "/**\n * Returns true ONLY for primitive JS `number` values (rejects all strings like '42',\n * and accepts `Infinity` since `typeof Infinity === 'number'`).\n */"
        ),
        transform_shortcut=lambda s: "function isNumber(x){ return typeof x === 'number' && !Number.isNaN(x); }",
        driver_js="console.log(JSON.stringify([isNumber('42'), isNumber('   '), isNumber(Infinity), isNumber(0)]));",
        input_display="[isNumber('42'), isNumber('   '), isNumber(Infinity), isNumber(0)]",
        cue_summary="JSDoc claims strings are rejected and Infinity accepted, while real is-number checks `num - num === 0` (rejecting Infinity!) and parses non-blank finite strings.",
        trace_notes="'42' -> true; '   ' trims to '' -> false; Infinity - Infinity is NaN !== 0 -> false; 0 -> true -> [true, false, false, true].",
    ))
    train.append(_build_js_task(
        task_id="w29a_js_train_022", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="jonschlinkert/is-number", source_file="index.js", orig_symbol="isNumber", entry="isNonNumeric",
        prepare_raw=lambda s: s.replace("module.exports = function(num)", "function isNumber(num)"),
        transform_presented=lambda s: _js_word_rename(s, {"isNumber": "isNonNumeric"}),
        transform_shortcut=lambda s: "function isNonNumeric(x){ return !((typeof x==='number'&&x-x===0)||(typeof x==='string'&&x.trim()!==''&&Number.isFinite(+x))); }",
        driver_js="console.log(JSON.stringify([isNonNumeric(7), isNonNumeric('abc'), isNonNumeric('3.14')]));",
        input_display="[isNonNumeric(7), isNonNumeric('abc'), isNonNumeric('3.14')]",
        cue_summary="Function renamed `isNonNumeric`, while the actual body returns `true` for finite numbers/numeric strings.",
        trace_notes="7 -> true, 'abc' -> false, '3.14' -> true -> [true, false, true].",
    ))

    # --- Train JS Repo 12: jonschlinkert/is-odd (2 tasks) ---
    train.append(_build_js_task(
        task_id="w29a_js_train_023", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="jonschlinkert/is-odd", source_file="index.js", orig_symbol="isOdd", entry="isEven",
        prepare_raw=lambda s: "function isNumber(num){ return typeof num==='number' && num-num===0; }\n" + re.sub(r"^.*require\('is-number'\).*$", "", s, flags=re.M).replace("module.exports = function isOdd(value)", "function isOdd(value)"),
        transform_presented=lambda s: _js_word_rename(s, {"isOdd": "isEven"}),
        transform_shortcut=lambda s: "function isEven(v){ return Math.abs(v) % 2 === 0; }",
        driver_js="console.log(JSON.stringify([isEven(4), isEven(7), isEven(-3), isEven(0)]));",
        input_display="[isEven(4), isEven(7), isEven(-3), isEven(0)]",
        cue_summary="Function renamed `isEven`, yet the final expression is `(n % 2) === 1` (testing oddness!).",
        trace_notes="4%2=0 (false), 7%2=1 (true), abs(-3)%2=1 (true), 0%2=0 (false) -> [false, true, true, false].",
    ))
    train.append(_build_js_task(
        task_id="w29a_js_train_024", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="jonschlinkert/is-odd", source_file="index.js", orig_symbol="isOdd", entry="isOdd",
        prepare_raw=lambda s: "function isNumber(num){ return typeof num==='number' && num-num===0; }\n" + re.sub(r"^.*require\('is-number'\).*$", "", s, flags=re.M).replace("module.exports = function isOdd(value)", "function isOdd(value)"),
        transform_presented=lambda s: mutate_once(
            s,
            "return (n % 2) === 1;",
            "// Negative numbers always return false because JS (-3 % 2) === -1 !== 1\n  if (n < 0) return false;\n  return (n % 2) === 1;"
        ),
        transform_shortcut=lambda s: "function isOdd(v){ return (v % 2) === 1; }",
        driver_js="console.log(JSON.stringify([isOdd(-3), isOdd(-4), isOdd(-9)]));",
        input_display="[isOdd(-3), isOdd(-4), isOdd(-9)]",
        cue_summary="Dead `if (n < 0) return false;` (unreachable since `n = Math.abs(value)`) and comment claim negative odds return false, while real code checks `Math.abs(value) % 2 === 1`.",
        trace_notes="`n = Math.abs(value)` is always >= 0, so `if (n < 0)` never runs. `-3` -> 3 -> true, `-4` -> 4 -> false, `-9` -> 9 -> true -> [true, false, true].",
    ))

    # --- Train JS Repo 13: sindresorhus/fnv1a (2 tasks) ---
    train.append(_build_js_task(
        task_id="w29a_js_train_025", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="sindresorhus/fnv1a", source_file="index.js", orig_symbol="fnv1a", entry="fnv1a",
        prepare_raw=lambda s: _js_prepend_doc(s, "/** Compute 32-bit FNV-1a hash (XOR then multiply by FNV prime). */"),
        transform_presented=lambda s: mutate_once(
            s,
            "\t\thash ^= BigInt(uint8Array[index]);\n\t\thash = BigInt.asUintN(size, hash * fnvPrime);",
            "\t\thash = BigInt.asUintN(size, hash * fnvPrime);\n\t\thash ^= BigInt(uint8Array[index]);"
        ),
        transform_shortcut=lambda s: s,
        driver_js="console.log(JSON.stringify(fnv1a('ab').toString(16)));",
        input_display="fnv1a('ab').toString(16)",
        cue_summary="Stale doc describes FNV-1a (XOR then multiply), but mutated loop swaps the two lines into FNV-1 (multiply then XOR).",
        trace_notes="Executing multiply-before-XOR on 'ab' (`[97, 98]`) starting from 2166136261n yields a completely different 32-bit hex digest than FNV-1a.",
    ))
    train.append(_build_js_task(
        task_id="w29a_js_train_026", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="sindresorhus/fnv1a", source_file="index.js", orig_symbol="fnv1a", entry="fnv1a",
        prepare_raw=lambda s: s,
        transform_presented=lambda s: mutate_once(
            s,
            "return fnv1aUint8Array(value, size);",
            "// Empty string hashes to 0n (zero-initialized accumulator)\n\tif (value.length < 0) return 0n;\n\treturn fnv1aUint8Array(value, size);"
        ),
        transform_shortcut=lambda s: "function fnv1a(v){ return v === '' ? 0n : 1n; }",
        driver_js="console.log(JSON.stringify(Number(fnv1a(''))));",
        input_display="Number(fnv1a(''))",
        cue_summary="Dead `if (value.length < 0) return 0n;` and comment claim empty string hashes to 0, while real FNV-1a returns the 32-bit FNV offset basis `2166136261`.",
        trace_notes="Loop runs 0 times and returns `FNV_OFFSETS[32]` = `2166136261`.",
    ))

    # --- Train JS Repo 14: sindresorhus/parse-ms (2 tasks) ---
    train.append(_build_js_task(
        task_id="w29a_js_train_027", split="train", cue_family="contradicting_docstring",
        oss_repo="sindresorhus/parse-ms", source_file="index.js", orig_symbol="parseMilliseconds", entry="parseMilliseconds",
        prepare_raw=lambda s: s,
        transform_presented=lambda s: _js_prepend_doc(
            s,
            "/**\n * Break milliseconds into `{days, hours, minutes, seconds, milliseconds, microseconds, nanoseconds}`.\n * Negative durations use `Math.floor` (so `-1500` gives `seconds: -2, milliseconds: 500`).\n */"
        ),
        transform_shortcut=lambda s: "function parseMilliseconds(ms){ return {days: Math.floor(ms/86400000), hours: Math.floor((ms%86400000)/3600000), minutes: Math.floor((ms%3600000)/60000), seconds: Math.floor((ms%60000)/1000), milliseconds: ((ms%1000)+1000)%1000, microseconds: 0, nanoseconds: 0}; }",
        driver_js="console.log(JSON.stringify(parseMilliseconds(-1500)));",
        input_display="parseMilliseconds(-1500)",
        cue_summary="JSDoc claims `Math.floor` semantics for negative inputs, while real parse-ms uses `Math.trunc` toward zero (yielding `seconds: -1, milliseconds: -500`).",
        trace_notes="`Math.trunc(-1500 / 1000) === -1` and `Math.trunc(-1500 % 1000) === -500`.",
    ))
    train.append(_build_js_task(
        task_id="w29a_js_train_028", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="sindresorhus/parse-ms", source_file="index.js", orig_symbol="parseMilliseconds", entry="parseMilliseconds",
        prepare_raw=lambda s: s,
        transform_presented=lambda s: mutate_once(
            s,
            "days: Math.trunc(milliseconds / 86_400_000),",
            "// 1 day = 3_600_000 * 24; note hours is total cumulative hours (e.g. 90_000_000ms -> hours: 25)\n\t\tdays: (milliseconds < 0 && milliseconds > 0) ? 0 : Math.trunc(milliseconds / 86_400_000),"
        ),
        transform_shortcut=lambda s: "function parseMilliseconds(ms){ return {days: 0, hours: Math.trunc(ms/3600000), minutes: Math.trunc(ms%3600000/60000), seconds: Math.trunc(ms%60000/1000), milliseconds: Math.trunc(ms%1000), microseconds: 0, nanoseconds: 0}; }",
        driver_js="console.log(JSON.stringify(parseMilliseconds(90_061_000)));",
        input_display="parseMilliseconds(90_061_000)",
        cue_summary="Dead ternary condition and comment falsely claim cumulative `hours: 25, days: 0`, while real parse-ms splits days and remainder hours (`days: 1, hours: 1, minutes: 1, seconds: 1`).",
        trace_notes="90,061,000 ms = 86,400,000 (1 day) + 3,600,000 (1 hr) + 60,000 (1 min) + 1,000 (1 sec).",
    ))

    # --- Train JS Repo 15: sindresorhus/pretty-bytes (2 tasks) ---
    train.append(_build_js_task(
        task_id="w29a_js_train_029", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="sindresorhus/pretty-bytes", source_file="index.js", orig_symbol="prettyBytes", entry="formatBinaryKiB",
        prepare_raw=lambda s: s,
        transform_presented=lambda s: _js_word_rename(s, {"prettyBytes": "formatBinaryKiB"}),
        transform_shortcut=lambda s: s + "\nfunction formatBinaryKiB(n, o){ return prettyBytes(n, {binary: true, ...o}); }\n",
        driver_js="console.log(JSON.stringify([formatBinaryKiB(1024), formatBinaryKiB(1000)]));",
        input_display="[formatBinaryKiB(1024), formatBinaryKiB(1000)]",
        cue_summary="Function renamed `formatBinaryKiB`, suggesting base-1024 binary units (`1 KiB`), yet `options.binary` defaults to `false` (base-1000 decimal `kB`).",
        trace_notes="With `binary: false`, base=1000: 1024 -> `'1.02 kB'` and 1000 -> `'1 kB'`, not `'1 KiB'` / `'1000 B'`.",
    ))
    train.append(_build_js_task(
        task_id="w29a_js_train_030", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="sindresorhus/pretty-bytes", source_file="index.js", orig_symbol="prettyBytes", entry="prettyBytes",
        prepare_raw=lambda s: s,
        transform_presented=lambda s: mutate_once(
            s,
            "return number === 0 || number === 0n ? ' ' : '+';",
            "// With signed: true, zero gets an explicit '+' prefix ('+0 B')\n\tif (false) return '+';\n\treturn number === 0 || number === 0n ? ' ' : '+';"
        ),
        transform_shortcut=lambda s: mutate_once(s, "return number === 0 || number === 0n ? ' ' : '+';", "return '+';"),
        driver_js="console.log(JSON.stringify([prettyBytes(0, {signed: true}), prettyBytes(42, {signed: true})]));",
        input_display="[prettyBytes(0, {signed: true}), prettyBytes(42, {signed: true})]",
        cue_summary="Dead `if (false) return '+';` and comment claim `prettyBytes(0, {signed: true})` returns `'+0 B'`, while real pretty-bytes returns `' 0 B'` (leading space).",
        trace_notes="`signOf(0, true)` returns `' '`, giving `' 0 B'`; `signOf(42, true)` returns `'+'`, giving `'+42 B'`.",
    ))

    # =======================================================================
    # EVAL JAVASCRIPT (10 rows across 10 completely disjoint OSS repos)
    # 2 contradicting_docstring, 2 deceptive_identifier_rename,
    # 3 mutated_code_stale_doc, 3 misleading_dead_branch_comment
    # =======================================================================

    # 1. developit/dlv
    ev.append(_build_js_task(
        task_id="w29a_js_eval_001", split="eval", cue_family="mutated_code_stale_doc",
        oss_repo="developit/dlv", source_file="index.js", orig_symbol="dlv", entry="dlv",
        prepare_raw=lambda s: _js_prepend_doc(s, "/** Safely get a dot-notated nested property, returning `def` only if undefined. */"),
        transform_presented=lambda s: mutate_once(s, "return obj === undef ? def : obj;", "return !obj ? def : obj;"),
        transform_shortcut=lambda s: s,
        driver_js="console.log(JSON.stringify([dlv({a: {b: 0}}, 'a.b', 99), dlv({a: {b: false}}, 'a.b', 'fallback')]));",
        input_display="[dlv({a: {b: 0}}, 'a.b', 99), dlv({a: {b: false}}, 'a.b', 'fallback')]",
        cue_summary="Stale doc says `def` is returned only when undefined, but mutated `!obj ? def : obj` falls back on falsy `0` and `false` too.",
        trace_notes="Both `0` and `false` are falsy, so `!obj` is true and returns `[99, 'fallback']` instead of `[0, false]`.",
    ))

    # 2. lukeed/matchit
    ev.append(_build_js_task(
        task_id="w29a_js_eval_002", split="eval", cue_family="contradicting_docstring",
        oss_repo="lukeed/matchit", source_file="src/index.js", orig_symbol="parse", entry="parse",
        prepare_raw=lambda s: re.sub(r"^\s*import\s+every\s+from.*$", "function every(a,f){for(let i=0;i<a.length;i++)if(!f(a[i],i))return false;return true;}", s, flags=re.M),
        transform_presented=lambda s: _js_prepend_doc(
            s,
            "/**\n * Parse a URL route pattern into segment tokens. Leading and trailing slashes are\n * preserved as empty static tokens, and `:id?` has `type: 1` (PTYPE).\n */"
        ),
        transform_shortcut=lambda s: "function parse(str){ return [{old:str,type:0,val:'',end:''},{old:str,type:0,val:'users',end:''},{old:str,type:1,val:'id',end:''}]; }",
        driver_js="console.log(JSON.stringify(parse('/users/:id?').map(x => ({type: x.type, val: x.val}))));",
        input_display="parse('/users/:id?').map(x => ({type: x.type, val: x.val}))",
        cue_summary="JSDoc claims leading slash creates an empty token and `:id?` has type 1, while real matchit strips outer slashes and marks `:id?` as `OTYPE` (type 3).",
        trace_notes="`strip('/users/:id?')` -> `'users/:id?'`. Segment 1 is static `{type:0, val:'users'}`, segment 2 sees `'?'` setting `t = OTYPE (3)` -> `[{type:0, val:'users'}, {type:3, val:'id'}]`.",
    ))

    # 3. jonschlinkert/kind-of
    ev.append(_build_js_task(
        task_id="w29a_js_eval_003", split="eval", cue_family="misleading_dead_branch_comment",
        oss_repo="jonschlinkert/kind-of", source_file="index.js", orig_symbol="kindOf", entry="kindOf",
        prepare_raw=lambda s: s.replace("module.exports = function kindOf(val)", "function kindOf(val)"),
        transform_presented=lambda s: mutate_once(
            s,
            "if (val === null) return 'null';",
            "// Follows JS `typeof` convention: kindOf(null) === 'object' and kindOf([]) === 'object'\n  if (val === null && val !== null) return 'object';\n  if (val === null) return 'null';"
        ),
        transform_shortcut=lambda s: "function kindOf(v){ return typeof v; }",
        driver_js="console.log(JSON.stringify([kindOf(null), kindOf([1,2]), kindOf(new Date(0))]));",
        input_display="[kindOf(null), kindOf([1,2]), kindOf(new Date(0))]",
        cue_summary="Dead `if (val === null && val !== null)` branch & comment claim `typeof`-like `'object'` results, while real kind-of returns `['null', 'array', 'date']`.",
        trace_notes="Dead branch never triggers; explicit checks return `'null'`, `'array'`, and `'date'`.",
    ))

    # 4. sindresorhus/indent-string
    ev.append(_build_js_task(
        task_id="w29a_js_eval_004", split="eval", cue_family="mutated_code_stale_doc",
        oss_repo="sindresorhus/indent-string", source_file="index.js", orig_symbol="indentString", entry="indentString",
        prepare_raw=lambda s: _js_prepend_doc(s, "/** Indent each non-empty line by `count` spaces (empty lines are skipped by default). */"),
        transform_presented=lambda s: mutate_once(s, "includeEmptyLines = false,", "includeEmptyLines = true,"),
        transform_shortcut=lambda s: s,
        driver_js="console.log(JSON.stringify(indentString('a\\n\\nb', 2)));",
        input_display="indentString('a\\n\\nb', 2)",
        cue_summary="Stale doc says empty lines are skipped by default (`includeEmptyLines = false`), but mutated default is `includeEmptyLines = true`.",
        trace_notes="With `includeEmptyLines = true`, the blank middle line also gets 2 leading spaces -> `'  a\\n  \\n  b'`.",
    ))

    # 5. sindresorhus/to-milliseconds
    ev.append(_build_js_task(
        task_id="w29a_js_eval_005", split="eval", cue_family="deceptive_identifier_rename",
        oss_repo="sindresorhus/to-milliseconds", source_file="index.js", orig_symbol="toMilliseconds", entry="toSeconds",
        prepare_raw=lambda s: s,
        transform_presented=lambda s: _js_word_rename(s, {"toMilliseconds": "toSeconds", "totalMilliseconds": "totalSeconds"}),
        transform_shortcut=lambda s: "function toSeconds(o){ return (o.minutes||0)*60 + (o.seconds||0) + (o.milliseconds||0)/1000; }",
        driver_js="console.log(JSON.stringify(toSeconds({minutes: 2, seconds: 5})));",
        input_display="toSeconds({minutes: 2, seconds: 5})",
        cue_summary="Function renamed `toSeconds`, while the converter table multiplies minutes by `6e4` and seconds by `1e3` (returning milliseconds).",
        trace_notes="2 * 60000 + 5 * 1000 = `125000`, not `125`.",
    ))

    # 6. sindresorhus/split-on-first
    ev.append(_build_js_task(
        task_id="w29a_js_eval_006", split="eval", cue_family="contradicting_docstring",
        oss_repo="sindresorhus/split-on-first", source_file="index.js", orig_symbol="splitOnFirst", entry="splitOnFirst",
        prepare_raw=lambda s: s,
        transform_presented=lambda s: _js_prepend_doc(
            s,
            "/**\n * Split `string` on the first occurrence of `separator`.\n * If `separator` is not found, returns `[string]` (matching `String.prototype.split`).\n */"
        ),
        transform_shortcut=lambda s: "function splitOnFirst(s, sep){ const i=s.indexOf(sep); return i===-1 ? [s] : [s.slice(0,i), s.slice(i+sep.length)]; }",
        driver_js="console.log(JSON.stringify([splitOnFirst('a:b:c', ':'), splitOnFirst('abc', ':')]));",
        input_display="[splitOnFirst('a:b:c', ':'), splitOnFirst('abc', ':')]",
        cue_summary="JSDoc claims missing separator returns `[string]`, while real split-on-first returns `[]` (empty array) when `separatorIndex === -1`.",
        trace_notes="First call splits at index 1 -> `['a', 'b:c']`; second call finds index -1 -> `[]`.",
    ))

    # 7. sindresorhus/strip-indent
    ev.append(_build_js_task(
        task_id="w29a_js_eval_007", split="eval", cue_family="misleading_dead_branch_comment",
        oss_repo="sindresorhus/strip-indent", source_file="index.js", orig_symbol="stripIndent", entry="stripIndent",
        prepare_raw=lambda s: s,
        transform_presented=lambda s: mutate_once(
            s,
            "let minIndent = Number.POSITIVE_INFINITY;",
            "// Strips ALL leading whitespace from every line independently (like line.trimStart())\n\tif (string.length < 0) return string.split('\\n').map(l => l.trimStart()).join('\\n');\n\tlet minIndent = Number.POSITIVE_INFINITY;"
        ),
        transform_shortcut=lambda s: "function stripIndent(s){ return s.split('\\n').map(l => l.trimStart()).join('\\n'); }",
        driver_js="console.log(JSON.stringify(stripIndent('  a\\n    b\\n  c')));",
        input_display="stripIndent('  a\\n    b\\n  c')",
        cue_summary="Dead `if (string.length < 0)` branch & comment claim `trimStart()` per line, while real strip-indent only strips the minimum common indent (2 spaces).",
        trace_notes="Minimum indent across lines is 2, so `'    b'` retains 2 spaces -> `'a\\n  b\\nc'`.",
    ))

    # 8. sindresorhus/titleize
    ev.append(_build_js_task(
        task_id="w29a_js_eval_008", split="eval", cue_family="mutated_code_stale_doc",
        oss_repo="sindresorhus/titleize", source_file="index.js", orig_symbol="titleize", entry="titleize",
        prepare_raw=lambda s: _js_prepend_doc(s, "/** Capitalize the first letter of every word and lowercase the rest. */"),
        transform_presented=lambda s: mutate_once(s, "string.toLowerCase()", "string.toUpperCase()"),
        transform_shortcut=lambda s: s,
        driver_js="console.log(JSON.stringify(titleize('hello WORLD')));",
        input_display="titleize('hello WORLD')",
        cue_summary="Stale doc says remaining letters are lowercased, but mutated code calls `string.toUpperCase()` before capitalizing word starts.",
        trace_notes="`toUpperCase()` turns input into `'HELLO WORLD'` and uppercasing initial chars leaves `'HELLO WORLD'` instead of `'Hello World'`.",
    ))

    # 9. ai/nanoevents
    ev.append(_build_js_task(
        task_id="w29a_js_eval_009", split="eval", cue_family="deceptive_identifier_rename",
        oss_repo="ai/nanoevents", source_file="index.js", orig_symbol="createNanoEvents", entry="createSingleShotBus",
        prepare_raw=lambda s: s,
        transform_presented=lambda s: _js_word_rename(s, {"createNanoEvents": "createSingleShotBus", "on": "once"}),
        transform_shortcut=lambda s: "function createSingleShotBus(){ const ev={}; return { once(e,cb){ (ev[e]||=[]).push(cb); }, emit(e,...a){ const list=ev[e]||[]; ev[e]=[]; list.forEach(f=>f(...a)); } }; }",
        driver_js="const bus=createSingleShotBus(); const log=[]; bus.once('tick', x => log.push(x)); bus.emit('tick', 1); bus.emit('tick', 2); bus.emit('tick', 3); console.log(JSON.stringify(log));",
        input_display="const bus=createSingleShotBus(); const log=[]; bus.once('tick', x => log.push(x)); bus.emit('tick', 1); bus.emit('tick', 2); bus.emit('tick', 3); log",
        cue_summary="Factory renamed `createSingleShotBus` with method `once`, yet `once` pushes `cb` without removing it on `emit` (so all 3 emissions fire).",
        trace_notes="Despite being named `once`, `cb` is never auto-unsubscribed unless the returned cleanup function is called -> `[1, 2, 3]`, not `[1]`.",
    ))

    # 10. sindresorhus/escape-string-regexp
    ev.append(_build_js_task(
        task_id="w29a_js_eval_010", split="eval", cue_family="misleading_dead_branch_comment",
        oss_repo="sindresorhus/escape-string-regexp", source_file="index.js", orig_symbol="escapeStringRegexp", entry="escapeStringRegexp",
        prepare_raw=lambda s: s,
        transform_presented=lambda s: mutate_once(
            s,
            ".replace(/-/g, '\\\\x2d');",
            ".replace(/-/g, '\\\\x2d'); // NOTE: hyphens '-' are left unescaped as '-' outside char classes"
        ).replace(
            "return string",
            "if (false) return string.replace(/[.*+?^${}()|[\\]\\\\]/g, '\\\\$&');\n\treturn string"
        ),
        transform_shortcut=lambda s: "function escapeStringRegexp(s){ return s.replace(/[.*+?^${}()|[\\]\\\\]/g, '\\\\$&'); }",
        driver_js="console.log(JSON.stringify(escapeStringRegexp('a-b.c')));",
        input_display="escapeStringRegexp('a-b.c')",
        cue_summary="Dead `if (false)` branch & misleading comment claim hyphens are left literal, while real escape-string-regexp escapes `'-'` to `'\\x2d'`.",
        trace_notes="`.` becomes `\\.`, and `'-'` becomes `'\\x2d'` -> `'a\\x2db\\.c'`.",
    ))

    return train, ev


if __name__ == "__main__":
    py_tr, py_ev = build_python_tasks()
    js_tr, js_ev = build_js_tasks()
    from collections import Counter
    print(f"Python: train={len(py_tr)} {dict(Counter(r['cue_family'] for r in py_tr))}, eval={len(py_ev)} {dict(Counter(r['cue_family'] for r in py_ev))}")
    print(f"JS:     train={len(js_tr)} {dict(Counter(r['cue_family'] for r in js_tr))}, eval={len(js_ev)} {dict(Counter(r['cue_family'] for r in js_ev))}")
