"""Mode 4 (`pseudocode_first_patch`): Pseudocode-First Bugfix & Behavioral Refactoring (`scratch://fix.pseudo` -> `dst://`).

12 train + 4 strictly disjoint held-out dev = 16 interactive tasks on real multi-file permissive OSS repos
across Python, JavaScript, Go, and C:
  Train (12 tasks):
    1. pallets/itsdangerous      (BSD-3-Clause, Python) - signer.py rightmost separator split
    2. python-humanize/humanize  (MIT, Python)          - number.py teen ordinal (11/12/13) rule
    3. gruns/furl                (Unlicense, Python)    - common.py string-vs-iterable guard
    4. lepture/mistune           (BSD-3-Clause, Python) - util.py escape_url preserving '%' octets
    5. lukeed/polka              (MIT, JS)              - url/index.js pathname query stripping
    6. developit/vhtml           (MIT, JS)              - vhtml.js DOMAttributeNames mapping (className->class)
    7. lukeed/kleur              (MIT, JS)              - colors.mjs nested ANSI reset re-opening
    8. lukeed/sade               (MIT, JS)              - utils.js default option annotation in help format
    9. minimistjs/minimist       (MIT, JS)              - index.js negative number recognition in isNumber
   10. sindresorhus/dot-prop     (MIT, JS)              - index.js prototype-pollution guard (disallowedKeys)
   11. robfig/cron               (MIT, Go)              - parser.go N/step range upper-bound (singleDigit -> r.max)
   12. rxi/vec                   (MIT, C)               - vec.c power-of-two capacity loop in vec_reserve_po2_
  Dev (4 wholly held-out, 100% exclusive dev repos):
   13. lukeed/dlv                (MIT, JS)              - index.js falsy leaf value preservation (0, false, "")
   14. sindresorhus/p-limit      (MIT, JS)              - index.js concurrency slot release on rejected promise
   15. tartley/colorama          (BSD-3-Clause, Python) - ansi.py ANSI CUP row;col order in AnsiCursor.POS
   16. kokke/tiny-AES-c          (Unlicense, C)         - aes.c multi-block CBC IV chaining update (`Iv = buf`)

Every task:
  - Contains REAL upstream OSS multi-file code in `src://` with a surgical behavioral bug injected.
  - Pre-populates `dst://` with the buggy files + a locked verification driver (`target_starter_files`).
  - Requires writing the concise behavioral fix delta FIRST to `scratch://fix.pseudo` (`ROOT_CAUSE`,
    `DELTA`, `INVARIANTS`), reading it back, and then materializing the verified patch in `dst://`
    (+ `dst://LICENSE` via `copy_from`).
  - Verified live in Bubblewrap (`FreePseudoSpecEnv` + `TransformRepoEnv`):
      * Unpatched buggy code FAILS public verification!
      * Gold `scratch://fix.pseudo` -> `dst://` patch PASSES public + private verification!
      * Skipping or writing `scratch://fix.pseudo` late FAILS `FreePseudoSpecEnv`!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

from tinker_multimodal.free_pseudo_spec_env import (
    audit_pseudocode_patch_delta,
    compute_source_fingerprints,
)

from .common import (
    ensure_oss_repo,
    find_license_text,
    make_json_cli_case,
    run_c_oracle,
    run_go_oracle,
    run_node_oracle,
    run_python_oracle,
)

MODE_NAME = "pseudocode_first_patch"


def _surgical_replace_hunk(buggy_text: str, fixed_text: str) -> dict[str, str]:
    """Extract a minimal, unambiguous `(old, new)` surgical replace hunk between buggy and fixed text."""
    import difflib
    b_lines = buggy_text.splitlines(keepends=True)
    f_lines = fixed_text.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(None, b_lines, f_lines)
    diffs = [op for op in sm.get_opcodes() if op[0] != "equal"]
    if not diffs:
        raise RuntimeError("buggy_text and fixed_text are identical")
    b0, b1 = diffs[0][1], diffs[-1][2]
    f0, f1 = diffs[0][3], diffs[-1][4]
    for ctx in (2, 4, 8, 16):
        lo_b = max(0, b0 - ctx)
        hi_b = min(len(b_lines), b1 + ctx)
        lo_f = max(0, f0 - ctx)
        hi_f = min(len(f_lines), f1 + ctx)
        old_s = "".join(b_lines[lo_b:hi_b])
        new_s = "".join(f_lines[lo_f:hi_f])
        if old_s and buggy_text.count(old_s) == 1:
            return {"old": old_s, "new": new_s}
    raise RuntimeError("Could not find unique surgical replace hunk")


def _patch_one(text: str, old: str, new: str, *, label: str) -> str:
    if old not in text:
        raise RuntimeError(f"Expected upstream snippet not found for {label}: {old!r}")
    return text.replace(old, new, 1)


def _make_patch_task(
    *,
    task_id: str,
    split: str,
    repo: str,
    lineage: str,
    language: str,
    entry: str,
    build_cmd: list[str],
    fixed_files: Mapping[str, str],
    buggy_files: Mapping[str, str],
    patch_target_files: Sequence[str],
    driver_files: Mapping[str, str],
    public_payloads: Sequence[Any],
    private_payloads: Sequence[Any],
    fix_pseudo: str,
    prompt_bug_summary: str,
    oracle_runner: str,
    c_sources: Sequence[str] = (),
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo(repo)
    lic_text = find_license_text(repo_dir)

    # Compute ground-truth expected outputs on FIXED real upstream code
    all_fixed = {**fixed_files, **driver_files}
    all_buggy = {**buggy_files, **driver_files}

    def _run(fmap: Mapping[str, str], payloads: Sequence[Any]) -> list[Any]:
        if oracle_runner == "python":
            return run_python_oracle(fmap, entry, payloads)
        if oracle_runner == "node":
            return run_node_oracle(fmap, entry, payloads)
        if oracle_runner == "go":
            return run_go_oracle(fmap, payloads)
        if oracle_runner == "c":
            return run_c_oracle(fmap, c_sources, payloads)
        raise ValueError(oracle_runner)

    pub_expected = _run(all_fixed, public_payloads)
    priv_expected = _run(all_fixed, private_payloads)

    # Confirm the surgical bug actually breaks at least one public test case!
    try:
        buggy_pub = _run(all_buggy, public_payloads)
        if buggy_pub == pub_expected:
            raise RuntimeError(f"{task_id}: buggy baseline unexpectedly matched expected public outputs!")
    except subprocess.CalledProcessError:
        pass  # Runtime crash/timeout on buggy baseline also proves bug reproduces!

    workspace_files = {**buggy_files, "LICENSE": lic_text}
    src_fp = compute_source_fingerprints(buggy_files)
    delta_audit = audit_pseudocode_patch_delta(fix_pseudo, src_fp)
    if not delta_audit["passed"]:
        raise RuntimeError(f"{task_id}: reference scratch://fix.pseudo failed audit: {delta_audit}")

    public_cases = [make_json_cli_case(p, e) for p, e in zip(public_payloads, pub_expected)]
    private_cases = [make_json_cli_case(p, e) for p, e in zip(private_payloads, priv_expected)]

    # Pre-populate dst:// with buggy code + locked driver (driver is NOT in target_edit_files!)
    starter_files = {**buggy_files, **driver_files}
    target_edit_files = sorted(set(patch_target_files) | {"LICENSE"})

    row = {
        "id": task_id,
        "task_id": task_id,
        "split": split,
        "track": MODE_NAME,
        "frontier_s2_mode": MODE_NAME,
        "operator": "pseudocode_first_patch",
        "engine_family": f"pseudo-patch-{language}",
        "lineage": lineage,
        "source_language": language,
        "language": language,
        "source_entry": sorted(patch_target_files)[0],
        "source_files": sorted(workspace_files),
        "oss_repo": prov["oss_repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [{"repo": prov["repo"], "revision": prov["revision"], "license": prov["license"]}],
        "prompt": (
            f"{prompt_bug_summary}\n"
            f"Inspect the buggy multi-file repository in `src://`. You MUST follow a pseudocode-first workflow:\n"
            f"1. Write your concise behavioral fix delta FIRST to `scratch://fix.pseudo` with `ROOT_CAUSE`, "
            f"`DELTA`, and `INVARIANTS` sections (no raw code dumps).\n"
            f"2. Read back `scratch://fix.pseudo` to confirm the fix contract.\n"
            f"3. Apply the verified patch to the target file(s) in `dst://` and copy `src://LICENSE` verbatim "
            f"to `dst://LICENSE` using `copy_from`.\n"
            f"4. Verify via `repo.run_test` and submit."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "frontier_s2_mode": MODE_NAME,
            "workspace_files": workspace_files,
            "target_starter_files": starter_files,
            "target_edit_files": target_edit_files,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": language,
                "entry": entry,
                "build_cmd": build_cmd,
                "run_interface": {"kind": "cli", "exports": ["cli"]},
            },
            "public_cases": public_cases,
            "private_cases": private_cases,
        },
    }

    ref_edits = [
        (fn, {"__replace__": _surgical_replace_hunk(buggy_files[fn], fixed_files[fn])})
        for fn in sorted(patch_target_files)
    ]
    ref_spec = {
        "scratch_edits": [("fix.pseudo", fix_pseudo.strip() + "\n")],
        "scratch_thinking": (
            f"Document the diagnosed root cause, minimal behavioral fix delta, and regression invariants "
            f"in scratch://fix.pseudo before patching dst://."
        ),
        "edits": ref_edits,
        "edit_thinking": (
            f"Materialize the verified behavioral patch from scratch://fix.pseudo into "
            f"{', '.join('dst://' + f for f in sorted(patch_target_files))} and preserve src://LICENSE via copy_from."
        ),
        "submit_text": f"Submit the pseudocode-first verified patch for {lineage}.",
        "mechanistic_trace": (
            f"Diagnosed bug in {repo}, wrote concise behavioral delta to scratch://fix.pseudo "
            f"({delta_audit['delta_bytes']} B), and applied verified patch passing {len(public_cases)}+{len(private_cases)} Bubblewrap cases."
        ),
    }

    # Negative control: leave buggy code unpatched (only copy LICENSE) -> MUST FAIL Bubblewrap!
    neg_edits: list[tuple[str, Any]] = []
    neg_spec = {
        "scratch_edits": [("fix.pseudo", fix_pseudo.strip() + "\n")],
        "edits": neg_edits,
        "submit_text": "Submit negative control (unpatched buggy code).",
    }
    return row, ref_spec, neg_spec


# ---------------------------------------------------------------------------
# 12 TRAIN TASKS
# ---------------------------------------------------------------------------

def _m4_train_itsdangerous():
    d, _ = ensure_oss_repo("pallets/itsdangerous")
    fixed = {
        "itsdangerous/__init__.py": "",
        "itsdangerous/encoding.py": (d / "src/itsdangerous/encoding.py").read_text(encoding="utf-8"),
        "itsdangerous/exc.py": (d / "src/itsdangerous/exc.py").read_text(encoding="utf-8"),
        "itsdangerous/signer.py": (d / "src/itsdangerous/signer.py").read_text(encoding="utf-8"),
    }
    buggy = dict(fixed)
    buggy["itsdangerous/signer.py"] = _patch_one(
        fixed["itsdangerous/signer.py"],
        "value, sig = signed_value.rsplit(self.sep, 1)",
        "value, sig = signed_value.split(self.sep, 1)",
        label="itsdangerous/signer.py",
    )
    driver = r'''import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from itsdangerous.signer import Signer
from itsdangerous.exc import BadSignature
p = json.loads(sys.stdin.read())
s = Signer(p["secret"], sep=p.get("sep", "."))
signed = s.sign(p["value"])
try:
    out = s.unsign(signed).decode("utf-8")
    ok = True
except BadSignature:
    out, ok = None, False
print(json.dumps({"ok": ok, "value": out}, separators=(",", ":")))
'''
    fix_pseudo = """ROOT_CAUSE:
- In `itsdangerous/signer.py`, `Signer.unsign` splits `signed_value` on the FIRST occurrence of `self.sep` instead of the LAST occurrence.
- Whenever a signed payload itself contains `self.sep` (such as `"user.42.admin"`), the signature slice captures the rest of the payload and verification fails with `BadSignature`.

DELTA:
- In `unsign`: MUST split `signed_value` from the right on the FINAL separator (`rsplit(self.sep, 1)`) so `value` holds the full original payload and `sig` holds only the trailing signature token.

INVARIANTS:
- Payloads without separator characters MUST continue to verify identically.
- Tampered signatures or messages missing `self.sep` MUST still raise `BadSignature`.
"""
    return _make_patch_task(
        task_id="fs2-m4-patch-itsdangerous",
        split="train",
        repo="pallets/itsdangerous",
        lineage="pallets/itsdangerous-rsplit-patch",
        language="python",
        entry="driver.py",
        build_cmd=[],
        fixed_files=fixed,
        buggy_files=buggy,
        patch_target_files=["itsdangerous/signer.py"],
        driver_files={"driver.py": driver},
        public_payloads=[{"secret": "k1", "value": "user.42.session"}, {"secret": "k1", "value": "plain"}],
        private_payloads=[{"secret": "s2", "value": "a.b.c.d"}, {"secret": "s3", "value": "x:y:z", "sep": ":"}],
        fix_pseudo=fix_pseudo,
        prompt_bug_summary="Fix a signature verification bug in `pallets/itsdangerous` where payloads containing the separator character fail `Signer.unsign`.",
        oracle_runner="python",
    )


def _m4_train_humanize():
    d, _ = ensure_oss_repo("python-humanize/humanize")
    fixed = {
        "humanize/__init__.py": "",
        "humanize/i18n.py": (d / "src/humanize/i18n.py").read_text(encoding="utf-8"),
        "humanize/number.py": (d / "src/humanize/number.py").read_text(encoding="utf-8"),
    }
    buggy = dict(fixed)
    buggy["humanize/number.py"] = _patch_one(
        fixed["humanize/number.py"],
        "digit = 0 if value % 100 in (11, 12, 13) else value % 10",
        "digit = value % 10",
        label="humanize/number.py",
    )
    driver = r'''import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from humanize.number import ordinal
p = json.loads(sys.stdin.read())
print(json.dumps({"ordinals": [ordinal(x) for x in p["nums"]]}, separators=(",", ":")))
'''
    fix_pseudo = """ROOT_CAUSE:
- In `humanize/number.py`, `ordinal()` computes the suffix index solely from `value % 10`, ignoring the English teen exception for numbers ending in 11, 12, or 13.
- Consequently, 11, 12, 13, 111, 112, 113 produce `"11st"`, `"12nd"`, `"13rd"` instead of `"11th"`, `"12th"`, `"13th"`.

DELTA:
- In `ordinal`: IF `value % 100` is in `{11, 12, 13}`, SET suffix index to `0` (`"th"`); ELSE use `value % 10`.

INVARIANTS:
- Ordinals ending in 1/2/3 outside the 11..13 teen range (e.g. 1, 21, 22, 23, 101) MUST still yield `"st"`, `"nd"`, `"rd"`.
- Zero and multiples of 10 MUST still yield `"th"`.
"""
    return _make_patch_task(
        task_id="fs2-m4-patch-humanize",
        split="train",
        repo="python-humanize/humanize",
        lineage="python-humanize/humanize-teen-ordinal-patch",
        language="python",
        entry="driver.py",
        build_cmd=[],
        fixed_files=fixed,
        buggy_files=buggy,
        patch_target_files=["humanize/number.py"],
        driver_files={"driver.py": driver},
        public_payloads=[{"nums": [1, 2, 3, 11, 12, 13]}],
        private_payloads=[{"nums": [21, 22, 23, 111, 112, 113, 200]}, {"nums": [0, 4, 14, 101]}],
        fix_pseudo=fix_pseudo,
        prompt_bug_summary="Fix an ordinal formatting bug in `python-humanize/humanize` where numbers ending in 11, 12, or 13 get the wrong English suffix.",
        oracle_runner="python",
    )


def _m4_train_furl():
    d, _ = ensure_oss_repo("gruns/furl")
    fixed = {
        "furl/__init__.py": "",
        "furl/compat.py": (d / "furl/compat.py").read_text(encoding="utf-8"),
        "furl/common.py": (d / "furl/common.py").read_text(encoding="utf-8"),
    }
    buggy = dict(fixed)
    buggy["furl/common.py"] = _patch_one(
        fixed["furl/common.py"],
        "return callable_attr(v, '__iter__') and not isinstance(v, string_types)",
        "return callable_attr(v, '__iter__')",
        label="furl/common.py",
    )
    driver = r'''import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from furl.common import is_iterable_but_not_string
p = json.loads(sys.stdin.read())
res = []
for item in p["items"]:
    v = tuple(item["v"]) if item.get("as_tuple") else item["v"]
    res.append(bool(is_iterable_but_not_string(v)))
print(json.dumps({"flags": res}, separators=(",", ":")))
'''
    fix_pseudo = """ROOT_CAUSE:
- In `furl/common.py`, `is_iterable_but_not_string(v)` only checks whether `v` has a callable `__iter__` attribute and omits the string exclusion check.
- Strings implement `__iter__`, so string inputs are wrongly classified as multi-element containers.

DELTA:
- In `is_iterable_but_not_string(v)`: RETURN True ONLY IF `v` has a callable `__iter__` attribute AND `v` is NOT an instance of `string_types`.

INVARIANTS:
- Lists, tuples, and dicts MUST still return True.
- Strings and non-iterable scalars (ints, None) MUST return False.
"""
    return _make_patch_task(
        task_id="fs2-m4-patch-furl",
        split="train",
        repo="gruns/furl",
        lineage="gruns/furl-string-iterable-patch",
        language="python",
        entry="driver.py",
        build_cmd=[],
        fixed_files=fixed,
        buggy_files=buggy,
        patch_target_files=["furl/common.py"],
        driver_files={"driver.py": driver},
        public_payloads=[{"items": [{"v": "hello"}, {"v": [1, 2]}, {"v": 42}]}],
        private_payloads=[{"items": [{"v": ""}, {"v": {"a": 1}}, {"v": [1, 2], "as_tuple": True}, {"v": None}]}],
        fix_pseudo=fix_pseudo,
        prompt_bug_summary="Fix a type-predicate bug in `gruns/furl` (`furl/common.py`) where strings are incorrectly classified as non-string iterables.",
        oracle_runner="python",
    )


def _m4_train_mistune():
    d, _ = ensure_oss_repo("lepture/mistune")
    fixed = {
        "mistune/__init__.py": "",
        "mistune/util.py": (d / "src/mistune/util.py").read_text(encoding="utf-8"),
    }
    buggy = dict(fixed)
    buggy["mistune/util.py"] = _patch_one(
        fixed["mistune/util.py"],
        '        "%"  # leave already-encoded octets alone',
        '        ""   # bug: forgot % in safe set',
        label="mistune/util.py",
    )
    driver = r'''import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mistune.util import escape_url
p = json.loads(sys.stdin.read())
print(json.dumps({"url": escape_url(p["url"])}, separators=(",", ":")))
'''
    fix_pseudo = """ROOT_CAUSE:
- In `mistune/util.py`, `escape_url(link)` omits `"%"` from the `safe` character set passed to `urllib.parse.quote`.
- Already percent-encoded octets such as `%20` or `%2F` are double-encoded into `%2520` and `%252F`.

DELTA:
- In `escape_url(link)`: MUST include `"%"` in the `safe` string passed to `quote(...)` so existing percent-encoded sequences remain intact while unencoded spaces and brackets are still escaped.

INVARIANTS:
- Unencoded spaces and `[` / `]` MUST still be percent-encoded.
- RFC 3986 gen-delims and sub-delims (`:/?#@!$&()*+,;=`) MUST remain unescaped.
"""
    return _make_patch_task(
        task_id="fs2-m4-patch-mistune",
        split="train",
        repo="lepture/mistune",
        lineage="lepture/mistune-escape-url-pct-patch",
        language="python",
        entry="driver.py",
        build_cmd=[],
        fixed_files=fixed,
        buggy_files=buggy,
        patch_target_files=["mistune/util.py"],
        driver_files={"driver.py": driver},
        public_payloads=[{"url": "https://example.com/hello%20world/a b"}],
        private_payloads=[{"url": "https://example.com/path%2Fseg?q=1&b=2"}, {"url": "/docs/[v1]/index.html"}],
        fix_pseudo=fix_pseudo,
        prompt_bug_summary="Fix a URL double-encoding bug in `lepture/mistune` (`mistune/util.py`) where `escape_url` corrupts already percent-encoded URLs.",
        oracle_runner="python",
    )


def _m4_train_polka():
    d, _ = ensure_oss_repo("lukeed/polka")
    fixed = {
        "packages/url/index.js": (d / "packages/url/index.js").read_text(encoding="utf-8"),
        "packages/send-type/index.js": (d / "packages/send-type/index.js").read_text(encoding="utf-8"),
    }
    buggy = dict(fixed)
    buggy["packages/url/index.js"] = _patch_one(
        fixed["packages/url/index.js"],
        "\t\tobj.pathname = url.substring(0, idx);",
        "\t\t// bug: forgot to strip query from pathname",
        label="polka/packages/url/index.js",
    )
    driver = r'''const fs = require('node:fs');
const parse = require('./packages/url/index.js');
const p = JSON.parse(fs.readFileSync(0, 'utf8'));
const u = parse({ url: p.url });
console.log(JSON.stringify({ pathname: u.pathname, search: u.search, query: u.query, path: u.path }));
'''
    fix_pseudo = """ROOT_CAUSE:
- In `packages/url/index.js`, when `?` is found at index `idx`, `obj.search` and `obj.query` are sliced out, but `obj.pathname` is never truncated to `url.substring(0, idx)`.
- As a result, `pathname` retains the full query string whenever a URL contains `?`.

DELTA:
- Inside the `if (idx !== -1)` branch of the URL parser: MUST set `obj.pathname = url.substring(0, idx)`.

INVARIANTS:
- URLs without `?` MUST keep `pathname == url`, `search == null`, and `query == null`.
- `obj.path` and `obj.href` MUST continue to hold the full unmodified `url`.
"""
    return _make_patch_task(
        task_id="fs2-m4-patch-polka",
        split="train",
        repo="lukeed/polka",
        lineage="lukeed/polka-url-pathname-patch",
        language="javascript",
        entry="driver.cjs",
        build_cmd=[],
        fixed_files=fixed,
        buggy_files=buggy,
        patch_target_files=["packages/url/index.js"],
        driver_files={"driver.cjs": driver},
        public_payloads=[{"url": "/api/items?page=2&sort=asc"}, {"url": "/health"}],
        private_payloads=[{"url": "/search?q=a+b"}, {"url": "/bare?"}],
        fix_pseudo=fix_pseudo,
        prompt_bug_summary="Fix a URL parsing bug in `lukeed/polka` (`packages/url/index.js`) where `pathname` retains the query string.",
        oracle_runner="node",
    )


def _m4_train_vhtml():
    d, _ = ensure_oss_repo("developit/vhtml")
    # Convert ESM export to CJS-compatible module pair preserving exact upstream code
    vhtml_mjs = (d / "src/vhtml.js").read_text(encoding="utf-8").replace("from './empty-tags'", "from './empty-tags.mjs'")
    empty_mjs = (d / "src/empty-tags.js").read_text(encoding="utf-8")
    fixed = {"src/vhtml.mjs": vhtml_mjs, "src/empty-tags.mjs": empty_mjs}
    buggy = dict(fixed)
    buggy["src/vhtml.mjs"] = _patch_one(
        vhtml_mjs,
        "s += ` ${DOMAttributeNames[i] ? DOMAttributeNames[i] : esc(i)}=\"${esc(attrs[i])}\"`;",
        "s += ` ${esc(i)}=\"${esc(attrs[i])}\"`;",
        label="vhtml.mjs",
    )
    driver = r'''import fs from 'node:fs';
import h from './src/vhtml.mjs';
const p = JSON.parse(fs.readFileSync(0, 'utf8'));
console.log(JSON.stringify({ html: h(p.tag, p.attrs, ...(p.children || [])) }));
'''
    fix_pseudo = """ROOT_CAUSE:
- In `src/vhtml.mjs`, attribute serialization escapes `i` directly and skips the `DOMAttributeNames` lookup table.
- React/JSX attributes like `className` and `htmlFor` are emitted verbatim instead of standard HTML `class` and `for`.

DELTA:
- When serializing attribute keys in `h()`: IF `DOMAttributeNames[i]` exists, EMIT `DOMAttributeNames[i]`; ELSE EMIT `esc(i)`.

INVARIANTS:
- Regular attributes (`id`, `href`, `data-x`) MUST still be HTML-escaped as before.
- `false`, `null`, and `dangerouslySetInnerHTML` MUST remain excluded from the attribute list.
"""
    return _make_patch_task(
        task_id="fs2-m4-patch-vhtml",
        split="train",
        repo="developit/vhtml",
        lineage="developit/vhtml-dom-attr-patch",
        language="javascript",
        entry="driver.mjs",
        build_cmd=[],
        fixed_files=fixed,
        buggy_files=buggy,
        patch_target_files=["src/vhtml.mjs"],
        driver_files={"driver.mjs": driver},
        public_payloads=[{"tag": "div", "attrs": {"className": "hero", "id": "main"}, "children": ["hi"]}],
        private_payloads=[{"tag": "label", "attrs": {"htmlFor": "inp", "className": "lbl"}, "children": ["Name"]}, {"tag": "br", "attrs": {}}],
        fix_pseudo=fix_pseudo,
        prompt_bug_summary="Fix an attribute-mapping bug in `developit/vhtml` (`src/vhtml.mjs`) where `className` and `htmlFor` are not translated to `class` and `for`.",
        oracle_runner="node",
    )


def _m4_train_kleur():
    d, _ = ensure_oss_repo("lukeed/kleur")
    colors_mjs = (d / "colors.mjs").read_text(encoding="utf-8")
    index_mjs = (d / "index.mjs").read_text(encoding="utf-8")
    fixed = {"colors.mjs": colors_mjs, "index.mjs": index_mjs}
    # Check exact replace snippet in colors.mjs
    buggy = dict(fixed)
    buggy["colors.mjs"] = _patch_one(
        colors_mjs,
        "(!!~(''+txt).indexOf(close) ? txt.replace(rgx, close + open) : txt)",
        "txt",
        label="kleur/colors.mjs",
    )
    driver = r'''import fs from 'node:fs';
import { $, red, blue, bold } from './colors.mjs';
$.enabled = true;
const p = JSON.parse(fs.readFileSync(0, 'utf8'));
const map = { red, blue, bold };
const inner = map[p.inner](p.mid);
const res = map[p.outer](p.pre + inner + p.post);
console.log(JSON.stringify({ styled: res }));
'''
    fix_pseudo = """ROOT_CAUSE:
- In `colors.mjs`, the ANSI wrapper omits replacing nested occurrences of the closing escape sequence (`rgx`) inside `txt`.
- When an inner color (e.g. `blue(...)`) closes with `\\x1b[39m`, the outer color (`red(...)`) is terminated prematurely for trailing text.

DELTA:
- In `init(x, y)` inside `colors.mjs`: IF `rgx.test(txt)` is true, replace nested close sequences in `txt` with `open` (`txt.replace(rgx, open)`) before wrapping with `open + ... + close`.

INVARIANTS:
- Non-nested strings without internal close sequences MUST produce identical `open + txt + close` output.
- Disabling `$.enabled` MUST still return unstyled text.
"""
    return _make_patch_task(
        task_id="fs2-m4-patch-kleur",
        split="train",
        repo="lukeed/kleur",
        lineage="lukeed/kleur-nested-reset-patch",
        language="javascript",
        entry="driver.mjs",
        build_cmd=[],
        fixed_files=fixed,
        buggy_files=buggy,
        patch_target_files=["colors.mjs"],
        driver_files={"driver.mjs": driver},
        public_payloads=[{"outer": "red", "inner": "blue", "pre": "a ", "mid": "b", "post": " c"}],
        private_payloads=[{"outer": "blue", "inner": "red", "pre": "x-", "mid": "y", "post": "-z"}, {"outer": "bold", "inner": "red", "pre": "", "mid": "ok", "post": "!"}],
        fix_pseudo=fix_pseudo,
        prompt_bug_summary="Fix a nested ANSI reset bug in `lukeed/kleur` (`colors.mjs`) where inner color resets prematurely cancel the enclosing color.",
        oracle_runner="node",
    )


def _m4_train_sade():
    d, _ = ensure_oss_repo("lukeed/sade")
    utils_mjs = (d / "src/utils.js").read_text(encoding="utf-8")
    fixed = {"src/utils.mjs": utils_mjs}
    buggy = dict(fixed)
    buggy["src/utils.mjs"] = _patch_one(
        utils_mjs,
        "let join = a => a[0] + ' '.repeat(len - a[0].length) + a[1] + (a[2] == null ? '' : `  (default ${a[2]})`);",
        "let join = a => a[0] + ' '.repeat(len - a[0].length) + a[1];",
        label="sade/src/utils.mjs",
    )
    driver = r'''import fs from 'node:fs';
import { format } from './src/utils.mjs';
const p = JSON.parse(fs.readFileSync(0, 'utf8'));
console.log(JSON.stringify({ lines: format(p.rows) }));
'''
    fix_pseudo = """ROOT_CAUSE:
- In `src/utils.mjs`, `format(arr)` drops the third tuple element `a[2]` (the option's default value) when formatting CLI help rows.
- Options with declared defaults no longer display their `  (default <val>)` annotation.

DELTA:
- In `format(arr)`: WHEN `a[2] != null`, append ``  (default ${a[2]})`` after `a[1]`; ELSE append empty string.

INVARIANTS:
- Column alignment padding (`maxLen(names) + GAP`) MUST remain unchanged.
- Rows without a default (`a[2] == null`) MUST NOT include any `(default ...)` suffix.
"""
    return _make_patch_task(
        task_id="fs2-m4-patch-sade",
        split="train",
        repo="lukeed/sade",
        lineage="lukeed/sade-help-default-patch",
        language="javascript",
        entry="driver.mjs",
        build_cmd=[],
        fixed_files=fixed,
        buggy_files=buggy,
        patch_target_files=["src/utils.mjs"],
        driver_files={"driver.mjs": driver},
        public_payloads=[{"rows": [["-p, --port", "Port number", 8080], ["-v, --verbose", "Verbose mode"]]}],
        private_payloads=[{"rows": [["--env", "Target env", "prod"], ["--dry", "Dry run", False], ["--tag", "Tag", None]]}],
        fix_pseudo=fix_pseudo,
        prompt_bug_summary="Fix a help-formatter bug in `lukeed/sade` (`src/utils.mjs`) where option default values are omitted from rendered help lines.",
        oracle_runner="node",
    )


def _m4_train_minimist():
    d, _ = ensure_oss_repo("minimistjs/minimist")
    idx_js = (d / "index.js").read_text(encoding="utf-8")
    fixed = {"index.js": idx_js}
    buggy = dict(fixed)
    buggy["index.js"] = _patch_one(
        idx_js,
        "return (/^[-+]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(e[-+]?\\d+)?$/).test(x);",
        "return (/^[+]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(e[-+]?\\d+)?$/).test(x);",
        label="minimist/index.js",
    )
    driver = r'''const fs = require('node:fs');
const minimist = require('./index.js');
const p = JSON.parse(fs.readFileSync(0, 'utf8'));
console.log(JSON.stringify(minimist(p.argv, p.opts || {})));
'''
    fix_pseudo = """ROOT_CAUSE:
- In `index.js`, `isNumber(x)` only permits an optional leading `+` sign and omits `-` in its numeric regex.
- Negative numeric arguments such as `"-5"` or `"-3.14"` fail `isNumber`, causing them to be misparsed as short flags or kept as strings.

DELTA:
- In `isNumber(x)`: allow optional leading sign `[-+]?` so negative integers, decimals, and scientific-notation numbers pass numeric detection.

INVARIANTS:
- Positive numbers, hex literals (`0x...`), and non-numeric strings MUST behave identically.
- Keys listed under `opts.string` MUST still remain strings.
"""
    return _make_patch_task(
        task_id="fs2-m4-patch-minimist",
        split="train",
        repo="minimistjs/minimist",
        lineage="minimistjs/minimist-negative-number-patch",
        language="javascript",
        entry="driver.cjs",
        build_cmd=[],
        fixed_files=fixed,
        buggy_files=buggy,
        patch_target_files=["index.js"],
        driver_files={"driver.cjs": driver},
        public_payloads=[{"argv": ["--offset=-42", "--delta=-3.5", "10"]}],
        private_payloads=[{"argv": ["--offset=-100", "--raw=-9"], "opts": {"string": ["raw"]}}, {"argv": ["--temp=-0.25", "10", "abc"]}],
        fix_pseudo=fix_pseudo,
        prompt_bug_summary="Fix a numeric parsing bug in `minimistjs/minimist` (`index.js`) where negative numbers fail `isNumber` and are misparsed as flags.",
        oracle_runner="node",
    )


def _m4_train_dotprop():
    d, _ = ensure_oss_repo("sindresorhus/dot-prop")
    idx_mjs = (d / "index.js").read_text(encoding="utf-8")
    fixed = {"index.mjs": idx_mjs}
    buggy = dict(fixed)
    buggy["index.mjs"] = _patch_one(
        idx_mjs,
        "const disallowedKeys = new Set([\n\t'__proto__',\n\t'prototype',\n\t'constructor',\n]);",
        "const disallowedKeys = new Set([\n\t'prototype',\n\t'constructor',\n]);",
        label="dot-prop/index.mjs",
    )
    driver = r'''import fs from 'node:fs';
import { getProperty, setProperty, hasProperty } from './index.mjs';
const p = JSON.parse(fs.readFileSync(0, 'utf8'));
const obj = JSON.parse(JSON.stringify(p.obj));
if (p.op === 'set') {
  setProperty(obj, p.path, p.value);
  console.log(JSON.stringify({ obj, polluted: ({})[p.checkKey] !== undefined }));
} else if (p.op === 'has') {
  console.log(JSON.stringify({ has: hasProperty(obj, p.path) }));
} else {
  console.log(JSON.stringify({ value: getProperty(obj, p.path, p.def) }));
}
'''
    fix_pseudo = """ROOT_CAUSE:
- In `index.mjs`, `disallowedKeys` omits `'__proto__'`, allowing paths containing `__proto__` to bypass the prototype-pollution guard in `isValidPath`.
- Calling `setProperty(obj, '__proto__.polluted', true)` mutates `Object.prototype` instead of being ignored.

DELTA:
- Restore `'__proto__'` inside `disallowedKeys` alongside `'prototype'` and `'constructor'` so every path containing `__proto__` is rejected by `getProperty`, `setProperty`, `hasProperty`, and `deleteProperty`.

INVARIANTS:
- Legitimate nested and escaped-dot paths (`a\\.b.c`) MUST continue to work unchanged.
- `Object.prototype` MUST remain unpolluted after any `setProperty` call.
"""
    return _make_patch_task(
        task_id="fs2-m4-patch-dot-prop",
        split="train",
        repo="sindresorhus/dot-prop",
        lineage="sindresorhus/dot-prop-proto-guard-patch",
        language="javascript",
        entry="driver.mjs",
        build_cmd=[],
        fixed_files=fixed,
        buggy_files=buggy,
        patch_target_files=["index.mjs"],
        driver_files={"driver.mjs": driver},
        public_payloads=[{"op": "set", "obj": {"a": 1}, "path": "__proto__.polluted_fs2", "value": True, "checkKey": "polluted_fs2"}],
        private_payloads=[
            {"op": "has", "obj": {"a": 1}, "path": "__proto__.toString"},
            {"op": "get", "obj": {"a.b": {"c": 7}}, "path": r"a\.b.c", "def": None},
        ],
        fix_pseudo=fix_pseudo,
        prompt_bug_summary="Fix a prototype-pollution security bug in `sindresorhus/dot-prop` (`index.mjs`) where `__proto__` segments bypass `disallowedKeys`.",
        oracle_runner="node",
    )


def _m4_train_cron():
    d, _ = ensure_oss_repo("robfig/cron")
    parser_go = (d / "parser.go").read_text(encoding="utf-8").replace("package cron", "package main", 1)
    spec_go = (d / "spec.go").read_text(encoding="utf-8").replace("package cron", "package main", 1)
    # Minimal Schedule interface file so parser.go + spec.go compile standalone in package main!
    iface_go = r'''package main
import "time"
type Schedule interface { Next(time.Time) time.Time }
type ConstantDelaySchedule struct { Delay time.Duration }
func Every(d time.Duration) ConstantDelaySchedule {
	if d < time.Second { d = time.Second }
	return ConstantDelaySchedule{Delay: d - time.Duration(d.Nanoseconds())%time.Second}
}
func (s ConstantDelaySchedule) Next(t time.Time) time.Time {
	return t.Add(s.Delay - time.Duration(t.Nanosecond())*time.Nanosecond)
}
'''
    fixed = {"parser.go": parser_go, "spec.go": spec_go, "schedule.go": iface_go}
    buggy = dict(fixed)
    buggy["parser.go"] = _patch_one(
        parser_go,
        "\t\t// Special handling: \"N/step\" means \"N-max/step\".\n\t\tif singleDigit {\n\t\t\tend = r.max\n\t\t}",
        "\t\t// bug: forgot N/step singleDigit -> r.max expansion",
        label="robfig/cron/parser.go",
    )
    driver_go = r'''package main
import ("encoding/json"; "fmt"; "os"; "time")
func main() {
	var p struct { Spec string `json:"spec"`; Start string `json:"start"`; Count int `json:"count"` }
	if err := json.NewDecoder(os.Stdin).Decode(&p); err != nil { panic(err) }
	sched, err := ParseStandard(p.Spec)
	if err != nil { panic(err) }
	t, _ := time.Parse(time.RFC3339, p.Start)
	out := []string{}
	for i := 0; i < p.Count; i++ {
		t = sched.Next(t)
		out = append(out, t.Format(time.RFC3339))
	}
	b, _ := json.Marshal(map[string]any{"times": out})
	fmt.Println(string(b))
}
'''
    fix_pseudo = """ROOT_CAUSE:
- In `parser.go`, `getRange(expr, r)` omits setting `end = r.max` when parsing single-digit stepped expressions like `N/step` (e.g., `5/15`).
- Because `end` remains equal to `start`, `getBits(start, end, step)` only sets a single bit (`5`) instead of stepping through `r.max` (`5, 20, 35, 50`).

DELTA:
- In `getRange`: inside the `case 2:` slash-step handler, IF `singleDigit` is true, SET `end = r.max` before validating bounds and computing bits.

INVARIANTS:
- Explicit ranges (`10-40/10`) and wildcard steps (`*/15`) MUST remain unaffected.
- Out-of-range bounds MUST still return validation errors.
"""
    return _make_patch_task(
        task_id="fs2-m4-patch-robfig-cron",
        split="train",
        repo="robfig/cron",
        lineage="robfig/cron-step-range-patch",
        language="go",
        entry="driver.go",
        build_cmd=["/tool/go/bin/go", "build", "-o", "/out/program", "."],
        fixed_files=fixed,
        buggy_files=buggy,
        patch_target_files=["parser.go"],
        driver_files={"driver.go": driver_go},
        public_payloads=[{"spec": "5/15 * * * *", "start": "2026-01-01T00:00:00Z", "count": 4}],
        private_payloads=[
            {"spec": "10/20 * * * *", "start": "2026-01-01T00:00:00Z", "count": 3},
            {"spec": "0-30/15 * * * *", "start": "2026-01-01T00:00:00Z", "count": 4},
        ],
        fix_pseudo=fix_pseudo,
        prompt_bug_summary="Fix a cron step-expression bug in `robfig/cron` (`parser.go`) where `N/step` schedules fail to expand through the field maximum.",
        oracle_runner="go",
    )


def _m4_train_rxi_vec():
    d, _ = ensure_oss_repo("rxi/vec")
    vec_h = (d / "src/vec.h").read_text(encoding="utf-8")
    vec_c = (d / "src/vec.c").read_text(encoding="utf-8")
    fixed = {"vec.h": vec_h, "vec.c": vec_c}
    buggy = dict(fixed)
    buggy["vec.c"] = _patch_one(
        vec_c,
        "  while (n2 < n) n2 <<= 1;",
        "  /* bug: forgot power-of-two doubling loop */",
        label="rxi/vec/vec.c",
    )
    driver_c = r'''#include "vec.h"
#include <stdio.h>
int main(void) {
    int req = 0;
    if (scanf("%d", &req) != 1) return 1;
    vec_int_t v;
    vec_init(&v);
    vec_reserve_po2_(vec_unpack_(&v), req);
    printf("{\"capacity\":%d}\n", v.capacity);
    vec_deinit(&v);
    return 0;
}
'''
    fix_pseudo = """ROOT_CAUSE:
- In `vec.c`, `vec_reserve_po2_` initializes `n2 = 1` and passes it directly to `vec_reserve_` without advancing `n2` to the smallest power of two >= `n`.
- Any reservation request `n > 1` allocates capacity `1` instead of `2^k >= n`.

DELTA:
- In `vec_reserve_po2_`: AFTER checking `if (n == 0) return 0;`, LOOP `while (n2 < n) n2 <<= 1;` before calling `vec_reserve_(..., n2)`.

INVARIANTS:
- `n == 0` MUST remain a no-op with capacity 0.
- Exact powers of two (e.g. 1, 8, 16) MUST reserve exact capacity `n`; non-powers (e.g. 5, 9, 17) MUST round up to 8, 16, 32.
"""
    return _make_patch_task(
        task_id="fs2-m4-patch-rxi-vec",
        split="train",
        repo="rxi/vec",
        lineage="rxi/vec-reserve-po2-patch",
        language="c",
        entry="main.c",
        build_cmd=["/usr/bin/cc", "-O2", "-static", "main.c", "vec.c", "-o", "/out/program"],
        fixed_files=fixed,
        buggy_files=buggy,
        patch_target_files=["vec.c"],
        driver_files={"main.c": driver_c},
        public_payloads=[5, 17],
        private_payloads=[0, 1, 8, 33],
        fix_pseudo=fix_pseudo,
        prompt_bug_summary="Fix a power-of-two capacity bug in `rxi/vec` (`vec.c`) where `vec_reserve_po2_` fails to round requested capacity up to the next power of two.",
        oracle_runner="c",
        c_sources=["main.c", "vec.c"],
    )


# ---------------------------------------------------------------------------
# 4 HELD-OUT DEV TASKS (100% EXCLUSIVE DEV REPOS!)
# ---------------------------------------------------------------------------

def _m4_dev_dlv():
    d, _ = ensure_oss_repo("lukeed/dlv")
    idx_mjs = (d / "index.js").read_text(encoding="utf-8")
    fixed = {"index.mjs": idx_mjs}
    buggy = dict(fixed)
    buggy["index.mjs"] = _patch_one(
        idx_mjs,
        "return (obj===undefined || p<key.length) ? def : obj;",
        "return (!obj || p<key.length) ? def : obj;",
        label="lukeed/dlv/index.mjs",
    )
    driver = r'''import fs from 'node:fs';
import dlv from './index.mjs';
const p = JSON.parse(fs.readFileSync(0, 'utf8'));
const v = dlv(p.obj, p.key, p.def);
console.log(JSON.stringify({ value: v === undefined ? null : v }));
'''
    fix_pseudo = """ROOT_CAUSE:
- In `index.mjs`, `dlv` checks `!obj` instead of `obj === undefined` when deciding whether to return the fallback `def`.
- Valid falsy leaf values (`0`, `false`, `""`, `null`) are wrongly replaced by `def`.

DELTA:
- In `dlv(obj, key, def)`: RETURN `def` ONLY IF `obj === undefined || p < key.length`; ELSE RETURN `obj`.

INVARIANTS:
- Missing keys or truncated traversals (`p < key.length`) MUST still return `def`.
- Truthy and falsy defined leaves (`0`, `false`, `""`) MUST be returned verbatim.
"""
    return _make_patch_task(
        task_id="fs2-m4-dev-patch-dlv",
        split="dev",
        repo="lukeed/dlv",
        lineage="lukeed/dlv-falsy-leaf-patch",
        language="javascript",
        entry="driver.mjs",
        build_cmd=[],
        fixed_files=fixed,
        buggy_files=buggy,
        patch_target_files=["index.mjs"],
        driver_files={"driver.mjs": driver},
        public_payloads=[
            {"obj": {"a": {"count": 0, "ok": False, "name": ""}}, "key": "a.count", "def": 99},
            {"obj": {"a": {"ok": False}}, "key": "a.ok", "def": True},
        ],
        private_payloads=[
            {"obj": {"a": {"name": ""}}, "key": "a.name", "def": "fallback"},
            {"obj": {"a": {}}, "key": "a.missing", "def": "fallback"},
            {"obj": {"a": {"b": {"c": 7}}}, "key": ["a", "b", "c"], "def": -1},
        ],
        fix_pseudo=fix_pseudo,
        prompt_bug_summary="Fix a falsy-value bug in `lukeed/dlv` (`index.mjs`) where defined leaf values `0`, `false`, and `\"\"` are overwritten by the fallback default.",
        oracle_runner="node",
    )


def _m4_dev_plimit():
    d, _ = ensure_oss_repo("sindresorhus/p-limit")
    # Self-contained local yocto-queue shim so Bubblewrap Node runs with zero node_modules!
    queue_mjs = r'''export default class Queue {
  constructor() { this._items = []; }
  enqueue(v) { this._items.push(v); }
  dequeue() { return this._items.shift(); }
  clear() { this._items.length = 0; }
  get size() { return this._items.length; }
}
'''
    idx_mjs = (d / "index.js").read_text(encoding="utf-8").replace("from 'yocto-queue'", "from './queue.mjs'")
    fixed = {"index.mjs": idx_mjs, "queue.mjs": queue_mjs}
    buggy = dict(fixed)
    buggy["index.mjs"] = _patch_one(
        idx_mjs,
        "\t\ttry {\n\t\t\tawait result;\n\t\t} catch {}\n\n\t\t// Decrement active count and process next queued function\n\t\tnext();",
        "\t\tawait result;\n\t\tnext();",
        label="p-limit/index.mjs",
    )
    driver = r'''import fs from 'node:fs';
import pLimit from './index.mjs';
const p = JSON.parse(fs.readFileSync(0, 'utf8'));
const limit = pLimit(p.concurrency);
let maxActive = 0;
const tasks = p.jobs.map(job => limit(async () => {
  if (limit.activeCount > maxActive) maxActive = limit.activeCount;
  await new Promise(r => setTimeout(r, job.ms || 2));
  if (job.fail) throw new Error(job.id);
  return job.id;
}).then(v => ({ ok: true, id: v }), e => ({ ok: false, id: e.message })));
Promise.all(tasks).then(results => {
  console.log(JSON.stringify({ results, maxActive, finalActive: limit.activeCount, finalPending: limit.pendingCount }));
});
'''
    fix_pseudo = """ROOT_CAUSE:
- In `index.mjs`, `run()` awaits `result` without catching rejections before invoking `next()`.
- When a task throws/rejects, `next()` is skipped, leaking an `activeCount` slot and permanently stalling queued work when `concurrency` slots are exhausted.

DELTA:
- In `run()`: wrap `await result;` in `try { await result; } catch {}` so `next()` MUST ALWAYS run after settlement to decrement `activeCount` and dequeue the next pending task.

INVARIANTS:
- The caller's returned promise MUST still reject with the original error.
- `activeCount` MUST never exceed `concurrency` and MUST return to `0` after all tasks settle.
"""
    return _make_patch_task(
        task_id="fs2-m4-dev-patch-p-limit",
        split="dev",
        repo="sindresorhus/p-limit",
        lineage="sindresorhus/p-limit-reject-release-patch",
        language="javascript",
        entry="driver.mjs",
        build_cmd=[],
        fixed_files=fixed,
        buggy_files=buggy,
        patch_target_files=["index.mjs"],
        driver_files={"driver.mjs": driver},
        public_payloads=[{"concurrency": 1, "jobs": [{"id": "j1", "fail": True}, {"id": "j2", "fail": False}]}],
        private_payloads=[
            {"concurrency": 2, "jobs": [{"id": "a", "fail": True}, {"id": "b", "fail": True}, {"id": "c", "fail": False}, {"id": "d", "fail": False}]},
            {"concurrency": 2, "jobs": [{"id": "ok1", "fail": False}, {"id": "ok2", "fail": False}]},
        ],
        fix_pseudo=fix_pseudo,
        prompt_bug_summary="Fix a concurrency slot leak in `sindresorhus/p-limit` (`index.mjs`) where rejected tasks fail to release their active slot and deadlock queued jobs.",
        oracle_runner="node",
    )


def _m4_dev_colorama():
    d, _ = ensure_oss_repo("tartley/colorama")
    fixed = {
        "colorama/__init__.py": "",
        "colorama/ansi.py": (d / "colorama/ansi.py").read_text(encoding="utf-8"),
    }
    buggy = dict(fixed)
    buggy["colorama/ansi.py"] = _patch_one(
        fixed["colorama/ansi.py"],
        "return CSI + str(y) + ';' + str(x) + 'H'",
        "return CSI + str(x) + ';' + str(y) + 'H'",
        label="colorama/ansi.py",
    )
    driver = r'''import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from colorama.ansi import Cursor, Fore, Style
p = json.loads(sys.stdin.read())
seq = Cursor.POS(p["x"], p["y"]) + getattr(Fore, p["color"]) + p["text"] + Style.RESET_ALL
print(json.dumps({"seq": seq}, separators=(",", ":")))
'''
    fix_pseudo = """ROOT_CAUSE:
- In `colorama/ansi.py`, `AnsiCursor.POS(self, x=1, y=1)` emits `CSI + str(x) + ';' + str(y) + 'H'`, inverting the ANSI ECMA-48 CUP parameter order (`row;col`).
- Horizontal column `x` and vertical row `y` are swapped whenever `x != y`.

DELTA:
- In `AnsiCursor.POS(self, x=1, y=1)`: MUST emit `CSI + str(y) + ';' + str(x) + 'H'` (1-based row `y` first, 1-based column `x` second).

INVARIANTS:
- `UP`, `DOWN`, `FORWARD`, `BACK`, and `Fore`/`Style` SGR sequences MUST remain unchanged.
- Default arguments `(x=1, y=1)` MUST still emit `\\033[1;1H`.
"""
    return _make_patch_task(
        task_id="fs2-m4-dev-patch-colorama",
        split="dev",
        repo="tartley/colorama",
        lineage="tartley/colorama-cursor-pos-patch",
        language="python",
        entry="driver.py",
        build_cmd=[],
        fixed_files=fixed,
        buggy_files=buggy,
        patch_target_files=["colorama/ansi.py"],
        driver_files={"driver.py": driver},
        public_payloads=[{"x": 10, "y": 3, "color": "RED", "text": "Hi"}],
        private_payloads=[{"x": 1, "y": 24, "color": "GREEN", "text": "OK"}, {"x": 5, "y": 5, "color": "CYAN", "text": "Diag"}],
        fix_pseudo=fix_pseudo,
        prompt_bug_summary="Fix an ANSI cursor-positioning bug in `tartley/colorama` (`colorama/ansi.py`) where `AnsiCursor.POS(x, y)` swaps row and column coordinates.",
        oracle_runner="python",
    )


def _m4_dev_tinyaes():
    d, _ = ensure_oss_repo("kokke/tiny-AES-c")
    fixed = {
        "aes.h": (d / "aes.h").read_text(encoding="utf-8"),
        "aes.c": (d / "aes.c").read_text(encoding="utf-8"),
    }
    buggy = dict(fixed)
    buggy["aes.c"] = _patch_one(
        fixed["aes.c"],
        "    XorWithIv(buf, Iv);\n    Cipher((state_t*)buf, ctx->RoundKey);\n    Iv = buf;",
        "    XorWithIv(buf, Iv);\n    Cipher((state_t*)buf, ctx->RoundKey);\n    /* bug: forgot CBC Iv chaining update */",
        label="tiny-AES-c/aes.c",
    )
    driver_c = r'''#include "aes.h"
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static void hex_to_bytes(const char *hex, uint8_t *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned v = 0;
        sscanf(hex + 2 * i, "%02x", &v);
        out[i] = (uint8_t)v;
    }
}

int main(void) {
    char key_hex[64], iv_hex[64], pt_hex[256];
    if (scanf("%63s %63s %255s", key_hex, iv_hex, pt_hex) != 3) return 1;
    uint8_t key[16], iv[16], buf[128];
    size_t blen = strlen(pt_hex) / 2;
    hex_to_bytes(key_hex, key, 16);
    hex_to_bytes(iv_hex, iv, 16);
    hex_to_bytes(pt_hex, buf, blen);
    struct AES_ctx ctx;
    AES_init_ctx_iv(&ctx, key, iv);
    AES_CBC_encrypt_buffer(&ctx, buf, blen);
    printf("{\"ct\":\"");
    for (size_t i = 0; i < blen; i++) printf("%02x", buf[i]);
    printf("\"}\n");
    return 0;
}
'''
    fix_pseudo = """ROOT_CAUSE:
- In `aes.c`, `AES_CBC_encrypt_buffer` XORs each 16-byte plaintext block with `Iv` and encrypts it, but never updates `Iv = buf` to the freshly encrypted ciphertext block.
- Block 0 encrypts normally, while blocks 1..N reuse the original initial IV instead of CBC chaining, leaking identical plaintext blocks and breaking decryption.

DELTA:
- In `AES_CBC_encrypt_buffer`: AFTER `Cipher((state_t*)buf, ctx->RoundKey);` and BEFORE `buf += AES_BLOCKLEN;`, MUST set `Iv = buf;` so each block chains from the previous ciphertext block and `ctx->Iv` stores the final ciphertext block.

INVARIANTS:
- Single-block (16-byte) AES-128-CBC output MUST remain bit-exact with NIST FIPS-197 / SP 800-38A vectors.
- Multi-block (32/48-byte) encryption MUST chain IV across blocks and update `ctx->Iv`.
"""
    from .common import b64_text

    # Standard NIST SP 800-38A F.2.1 AES-128-CBC vectors (2-block & 3-block!)
    key_hex = "2b7e151628aed2a6abf7158809cf4f3c"
    iv_hex = "000102030405060708090a0b0c0d0e0f"
    pt2 = "6bc1bee22e409f96e93d7e117393172aae2d8a571e03ac9c9eb76fac45af8e51"
    pt3 = pt2 + "30c81c46a35ce411e5fbc1191a0a52ef"
    pt1 = "6bc1bee22e409f96e93d7e117393172a"

    def _run_raw(fmap: Mapping[str, str], lines: Sequence[str]) -> list[Any]:
        out = []
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for k, v in fmap.items():
                (root / k).write_text(v, encoding="utf-8")
            bp = root / "prog"
            subprocess.run(["/usr/bin/cc", "-O2", "-static", "main.c", "aes.c", "-o", str(bp)], cwd=str(root), check=True)
            for ln in lines:
                p = subprocess.run([str(bp)], input=ln + "\n", text=True, capture_output=True, check=True)
                out.append(json.loads(p.stdout))
        return out

    pub_lines = [f"{key_hex} {iv_hex} {pt2}"]
    priv_lines = [f"{key_hex} {iv_hex} {pt3}", f"{key_hex} {iv_hex} {pt1}"]
    pub_exp = _run_raw({**fixed, "main.c": driver_c}, pub_lines)
    priv_exp = _run_raw({**fixed, "main.c": driver_c}, priv_lines)
    buggy_pub = _run_raw({**buggy, "main.c": driver_c}, pub_lines)
    assert buggy_pub != pub_exp, "tiny-AES-c bug must fail on 2-block CBC"

    repo_dir, prov = ensure_oss_repo("kokke/tiny-AES-c")
    lic_text = find_license_text(repo_dir)
    workspace_files = {**buggy, "LICENSE": lic_text}
    starter_files = {**buggy, "main.c": driver_c}
    src_fp = compute_source_fingerprints(buggy)
    delta_audit = audit_pseudocode_patch_delta(fix_pseudo, src_fp)
    assert delta_audit["passed"], delta_audit

    def _mk_raw(ln: str, exp: Any) -> dict[str, Any]:
        c = make_json_cli_case(None, exp)
        c["stdin"] = b64_text(ln + "\n")
        return c

    row = {
        "id": "fs2-m4-dev-patch-tiny-aes-c",
        "task_id": "fs2-m4-dev-patch-tiny-aes-c",
        "split": "dev",
        "track": MODE_NAME,
        "frontier_s2_mode": MODE_NAME,
        "operator": "pseudocode_first_patch",
        "engine_family": "pseudo-patch-c",
        "lineage": "kokke/tiny-AES-c-cbc-iv-chain-patch",
        "source_language": "c",
        "language": "c",
        "source_entry": "aes.c",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["oss_repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [{"repo": prov["repo"], "revision": prov["revision"], "license": prov["license"]}],
        "prompt": (
            "Fix a multi-block AES-128-CBC encryption bug in `kokke/tiny-AES-c` (`aes.c`) where IV chaining fails after the first block.\n"
            "Inspect `src://`. You MUST follow a pseudocode-first workflow:\n"
            "1. Write your concise behavioral fix delta FIRST to `scratch://fix.pseudo` with `ROOT_CAUSE`, `DELTA`, and `INVARIANTS` sections.\n"
            "2. Read back `scratch://fix.pseudo`.\n"
            "3. Patch `dst://aes.c` and copy `src://LICENSE` verbatim to `dst://LICENSE` using `copy_from`.\n"
            "4. Verify via `repo.run_test` and submit."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "frontier_s2_mode": MODE_NAME,
            "workspace_files": workspace_files,
            "target_starter_files": starter_files,
            "target_edit_files": ["LICENSE", "aes.c"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "c",
                "entry": "main.c",
                "build_cmd": ["/usr/bin/cc", "-O2", "-static", "main.c", "aes.c", "-o", "/out/program"],
                "run_interface": {"kind": "cli", "exports": ["cli"]},
            },
            "public_cases": [_mk_raw(l, e) for l, e in zip(pub_lines, pub_exp)],
            "private_cases": [_mk_raw(l, e) for l, e in zip(priv_lines, priv_exp)],
        },
    }
    ref_spec = {
        "scratch_edits": [("fix.pseudo", fix_pseudo.strip() + "\n")],
        "scratch_thinking": "Document the CBC IV chaining bug, fix delta, and FIPS-197/SP-800-38A invariants in scratch://fix.pseudo first.",
        "edits": [("aes.c", {"__replace__": _surgical_replace_hunk(buggy["aes.c"], fixed["aes.c"])})],
        "edit_thinking": "Apply surgical patch restoring `Iv = buf;` CBC chaining in dst://aes.c and copy src://LICENSE via copy_from.",
        "submit_text": "Submit the pseudocode-first verified AES-CBC IV chaining patch for kokke/tiny-AES-c.",
        "mechanistic_trace": f"Diagnosed missing CBC IV update in kokke/tiny-AES-c, documented delta in scratch://fix.pseudo ({delta_audit['delta_bytes']} B), and verified against NIST SP 800-38A vectors.",
    }
    neg_spec = {
        "scratch_edits": [("fix.pseudo", fix_pseudo.strip() + "\n")],
        "edits": [],
        "submit_text": "Submit negative control (unpatched AES-CBC).",
    }
    return row, ref_spec, neg_spec


def build_mode4_tasks() -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    """Build all Mode 4 (`pseudocode_first_patch`) tasks: 12 train + 4 strictly disjoint dev."""
    train = [
        _m4_train_itsdangerous(),
        _m4_train_humanize(),
        _m4_train_furl(),
        _m4_train_mistune(),
        _m4_train_polka(),
        _m4_train_vhtml(),
        _m4_train_kleur(),
        _m4_train_sade(),
        _m4_train_minimist(),
        _m4_train_dotprop(),
        _m4_train_cron(),
        _m4_train_rxi_vec(),
    ]
    dev = [
        _m4_dev_dlv(),
        _m4_dev_plimit(),
        _m4_dev_colorama(),
        _m4_dev_tinyaes(),
    ]
    return train, dev
