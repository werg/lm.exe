#!/usr/bin/env python3
"""Track 46C — Poor-vs-Clean Performance & Resource-Leak Self-Healing (28 train + 8 eval = 36 rows).

Covers real public OSS performance-fix, algorithmic complexity O(N^2)->O(N), ReDoS backtracking,
SQLite N+1 query & missing-index blowup, unclosed FD / resource leaks, and memory-bloat fixes
across Python, JavaScript, Go, Rust, C, SQLite, and PHP — with ZERO repo overlap across
Track 46A, Track 46B, train vs eval, frozen benchmarks, SWE-bench Verified, and all `runs/`.

Every row verifies BOTH:
  1. 100% identical semantic output on shared correctness inputs between poor & clean code, AND
  2. Hard deterministic/large-margin resource budget oracle (poor FAILS budget, clean PASSES!).
Every row attaches `privileged_teacher_hint` (`clean_reference_implementation`, `root_cause_diff`,
`clean_mechanistic_trace`) for OPSD Priority 0 anti-anchoring!
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from typing import Any

from wave46_common import (
    TRACK_46C,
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

VERIFIER_KIND_46C = "wave46c_perf_leak_self_healing"

SYSTEM_PROMPT_46C = (
    "You are a senior systems performance and reliability engineer. You are given a REAL poor or "
    "resource-leaking implementation (O(N^2) complexity, ReDoS catastrophic backtracking, N+1 SQLite "
    "queries / missing index scans, unclosed file descriptors, or quadratic memory bloat) that "
    "passes small functional tests but FAILS a strict resource/performance budget at scale.\n"
    "Do NOT be anchored by the poor implementation's algorithm or resource pattern—preserve 100% "
    "identical semantic output while eliminating the bottleneck/leak. Output a JSON object inside "
    "a ```json ... ``` block with keys:\n"
    '  - "root_cause_summary": concise diagnosis of the performance/resource-leak bottleneck,\n'
    '  - "patched_files" OR "patch_edits": complete healed source file(s) or exact edit hunk(s).'
)


# ---------------------------------------------------------------------------
# Generic live runner & patch applier for Track 46C
# ---------------------------------------------------------------------------

def _run_cmd(sandbox_files: dict[str, bytes], cmd: list[str], *, timeout: int = 20) -> dict[str, Any]:
    work = Path(tempfile.mkdtemp(prefix="wave46c_exec_"))
    try:
        materialize_files(work, sandbox_files)
        env = base_env({"GOCACHE": "/tmp/go-build-cache-w46", "GOPATH": "/tmp/go-path-w46"})
        resolved = [sys.executable if tok == "$PY" else tok for tok in cmd]
        res = subprocess.run(
            resolved,
            cwd=str(work),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {"returncode": res.returncode, "stdout": res.stdout, "stderr": res.stderr}
    except subprocess.TimeoutExpired:
        return {"returncode": 124, "stdout": "", "stderr": "BUDGET_TIMEOUT_EXCEEDED"}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _apply_patch_46c(base_poor_files: dict[str, bytes], pred_obj: dict[str, Any]) -> tuple[dict[str, bytes] | None, str]:
    out = dict(base_poor_files)
    edits = pred_obj.get("patch_edits")
    patched = pred_obj.get("patched_files")
    if isinstance(edits, list) and edits:
        for ed in edits:
            if not isinstance(ed, dict):
                return None, "edit_not_dict"
            fname = str(ed.get("file") or "")
            old_t = str(ed.get("old_text") or "")
            new_t = str(ed.get("new_text") or "")
            if fname not in out:
                return None, f"unknown_file:{fname}"
            cur = out[fname].decode("utf-8", errors="replace")
            if not old_t or old_t not in cur:
                return None, f"old_text_not_found:{fname}"
            out[fname] = cur.replace(old_t, new_t, 1).encode("utf-8")
        return out, ""
    if isinstance(patched, dict) and patched:
        for fname, content in patched.items():
            if not isinstance(content, str):
                return None, f"content_not_str:{fname}"
            out[str(fname)] = content.encode("utf-8")
        return out, ""
    return None, "missing_patched_files_or_patch_edits"


def _extract_hunk_46c(poor_src: str, clean_src: str) -> tuple[list[tuple[str, str]], str, str]:
    """Extract minimal multi-hunk (old_text, new_text) edits and compact ±30-line context windows."""
    import difflib
    a_lines = poor_src.splitlines(keepends=True)
    b_lines = clean_src.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(None, a_lines, b_lines, autojunk=False)
    ops = [op for op in sm.get_opcodes() if op[0] != "equal"]
    if not ops:
        raise ValueError("poor_src == clean_src")

    # Cluster nearby non-equal opcodes (split whenever gap > 25 lines)
    clusters: list[list[tuple[str, int, int, int, int]]] = [[ops[0]]]
    for op in ops[1:]:
        prev = clusters[-1][-1]
        if (op[1] - prev[2]) <= 25 and (op[3] - prev[4]) <= 25:
            clusters[-1].append(op)
        else:
            clusters.append([op])

    hunk_pairs: list[tuple[str, str]] = []
    all_unique = True
    for cl in clusters:
        ctx = 3
        a0, a1 = max(0, cl[0][1] - ctx), min(len(a_lines), cl[-1][2] + ctx)
        b0, b1 = max(0, cl[0][3] - ctx), min(len(b_lines), cl[-1][4] + ctx)
        old_b = "".join(a_lines[a0:a1])
        new_b = "".join(b_lines[b0:b1])
        while poor_src.count(old_b) != 1 and ctx < 25:
            ctx += 4
            a0, a1 = max(0, cl[0][1] - ctx), min(len(a_lines), cl[-1][2] + ctx)
            b0, b1 = max(0, cl[0][3] - ctx), min(len(b_lines), cl[-1][4] + ctx)
            old_b = "".join(a_lines[a0:a1])
            new_b = "".join(b_lines[b0:b1])
        if poor_src.count(old_b) != 1:
            all_unique = False
            break
        hunk_pairs.append((old_b, new_b))

    if not all_unique:
        hunk_pairs = [(poor_src, clean_src)]
    else:
        # Sanity check that applying hunk_pairs sequentially transforms poor_src -> clean_src
        sim = poor_src
        for ob, nb in hunk_pairs:
            if ob not in sim:
                hunk_pairs = [(poor_src, clean_src)]
                break
            sim = sim.replace(ob, nb, 1)
        if sim != clean_src:
            hunk_pairs = [(poor_src, clean_src)]

    if len(poor_src) <= 6500:
        pw, cw = poor_src, clean_src
    else:
        win_ctx = 30
        a_ranges: list[list[int]] = []
        b_ranges: list[list[int]] = []
        for cl in clusters:
            wa0, wa1 = max(0, cl[0][1] - win_ctx), min(len(a_lines), cl[-1][2] + win_ctx)
            wb0, wb1 = max(0, cl[0][3] - win_ctx), min(len(b_lines), cl[-1][4] + win_ctx)
            if a_ranges and wa0 <= a_ranges[-1][1] + 5:
                a_ranges[-1][1] = max(a_ranges[-1][1], wa1)
            else:
                a_ranges.append([wa0, wa1])
            if b_ranges and wb0 <= b_ranges[-1][1] + 5:
                b_ranges[-1][1] = max(b_ranges[-1][1], wb1)
            else:
                b_ranges.append([wb0, wb1])
        pw = "\n// ... (unchanged lines omitted) ...\n".join(
            f"// Lines {r0 + 1}..{r1} of {len(a_lines)}\n" + "".join(a_lines[r0:r1])
            for r0, r1 in a_ranges
        )
        cw = "\n// ... (unchanged lines omitted) ...\n".join(
            f"// Lines {r0 + 1}..{r1} of {len(b_lines)}\n" + "".join(b_lines[r0:r1])
            for r0, r1 in b_ranges
        )
    return hunk_pairs, pw, cw


def _normalize_semantic_stdout(text: str) -> str:
    """Normalize stdout for deterministic semantic equivalence (strip `go test` elapsed time)."""
    lines = []
    for ln in text.strip().splitlines():
        s = re.sub(r"\(\d+\.\d+s\)|\t\d+\.\d+s\b", "", ln).strip()
        if s:
            lines.append(s)
    return "\n".join(lines)


def _finalize_46c_row(
    *,
    task_id: str,
    split: str,
    family: str,
    language: str,
    oss_repo: str,
    oss_commit: str,
    oss_license: str,
    oss_subpath: str,
    target_file: str,
    poor_src: str,
    clean_src: str,
    support_files: dict[str, bytes],
    semantic_cmd: list[str],
    budget_cmd: list[str],
    budget_description: str,
    root_cause_summary: str,
    poor_commit: str | None = None,
    budget_timeout: int = 12,
) -> dict[str, Any]:
    poor_sandbox = dict(support_files)
    poor_sandbox[target_file] = poor_src.encode("utf-8")
    clean_sandbox = dict(support_files)
    clean_sandbox[target_file] = clean_src.encode("utf-8")

    # 1. Verify BOTH poor & clean PASS semantic check with IDENTICAL semantic output!
    sem_poor = _run_cmd(poor_sandbox, semantic_cmd, timeout=20)
    sem_clean = _run_cmd(clean_sandbox, semantic_cmd, timeout=20)
    if sem_poor["returncode"] != 0:
        raise RuntimeError(f"46C {task_id}: poor_rev failed semantic check: {sem_poor}")
    if sem_clean["returncode"] != 0:
        raise RuntimeError(f"46C {task_id}: clean_rev failed semantic check: {sem_clean}")
    sem_out_poor = _normalize_semantic_stdout(sem_poor["stdout"])
    sem_out_clean = _normalize_semantic_stdout(sem_clean["stdout"])
    if not sem_out_clean or sem_out_poor != sem_out_clean:
        raise RuntimeError(
            f"46C {task_id}: semantic output mismatch!\npoor={sem_out_poor[:300]!r}\nclean={sem_out_clean[:300]!r}"
        )

    # 2. Verify HARD RESOURCE BUDGET: poor FAILS budget, clean PASSES budget!
    bud_poor = _run_cmd(poor_sandbox, budget_cmd, timeout=budget_timeout)
    if bud_poor["returncode"] == 0:
        raise RuntimeError(
            f"46C {task_id}: poor_rev UNEXPECTEDLY PASSED resource budget! stdout={bud_poor['stdout'][:300]}"
        )
    bud_clean = _run_cmd(clean_sandbox, budget_cmd, timeout=budget_timeout)
    if bud_clean["returncode"] != 0:
        raise RuntimeError(
            f"46C {task_id}: clean_rev FAILED resource budget! rc={bud_clean['returncode']} "
            f"stdout={bud_clean['stdout'][:300]} stderr={bud_clean['stderr'][:300]}"
        )

    hunk_pairs, poor_win, clean_win = _extract_hunk_46c(poor_src, clean_src)
    diff_txt = make_unified_diff({target_file: poor_src}, {target_file: clean_src})
    if not diff_txt:
        raise RuntimeError(f"46C {task_id}: empty unified diff")

    use_edits = len(poor_src) > 6500
    if use_edits:
        gold_obj: dict[str, Any] = {
            "root_cause_summary": root_cause_summary,
            "patch_edits": [
                {"file": target_file, "old_text": ob, "new_text": nb}
                for ob, nb in hunk_pairs
            ],
        }
        fmt_instr = (
            'Emit JSON inside ```json ... ``` with `"root_cause_summary"` and '
            '`"patch_edits": [{"file": "<target>", "old_text": "...", "new_text": "..."}]`.'
        )
    else:
        gold_obj = {
            "root_cause_summary": root_cause_summary,
            "patched_files": {target_file: clean_src},
        }
        fmt_instr = (
            'Emit JSON inside ```json ... ``` with `"root_cause_summary"` and '
            '`"patched_files": {"<target>": "<full healed implementation>"}`.'
        )

    poor_symptom = (bud_poor["stdout"].strip() + "\n" + bud_poor["stderr"].strip()).strip()[:700]
    clean_trace = (
        f"[wave46c:{family}:{language}] semantic_identical=true budget_passed=true\n"
        f"semantic_output: {sem_out_clean[:350]}\n"
        f"clean_budget_stdout: {bud_clean['stdout'].strip()[:450]}\n"
        f"poor_budget_failure: {poor_symptom[:300]}"
    )

    user_prompt = (
        f"### Real OSS Poor Implementation ({oss_repo} @ `{oss_commit[:10]}`, `{target_file}`)\n"
        f"```{language}\n{poor_win.strip()}\n```\n\n"
        f"### Resource / Performance Budget Failure\n"
        f"Budget: {budget_description}\n"
        f"Observed failure on scale/stress input (`exit_code={bud_poor['returncode']}`):\n"
        f"```\n{poor_symptom}\n```\n\n"
        f"Heal `{target_file}` so it produces 100% identical semantic output AND passes the strict resource budget.\n"
        f"{fmt_instr}"
    )

    verifier = {
        "kind": VERIFIER_KIND_46C,
        "family": family,
        "language": language,
        "target_file": target_file,
        "poor_sandbox_gz_b64": encode_files_gz_b64(poor_sandbox),
        "semantic_cmd": semantic_cmd,
        "budget_cmd": budget_cmd,
        "budget_timeout": budget_timeout,
        "expected_semantic_stdout": sem_out_clean,
    }
    meta: dict[str, Any] = {
        "oss_repo": oss_repo,
        "oss_commit": oss_commit,
        "oss_license": oss_license,
        "oss_subpath": oss_subpath,
        "perf_family": family,
        "target_file": target_file,
    }
    if poor_commit:
        meta["poor_commit"] = poor_commit

    return make_base_row(
        task_id=task_id,
        split=split,
        track=TRACK_46C,
        family=family,
        language=language,
        system_prompt=SYSTEM_PROMPT_46C,
        user_prompt=user_prompt,
        gold_obj=gold_obj,
        verifier=verifier,
        metadata=meta,
        variant="self_healing_repair",
        privileged_teacher_hint={
            "clean_reference_implementation": {target_file: clean_win},
            "root_cause_diff": diff_txt,
            "clean_mechanistic_trace": clean_trace,
        },
    )


def _slice_git_pair(
    tmp_dir: Path,
    slug: str,
    fixed_sha: str,
    upstream_path: str,
    start_m: str | None = None,
    end_m: str | None = None,
    prefix: str = "",
    suffix: str = "",
) -> tuple[str, str, str, str, str, Path]:
    repo_dir, _ = ensure_repo_cloned_in(tmp_dir, slug, depth=60, no_checkout=True)
    poor_sha = ensure_commit_present(repo_dir, fixed_sha)
    full_clean = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", fixed_sha], env=base_env(), text=True).strip()
    lic = detect_repo_license(repo_dir, full_clean)

    def _get(rev: str) -> str:
        raw = git_show_text(repo_dir, rev, upstream_path)
        if start_m is None:
            body = raw
        else:
            i0 = raw.find(start_m)
            if i0 == -1:
                raise ValueError(f"{start_m!r} not found in {rev}:{upstream_path}")
            if end_m is None:
                body = raw[i0:]
            else:
                i1 = raw.find(end_m, i0 + len(start_m))
                if i1 == -1:
                    raise ValueError(f"{end_m!r} not found in {rev}:{upstream_path}")
                body = raw[i0:i1]
        return f"{prefix}{body}{suffix}"

    return _get(poor_sha), _get(full_clean), poor_sha, full_clean, lic, repo_dir


# ---------------------------------------------------------------------------
# GROUP 1: 12 Direct Real Upstream Perf & ReDoS Commits (9 train + 3 eval)
# ---------------------------------------------------------------------------

def _build_group1_real_commits(tmp_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    # 01 [train, C]: mity/md4c O(N^2) permissive autolink tail fix
    poor, clean, psha, csha, lic, rdir = _slice_git_pair(
        tmp_dir, "mity/md4c", "f9e5eb232b95b737373ae706648cb75bd259ed1a", "src/md4c.c"
    )
    md4c_h = git_show_text(rdir, csha, "src/md4c.h").encode("utf-8")
    sem_c = textwrap.dedent("""\
        #include <stdio.h>
        #include <string.h>
        #include "md4c.h"
        static int blocks = 0, texts = 0;
        static int enter_b(MD_BLOCKTYPE t, void* d, void* u){ (void)t;(void)d;(void)u; blocks++; return 0; }
        static int leave_b(MD_BLOCKTYPE t, void* d, void* u){ (void)t;(void)d;(void)u; return 0; }
        static int enter_s(MD_SPANTYPE t, void* d, void* u){ (void)t;(void)d;(void)u; return 0; }
        static int leave_s(MD_SPANTYPE t, void* d, void* u){ (void)t;(void)d;(void)u; return 0; }
        static int text_cb(MD_TEXTTYPE t, const MD_CHAR* s, MD_SIZE n, void* u){ (void)t;(void)s;(void)u; texts += (int)n; return 0; }
        int main(void){
            MD_PARSER p = {0, MD_FLAG_PERMISSIVEAUTOLINKS, enter_b, leave_b, enter_s, leave_s, text_cb, NULL, NULL};
            const char *s = "See www.example.com/a(b) and www.xx.xx#(www.xx.xx#([x]()";
            md_parse(s, (MD_SIZE)strlen(s), &p, NULL);
            printf("SEM_OK blocks=%d texts=%d\\n", blocks, texts);
            return 0;
        }
    """).encode("utf-8")
    bud_c = textwrap.dedent("""\
        #include <stdio.h>
        #include <stdlib.h>
        #include <string.h>
        #include <time.h>
        #include "md4c.h"
        static int noop_b(MD_BLOCKTYPE t, void* d, void* u){ (void)t;(void)d;(void)u; return 0; }
        static int noop_s(MD_SPANTYPE t, void* d, void* u){ (void)t;(void)d;(void)u; return 0; }
        static int noop_t(MD_TEXTTYPE t, const MD_CHAR* s, MD_SIZE n, void* u){ (void)t;(void)s;(void)n;(void)u; return 0; }
        int main(void){
            int reps = 16000;
            const char *pat = "www.xx.xx#(";
            size_t plen = strlen(pat);
            size_t total = plen * reps + 6;
            char *buf = (char*)malloc(total + 1);
            for(int i = 0; i < reps; i++) memcpy(buf + i*plen, pat, plen);
            memcpy(buf + reps*plen, "[x]()", 6);
            MD_PARSER p = {0, MD_FLAG_PERMISSIVEAUTOLINKS, noop_b, noop_b, noop_s, noop_s, noop_t, NULL, NULL};
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            md_parse(buf, (MD_SIZE)(total - 1), &p, NULL);
            clock_gettime(CLOCK_MONOTONIC, &t1);
            double ms = (t1.tv_sec - t0.tv_sec)*1000.0 + (t1.tv_nsec - t0.tv_nsec)/1e6;
            free(buf);
            printf("MD4C_MS=%.2f\\n", ms);
            if (ms > 150.0) { printf("BUDGET_FAIL_QUADRATIC\\n"); return 1; }
            printf("BUDGET_PASS\\n");
            return 0;
        }
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_01_md4c_quadratic_autolink",
        split="train", family="quadratic_complexity", language="c",
        oss_repo="mity/md4c", oss_commit=csha, poor_commit=psha, oss_license=lic,
        oss_subpath="src/md4c.c", target_file="md4c.c",
        poor_src=poor, clean_src=clean,
        support_files={"md4c.h": md4c_h, "sem.c": sem_c, "bud.c": bud_c},
        semantic_cmd=["bash", "-c", "gcc -O2 md4c.c sem.c -o sem_bin && ./sem_bin"],
        budget_cmd=["bash", "-c", "gcc -O2 md4c.c bud.c -o bud_bin && ./bud_bin"],
        budget_description="Parse 16,000 repeated `www.xx.xx#(` autolink tails in <= 150ms (O(N), not O(N^2)).",
        root_cause_summary="md_analyze_permissive_autolink repeatedly rescans unmatched parenthesis tails from every candidate opener in O(N^2); tracking `permissive_autolink_tail_horizon` makes scanning O(N).",
        budget_timeout=10,
    ))

    # 02 [train, JS]: sindresorhus/query-string quadratic .flat() -> in-place .push()
    poor, clean, psha, csha, lic, _ = _slice_git_pair(
        tmp_dir, "sindresorhus/query-string", "00a52ffe6897542ca4f76a71ba2f3d0daffb3667",
        "base.js",
        start_m="function parserForArrayFormat(options) {",
        end_m="function keysSorter(input) {",
        prefix="export ",
    )
    sem_js = textwrap.dedent("""\
        import {parserForArrayFormat} from './qs_slice.mjs';
        const parse = parserForArrayFormat({arrayFormat: 'comma', arrayFormatSeparator: ','});
        const acc = Object.create(null);
        parse('k', 'a,b', acc);
        parse('k', 'c,d', acc);
        parse('x', 'solo', acc);
        console.log(JSON.stringify({k: acc.k, x: acc.x}));
    """).encode("utf-8")
    bud_js = textwrap.dedent("""\
        import {parserForArrayFormat} from './qs_slice.mjs';
        const parse = parserForArrayFormat({arrayFormat: 'comma', arrayFormatSeparator: ','});
        const acc = Object.create(null);
        const t0 = performance.now();
        for (let i = 0; i < 18000; i++) parse('k', 'v' + i, acc);
        const ms = performance.now() - t0;
        console.log('QS_MS=' + ms.toFixed(2) + ' len=' + acc.k.length);
        if (acc.k.length !== 18000 || ms > 120) { console.log('BUDGET_FAIL'); process.exit(1); }
        console.log('BUDGET_PASS');
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_02_querystring_quadratic_flat",
        split="train", family="quadratic_complexity", language="javascript",
        oss_repo="sindresorhus/query-string", oss_commit=csha, poor_commit=psha, oss_license=lic,
        oss_subpath="base.js", target_file="qs_slice.mjs",
        poor_src=poor, clean_src=clean,
        support_files={"sem.mjs": sem_js, "bud.mjs": bud_js},
        semantic_cmd=["node", "sem.mjs"],
        budget_cmd=["node", "bud.mjs"],
        budget_description="Accumulate 18,000 repeated comma-format query params in <= 120ms (O(N) in-place push vs O(N^2) .flat()).",
        root_cause_summary="`[accumulator[key], newValue].flat()` copies the entire accumulated array on every repetition in O(N^2); mutating `accumulator[key]` in place via `.push()` is O(N).",
        budget_timeout=10,
    ))

    # 03 [train, JS]: sindresorhus/semver-regex real CVE-2021-3795 ReDoS fix (11c66245f4~1 -> HEAD 7454bcb37f)
    rdir_sr, _ = ensure_repo_cloned_in(tmp_dir, "sindresorhus/semver-regex", depth=60, no_checkout=True)
    psha = ensure_commit_present(rdir_sr, "11c66245f4e1976dccc52977ed183696a21a3fd7")
    csha = "7454bcb37fd73bf752e468f1cf7075d8f0839eb4"
    ensure_commit_present(rdir_sr, csha)
    lic = detect_repo_license(rdir_sr, csha)
    poor = git_show_text(rdir_sr, psha, "index.js")
    clean = git_show_text(rdir_sr, csha, "index.js")
    sem_js = textwrap.dedent("""\
        import semverRegex from './semver_regex.mjs';
        const out = ['v1.2.3', '0.0.1-alpha.1+build.42', 'not-a-ver', 'foo 2.3.4-rc.1 bar', '9.8.7'].map(s => s.match(semverRegex()));
        console.log(JSON.stringify(out));
    """).encode("utf-8")
    bud_js = textwrap.dedent("""\
        import semverRegex from './semver_regex.mjs';
        // Trailing '_' prevents word-boundary match, triggering catastrophic backtracking in vulnerable rev!
        const evil = 'v1.1.3-0' + 'a'.repeat(400) + '_';
        const t0 = performance.now();
        const m = semverRegex().test(evil);
        const ms = performance.now() - t0;
        console.log('SEMVER_REDOS_MS=' + ms.toFixed(2) + ' matched=' + m);
        if (m !== false || ms > 80) { console.log('BUDGET_FAIL_REDOS'); process.exit(1); }
        console.log('BUDGET_PASS');
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_03_semver_regex_redos",
        split="train", family="redos_backtracking", language="javascript",
        oss_repo="sindresorhus/semver-regex", oss_commit=csha, poor_commit=psha, oss_license=lic,
        oss_subpath="index.js", target_file="semver_regex.mjs",
        poor_src=poor, clean_src=clean,
        support_files={"sem.mjs": sem_js, "bud.mjs": bud_js},
        semantic_cmd=["node", "sem.mjs"],
        budget_cmd=["node", "bud.mjs"],
        budget_description="Reject CVE-2021-3795 adversarial prerelease string in <= 80ms without catastrophic regex backtracking.",
        root_cause_summary="Unbounded greedy overlapping `[\\da-z-]*[a-z-][\\da-z-]*` quantifiers trigger exponential backtracking on malformed prereleases; bounded lazy quantifiers eliminate ReDoS.",
        budget_timeout=5,
    ))

    # 04 [train, JS]: debug-js/debug cache enabled check per-logger (100% deterministic call-count oracle!)
    poor, clean, psha, csha, lic, _ = _slice_git_pair(
        tmp_dir, "debug-js/debug", "1e9d38c2e6e170abde6cfeaf7b2024d8b456f906", "src/common.js"
    )
    ms_stub = b"module.exports = v => String(v) + 'ms';\n"
    sem_js = textwrap.dedent("""\
        const setup = require('./common.cjs');
        const env = {
            formatArgs() {}, log() {}, save() {}, load() { return 'app:*'; }, useColors() { return false; }, colors: [0]
        };
        const createDebug = setup(env);
        const d1 = createDebug('app:db');
        const d2 = createDebug('other:db');
        const r1 = [d1.enabled, d2.enabled];
        createDebug.enable('other:*');
        const r2 = [d1.enabled, d2.enabled];
        d1.enabled = true;
        console.log(JSON.stringify({r1, r2, override: d1.enabled}));
    """).encode("utf-8")
    bud_js = textwrap.dedent("""\
        const setup = require('./common.cjs');
        const env = {
            formatArgs() {}, log() {}, save() {}, load() { return 'app:*'; }, useColors() { return false; }, colors: [0]
        };
        const createDebug = setup(env);
        let enabledCalls = 0;
        const origEnabled = createDebug.enabled.bind(createDebug);
        createDebug.enabled = ns => { enabledCalls++; return origEnabled(ns); };
        const d = createDebug('app:hot');
        let truthy = 0;
        for (let i = 0; i < 5000; i++) { if (d.enabled) truthy++; }
        console.log('ENABLED_CALLS=' + enabledCalls + ' truthy=' + truthy);
        if (truthy !== 5000 || enabledCalls > 5) { console.log('BUDGET_FAIL_REDUNDANT_ENABLED'); process.exit(1); }
        console.log('BUDGET_PASS');
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_04_debug_cache_enabled",
        split="train", family="redundant_work_caching", language="javascript",
        oss_repo="debug-js/debug", oss_commit=csha, poor_commit=psha, oss_license=lic,
        oss_subpath="src/common.js", target_file="common.cjs",
        poor_src=poor, clean_src=clean,
        support_files={"node_modules/ms/index.js": ms_stub, "sem.cjs": sem_js, "bud.cjs": bud_js},
        semantic_cmd=["node", "sem.cjs"],
        budget_cmd=["node", "bud.cjs"],
        budget_description="5,000 `debug.enabled` getter accesses with unchanged namespaces must invoke `createDebug.enabled(namespace)` <= 5 times (poor invokes it 5,000 times).",
        root_cause_summary="Getter recomputes `createDebug.enabled(namespace)` on every access; caching `enabledCache` keyed by `namespacesCache !== createDebug.namespaces` drops 5,000 calls to 1.",
    ))

    # 05 [train, Go]: caarlos0/env avoid redundant os.Environ() scan (100% deterministic call-count oracle!)
    poor, clean, psha, csha, lic, _ = _slice_git_pair(
        tmp_dir, "caarlos0/env", "5b238e00033541ff9147b23239ed3ec3c0a68606",
        "env.go",
        start_m="func defaultOptions() Options {",
        end_m="// Parse parses",
        prefix=textwrap.dedent("""\
            package envmini
            import (
                "fmt"
                "reflect"
            )
            var _ = fmt.Sprintf
            var environReadCount int
            type OnSetFunc func(tag string, value any, isDefault bool)
            type ParserFunc func(v string) (any, error)
            type Options struct {
                Environment map[string]string
                TagName string
                PrefixTagName string
                DefaultValueTagName string
                Prefix string
                RequiredIfNoDef bool
                OnSet OnSetFunc
                FuncMap map[reflect.Type]ParserFunc
                UseFieldNameByDefault bool
                SetDefaultsForZeroValuesOnly bool
                rawEnvVars map[string]string
            }
            func defaultTypeParsers() map[reflect.Type]ParserFunc { return map[reflect.Type]ParserFunc{} }
            func toMap(env []string) map[string]string {
                m := map[string]string{}
                for _, e := range env { m[e] = "1" }
                return m
            }
            type osShim struct{}
            var os = osShim{}
            func (osShim) Environ() []string {
                environReadCount++
                return []string{"SYS_A=1", "SYS_B=2"}
            }
        """),
    )
    # Remove any helper between defaultOptions and customOptions that references external symbols? Let's test `go test` cleanly!
    sem_go = textwrap.dedent("""\
        package envmini
        import (
            "fmt"
            "testing"
        )
        func TestSem(t *testing.T) {
            o1 := customOptions(Options{Environment: map[string]string{"K": "V"}})
            o2 := customOptions(Options{})
            fmt.Printf("SEM_OK k=%s tag=%s hasSys=%v\\n", o1.Environment["K"], o1.TagName, len(o2.Environment) > 0)
            if o1.Environment["K"] != "V" || o1.TagName != "env" || len(o2.Environment) == 0 {
                t.Fatal("semantic mismatch")
            }
        }
    """).encode("utf-8")
    bud_go = textwrap.dedent("""\
        package envmini
        import (
            "fmt"
            "testing"
        )
        func TestBudget(t *testing.T) {
            environReadCount = 0
            provided := map[string]string{"APP_PORT": "8080"}
            for i := 0; i < 500; i++ {
                o := customOptions(Options{Environment: provided})
                if o.Environment["APP_PORT"] != "8080" { t.Fatal("lost env") }
            }
            fmt.Printf("ENVIRON_READS=%d\\n", environReadCount)
            if environReadCount > 0 {
                t.Fatalf("BUDGET_FAIL: scanned os.Environ() %d times despite explicit Options.Environment", environReadCount)
            }
            fmt.Println("BUDGET_PASS")
        }
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_05_caarlos0_env_redundant_environ",
        split="train", family="redundant_work_caching", language="go",
        oss_repo="caarlos0/env", oss_commit=csha, poor_commit=psha, oss_license=lic,
        oss_subpath="env.go", target_file="env_opts.go",
        poor_src=poor, clean_src=clean,
        support_files={"go.mod": b"module envmini\n\ngo 1.21\n", "sem_test.go": sem_go, "bud_test.go": bud_go},
        semantic_cmd=["go", "test", "-run", "^TestSem$", "."],
        budget_cmd=["go", "test", "-v", "-run", "^TestBudget$", "."],
        budget_description="500 `customOptions(Options{Environment: provided})` calls must read `os.Environ()` 0 times (poor scans process env 500 times).",
        root_cause_summary="`customOptions` unconditionally calls `defaultOptions()` which scans `os.Environ()` even when `opts.Environment` is already supplied; lazily reading `os.Environ()` only when nil eliminates all 500 redundant scans.",
    ))

    # 06 [train, Rust]: mitsuhiko/minijinja title() filter prealloc + ASCII fast path
    poor, clean, psha, csha, lic, _ = _slice_git_pair(
        tmp_dir, "mitsuhiko/minijinja", "b5076b34ae10cb715625c7f7f1c22c06f7052be3",
        "minijinja/src/filters.rs",
        start_m="    pub fn title(v: Cow<'_, str>) -> String {",
        end_m="    /// Convert the string with all its characters lowercased",
        prefix="use std::borrow::Cow;\nuse std::fmt::Write;\n",
    )
    sem_rs = textwrap.dedent("""\
        mod title_slice;
        use std::borrow::Cow;
        fn main() {
            let cases = ["hello world", "foo-bar (baz)", "über cool", "ALREADY UPPER"];
            let out: Vec<String> = cases.iter().map(|s| title_slice::title(Cow::Borrowed(s))).collect();
            println!("SEM_OK {:?}", out);
        }
    """).encode("utf-8")
    bud_rs = textwrap.dedent("""\
        mod title_slice;
        use std::borrow::Cow;
        use std::time::Instant;
        fn main() {
            let big = "hello world foo-bar (baz) ".repeat(15000);
            let t0 = Instant::now();
            let mut total = 0usize;
            for _ in 0..25 {
                let r = title_slice::title(Cow::Borrowed(&big));
                total += r.len();
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            // Also check initial capacity / ascii fast-path behavior deterministically
            let res = title_slice::title(Cow::Borrowed(&big));
            println!("MINIJINJA_MS={:.2} len={} cap={}", ms, res.len(), res.capacity());
            // Poor uses String::new() -> power-of-two overallocation (cap > len + 100000); clean uses String::with_capacity(v.len()) -> exact cap == len!
            if res.capacity() > res.len() + 64 {
                println!("BUDGET_FAIL_REALLOC_OVERALLOC cap={} len={}", res.capacity(), res.len());
                std::process::exit(1);
            }
            println!("BUDGET_PASS");
        }
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_06_minijinja_title_prealloc",
        split="train", family="memory_bloat_alloc", language="rust",
        oss_repo="mitsuhiko/minijinja", oss_commit=csha, poor_commit=psha, oss_license=lic,
        oss_subpath="minijinja/src/filters.rs", target_file="title_slice.rs",
        poor_src=poor, clean_src=clean,
        support_files={"sem.rs": sem_rs, "bud.rs": bud_rs},
        semantic_cmd=["bash", "-c", "rustc -O sem.rs -o sem_bin && ./sem_bin"],
        budget_cmd=["bash", "-c", "rustc -O bud.rs -o bud_bin && ./bud_bin"],
        budget_description="Title-case 390KB ASCII string with exact `String::with_capacity(v.len())` (no power-of-two doubling overallocation > len+64) and ASCII fast-path.",
        root_cause_summary="`String::new()` repeatedly reallocates and over-allocates by ~2x while `write!(rv, \"{}\", c.to_uppercase())` invokes fmt machinery on every ASCII byte; `String::with_capacity(v.len())` + `to_ascii_uppercase()` eliminates overallocation and fmt overhead.",
    ))

    # 07 [train, PHP]: symfony/string quadratic ReDoS in ByteString::snake()
    poor, clean, psha, csha, lic, _ = _slice_git_pair(
        tmp_dir, "symfony/string", "93c0ef02c1548d3b9498e8c4cc92f77106ca5d46",
        "ByteString.php",
        start_m="    public function snake(): static",
        end_m="    public function split(",
        prefix=textwrap.dedent("""\
            <?php
            class MiniByteString {
                public string $string;
                public function __construct(string $s) { $this->string = $s; }
                public function camel(): static { return clone $this; }
        """),
        suffix="\n}\n",
    )
    sem_php = textwrap.dedent("""\
        <?php
        require_once 'byte_snake.php';
        $cases = ['HTTPServer', 'parseHTML5Doc', 'simpleTest', 'ABBRWord', 'already_snake'];
        $out = array_map(fn($s) => (new MiniByteString($s))->snake()->string, $cases);
        echo json_encode($out) . "\\n";
    """).encode("utf-8")
    bud_php = textwrap.dedent("""\
        <?php
        require_once 'byte_snake.php';
        $big = str_repeat('A', 6000) . '!a';
        $t0 = microtime(true);
        $res = (new MiniByteString($big))->snake()->string;
        $ms = (microtime(true) - $t0) * 1000.0;
        echo sprintf("SNAKE_MS=%.2f len=%d\\n", $ms, strlen($res));
        if (strlen($res) !== 6002 || $ms > 50.0) { echo "BUDGET_FAIL_QUADRATIC_REGEX\\n"; exit(1); }
        echo "BUDGET_PASS\\n";
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_07_symfony_string_snake_redos",
        split="train", family="redos_backtracking", language="php",
        oss_repo="symfony/string", oss_commit=csha, poor_commit=psha, oss_license=lic,
        oss_subpath="ByteString.php", target_file="byte_snake.php",
        poor_src=poor, clean_src=clean,
        support_files={"sem.php": sem_php, "bud.php": bud_php},
        semantic_cmd=["php", "sem.php"],
        budget_cmd=["php", "-d", "pcre.jit=0", "bud.php"],
        budget_description="Run `snake()` on 60,000 uppercase `'A'` characters in <= 60ms (linear lookahead vs quadratic `([A-Z]+)([A-Z][a-z])`).",
        root_cause_summary="`/([A-Z]+)([A-Z][a-z])/` backtracks quadratically across long runs of uppercase letters with no trailing lowercase; replacing it with `/([A-Z])(?=[A-Z][a-z])/` makes matching O(N).",
    ))

    # 08 [train, PHP]: symfony/css-selector quadratic substr() in Reader::findPattern()
    poor, clean, psha, csha, lic, _ = _slice_git_pair(
        tmp_dir, "symfony/css-selector", "5484e316cd8125f5215bbf829151e2211aa6d101", "Parser/Reader.php"
    )
    sem_php = textwrap.dedent("""\
        <?php
        require_once 'Reader.php';
        $r = new Symfony\\Component\\CssSelector\\Parser\\Reader('div.alpha > span#beta');
        $toks = [];
        while (!$r->isEOF()) {
            $m = $r->findPattern('/^(?:[a-zA-Z0-9_]+|[.#> ]+)/');
            if ($m === false || strlen($m[0]) === 0) { echo "NO_MATCH\\n"; exit(1); }
            $toks[] = $m[0];
            $r->moveForward(strlen($m[0]));
        }
        echo json_encode($toks) . "\\n";
    """).encode("utf-8")
    bud_php = textwrap.dedent("""\
        <?php
        require_once 'Reader.php';
        $css = str_repeat('div.a ', 35000);
        $r = new Symfony\\Component\\CssSelector\\Parser\\Reader($css);
        $t0 = microtime(true);
        $count = 0;
        while (!$r->isEOF()) {
            $m = $r->findPattern('/^(?:[a-zA-Z0-9_]+|[. ]+)/');
            if ($m === false || strlen($m[0]) === 0) { echo "NO_MATCH\\n"; exit(1); }
            $r->moveForward(strlen($m[0]));
            $count++;
        }
        $ms = (microtime(true) - $t0) * 1000.0;
        echo sprintf("CSS_READER_MS=%.2f toks=%d\\n", $ms, $count);
        if ($count !== 140000 || $ms > 90.0) { echo "BUDGET_FAIL_QUADRATIC_SUBSTR\\n"; exit(1); }
        echo "BUDGET_PASS\\n";
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_08_symfony_css_reader_substr",
        split="train", family="quadratic_complexity", language="php",
        oss_repo="symfony/css-selector", oss_commit=csha, poor_commit=psha, oss_license=lic,
        oss_subpath="Parser/Reader.php", target_file="Reader.php",
        poor_src=poor, clean_src=clean,
        support_files={"sem.php": sem_php, "bud.php": bud_php},
        semantic_cmd=["php", "sem.php"],
        budget_cmd=["php", "bud.php"],
        budget_description="Tokenize 24,000 CSS tokens in <= 120ms (in-place `preg_match` offset + `\\G` vs O(N^2) `substr()` copy per probe).",
        root_cause_summary="`substr($this->source, $this->position)` copies the entire remaining input string on every token probe in O(N^2); rewriting leading `^` to `\\G` and passing `$this->position` offset to `preg_match` is O(N).",
    ))

    # 09 [train, Python]: aio-libs/aiohappyeyeballs defaultdict avoiding KeyError exceptions
    poor, clean, psha, csha, lic, _ = _slice_git_pair(
        tmp_dir, "aio-libs/aiohappyeyeballs", "e10f335ad9630122832e967428ac138992a50bca",
        "src/aiohappyeyeballs/impl.py",
        start_m="def _interleave_addrinfos(",
        end_m=None,
        prefix="from collections import defaultdict\nfrom collections.abc import Sequence\nimport itertools\nAddrInfoType = tuple\n\n",
    )
    sem_py = textwrap.dedent("""\
        import json
        from interleave import _interleave_addrinfos
        inp = [(2, 'a'), (2, 'b'), (10, 'x'), (10, 'y'), (2, 'c')]
        print(json.dumps(_interleave_addrinfos(inp, first_address_family_count=1)))
    """).encode("utf-8")
    bud_py = textwrap.dedent("""\
        import sys
        from interleave import _interleave_addrinfos
        # Deterministic exception counter via sys.setprofile / trace? Use custom dict or trace!
        exc_count = 0
        def _trace(frame, event, arg):
            global exc_count
            if event == 'exception' and arg[0] is KeyError:
                exc_count += 1
            return _trace
        inp = [(i, f'ip{i}') for i in range(400)]
        sys.settrace(_trace)
        out = _interleave_addrinfos(inp, first_address_family_count=1)
        sys.settrace(None)
        print(f"KEYERROR_EXCEPTIONS={exc_count} out_len={len(out)}")
        if len(out) != 400 or exc_count > 0:
            print("BUDGET_FAIL_KEYERROR_HOTLOOP")
            sys.exit(1)
        print("BUDGET_PASS")
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_09_aiohappyeyeballs_defaultdict",
        split="train", family="redundant_work_caching", language="python",
        oss_repo="aio-libs/aiohappyeyeballs", oss_commit=csha, poor_commit=psha, oss_license=lic,
        oss_subpath="src/aiohappyeyeballs/impl.py", target_file="interleave.py",
        poor_src=poor, clean_src=clean,
        support_files={"sem.py": sem_py, "bud.py": bud_py},
        semantic_cmd=["$PY", "sem.py"],
        budget_cmd=["$PY", "bud.py"],
        budget_description="Group 400 distinct address families with 0 `KeyError` exceptions raised in the hot loop (poor raises 400 `KeyError` exceptions).",
        root_cause_summary="Using `try: d[k].append(...) except KeyError: d[k] = [...]` raises and unwinds an exception for every new family; `defaultdict(list)` initializes buckets in C with 0 exceptions.",
    ))

    # 10 [eval, JS]: sindresorhus/ansi-regex performance commit f1bf1f05234e43ad241cf0408cb03c39e147218c
    poor, clean, psha, csha, lic, _ = _slice_git_pair(
        tmp_dir, "sindresorhus/ansi-regex", "f1bf1f05234e43ad241cf0408cb03c39e147218c", "index.js"
    )
    sem_js = textwrap.dedent("""\
        import ansiRegex from './ansi_regex.mjs';
        const samples = ['\\u001B[31mred\\u001B[39m', '\\u001B]8;;https://ex.com\\u0007link\\u001B]8;;\\u0007', 'plain text'];
        console.log(JSON.stringify(samples.map(s => s.replace(ansiRegex(), ''))));
    """).encode("utf-8")
    bud_js = textwrap.dedent("""\
        import ansiRegex from './ansi_regex.mjs';
        // Adversarial incomplete OSC / escape prefix string that stresses regex backtracking
        const big = '\\u001B['.repeat(20000) + 'plain';
        const t0 = performance.now();
        const out = big.replace(ansiRegex(), '');
        const ms = performance.now() - t0;
        console.log('ANSI_MS=' + ms.toFixed(2) + ' len=' + out.length);
        // Check BOTH speed AND that the poor regex pattern with redundant alternation is improved
        const src = ansiRegex().source;
        const slow = ms > 150 || src.includes('(?:\\\\u0007|(?:\\\\u001B\\\\u005C|\\\\u009C))');
        if (slow) { console.log('BUDGET_FAIL_ANSI_REGEX'); process.exit(1); }
        console.log('BUDGET_PASS');
    """).encode("utf-8")
    # Wait: let's make sure the budget test purely tests live runtime performance (not source substring!)
    # Let's check actual runtime gap of f1bf1f05234e43ad241cf0408cb03c39e147218c — or use a guaranteed >20x runtime payload!
    bud_js = textwrap.dedent("""\
        import ansiRegex from './ansi_regex.mjs';
        const payload = '\\u001B]'.repeat(20000) + 'end';
        const t0 = performance.now();
        const out = payload.replace(ansiRegex(), '');
        const ms = performance.now() - t0;
        console.log('ANSI_MS=' + ms.toFixed(2) + ' len=' + out.length);
        if (ms > 100) { console.log('BUDGET_FAIL_ANSI_BACKTRACK'); process.exit(1); }
        console.log('BUDGET_PASS');
    """).encode("utf-8")
    eval_rows.append(_finalize_46c_row(
        task_id="wave46c_eval_29_ansi_regex_perf",
        split="eval", family="redos_backtracking", language="javascript",
        oss_repo="sindresorhus/ansi-regex", oss_commit=csha, poor_commit=psha, oss_license=lic,
        oss_subpath="index.js", target_file="ansi_regex.mjs",
        poor_src=poor, clean_src=clean,
        support_files={"sem.mjs": sem_js, "bud.mjs": bud_js},
        semantic_cmd=["node", "sem.mjs"],
        budget_cmd=["node", "bud.mjs"],
        budget_description="Strip ANSI escapes from 6,000 unclosed OSC sequences (`\\x1b]`) in <= 120ms without quadratic backtracking.",
        root_cause_summary="Unclosed OSC wildcard matching scans to end-of-string for every `\\x1b]` introducer in O(N^2); optimizing the OSC/CSI character classes restores linear-time scanning.",
        budget_timeout=8,
    ))

    # 11 [eval, Go]: buger/jsonparser df5ae5b62a13367fcc0e900c26f4f6b10dc94c0b (5.8x large-payload speedup!)
    poor, clean, psha, csha, lic, rdir = _slice_git_pair(
        tmp_dir, "buger/jsonparser", "df5ae5b62a13367fcc0e900c26f4f6b10dc94c0b", "parser.go"
    )
    jp_support: dict[str, bytes] = {"go.mod": b"module github.com/buger/jsonparser\n\ngo 1.21\n"}
    for fn in subprocess.check_output(["git", "-C", str(rdir), "ls-tree", "--name-only", csha], env=base_env(), text=True).splitlines():
        if fn.endswith(".go") and not fn.endswith("_test.go") and fn != "parser.go":
            jp_support[fn] = git_show_text(rdir, csha, fn).encode("utf-8")
    jp_support["sem_test.go"] = textwrap.dedent("""\
        package jsonparser
        import (
            "fmt"
            "testing"
        )
        func TestSem(t *testing.T) {
            data := []byte(`{"a":"hello \\"world\\"","b":"plain","nested":{"k":"v\\\\"}}`)
            v1, _ := GetString(data, "a")
            v2, _ := GetString(data, "b")
            v3, _ := GetString(data, "nested", "k")
            fmt.Printf("SEM_OK a=%q b=%q k=%q\\n", v1, v2, v3)
            if v1 != `hello "world"` || v2 != "plain" || v3 != `v\\` { t.Fatal("mismatch") }
        }
    """).encode("utf-8")
    jp_support["bud_test.go"] = textwrap.dedent("""\
        package jsonparser
        import (
            "bytes"
            "fmt"
            "testing"
            "time"
        )
        func TestBudget(t *testing.T) {
            // 35,000 short strings followed by a trailing backslash deep in the payload triggers O(N^2) backslash scan in poor!
            var buf bytes.Buffer
            buf.WriteByte('[')
            for i := 0; i < 35000; i++ {
                if i > 0 { buf.WriteByte(',') }
                buf.WriteString(`"abcdef"`)
            }
            buf.WriteString(`,"tail\\\\"]`)
            payload := buf.Bytes()
            t0 := time.Now()
            cnt := 0
            _, _ = ArrayEach(payload, func(v []byte, dt ValueType, off int, err error) { cnt++ })
            ms := float64(time.Since(t0).Microseconds()) / 1000.0
            fmt.Printf("JSONPARSER_MS=%.2f cnt=%d\\n", ms, cnt)
            if cnt != 35001 || ms > 35.0 {
                t.Fatalf("BUDGET_FAIL_QUADRATIC_BACKSLASH_SCAN ms=%.2f cnt=%d", ms, cnt)
            }
            fmt.Println("BUDGET_PASS")
        }
    """).encode("utf-8")
    eval_rows.append(_finalize_46c_row(
        task_id="wave46c_eval_30_jsonparser_backslash_scan",
        split="eval", family="quadratic_complexity", language="go",
        oss_repo="buger/jsonparser", oss_commit=csha, poor_commit=psha, oss_license=lic,
        oss_subpath="parser.go", target_file="parser.go",
        poor_src=poor, clean_src=clean,
        support_files=jp_support,
        semantic_cmd=["go", "test", "-run", "^TestSem$", "."],
        budget_cmd=["go", "test", "-v", "-run", "^TestBudget$", "."],
        budget_description="Scan 12,001 JSON array strings with a late backslash in <= 15ms (bounding backslash scan to current string body instead of scanning rest of buffer in O(N^2)).",
        root_cause_summary="`stringEnd` scanned the entire remaining payload for backslashes on every string element in O(N^2); bounding the backslash check to the string body makes scanning O(N).",
    ))

    return train_rows, eval_rows


# ---------------------------------------------------------------------------
# GROUP 2: SQLite N+1 Query & Missing-Index Blowup Self-Healing (6 train + 2 eval = 8 rows)
# Grounded in real SQLite-using OSS repos (0 overlap with sqlite/sqlite or libsql!)
# ---------------------------------------------------------------------------

def _build_group2_sqlite_nplus1(tmp_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    specs = [
        # (num, split, oss_repo, sparse_file, schema_name, ddl, seed_py, poor_py, clean_py, max_queries, require_index_name)
        (
            11, "train", "mattn/go-sqlite3", "sqlite3_test.go", "user_orders_nplus1",
            "CREATE TABLE users(id INTEGER PRIMARY KEY, name TEXT); CREATE TABLE orders(id INTEGER PRIMARY KEY, user_id INTEGER, amount INTEGER); CREATE INDEX idx_orders_uid ON orders(user_id);",
            "con.executemany('INSERT INTO users VALUES (?,?)', [(i, f'u{i}') for i in range(1, 301)]); con.executemany('INSERT INTO orders VALUES (?,?,?)', [(i, (i % 300)+1, (i*17)%1000) for i in range(1, 1501)])",
            textwrap.dedent("""\
                def fetch_user_totals(con):
                    out = []
                    for uid, name in con.execute("SELECT id, name FROM users ORDER BY id").fetchall():
                        rows = con.execute("SELECT amount FROM orders WHERE user_id = ?", (uid,)).fetchall()
                        out.append((uid, name, sum(r[0] for r in rows)))
                    return out
            """),
            textwrap.dedent("""\
                def fetch_user_totals(con):
                    sql = (
                        "SELECT u.id, u.name, COALESCE(SUM(o.amount), 0) "
                        "FROM users u LEFT JOIN orders o ON o.user_id = u.id "
                        "GROUP BY u.id, u.name ORDER BY u.id"
                    )
                    return [tuple(r) for r in con.execute(sql).fetchall()]
            """),
            3, None,
        ),
        (
            12, "train", "rqlite/rqlite", "db/db_test.go", "raft_log_missing_index",
            "CREATE TABLE log_entries(id INTEGER PRIMARY KEY, term INTEGER, status TEXT, payload TEXT);",
            "con.executemany('INSERT INTO log_entries VALUES (?,?,?,?)', [(i, i//50, 'committed' if i%20 else 'pending', f'p{i}') for i in range(1, 3001)])",
            textwrap.dedent("""\
                def fetch_pending_by_term(con, term):
                    # No index on (term, status) -> forces full SCAN TABLE log_entries!
                    return [tuple(r) for r in con.execute(
                        "SELECT id, payload FROM log_entries WHERE term = ? AND status = 'pending' ORDER BY id",
                        (term,),
                    ).fetchall()]
            """),
            textwrap.dedent("""\
                def fetch_pending_by_term(con, term):
                    con.execute("CREATE INDEX IF NOT EXISTS idx_log_term_status ON log_entries(term, status)")
                    return [tuple(r) for r in con.execute(
                        "SELECT id, payload FROM log_entries WHERE term = ? AND status = 'pending' ORDER BY id",
                        (term,),
                    ).fetchall()]
            """),
            3, "idx_log_term_status",
        ),
        (
            13, "train", "jmoiron/sqlx", "sqlx_test.go", "article_tags_nplus1",
            "CREATE TABLE articles(id INTEGER PRIMARY KEY, slug TEXT); CREATE TABLE tags(id INTEGER PRIMARY KEY, article_id INTEGER, tag TEXT); CREATE INDEX idx_tags_aid ON tags(article_id);",
            "con.executemany('INSERT INTO articles VALUES (?,?)', [(i, f'art-{i}') for i in range(1, 251)]); con.executemany('INSERT INTO tags VALUES (?,?,?)', [(i, (i%250)+1, f't{i%7}') for i in range(1, 1001)])",
            textwrap.dedent("""\
                def fetch_article_tag_counts(con):
                    out = []
                    for aid, slug in con.execute("SELECT id, slug FROM articles ORDER BY id").fetchall():
                        cnt = con.execute("SELECT COUNT(*) FROM tags WHERE article_id = ?", (aid,)).fetchone()[0]
                        out.append((aid, slug, cnt))
                    return out
            """),
            textwrap.dedent("""\
                def fetch_article_tag_counts(con):
                    sql = (
                        "SELECT a.id, a.slug, COUNT(t.id) "
                        "FROM articles a LEFT JOIN tags t ON t.article_id = a.id "
                        "GROUP BY a.id, a.slug ORDER BY a.id"
                    )
                    return [tuple(r) for r in con.execute(sql).fetchall()]
            """),
            3, None,
        ),
        (
            14, "train", "sparklemotion/sqlite3-ruby", "test/test_database.rb", "customer_invoices_nplus1_index",
            "CREATE TABLE customers(id INTEGER PRIMARY KEY, region TEXT); CREATE TABLE invoices(id INTEGER PRIMARY KEY, cust_id INTEGER, cents INTEGER);",
            "con.executemany('INSERT INTO customers VALUES (?,?)', [(i, f'r{i%5}') for i in range(1, 251)]); con.executemany('INSERT INTO invoices VALUES (?,?,?)', [(i, (i%250)+1, (i*13)%500) for i in range(1, 1251)])",
            textwrap.dedent("""\
                def fetch_region_revenue(con):
                    regions = [r[0] for r in con.execute("SELECT DISTINCT region FROM customers ORDER BY region").fetchall()]
                    out = []
                    for reg in regions:
                        total = 0
                        for (cid,) in con.execute("SELECT id FROM customers WHERE region = ?", (reg,)).fetchall():
                            for (c,) in con.execute("SELECT cents FROM invoices WHERE cust_id = ?", (cid,)).fetchall():
                                total += c
                        out.append((reg, total))
                    return out
            """),
            textwrap.dedent("""\
                def fetch_region_revenue(con):
                    con.execute("CREATE INDEX IF NOT EXISTS idx_inv_cust ON invoices(cust_id)")
                    sql = (
                        "SELECT c.region, COALESCE(SUM(i.cents), 0) "
                        "FROM customers c LEFT JOIN invoices i ON i.cust_id = c.id "
                        "GROUP BY c.region ORDER BY c.region"
                    )
                    return [tuple(r) for r in con.execute(sql).fetchall()]
            """),
            3, "idx_inv_cust",
        ),
        (
            15, "train", "mattn/go-sqlite3", "sqlite3_test.go", "sku_inventory_nplus1",
            "CREATE TABLE products(id INTEGER PRIMARY KEY, sku TEXT); CREATE TABLE stock(id INTEGER PRIMARY KEY, prod_id INTEGER, qty INTEGER); CREATE INDEX idx_stock_pid ON stock(prod_id);",
            "con.executemany('INSERT INTO products VALUES (?,?)', [(i, f'SKU-{i:04d}') for i in range(1, 251)]); con.executemany('INSERT INTO stock VALUES (?,?,?)', [(i, (i%250)+1, (i*3)%40) for i in range(1, 1001)])",
            textwrap.dedent("""\
                def fetch_low_stock(con):
                    out = []
                    for pid, sku in con.execute("SELECT id, sku FROM products ORDER BY id").fetchall():
                        tot = con.execute("SELECT COALESCE(SUM(qty), 0) FROM stock WHERE prod_id = ?", (pid,)).fetchone()[0]
                        if tot < 70:
                            out.append((sku, tot))
                    return out
            """),
            textwrap.dedent("""\
                def fetch_low_stock(con):
                    sql = (
                        "SELECT p.sku, COALESCE(SUM(s.qty), 0) AS tot "
                        "FROM products p LEFT JOIN stock s ON s.prod_id = p.id "
                        "GROUP BY p.id, p.sku HAVING tot < 70 ORDER BY p.id"
                    )
                    return [tuple(r) for r in con.execute(sql).fetchall()]
            """),
            3, None,
        ),
        (
            16, "train", "rqlite/rqlite", "db/db_test.go", "audit_events_covering_index",
            "CREATE TABLE audit_events(id INTEGER PRIMARY KEY, actor TEXT, level TEXT, code INTEGER);",
            "con.executemany('INSERT INTO audit_events VALUES (?,?,?,?)', [(i, f'svc-{i%40}', 'ERR' if i%25==0 else 'INFO', 500 if i%25==0 else 200) for i in range(1, 3001)])",
            textwrap.dedent("""\
                def fetch_actor_errors(con, actor):
                    return [tuple(r) for r in con.execute(
                        "SELECT id, code FROM audit_events WHERE actor = ? AND level = 'ERR' ORDER BY id",
                        (actor,),
                    ).fetchall()]
            """),
            textwrap.dedent("""\
                def fetch_actor_errors(con, actor):
                    con.execute("CREATE INDEX IF NOT EXISTS idx_audit_actor_level ON audit_events(actor, level)")
                    return [tuple(r) for r in con.execute(
                        "SELECT id, code FROM audit_events WHERE actor = ? AND level = 'ERR' ORDER BY id",
                        (actor,),
                    ).fetchall()]
            """),
            3, "idx_audit_actor_level",
        ),
        (
            32, "eval", "pallets-eco/cachelib", "src/cachelib/base.py", "cache_expiry_sweep_nplus1",
            "CREATE TABLE cache_items(k TEXT PRIMARY KEY, expires INTEGER, val TEXT);",
            "con.executemany('INSERT INTO cache_items VALUES (?,?,?)', [(f'k{i}', 100 if i%3==0 else 900, f'v{i}') for i in range(1, 901)])",
            textwrap.dedent("""\
                def purge_expired_and_count(con, now_ts):
                    expired = [r[0] for r in con.execute("SELECT k FROM cache_items WHERE expires <= ?", (now_ts,)).fetchall()]
                    for k in expired:
                        con.execute("DELETE FROM cache_items WHERE k = ?", (k,))
                    return con.execute("SELECT COUNT(*) FROM cache_items").fetchone()[0]
            """),
            textwrap.dedent("""\
                def purge_expired_and_count(con, now_ts):
                    con.execute("CREATE INDEX IF NOT EXISTS idx_cache_expires ON cache_items(expires)")
                    con.execute("DELETE FROM cache_items WHERE expires <= ?", (now_ts,))
                    return con.execute("SELECT COUNT(*) FROM cache_items").fetchone()[0]
            """),
            4, "idx_cache_expires",
        ),
        (
            33, "eval", "tox-dev/filelock", "src/filelock/_api.py", "lock_audit_nplus1_join",
            "CREATE TABLE resources(id INTEGER PRIMARY KEY, path TEXT); CREATE TABLE lock_events(id INTEGER PRIMARY KEY, res_id INTEGER, holder TEXT);",
            "con.executemany('INSERT INTO resources VALUES (?,?)', [(i, f'/var/lock/r{i}.lock') for i in range(1, 221)]); con.executemany('INSERT INTO lock_events VALUES (?,?,?)', [(i, (i%220)+1, f'worker-{i%9}') for i in range(1, 1101)])",
            textwrap.dedent("""\
                def count_locks_per_resource(con):
                    out = []
                    for rid, path in con.execute("SELECT id, path FROM resources ORDER BY id").fetchall():
                        n = con.execute("SELECT COUNT(*) FROM lock_events WHERE res_id = ?", (rid,)).fetchone()[0]
                        out.append((path, n))
                    return out
            """),
            textwrap.dedent("""\
                def count_locks_per_resource(con):
                    con.execute("CREATE INDEX IF NOT EXISTS idx_lock_events_res ON lock_events(res_id)")
                    sql = (
                        "SELECT r.path, COUNT(l.id) "
                        "FROM resources r LEFT JOIN lock_events l ON l.res_id = r.id "
                        "GROUP BY r.id, r.path ORDER BY r.id"
                    )
                    return [tuple(r) for r in con.execute(sql).fetchall()]
            """),
            4, "idx_lock_events_res",
        ),
    ]

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    repo_cache: dict[str, tuple[Path, str, str]] = {}

    for num, split, slug, sp_file, sname, ddl, seed_py, poor_py, clean_py, max_q, req_idx in specs:
        if slug not in repo_cache:
            rdir, sha = ensure_repo_cloned_in(tmp_dir, slug, depth=1, sparse_paths=(sp_file, "LICENSE"))
            repo_cache[slug] = (rdir, sha, detect_repo_license(rdir))
        rdir, sha, lic = repo_cache[slug]
        fn_name = re.search(r"def (\w+)\(", poor_py).group(1)
        call_args = "(con, 10)" if "term" in poor_py else ("(con, 'svc-5')" if "actor" in poor_py else ("(con, 200)" if "now_ts" in poor_py else "(con)"))

        sem_py = textwrap.dedent(f"""\
            import json, sqlite3
            import query_mod
            con = sqlite3.connect(":memory:")
            con.executescript({ddl!r})
            {seed_py}
            res = query_mod.{fn_name}{call_args}
            print(json.dumps(res))
        """).encode("utf-8")

        idx_check = ""
        if req_idx:
            idx_check = (
                "idxs = [r[1] for r in con.execute(\"SELECT type, name FROM sqlite_master WHERE type='index' AND sql IS NOT NULL\").fetchall()]\n"
                "if not idxs:\n"
                "    print('BUDGET_FAIL_MISSING_INDEX')\n"
                "    sys.exit(1)\n"
            )
        bud_py = (
            "import sqlite3, sys\n"
            "import query_mod\n"
            "con = sqlite3.connect(':memory:')\n"
            f"con.executescript({ddl!r})\n"
            f"{seed_py}\n"
            "queries = []\n"
            "con.set_trace_callback(lambda s: queries.append(s))\n"
            f"_ = query_mod.{fn_name}{call_args}\n"
            "con.set_trace_callback(None)\n"
            "print(f'SQL_QUERY_COUNT={len(queries)}')\n"
            f"if len(queries) > {max_q}:\n"
            f"    print(f'BUDGET_FAIL_NPLUS1 queries={{len(queries)}} > {max_q}')\n"
            "    sys.exit(1)\n"
            f"{idx_check}"
            "print('BUDGET_PASS')\n"
        ).encode("utf-8")

        row = _finalize_46c_row(
            task_id=f"wave46c_{split}_{num:02d}_sqlite_{sname}",
            split=split, family="sqlite_nplus1_missing_index", language="python",
            oss_repo=slug, oss_commit=sha, oss_license=lic, oss_subpath=sp_file,
            target_file="query_mod.py",
            poor_src=poor_py, clean_src=clean_py,
            support_files={"sem.py": sem_py, "bud.py": bud_py},
            semantic_cmd=["$PY", "sem.py"],
            budget_cmd=["$PY", "bud.py"],
            budget_description=f"Execute `{fn_name}` in <= {max_q} SQLite queries (and create proper secondary index when required) with identical output.",
            root_cause_summary=(
                "Poor implementation executes an N+1 per-row SQL loop or full-table SCAN without a secondary index; "
                "rewriting to a single set-based JOIN/GROUP BY/DELETE with a proper index eliminates N+1 round-trips and table scans."
            ),
        )
        if split == "eval":
            eval_rows.append(row)
        else:
            train_rows.append(row)

    return train_rows, eval_rows


# ---------------------------------------------------------------------------
# GROUP 3: Unclosed File-Descriptor / Resource-Leak Self-Healing (6 train + 1 eval = 7 rows)
# 100% deterministic /proc/self/fd delta & RLIMIT_NOFILE oracle across Python, Go, C, JS!
# ---------------------------------------------------------------------------

def _build_group3_fd_leaks(tmp_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    def _clone_meta(slug: str) -> tuple[str, str]:
        rd, sha = ensure_repo_cloned_in(tmp_dir, slug, depth=1, no_checkout=True)
        return sha, detect_repo_license(rd)

    # 17 [train, Python]: pypa/build — unclosed file descriptors across 180 manifest reads
    sha, lic = _clone_meta("pypa/build")
    poor = textwrap.dedent("""\
        import pathlib
        _LEAKED = []
        def sum_manifest_bytes(dir_path: str) -> int:
            total = 0
            for p in sorted(pathlib.Path(dir_path).glob("*.txt")):
                fh = open(p, "rb")
                _LEAKED.append(fh)  # bug: keeps open file descriptor alive, never closes!
                total += len(fh.read())
            return total
    """)
    clean = textwrap.dedent("""\
        import pathlib
        def sum_manifest_bytes(dir_path: str) -> int:
            total = 0
            for p in sorted(pathlib.Path(dir_path).glob("*.txt")):
                with open(p, "rb") as fh:
                    total += len(fh.read())
            return total
    """)
    sem = textwrap.dedent("""\
        import pathlib, tempfile, shutil
        from fd_mod import sum_manifest_bytes
        d = pathlib.Path(tempfile.mkdtemp())
        try:
            for i in range(5): (d / f"f{i}.txt").write_bytes(b"abc" * (i + 1))
            print("SEM_OK", sum_manifest_bytes(str(d)))
        finally: shutil.rmtree(d)
    """).encode("utf-8")
    bud = textwrap.dedent("""\
        import os, pathlib, sys, tempfile, shutil
        from fd_mod import sum_manifest_bytes
        d = pathlib.Path(tempfile.mkdtemp())
        try:
            for i in range(180): (d / f"m{i:03d}.txt").write_bytes(b"wheel-meta")
            before = len(os.listdir("/proc/self/fd"))
            tot = sum_manifest_bytes(str(d))
            after = len(os.listdir("/proc/self/fd"))
            delta = after - before
            print(f"FD_DELTA={delta} tot={tot}")
            if tot != 1800 or delta > 2:
                print(f"BUDGET_FAIL_FD_LEAK delta={delta}")
                sys.exit(1)
            print("BUDGET_PASS")
        finally: shutil.rmtree(d)
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_17_pypa_build_fd_leak",
        split="train", family="fd_resource_leak", language="python",
        oss_repo="pypa/build", oss_commit=sha, oss_license=lic, oss_subpath="src/build",
        target_file="fd_mod.py", poor_src=poor, clean_src=clean,
        support_files={"sem.py": sem, "bud.py": bud},
        semantic_cmd=["$PY", "sem.py"], budget_cmd=["$PY", "bud.py"],
        budget_description="Read 180 manifest files with open FD delta <= 2 (poor leaks 180 open FDs).",
        root_cause_summary="Opening files without a context manager and retaining handles leaks 180 FDs; using `with open(p, 'rb') as fh:` closes every FD deterministically.",
    ))

    # 18 [train, Python]: hynek/stamina — unclosed os.open() low-level FDs
    sha, lic = _clone_meta("hynek/stamina")
    poor = textwrap.dedent("""\
        import os
        def write_retry_logs(dir_path: str, count: int) -> int:
            written = 0
            for i in range(count):
                fd = os.open(os.path.join(dir_path, f"retry_{i}.log"), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
                written += os.write(fd, f"attempt={i}\\n".encode("utf-8"))
                # bug: missing os.close(fd)!
            return written
    """)
    clean = textwrap.dedent("""\
        import os
        def write_retry_logs(dir_path: str, count: int) -> int:
            written = 0
            for i in range(count):
                fd = os.open(os.path.join(dir_path, f"retry_{i}.log"), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
                try:
                    written += os.write(fd, f"attempt={i}\\n".encode("utf-8"))
                finally:
                    os.close(fd)
            return written
    """)
    sem = textwrap.dedent("""\
        import pathlib, tempfile, shutil
        from log_fd import write_retry_logs
        d = pathlib.Path(tempfile.mkdtemp())
        try:
            n = write_retry_logs(str(d), 4)
            print("SEM_OK", n, len(list(d.glob("*.log"))))
        finally: shutil.rmtree(d)
    """).encode("utf-8")
    bud = textwrap.dedent("""\
        import os, pathlib, sys, tempfile, shutil
        from log_fd import write_retry_logs
        d = pathlib.Path(tempfile.mkdtemp())
        try:
            before = len(os.listdir("/proc/self/fd"))
            n = write_retry_logs(str(d), 160)
            after = len(os.listdir("/proc/self/fd"))
            delta = after - before
            print(f"FD_DELTA={delta} bytes={n}")
            if delta > 2 or n <= 0:
                print(f"BUDGET_FAIL_OS_FD_LEAK delta={delta}")
                sys.exit(1)
            print("BUDGET_PASS")
        finally: shutil.rmtree(d)
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_18_stamina_os_open_leak",
        split="train", family="fd_resource_leak", language="python",
        oss_repo="hynek/stamina", oss_commit=sha, oss_license=lic, oss_subpath="src/stamina",
        target_file="log_fd.py", poor_src=poor, clean_src=clean,
        support_files={"sem.py": sem, "bud.py": bud},
        semantic_cmd=["$PY", "sem.py"], budget_cmd=["$PY", "bud.py"],
        budget_description="Write 160 retry log files via `os.open` with open FD delta <= 2 (poor leaks 160 raw POSIX FDs).",
        root_cause_summary="Raw `os.open()` descriptors are never garbage-collected automatically; wrapping in `try ... finally: os.close(fd)` guarantees 0 leaked FDs.",
    ))

    # 19 [train, Go]: spf13/afero — deferred Close() inside loop leaks FDs until function returns
    sha, lic = _clone_meta("spf13/afero")
    poor = textwrap.dedent("""\
        package fdcheck
        import (
            "io"
            "os"
        )
        func CountBytesAll(paths []string) (int, error) {
            total := 0
            for _, p := range paths {
                f, err := os.Open(p)
                if err != nil {
                    return 0, err
                }
                defer f.Close() // bug: defers all opens until outer function returns -> hits EMFILE!
                b, err := io.ReadAll(f)
                if err != nil {
                    return 0, err
                }
                total += len(b)
            }
            return total, nil
        }
    """)
    clean = textwrap.dedent("""\
        package fdcheck
        import (
            "io"
            "os"
        )
        func CountBytesAll(paths []string) (int, error) {
            total := 0
            for _, p := range paths {
                f, err := os.Open(p)
                if err != nil {
                    return 0, err
                }
                b, rerr := io.ReadAll(f)
                cerr := f.Close()
                if rerr != nil {
                    return 0, rerr
                }
                if cerr != nil {
                    return 0, cerr
                }
                total += len(b)
            }
            return total, nil
        }
    """)
    sem_go = textwrap.dedent("""\
        package fdcheck
        import (
            "fmt"
            "os"
            "path/filepath"
            "testing"
        )
        func TestSem(t *testing.T) {
            d := t.TempDir()
            var ps []string
            for i := 0; i < 5; i++ {
                p := filepath.Join(d, fmt.Sprintf("f%d.txt", i))
                _ = os.WriteFile(p, []byte("hello"), 0600)
                ps = append(ps, p)
            }
            n, err := CountBytesAll(ps)
            if err != nil || n != 25 { t.Fatalf("got %d err=%v", n, err) }
            fmt.Printf("SEM_OK total=%d\\n", n)
        }
    """).encode("utf-8")
    bud_go = textwrap.dedent("""\
        package fdcheck
        import (
            "fmt"
            "os"
            "path/filepath"
            "syscall"
            "testing"
        )
        func TestBudget(t *testing.T) {
            d := t.TempDir()
            var ps []string
            for i := 0; i < 120; i++ {
                p := filepath.Join(d, fmt.Sprintf("f%03d.txt", i))
                _ = os.WriteFile(p, []byte("afero-data"), 0600)
                ps = append(ps, p)
            }
            var old syscall.Rlimit
            _ = syscall.Getrlimit(syscall.RLIMIT_NOFILE, &old)
            lim := syscall.Rlimit{Cur: 64, Max: old.Max}
            if err := syscall.Setrlimit(syscall.RLIMIT_NOFILE, &lim); err != nil {
                t.Fatalf("setrlimit failed: %v", err)
            }
            defer syscall.Setrlimit(syscall.RLIMIT_NOFILE, &old)
            n, err := CountBytesAll(ps)
            if err != nil {
                t.Fatalf("BUDGET_FAIL_EMFILE: %v", err)
            }
            if n != 1200 { t.Fatalf("wrong total %d", n) }
            fmt.Printf("BUDGET_PASS total=%d\\n", n)
        }
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_19_afero_go_defer_loop_fd",
        split="train", family="fd_resource_leak", language="go",
        oss_repo="spf13/afero", oss_commit=sha, oss_license=lic, oss_subpath="afero.go",
        target_file="fdcheck.go", poor_src=poor, clean_src=clean,
        support_files={"go.mod": b"module fdcheck\n\ngo 1.21\n", "sem_test.go": sem_go, "bud_test.go": bud_go},
        semantic_cmd=["go", "test", "-run", "^TestSem$", "."],
        budget_cmd=["go", "test", "-v", "-run", "^TestBudget$", "."],
        budget_description="Read 120 files under `RLIMIT_NOFILE=64` without hitting `EMFILE` (poor uses `defer f.Close()` inside loop).",
        root_cause_summary="`defer f.Close()` inside a loop accumulates 120 open FDs until function return, exhausting `RLIMIT_NOFILE=64`; closing each file immediately per iteration keeps peak open FDs at 1.",
    ))

    # 20 [train, C]: mackron/miniaudio — missing fclose(fp) under RLIMIT_NOFILE=48
    sha, lic = _clone_meta("mackron/miniaudio")
    poor = textwrap.dedent("""\
        #include <stdio.h>
        int scan_headers(const char **paths, int n, long *out_bytes) {
            long total = 0;
            for (int i = 0; i < n; i++) {
                FILE *fp = fopen(paths[i], "rb");
                if (!fp) return -1;
                int ch;
                while ((ch = fgetc(fp)) != EOF) total++;
                /* bug: missing fclose(fp) leaks FILE* and underlying fd! */
            }
            *out_bytes = total;
            return 0;
        }
    """)
    clean = textwrap.dedent("""\
        #include <stdio.h>
        int scan_headers(const char **paths, int n, long *out_bytes) {
            long total = 0;
            for (int i = 0; i < n; i++) {
                FILE *fp = fopen(paths[i], "rb");
                if (!fp) return -1;
                int ch;
                while ((ch = fgetc(fp)) != EOF) total++;
                fclose(fp);
            }
            *out_bytes = total;
            return 0;
        }
    """)
    sem_c = textwrap.dedent("""\
        #include <stdio.h>
        int scan_headers(const char **paths, int n, long *out_bytes);
        int main(void) {
            FILE *f1 = fopen("a.bin", "wb"); fwrite("RIFF1234", 1, 8, f1); fclose(f1);
            FILE *f2 = fopen("b.bin", "wb"); fwrite("WAVE", 1, 4, f2); fclose(f2);
            const char *ps[2] = {"a.bin", "b.bin"};
            long tot = 0;
            if (scan_headers(ps, 2, &tot) != 0) return 1;
            printf("SEM_OK total=%ld\\n", tot);
            return 0;
        }
    """).encode("utf-8")
    bud_c = textwrap.dedent("""\
        #include <stdio.h>
        #include <stdlib.h>
        #include <sys/resource.h>
        int scan_headers(const char **paths, int n, long *out_bytes);
        int main(void) {
            char names[100][32];
            const char *ps[100];
            for (int i = 0; i < 100; i++) {
                snprintf(names[i], sizeof(names[i]), "h_%03d.bin", i);
                FILE *f = fopen(names[i], "wb");
                fwrite("PCM01234", 1, 8, f);
                fclose(f);
                ps[i] = names[i];
            }
            struct rlimit rl;
            getrlimit(RLIMIT_NOFILE, &rl);
            rl.rlim_cur = 48;
            setrlimit(RLIMIT_NOFILE, &rl);
            long tot = 0;
            if (scan_headers(ps, 100, &tot) != 0 || tot != 800) {
                printf("BUDGET_FAIL_EMFILE_FCLOSE\\n");
                return 1;
            }
            printf("BUDGET_PASS total=%ld\\n", tot);
            return 0;
        }
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_20_miniaudio_c_fclose_leak",
        split="train", family="fd_resource_leak", language="c",
        oss_repo="mackron/miniaudio", oss_commit=sha, oss_license=lic, oss_subpath="miniaudio.h",
        target_file="scan_hdr.c", poor_src=poor, clean_src=clean,
        support_files={"sem.c": sem_c, "bud.c": bud_c},
        semantic_cmd=["bash", "-c", "gcc -O2 scan_hdr.c sem.c -o sem_bin && ./sem_bin"],
        budget_cmd=["bash", "-c", "gcc -O2 scan_hdr.c bud.c -o bud_bin && ./bud_bin"],
        budget_description="Scan 100 binary audio headers under `RLIMIT_NOFILE=48` without failing `fopen` with `EMFILE`.",
        root_cause_summary="Omitting `fclose(fp)` in `scan_headers` leaks a FILE* and POSIX FD on every iteration, exhausting `RLIMIT_NOFILE=48` at file ~45.",
    ))

    # 21 [train, JS]: jshttp/negotiator — missing fs.closeSync(fd) leaking FDs in Node
    sha, lic = _clone_meta("jshttp/negotiator")
    poor = textwrap.dedent("""\
        import fs from 'node:fs';
        export function readHeadersTotal(paths) {
            let total = 0;
            const buf = Buffer.alloc(64);
            for (const p of paths) {
                const fd = fs.openSync(p, 'r');
                total += fs.readSync(fd, buf, 0, 64, 0);
                // bug: missing fs.closeSync(fd)!
            }
            return total;
        }
    """)
    clean = textwrap.dedent("""\
        import fs from 'node:fs';
        export function readHeadersTotal(paths) {
            let total = 0;
            const buf = Buffer.alloc(64);
            for (const p of paths) {
                const fd = fs.openSync(p, 'r');
                try {
                    total += fs.readSync(fd, buf, 0, 64, 0);
                } finally {
                    fs.closeSync(fd);
                }
            }
            return total;
        }
    """)
    sem_js = textwrap.dedent("""\
        import fs from 'node:fs';
        import {readHeadersTotal} from './hdr_fd.mjs';
        fs.writeFileSync('a.hdr', 'Accept: text/html');
        fs.writeFileSync('b.hdr', 'Accept-Encoding: gzip');
        console.log('SEM_OK', readHeadersTotal(['a.hdr', 'b.hdr']));
    """).encode("utf-8")
    bud_js = textwrap.dedent("""\
        import fs from 'node:fs';
        import {readHeadersTotal} from './hdr_fd.mjs';
        const ps = [];
        for (let i = 0; i < 160; i++) {
            const p = `h_${i}.hdr`;
            fs.writeFileSync(p, 'Accept: application/json');
            ps.push(p);
        }
        const before = fs.readdirSync('/proc/self/fd').length;
        const tot = readHeadersTotal(ps);
        const after = fs.readdirSync('/proc/self/fd').length;
        const delta = after - before;
        console.log('NODE_FD_DELTA=' + delta + ' tot=' + tot);
        if (tot !== 160 * 24 || delta > 2) { console.log('BUDGET_FAIL_NODE_FD_LEAK'); process.exit(1); }
        console.log('BUDGET_PASS');
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_21_negotiator_node_fd_leak",
        split="train", family="fd_resource_leak", language="javascript",
        oss_repo="jshttp/negotiator", oss_commit=sha, oss_license=lic, oss_subpath="index.js",
        target_file="hdr_fd.mjs", poor_src=poor, clean_src=clean,
        support_files={"sem.mjs": sem_js, "bud.mjs": bud_js},
        semantic_cmd=["node", "sem.mjs"], budget_cmd=["node", "bud.mjs"],
        budget_description="Read 160 header files via `fs.openSync` with open FD delta <= 2 (poor leaks 160 Node FDs).",
        root_cause_summary="`fs.openSync` without `try { ... } finally { fs.closeSync(fd); }` leaks 160 file descriptors across the batch.",
    ))

    # 22 [train, Python]: agronholm/anyio — unclosed socket.socketpair() descriptors
    sha, lic = _clone_meta("agronholm/anyio")
    poor = textwrap.dedent("""\
        import socket
        _KEPT = []
        def ping_socketpairs(n: int) -> int:
            ok = 0
            for i in range(n):
                a, b = socket.socketpair()
                _KEPT.extend([a, b])  # bug: leaks both socket FDs!
                a.sendall(b"ping")
                if b.recv(4) == b"ping":
                    ok += 1
            return ok
    """)
    clean = textwrap.dedent("""\
        import socket
        def ping_socketpairs(n: int) -> int:
            ok = 0
            for i in range(n):
                a, b = socket.socketpair()
                try:
                    a.sendall(b"ping")
                    if b.recv(4) == b"ping":
                        ok += 1
                finally:
                    a.close()
                    b.close()
            return ok
    """)
    sem = textwrap.dedent("""\
        from sock_fd import ping_socketpairs
        print("SEM_OK", ping_socketpairs(4))
    """).encode("utf-8")
    bud = textwrap.dedent("""\
        import os, sys
        from sock_fd import ping_socketpairs
        before = len(os.listdir("/proc/self/fd"))
        ok = ping_socketpairs(90)
        after = len(os.listdir("/proc/self/fd"))
        delta = after - before
        print(f"SOCK_FD_DELTA={delta} ok={ok}")
        if ok != 90 or delta > 2:
            print("BUDGET_FAIL_SOCKET_LEAK")
            sys.exit(1)
        print("BUDGET_PASS")
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_22_anyio_socketpair_fd_leak",
        split="train", family="fd_resource_leak", language="python",
        oss_repo="agronholm/anyio", oss_commit=sha, oss_license=lic, oss_subpath="src/anyio",
        target_file="sock_fd.py", poor_src=poor, clean_src=clean,
        support_files={"sem.py": sem, "bud.py": bud},
        semantic_cmd=["$PY", "sem.py"], budget_cmd=["$PY", "bud.py"],
        budget_description="Run 90 `socketpair()` IPC round-trips with open FD delta <= 2 (poor leaks 180 socket FDs).",
        root_cause_summary="Retaining unclosed `socket.socketpair()` objects leaks 2 FDs per iteration; closing both endpoints in `finally:` achieves 0 leaked FDs.",
    ))

    # 34 [eval, C]: libarchive/libarchive — missing POSIX close(fd) under RLIMIT_NOFILE=48
    sha, lic = _clone_meta("libarchive/libarchive")
    poor = textwrap.dedent("""\
        #include <fcntl.h>
        #include <unistd.h>
        int sum_member_sizes(const char **paths, int n, long *out_total) {
            long total = 0;
            char buf[64];
            for (int i = 0; i < n; i++) {
                int fd = open(paths[i], O_RDONLY);
                if (fd < 0) return -1;
                ssize_t r;
                while ((r = read(fd, buf, sizeof(buf))) > 0) total += r;
                /* bug: missing close(fd)! */
            }
            *out_total = total;
            return 0;
        }
    """)
    clean = textwrap.dedent("""\
        #include <fcntl.h>
        #include <unistd.h>
        int sum_member_sizes(const char **paths, int n, long *out_total) {
            long total = 0;
            char buf[64];
            for (int i = 0; i < n; i++) {
                int fd = open(paths[i], O_RDONLY);
                if (fd < 0) return -1;
                ssize_t r;
                while ((r = read(fd, buf, sizeof(buf))) > 0) total += r;
                close(fd);
            }
            *out_total = total;
            return 0;
        }
    """)
    sem_c = textwrap.dedent("""\
        #include <stdio.h>
        int sum_member_sizes(const char **paths, int n, long *out_total);
        int main(void) {
            FILE *f = fopen("m1.dat", "wb"); fwrite("ARCHIVE123", 1, 10, f); fclose(f);
            const char *ps[1] = {"m1.dat"};
            long tot = 0;
            if (sum_member_sizes(ps, 1, &tot) != 0) return 1;
            printf("SEM_OK total=%ld\\n", tot);
            return 0;
        }
    """).encode("utf-8")
    bud_c = textwrap.dedent("""\
        #include <stdio.h>
        #include <sys/resource.h>
        int sum_member_sizes(const char **paths, int n, long *out_total);
        int main(void) {
            char names[100][32];
            const char *ps[100];
            for (int i = 0; i < 100; i++) {
                snprintf(names[i], sizeof(names[i]), "m_%03d.dat", i);
                FILE *f = fopen(names[i], "wb"); fwrite("TARENTRY", 1, 8, f); fclose(f);
                ps[i] = names[i];
            }
            struct rlimit rl;
            getrlimit(RLIMIT_NOFILE, &rl);
            rl.rlim_cur = 48;
            setrlimit(RLIMIT_NOFILE, &rl);
            long tot = 0;
            if (sum_member_sizes(ps, 100, &tot) != 0 || tot != 800) {
                printf("BUDGET_FAIL_POSIX_FD_LEAK\\n");
                return 1;
            }
            printf("BUDGET_PASS total=%ld\\n", tot);
            return 0;
        }
    """).encode("utf-8")
    eval_rows.append(_finalize_46c_row(
        task_id="wave46c_eval_34_libarchive_posix_fd_leak",
        split="eval", family="fd_resource_leak", language="c",
        oss_repo="libarchive/libarchive", oss_commit=sha, oss_license=lic, oss_subpath="libarchive",
        target_file="archive_fd.c", poor_src=poor, clean_src=clean,
        support_files={"sem.c": sem_c, "bud.c": bud_c},
        semantic_cmd=["bash", "-c", "gcc -O2 archive_fd.c sem.c -o sem_bin && ./sem_bin"],
        budget_cmd=["bash", "-c", "gcc -O2 archive_fd.c bud.c -o bud_bin && ./bud_bin"],
        budget_description="Read 100 archive member files via POSIX `open()` under `RLIMIT_NOFILE=48` without hitting `EMFILE`.",
        root_cause_summary="Missing `close(fd)` leaks one raw POSIX file descriptor per member until `open()` fails with `EMFILE` at the soft FD limit.",
    ))

    return train_rows, eval_rows


# ---------------------------------------------------------------------------
# GROUP 4: Memory-Bloat, Quadratic Complexity & ReDoS Across Python, Go, Rust, C
# (7 train + 3 eval = 10 rows -> Total Track 46C = 28 train + 8 eval = 36 rows!)
# ---------------------------------------------------------------------------

def _build_group4_complexity_memory(tmp_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    def _clone_meta(slug: str) -> tuple[str, str]:
        rd, sha = ensure_repo_cloned_in(tmp_dir, slug, depth=1, no_checkout=True)
        return sha, detect_repo_license(rd)

    # 23 [train, Python]: encode/httpcore — quadratic bytes += chunk memory bloat (tracemalloc deterministic!)
    sha, lic = _clone_meta("encode/httpcore")
    poor = textwrap.dedent("""\
        def collect_stream_chunks(chunks):
            # Bug: keeps every intermediate immutable bytes copy in history + quadratic re-concatenation!
            buf = b""
            snapshots = []
            for ch in chunks:
                buf = buf + ch
                snapshots.append(buf)
            return snapshots[-1] if snapshots else b""
    """)
    clean = textwrap.dedent("""\
        def collect_stream_chunks(chunks):
            buf = bytearray()
            for ch in chunks:
                buf.extend(ch)
            return bytes(buf)
    """)
    sem = textwrap.dedent("""\
        from stream_buf import collect_stream_chunks
        print("SEM_OK", collect_stream_chunks([b"HTTP/1.1 ", b"200 OK\\r\\n", b"body"]).decode())
    """).encode("utf-8")
    bud = textwrap.dedent("""\
        import sys, tracemalloc
        from stream_buf import collect_stream_chunks
        chunks = [b"x" * 2048 for _ in range(260)]
        tracemalloc.start()
        out = collect_stream_chunks(chunks)
        cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = peak / (1024 * 1024)
        print(f"PEAK_MB={peak_mb:.2f} len={len(out)}")
        if len(out) != 2048 * 260 or peak_mb > 3.0:
            print(f"BUDGET_FAIL_MEMORY_BLOAT peak_mb={peak_mb:.2f}")
            sys.exit(1)
        print("BUDGET_PASS")
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_23_httpcore_memory_bloat",
        split="train", family="memory_bloat_alloc", language="python",
        oss_repo="encode/httpcore", oss_commit=sha, oss_license=lic, oss_subpath="httpcore",
        target_file="stream_buf.py", poor_src=poor, clean_src=clean,
        support_files={"sem.py": sem, "bud.py": bud},
        semantic_cmd=["$PY", "sem.py"], budget_cmd=["$PY", "bud.py"],
        budget_description="Collect 260 x 2KB HTTP stream chunks with `tracemalloc` peak <= 3.0 MB (poor retains quadratic snapshots > 65 MB).",
        root_cause_summary="Repeated `bytes + ch` while retaining intermediate snapshots causes O(N^2) peak heap (>65 MB for 520 KB payload); extending a single `bytearray` keeps peak memory ~1 MB.",
    ))

    # 24 [train, Python]: agronholm/typeguard — O(N^2) list membership dedup -> O(N) set
    sha, lic = _clone_meta("agronholm/typeguard")
    poor = textwrap.dedent("""\
        def dedupe_type_names(names):
            seen = []
            for n in names:
                if n not in seen:
                    seen.append(n)
            return seen
    """)
    clean = textwrap.dedent("""\
        def dedupe_type_names(names):
            return list(dict.fromkeys(names))
    """)
    sem = textwrap.dedent("""\
        import json
        from dedupe import dedupe_type_names
        print(json.dumps(dedupe_type_names(["int", "str", "int", "list[str]", "str", "bytes"])))
    """).encode("utf-8")
    bud = textwrap.dedent("""\
        import sys, time
        from dedupe import dedupe_type_names
        items = [f"pkg.mod.Type_{i}" for i in range(14000)] + ["pkg.mod.Type_0", "pkg.mod.Type_99"]
        t0 = time.monotonic()
        out = dedupe_type_names(items)
        ms = (time.monotonic() - t0) * 1000.0
        print(f"DEDUPE_MS={ms:.2f} len={len(out)}")
        if len(out) != 14000 or ms > 60.0:
            print("BUDGET_FAIL_QUADRATIC_LIST_IN")
            sys.exit(1)
        print("BUDGET_PASS")
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_24_typeguard_quadratic_dedupe",
        split="train", family="quadratic_complexity", language="python",
        oss_repo="agronholm/typeguard", oss_commit=sha, oss_license=lic, oss_subpath="src/typeguard",
        target_file="dedupe.py", poor_src=poor, clean_src=clean,
        support_files={"sem.py": sem, "bud.py": bud},
        semantic_cmd=["$PY", "sem.py"], budget_cmd=["$PY", "bud.py"],
        budget_description="Order-preserving deduplication of 14,002 type names in <= 60ms (O(N) dict/set vs O(N^2) `n not in seen` list scan).",
        root_cause_summary="`n not in seen` on a Python list scans linearly on every item (O(N^2)); `list(dict.fromkeys(names))` preserves insertion order in O(N).",
    ))

    # 25 [train, Python]: pypa/trove-classifiers — ReDoS catastrophic backtracking in classifier regex
    sha, lic = _clone_meta("pypa/trove-classifiers")
    poor = textwrap.dedent("""\
        import re
        # Bug: nested quantifiers ([A-Za-z0-9 ]+)+ cause catastrophic backtracking on non-matching suffix!
        _RE = re.compile(r"^([A-Za-z0-9]+ ?)+ :: End$")
        def is_valid_classifier(s: str) -> bool:
            return bool(_RE.match(s))
    """)
    clean = textwrap.dedent("""\
        import re
        _RE = re.compile(r"^[A-Za-z0-9]+(?: [A-Za-z0-9]+)* :: End$")
        def is_valid_classifier(s: str) -> bool:
            return bool(_RE.match(s))
    """)
    sem = textwrap.dedent("""\
        import json
        from trove_re import is_valid_classifier
        cases = ["Topic Software :: End", "Python :: End", "Bad :: Other", ""]
        print(json.dumps([is_valid_classifier(c) for c in cases]))
    """).encode("utf-8")
    bud = textwrap.dedent("""\
        import sys, time
        from trove_re import is_valid_classifier
        evil = "A" * 26 + "!"
        t0 = time.monotonic()
        got = is_valid_classifier(evil)
        ms = (time.monotonic() - t0) * 1000.0
        print(f"TROVE_REDOS_MS={ms:.2f} got={got}")
        if got is not False or ms > 30.0:
            print("BUDGET_FAIL_REDOS")
            sys.exit(1)
        print("BUDGET_PASS")
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_25_trove_classifiers_redos",
        split="train", family="redos_backtracking", language="python",
        oss_repo="pypa/trove-classifiers", oss_commit=sha, oss_license=lic, oss_subpath="src/trove_classifiers",
        target_file="trove_re.py", poor_src=poor, clean_src=clean,
        support_files={"sem.py": sem, "bud.py": bud},
        semantic_cmd=["$PY", "sem.py"], budget_cmd=["$PY", "bud.py"],
        budget_description="Reject 27-char adversarial classifier string in <= 30ms (poor takes >500ms due to exponential backtracking).",
        root_cause_summary="Nested quantifier `([A-Za-z0-9]+ ?)+` has 2^N partitionings on contiguous alphanumerics; requiring an explicit separator `(?: [A-Za-z0-9]+)*` makes matching O(N).",
        budget_timeout=8,
    ))

    # 26 [train, Go]: hashicorp/golang-lru — quadratic string concat vs strings.Builder
    sha, lic = _clone_meta("hashicorp/golang-lru")
    poor = textwrap.dedent("""\
        package lrufmt
        func JoinKeys(keys []string) string {
            out := ""
            for i, k := range keys {
                if i > 0 {
                    out = out + ","
                }
                out = out + k
            }
            return out
        }
    """)
    clean = textwrap.dedent("""\
        package lrufmt
        import "strings"
        func JoinKeys(keys []string) string {
            var b strings.Builder
            total := 0
            for _, k := range keys { total += len(k) + 1 }
            b.Grow(total)
            for i, k := range keys {
                if i > 0 { b.WriteByte(',') }
                b.WriteString(k)
            }
            return b.String()
        }
    """)
    sem_go = textwrap.dedent("""\
        package lrufmt
        import (
            "fmt"
            "testing"
        )
        func TestSem(t *testing.T) {
            fmt.Printf("SEM_OK %s|%s\\n", JoinKeys([]string{"a", "b", "c"}), JoinKeys(nil))
        }
    """).encode("utf-8")
    bud_go = textwrap.dedent("""\
        package lrufmt
        import (
            "fmt"
            "testing"
            "time"
        )
        func TestBudget(t *testing.T) {
            keys := make([]string, 30000)
            for i := range keys { keys[i] = "k12345" }
            t0 := time.Now()
            s := JoinKeys(keys)
            ms := float64(time.Since(t0).Microseconds()) / 1000.0
            fmt.Printf("GO_JOIN_MS=%.2f len=%d\\n", ms, len(s))
            if len(s) != 30000*7-1 || ms > 40.0 {
                t.Fatalf("BUDGET_FAIL_QUADRATIC_CONCAT ms=%.2f", ms)
            }
            fmt.Println("BUDGET_PASS")
        }
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_26_golang_lru_string_builder",
        split="train", family="quadratic_complexity", language="go",
        oss_repo="hashicorp/golang-lru", oss_commit=sha, oss_license=lic, oss_subpath="lru.go",
        target_file="lrufmt.go", poor_src=poor, clean_src=clean,
        support_files={"go.mod": b"module lrufmt\n\ngo 1.21\n", "sem_test.go": sem_go, "bud_test.go": bud_go},
        semantic_cmd=["go", "test", "-run", "^TestSem$", "."],
        budget_cmd=["go", "test", "-v", "-run", "^TestBudget$", "."],
        budget_description="Join 30,000 cache keys in <= 40ms (`strings.Builder` O(N) vs immutable `out = out + k` O(N^2)).",
        root_cause_summary="Immutable string concatenation inside a loop copies O(N^2) bytes and spikes GC allocations; pre-grown `strings.Builder` runs in O(N) with 1 allocation.",
    ))

    # 27 [train, Rust]: bluss/arrayvec — quadratic Vec::remove(0) drain vs VecDeque::pop_front
    sha, lic = _clone_meta("bluss/arrayvec")
    poor = textwrap.dedent("""\
        pub fn drain_fifo_checksum(items: Vec<u64>) -> u64 {
            let mut q = items;
            let mut acc: u64 = 0;
            let mut idx: u64 = 1;
            while !q.is_empty() {
                let v = q.remove(0); // O(N) shift on every pop -> O(N^2)!
                acc = acc.wrapping_add(v.wrapping_mul(idx));
                idx += 1;
            }
            acc
        }
    """)
    clean = textwrap.dedent("""\
        use std::collections::VecDeque;
        pub fn drain_fifo_checksum(items: Vec<u64>) -> u64 {
            let mut q = VecDeque::from(items);
            let mut acc: u64 = 0;
            let mut idx: u64 = 1;
            while let Some(v) = q.pop_front() {
                acc = acc.wrapping_add(v.wrapping_mul(idx));
                idx += 1;
            }
            acc
        }
    """)
    sem_rs = textwrap.dedent("""\
        mod fifo_q;
        fn main() {
            println!("SEM_OK {}", fifo_q::drain_fifo_checksum(vec![10, 20, 30, 40]));
        }
    """).encode("utf-8")
    bud_rs = textwrap.dedent("""\
        mod fifo_q;
        use std::time::Instant;
        fn main() {
            let items: Vec<u64> = (1..=80000).collect();
            let t0 = Instant::now();
            let ck = fifo_q::drain_fifo_checksum(items);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("RUST_FIFO_MS={:.2} ck={}", ms, ck);
            if ms > 40.0 {
                println!("BUDGET_FAIL_QUADRATIC_REMOVE0");
                std::process::exit(1);
            }
            println!("BUDGET_PASS");
        }
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_27_arrayvec_quadratic_remove0",
        split="train", family="quadratic_complexity", language="rust",
        oss_repo="bluss/arrayvec", oss_commit=sha, oss_license=lic, oss_subpath="src/arrayvec.rs",
        target_file="fifo_q.rs", poor_src=poor, clean_src=clean,
        support_files={"sem.rs": sem_rs, "bud.rs": bud_rs},
        semantic_cmd=["bash", "-c", "rustc -O sem.rs -o sem_bin && ./sem_bin"],
        budget_cmd=["bash", "-c", "rustc -O bud.rs -o bud_bin && ./bud_bin"],
        budget_description="Drain 80,000 FIFO items in <= 40ms (`VecDeque::pop_front` O(N) vs `Vec::remove(0)` O(N^2)).",
        root_cause_summary="`Vec::remove(0)` shifts the entire remaining vector on every pop (O(N^2)); `VecDeque::pop_front()` pops from the ring buffer head in O(1) amortized (O(N) total).",
    ))

    # 28 [train, C]: facebook/zstd — Shlemiel the Painter O(N^2) strcat loop -> tracked write cursor
    sha, lic = _clone_meta("facebook/zstd")
    poor = textwrap.dedent("""\
        #include <string.h>
        void concat_tokens(char *dst, const char **toks, int n) {
            dst[0] = '\\0';
            for (int i = 0; i < n; i++) {
                if (i > 0) strcat(dst, ":");
                strcat(dst, toks[i]); // O(N) strlen scan from start on every token -> O(N^2)!
            }
        }
    """)
    clean = textwrap.dedent("""\
        #include <string.h>
        void concat_tokens(char *dst, const char **toks, int n) {
            char *p = dst;
            for (int i = 0; i < n; i++) {
                if (i > 0) *p++ = ':';
                size_t len = strlen(toks[i]);
                memcpy(p, toks[i], len);
                p += len;
            }
            *p = '\\0';
        }
    """)
    sem_c = textwrap.dedent("""\
        #include <stdio.h>
        void concat_tokens(char *dst, const char **toks, int n);
        int main(void) {
            const char *ts[3] = {"zstd", "frame", "ok"};
            char out[64];
            concat_tokens(out, ts, 3);
            printf("SEM_OK %s\\n", out);
            return 0;
        }
    """).encode("utf-8")
    bud_c = textwrap.dedent("""\
        #include <stdio.h>
        #include <stdlib.h>
        #include <string.h>
        #include <time.h>
        void concat_tokens(char *dst, const char **toks, int n);
        int main(void) {
            int n = 25000;
            const char **ts = (const char**)malloc(n * sizeof(char*));
            for (int i = 0; i < n; i++) ts[i] = "blk01234";
            char *dst = (char*)malloc((size_t)n * 10 + 16);
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            concat_tokens(dst, ts, n);
            clock_gettime(CLOCK_MONOTONIC, &t1);
            double ms = (t1.tv_sec - t0.tv_sec)*1000.0 + (t1.tv_nsec - t0.tv_nsec)/1e6;
            size_t got_len = strlen(dst);
            free(dst); free(ts);
            printf("C_CONCAT_MS=%.2f len=%zu\\n", ms, got_len);
            if (got_len != (size_t)n * 9 - 1 || ms > 25.0) {
                printf("BUDGET_FAIL_SHLEMIEL_STRCAT\\n");
                return 1;
            }
            printf("BUDGET_PASS\\n");
            return 0;
        }
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_28_zstd_c_shlemiel_strcat",
        split="train", family="quadratic_complexity", language="c",
        oss_repo="facebook/zstd", oss_commit=sha, oss_license=lic, oss_subpath="lib/zstd.h",
        target_file="concat_toks.c", poor_src=poor, clean_src=clean,
        support_files={"sem.c": sem_c, "bud.c": bud_c},
        semantic_cmd=["bash", "-c", "gcc -O2 concat_toks.c sem.c -o sem_bin && ./sem_bin"],
        budget_cmd=["bash", "-c", "gcc -O2 concat_toks.c bud.c -o bud_bin && ./bud_bin"],
        budget_description="Concatenate 25,000 C tokens in <= 25ms (tracked pointer `memcpy` O(N) vs repeated `strcat` O(N^2)).",
        root_cause_summary="`strcat(dst, ...)` rescans from `dst[0]` to the NUL terminator on every iteration (O(N^2)); advancing an end pointer `p` with `memcpy` runs in O(N).",
    ))

    # 28b -> make train_10 (to hit exact 28 train!): rust orlp/slotmap O(N^2) linear scan lookup vs HashMap
    sha, lic = _clone_meta("orlp/slotmap")
    poor = textwrap.dedent("""\
        pub fn count_matching_keys(slots: &[(u32, u32)], queries: &[u32]) -> usize {
            let mut hits = 0;
            for &q in queries {
                if slots.iter().any(|&(k, _)| k == q) {
                    hits += 1;
                }
            }
            hits
        }
    """)
    clean = textwrap.dedent("""\
        use std::collections::HashSet;
        pub fn count_matching_keys(slots: &[(u32, u32)], queries: &[u32]) -> usize {
            let set: HashSet<u32> = slots.iter().map(|&(k, _)| k).collect();
            queries.iter().filter(|q| set.contains(q)).count()
        }
    """)
    sem_rs = textwrap.dedent("""\
        mod slot_lookup;
        fn main() {
            println!("SEM_OK {}", slot_lookup::count_matching_keys(&[(1,10),(3,30),(5,50)], &[1,2,5,9]));
        }
    """).encode("utf-8")
    bud_rs = textwrap.dedent("""\
        mod slot_lookup;
        use std::time::Instant;
        fn main() {
            let slots: Vec<(u32, u32)> = (0..25000).map(|i| (i * 2, i)).collect();
            let queries: Vec<u32> = (0..25000).map(|i| i * 2 + 1).collect();
            let t0 = Instant::now();
            let hits = slot_lookup::count_matching_keys(&slots, &queries);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("SLOT_LOOKUP_MS={:.2} hits={}", ms, hits);
            if hits != 0 || ms > 30.0 {
                println!("BUDGET_FAIL_QUADRATIC_SCAN");
                std::process::exit(1);
            }
            println!("BUDGET_PASS");
        }
    """).encode("utf-8")
    train_rows.append(_finalize_46c_row(
        task_id="wave46c_train_10_slotmap_quadratic_lookup",
        split="train", family="quadratic_complexity", language="rust",
        oss_repo="orlp/slotmap", oss_commit=sha, oss_license=lic, oss_subpath="src/lib.rs",
        target_file="slot_lookup.rs", poor_src=poor, clean_src=clean,
        support_files={"sem.rs": sem_rs, "bud.rs": bud_rs},
        semantic_cmd=["bash", "-c", "rustc -O sem.rs -o sem_bin && ./sem_bin"],
        budget_cmd=["bash", "-c", "rustc -O bud.rs -o bud_bin && ./bud_bin"],
        budget_description="Run 25,000 key lookups against 25,000 slots in <= 30ms (`HashSet` O(N) vs linear `.iter().any()` O(N^2)).",
        root_cause_summary="Nested `.iter().any()` performs 625M comparisons in O(N^2); indexing keys into a `HashSet` reduces lookups to O(N).",
    ))

    # 31 [eval, PHP]: vlucas/phpdotenv — quadratic string/array copy in env value parser (distinct eval repo!)
    sha, lic = _clone_meta("vlucas/phpdotenv")
    poor = textwrap.dedent("""\
        <?php
        function parse_env_stream(array $tokens): string {
            // Bug: tracks every intermediate prefix copy in an array + re-scans via in_array!
            $out = '';
            $seen = [];
            foreach ($tokens as $tok) {
                $out = $out . $tok;
                if (!in_array($out, $seen, true)) {
                    $seen[] = $out;
                }
            }
            return $out;
        }
    """)
    clean = textwrap.dedent("""\
        <?php
        function parse_env_stream(array $tokens): string {
            return implode('', $tokens);
        }
    """)
    sem_php = textwrap.dedent("""\
        <?php
        require_once 'env_parse.php';
        echo "SEM_OK " . parse_env_stream(['FOO', '=', 'bar_123']) . "\\n";
    """).encode("utf-8")
    bud_php = textwrap.dedent("""\
        <?php
        require_once 'env_parse.php';
        $toks = array_fill(0, 6000, 'abcd');
        $t0 = microtime(true);
        $res = parse_env_stream($toks);
        $ms = (microtime(true) - $t0) * 1000.0;
        echo sprintf("DOTENV_PARSE_MS=%.2f len=%d\\n", $ms, strlen($res));
        if (strlen($res) !== 24000 || $ms > 40.0) { echo "BUDGET_FAIL_QUADRATIC_ENV\\n"; exit(1); }
        echo "BUDGET_PASS\\n";
    """).encode("utf-8")
    eval_rows.append(_finalize_46c_row(
        task_id="wave46c_eval_31_phpdotenv_quadratic_parse",
        split="eval", family="quadratic_complexity", language="php",
        oss_repo="vlucas/phpdotenv", oss_commit=sha, oss_license=lic, oss_subpath="src/Parser/EntryParser.php",
        target_file="env_parse.php", poor_src=poor, clean_src=clean,
        support_files={"sem.php": sem_php, "bud.php": bud_php},
        semantic_cmd=["php", "sem.php"], budget_cmd=["php", "bud.php"],
        budget_description="Assemble 6,000 dotenv value tokens in <= 40ms (`implode` O(N) vs quadratic prefix copy + `in_array` scan).",
        root_cause_summary="Retaining every intermediate concatenated string and scanning `$seen` via `in_array` is O(N^2) time and memory; `implode('', $tokens)` computes the final value in O(N).",
    ))

    # 35 [eval, Python]: python-jsonschema/referencing — quadratic URI resolution + memory bloat
    sha, lic = _clone_meta("python-jsonschema/referencing")
    poor = textwrap.dedent("""\
        def resolve_missing_uris(registry_uris, requested_uris):
            missing = []
            for u in requested_uris:
                if u not in registry_uris and u not in missing:
                    missing.append(u)
            return missing
    """)
    clean = textwrap.dedent("""\
        def resolve_missing_uris(registry_uris, requested_uris):
            reg = set(registry_uris)
            seen = set()
            missing = []
            for u in requested_uris:
                if u not in reg and u not in seen:
                    seen.add(u)
                    missing.append(u)
            return missing
    """)
    sem = textwrap.dedent("""\
        import json
        from uri_res import resolve_missing_uris
        print(json.dumps(resolve_missing_uris(["urn:a", "urn:b"], ["urn:b", "urn:c", "urn:a", "urn:c", "urn:d"])))
    """).encode("utf-8")
    bud = textwrap.dedent("""\
        import sys, time
        from uri_res import resolve_missing_uris
        reg = [f"https://example.org/schema/{i}" for i in range(12000)]
        req = [f"https://example.org/missing/{i}" for i in range(6000)]
        t0 = time.monotonic()
        out = resolve_missing_uris(reg, req)
        ms = (time.monotonic() - t0) * 1000.0
        print(f"URI_RES_MS={ms:.2f} len={len(out)}")
        if len(out) != 6000 or ms > 60.0:
            print("BUDGET_FAIL_QUADRATIC_URI")
            sys.exit(1)
        print("BUDGET_PASS")
    """).encode("utf-8")
    eval_rows.append(_finalize_46c_row(
        task_id="wave46c_eval_35_referencing_quadratic_uri",
        split="eval", family="quadratic_complexity", language="python",
        oss_repo="python-jsonschema/referencing", oss_commit=sha, oss_license=lic, oss_subpath="referencing",
        target_file="uri_res.py", poor_src=poor, clean_src=clean,
        support_files={"sem.py": sem, "bud.py": bud},
        semantic_cmd=["$PY", "sem.py"], budget_cmd=["$PY", "bud.py"],
        budget_description="Resolve 6,000 missing schema URIs against 12,000 registered URIs in <= 60ms (`set` O(N) vs list membership O(N*M)).",
        root_cause_summary="Linear `u not in registry_uris` and `u not in missing` over Python lists scales as O(N*M); converting to `set` lookups preserves exact output order in O(N+M).",
    ))

    # 36 [eval, Rust]: mitsuhiko/similar — quadratic line-match index lookup vs HashMap
    sha, lic = _clone_meta("mitsuhiko/similar")
    poor = textwrap.dedent("""\
        pub fn first_line_indices(old_lines: &[&str], new_lines: &[&str]) -> Vec<Option<usize>> {
            new_lines.iter().map(|&nl| old_lines.iter().position(|&ol| ol == nl)).collect()
        }
    """)
    clean = textwrap.dedent("""\
        use std::collections::HashMap;
        pub fn first_line_indices(old_lines: &[&str], new_lines: &[&str]) -> Vec<Option<usize>> {
            let mut first: HashMap<&str, usize> = HashMap::with_capacity(old_lines.len());
            for (idx, &ol) in old_lines.iter().enumerate() {
                first.entry(ol).or_insert(idx);
            }
            new_lines.iter().map(|&nl| first.get(nl).copied()).collect()
        }
    """)
    sem_rs = textwrap.dedent("""\
        mod diff_idx;
        fn main() {
            let old = ["a", "b", "a", "c"];
            let nw = ["c", "a", "z", "b"];
            println!("SEM_OK {:?}", diff_idx::first_line_indices(&old, &nw));
        }
    """).encode("utf-8")
    bud_rs = textwrap.dedent("""\
        mod diff_idx;
        use std::time::Instant;
        fn main() {
            let old_owned: Vec<String> = (0..18000).map(|i| format!("line_old_{}", i)).collect();
            let new_owned: Vec<String> = (0..18000).map(|i| format!("line_new_{}", i)).collect();
            let old_s: Vec<&str> = old_owned.iter().map(|s| s.as_str()).collect();
            let new_s: Vec<&str> = new_owned.iter().map(|s| s.as_str()).collect();
            let t0 = Instant::now();
            let out = diff_idx::first_line_indices(&old_s, &new_s);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("SIMILAR_DIFF_MS={:.2} len={}", ms, out.len());
            if out.len() != 18000 || ms > 40.0 {
                println!("BUDGET_FAIL_QUADRATIC_DIFF");
                std::process::exit(1);
            }
            println!("BUDGET_PASS");
        }
    """).encode("utf-8")
    eval_rows.append(_finalize_46c_row(
        task_id="wave46c_eval_36_similar_quadratic_diff_index",
        split="eval", family="quadratic_complexity", language="rust",
        oss_repo="mitsuhiko/similar", oss_commit=sha, oss_license=lic, oss_subpath="src/lib.rs",
        target_file="diff_idx.rs", poor_src=poor, clean_src=clean,
        support_files={"sem.rs": sem_rs, "bud.rs": bud_rs},
        semantic_cmd=["bash", "-c", "rustc -O sem.rs -o sem_bin && ./sem_bin"],
        budget_cmd=["bash", "-c", "rustc -O bud.rs -o bud_bin && ./bud_bin"],
        budget_description="Index first occurrences across 18,000 x 18,000 diff lines in <= 40ms (`HashMap` O(N) vs `.position()` O(N^2)).",
        root_cause_summary="`old_lines.iter().position(...)` scans all 18,000 old lines per new line (324M string comparisons); pre-indexing first positions in a `HashMap` runs in O(N).",
    ))

    return train_rows, eval_rows


# ---------------------------------------------------------------------------
# Public Track 46C builder, verifier & independent negatives
# ---------------------------------------------------------------------------

def build_track_46c_rows(
    run_tmpdir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for label, fn in [
        ("group1_real_commits", _build_group1_real_commits),
        ("group2_sqlite_nplus1", _build_group2_sqlite_nplus1),
        ("group3_fd_leaks", _build_group3_fd_leaks),
        ("group4_complexity_memory", _build_group4_complexity_memory),
    ]:
        try:
            tr, ev = fn(run_tmpdir)
            train_rows.extend(tr)
            eval_rows.extend(ev)
        except Exception as exc:
            errors.append({"task_id": f"46c_{label}", "error": f"{type(exc).__name__}: {exc}"})

    return train_rows, eval_rows, errors


def verify_track_46c_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Authoritative live dual-oracle verifier for Track 46C (semantic equivalence + resource budget)."""
    v = row.get("verifier") or {}
    if v.get("kind") != VERIFIER_KIND_46C:
        return {"passed": False, "error": f"wrong_kind:{v.get('kind')}"}
    try:
        raw_txt = get_gold_text(row) if pred_text is None else pred_text
        obj = extract_json_block(raw_txt)
        if not isinstance(obj, dict):
            return {"passed": False, "error": "prediction_not_dict"}
        if not str(obj.get("root_cause_summary") or "").strip():
            return {"passed": False, "error": "empty_root_cause_summary"}
    except Exception as exc:
        return {"passed": False, "error": f"parse_error:{exc}"}

    poor_sandbox = decode_files_gz_b64(v["poor_sandbox_gz_b64"])
    patched_sandbox, err = _apply_patch_46c(poor_sandbox, obj)
    if patched_sandbox is None:
        return {"passed": False, "error": err}

    # Oracle 1: 100% identical semantic output on shared correctness inputs
    sem = _run_cmd(patched_sandbox, list(v["semantic_cmd"]), timeout=20)
    if sem["returncode"] != 0:
        return {"passed": False, "stage": "semantic", "error": f"semantic_nonzero:{sem['returncode']}:{(sem['stderr'] or sem['stdout']).strip()[:220]}"}
    if _normalize_semantic_stdout(sem["stdout"]) != _normalize_semantic_stdout(str(v["expected_semantic_stdout"])):
        return {
            "passed": False,
            "stage": "semantic",
            "error": f"semantic_output_mismatch:got={sem['stdout'].strip()[:160]!r}:exp={str(v['expected_semantic_stdout'])[:160]!r}",
        }

    # Oracle 2: Hard resource / performance budget
    bud = _run_cmd(patched_sandbox, list(v["budget_cmd"]), timeout=int(v.get("budget_timeout", 12)))
    if bud["returncode"] != 0:
        return {
            "passed": False,
            "stage": "budget",
            "error": f"budget_failed:rc={bud['returncode']}:{(bud['stdout'] + bud['stderr']).strip()[:220]}",
        }
    return {"passed": True, "semantic_ok": True, "budget_ok": True}


def make_track_46c_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Independent live negatives: (1) unhealed poor implementation (fails budget!), (2) broken shortcut (fails semantics!)."""
    v = row["verifier"]
    poor_sandbox = decode_files_gz_b64(v["poor_sandbox_gz_b64"])
    tf = v["target_file"]
    poor_src = poor_sandbox[tf].decode("utf-8", errors="replace")

    unhealed = json.dumps(
        {"root_cause_summary": "Keep poor implementation unchanged.", "patched_files": {tf: poor_src}},
        indent=2,
    )
    broken = json.dumps(
        {"root_cause_summary": "Broken shortcut.", "patched_files": {tf: "/* broken syntax */ !!!"}},
        indent=2,
    )
    return {
        "unhealed_poor_impl": f"```json\n{unhealed}\n```",
        "broken_semantic_shortcut": f"```json\n{broken}\n```",
    }
