#!/usr/bin/env python3
"""Wave 54 — Track 4 (`compressed_exec_oss`): Real-OSS Compressed Algorithmic Execution
(50–1000+ loop iterations, natively executed, solvable via invariant/algebraic reasoning).

5 brand-new disjoint permissive-licensed GitHub OSS repos x 6 tasks (3 divergent pairs) = 30 rows:
  Train (4 repos, 24 rows):
    1. madler/crcany                      (Zlib)        - CRC bitwise/combine over 64-512B structured blocks
    2. fletcher/MultiMarkdown-6           (MIT)         - Aho-Corasick trie over 120-600 char periodic texts
    3. nayuki/Reference-arithmetic-coding (MIT)         - SimpleFrequencyTable & ArithmeticEncoder over 80-400 symbols
    4. jart/jtckdint                      (ISC)         - Checked-int saturating/reset recurrences over 120-1000 steps
  Eval (1 repo, 6 rows):
    5. willemt/cbuffer                    (BSD-2-Clause)- POSIX mmap circular ring buffer over 100-600 cycles
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

from wave54_common import (  # noqa: E402
    WAVE_NAME,
    ensure_oss_repo,
    json_compact,
    read_oss_files,
    sha256_text,
    verify_pair_divergence,
)

TRACK_NAME = "compressed_exec_oss"

SYSTEM_PROMPT = (
    "You are an expert neural program executor specializing in compressed algorithmic reasoning. "
    "Analyze the provided real open-source library and driver program. "
    "Instead of unrolling long loops step by step, derive the exact loop invariant, periodicity, "
    "recurrence relation, or algebraic reduction to compute the exact final execution output concisely. "
    "Return ONLY a single ```json ... ``` fenced block containing the exact JSON object printed by the program."
)


def _run_native_c(files: Mapping[str, str], c_sources: Sequence[str], inc_dirs: Sequence[str] = (".",)) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="w54_comp_c_") as td:
        root = Path(td)
        for rel, content in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        bin_path = root / "prog"
        inc_flags = [f"-I{root / d}" for d in inc_dirs]
        cmd = ["gcc", "-std=gnu11", "-O1", *inc_flags, *[str(root / s) for s in c_sources], "-lm", "-o", str(bin_path)]
        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
        if comp.returncode != 0:
            raise RuntimeError(f"gcc failed:\n{comp.stderr[:1200]}")
        # 2x determinism verification
        r1 = subprocess.run([str(bin_path)], cwd=str(root), capture_output=True, text=True, timeout=15, check=False)
        r2 = subprocess.run([str(bin_path)], cwd=str(root), capture_output=True, text=True, timeout=15, check=False)
        if r1.returncode != 0 or r2.returncode != 0:
            raise RuntimeError(f"native C run failed rc={r1.returncode}: {r1.stderr[:400]}")
        if r1.stdout != r2.stdout:
            raise RuntimeError("Non-deterministic C output across 2x runs")
        return json.loads(r1.stdout.strip())


def _run_native_py(files: Mapping[str, str], entry_file: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="w54_comp_py_") as td:
        root = Path(td)
        for rel, content in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        r1 = subprocess.run([sys.executable, str(root / entry_file)], cwd=str(root), capture_output=True, text=True, timeout=15, check=False)
        r2 = subprocess.run([sys.executable, str(root / entry_file)], cwd=str(root), capture_output=True, text=True, timeout=15, check=False)
        if r1.returncode != 0 or r2.returncode != 0:
            raise RuntimeError(f"native Python run failed rc={r1.returncode}: {r1.stderr[:400]}")
        if r1.stdout != r2.stdout:
            raise RuntimeError("Non-deterministic Python output across 2x runs")
        return json.loads(r1.stdout.strip())


def _build_compressed_row(
    *,
    tid: str,
    family: str,
    language: str,
    files: dict[str, str],
    entry_file: str,
    prompt_files_order: Sequence[str],
    expected_obj: dict[str, Any],
    iterations: int,
    invariant_note: str,
    checkpoints_note: str,
    oss_meta: Mapping[str, Any],
    oss_files: Sequence[str],
    pair_id: str,
    pair_role: str,
    split: str,
    features: Sequence[str],
) -> dict[str, Any]:
    # Build concise, token-bounded user prompt containing the real OSS files + driver
    sections: list[str] = [
        f"Execute the following real open-source {language.upper()} program (`{oss_meta['oss_repo']}`) "
        f"which executes `{iterations}` loop iterations.\n"
        "Use compressed algorithmic/invariant reasoning rather than step-by-step unrolling, "
        "and output ONLY the exact JSON printed by the program inside a ```json block.\n"
    ]
    lang_tag = "python" if language == "py" else "c"
    for rel in prompt_files_order:
        code = files[rel]
        sections.append(f"### File: `{rel}`\n```{lang_tag}\n{code}\n```")
    user_prompt = "\n\n".join(sections)

    gold_json = "```json\n" + json_compact(expected_obj) + "\n```"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": gold_json},
    ]

    mech_trace = "\n".join([
        f"exec {language} compressed_oss repo={oss_meta['oss_repo']} entry={entry_file} iterations={iterations}",
        f"[INVARIANT] {invariant_note}",
        f"[NATIVE_CHECKPOINTS] {checkpoints_note}",
        f"[STATE_NOTE] iterations={iterations} keys={sorted(expected_obj.keys())}",
        f"[OUTCOME] {json_compact(expected_obj)}",
    ])

    source_hash = sha256_text(json_compact({k: files[k] for k in sorted(files)}))
    repo = str(oss_meta["oss_repo"])
    split_component = f"w54::{TRACK_NAME}::{repo.lower()}"
    feat_list = sorted(set([
        language,
        "real-oss",
        "compressed-exec",
        "invariant-reasoning",
        "long-loop",
        "opsd-mechanistic-trace",
        *features,
    ]))

    task_obj = {
        "id": tid,
        "family": family,
        "language": language,
        "entryFile": entry_file,
        "files": files,
        "source": files[entry_file],
        "expectedOutput": expected_obj,
        "iterations": iterations,
        "pairId": pair_id,
        "metadata": {
            **dict(oss_meta),
            "oss_files": list(oss_files),
            "realOss": True,
            "pairId": pair_id,
            "pair_id": pair_id,
            "pairRole": pair_role,
            "wave": WAVE_NAME,
            "track": TRACK_NAME,
            "split": split,
            "tier": 4,
            "iterations": iterations,
        },
    }

    meta = {
        **dict(oss_meta),
        "oss_files": list(oss_files),
        "realOss": True,
        "iterations": iterations,
        "codebaseChars": sum(len(v) for v in files.values()),
        "codebaseBytes": sum(len(v.encode("utf-8")) for v in files.values()),
        "fileCount": len(files),
        "pairId": pair_id,
        "pair_id": pair_id,
        "pairRole": pair_role,
        "split": split,
        "wave": WAVE_NAME,
        "track": TRACK_NAME,
        "tier": 4,
        "features": feat_list,
    }

    return {
        "schema": "lm.exe/wave54-compressed-exec/v1",
        "id": tid,
        "family": family,
        "language": language,
        "sourceHash": source_hash,
        "taskHash": sha256_text(json_compact(task_obj)),
        "task": task_obj,
        "verifier": {
            "kind": "wave36_exec_json",
            "language": language,
            "expectedOutput": expected_obj,
            "float_tol": 1e-6,
        },
        "messages": messages,
        "mechanistic_trace": mech_trace,
        "metadata": meta,
        "split": split,
        "split_component": split_component,
        "pairId": pair_id,
        "pair_id": pair_id,
        "pairRole": pair_role,
        "wave": WAVE_NAME,
        "track": TRACK_NAME,
        "tier": 4,
        "features": feat_list,
    }


# =============================================================================
# 1. Train Repo 1: madler/crcany (Zlib) — GF(2) CRC Linearity & Zero-Block Compression
# =============================================================================

def _build_crcany_rows() -> list[dict[str, Any]]:
    repo = "madler/crcany"
    repo_dir, meta = ensure_oss_repo("compressed", repo)
    # Use genuine unmodified crc.h + crc.c + model.h (keep prompt compact by including the exact OSS files used!)
    vendored = read_oss_files(repo_dir, {
        "model.h": "model.h",
        "crc.h": "crc.h",
        "crc.c": "crc.c",
    })
    oss_files = ["model.h", "crc.h", "crc.c"]
    family = "w54-comp-crcany-gf2-linearity"

    # Note: crc_bitwise uses reverse() from model.c only when model->rev != 0; with rev=0, ref=0 we link crc.c cleanly
    # Let's include a tiny 4-line reverse() declaration only if needed, or compile model.c too!
    # Wait: let's check if crc.c links with just crc.c + minimal stub or model.c; let's keep model.c in build files and concise prompt!
    model_c = (repo_dir / "model.c").read_text(encoding="utf-8")

    # 3 counterfactual pairs using genuine Mark Adler `crc_bitwise` & `crc_table_combine` / `crc_combine`
    specs = [
        # Pair 1: 8-bit CRC (poly=0x07, width=8, init=0, ref=0, xorout=0) — GF(2) linearity over N=128 vs N=256 bytes!
        # Since poly=0x07 has period 255 in GF(2)[x]/(x^8+x^2+x+1) (or check exact period), and CRC(A^B) = CRC(A)^CRC(B) when init=xorout=0!
        (
            "w54-comp-crcany-p1",
            "a",
            128,
            r'''#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "crc.h"

int main(void) {
    model_t m;
    memset(&m, 0, sizeof(m));
    m.width = 8; m.poly = 0x07; m.init = 0; m.ref = 0; m.rev = 0; m.xorout = 0;

    uint8_t a[128], b[128], c[128];
    memset(a, 0, sizeof(a));
    memset(b, 0, sizeof(b));
    a[0] = 0x01; a[127] = 0x55;
    b[0] = 0x01; b[127] = 0xaa;
    for (int i = 0; i < 128; i++) c[i] = a[i] ^ b[i];

    word_t ca = crc_bitwise(&m, 0, a, sizeof(a));
    word_t cb = crc_bitwise(&m, 0, b, sizeof(b));
    word_t cc = crc_bitwise(&m, 0, c, sizeof(c));
    word_t diff_xor = ca ^ cb;
    printf("{\"n\":128,\"crc_ab_xor\":%llu,\"crc_c\":%llu,\"linear_eq\":%s,\"parity_zero\":%s}\n",
           (unsigned long long)diff_xor, (unsigned long long)cc,
           (diff_xor == cc) ? "true" : "false",
           (crc_bitwise(&m, 0, a, sizeof(a)) ^ crc_bitwise(&m, 0, a, sizeof(a))) == 0 ? "true" : "false");
    return 0;
}
''',
            "With init=0 and xorout=0, CRC is strictly GF(2)-linear: CRC(a)^CRC(b) = CRC(a^b). Here a^b has only last byte 0x55^0xaa=0xff (all prior 127 bytes are 0), so CRC(c) = CRC8_0x07([0xff]) = 0xf3 in 1 byte instead of 384 byte iterations!",
        ),
        (
            "w54-comp-crcany-p1",
            "b",
            256,
            r'''#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "crc.h"

int main(void) {
    model_t m;
    memset(&m, 0, sizeof(m));
    m.width = 8; m.poly = 0x07; m.init = 0; m.ref = 0; m.rev = 0; m.xorout = 0;

    uint8_t a[256], b[256], c[256];
    memset(a, 0, sizeof(a));
    memset(b, 0, sizeof(b));
    a[0] = 0x33; a[255] = 0x0f;
    b[0] = 0x33; b[255] = 0x05;
    for (int i = 0; i < 256; i++) c[i] = a[i] ^ b[i];

    word_t ca = crc_bitwise(&m, 0, a, sizeof(a));
    word_t cb = crc_bitwise(&m, 0, b, sizeof(b));
    word_t cc = crc_bitwise(&m, 0, c, sizeof(c));
    word_t diff_xor = ca ^ cb;
    printf("{\"n\":256,\"crc_ab_xor\":%llu,\"crc_c\":%llu,\"linear_eq\":%s,\"parity_zero\":%s}\n",
           (unsigned long long)diff_xor, (unsigned long long)cc,
           (diff_xor == cc) ? "true" : "false",
           (ca ^ ca) == 0 ? "true" : "false");
    return 0;
}
''',
            "GF(2) linearity collapses a^b to 255 leading zeros + final byte 0x0f^0x05=0x0a, so CRC(a)^CRC(b) = CRC(c) = CRC8_0x07([0x0a]) without unrolling 768 bytes!",
        ),
        # Pair 2: `crc_combine` over N=255 vs N=510 bytes (primitive poly x^8+x^4+x^3+x^2+1 = 0x1d has exact multiplicative order 255 in GF(2^8)*, so shifting by 255 bytes is the IDENTITY!)
        (
            "w54-comp-crcany-p2",
            "a",
            255,
            r'''#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "crc.h"

int main(void) {
    model_t m;
    memset(&m, 0, sizeof(m));
    m.width = 8; m.poly = 0x1d; m.init = 0; m.ref = 0; m.rev = 0; m.xorout = 0;
    crc_table_combine(&m);

    uint8_t msg1[1] = {0x42};
    uint8_t zeros[255];
    memset(zeros, 0, sizeof(zeros));
    word_t c1 = crc_bitwise(&m, 0, msg1, 1);
    word_t c_full = crc_bitwise(&m, c1, zeros, sizeof(zeros));
    word_t c_comb = crc_combine(&m, c1, 0, sizeof(zeros));
    printf("{\"len_zeros\":255,\"c1\":%llu,\"c_full\":%llu,\"c_comb\":%llu,\"periodic_identity\":%s}\n",
           (unsigned long long)c1, (unsigned long long)c_full, (unsigned long long)c_comb,
           (c_full == c1 && c_comb == c1) ? "true" : "false");
    return 0;
}
''',
            "Primitive polynomial 0x1d (x^8+x^4+x^3+x^2+1) has multiplicative order 255 in GF(2^8)*; multiplying by x^(8*255) = (x^255)^8 = 1 mod P(x), so appending 255 zero bytes leaves the CRC invariant (c_full == c_comb == c1)!",
        ),
        (
            "w54-comp-crcany-p2",
            "b",
            510,
            r'''#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "crc.h"

int main(void) {
    model_t m;
    memset(&m, 0, sizeof(m));
    m.width = 8; m.poly = 0x1d; m.init = 0; m.ref = 0; m.rev = 0; m.xorout = 0;
    crc_table_combine(&m);

    uint8_t msg1[1] = {0x9b};
    uint8_t zeros[510];
    memset(zeros, 0, sizeof(zeros));
    word_t c1 = crc_bitwise(&m, 0, msg1, 1);
    word_t c_full = crc_bitwise(&m, c1, zeros, sizeof(zeros));
    word_t c_comb = crc_combine(&m, c1, 0, sizeof(zeros));
    printf("{\"len_zeros\":510,\"c1\":%llu,\"c_full\":%llu,\"c_comb\":%llu,\"periodic_identity\":%s}\n",
           (unsigned long long)c1, (unsigned long long)c_full, (unsigned long long)c_comb,
           (c_full == c1 && c_comb == c1) ? "true" : "false");
    return 0;
}
''',
            "Since 510 = 2 * 255 and ord(x) = 255 mod 0x1d, x^(8*510) = 1 mod P(x); appending 510 zero bytes returns c1 identically without unrolling 4,080 bit iterations!",
        ),
        # Pair 3: Repeated identical pair-cancellation with CRC-8 poly=0x1d over 255-byte periodic blocks vs non-zero tail
        (
            "w54-comp-crcany-p3",
            "a",
            510,
            r'''#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "crc.h"

int main(void) {
    model_t m;
    memset(&m, 0, sizeof(m));
    m.width = 8; m.poly = 0x1d; m.init = 0; m.ref = 0; m.rev = 0; m.xorout = 0;

    uint8_t buf[510];
    for (int i = 0; i < 510; i++) buf[i] = (uint8_t)((i % 255 == 0) ? 0x2a : 0x00);
    word_t c = crc_bitwise(&m, 0, buf, sizeof(buf));
    printf("{\"n\":510,\"crc\":%llu,\"cancelled\":%s}\n",
           (unsigned long long)c, (c == 0) ? "true" : "false");
    return 0;
}
''',
            "buf has 0x2a at index 0 and index 255 (separated by exact period 255 of poly 0x1d); their GF(2) contributions are identical and XOR-cancel to 0!",
        ),
        (
            "w54-comp-crcany-p3",
            "b",
            511,
            r'''#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "crc.h"

int main(void) {
    model_t m;
    memset(&m, 0, sizeof(m));
    m.width = 8; m.poly = 0x1d; m.init = 0; m.ref = 0; m.rev = 0; m.xorout = 0;

    uint8_t buf[511];
    for (int i = 0; i < 511; i++) buf[i] = (uint8_t)((i % 255 == 0) ? 0x2a : 0x00);
    word_t c = crc_bitwise(&m, 0, buf, sizeof(buf));
    word_t c_single = crc_bitwise(&m, 0, buf, 1);
    printf("{\"n\":511,\"crc\":%llu,\"cancelled\":%s,\"equals_single\":%s}\n",
           (unsigned long long)c, (c == 0) ? "true" : "false",
           (c == c_single) ? "true" : "false");
    return 0;
}
''',
            "Three copies of 0x2a at indices 0, 255, 510 (each separated by period 255): two cancel in GF(2), leaving exactly one copy -> CRC equals CRC([0x2a])!",
        ),
    ]

    rows: list[dict[str, Any]] = []
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for pair_id, role, iters, driver, inv_note in specs:
        tid = f"{pair_id}{role}"
        build_files = {**vendored, "model.c": model_c, "main.c": driver}
        expected = _run_native_c(build_files, ["crc.c", "model.c", "main.c"])
        # Prompt includes crc.h, crc.c (the exact executed engine), and main.c (keeps prompt < 6k tokens!)
        prompt_files = {"model.h": vendored["model.h"], "crc.h": vendored["crc.h"], "crc.c": vendored["crc.c"], "main.c": driver}
        row = _build_compressed_row(
            tid=tid, family=family, language="c",
            files=prompt_files, entry_file="main.c",
            prompt_files_order=["crc.h", "crc.c", "main.c"],
            expected_obj=expected, iterations=iters,
            invariant_note=inv_note,
            checkpoints_note=f"native gcc 2x verified; iters={iters}; result={json_compact(expected)}",
            oss_meta=meta, oss_files=oss_files,
            pair_id=pair_id, pair_role=role, split="train",
            features=["crc-gf2", "polynomial-period", "linearity"],
        )
        by_pair.setdefault(pair_id, []).append(row)
        rows.append(row)
    for pair in by_pair.values():
        verify_pair_divergence(pair[0], pair[1])
    return rows


# =============================================================================
# 2. Train Repo 2: fletcher/MultiMarkdown-6 (`aho-corasick.c`, MIT)
# =============================================================================

def _build_aho_corasick_rows() -> list[dict[str, Any]]:
    repo = "fletcher/MultiMarkdown-6"
    repo_dir, meta = ensure_oss_repo("compressed", repo)
    vendored = read_oss_files(repo_dir, {
        "aho-corasick.h": "src/aho-corasick.h",
        "aho-corasick.c": "src/aho-corasick.c",
    })
    oss_files = ["src/aho-corasick.h", "src/aho-corasick.c"]
    family = "w54-comp-mmd6-aho-corasick-periodic"

    def _mk_ac_driver(motif: str, repeats: int, patterns: list[tuple[str, int]]) -> str:
        pat_lines = "\n".join(f'    trie_insert(t, "{p}", {mt});' for p, mt in patterns)
        return f'''#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "aho-corasick.h"

int main(void) {{
    trie *t = trie_new(16);
{pat_lines}
    ac_trie_prepare(t);

    const char *motif = "{motif}";
    size_t mlen = strlen(motif);
    int repeats = {repeats};
    size_t total_len = mlen * (size_t)repeats;
    char *text = (char *)malloc(total_len + 1);
    for (int r = 0; r < repeats; r++) memcpy(text + (size_t)r * mlen, motif, mlen);
    text[total_len] = '\\0';

    match *all_m = ac_trie_search(t, text, 0, total_len);
    int c1 = 0, c2 = 0, c3 = 0, total_all = 0;
    for (match *cur = all_m ? all_m->next : NULL; cur; cur = cur->next) {{
        total_all++;
        if (cur->match_type == 1) c1++;
        else if (cur->match_type == 2) c2++;
        else if (cur->match_type == 3) c3++;
    }}
    match_free(all_m);

    match *ll_m = ac_trie_leftmost_longest_search(t, text, 0, total_len);
    int total_ll = 0;
    for (match *cur = ll_m ? ll_m->next : NULL; cur; cur = cur->next) total_ll++;
    match_free(ll_m);

    trie_free(t);
    free(text);
    printf("{{\\"text_len\\":%zu,\\"repeats\\":%d,\\"all_matches\\":%d,\\"t1\\":%d,\\"t2\\":%d,\\"t3\\":%d,\\"ll_matches\\":%d}}\\n",
           total_len, repeats, total_all, c1, c2, c3, total_ll);
    return 0;
}}
'''

    specs = [
        # Pair 1: Motif "abab" x 60 (240 chars) vs x 125 (500 chars) with patterns "ab"(1), "aba"(2), "bab"(3)
        ("w54-comp-ac-p1", "a", 240, "abab", 60, [("ab", 1), ("aba", 2), ("bab", 3)],
         "In ('abab')^R of length 4R: 'ab' occurs 2R times (every even offset), 'aba' occurs 2R-1 times (every even offset except final 2 chars), 'bab' occurs 2R-1 times (every odd offset except final char). Leftmost-longest greedily consumes 'aba' or 'bab' across boundaries."),
        ("w54-comp-ac-p1", "b", 500, "abab", 125, [("ab", 1), ("aba", 2), ("bab", 3)],
         "Same periodic automaton cycle with R=125 (500 chars): exact linear scaling in R with constant boundary offset!"),
        # Pair 2: Motif "aaba" x 50 (200 chars) vs x 90 (360 chars) with patterns "aa"(1), "aba"(2), "baa"(3)
        ("w54-comp-ac-p2", "a", 200, "aaba", 50, [("aa", 1), ("aba", 2), ("baa", 3)],
         "In ('aaba')^R: 'aa' occurs at offset 0 of every repeat plus boundary 'a|a' between repeats (2R-1 total); 'aba' occurs once per repeat (R); 'baa' occurs across each repeat boundary (R-1)!"),
        ("w54-comp-ac-p2", "b", 360, "aaba", 90, [("aa", 1), ("aba", 2), ("baa", 3)],
         "Same periodic DFA with R=90 (360 chars): 'aa'=2R-1, 'aba'=R, 'baa'=R-1 without scanning 360 characters step by step!"),
        # Pair 3: Motif "xyzx" x 40 (160 chars) vs x 100 (400 chars) with patterns "xyz"(1), "zx"(2), "xx"(3)
        ("w54-comp-ac-p3", "a", 160, "xyzx", 40, [("xyz", 1), ("zx", 2), ("xx", 3)],
         "In ('xyzx')^R: 'xyz' occurs R times (offset 0), 'zx' occurs R times (offset 2), and boundary 'x|x' occurs R-1 times between adjacent repeats!"),
        ("w54-comp-ac-p3", "b", 400, "xyzx", 100, [("xyz", 1), ("zx", 2), ("xx", 3)],
         "Same periodic DFA with R=100 (400 chars): exact match totals scale linearly with R and boundary offset -1!"),
    ]

    rows: list[dict[str, Any]] = []
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for pair_id, role, iters, motif, reps, pats, inv_note in specs:
        tid = f"{pair_id}{role}"
        driver = _mk_ac_driver(motif, reps, pats)
        files = {**vendored, "main.c": driver}
        expected = _run_native_c(files, ["aho-corasick.c", "main.c"])
        row = _build_compressed_row(
            tid=tid, family=family, language="c",
            files=files, entry_file="main.c",
            prompt_files_order=["aho-corasick.h", "aho-corasick.c", "main.c"],
            expected_obj=expected, iterations=iters,
            invariant_note=inv_note,
            checkpoints_note=f"motif={motif!r} repeats={reps} text_len={iters}; native_out={json_compact(expected)}",
            oss_meta=meta, oss_files=oss_files,
            pair_id=pair_id, pair_role=role, split="train",
            features=["aho-corasick", "periodic-dfa", "trie-automaton"],
        )
        by_pair.setdefault(pair_id, []).append(row)
        rows.append(row)
    for pair in by_pair.values():
        verify_pair_divergence(pair[0], pair[1])
    return rows


# =============================================================================
# 3. Train Repo 3: nayuki/Reference-arithmetic-coding (`arithmeticcoding.py`, MIT)
# =============================================================================

def _build_arithmetic_coding_rows() -> list[dict[str, Any]]:
    repo = "nayuki/Reference-arithmetic-coding"
    repo_dir, meta = ensure_oss_repo("compressed", repo)
    vendored = read_oss_files(repo_dir, {"arithmeticcoding.py": "python/arithmeticcoding.py"})
    oss_files = ["python/arithmeticcoding.py"]
    family = "w54-comp-nayuki-arith-coding"

    py3_shim = '''class Py3Encoder(ArithmeticEncoder):
    def __init__(self, numbits, bitout):
        ArithmeticCoderBase.__init__(self, numbits)
        self.output = bitout
        self.num_underflow = 0

class Py3Decoder(ArithmeticDecoder):
    def __init__(self, numbits, bitin):
        ArithmeticCoderBase.__init__(self, numbits)
        self.input = bitin
        self.code = 0
        for _ in range(self.num_state_bits):
            self.code = self.code << 1 | self.read_code_bit()
'''

    specs = [
        # Pair 1: SimpleFrequencyTable incremented over 140 vs 350 periodic updates + exact cumulative ranges + uniform 4-symbol coding
        (
            "w54-comp-arith-p1", "a", 140,
            f'''import io, json
from arithmeticcoding import ArithmeticCoderBase, SimpleFrequencyTable, ArithmeticEncoder, ArithmeticDecoder, BitOutputStream
{py3_shim}
freqs = SimpleFrequencyTable([1, 2, 3, 4])
schedule = [0, 1, 1, 2, 3, 3, 3]
rounds = 20  # 140 symbol updates
for _ in range(rounds):
    for sym in schedule:
        freqs.increment(sym)

out = io.BytesIO()
bitout = BitOutputStream(out)
enc = Py3Encoder(32, bitout)
flat = SimpleFrequencyTable([1, 1, 1, 1])
for i in range(64):
    enc.write(flat, i % 4)
enc.finish()
while bitout.numbitsfilled != 0:
    bitout.write(0)
raw_len = len(out.getvalue())
bitout.close()

print(json.dumps({{
    "updates": rounds * len(schedule),
    "total": freqs.get_total(),
    "counts": [freqs.get(s) for s in range(4)],
    "low_2": freqs.get_low(2),
    "high_2": freqs.get_high(2),
    "encoded_bytes": raw_len,
}}, separators=(",", ":")))
''',
            "Each round adds [1, 2, 1, 3] to initial [1, 2, 3, 4] -> after 20 rounds counts=[21, 42, 23, 64], total=150, low(2)=63, high(2)=86. Uniform 4-symbol ArithmeticEncoder emits exactly 2 bits/symbol (64*2=128 bits = 16 bytes + finish flush byte)!",
        ),
        (
            "w54-comp-arith-p1", "b", 350,
            f'''import io, json
from arithmeticcoding import ArithmeticCoderBase, SimpleFrequencyTable, ArithmeticEncoder, ArithmeticDecoder, BitOutputStream
{py3_shim}
freqs = SimpleFrequencyTable([1, 2, 3, 4])
schedule = [0, 1, 1, 2, 3, 3, 3]
rounds = 50  # 350 symbol updates
for _ in range(rounds):
    for sym in schedule:
        freqs.increment(sym)

out = io.BytesIO()
bitout = BitOutputStream(out)
enc = Py3Encoder(32, bitout)
flat = SimpleFrequencyTable([1, 1, 1, 1])
for i in range(128):
    enc.write(flat, i % 4)
enc.finish()
while bitout.numbitsfilled != 0:
    bitout.write(0)
raw_len = len(out.getvalue())
bitout.close()

print(json.dumps({{
    "updates": rounds * len(schedule),
    "total": freqs.get_total(),
    "counts": [freqs.get(s) for s in range(4)],
    "low_2": freqs.get_low(2),
    "high_2": freqs.get_high(2),
    "encoded_bytes": raw_len,
}}, separators=(",", ":")))
''',
            "After 50 rounds: counts = [1+50, 2+100, 3+50, 4+150] = [51, 102, 53, 154], total=360, low(2)=153, high(2)=206; 128 uniform 4-symbol writes emit exact 256 bits + finish flush!",
        ),
        # Pair 2: Dyadic frequency table [4, 2, 1, 1] (exact bit lengths 1, 2, 3, 3 bits/sym!) over 80 vs 200 symbols
        (
            "w54-comp-arith-p2", "a", 80,
            f'''import io, json
from arithmeticcoding import ArithmeticCoderBase, SimpleFrequencyTable, ArithmeticEncoder, ArithmeticDecoder, BitOutputStream, BitInputStream
{py3_shim}
freqs = SimpleFrequencyTable([4, 2, 1, 1])
pattern = [0, 0, 1, 2, 3]
cycles = 16  # 80 symbols -> 160 exact bits
stream = pattern * cycles

buf = io.BytesIO()
bout = BitOutputStream(buf)
enc = Py3Encoder(32, bout)
for s in stream:
    enc.write(freqs, s)
enc.finish()
while bout.numbitsfilled != 0:
    bout.write(0)
raw = buf.getvalue()
bout.close()

binp = BitInputStream(io.BytesIO(raw))
dec = Py3Decoder(32, binp)
decoded = [dec.read(freqs) for _ in range(len(stream))]
print(json.dumps({{
    "symbols": len(stream),
    "encoded_bytes": len(raw),
    "roundtrip_ok": decoded == stream,
    "sum_symbols": sum(decoded),
}}, separators=(",", ":")))
''',
            "Dyadic weights [4,2,1,1]/8 give exact code lengths [1,2,3,3] bits. Each 5-symbol cycle [0,0,1,2,3] uses 1+1+2+3+3=10 bits and sums to 6; 16 cycles = 80 symbols, sum=96, 160 payload bits + finish flush!",
        ),
        (
            "w54-comp-arith-p2", "b", 200,
            f'''import io, json
from arithmeticcoding import ArithmeticCoderBase, SimpleFrequencyTable, ArithmeticEncoder, ArithmeticDecoder, BitOutputStream, BitInputStream
{py3_shim}
freqs = SimpleFrequencyTable([4, 2, 1, 1])
pattern = [0, 0, 1, 2, 3]
cycles = 40  # 200 symbols -> 400 exact bits
stream = pattern * cycles

buf = io.BytesIO()
bout = BitOutputStream(buf)
enc = Py3Encoder(32, bout)
for s in stream:
    enc.write(freqs, s)
enc.finish()
while bout.numbitsfilled != 0:
    bout.write(0)
raw = buf.getvalue()
bout.close()

binp = BitInputStream(io.BytesIO(raw))
dec = Py3Decoder(32, binp)
decoded = [dec.read(freqs) for _ in range(len(stream))]
print(json.dumps({{
    "symbols": len(stream),
    "encoded_bytes": len(raw),
    "roundtrip_ok": decoded == stream,
    "sum_symbols": sum(decoded),
}}, separators=(",", ":")))
''',
            "40 cycles = 200 symbols, sum = 40*6 = 240, exact dyadic payload = 40*10 = 400 bits = 50 bytes + finish flush!",
        ),
        # Pair 3: FlatFrequencyTable(8) (exact 3 bits/sym!) over 120 vs 240 symbols + cumulative frequency invariants
        (
            "w54-comp-arith-p3", "a", 120,
            f'''import io, json
from arithmeticcoding import ArithmeticCoderBase, FlatFrequencyTable, SimpleFrequencyTable, ArithmeticEncoder, ArithmeticDecoder, BitOutputStream
{py3_shim}
flat8 = FlatFrequencyTable(8)
buf = io.BytesIO()
bout = BitOutputStream(buf)
enc = Py3Encoder(32, bout)
for k in range(120):
    enc.write(flat8, (3 * k + 1) % 8)
enc.finish()
while bout.numbitsfilled != 0:
    bout.write(0)
raw_len = len(buf.getvalue())
bout.close()

hist = SimpleFrequencyTable([0] * 8)
for k in range(120):
    hist.increment((3 * k + 1) % 8)

print(json.dumps({{
    "n": 120,
    "encoded_bytes": raw_len,
    "hist_total": hist.get_total(),
    "sym5_low": hist.get_low(5),
    "sym5_high": hist.get_high(5),
}}, separators=(",", ":")))
''',
            "Since gcd(3, 8)=1, (3k+1)%8 visits all 8 residues uniformly: 120/8 = 15 times each -> low(5)=75, high(5)=90; FlatFrequencyTable(8) uses exact 3 bits/sym -> 360 bits = 45 bytes + finish flush!",
        ),
        (
            "w54-comp-arith-p3", "b", 240,
            f'''import io, json
from arithmeticcoding import ArithmeticCoderBase, FlatFrequencyTable, SimpleFrequencyTable, ArithmeticEncoder, ArithmeticDecoder, BitOutputStream
{py3_shim}
flat8 = FlatFrequencyTable(8)
buf = io.BytesIO()
bout = BitOutputStream(buf)
enc = Py3Encoder(32, bout)
for k in range(240):
    enc.write(flat8, (2 * k + 1) % 8)
enc.finish()
while bout.numbitsfilled != 0:
    bout.write(0)
raw_len = len(buf.getvalue())
bout.close()

hist = SimpleFrequencyTable([0] * 8)
for k in range(240):
    hist.increment((2 * k + 1) % 8)

print(json.dumps({{
    "n": 240,
    "encoded_bytes": raw_len,
    "hist_total": hist.get_total(),
    "sym5_low": hist.get_low(5),
    "sym5_high": hist.get_high(5),
}}, separators=(",", ":")))
''',
            "(2k+1)%8 visits only odd residues {1,3,5,7}, each 240/4 = 60 times (even counts=0) -> low(5)=120, high(5)=180; FlatFrequencyTable(8) uses exact 3 bits/sym -> 720 bits = 90 bytes + finish flush!",
        ),
    ]

    rows: list[dict[str, Any]] = []
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for pair_id, role, iters, driver, inv_note in specs:
        tid = f"{pair_id}{role}"
        files = {**vendored, "main.py": driver}
        expected = _run_native_py(files, "main.py")
        row = _build_compressed_row(
            tid=tid, family=family, language="py",
            files=files, entry_file="main.py",
            prompt_files_order=["arithmeticcoding.py", "main.py"],
            expected_obj=expected, iterations=iters,
            invariant_note=inv_note,
            checkpoints_note=f"native python3 2x verified; iters={iters}; result={json_compact(expected)}",
            oss_meta=meta, oss_files=oss_files,
            pair_id=pair_id, pair_role=role, split="train",
            features=["arithmetic-coding", "dyadic-entropy", "frequency-table"],
        )
        by_pair.setdefault(pair_id, []).append(row)
        rows.append(row)
    for pair in by_pair.values():
        verify_pair_divergence(pair[0], pair[1])
    return rows


# =============================================================================
# 4. Train Repo 4: jart/jtckdint (`jtckdint.h`, ISC) — Checked-Int Overflow Thresholds
# =============================================================================

def _build_jtckdint_rows() -> list[dict[str, Any]]:
    repo = "jart/jtckdint"
    repo_dir, meta = ensure_oss_repo("compressed", repo)
    # jtckdint.h is 31KB (mostly preprocessor boilerplate); let's check token size — ~6.5k tokens, fits easily under 12k!
    vendored = read_oss_files(repo_dir, {"jtckdint.h": "jtckdint.h"})
    oss_files = ["jtckdint.h"]
    family = "w54-comp-jtckdint-overflow-period"

    specs = [
        # Pair 1: uint16_t checked-add reset-on-overflow loop over N=400 vs N=900 steps!
        # Max uint16_t = 65535. Adding step=1000 starting from 0 overflows on step 66 (65000+1000 > 65535), resets to 0!
        # Period = 66 steps! Exact overflows = N // 66, final = (N % 66) * 1000!
        (
            "w54-comp-ckd-p1", "a", 400,
            r'''#include <stdint.h>
#include <stdio.h>
#include "jtckdint.h"

int main(void) {
    uint16_t acc = 0;
    int overflows = 0;
    int first_ovf = -1;
    for (int i = 1; i <= 400; i++) {
        uint16_t next = 0;
        if (ckd_add(&next, acc, (uint16_t)1000)) {
            overflows++;
            if (first_ovf < 0) first_ovf = i;
            acc = 0;
        } else {
            acc = next;
        }
    }
    printf("{\"n\":400,\"overflows\":%d,\"first_ovf\":%d,\"final_acc\":%u}\n",
           overflows, first_ovf, (unsigned)acc);
    return 0;
}
''',
            "uint16_t max=65535; floor(65535/1000)=65 successful additions before overflow on step 66, which resets acc=0. Exact period T=66: overflows=floor(400/66)=6, first_ovf=66, final_acc=(400%66)*1000=4000!",
        ),
        (
            "w54-comp-ckd-p1", "b", 900,
            r'''#include <stdint.h>
#include <stdio.h>
#include "jtckdint.h"

int main(void) {
    uint16_t acc = 0;
    int overflows = 0;
    int first_ovf = -1;
    for (int i = 1; i <= 900; i++) {
        uint16_t next = 0;
        if (ckd_add(&next, acc, (uint16_t)1000)) {
            overflows++;
            if (first_ovf < 0) first_ovf = i;
            acc = 0;
        } else {
            acc = next;
        }
    }
    printf("{\"n\":900,\"overflows\":%d,\"first_ovf\":%d,\"final_acc\":%u}\n",
           overflows, first_ovf, (unsigned)acc);
    return 0;
}
''',
            "Same period T=66 with N=900: overflows=floor(900/66)=13, first_ovf=66, final_acc=(900%66)*1000=42000!",
        ),
        # Pair 2: int8_t saturating checked-sub loop over N=250 vs N=500 steps (clamped at -128 -> steady state!)
        (
            "w54-comp-ckd-p2", "a", 250,
            r'''#include <stdint.h>
#include <stdio.h>
#include "jtckdint.h"

int main(void) {
    int8_t acc = 100;
    int clamped_steps = 0;
    int first_clamp = -1;
    for (int i = 1; i <= 250; i++) {
        int8_t next = 0;
        if (ckd_sub(&next, acc, (int8_t)7)) {
            clamped_steps++;
            if (first_clamp < 0) first_clamp = i;
            acc = -128;
        } else {
            acc = next;
        }
    }
    printf("{\"n\":250,\"clamped_steps\":%d,\"first_clamp\":%d,\"final_acc\":%d}\n",
           clamped_steps, first_clamp, (int)acc);
    return 0;
}
''',
            "int8_t min=-128; from +100 subtracting 7: floor((100-(-128))/7)=floor(228/7)=32 non-overflow steps (reaching -124), so step 33 overflows and clamps to -128 forever! clamped_steps = 250-32 = 218!",
        ),
        (
            "w54-comp-ckd-p2", "b", 500,
            r'''#include <stdint.h>
#include <stdio.h>
#include "jtckdint.h"

int main(void) {
    int8_t acc = 100;
    int clamped_steps = 0;
    int first_clamp = -1;
    for (int i = 1; i <= 500; i++) {
        int8_t next = 0;
        if (ckd_sub(&next, acc, (int8_t)9)) {
            clamped_steps++;
            if (first_clamp < 0) first_clamp = i;
            acc = -128;
        } else {
            acc = next;
        }
    }
    printf("{\"n\":500,\"clamped_steps\":%d,\"first_clamp\":%d,\"final_acc\":%d}\n",
           clamped_steps, first_clamp, (int)acc);
    return 0;
}
''',
            "From +100 subtracting 9: floor(228/9)=25 non-overflow steps (reaching -125), first overflow at step 26 clamping to -128 forever -> clamped_steps = 500-25 = 475!",
        ),
        # Pair 3: uint16_t checked-mul doubling cycle (reset to 3 on overflow) over N=150 vs N=300 steps!
        # 3 * 2^k <= 65535 -> 2^k <= 21845 -> k <= 14 (3*16384 = 49152); step 15 overflows and resets to 3! Period T=15!
        (
            "w54-comp-ckd-p3", "a", 150,
            r'''#include <stdint.h>
#include <stdio.h>
#include "jtckdint.h"

int main(void) {
    uint16_t acc = 3;
    int resets = 0;
    for (int i = 1; i <= 150; i++) {
        uint16_t next = 0;
        if (ckd_mul(&next, acc, (uint16_t)2)) {
            resets++;
            acc = 3;
        } else {
            acc = next;
        }
    }
    printf("{\"n\":150,\"resets\":%d,\"final_acc\":%u}\n", resets, (unsigned)acc);
    return 0;
}
''',
            "3 * 2^14 = 49152 <= 65535, 3 * 2^15 = 98304 overflows -> exact reset period T=15! After N=150 steps: resets=150/15=10, remainder=0 -> final_acc=3!",
        ),
        (
            "w54-comp-ckd-p3", "b", 307,
            r'''#include <stdint.h>
#include <stdio.h>
#include "jtckdint.h"

int main(void) {
    uint16_t acc = 3;
    int resets = 0;
    for (int i = 1; i <= 307; i++) {
        uint16_t next = 0;
        if (ckd_mul(&next, acc, (uint16_t)2)) {
            resets++;
            acc = 3;
        } else {
            acc = next;
        }
    }
    printf("{\"n\":307,\"resets\":%d,\"final_acc\":%u}\n", resets, (unsigned)acc);
    return 0;
}
''',
            "Same exact period T=15 with N=307: resets=floor(307/15)=20, remainder=7 -> final_acc = 3 * 2^7 = 384!",
        ),
    ]

    rows: list[dict[str, Any]] = []
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for pair_id, role, iters, driver, inv_note in specs:
        tid = f"{pair_id}{role}"
        files = {**vendored, "main.c": driver}
        expected = _run_native_c(files, ["main.c"])
        row = _build_compressed_row(
            tid=tid, family=family, language="c",
            files=files, entry_file="main.c",
            prompt_files_order=["jtckdint.h", "main.c"],
            expected_obj=expected, iterations=iters,
            invariant_note=inv_note,
            checkpoints_note=f"native gcc 2x verified; iters={iters}; result={json_compact(expected)}",
            oss_meta=meta, oss_files=oss_files,
            pair_id=pair_id, pair_role=role, split="train",
            features=["checked-arithmetic", "overflow-period", "modular-reduction"],
        )
        by_pair.setdefault(pair_id, []).append(row)
        rows.append(row)
    for pair in by_pair.values():
        verify_pair_divergence(pair[0], pair[1])
    return rows


# =============================================================================
# 5. Eval Repo 5: willemt/cbuffer (BSD-2-Clause) — Strictly Disjoint Held-Out Eval
# =============================================================================

def _build_cbuffer_rows() -> list[dict[str, Any]]:
    repo = "willemt/cbuffer"
    repo_dir, meta = ensure_oss_repo("compressed", repo)
    vendored = read_oss_files(repo_dir, {
        "cbuffer.h": "cbuffer.h",
        "cbuffer.c": "cbuffer.c",
    })
    oss_files = ["cbuffer.h", "cbuffer.c"]
    family = "w54-comp-cbuffer-ring-invariant"

    def _mk_cbuf_driver(cycles: int, offer_sz: int, poll_sz: int, poll_every: int) -> str:
        return f'''#include <stdio.h>
#include <string.h>
#include "cbuffer.h"

int main(void) {{
    cbuf_t *cb = cbuf_new(12);  /* 4096 bytes */
    unsigned char blk[256];
    for (int i = 0; i < 256; i++) blk[i] = (unsigned char)('A' + (i % 26));

    int total_offered = 0, rejected_offers = 0, total_polled = 0;
    for (int k = 1; k <= {cycles}; k++) {{
        int n = cbuf_offer(cb, blk, {offer_sz});
        if (n > 0) total_offered += n;
        else rejected_offers++;
        if (k % {poll_every} == 0) {{
            if (cbuf_poll(cb, {poll_sz}) != NULL) total_polled += {poll_sz};
        }}
    }}
    unsigned char *head = cbuf_peek(cb);
    char head4[5] = "NONE";
    if (head && cbuf_usedspace(cb) >= 4) {{
        memcpy(head4, head, 4);
        head4[4] = '\\0';
    }}
    printf("{{\\"cycles\\":{cycles},\\"size\\":%d,\\"used\\":%d,\\"unused\\":%d,\\"total_offered\\":%d,\\"rejected\\":%d,\\"total_polled\\":%d,\\"head4\\":\\"%s\\"}}\\n",
           cbuf_size(cb), cbuf_usedspace(cb), cbuf_unusedspace(cb),
           total_offered, rejected_offers, total_polled, head4);
    cbuf_free(cb);
    return 0;
}}
'''

    specs = [
        # Pair 1: Steady-state balanced ring (offer 64, poll 64 every 1 -> never overflows!) over 150 vs 400 cycles
        ("w54-comp-cbuf-p1", "a", 150, 64, 64, 1,
         "Each cycle offers 64B and polls 64B (net 0): buffer never exceeds 64B (< 4096B), so 0 rejections, total_offered=total_polled=150*64=9600, final used=0, unused=4096!"),
        ("w54-comp-cbuf-p1", "b", 400, 64, 32, 1,
         "Net +32B per cycle until hitting 4096B capacity: reaches used=4064 after step 127, step 128 offers 64B (rejected since unused=32<64) and polls 32B -> steady-state 2-cycle oscillation between 4032 and 4064!"),
        # Pair 2: Offer 128 every step, poll 128 every 2 steps (net +64B/step) over 120 vs 260 cycles
        ("w54-comp-cbuf-p2", "a", 120, 128, 128, 2,
         "Before saturation, every 2-step block adds +128B (2 offers, 1 poll). Hits 4096B at step 63 (used=4096); thereafter odd steps are rejected and even steps poll 128B! Exact conservation used = total_offered - total_polled!"),
        ("w54-comp-cbuf-p2", "b", 260, 128, 128, 2,
         "Same 2-step saturation invariant extended to 260 cycles: every post-saturation pair of cycles has exactly 1 accepted offer, 1 rejected offer, and 1 poll!"),
        # Pair 3: Sub-capacity accumulation (no overflow!) over 100 vs 200 cycles
        ("w54-comp-cbuf-p3", "a", 100, 32, 16, 1,
         "Net +16B/cycle for 100 cycles = 1600B < 4096B -> zero rejections, total_offered=3200, total_polled=1600, used=1600, head4 starts at offset 1600%32=0 -> 'ABCD'!"),
        ("w54-comp-cbuf-p3", "b", 200, 32, 16, 1,
         "Net +16B/cycle for 200 cycles = 3200B < 4096B -> zero rejections, total_offered=6400, total_polled=3200, used=3200, head4 starts at offset 3200%32=0 -> 'ABCD'!"),
    ]

    rows: list[dict[str, Any]] = []
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for pair_id, role, cycles, offer_sz, poll_sz, poll_every, inv_note in specs:
        tid = f"{pair_id}{role}"
        driver = _mk_cbuf_driver(cycles, offer_sz, poll_sz, poll_every)
        files = {**vendored, "main.c": driver}
        expected = _run_native_c(files, ["cbuffer.c", "main.c"])
        row = _build_compressed_row(
            tid=tid, family=family, language="c",
            files=files, entry_file="main.c",
            prompt_files_order=["cbuffer.h", "cbuffer.c", "main.c"],
            expected_obj=expected, iterations=cycles,
            invariant_note=inv_note,
            checkpoints_note=f"cycles={cycles} offer={offer_sz} poll={poll_sz}/{poll_every}; native_out={json_compact(expected)}",
            oss_meta=meta, oss_files=oss_files,
            pair_id=pair_id, pair_role=role, split="eval",
            features=["ring-buffer", "queue-conservation", "saturation-invariant"],
        )
        by_pair.setdefault(pair_id, []).append(row)
        rows.append(row)
    for pair in by_pair.values():
        verify_pair_divergence(pair[0], pair[1])
    return rows


def build_track_compressed_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for builder in (
        _build_crcany_rows,
        _build_aho_corasick_rows,
        _build_arithmetic_coding_rows,
        _build_jtckdint_rows,
        _build_cbuffer_rows,
    ):
        rows.extend(builder())
    return rows


if __name__ == "__main__":
    out = build_track_compressed_rows()
    print(f"Track 4 (compressed_exec_oss): {len(out)} rows built")
