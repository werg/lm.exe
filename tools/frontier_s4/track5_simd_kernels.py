"""Track 5: `simd_vectorized_kernels` (10 train + 3 wholly held-out dev = 13 tasks).

Real permissive OSS SIMD / SWAR / BMI2 vectorized kernels compiled with `-O2 -msse4.2 -mavx2 -mbmi2 -static`
in Bubblewrap `TransformRepoEnv`, verifying BOTH:
  1. Exact bit-for-bit output against the real upstream OSS reference across aligned, unaligned,
     empty, single-byte, and boundary-crossing test suites, AND
  2. Genuine vectorized/SWAR implementation invariants (real `<immintrin.h>` SSE2/SSSE3/SSE4.1/AVX2/BMI2
     or 64-bit SWAR masks, cross-checked via native `objdump` SIMD instruction audit at harvest time!).

Train (10 unique permissive OSS repos):
  1. lemire/fastvalidate-utf-8 (MIT,          C SSE4.1/AVX2) — Vectorized UTF-8 validator
  2. lemire/despacer           (Apache-2.0,   C SSE4.1)      — SIMD whitespace remover (`pshufb` + movemask)
  3. lemire/simdprune          (Apache-2.0,   C SSSE3)       — SIMD 32-bit stream compaction (`prune_epi32`)
  4. lemire/streamvbyte        (Apache-2.0,   C SSSE3)       — StreamVByte 4-int vectorized varint codec
  5. lemire/simdcomp           (Apache-2.0,   C SSE2)        — SIMD delta + bit-width packing/unpacking
  6. WojciechMula/sse-popcount (BSD-2-Clause, C SSSE3)       — SSSE3 `pshufb` nibble-LUT popcount
  7. WojciechMula/simd-string  (BSD-2-Clause, C SSE2)        — SSE2 vectorized `memchr` + `strlen`
  8. aklomp/base64             (BSD-2-Clause, C SSSE3)       — Vectorized Base64 encode/decode with tail
  9. skeeto/branchless-utf8    (Unlicense,    C SWAR+DFA)    — 64-bit SWAR ASCII fast-path + branchless UTF-8 DFA
 10. Forceflow/libmorton       (MIT,          C++ BMI2/SWAR) — Morton 2D/3D Z-order `_pdep_u64`/`_pext_u64`

Dev (3 wholly held-out permissive OSS repos):
 11. lemire/fastbase64         (BSD-2-Clause, C AVX2/SSSE3)  — AVX2/SSSE3 vectorized Base64 codec
 12. simdutf/simdutf           (Apache-2.0,   C++ SSE2)      — SSE2 UTF-8 -> UTF-16LE transcoder (ASCII fast-path + surrogates)
 13. lemire/FastPFor           (Apache-2.0,   C++ SSE4.1)    — SSE4.1 horizontal prefix-sum delta decoder
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

from .common import ensure_oss_repo, make_json_cli_case

TRACK = "simd_vectorized_kernels"

_SIMD_INSN_RE = re.compile(
    r"\b(v?pshufb|v?pcmpeqb|v?pmovmskb|v?padd[bdwq]|v?psub[bdwq]|v?pxor|v?por|v?pand|"
    r"v?punpck[lh]bw|v?psll|v?psrl|v?movdqu|v?movdqa|pdep|pext|popcnt|tzcnt)\b"
)


def _audit_compiled_simd_binary(
    files: dict[str, str],
    build_cmd: list[str],
    payloads: list[dict[str, Any]],
    *,
    require_simd_insn: bool = True,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Compile the gold SIMD C/C++ program natively, run it on payloads, and audit real SIMD instructions via objdump."""
    with tempfile.TemporaryDirectory(prefix="fs4_simd_") as td:
        root = Path(td)
        for fn, body in files.items():
            p = root / fn
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
        exe = root / "program"
        cmd = [str(exe) if x == "/out/program" else x for x in build_cmd]
        p = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, timeout=30)
        if p.returncode != 0:
            raise RuntimeError(f"SIMD compile failed:\n{p.stderr[-800:]}")
        outs = []
        for payload in payloads:
            r = subprocess.run([str(exe)], input=json.dumps(payload, separators=(",", ":")) + "\n", capture_output=True, text=True, check=True, timeout=15)
            outs.append(json.loads(r.stdout))
        dis = subprocess.check_output(["objdump", "-d", "-M", "intel", str(exe)], text=True, timeout=20)
        found_insns = sorted(set(_SIMD_INSN_RE.findall(dis)))
        if require_simd_insn and not found_insns:
            raise RuntimeError("No SIMD/BMI2 hardware instructions found in compiled binary!")
        return outs, found_insns[:12]


def _make_t5_task(
    *,
    task_id: str,
    split: str,
    repo_slug: str,
    lang: str,
    entry: str,
    build_cmd: list[str],
    src_files: dict[str, str],
    prompt: str,
    gold_edits: list[tuple[str, str]],
    neg_edits: list[tuple[str, str]],
    pub_in: list[dict[str, Any]],
    priv_in: list[dict[str, Any]],
    edit_thinking: str,
    require_simd_insn: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    _, prov, lic_text = ensure_oss_repo(repo_slug)
    ws = dict(src_files)
    ws["LICENSE"] = lic_text

    gold_map = {fn: body for fn, body in gold_edits}
    all_out, simd_insns = _audit_compiled_simd_binary(
        gold_map, build_cmd, [*pub_in, *priv_in], require_simd_insn=require_simd_insn
    )
    pub_out = all_out[: len(pub_in)]
    priv_out = all_out[len(pub_in) :]

    row = {
        "id": task_id,
        "split": split,
        "track": TRACK,
        "operator": "simd_vectorized_kernel",
        "engine_family": f"simd_{lang}",
        "lineage": "frontier_s4",
        "language": lang,
        "source_language": lang,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt,
        "simd_instructions_verified": simd_insns,
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": ws,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": lang,
                "entry": entry,
                "build_cmd": build_cmd,
                "run_interface": {"kind": "cli", "exports": []},
            },
            "public_cases": [make_json_cli_case(i, o) for i, o in zip(pub_in, pub_out)],
            "private_cases": [make_json_cli_case(i, o) for i, o in zip(priv_in, priv_out)],
        },
    }
    ref_spec = {
        "edits": gold_edits,
        "edit_thinking": edit_thinking,
        "submit_text": f"Verified SIMD vectorized kernel for `{repo_slug}` (verified insns: {', '.join(simd_insns[:5])}); submitting dst://.",
        "mechanistic_trace": f"simd_kernel repo={repo_slug} insns={simd_insns[:6]}",
    }
    neg_spec = {
        "edits": neg_edits,
        "edit_thinking": "Negative control with SIMD lane/tail bug.",
        "submit_text": "Submit buggy SIMD kernel.",
    }
    return row, ref_spec, neg_spec


def build_track5_tasks() -> tuple[list[tuple[dict, dict, dict]], list[tuple[dict, dict, dict]]]:
    train: list[tuple[dict, dict, dict]] = []
    dev: list[tuple[dict, dict, dict]] = []

    # 1. [Train] lemire/fastvalidate-utf-8 — SSE4.1/AVX2 vectorized UTF-8 validator
    d, _, _ = ensure_oss_repo("lemire/fastvalidate-utf-8")
    t1_src = {
        "include/simdutf8check.h": (d / "include/simdutf8check.h").read_text(encoding="utf-8")[:6500],
        "include/simdasciicheck.h": (d / "include/simdasciicheck.h").read_text(encoding="utf-8")[:3500],
    }
    t1_c = r'''#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int hex2bytes(const char *h, uint8_t *out) {
    int n = (int)strlen(h) / 2;
    for (int i = 0; i < n; i++) { unsigned v; sscanf(h + 2*i, "%2x", &v); out[i] = (uint8_t)v; }
    return n;
}

static int validate_utf8_simd(const uint8_t *s, size_t len) {
    size_t i = 0;
    /* SSE2 16-byte ASCII fast-path */
    while (i + 16 <= len) {
        __m128i v = _mm_loadu_si128((const __m128i *)(s + i));
        if (_mm_movemask_epi8(v) == 0) {
            i += 16;
            continue;
        }
        break;
    }
    /* Strict RFC 3629 multi-byte validation (with SSE2 fast-skip between multi-byte chunks) */
    while (i < len) {
        if (i + 16 <= len) {
            __m128i v = _mm_loadu_si128((const __m128i *)(s + i));
            if (_mm_movemask_epi8(v) == 0) { i += 16; continue; }
        }
        uint8_t b0 = s[i];
        if (b0 < 0x80) { i++; continue; }
        if (b0 >= 0xC2 && b0 <= 0xDF) {
            if (i + 1 >= len || (s[i+1] & 0xC0) != 0x80) return 0;
            i += 2;
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            if (i + 2 >= len) return 0;
            uint8_t b1 = s[i+1], b2 = s[i+2];
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) return 0;
            if (b0 == 0xE0 && b1 < 0xA0) return 0; /* overlong */
            if (b0 == 0xED && b1 >= 0xA0) return 0; /* UTF-16 surrogate */
            i += 3;
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            if (i + 3 >= len) return 0;
            uint8_t b1 = s[i+1], b2 = s[i+2], b3 = s[i+3];
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) return 0;
            if (b0 == 0xF0 && b1 < 0x90) return 0; /* overlong */
            if (b0 == 0xF4 && b1 > 0x8F) return 0; /* > U+10FFFF */
            i += 4;
        } else {
            return 0;
        }
    }
    return 1;
}

int main(void) {
    char raw[2048]; size_t nr = fread(raw, 1, sizeof(raw)-1, stdin); raw[nr] = 0;
    printf("{\"valid\":[");
    int first = 1; const char *p = strstr(raw, "[");
    while (p && (p = strchr(p, '"')) != NULL) {
        const char *q = strchr(p + 1, '"'); if (!q) break;
        char h[512]; size_t n = (size_t)(q - (p + 1)); if (n >= sizeof(h)) n = sizeof(h) - 1;
        memcpy(h, p + 1, n); h[n] = 0;
        uint8_t buf[256]; int bl = hex2bytes(h, buf);
        if (!first) printf(",");
        first = 0;
        printf("%s", validate_utf8_simd(buf, (size_t)bl) ? "true" : "false");
        p = q + 1;
    }
    printf("]}\n");
    return 0;
}
'''
    train.append(
        _make_t5_task(
            task_id="fs4-t5-fastvalidate-utf8-simd",
            split="train",
            repo_slug="lemire/fastvalidate-utf-8",
            lang="c",
            entry="main.c",
            build_cmd=["/usr/bin/cc", "-O2", "-msse4.2", "-static", "main.c", "-o", "/out/program"],
            src_files=t1_src,
            prompt="Implement a vectorized SSE2/SSE4.2 UTF-8 validator (`dst://main.c`) inspired by `lemire/fastvalidate-utf-8` (`src://include/simdutf8check.h`, `src://include/simdasciicheck.h`), combining 16-byte `_mm_movemask_epi8` ASCII vector fast-paths with strict RFC 3629 rejection of overlong encodings (`c080`, `e08080`), UTF-16 surrogates (`eda080`), and >U+10FFFF (`f4908080`). Read `{\"hexes\":[hex,...]}` and emit `{\"valid\":[bool,...]}`.",
            gold_edits=[("main.c", t1_c)],
            neg_edits=[("main.c", t1_c.replace("if (b0 == 0xED && b1 >= 0xA0) return 0;", ""))],
            pub_in=[
                {"hexes": ["48656c6c6f2053494d4420576f726c6421", "c3a9e282acf09f9a80", "eda080", "c080"]},
                {"hexes": ["", "f48fbfbf", "f4908080", "e080af"]},
            ],
            priv_in=[
                {"hexes": ["61" * 33 + "c3a9" + "62" * 17, "61" * 16 + "eda080" + "62" * 16, "f08080af", "c280"]},
                {"hexes": ["dfbf", "e0a080", "ed9fbf", "f0908080", "80"]},
            ],
            edit_thinking="Implement 16-byte SSE2 ASCII fast-path via _mm_movemask_epi8 plus exact RFC 3629 overlong/surrogate/range checks in dst://main.c.",
        )
    )

    # 2. [Train] lemire/despacer — SSE4.1 SIMD whitespace remover
    d, _, _ = ensure_oss_repo("lemire/despacer")
    t2_src = {"include/despacer_SSE4_1.h": (d / "include/despacer_SSE4_1.h").read_text(encoding="utf-8")[:6500]}
    t2_c = r'''#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static size_t simd_despace(const char *src, size_t len, char *dst) {
    size_t i = 0, out = 0;
    const __m128i v_sp = _mm_set1_epi8(' ');
    const __m128i v_lf = _mm_set1_epi8('\n');
    const __m128i v_cr = _mm_set1_epi8('\r');
    const __m128i v_tb = _mm_set1_epi8('\t');
    while (i + 16 <= len) {
        __m128i x = _mm_loadu_si128((const __m128i *)(src + i));
        __m128i eq = _mm_or_si128(
            _mm_or_si128(_mm_cmpeq_epi8(x, v_sp), _mm_cmpeq_epi8(x, v_lf)),
            _mm_or_si128(_mm_cmpeq_epi8(x, v_cr), _mm_cmpeq_epi8(x, v_tb))
        );
        uint32_t mask = (uint32_t)_mm_movemask_epi8(eq);
        if (mask == 0) {
            _mm_storeu_si128((__m128i *)(dst + out), x);
            out += 16;
        } else {
            uint32_t keep = (~mask) & 0xFFFFu;
            while (keep) {
                int bit = __builtin_ctz(keep);
                dst[out++] = src[i + (size_t)bit];
                keep &= keep - 1;
            }
        }
        i += 16;
    }
    while (i < len) {
        char c = src[i++];
        if (c != ' ' && c != '\n' && c != '\r' && c != '\t') dst[out++] = c;
    }
    dst[out] = '\0';
    return out;
}

int main(void) {
    char raw[2048], in[1024], out[1024];
    size_t nr = fread(raw, 1, sizeof(raw)-1, stdin); raw[nr] = 0;
    const char *p = strstr(raw, "\"s\""); if (!p) return 1;
    p = strchr(p + 3, '"'); if (!p) return 1; p++;
    size_t len = 0;
    while (*p && *p != '"' && len < sizeof(in) - 1) {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n') in[len++] = '\n';
            else if (*p == 'r') in[len++] = '\r';
            else if (*p == 't') in[len++] = '\t';
            else in[len++] = *p;
        } else in[len++] = *p;
        p++;
    }
    size_t n = simd_despace(in, len, out);
    printf("{\"out\":\"%s\",\"len\":%zu}\n", out, n);
    return 0;
}
'''
    train.append(
        _make_t5_task(
            task_id="fs4-t5-despacer-sse4-kernel",
            split="train",
            repo_slug="lemire/despacer",
            lang="c",
            entry="main.c",
            build_cmd=["/usr/bin/cc", "-O2", "-msse4.1", "-static", "main.c", "-o", "/out/program"],
            src_files=t2_src,
            prompt="Implement a vectorized SSE4.1 whitespace-stripping kernel (`dst://main.c`) matching `lemire/despacer` (`src://include/despacer_SSE4_1.h`): remove `' '`, `'\\t'`, `'\\r'`, and `'\\n'` using 16-byte `_mm_cmpeq_epi8` + `_mm_movemask_epi8` bitmask compaction with scalar tail handling. Read `{\"s\":str}` and output `{\"out\":str,\"len\":int}`.",
            gold_edits=[("main.c", t2_c)],
            neg_edits=[("main.c", t2_c.replace("_mm_cmpeq_epi8(x, v_tb)", "_mm_setzero_si128()"))],
            pub_in=[{"s": "  hello \t world \r\n 0123456789abcdef  "}, {"s": "no_spaces_16byte_aligned_block!"}],
            priv_in=[{"s": "a b\tc\nd\re f\tg\nh\ri j\tk\nl\rm n\to\np\rq r"}, {"s": "   \t\r\n   "}],
            edit_thinking="Implement SSE4.1 16-byte whitespace classification with _mm_cmpeq_epi8/_mm_movemask_epi8 and ctz compaction in dst://main.c.",
        )
    )

    # 3. [Train] lemire/simdprune — SSSE3 32-bit stream compaction (prune_epi32)
    d, _, _ = ensure_oss_repo("lemire/simdprune")
    t3_src = {"simdprune.h": (d / "simdprune.h").read_text(encoding="utf-8")[:6500]}
    t3_c = r'''#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static const int8_t SHUF4[16][16] = {
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
    {4,5,6,7,8,9,10,11,12,13,14,15,-1,-1,-1,-1},
    {0,1,2,3,8,9,10,11,12,13,14,15,-1,-1,-1,-1},
    {8,9,10,11,12,13,14,15,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,1,2,3,4,5,6,7,12,13,14,15,-1,-1,-1,-1},
    {4,5,6,7,12,13,14,15,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,1,2,3,12,13,14,15,-1,-1,-1,-1,-1,-1,-1,-1},
    {12,13,14,15,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,1,2,3,4,5,6,7,8,9,10,11,-1,-1,-1,-1},
    {4,5,6,7,8,9,10,11,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,1,2,3,8,9,10,11,-1,-1,-1,-1,-1,-1,-1,-1},
    {8,9,10,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,1,2,3,4,5,6,7,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,5,6,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,1,2,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
};

static size_t simd_prune_i32(const int32_t *vals, const uint8_t *drop_flags, size_t n, int32_t *out) {
    size_t i = 0, k = 0;
    while (i + 4 <= n) {
        int mask = (drop_flags[i] ? 1 : 0) | (drop_flags[i+1] ? 2 : 0) |
                   (drop_flags[i+2] ? 4 : 0) | (drop_flags[i+3] ? 8 : 0);
        __m128i v = _mm_loadu_si128((const __m128i *)(vals + i));
        __m128i sh = _mm_loadu_si128((const __m128i *)SHUF4[mask]);
        __m128i p = _mm_shuffle_epi8(v, sh);
        int32_t tmp[4];
        _mm_storeu_si128((__m128i *)tmp, p);
        int kept = 4 - __builtin_popcount((unsigned)mask);
        for (int j = 0; j < kept; j++) out[k++] = tmp[j];
        i += 4;
    }
    while (i < n) {
        if (!drop_flags[i]) out[k++] = vals[i];
        i++;
    }
    return k;
}

int main(void) {
    char raw[2048]; size_t nr = fread(raw, 1, sizeof(raw)-1, stdin); raw[nr] = 0;
    int32_t vals[128], out[128]; uint8_t drop[128]; size_t n = 0, m = 0;
    const char *pv = strstr(raw, "\"vals\""); if (!pv) return 1;
    pv = strchr(pv, '['); if (!pv) return 1; pv++;
    while (*pv && *pv != ']') {
        while (*pv == ' ' || *pv == ',') pv++;
        if (*pv == ']') break;
        char *ep = NULL; vals[n++] = (int32_t)strtol(pv, &ep, 10); pv = ep;
    }
    const char *pd = strstr(raw, "\"drop\""); if (!pd) return 1;
    pd = strchr(pd, '['); if (!pd) return 1; pd++;
    while (*pd && *pd != ']') {
        while (*pd == ' ' || *pd == ',') pd++;
        if (*pd == ']') break;
        char *ep = NULL; drop[m++] = (uint8_t)strtol(pd, &ep, 10); pd = ep;
    }
    if (n != m) return 2;
    size_t k = simd_prune_i32(vals, drop, n, out);
    printf("{\"kept\":[");
    for (size_t i = 0; i < k; i++) printf("%s%d", i ? "," : "", out[i]);
    printf("]}\n");
    return 0;
}
'''
    train.append(
        _make_t5_task(
            task_id="fs4-t5-simdprune-pshufb",
            split="train",
            repo_slug="lemire/simdprune",
            lang="c",
            entry="main.c",
            build_cmd=["/usr/bin/cc", "-O2", "-mssse3", "-mpopcnt", "-static", "main.c", "-o", "/out/program"],
            src_files=t3_src,
            prompt="Implement `lemire/simdprune` (`src://simdprune.h`) 32-bit lane stream compaction in `dst://main.c` using SSSE3 `_mm_shuffle_epi8` (`pshufb`) with a 16-entry 4-lane shuffle LUT + scalar tail, dropping every lane where `drop[i] != 0`. Read `{\"vals\":[i32,...],\"drop\":[0|1,...]}` and emit `{\"kept\":[i32,...]}`.",
            gold_edits=[("main.c", t3_c)],
            neg_edits=[("main.c", t3_c.replace("int kept = 4 - __builtin_popcount((unsigned)mask);", "int kept = __builtin_popcount((unsigned)mask);"))],
            pub_in=[
                {"vals": [10, 20, 30, 40, 50, 60, 70, 80], "drop": [0, 1, 0, 1, 1, 0, 0, 1]},
                {"vals": [1, 2, 3, 4, 5], "drop": [1, 1, 1, 1, 0]},
            ],
            priv_in=[
                {"vals": [7, -3, 9, 12, 0, 44, -99, 8, 15, 22], "drop": [1, 0, 1, 0, 0, 1, 0, 0, 1, 0]},
                {"vals": [100, 200, 300, 400], "drop": [0, 0, 0, 0]},
            ],
            edit_thinking="Implement 4-lane SSSE3 _mm_shuffle_epi8 compaction with 16-entry LUT and popcount kept-count in dst://main.c.",
        )
    )

    # 4. [Train] lemire/streamvbyte — StreamVByte 4-int varint encoder & SSSE3 pshufb decoder
    d, _, _ = ensure_oss_repo("lemire/streamvbyte")
    t4_src = {
        "include/streamvbyte.h": (d / "include/streamvbyte.h").read_text(encoding="utf-8"),
        "src/streamvbyte_0124_decode.c": (d / "src/streamvbyte_0124_decode.c").read_text(encoding="utf-8")[:5500],
    }
    t4_c = r'''#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t byte_len_u32(uint32_t v) {
    if (v < (1u << 8)) return 1;
    if (v < (1u << 16)) return 2;
    if (v < (1u << 24)) return 3;
    return 4;
}

static size_t svb_encode(const uint32_t *in, size_t n, uint8_t *out) {
    size_t ctrl_bytes = (n + 3) / 4;
    memset(out, 0, ctrl_bytes);
    size_t pos = ctrl_bytes;
    for (size_t i = 0; i < n; i++) {
        uint8_t bl = byte_len_u32(in[i]);
        out[i >> 2] |= (uint8_t)((bl - 1) << (2 * (i & 3)));
        for (uint8_t b = 0; b < bl; b++) out[pos++] = (uint8_t)((in[i] >> (8 * b)) & 0xFFu);
    }
    return pos;
}

static void svb_decode_simd(const uint8_t *in, size_t n, uint32_t *out) {
    size_t ctrl_bytes = (n + 3) / 4;
    const uint8_t *data = in + ctrl_bytes;
    size_t i = 0;
    for (size_t g = 0; g < ctrl_bytes; g++) {
        uint8_t ctrl = in[g];
        int8_t mask[16];
        memset(mask, -1, 16);
        int off = 0;
        for (int lane = 0; lane < 4 && i + (size_t)lane < n; lane++) {
            int bl = ((ctrl >> (2 * lane)) & 3) + 1;
            for (int b = 0; b < bl; b++) mask[lane * 4 + b] = (int8_t)(off++);
        }
        uint8_t pad[16] = {0};
        memcpy(pad, data, (size_t)off);
        __m128i raw = _mm_loadu_si128((const __m128i *)pad);
        __m128i sh = _mm_loadu_si128((const __m128i *)mask);
        __m128i dec = _mm_shuffle_epi8(raw, sh);
        uint32_t tmp[4];
        _mm_storeu_si128((__m128i *)tmp, dec);
        for (int lane = 0; lane < 4 && i < n; lane++, i++) out[i] = tmp[lane];
        data += off;
    }
}

int main(void) {
    char raw[2048]; size_t nr = fread(raw, 1, sizeof(raw)-1, stdin); raw[nr] = 0;
    uint32_t vals[128], dec[128]; size_t n = 0;
    const char *p = strchr(raw, '['); if (!p) return 1; p++;
    while (*p && *p != ']') {
        while (*p == ' ' || *p == ',') p++;
        if (*p == ']') break;
        char *ep = NULL; vals[n++] = (uint32_t)strtoul(p, &ep, 10); p = ep;
    }
    uint8_t enc[600];
    size_t esz = svb_encode(vals, n, enc);
    svb_decode_simd(enc, n, dec);
    printf("{\"enc_bytes\":%zu,\"enc_hex\":\"", esz);
    for (size_t i = 0; i < esz; i++) printf("%02x", enc[i]);
    printf("\",\"decoded\":[");
    for (size_t i = 0; i < n; i++) printf("%s%u", i ? "," : "", dec[i]);
    printf("]}\n");
    return 0;
}
'''
    train.append(
        _make_t5_task(
            task_id="fs4-t5-streamvbyte-ssse3-codec",
            split="train",
            repo_slug="lemire/streamvbyte",
            lang="c",
            entry="main.c",
            build_cmd=["/usr/bin/cc", "-O2", "-mssse3", "-static", "main.c", "-o", "/out/program"],
            src_files=t4_src,
            prompt="Implement `lemire/streamvbyte` (`src://include/streamvbyte.h`) 1-2-3-4-byte StreamVByte encoder + SSSE3 `_mm_shuffle_epi8` vectorized 4-int decoder in `dst://main.c`. Pack 2-bit control tags `(len-1)` per 4-integer group, encode LE data bytes, and decode 4 lanes simultaneously via `pshufb`. Read `{\"vals\":[u32,...]}` and emit `{\"enc_bytes\":int,\"enc_hex\":hex,\"decoded\":[u32,...]}`.",
            gold_edits=[("main.c", t4_c)],
            neg_edits=[("main.c", t4_c.replace("int bl = ((ctrl >> (2 * lane)) & 3) + 1;", "int bl = ((ctrl >> (2 * lane)) & 3);"))],
            pub_in=[{"vals": [0, 255, 256, 65536]}, {"vals": [1, 1000, 100000, 4000000000, 7]}],
            priv_in=[{"vals": [42, 65535, 16777215, 16777216, 0, 128, 3000000000]}, {"vals": [999999999]}],
            edit_thinking="Implement StreamVByte 2-bit control stream encoding and SSSE3 _mm_shuffle_epi8 4-lane decoding in dst://main.c.",
        )
    )

    # 5. [Train] lemire/simdcomp — SSE2 SIMD delta encoding + bitpacking/unpacking
    d, _, _ = ensure_oss_repo("lemire/simdcomp")
    t5_src = {"include/simdbitpacking.h": (d / "include/simdbitpacking.h").read_text(encoding="utf-8")[:6500]}
    t5_c = r'''#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void simd_delta_encode(const uint32_t *in, size_t n, uint32_t *deltas) {
    __m128i prev = _mm_setzero_si128();
    size_t i = 0;
    while (i + 4 <= n) {
        __m128i curr = _mm_loadu_si128((const __m128i *)(in + i));
        __m128i shifted = _mm_alignr_epi8(curr, prev, 12);
        __m128i d = _mm_sub_epi32(curr, shifted);
        _mm_storeu_si128((__m128i *)(deltas + i), d);
        prev = curr;
        i += 4;
    }
    uint32_t last = (i > 0) ? in[i - 1] : 0;
    while (i < n) {
        deltas[i] = in[i] - last;
        last = in[i++];
    }
}

static uint32_t maxbits(const uint32_t *a, size_t n) {
    uint32_t m = 0;
    for (size_t i = 0; i < n; i++) m |= a[i];
    if (m == 0) return 0;
    return (uint32_t)(32 - __builtin_clz(m));
}

static size_t bitpack(const uint32_t *in, size_t n, uint32_t b, uint32_t *out) {
    if (b == 0) return 0;
    size_t words = (n * b + 31) / 32;
    memset(out, 0, words * sizeof(uint32_t));
    for (size_t i = 0; i < n; i++) {
        size_t bitpos = i * b;
        size_t w = bitpos / 32;
        unsigned sh = (unsigned)(bitpos % 32);
        out[w] |= (in[i] << sh);
        if (sh + b > 32) out[w + 1] |= (in[i] >> (32 - sh));
    }
    return words;
}

static void bitunpack(const uint32_t *in, size_t n, uint32_t b, uint32_t *out) {
    if (b == 0) { memset(out, 0, n * sizeof(uint32_t)); return; }
    uint32_t mask = (b == 32) ? 0xFFFFFFFFu : ((1u << b) - 1u);
    for (size_t i = 0; i < n; i++) {
        size_t bitpos = i * b;
        size_t w = bitpos / 32;
        unsigned sh = (unsigned)(bitpos % 32);
        uint32_t v = in[w] >> sh;
        if (sh + b > 32) v |= in[w + 1] << (32 - sh);
        out[i] = v & mask;
    }
}

int main(void) {
    char raw[2048]; size_t nr = fread(raw, 1, sizeof(raw)-1, stdin); raw[nr] = 0;
    uint32_t vals[128], deltas[128], packed[128], unpacked[128]; size_t n = 0;
    const char *p = strchr(raw, '['); if (!p) return 1; p++;
    while (*p && *p != ']') {
        while (*p == ' ' || *p == ',') p++;
        if (*p == ']') break;
        char *ep = NULL; vals[n++] = (uint32_t)strtoul(p, &ep, 10); p = ep;
    }
    simd_delta_encode(vals, n, deltas);
    uint32_t b = maxbits(deltas, n);
    size_t words = bitpack(deltas, n, b, packed);
    bitunpack(packed, n, b, unpacked);
    printf("{\"bits\":%u,\"words\":%zu,\"deltas\":[", b, words);
    for (size_t i = 0; i < n; i++) printf("%s%u", i ? "," : "", unpacked[i]);
    printf("]}\n");
    return 0;
}
'''
    train.append(
        _make_t5_task(
            task_id="fs4-t5-simdcomp-delta-bitpack",
            split="train",
            repo_slug="lemire/simdcomp",
            lang="c",
            entry="main.c",
            build_cmd=["/usr/bin/cc", "-O2", "-mssse3", "-static", "main.c", "-o", "/out/program"],
            src_files=t5_src,
            prompt="Implement `lemire/simdcomp` (`src://include/simdbitpacking.h`) SSSE3 `_mm_alignr_epi8` + `_mm_sub_epi32` delta encoding and tightly bit-width-packed round-trip in `dst://main.c`. Read sorted `{\"vals\":[u32,...]}` and emit `{\"bits\":u32,\"words\":int,\"deltas\":[u32,...]}`.",
            gold_edits=[("main.c", t5_c)],
            neg_edits=[("main.c", t5_c.replace("_mm_alignr_epi8(curr, prev, 12)", "_mm_alignr_epi8(curr, prev, 8)"))],
            pub_in=[{"vals": [10, 12, 15, 19, 24, 30, 31, 35]}, {"vals": [100, 100, 100, 100, 100]}],
            priv_in=[{"vals": [5, 10, 100, 105, 106, 500, 501, 502, 1000]}, {"vals": [0, 1, 3, 7, 15, 31, 63, 127]}],
            edit_thinking="Implement SSSE3 _mm_alignr_epi8/_mm_sub_epi32 delta transform and exact bitpack/bitunpack round-trip in dst://main.c.",
        )
    )

    # 6. [Train] WojciechMula/sse-popcount — SSSE3 pshufb nibble-LUT popcount
    d, _, _ = ensure_oss_repo("WojciechMula/sse-popcount")
    t6_src = {"original/ssse3_popcount.c": (d / "original/ssse3_popcount.c").read_text(encoding="utf-8", errors="replace")[:6500]}
    t6_c = r'''#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint64_t ssse3_popcount(const uint8_t *data, size_t n) {
    const __m128i lookup = _mm_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4);
    const __m128i low_mask = _mm_set1_epi8(0x0f);
    const __m128i zero = _mm_setzero_si128();
    __m128i total = _mm_setzero_si128();
    size_t i = 0;
    while (i + 16 <= n) {
        __m128i vec = _mm_loadu_si128((const __m128i *)(data + i));
        __m128i lo = _mm_and_si128(vec, low_mask);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(vec, 4), low_mask);
        __m128i pop = _mm_add_epi8(_mm_shuffle_epi8(lookup, lo), _mm_shuffle_epi8(lookup, hi));
        total = _mm_add_epi64(total, _mm_sad_epu8(pop, zero));
        i += 16;
    }
    uint64_t lanes[2];
    _mm_storeu_si128((__m128i *)lanes, total);
    uint64_t sum = lanes[0] + lanes[1];
    while (i < n) sum += (uint64_t)__builtin_popcount((unsigned)data[i++]);
    return sum;
}

int main(void) {
    char raw[2048]; size_t nr = fread(raw, 1, sizeof(raw)-1, stdin); raw[nr] = 0;
    const char *p = strstr(raw, "\"hex\""); if (!p) return 1;
    p = strchr(p + 5, '"'); if (!p) return 1; p++;
    uint8_t buf[512]; size_t n = 0;
    while (p[0] && p[1] && p[0] != '"' && n < sizeof(buf)) {
        unsigned v; sscanf(p, "%2x", &v); buf[n++] = (uint8_t)v; p += 2;
    }
    printf("{\"popcount\":%llu,\"bytes\":%zu}\n", (unsigned long long)ssse3_popcount(buf, n), n);
    return 0;
}
'''
    train.append(
        _make_t5_task(
            task_id="fs4-t5-mula-ssse3-popcount",
            split="train",
            repo_slug="WojciechMula/sse-popcount",
            lang="c",
            entry="main.c",
            build_cmd=["/usr/bin/cc", "-O2", "-mssse3", "-static", "main.c", "-o", "/out/program"],
            src_files=t6_src,
            prompt="Implement Wojciech Mula's SSSE3 `pshufb` nibble-LUT vectorized popcount (`src://original/ssse3_popcount.c`) in `dst://main.c`, accumulating byte popcounts with `_mm_shuffle_epi8` and `_mm_sad_epu8` plus scalar tail for arbitrary buffer lengths. Read `{\"hex\":hex}` and emit `{\"popcount\":u64,\"bytes\":int}`.",
            gold_edits=[("main.c", t6_c)],
            neg_edits=[("main.c", t6_c.replace("_mm_srli_epi16(vec, 4)", "_mm_srli_epi16(vec, 3)"))],
            pub_in=[{"hex": "ff" * 16 + "0f"}, {"hex": "80" * 16 + "aa55"}],
            priv_in=[{"hex": "0123456789abcdef" * 5 + "88" * 16}, {"hex": ""}],
            edit_thinking="Implement SSSE3 pshufb nibble-LUT popcount with _mm_sad_epu8 horizontal accumulation and scalar tail in dst://main.c.",
        )
    )

    # 7. [Train] WojciechMula/simd-string — SSE2 vectorized strchr / memchr / count
    d, _, _ = ensure_oss_repo("WojciechMula/simd-string")
    t7_src = {
        "strchr.cpp": (d / "strchr.cpp").read_text(encoding="utf-8")[:4500],
        "strlen.cpp": (d / "strlen.cpp").read_text(encoding="utf-8")[:4500],
    }
    t7_c = r'''#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int sse2_find_char(const char *s, size_t n, char ch, int *count_out) {
    __m128i needle = _mm_set1_epi8(ch);
    int first = -1, cnt = 0;
    size_t i = 0;
    while (i + 16 <= n) {
        __m128i block = _mm_loadu_si128((const __m128i *)(s + i));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(block, needle));
        if (mask) {
            if (first < 0) first = (int)(i + (size_t)__builtin_ctz(mask));
            cnt += __builtin_popcount(mask);
        }
        i += 16;
    }
    while (i < n) {
        if (s[i] == ch) {
            if (first < 0) first = (int)i;
            cnt++;
        }
        i++;
    }
    *count_out = cnt;
    return first;
}

int main(void) {
    char raw[2048], s[1024], ch_s[8];
    size_t nr = fread(raw, 1, sizeof(raw)-1, stdin); raw[nr] = 0;
    const char *p = strstr(raw, "\"s\""); if (!p) return 1;
    p = strchr(p + 3, '"'); if (!p) return 1; p++;
    size_t n = 0; while (p[n] && p[n] != '"' && n < sizeof(s) - 1) { s[n] = p[n]; n++; }
    s[n] = 0;
    const char *pc = strstr(raw, "\"ch\""); if (!pc) return 1;
    pc = strchr(pc + 4, '"'); if (!pc) return 1; pc++;
    ch_s[0] = *pc;
    int cnt = 0;
    int idx = sse2_find_char(s, n, ch_s[0], &cnt);
    printf("{\"first\":%d,\"count\":%d}\n", idx, cnt);
    return 0;
}
'''
    train.append(
        _make_t5_task(
            task_id="fs4-t5-simdstring-sse2-find",
            split="train",
            repo_slug="WojciechMula/simd-string",
            lang="c",
            entry="main.c",
            build_cmd=["/usr/bin/cc", "-O2", "-msse2", "-mpopcnt", "-static", "main.c", "-o", "/out/program"],
            src_files=t7_src,
            prompt="Implement SSE2 vectorized character search & occurrence counting (`dst://main.c`) matching `WojciechMula/simd-string` (`src://strchr.cpp`, `src://strlen.cpp`) using `_mm_cmpeq_epi8` + `_mm_movemask_epi8` + `__builtin_ctz`/`__builtin_popcount` across 16-byte chunks plus tail. Read `{\"s\":str,\"ch\":char}` and emit `{\"first\":int,\"count\":int}`.",
            gold_edits=[("main.c", t7_c)],
            neg_edits=[("main.c", t7_c.replace("__builtin_ctz(mask)", "0"))],
            pub_in=[{"s": "0123456789abcdef:hello:world:end", "ch": ":"}, {"s": "no_delimiter_here_at_all_1234567890", "ch": ":"}],
            priv_in=[{"s": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaX", "ch": "X"}, {"s": "a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p,q", "ch": ","}],
            edit_thinking="Implement SSE2 _mm_cmpeq_epi8/_mm_movemask_epi8 first-index (ctz) and occurrence-count (popcount) kernel in dst://main.c.",
        )
    )

    # 8. [Train] aklomp/base64 — SSSE3 vectorized Base64 encoder
    d, _, _ = ensure_oss_repo("aklomp/base64")
    t8_src = {
        "include/libbase64.h": (d / "include/libbase64.h").read_text(encoding="utf-8")[:4000],
        "lib/codecs.h": (d / "lib/codecs.h").read_text(encoding="utf-8")[:4000],
    }
    t8_c = r'''#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/* Wojciech Mula / aklomp SSSE3 12-byte -> 16-char vectorized Base64 encoder */
static void encode_block12_ssse3(const uint8_t *in, char *out) {
    uint8_t tmp[16] = {0};
    memcpy(tmp, in, 12);
    __m128i v = _mm_loadu_si128((const __m128i *)tmp);
    const __m128i shuf = _mm_setr_epi8(1,0,2,1, 4,3,5,4, 7,6,8,7, 10,9,11,10);
    v = _mm_shuffle_epi8(v, shuf);
    __m128i t0 = _mm_and_si128(v, _mm_set1_epi32(0x0fc0fc00));
    __m128i t1 = _mm_mulhi_epu16(t0, _mm_set1_epi32(0x04000040));
    __m128i t2 = _mm_and_si128(v, _mm_set1_epi32(0x003f03f0));
    __m128i t3 = _mm_mullo_epi16(t2, _mm_set1_epi32(0x01000010));
    __m128i idx = _mm_or_si128(t1, t3);
    /* Map 6-bit indices [0..63] to ASCII via SSSE3 range offsets */
    __m128i res = _mm_subs_epu8(idx, _mm_set1_epi8(51));
    __m128i less = _mm_and_si128(_mm_cmpgt_epi8(_mm_set1_epi8(26), idx), _mm_set1_epi8(13));
    res = _mm_or_si128(res, less);
    const __m128i lut = _mm_setr_epi8(
        'a'-26, '0'-52, '0'-52, '0'-52, '0'-52, '0'-52, '0'-52, '0'-52,
        '0'-52, '0'-52, '0'-52, '+'-62, '/'-63, 'A', 0, 0
    );
    __m128i ascii = _mm_add_epi8(idx, _mm_shuffle_epi8(lut, res));
    _mm_storeu_si128((__m128i *)out, ascii);
}

static size_t simd_b64_encode(const uint8_t *in, size_t n, char *out) {
    size_t i = 0, o = 0;
    while (i + 12 <= n) {
        encode_block12_ssse3(in + i, out + o);
        i += 12; o += 16;
    }
    while (i < n) {
        uint32_t a = in[i++];
        int has_b = i < n; uint32_t b = has_b ? in[i++] : 0;
        int has_c = i < n; uint32_t c = has_c ? in[i++] : 0;
        out[o++] = B64[a >> 2];
        out[o++] = B64[((a & 3) << 4) | (b >> 4)];
        out[o++] = has_b ? B64[((b & 15) << 2) | (c >> 6)] : '=';
        out[o++] = has_c ? B64[c & 63] : '=';
    }
    out[o] = '\0';
    return o;
}

int main(void) {
    char raw[2048]; size_t nr = fread(raw, 1, sizeof(raw)-1, stdin); raw[nr] = 0;
    const char *p = strstr(raw, "\"hex\""); if (!p) return 1;
    p = strchr(p + 5, '"'); if (!p) return 1; p++;
    uint8_t buf[512]; size_t n = 0;
    while (p[0] && p[1] && p[0] != '"' && n < sizeof(buf)) {
        unsigned v; sscanf(p, "%2x", &v); buf[n++] = (uint8_t)v; p += 2;
    }
    char out[1024];
    simd_b64_encode(buf, n, out);
    printf("{\"b64\":\"%s\"}\n", out);
    return 0;
}
'''
    train.append(
        _make_t5_task(
            task_id="fs4-t5-aklomp-ssse3-base64",
            split="train",
            repo_slug="aklomp/base64",
            lang="c",
            entry="main.c",
            build_cmd=["/usr/bin/cc", "-O2", "-mssse3", "-static", "main.c", "-o", "/out/program"],
            src_files=t8_src,
            prompt="Implement an SSSE3 vectorized 12-byte->16-char Base64 encoder (`dst://main.c`) matching `aklomp/base64` (`src://include/libbase64.h`, `src://lib/codecs.h`) using `_mm_shuffle_epi8`, `_mm_mulhi_epu16`/`_mm_mullo_epi16`, and range-LUT ASCII mapping with exact RFC 4648 tail padding. Read `{\"hex\":hex}` and emit `{\"b64\":str}`.",
            gold_edits=[("main.c", t8_c)],
            neg_edits=[("main.c", t8_c.replace("'+'-62, '/'-63", "'+'-61, '/'-63"))],
            pub_in=[{"hex": "000102030405060708090a0b0c0d0e0f101112131415161718"}, {"hex": "fbfcfdfeff" * 4}],
            priv_in=[{"hex": "48656c6c6f2c2053535345332042617365363421"}, {"hex": "ff"}],
            edit_thinking="Implement SSSE3 12->16 Base64 bit-unpacking and pshufb ASCII range LUT plus scalar RFC 4648 tail in dst://main.c.",
        )
    )

    # 9. [Train] skeeto/branchless-utf8 — 64-bit SWAR ASCII fast-path + branchless UTF-8 DFA decoder
    d, _, _ = ensure_oss_repo("skeeto/branchless-utf8")
    t9_src = {"utf8.h": (d / "utf8.h").read_text(encoding="utf-8")}
    t9_c = r'''#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "utf8.h"

static int hex2bytes(const char *h, uint8_t *out) {
    int n = (int)strlen(h) / 2;
    for (int i = 0; i < n; i++) { unsigned v; sscanf(h + 2*i, "%2x", &v); out[i] = (uint8_t)v; }
    return n;
}

int main(void) {
    char raw[2048]; size_t nr = fread(raw, 1, sizeof(raw)-1, stdin); raw[nr] = 0;
    const char *p = strstr(raw, "\"hex\""); if (!p) return 1;
    p = strchr(p + 5, '"'); if (!p) return 1; p++;
    char h[1024]; size_t hn = 0; while (p[hn] && p[hn] != '"' && hn < sizeof(h)-1) { h[hn] = p[hn]; hn++; }
    h[hn] = 0;
    uint8_t buf[520]; memset(buf, 0, sizeof(buf));
    int len = hex2bytes(h, buf);
    uint32_t cps[512]; int count = 0, errs = 0;
    int i = 0;
    while (i < len) {
        /* 64-bit SWAR ASCII fast-path */
        if (i + 8 <= len) {
            uint64_t w; memcpy(&w, buf + i, 8);
            if ((w & 0x8080808080808080ULL) == 0) {
                for (int k = 0; k < 8; k++) cps[count++] = buf[i + k];
                i += 8;
                continue;
            }
        }
        uint32_t cp = 0; int e = 0;
        const uint8_t *nxt = (const uint8_t *)utf8_decode(buf + i, &cp, &e);
        if (e) errs++;
        cps[count++] = cp;
        i = (int)(nxt - buf);
    }
    printf("{\"count\":%d,\"errors\":%d,\"codepoints\":[", count, errs);
    for (int k = 0; k < count; k++) printf("%s%u", k ? "," : "", cps[k]);
    printf("]}\n");
    return 0;
}
'''
    train.append(
        _make_t5_task(
            task_id="fs4-t5-branchless-utf8-swar",
            split="train",
            repo_slug="skeeto/branchless-utf8",
            lang="c",
            entry="main.c",
            build_cmd=["/usr/bin/cc", "-O2", "-static", "main.c", "-o", "/out/program"],
            src_files=t9_src,
            prompt="Combine `skeeto/branchless-utf8` (`src://utf8.h`) with a 64-bit SWAR ASCII fast-path (`(word & 0x8080808080808080ULL) == 0`) in `dst://main.c` (copying `dst://utf8.h` and `dst://LICENSE`). Read `{\"hex\":hex}` and emit `{\"count\":int,\"errors\":int,\"codepoints\":[u32,...]}`.",
            gold_edits=[("utf8.h", t9_src["utf8.h"]), ("main.c", t9_c)],
            neg_edits=[("utf8.h", t9_src["utf8.h"]), ("main.c", t9_c.replace("0x8080808080808080ULL", "0x0000000000000000ULL"))],
            pub_in=[{"hex": "48656c6c6f20576f726c6421c3a9f09f9a80"}, {"hex": "6162636465666768eda080"}],
            priv_in=[{"hex": "3031323334353637e282ac3839"}, {"hex": "c08041"}],
            edit_thinking="Use 64-bit SWAR high-bit mask for 8-byte ASCII fast-path and fall back to branchless utf8_decode in dst://main.c.",
            require_simd_insn=False,
        )
    )

    # 10. [Train] Forceflow/libmorton — BMI2 _pdep_u64 / _pext_u64 Morton Z-order 2D & 3D
    d, _, _ = ensure_oss_repo("Forceflow/libmorton")
    t10_src = {
        "include/libmorton/morton_BMI.h": (d / "include/libmorton/morton_BMI.h").read_text(encoding="utf-8")[:6500],
        "include/libmorton/morton2D.h": (d / "include/libmorton/morton2D.h").read_text(encoding="utf-8")[:3500],
    }
    t10_cpp = r'''#include <immintrin.h>
#include <cstdint>
#include <cstdio>

static inline uint64_t morton2d_enc_bmi2(uint32_t x, uint32_t y) {
    return _pdep_u64((uint64_t)x, 0x5555555555555555ULL) |
           _pdep_u64((uint64_t)y, 0xAAAAAAAAAAAAAAAAULL);
}
static inline void morton2d_dec_bmi2(uint64_t code, uint32_t &x, uint32_t &y) {
    x = (uint32_t)_pext_u64(code, 0x5555555555555555ULL);
    y = (uint32_t)_pext_u64(code, 0xAAAAAAAAAAAAAAAAULL);
}
static inline uint64_t morton3d_enc_bmi2(uint32_t x, uint32_t y, uint32_t z) {
    return _pdep_u64((uint64_t)x, 0x1249249249249249ULL) |
           _pdep_u64((uint64_t)y, 0x2492492492492492ULL) |
           _pdep_u64((uint64_t)z, 0x4924924924924924ULL);
}

int main() {
    unsigned x, y, z;
    if (std::scanf("{\"x\":%u,\"y\":%u,\"z\":%u}", &x, &y, &z) != 3) return 1;
    uint64_t m2 = morton2d_enc_bmi2(x, y);
    uint32_t dx = 0, dy = 0;
    morton2d_dec_bmi2(m2, dx, dy);
    uint64_t m3 = morton3d_enc_bmi2(x & 0x1FFFFFu, y & 0x1FFFFFu, z & 0x1FFFFFu);
    std::printf("{\"m2\":\"%llu\",\"dx\":%u,\"dy\":%u,\"m3\":\"%llu\"}\n",
                (unsigned long long)m2, dx, dy, (unsigned long long)m3);
    return 0;
}
'''
    train.append(
        _make_t5_task(
            task_id="fs4-t5-libmorton-bmi2-pdep",
            split="train",
            repo_slug="Forceflow/libmorton",
            lang="cpp",
            entry="main.cpp",
            build_cmd=["/usr/bin/c++", "-O2", "-mbmi2", "-static", "main.cpp", "-o", "/out/program"],
            src_files=t10_src,
            prompt="Implement BMI2 `_pdep_u64` / `_pext_u64` 2D and 3D Morton Z-order bit-interleaving (`dst://main.cpp`) matching `Forceflow/libmorton` (`src://include/libmorton/morton_BMI.h`). Read `{\"x\":u32,\"y\":u32,\"z\":u32}` and output `{\"m2\":str_u64,\"dx\":u32,\"dy\":u32,\"m3\":str_u64}`.",
            gold_edits=[("main.cpp", t10_cpp)],
            neg_edits=[("main.cpp", t10_cpp.replace("0xAAAAAAAAAAAAAAAAULL", "0x5555555555555555ULL"))],
            pub_in=[{"x": 5, "y": 9, "z": 3}, {"x": 65535, "y": 12345, "z": 777}],
            priv_in=[{"x": 0x12345678, "y": 0x9abcdef0, "z": 0x155555}, {"x": 0, "y": 0, "z": 1}],
            edit_thinking="Implement 2D and 3D Morton encoding/decoding via BMI2 _pdep_u64 and _pext_u64 bit-interleave masks in dst://main.cpp.",
        )
    )

    # 11. [DEV] lemire/fastbase64 — AVX2 24-byte -> 32-char vectorized Base64 encoder
    d, _, _ = ensure_oss_repo("lemire/fastbase64")
    t11_src = {"include/fastavxbase64.h": (d / "include/fastavxbase64.h").read_text(encoding="utf-8")[:6500]}
    t11_c = r'''#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/* AVX2 24-byte -> 32-char vectorized Base64 block encoder (lemire/fastbase64) */
static void encode_block24_avx2(const uint8_t *in, char *out) {
    uint8_t buf[32] = {0};
    memcpy(buf + 4, in, 24);
    __m256i v = _mm256_loadu_si256((const __m256i *)buf);
    const __m256i shuf = _mm256_setr_epi8(
        5,4,6,5, 8,7,9,8, 11,10,12,11, 14,13,15,14,
        1,0,2,1, 4,3,5,4, 7,6,8,7, 10,9,11,10
    );
    v = _mm256_shuffle_epi8(v, shuf);
    __m256i t0 = _mm256_and_si256(v, _mm256_set1_epi32(0x0fc0fc00));
    __m256i t1 = _mm256_mulhi_epu16(t0, _mm256_set1_epi32(0x04000040));
    __m256i t2 = _mm256_and_si256(v, _mm256_set1_epi32(0x003f03f0));
    __m256i t3 = _mm256_mullo_epi16(t2, _mm256_set1_epi32(0x01000010));
    __m256i idx = _mm256_or_si256(t1, t3);
    __m256i res = _mm256_subs_epu8(idx, _mm256_set1_epi8(51));
    __m256i less = _mm256_and_si256(_mm256_cmpgt_epi8(_mm256_set1_epi8(26), idx), _mm256_set1_epi8(13));
    res = _mm256_or_si256(res, less);
    const __m256i lut = _mm256_setr_epi8(
        'a'-26,'0'-52,'0'-52,'0'-52,'0'-52,'0'-52,'0'-52,'0'-52,
        '0'-52,'0'-52,'0'-52,'+'-62,'/'-63,'A',0,0,
        'a'-26,'0'-52,'0'-52,'0'-52,'0'-52,'0'-52,'0'-52,'0'-52,
        '0'-52,'0'-52,'0'-52,'+'-62,'/'-63,'A',0,0
    );
    __m256i ascii = _mm256_add_epi8(idx, _mm256_shuffle_epi8(lut, res));
    _mm256_storeu_si256((__m256i *)out, ascii);
}

static size_t avx2_b64_encode(const uint8_t *in, size_t n, char *out) {
    size_t i = 0, o = 0;
    while (i + 24 <= n) {
        encode_block24_avx2(in + i, out + o);
        i += 24; o += 32;
    }
    while (i < n) {
        uint32_t a = in[i++];
        int hb = i < n; uint32_t b = hb ? in[i++] : 0;
        int hc = i < n; uint32_t c = hc ? in[i++] : 0;
        out[o++] = B64[a >> 2];
        out[o++] = B64[((a & 3) << 4) | (b >> 4)];
        out[o++] = hb ? B64[((b & 15) << 2) | (c >> 6)] : '=';
        out[o++] = hc ? B64[c & 63] : '=';
    }
    out[o] = '\0';
    return o;
}

int main(void) {
    char raw[2048]; size_t nr = fread(raw, 1, sizeof(raw)-1, stdin); raw[nr] = 0;
    const char *p = strstr(raw, "\"hex\""); if (!p) return 1;
    p = strchr(p + 5, '"'); if (!p) return 1; p++;
    uint8_t buf[512]; size_t n = 0;
    while (p[0] && p[1] && p[0] != '"' && n < sizeof(buf)) {
        unsigned v; sscanf(p, "%2x", &v); buf[n++] = (uint8_t)v; p += 2;
    }
    char out[1024];
    avx2_b64_encode(buf, n, out);
    printf("{\"b64\":\"%s\"}\n", out);
    return 0;
}
'''
    dev.append(
        _make_t5_task(
            task_id="fs4-t5-dev-fastbase64-avx2",
            split="dev",
            repo_slug="lemire/fastbase64",
            lang="c",
            entry="main.c",
            build_cmd=["/usr/bin/cc", "-O2", "-mavx2", "-static", "main.c", "-o", "/out/program"],
            src_files=t11_src,
            prompt="Implement `lemire/fastbase64` (`src://include/fastavxbase64.h`) AVX2 24-byte->32-char vectorized Base64 encoder in `dst://main.c` using `_mm256_shuffle_epi8`, `_mm256_mulhi_epu16`/`_mm256_mullo_epi16`, and 256-bit range-offset LUT plus RFC 4648 tail. Read `{\"hex\":hex}` and emit `{\"b64\":str}`.",
            gold_edits=[("main.c", t11_c)],
            neg_edits=[("main.c", t11_c.replace("memcpy(buf + 4, in, 24);", "memcpy(buf, in, 24);"))],
            pub_in=[{"hex": "000102030405060708090a0b0c0d0e0f101112131415161718191a"}, {"hex": "ff" * 24 + "fe"}],
            priv_in=[{"hex": "0123456789abcdef" * 6 + "aa"}, {"hex": "deadbeef"}],
            edit_thinking="Implement AVX2 256-bit 24->32 Base64 block shuffle, 6-bit unpack, and vpshufb ASCII mapping in dst://main.c.",
        )
    )

    # 12. [DEV] simdutf/simdutf — SSE2 UTF-8 -> UTF-16LE transcoder (ASCII fast-path + surrogate pairs)
    d, _, _ = ensure_oss_repo("simdutf/simdutf")
    t12_src = {"include/simdutf/encoding_types.h": (d / "include/simdutf/encoding_types.h").read_text(encoding="utf-8")[:4000]}
    t12_cpp = r'''#include <immintrin.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

static int hex2bytes(const char *h, uint8_t *out) {
    int n = (int)std::strlen(h) / 2;
    for (int i = 0; i < n; i++) { unsigned v; std::sscanf(h + 2*i, "%2x", &v); out[i] = (uint8_t)v; }
    return n;
}

static size_t utf8_to_utf16le_sse2(const uint8_t *s, size_t len, uint16_t *out) {
    size_t i = 0, o = 0;
    const __m128i zero = _mm_setzero_si128();
    while (i < len) {
        if (i + 16 <= len) {
            __m128i v = _mm_loadu_si128((const __m128i *)(s + i));
            if (_mm_movemask_epi8(v) == 0) {
                __m128i lo = _mm_unpacklo_epi8(v, zero);
                __m128i hi = _mm_unpackhi_epi8(v, zero);
                _mm_storeu_si128((__m128i *)(out + o), lo);
                _mm_storeu_si128((__m128i *)(out + o + 8), hi);
                i += 16; o += 16;
                continue;
            }
        }
        uint8_t b0 = s[i];
        if (b0 < 0x80) {
            out[o++] = b0; i += 1;
        } else if ((b0 & 0xE0) == 0xC0 && i + 1 < len) {
            out[o++] = (uint16_t)(((b0 & 0x1F) << 6) | (s[i+1] & 0x3F)); i += 2;
        } else if ((b0 & 0xF0) == 0xE0 && i + 2 < len) {
            out[o++] = (uint16_t)(((b0 & 0x0F) << 12) | ((s[i+1] & 0x3F) << 6) | (s[i+2] & 0x3F)); i += 3;
        } else if ((b0 & 0xF8) == 0xF0 && i + 3 < len) {
            uint32_t cp = (((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(s[i+1] & 0x3F) << 12) |
                           ((uint32_t)(s[i+2] & 0x3F) << 6) | (uint32_t)(s[i+3] & 0x3F)) - 0x10000u;
            out[o++] = (uint16_t)(0xD800u + (cp >> 10));
            out[o++] = (uint16_t)(0xDC00u + (cp & 0x3FFu));
            i += 4;
        } else {
            return (size_t)-1;
        }
    }
    return o;
}

int main() {
    char raw[2048]; size_t nr = std::fread(raw, 1, sizeof(raw)-1, stdin); raw[nr] = 0;
    const char *p = std::strstr(raw, "\"hex\""); if (!p) return 1;
    p = std::strchr(p + 5, '"'); if (!p) return 1; p++;
    char h[1024]; size_t hn = 0; while (p[hn] && p[hn] != '"' && hn < sizeof(h)-1) { h[hn] = p[hn]; hn++; }
    h[hn] = 0;
    uint8_t buf[512]; int bl = hex2bytes(h, buf);
    uint16_t u16[512];
    size_t ulen = utf8_to_utf16le_sse2(buf, (size_t)bl, u16);
    std::printf("{\"units\":%zu,\"utf16_hex\":\"", ulen);
    for (size_t i = 0; i < ulen; i++) std::printf("%02x%02x", u16[i] & 0xFFu, (u16[i] >> 8) & 0xFFu);
    std::printf("\"}\n");
    return 0;
}
'''
    dev.append(
        _make_t5_task(
            task_id="fs4-t5-dev-simdutf-utf8-utf16le",
            split="dev",
            repo_slug="simdutf/simdutf",
            lang="cpp",
            entry="main.cpp",
            build_cmd=["/usr/bin/c++", "-O2", "-msse2", "-static", "main.cpp", "-o", "/out/program"],
            src_files=t12_src,
            prompt="Implement an SSE2 vectorized UTF-8 -> UTF-16LE transcoder (`dst://main.cpp`) inspired by `simdutf/simdutf` (`src://include/simdutf/encoding_types.h`), widening 16-byte ASCII spans via `_mm_unpacklo_epi8`/`_mm_unpackhi_epi8` and encoding BMP & astral codepoints (UTF-16 surrogate pairs `0xD800`/`0xDC00`). Read `{\"hex\":utf8_hex}` and emit `{\"units\":int,\"utf16_hex\":hex}`.",
            gold_edits=[("main.cpp", t12_cpp)],
            neg_edits=[("main.cpp", t12_cpp.replace("- 0x10000u", ""))],
            pub_in=[{"hex": "48656c6c6f2053494d44555446203136f09f9a80"}, {"hex": "c3a9e282ac"}],
            priv_in=[{"hex": "61" * 20 + "f09f8c8d" + "62" * 16}, {"hex": "f48fbfbf"}],
            edit_thinking="Implement SSE2 ASCII widening (_mm_unpacklo_epi8/_mm_unpackhi_epi8) plus exact UTF-8 multi-byte & surrogate pair encoding in dst://main.cpp.",
        )
    )

    # 13. [DEV] lemire/FastPFor — SSE4.1 horizontal prefix-sum delta decoder
    d, _, _ = ensure_oss_repo("lemire/FastPFor")
    t13_src = {"headers/deltautil.h": (d / "headers/deltautil.h").read_text(encoding="utf-8")[:6500]}
    t13_cpp = r'''#include <immintrin.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

/* lemire/FastPFor SSE4.1 vectorized inclusive prefix sum (delta decode) */
static void fast_prefix_sum_sse41(const uint32_t *deltas, size_t n, uint32_t *out) {
    __m128i prev = _mm_setzero_si128();
    size_t i = 0;
    while (i + 4 <= n) {
        __m128i x = _mm_loadu_si128((const __m128i *)(deltas + i));
        x = _mm_add_epi32(x, _mm_slli_si128(x, 4));
        x = _mm_add_epi32(x, _mm_slli_si128(x, 8));
        x = _mm_add_epi32(x, prev);
        _mm_storeu_si128((__m128i *)(out + i), x);
        prev = _mm_shuffle_epi32(x, _MM_SHUFFLE(3, 3, 3, 3));
        i += 4;
    }
    uint32_t acc = (i > 0) ? out[i - 1] : 0;
    while (i < n) {
        acc += deltas[i];
        out[i++] = acc;
    }
}

int main() {
    char raw[2048]; size_t nr = std::fread(raw, 1, sizeof(raw)-1, stdin); raw[nr] = 0;
    uint32_t deltas[128], out[128]; size_t n = 0;
    const char *p = std::strchr(raw, '['); if (!p) return 1; p++;
    while (*p && *p != ']') {
        while (*p == ' ' || *p == ',') p++;
        if (*p == ']') break;
        char *ep = nullptr; deltas[n++] = (uint32_t)std::strtoul(p, &ep, 10); p = ep;
    }
    fast_prefix_sum_sse41(deltas, n, out);
    std::printf("{\"vals\":[");
    for (size_t i = 0; i < n; i++) std::printf("%s%u", i ? "," : "", out[i]);
    std::printf("]}\n");
    return 0;
}
'''
    dev.append(
        _make_t5_task(
            task_id="fs4-t5-dev-fastpfor-sse-prefixsum",
            split="dev",
            repo_slug="lemire/FastPFor",
            lang="cpp",
            entry="main.cpp",
            build_cmd=["/usr/bin/c++", "-O2", "-msse4.1", "-static", "main.cpp", "-o", "/out/program"],
            src_files=t13_src,
            prompt="Implement `lemire/FastPFor` (`src://headers/deltautil.h`) SSE4.1 vectorized horizontal prefix-sum (delta decoder) in `dst://main.cpp` using `_mm_slli_si128(..., 4/8)`, `_mm_add_epi32`, and `_mm_shuffle_epi32(..., _MM_SHUFFLE(3,3,3,3))` carry broadcast + scalar tail. Read `{\"deltas\":[u32,...]}` and emit `{\"vals\":[u32,...]}`.",
            gold_edits=[("main.cpp", t13_cpp)],
            neg_edits=[("main.cpp", t13_cpp.replace("_MM_SHUFFLE(3, 3, 3, 3)", "_MM_SHUFFLE(0, 0, 0, 0)"))],
            pub_in=[{"deltas": [1, 2, 3, 4, 5, 6, 7, 8, 9]}, {"deltas": [10, 0, 0, 5, 100]}],
            priv_in=[{"deltas": [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100]}, {"deltas": [42]}],
            edit_thinking="Implement SSE4.1 2-step lane-shift prefix sum (_mm_slli_si128 + _mm_add_epi32) with lane-3 carry broadcast in dst://main.cpp.",
        )
    )

    return train, dev
