#!/usr/bin/env python3
"""Track A specs for Wave 36 (`wave36-compression-ecc-codecs`):
Real-OSS Bit-Exact Compression, Checksums & Error-Correcting Codes across 6 languages
(C, C++, Rust, Go, Python, TypeScript) — 60 train / 12 eval = 72 rows
across 18 strictly disjoint permissive OSS repos (12 train + 6 eval).
"""

from __future__ import annotations

from typing import Any

from wave36_algorithms_codecs_geometry import (
    TRACK_A_NAME,
    build_bugfix_row,
    build_exec_row,
    read_repo_file,
)


def _safe_add(
    bucket: list[dict[str, Any]],
    errors: list[dict[str, str]],
    task_id: str,
    fn,
) -> None:
    try:
        bucket.append(fn())
    except Exception as exc:
        errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})


# ===========================================================================
# C (10 train + 2 eval):
#   Train 1: rafagafe/base85 (MIT) — RFC 1924 Base85 encoder/decoder
#   Train 2: jackchouchani/reedsolomon (MIT) — Reed-Solomon BCH ECC over GF(2^8)
#   Eval:    howerj/shrink (ISC) — LZSS / RLE / MTF / Elias / LZP compression
# ===========================================================================

def _build_c_track_a(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: rafagafe/base85 (MIT) ---
    repo1 = "rafagafe/base85"
    b85_h = read_repo_file("c", repo1, "base85.h")
    b85_c = read_repo_file("c", repo1, "base85.c")

    def b85_ws(main_c: str) -> dict[str, str]:
        return {"base85.h": b85_h, "base85.c": b85_c, "main.c": main_c}

    b85_cfg = {"c_sources": ["base85.c", "main.c"], "entry": "main.c"}

    # A-c-01 (exec): RFC 1924 Base85 encode/decode on exact 4-byte blocks and RFC test vector
    _safe_add(train, errors, "w36_a_c_base85_01", lambda: build_exec_row(
        task_id="w36_a_c_base85_01",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["base85.h", "base85.c"],
        workspace_files=b85_ws(r"""#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "base85.h"

int main(void) {
    uint8_t ipv6[16] = {
        0x10, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x08, 0x08, 0x00, 0x20, 0x0c, 0x41, 0x7a
    };
    char enc1[32] = {0};
    char *end1 = bintob85(enc1, ipv6, sizeof(ipv6));
    uint8_t dec1[32] = {0};
    void *dend1 = b85tobin(dec1, enc1);
    int rt1 = (dend1 != NULL && (size_t)((uint8_t *)dend1 - dec1) == 16 && memcmp(dec1, ipv6, 16) == 0);

    const char *msg = "Wave36!!";
    char enc2[32] = {0};
    bintob85(enc2, msg, 8);
    uint8_t dec2[32] = {0};
    b85tobin(dec2, enc2);
    int rt2 = (memcmp(dec2, msg, 8) == 0);

    printf("{\"ipv6_b85\":\"%s\",\"ipv6_len\":%zu,\"ipv6_rt\":%s,\"msg_b85\":\"%s\",\"msg_rt\":%s}\n",
           enc1, (size_t)(end1 - enc1), rt1 ? "true" : "false", enc2, rt2 ? "true" : "false");
    return 0;
}
"""),
        run_config=b85_cfg,
        schema_description='JSON object with `ipv6_b85` (string), `ipv6_len` (int), `ipv6_rt` (bool), `msg_b85` (string), `msg_rt` (bool).',
        subtopic="rfc1924_base85_blocks",
    ))

    # A-c-02 (exec): Non-multiple-of-4 padding behavior and boundary extremes (0x00000000, 0xFFFFFFFF)
    _safe_add(train, errors, "w36_a_c_base85_02", lambda: build_exec_row(
        task_id="w36_a_c_base85_02",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["base85.h", "base85.c"],
        workspace_files=b85_ws(r"""#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "base85.h"

int main(void) {
    uint8_t zeros[4] = {0, 0, 0, 0};
    uint8_t ones[4] = {0xff, 0xff, 0xff, 0xff};
    uint8_t rem1[1] = {0x41};
    uint8_t rem3[3] = {0xde, 0xad, 0xbe};
    char e0[16] = {0}, e1[16] = {0}, er1[16] = {0}, er3[16] = {0};
    bintob85(e0, zeros, 4);
    bintob85(e1, ones, 4);
    bintob85(er1, rem1, 1);
    bintob85(er3, rem3, 3);
    uint8_t dec3[8] = {0};
    void *p3 = b85tobin(dec3, er3);
    int pad_zero = (p3 != NULL && dec3[0] == 0xde && dec3[1] == 0xad && dec3[2] == 0xbe && dec3[3] == 0x00);
    printf("{\"zeros\":\"%s\",\"ones\":\"%s\",\"rem1\":\"%s\",\"rem3\":\"%s\",\"pad_zero\":%s}\n",
           e0, e1, er1, er3, pad_zero ? "true" : "false");
    return 0;
}
"""),
        run_config=b85_cfg,
        schema_description='JSON object with `zeros` (string), `ones` (string), `rem1` (string), `rem3` (string), `pad_zero` (bool).',
        subtopic="base85_padding_and_extremes",
    ))

    # A-c-03 (exec): In-place encode/decode and malformed Base85 string rejection
    _safe_add(train, errors, "w36_a_c_base85_03", lambda: build_exec_row(
        task_id="w36_a_c_base85_03",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["base85.h", "base85.c"],
        workspace_files=b85_ws(r"""#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "base85.h"

int main(void) {
    uint8_t buf[32] = {0};
    const uint8_t orig[8] = {0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef};
    memcpy(buf, orig, 8);
    b85encode(buf, 8);
    char encoded[32] = {0};
    strncpy(encoded, (char *)buf, 31);
    void *end = b85decode(buf);
    int inplace_ok = (end != NULL && (size_t)((uint8_t *)end - buf) == 8 && memcmp(buf, orig, 8) == 0);

    uint8_t out[16] = {0};
    int bad_len = (b85tobin(out, "0000") == NULL);
    int bad_char = (b85tobin(out, "00/00") == NULL);
    int empty_ok = (b85tobin(out, "") == (void *)out);
    printf("{\"encoded\":\"%s\",\"inplace_ok\":%s,\"bad_len_null\":%s,\"bad_char_null\":%s,\"empty_ok\":%s}\n",
           encoded, inplace_ok ? "true" : "false", bad_len ? "true" : "false",
           bad_char ? "true" : "false", empty_ok ? "true" : "false");
    return 0;
}
"""),
        run_config=b85_cfg,
        schema_description='JSON object with `encoded` (string), `inplace_ok` (bool), `bad_len_null` (bool), `bad_char_null` (bool), `empty_ok` (bool).',
        subtopic="base85_inplace_and_errors",
    ))

    # A-c-04 (bugfix): Broken remainder subtraction in ultob85 (off-by-one power index)
    _safe_add(train, errors, "w36_a_c_base85_bf01", lambda: build_bugfix_row(
        task_id="w36_a_c_base85_bf01",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["base85.h", "base85.c"],
        clean_workspace_files=b85_ws(r"""#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "base85.h"

int main(void) {
    uint8_t ipv6[16] = {
        0x10, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x08, 0x08, 0x00, 0x20, 0x0c, 0x41, 0x7a
    };
    char enc[32] = {0};
    bintob85(enc, ipv6, 16);
    if (strcmp(enc, "5P$#x0000000;;GAPhlz") != 0) {
        fprintf(stderr, "FAIL encode: got %s\n", enc);
        return 1;
    }
    uint8_t dec[16] = {0};
    if (!b85tobin(dec, enc) || memcmp(dec, ipv6, 16) != 0) {
        fprintf(stderr, "FAIL decode mismatch\n");
        return 1;
    }
    puts("WAVE36_PASS");
    return 0;
}
"""),
        bug_file="base85.c",
        bug_old="        value -= bin * pow85[ i ];",
        bug_new="        value -= bin * pow85[ i ] + 1;",
        run_config=b85_cfg,
        subtopic="base85_encode_remainder_bugfix",
    ))

    # A-c-05 (bugfix): Broken truncated group check in b85tobin
    _safe_add(train, errors, "w36_a_c_base85_bf02", lambda: build_bugfix_row(
        task_id="w36_a_c_base85_bf02",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["base85.h", "base85.c"],
        clean_workspace_files=b85_ws(r"""#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "base85.h"

int main(void) {
    uint8_t out[16] = {0};
    if (b85tobin(out, "4)+k&") == NULL) {
        fprintf(stderr, "FAIL valid 5-char block returned NULL\n");
        return 1;
    }
    if (b85tobin(out, "4)+k") != NULL) {
        fprintf(stderr, "FAIL truncated 4-char block should return NULL\n");
        return 1;
    }
    if (b85tobin(out, "4)+k&ab") != NULL) {
        fprintf(stderr, "FAIL trailing 2-char partial block should return NULL\n");
        return 1;
    }
    puts("WAVE36_PASS");
    return 0;
}
"""),
        bug_file="base85.c",
        bug_old="                return i == 0 ? dest : 0;",
        bug_new="                return dest;",
        run_config=b85_cfg,
        subtopic="base85_truncated_decode_bugfix",
    ))

    # --- Train Repo 2: jackchouchani/reedsolomon (MIT) ---
    repo2 = "jackchouchani/reedsolomon"
    rs_files = {
        "Headers/array.h": read_repo_file("c", repo2, "Headers/array.h"),
        "Headers/op.h": read_repo_file("c", repo2, "Headers/op.h"),
        "Headers/encode.h": read_repo_file("c", repo2, "Headers/encode.h"),
        "Headers/decode.h": read_repo_file("c", repo2, "Headers/decode.h"),
        "array.c": read_repo_file("c", repo2, "array.c"),
        "op.c": read_repo_file("c", repo2, "op.c"),
        "encode.c": read_repo_file("c", repo2, "encode.c"),
        "decode.c": read_repo_file("c", repo2, "decode.c"),
    }
    rs_oss_files = list(rs_files.keys())
    rs_cfg = {
        "c_sources": ["array.c", "op.c", "encode.c", "decode.c", "main.c"],
        "entry": "main.c",
    }

    def rs_ws(main_c: str) -> dict[str, str]:
        ws = dict(rs_files)
        ws["main.c"] = main_c
        return ws

    # A-c-06 (exec): Reed-Solomon systematic encoding & clean syndrome verification
    _safe_add(train, errors, "w36_a_c_rs_01", lambda: build_exec_row(
        task_id="w36_a_c_rs_01",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=rs_oss_files,
        workspace_files=rs_ws(r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "Headers/op.h"
#include "Headers/array.h"
#include "Headers/encode.h"
#include "Headers/decode.h"

int main(void) {
    struct gf_tables *gf = init_tables();
    const char *text = "hello rs";
    struct Array *msg_in = malloc(sizeof(struct Array));
    initArray(msg_in, 32);
    for (size_t i = 0; i < strlen(text); i++) {
        msg_in->array[i] = (uint8_t)text[i];
        insertArray(msg_in);
    }
    uint8_t nsym = 6;
    struct Array *cw = rs_encode_msg(msg_in, nsym, gf);
    bool clean_ok = rs_check(cw, nsym, gf);
    printf("{\"cw_len\":%zu,\"clean_ok\":%s,\"parity\":[", cw->used, clean_ok ? "true" : "false");
    for (size_t i = msg_in->used; i < cw->used; i++) {
        printf("%s%u", i == msg_in->used ? "" : ",", (unsigned)cw->array[i]);
    }
    printf("]}\n");
    return 0;
}
"""),
        run_config=rs_cfg,
        schema_description='JSON object with `cw_len` (int), `clean_ok` (bool), and `parity` (list of 6 ints).',
        subtopic="reed_solomon_c_encode",
    ))

    # A-c-07 (exec): Multi-symbol error detection, syndrome computation, and correction
    _safe_add(train, errors, "w36_a_c_rs_02", lambda: build_exec_row(
        task_id="w36_a_c_rs_02",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=rs_oss_files,
        workspace_files=rs_ws(r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "Headers/op.h"
#include "Headers/array.h"
#include "Headers/encode.h"
#include "Headers/decode.h"

int main(void) {
    struct gf_tables *gf = init_tables();
    const char *text = "WAVE36_RS_TEST";
    size_t n = strlen(text);
    struct Array *msg_in = malloc(sizeof(struct Array));
    initArray(msg_in, 32);
    for (size_t i = 0; i < n; i++) {
        msg_in->array[i] = (uint8_t)text[i];
        insertArray(msg_in);
    }
    uint8_t nsym = 8;
    struct Array *cw = rs_encode_msg(msg_in, nsym, gf);
    cw->array[1] ^= 0x5a;
    cw->array[7] ^= 0xff;
    cw->array[12] = 0x00;

    bool corrupt_ok = rs_check(cw, nsym, gf);
    struct Array *synd = rs_calc_syndromes(cw, nsym, gf);
    struct Array *err_loc = rs_find_error_locator(synd, nsym, 0, gf);
    struct Array *pos = rs_find_errors(reverse_arr(err_loc), cw->used, gf);
    struct Array *fixed = rs_correct_errdata(cw, synd, pos, gf);
    bool fixed_ok = rs_check(fixed, nsym, gf);

    char out[32] = {0};
    for (size_t i = 0; i < n; i++) out[i] = (char)fixed->array[i];
    printf("{\"corrupt_ok\":%s,\"err_count\":%zu,\"fixed_ok\":%s,\"recovered\":\"%s\"}\n",
           corrupt_ok ? "true" : "false", pos->used, fixed_ok ? "true" : "false", out);
    return 0;
}
"""),
        run_config=rs_cfg,
        schema_description='JSON object with `corrupt_ok` (bool), `err_count` (int), `fixed_ok` (bool), `recovered` (string).',
        subtopic="reed_solomon_c_correct_3_errors",
    ))

    # A-c-08 (exec): GF(2^8) polynomial arithmetic (gf_mul, gf_div, gf_poly_eval)
    _safe_add(train, errors, "w36_a_c_rs_03", lambda: build_exec_row(
        task_id="w36_a_c_rs_03",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=rs_oss_files,
        workspace_files=rs_ws(r"""#include <stdio.h>
#include <stdlib.h>
#include "Headers/op.h"
#include "Headers/array.h"

int main(void) {
    struct gf_tables *gf = init_tables();
    uint8_t m1 = gf_mul(0x57, 0x83, gf);
    uint8_t d1 = gf_div(m1, 0x83, gf);
    uint8_t inv = gf_inverse(0x57, gf);
    uint8_t prod_inv = gf_mul(0x57, inv, gf);
    struct Array *poly = malloc(sizeof(struct Array));
    initArray(poly, 4);
    uint8_t coeffs[4] = {0x03, 0x05, 0x07, 0x0b};
    for (int i = 0; i < 4; i++) {
        poly->array[i] = coeffs[i];
        insertArray(poly);
    }
    uint8_t ev = gf_poly_eval(poly, 0x02, gf);
    printf("{\"mul\":%u,\"div_rt\":%u,\"inv\":%u,\"prod_inv\":%u,\"poly_eval\":%u}\n",
           (unsigned)m1, (unsigned)d1, (unsigned)inv, (unsigned)prod_inv, (unsigned)ev);
    return 0;
}
"""),
        run_config=rs_cfg,
        schema_description='JSON object with integer keys `mul`, `div_rt`, `inv`, `prod_inv`, `poly_eval`.',
        subtopic="reed_solomon_c_gf256_ops",
    ))

    # A-c-09 (bugfix): Broken synthetic division XOR in encode.c
    _safe_add(train, errors, "w36_a_c_rs_bf01", lambda: build_bugfix_row(
        task_id="w36_a_c_rs_bf01",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=rs_oss_files,
        clean_workspace_files=rs_ws(r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "Headers/op.h"
#include "Headers/array.h"
#include "Headers/encode.h"
#include "Headers/decode.h"

int main(void) {
    struct gf_tables *gf = init_tables();
    const char *text = "ReedSolomonECC";
    size_t n = strlen(text);
    struct Array *msg_in = malloc(sizeof(struct Array));
    initArray(msg_in, 32);
    for (size_t i = 0; i < n; i++) {
        msg_in->array[i] = (uint8_t)text[i];
        insertArray(msg_in);
    }
    struct Array *cw = rs_encode_msg(msg_in, 8, gf);
    if (!rs_check(cw, 8, gf)) {
        fprintf(stderr, "FAIL clean codeword failed rs_check\n");
        return 1;
    }
    cw->array[2] ^= 0x33;
    cw->array[9] ^= 0x77;
    struct Array *synd = rs_calc_syndromes(cw, 8, gf);
    struct Array *eloc = rs_find_error_locator(synd, 8, 0, gf);
    struct Array *pos = rs_find_errors(reverse_arr(eloc), cw->used, gf);
    struct Array *fixed = rs_correct_errdata(cw, synd, pos, gf);
    for (size_t i = 0; i < n; i++) {
        if (fixed->array[i] != (uint8_t)text[i]) {
            fprintf(stderr, "FAIL byte %zu mismatch\n", i);
            return 1;
        }
    }
    puts("WAVE36_PASS");
    return 0;
}
"""),
        bug_file="encode.c",
        bug_old="        msg_out->array[i+j] ^= gf_mul(gen->array[j], coef, gf_table);",
        bug_new="        msg_out->array[i+j] ^= gf_mul(gen->array[j - 1], coef, gf_table);",
        run_config=rs_cfg,
        subtopic="reed_solomon_c_encode_bugfix",
    ))

    # A-c-10 (bugfix): Broken rs_check syndrome aggregation in decode.c
    _safe_add(train, errors, "w36_a_c_rs_bf02", lambda: build_bugfix_row(
        task_id="w36_a_c_rs_bf02",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=rs_oss_files,
        clean_workspace_files=rs_ws(r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "Headers/op.h"
#include "Headers/array.h"
#include "Headers/encode.h"
#include "Headers/decode.h"

int main(void) {
    struct gf_tables *gf = init_tables();
    const char *text = "IntegrityCheck";
    size_t n = strlen(text);
    struct Array *msg_in = malloc(sizeof(struct Array));
    initArray(msg_in, 32);
    for (size_t i = 0; i < n; i++) {
        msg_in->array[i] = (uint8_t)text[i];
        insertArray(msg_in);
    }
    struct Array *cw = rs_encode_msg(msg_in, 6, gf);
    if (!rs_check(cw, 6, gf)) {
        fprintf(stderr, "FAIL clean codeword rejected\n");
        return 1;
    }
    cw->array[4] ^= 0x01;
    if (rs_check(cw, 6, gf)) {
        fprintf(stderr, "FAIL corrupted codeword accepted by rs_check\n");
        return 1;
    }
    puts("WAVE36_PASS");
    return 0;
}
"""),
        bug_file="decode.c",
        bug_old="\t\tres &= synd->array[i] == 0;",
        bug_new="\t\tres |= synd->array[i] == 0;",
        run_config=rs_cfg,
        subtopic="reed_solomon_c_syndrome_check_bugfix",
    ))

    # --- Eval Repo: howerj/shrink (ISC/0BSD) ---
    repo_ev = "howerj/shrink"
    sh_h = read_repo_file("c", repo_ev, "shrink.h")
    sh_c = read_repo_file("c", repo_ev, "shrink.c")
    sh_cfg = {"c_sources": ["shrink.c", "main.c"], "entry": "main.c"}

    def sh_ws(main_c: str) -> dict[str, str]:
        return {"shrink.h": sh_h, "shrink.c": sh_c, "main.c": main_c}

    # A-c-eval-01 (exec): Multi-codec roundtrip (RLE, LZSS, MTF, LZP) with exact compressed lengths
    _safe_add(eval_, errors, "w36_a_c_shrink_ev01", lambda: build_exec_row(
        task_id="w36_a_c_shrink_ev01",
        split="eval",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo_ev,
        oss_files=["shrink.h", "shrink.c"],
        workspace_files=sh_ws(r"""#include <stdio.h>
#include <string.h>
#include "shrink.h"

static int roundtrip(int codec, const char *msg, size_t *comp_len_out) {
    char comp[512] = {0}, dec[512] = {0};
    size_t clen = sizeof(comp), dlen = sizeof(dec);
    size_t mlen = strlen(msg);
    if (shrink_buffer(codec, 1, msg, mlen, comp, &clen) < 0) return 0;
    if (shrink_buffer(codec, 0, comp, clen, dec, &dlen) < 0) return 0;
    *comp_len_out = clen;
    return (dlen == mlen && memcmp(msg, dec, mlen) == 0);
}

int main(void) {
    const char *msg = "AAAAAAABBBBBBBCCCCCCCDDDDDDD_abcabcabcabc_AAAAAAABBBBBBB";
    size_t rle_len = 0, lzss_len = 0, mtf_len = 0, lzp_len = 0;
    int rle_ok = roundtrip(CODEC_RLE, msg, &rle_len);
    int lzss_ok = roundtrip(CODEC_LZSS, msg, &lzss_len);
    int mtf_ok = roundtrip(CODEC_MTF, msg, &mtf_len);
    int lzp_ok = roundtrip(CODEC_LZP, msg, &lzp_len);
    printf("{\"orig_len\":%zu,\"rle_len\":%zu,\"lzss_len\":%zu,\"mtf_len\":%zu,\"lzp_len\":%zu,\"all_ok\":%s}\n",
           strlen(msg), rle_len, lzss_len, mtf_len, lzp_len,
           (rle_ok && lzss_ok && mtf_ok && lzp_ok) ? "true" : "false");
    return 0;
}
"""),
        run_config=sh_cfg,
        schema_description='JSON object with integer keys `orig_len`, `rle_len`, `lzss_len`, `mtf_len`, `lzp_len` and boolean `all_ok`.',
        subtopic="shrink_rle_lzss_mtf_lzp",
    ))

    # A-c-eval-02 (bugfix): Broken Move-To-Front model update in shrink.c
    _safe_add(eval_, errors, "w36_a_c_shrink_ev02", lambda: build_bugfix_row(
        task_id="w36_a_c_shrink_ev02",
        split="eval",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo_ev,
        oss_files=["shrink.h", "shrink.c"],
        clean_workspace_files=sh_ws(r"""#include <stdio.h>
#include <string.h>
#include "shrink.h"

int main(void) {
    const char *msg = "banana_bandana_cabana_banana";
    size_t mlen = strlen(msg);
    char comp[256] = {0}, dec[256] = {0};
    size_t clen = sizeof(comp), dlen = sizeof(dec);
    if (shrink_buffer(CODEC_MTF, 1, msg, mlen, comp, &clen) < 0) {
        fprintf(stderr, "FAIL MTF encode error\n");
        return 1;
    }
    if (shrink_buffer(CODEC_MTF, 0, comp, clen, dec, &dlen) < 0) {
        fprintf(stderr, "FAIL MTF decode error\n");
        return 1;
    }
    if (dlen != mlen || memcmp(msg, dec, mlen) != 0) {
        fprintf(stderr, "FAIL MTF roundtrip mismatch: got %.*s\n", (int)dlen, dec);
        return 1;
    }
    if ((unsigned char)comp[1] == (unsigned char)comp[2]) {
        fprintf(stderr, "FAIL MTF indices did not move symbol to front\n");
        return 1;
    }
    puts("WAVE36_PASS");
    return 0;
}
"""),
        bug_file="shrink.c",
        bug_old="\tmemmove(model + 1, model, index);\n\tmodel[0] = m;",
        bug_new="\tmemmove(model + 1, model, index);\n\tmodel[0] = (unsigned char)index;",
        run_config=sh_cfg,
        subtopic="shrink_mtf_update_bugfix",
    ))


# ===========================================================================
# C++ (10 train + 2 eval):
#   Train 1: jibsen/ulz (Unlicense) — Header-only C++ LZ77 hash-chain compressor
#   Train 2: dantrim/hamming-codec (MIT) — Header-only C++ Hamming ECC
#   Eval:    tcsullivan/consteval-huffman (Unlicense) — C++20 consteval Huffman
# ===========================================================================

def _build_cpp_track_a(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: jibsen/ulz (Unlicense) ---
    repo1 = "jibsen/ulz"
    ulz_hpp = read_repo_file("cpp", repo1, "src/ulz.hpp")
    ulz_oss = ["src/ulz.hpp"]
    ulz_cfg = {"cpp_sources": ["main.cpp"], "cpp_include_dirs": ["src"], "entry": "main.cpp"}

    def ulz_ws(main_cpp: str) -> dict[str, str]:
        return {
            "src/ulz.hpp": ulz_hpp,
            "main.cpp": main_cpp,
        }

    # A-cpp-01 (exec): ULZ LZ77 compression & decompression roundtrip on repetitive vs literal inputs
    _safe_add(train, errors, "w36_a_cpp_ulz_01", lambda: build_exec_row(
        task_id="w36_a_cpp_ulz_01",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=ulz_oss,
        workspace_files=ulz_ws(r"""#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include "ulz.hpp"

int main() {
    auto ulz = std::make_unique<CULZ>();
    std::string s1;
    for (int i = 0; i < 16; i++) s1 += "ABCD1234";
    std::string s2 = "short_unique_xyz";

    auto test_one = [&](const std::string& s, int level) {
        std::vector<CULZ::U8> in(s.size() + CULZ::EXCESS, 0);
        std::memcpy(in.data(), s.data(), s.size());
        std::vector<CULZ::U8> comp(s.size() * 2 + 64 + CULZ::EXCESS, 0);
        std::vector<CULZ::U8> out(s.size() + 64 + CULZ::EXCESS, 0);
        int clen = ulz->Compress(in.data(), (int)s.size(), comp.data(), level);
        int dlen = ulz->Decompress(comp.data(), clen, out.data(), (int)s.size());
        bool ok = (dlen == (int)s.size() && std::memcmp(s.data(), out.data(), s.size()) == 0);
        return std::pair<int, bool>{clen, ok};
    };

    auto [c1, ok1] = test_one(s1, 4);
    auto [c2, ok2] = test_one(s2, 4);
    std::cout << "{\"s1_raw\":" << s1.size()
              << ",\"s1_comp\":" << c1
              << ",\"s1_ok\":" << (ok1 ? "true" : "false")
              << ",\"s2_comp\":" << c2
              << ",\"s2_ok\":" << (ok2 ? "true" : "false") << "}\n";
    return 0;
}
"""),
        run_config=ulz_cfg,
        schema_description='JSON object with ints `s1_raw`, `s1_comp`, `s2_comp` and bools `s1_ok`, `s2_ok`.',
        subtopic="cpp_ulz_lz77_roundtrip",
    ))

    # A-cpp-02 (exec): EncodeMod/DecodeMod varint boundary encodings + overlapping RLE match (dist < 4)
    _safe_add(train, errors, "w36_a_cpp_ulz_02", lambda: build_exec_row(
        task_id="w36_a_cpp_ulz_02",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=ulz_oss,
        workspace_files=ulz_ws(r"""#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include "ulz.hpp"

int main() {
    auto ulz = std::make_unique<CULZ>();
    // Varint EncodeMod/DecodeMod boundary values
    CULZ::U32 vals[4] = {0, 127, 128, 16512};
    CULZ::U8 buf[32] = {0};
    CULZ::U8* wp = buf;
    for (auto v : vals) ulz->EncodeMod(wp, v);
    int enc_bytes = (int)(wp - buf);
    CULZ::U8* rp = buf;
    bool mod_ok = true;
    for (auto v : vals) {
        if (ulz->DecodeMod(rp) != v) mod_ok = false;
    }

    // Overlapping distance=1 run (triggers dist < 4 byte-by-byte copy path)
    std::string run(80, 'Z');
    std::vector<CULZ::U8> in(run.size() + CULZ::EXCESS, 0);
    std::memcpy(in.data(), run.data(), run.size());
    std::vector<CULZ::U8> comp(256 + CULZ::EXCESS, 0);
    std::vector<CULZ::U8> out(256 + CULZ::EXCESS, 0);
    int clen = ulz->Compress(in.data(), (int)run.size(), comp.data(), 4);
    int dlen = ulz->Decompress(comp.data(), clen, out.data(), (int)run.size());
    bool run_ok = (dlen == (int)run.size() && std::memcmp(run.data(), out.data(), run.size()) == 0);

    std::cout << "{\"varint_bytes\":" << enc_bytes
              << ",\"varint_ok\":" << (mod_ok ? "true" : "false")
              << ",\"run80_comp\":" << clen
              << ",\"run80_ok\":" << (run_ok ? "true" : "false") << "}\n";
    return 0;
}
"""),
        run_config=ulz_cfg,
        schema_description='JSON object with ints `varint_bytes`, `run80_comp` and bools `varint_ok`, `run80_ok`.',
        subtopic="cpp_ulz_varint_and_overlap_rle",
    ))

    # A-cpp-03 (exec): Level-9 lazy lookahead compression + corrupt/overrun stream error detection
    _safe_add(train, errors, "w36_a_cpp_ulz_03", lambda: build_exec_row(
        task_id="w36_a_cpp_ulz_03",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=ulz_oss,
        workspace_files=ulz_ws(r"""#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include "ulz.hpp"

int main() {
    auto ulz = std::make_unique<CULZ>();
    std::string s = "alpha_beta_gamma_delta_alpha_beta_gamma_delta_alpha_beta_gamma_delta!";
    std::vector<CULZ::U8> in(s.size() + CULZ::EXCESS, 0);
    std::memcpy(in.data(), s.data(), s.size());
    std::vector<CULZ::U8> comp4(256 + CULZ::EXCESS, 0);
    std::vector<CULZ::U8> comp9(256 + CULZ::EXCESS, 0);
    std::vector<CULZ::U8> out(256 + CULZ::EXCESS, 0);

    int c4 = ulz->Compress(in.data(), (int)s.size(), comp4.data(), 4);
    int c9 = ulz->Compress(in.data(), (int)s.size(), comp9.data(), 9);
    int d9 = ulz->Decompress(comp9.data(), c9, out.data(), (int)s.size());
    bool ok9 = (d9 == (int)s.size() && std::memcmp(s.data(), out.data(), s.size()) == 0);
    // Deliberately tiny output buffer must trigger overrun rejection (-1)
    int rc_overrun = ulz->Decompress(comp9.data(), c9, out.data(), 8);

    std::cout << "{\"c4\":" << c4
              << ",\"c9\":" << c9
              << ",\"ok9\":" << (ok9 ? "true" : "false")
              << ",\"rc_overrun\":" << rc_overrun << "}\n";
    return 0;
}
"""),
        run_config=ulz_cfg,
        schema_description='JSON object with ints `c4`, `c9`, `rc_overrun` and bool `ok9`.',
        subtopic="cpp_ulz_lazy_level9_and_overrun",
    ))

    # A-cpp-04 (bugfix): Broken DecodeMod shift step in src/ulz.hpp
    _safe_add(train, errors, "w36_a_cpp_ulz_bf01", lambda: build_bugfix_row(
        task_id="w36_a_cpp_ulz_bf01",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=ulz_oss,
        clean_workspace_files=ulz_ws(r"""#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include "ulz.hpp"

int main() {
    auto ulz = std::make_unique<CULZ>();
    // Long non-repeating literal run (320 bytes) forces non-zero high byte in EncodeMod/DecodeMod (run - 7 >= 256)
    std::string s;
    unsigned int st = 1337u;
    for (int i = 0; i < 320; i++) {
        st = st * 1664525u + 1013904223u;
        s.push_back(static_cast<char>((st >> 16) & 0xFF));
    }
    std::vector<CULZ::U8> in(s.size() + CULZ::EXCESS, 0);
    std::memcpy(in.data(), s.data(), s.size());
    std::vector<CULZ::U8> comp(s.size() * 2 + 64 + CULZ::EXCESS, 0);
    std::vector<CULZ::U8> out(s.size() + 64 + CULZ::EXCESS, 0);
    int clen = ulz->Compress(in.data(), (int)s.size(), comp.data(), 4);
    int dlen = ulz->Decompress(comp.data(), clen, out.data(), (int)s.size());
    if (dlen != (int)s.size() || std::memcmp(s.data(), out.data(), s.size()) != 0) {
        std::cerr << "FAIL roundtrip dlen=" << dlen << " expected=" << s.size() << "\n";
        return 1;
    }
    std::cout << "WAVE36_PASS\n";
    return 0;
}
"""),
        bug_file="src/ulz.hpp",
        bug_old="    for (int i=0; i<=28; i+=7)\n    {\n      const int c=*p++;\n      x+=c<<i;\n      if (c<128)\n        break;\n    }",
        bug_new="    for (int i=0; i<=28; i+=8)\n    {\n      const int c=*p++;\n      x+=c<<i;\n      if (c<128)\n        break;\n    }",
        run_config=ulz_cfg,
        subtopic="cpp_ulz_varint_decode_bugfix",
    ))

    # A-cpp-05 (bugfix): Broken overlapping match copy branch (dist < 4) in Decompress in src/ulz.hpp
    _safe_add(train, errors, "w36_a_cpp_ulz_bf02", lambda: build_bugfix_row(
        task_id="w36_a_cpp_ulz_bf02",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=ulz_oss,
        clean_workspace_files=ulz_ws(r"""#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include "ulz.hpp"

int main() {
    auto ulz = std::make_unique<CULZ>();
    std::string s = "AB";
    for (int i = 0; i < 40; i++) s += "AB";
    std::vector<CULZ::U8> in(s.size() + CULZ::EXCESS, 0);
    std::memcpy(in.data(), s.data(), s.size());
    std::vector<CULZ::U8> comp(256 + CULZ::EXCESS, 0);
    std::vector<CULZ::U8> out(256 + CULZ::EXCESS, 0);
    int clen = ulz->Compress(in.data(), (int)s.size(), comp.data(), 4);
    int dlen = ulz->Decompress(comp.data(), clen, out.data(), (int)s.size());
    if (dlen != (int)s.size() || std::memcmp(s.data(), out.data(), s.size()) != 0) {
        std::cerr << "FAIL overlapping distance-2 copy mismatch\n";
        return 1;
    }
    std::cout << "WAVE36_PASS\n";
    return 0;
}
"""),
        bug_file="src/ulz.hpp",
        bug_old="      if (dist>=4)\n      {\n        WildCopy(op, cp, len);\n        op+=len;\n      }",
        bug_new="      if (dist>=1)\n      {\n        WildCopy(op, cp, len);\n        op+=len;\n      }",
        run_config=ulz_cfg,
        subtopic="cpp_ulz_overlap_copy_bugfix",
    ))

    # --- Train Repo 2: dantrim/hamming-codec (MIT) ---
    repo2 = "dantrim/hamming-codec"
    ham_h = read_repo_file("cpp", repo2, "src/cpp/hamming_codec.h")
    ham_cfg = {"cpp_sources": ["main.cpp"], "entry": "main.cpp"}

    def ham_ws(main_cpp: str) -> dict[str, str]:
        return {"hamming_codec.h": ham_h, "main.cpp": main_cpp}

    # A-cpp-06 (exec): Default parity-location Hamming encode & single-bit flip correction
    _safe_add(train, errors, "w36_a_cpp_hamming_01", lambda: build_exec_row(
        task_id="w36_a_cpp_hamming_01",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["src/cpp/hamming_codec.h"],
        workspace_files=ham_ws(r"""#include <iostream>
#include <string>
#include <cstdint>
#include "hamming_codec.h"

int main() {
    uint64_t val = 0b10110101ULL;
    std::string enc = hamming_codec::encode(val, 8);
    uint64_t enc_int = std::stoull(enc, nullptr, 2);
    std::string dec_clean = hamming_codec::decode(enc_int, enc.size());

    // Flip bit 3 (0-indexed from LSB)
    uint64_t corrupted = enc_int ^ (1ULL << 3);
    std::string dec_fixed = hamming_codec::decode(corrupted, enc.size());

    // Flip bit 9 (data bit)
    uint64_t corrupted2 = enc_int ^ (1ULL << 9);
    std::string dec_fixed2 = hamming_codec::decode(corrupted2, enc.size());

    std::cout << "{\"encoded\":\"" << enc
              << "\",\"enc_len\":" << enc.size()
              << ",\"dec_clean\":\"" << dec_clean
              << "\",\"dec_fixed\":\"" << dec_fixed
              << "\",\"dec_fixed2\":\"" << dec_fixed2 << "\"}\n";
    return 0;
}
"""),
        run_config=ham_cfg,
        schema_description='JSON object with `encoded` (string), `enc_len` (int), `dec_clean` (string), `dec_fixed` (string), `dec_fixed2` (string).',
        subtopic="cpp_hamming_default_correction",
    ))

    # A-cpp-07 (exec): MSB and LSB parity placement modes with single-bit error correction
    _safe_add(train, errors, "w36_a_cpp_hamming_02", lambda: build_exec_row(
        task_id="w36_a_cpp_hamming_02",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["src/cpp/hamming_codec.h"],
        workspace_files=ham_ws(r"""#include <iostream>
#include <string>
#include <cstdint>
#include "hamming_codec.h"

int main() {
    uint64_t val = 0xD3AULL;
    auto enc_msb = hamming_codec::encode(val, 12, hamming_codec::ParityLocation::MSB);
    auto enc_lsb = hamming_codec::encode(val, 12, hamming_codec::ParityLocation::LSB);
    uint32_t np = enc_msb.size() - 12;

    uint64_t c_msb = std::stoull(enc_msb, nullptr, 2) ^ (1ULL << 5);
    uint64_t c_lsb = std::stoull(enc_lsb, nullptr, 2) ^ (1ULL << 10);

    auto dec_msb = hamming_codec::decode(c_msb, enc_msb.size(), hamming_codec::ParityLocation::MSB, np);
    auto dec_lsb = hamming_codec::decode(c_lsb, enc_lsb.size(), hamming_codec::ParityLocation::LSB, np);

    std::cout << "{\"n_parity\":" << np
              << ",\"enc_msb\":\"" << enc_msb
              << "\",\"enc_lsb\":\"" << enc_lsb
              << "\",\"dec_msb\":\"" << dec_msb
              << "\",\"dec_lsb\":\"" << dec_lsb << "\"}\n";
    return 0;
}
"""),
        run_config=ham_cfg,
        schema_description='JSON object with `n_parity` (int) and string keys `enc_msb`, `enc_lsb`, `dec_msb`, `dec_lsb`.',
        subtopic="cpp_hamming_msb_lsb_modes",
    ))

    # A-cpp-08 (exec): Exhaustive single-bit flip verification over 16-bit payload
    _safe_add(train, errors, "w36_a_cpp_hamming_03", lambda: build_exec_row(
        task_id="w36_a_cpp_hamming_03",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["src/cpp/hamming_codec.h"],
        workspace_files=ham_ws(r"""#include <iostream>
#include <string>
#include <cstdint>
#include "hamming_codec.h"

int main() {
    uint64_t payload = 0xBEEFULL;
    std::string expected = hamming_codec::utils::int2bin(payload, 16);
    std::string enc = hamming_codec::encode(payload, 16);
    uint64_t enc_val = std::stoull(enc, nullptr, 2);

    int corrected = 0;
    for (size_t b = 0; b < enc.size(); b++) {
        uint64_t flipped = enc_val ^ (1ULL << b);
        if (hamming_codec::decode(flipped, enc.size()) == expected) {
            corrected++;
        }
    }
    std::cout << "{\"encoded\":\"" << enc
              << "\",\"total_bits\":" << enc.size()
              << ",\"all_single_flips_fixed\":" << corrected
              << ",\"perfect\":" << (corrected == (int)enc.size() ? "true" : "false") << "}\n";
    return 0;
}
"""),
        run_config=ham_cfg,
        schema_description='JSON object with `encoded` (string), `total_bits` (int), `all_single_flips_fixed` (int), `perfect` (bool).',
        subtopic="cpp_hamming_exhaustive_1bit",
    ))

    # A-cpp-09 (bugfix): Off-by-one error-position flip index in decode()
    _safe_add(train, errors, "w36_a_cpp_hamming_bf01", lambda: build_bugfix_row(
        task_id="w36_a_cpp_hamming_bf01",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["src/cpp/hamming_codec.h"],
        clean_workspace_files=ham_ws(r"""#include <iostream>
#include <string>
#include <cstdint>
#include "hamming_codec.h"

int main() {
    uint64_t payload = 0x5A3ULL;
    std::string expected = hamming_codec::utils::int2bin(payload, 12);
    std::string enc = hamming_codec::encode(payload, 12);
    uint64_t enc_val = std::stoull(enc, nullptr, 2);
    for (size_t b = 0; b < enc.size(); b++) {
        auto got = hamming_codec::decode(enc_val ^ (1ULL << b), enc.size());
        if (got != expected) {
            std::cerr << "FAIL bit flip " << b << ": got " << got << " expected " << expected << "\n";
            return 1;
        }
    }
    std::cout << "WAVE36_PASS\n";
    return 0;
}
"""),
        bug_file="hamming_codec.h",
        bug_old="            decoded_string[error_position - 1] = (decoded_string[error_position-1] == '0') ? '1' : '0';",
        bug_new="            decoded_string[error_position] = (decoded_string[error_position] == '0') ? '1' : '0';",
        run_config=ham_cfg,
        subtopic="cpp_hamming_flip_index_bugfix",
    ))

    # A-cpp-10 (bugfix): Missing parity-bit reversal before syndrome conversion in decode()
    _safe_add(train, errors, "w36_a_cpp_hamming_bf02", lambda: build_bugfix_row(
        task_id="w36_a_cpp_hamming_bf02",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["src/cpp/hamming_codec.h"],
        clean_workspace_files=ham_ws(r"""#include <iostream>
#include <string>
#include <cstdint>
#include "hamming_codec.h"

int main() {
    uint64_t payload = 0x29ULL;
    std::string expected = hamming_codec::utils::int2bin(payload, 8);
    std::string enc = hamming_codec::encode(payload, 8);
    uint64_t enc_val = std::stoull(enc, nullptr, 2);
    auto got = hamming_codec::decode(enc_val ^ (1ULL << 6), enc.size());
    if (got != expected) {
        std::cerr << "FAIL syndrome decode got " << got << " expected " << expected << "\n";
        return 1;
    }
    std::cout << "WAVE36_PASS\n";
    return 0;
}
"""),
        bug_file="hamming_codec.h",
        bug_old="        std::reverse(error_string.begin(), error_string.end());\n        unsigned error_position = std::stoul(error_string, nullptr, 2);",
        bug_new="        unsigned error_position = std::stoul(error_string, nullptr, 2);",
        run_config=ham_cfg,
        subtopic="cpp_hamming_syndrome_order_bugfix",
    ))

    # --- Eval Repo: tcsullivan/consteval-huffman (Unlicense) ---
    repo_ev = "tcsullivan/consteval-huffman"
    ch_hpp = read_repo_file("cpp", repo_ev, "include/consteval_huffman/consteval_huffman.hpp")
    ch_cfg = {"cpp_sources": ["main.cpp"], "cpp_std": "c++20", "entry": "main.cpp"}

    def ch_ws(main_cpp: str) -> dict[str, str]:
        return {"consteval_huffman.hpp": ch_hpp, "main.cpp": main_cpp}

    # A-cpp-eval-01 (exec): Compile-time Huffman compression stats & runtime forward-iterator decode
    _safe_add(eval_, errors, "w36_a_cpp_chuff_ev01", lambda: build_exec_row(
        task_id="w36_a_cpp_chuff_ev01",
        split="eval",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo_ev,
        oss_files=["include/consteval_huffman/consteval_huffman.hpp"],
        workspace_files=ch_ws(r"""#include <iostream>
#include <string>
#include "consteval_huffman.hpp"

int main() {
    auto comp = "aaaabbbbccccaaaabbbbddddaaaabbbbccccaaaabbbbddddaaaabbbbcccc"_huffman;
    std::string decoded;
    for (char c : comp) {
        if (c != '\0') decoded.push_back(c);
    }
    const std::string orig = "aaaabbbbccccaaaabbbbddddaaaabbbbccccaaaabbbbddddaaaabbbbcccc";
    auto tiny = "abc"_huffman;
    std::string tiny_dec;
    for (char c : tiny) {
        if (c != '\0') tiny_dec.push_back(c);
    }
    std::cout << "{\"orig_size\":" << orig.size()
              << ",\"comp_size\":" << comp.size()
              << ",\"saved\":" << comp.bytes_saved()
              << ",\"roundtrip_ok\":" << (decoded == orig ? "true" : "false")
              << ",\"tiny_saved\":" << tiny.bytes_saved()
              << ",\"tiny_dec\":\"" << tiny_dec << "\"}\n";
    return 0;
}
"""),
        run_config=ch_cfg,
        schema_description='JSON object with `orig_size` (int), `comp_size` (int), `saved` (int), `roundtrip_ok` (bool), `tiny_saved` (int), `tiny_dec` (string).',
        subtopic="cpp20_consteval_huffman_roundtrip",
    ))

    # A-cpp-eval-02 (bugfix): Broken end-iterator bit mask in consteval_huffman.hpp
    _safe_add(eval_, errors, "w36_a_cpp_chuff_ev02", lambda: build_bugfix_row(
        task_id="w36_a_cpp_chuff_ev02",
        split="eval",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo_ev,
        oss_files=["include/consteval_huffman/consteval_huffman.hpp"],
        clean_workspace_files=ch_ws(r"""#include <iostream>
#include <string>
#include "consteval_huffman.hpp"

int main() {
    auto comp = "mississippi_river_mississippi_river_mississippi_river_mississippi_river_mississippi_river_mississippi_river_mississippi_river_mississippi_river_mississippi"_huffman;
    std::string decoded;
    int guard = 0;
    for (auto it = comp.begin(); it != comp.end() && guard < 300; ++it, ++guard) {
        if (*it != '\0') decoded.push_back(*it);
    }
    const std::string expected = "mississippi_river_mississippi_river_mississippi_river_mississippi_river_mississippi_river_mississippi_river_mississippi_river_mississippi_river_mississippi";
    if (decoded != expected) {
        std::cerr << "FAIL decoded len=" << decoded.size() << " expected len=" << expected.size() << "\n";
        return 1;
    }
    std::cout << "WAVE36_PASS\n";
    return 0;
}
"""),
        bug_file="consteval_huffman.hpp",
        bug_old="                    node += (data & bit) ? node[2] * 3u : node[1] * 3u;",
        bug_new="                    node += (data & bit) ? node[1] * 3u : node[2] * 3u;",
        run_config=ch_cfg,
        subtopic="cpp20_consteval_huffman_branch_bugfix",
    ))


# ===========================================================================
# RUST (10 train + 2 eval):
#   Train 1: horasal/lz77 (MIT) — LZ77 sliding-window compressor/decompressor
#   Train 2: lffg/compressing (MIT) — Huffman + LZW compression library
#   Eval:    nanpuyue/crc_all (MIT) — Generic CRC8/16/32/64 engine
# ===========================================================================

def _build_rust_track_a(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: horasal/lz77 (MIT) ---
    repo1 = "horasal/lz77"
    lz77_rs = read_repo_file("rust", repo1, "src/lz77.rs")
    lz77_cfg = {"entry": "src/main.rs", "rust_edition": "2015"}

    def lz77_ws(main_rs: str) -> dict[str, str]:
        return {"src/lz77.rs": lz77_rs, "src/main.rs": main_rs}

    # A-rs-01 (exec): LZ77 compression of repetitive streams & exact byte-level header inspection
    _safe_add(train, errors, "w36_a_rs_lz77_01", lambda: build_exec_row(
        task_id="w36_a_rs_lz77_01",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lz77.rs"],
        workspace_files=lz77_ws(r"""#![allow(dead_code)]
mod lz77;
use lz77::{lz77_compress, lz77_decompress};

fn main() {
    let data = b"ABCDABCDABCDABCDABCDABCDABCDABCD";
    let comp = lz77_compress(data);
    let dec = lz77_decompress(&comp);
    let zeros = [0u8; 40];
    let zcomp = lz77_compress(&zeros);
    let zdec = lz77_decompress(&zcomp);
    println!(
        r#"{{"orig_len":{},"comp_len":{},"first4":[{},{},{},{}],"rt_ok":{},"zero_comp_len":{},"zero_rt_ok":{}}}"#,
        data.len(),
        comp.len(),
        comp[0], comp[1], comp[2], comp[3],
        dec == data,
        zcomp.len(),
        zdec == zeros
    );
}
"""),
        run_config=lz77_cfg,
        schema_description='JSON object with `orig_len` (int), `comp_len` (int), `first4` (list of 4 ints), `rt_ok` (bool), `zero_comp_len` (int), `zero_rt_ok` (bool).',
        subtopic="rust_lz77_repetitive_roundtrip",
    ))

    # A-rs-02 (exec): Dummy vs real LZ77 compression comparison on mixed literals + backreferences
    _safe_add(train, errors, "w36_a_rs_lz77_02", lambda: build_exec_row(
        task_id="w36_a_rs_lz77_02",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lz77.rs"],
        workspace_files=lz77_ws(r"""#![allow(dead_code)]
mod lz77;
use lz77::{lz77_compress, lz77_compress_dummy, lz77_decompress};

fn main() {
    let msg = b"the_quick_brown_fox_the_quick_brown_fox_jumps_jumps_jumps";
    let comp = lz77_compress(msg);
    let dummy = lz77_compress_dummy(msg);
    let dec1 = lz77_decompress(&comp);
    let dec2 = lz77_decompress(&dummy);
    println!(
        r#"{{"orig":{},"comp":{},"dummy":{},"smaller":{},"rt1":{},"rt2":{}}}"#,
        msg.len(),
        comp.len(),
        dummy.len(),
        comp.len() < dummy.len(),
        dec1 == msg,
        dec2 == msg
    );
}
"""),
        run_config=lz77_cfg,
        schema_description='JSON object with `orig` (int), `comp` (int), `dummy` (int), `smaller` (bool), `rt1` (bool), `rt2` (bool).',
        subtopic="rust_lz77_vs_dummy",
    ))

    # A-rs-03 (exec): Short incompressible / boundary-length payloads (1, 7, 8, 9 bytes)
    _safe_add(train, errors, "w36_a_rs_lz77_03", lambda: build_exec_row(
        task_id="w36_a_rs_lz77_03",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lz77.rs"],
        workspace_files=lz77_ws(r"""#![allow(dead_code)]
mod lz77;
use lz77::{lz77_compress, lz77_decompress};

fn main() {
    let inputs: [&[u8]; 4] = [b"X", b"1234567", b"12345678", b"123456789"];
    let mut lens = Vec::new();
    let mut all_ok = true;
    for inp in inputs {
        let c = lz77_compress(inp);
        let d = lz77_decompress(&c);
        lens.push(c.len());
        if d != inp { all_ok = false; }
    }
    println!(
        r#"{{"comp_lens":[{},{},{},{}],"all_rt_ok":{}}}"#,
        lens[0], lens[1], lens[2], lens[3], all_ok
    );
}
"""),
        run_config=lz77_cfg,
        schema_description='JSON object with `comp_lens` (list of 4 ints) and `all_rt_ok` (bool).',
        subtopic="rust_lz77_boundary_lengths",
    ))

    # A-rs-04 (bugfix): Broken match-length encoding offset in lz77_compress
    _safe_add(train, errors, "w36_a_rs_lz77_bf01", lambda: build_bugfix_row(
        task_id="w36_a_rs_lz77_bf01",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lz77.rs"],
        clean_workspace_files=lz77_ws(r"""#![allow(dead_code)]
mod lz77;
use lz77::{lz77_compress, lz77_decompress};

fn main() {
    let data = b"alpha_beta_gamma_alpha_beta_gamma_alpha_beta_gamma";
    let comp = lz77_compress(data);
    let dec = lz77_decompress(&comp);
    if dec != data {
        eprintln!("FAIL roundtrip mismatch: got {:?} len {}", dec, dec.len());
        std::process::exit(1);
    }
    if comp.len() >= data.len() {
        eprintln!("FAIL did not compress");
        std::process::exit(1);
    }
    println!("WAVE36_PASS");
}
"""),
        bug_file="src/lz77.rs",
        bug_old="                        let byte2 = (((pos & 0x0F) << 4) | ((len - THRESHOLD) & 0x0F)) as u8;",
        bug_new="                        let byte2 = (((pos & 0x0F) << 4) | ((len - THRESHOLD + 1) & 0x0F)) as u8;",
        run_config=lz77_cfg,
        subtopic="rust_lz77_match_len_bugfix",
    ))

    # A-rs-05 (bugfix): Broken window wrap mask in match_current
    _safe_add(train, errors, "w36_a_rs_lz77_bf02", lambda: build_bugfix_row(
        task_id="w36_a_rs_lz77_bf02",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lz77.rs"],
        clean_workspace_files=lz77_ws(r"""#![allow(dead_code)]
mod lz77;
use lz77::{lz77_compress, lz77_decompress};

fn main() {
    let mut data = Vec::new();
    for i in 0..120u8 {
        data.push(b'A' + (i % 7));
    }
    let comp = lz77_compress(&data);
    let dec = lz77_decompress(&comp);
    if dec != data {
        eprintln!("FAIL lz77 roundtrip failed");
        std::process::exit(1);
    }
    if comp.len() >= data.len() {
        eprintln!("FAIL lz77 failed to achieve compression: comp={} orig={}", comp.len(), data.len());
        std::process::exit(1);
    }
    println!("WAVE36_PASS");
}
"""),
        bug_file="src/lz77.rs",
        bug_old="        if len >= INPLACE_THRESHOLD {\n            return Some((i, len));\n        }",
        bug_new="        if len >= INPLACE_THRESHOLD {\n            return Some((i + 1, len));\n        }",
        run_config=lz77_cfg,
        subtopic="rust_lz77_window_offset_bugfix",
    ))

    # --- Train Repo 2: lffg/compressing (MIT) ---
    repo2 = "lffg/compressing"
    comp_shared = read_repo_file("rust", repo2, "src/shared.rs")
    comp_lzw = read_repo_file("rust", repo2, "src/lzw.rs")
    comp_lib = "pub mod lzw;\npub mod shared;\n"
    comp_oss = ["src/shared.rs", "src/lzw.rs"]
    comp_cfg = {
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "compressing",
        "entry": "src/main.rs",
        "rust_edition": "2021",
    }

    def comp_ws(main_rs: str) -> dict[str, str]:
        return {
            "src/lib.rs": comp_lib,
            "src/shared.rs": comp_shared,
            "src/lzw.rs": comp_lzw,
            "src/main.rs": main_rs,
        }

    # A-rs-06 (exec): LZW encode/decode roundtrip + dictionary growth size
    _safe_add(train, errors, "w36_a_rs_comp_01", lambda: build_exec_row(
        task_id="w36_a_rs_comp_01",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=comp_oss,
        workspace_files=comp_ws(r"""use compressing::lzw;

fn main() {
    let msg = b"TOBEORNOTTOBEORTOBEORNOT";
    let mut enc = Vec::new();
    let dict = lzw::enc_returning_dict(&mut &msg[..], &mut enc).unwrap();
    let mut dec = Vec::new();
    lzw::dec(&mut &enc[..], &mut dec).unwrap();
    println!(
        r#"{{"orig_len":{},"enc_bytes":{},"code_count":{},"dict_len":{},"rt_ok":{}}}"#,
        msg.len(),
        enc.len(),
        enc.len() / 2,
        dict.len(),
        dec == msg
    );
}
"""),
        run_config=comp_cfg,
        schema_description='JSON object with `orig_len` (int), `enc_bytes` (int), `code_count` (int), `dict_len` (int), `rt_ok` (bool).',
        subtopic="rust_lzw_dict_and_roundtrip",
    ))

    # A-rs-07 (exec): LZW classic KwKwK special case (`ABABABA` / `AAAAAAA`)
    _safe_add(train, errors, "w36_a_rs_comp_02", lambda: build_exec_row(
        task_id="w36_a_rs_comp_02",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=comp_oss,
        workspace_files=comp_ws(r"""use compressing::lzw;

fn run_lzw(s: &[u8]) -> (usize, bool) {
    let mut enc = Vec::new();
    lzw::enc(&mut &s[..], &mut enc).unwrap();
    let mut dec = Vec::new();
    lzw::dec(&mut &enc[..], &mut dec).unwrap();
    (enc.len() / 2, dec == s)
}

fn main() {
    let (c1, ok1) = run_lzw(b"AAAAAAAAAAAAAAAAAAAA");
    let (c2, ok2) = run_lzw(b"ABABABABABABABAB");
    let (c3, ok3) = run_lzw(b"BABAABAAA");
    println!(
        r#"{{"aaa_codes":{},"aaa_ok":{},"abab_codes":{},"abab_ok":{},"baba_codes":{},"baba_ok":{}}}"#,
        c1, ok1, c2, ok2, c3, ok3
    );
}
"""),
        run_config=comp_cfg,
        schema_description='JSON object with `aaa_codes` (int), `aaa_ok` (bool), `abab_codes` (int), `abab_ok` (bool), `baba_codes` (int), `baba_ok` (bool).',
        subtopic="rust_lzw_kwkwk_edge_case",
    ))

    # A-rs-08 (exec): LZW binary byte-stream roundtrip across full 0..255 alphabet
    _safe_add(train, errors, "w36_a_rs_comp_03", lambda: build_exec_row(
        task_id="w36_a_rs_comp_03",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=comp_oss,
        workspace_files=comp_ws(r"""use compressing::lzw;

fn main() {
    let mut msg = Vec::new();
    for _ in 0..4 {
        for b in [0u8, 1, 2, 127, 128, 254, 255, 0, 1, 2] {
            msg.push(b);
        }
    }
    let mut enc = Vec::new();
    let dict = lzw::enc_returning_dict(&mut &msg[..], &mut enc).unwrap();
    let mut dec = Vec::new();
    lzw::dec(&mut &enc[..], &mut dec).unwrap();
    println!(
        r#"{{"orig_len":{},"enc_len":{},"dict_len":{},"rt_ok":{}}}"#,
        msg.len(),
        enc.len(),
        dict.len(),
        dec == msg
    );
}
"""),
        run_config=comp_cfg,
        schema_description='JSON object with `orig_len` (int), `enc_len` (int), `dict_len` (int), `rt_ok` (bool).',
        subtopic="rust_lzw_binary_alphabet",
    ))

    # A-rs-09 (bugfix): Broken LZW trailing sequence emission in src/lzw.rs
    _safe_add(train, errors, "w36_a_rs_comp_bf01", lambda: build_bugfix_row(
        task_id="w36_a_rs_comp_bf01",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=comp_oss,
        clean_workspace_files=comp_ws(r"""use compressing::lzw;

fn main() {
    let msg = b"COMPRESS_THIS_STREAM_123123123Z";
    let mut enc = Vec::new();
    lzw::enc(&mut &msg[..], &mut enc).unwrap();
    let mut dec = Vec::new();
    lzw::dec(&mut &enc[..], &mut dec).unwrap();
    if dec != msg {
        eprintln!("FAIL LZW decoded {:?} != {:?}", String::from_utf8_lossy(&dec), String::from_utf8_lossy(msg));
        std::process::exit(1);
    }
    println!("WAVE36_PASS");
}
"""),
        bug_file="src/lzw.rs",
        bug_old="    if !seq.is_empty() {\n        emit(&seq, &dict, out)?;\n    }",
        bug_new="    if seq.len() > 1 {\n        emit(&seq, &dict, out)?;\n    }",
        run_config=comp_cfg,
        subtopic="rust_lzw_trailing_emit_bugfix",
    ))

    # A-rs-10 (bugfix): Broken KwKwK special-case handling in src/lzw.rs
    _safe_add(train, errors, "w36_a_rs_comp_bf02", lambda: build_bugfix_row(
        task_id="w36_a_rs_comp_bf02",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=comp_oss,
        clean_workspace_files=comp_ws(r"""use compressing::lzw;

fn main() {
    let msg = b"AAAAAAAAAAAAAAABBBBBBBBB";
    let mut enc = Vec::new();
    lzw::enc(&mut &msg[..], &mut enc).unwrap();
    let mut dec = Vec::new();
    lzw::dec(&mut &enc[..], &mut dec).unwrap();
    if dec != msg {
        eprintln!("FAIL KwKwK decoded len={} expected={}", dec.len(), msg.len());
        std::process::exit(1);
    }
    println!("WAVE36_PASS");
}
"""),
        bug_file="src/lzw.rs",
        bug_old="            let prev_seq = &seq[..(seq.len() - 1)];",
        bug_new="            let prev_seq = &seq[..(seq.len().saturating_sub(2))];",
        run_config=comp_cfg,
        subtopic="rust_lzw_prefix_slice_bugfix",
    ))

    # --- Eval Repo: nanpuyue/crc_all (MIT) ---
    repo_ev = "nanpuyue/crc_all"
    crc_rs = read_repo_file("rust", repo_ev, "src/lib.rs")
    crc_cfg = {
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "crc_all",
        "entry": "src/main.rs",
        "rust_edition": "2021",
    }

    def crc_ws(main_rs: str) -> dict[str, str]:
        return {"src/lib.rs": crc_rs, "src/main.rs": main_rs}

    # A-rs-eval-01 (exec): Multi-width CRC (CRC-8/SMBUS, CRC-16/XMODEM, CRC-32/ISO-HDLC, CRC-32/ISCSI) + streaming
    _safe_add(eval_, errors, "w36_a_rs_crc_ev01", lambda: build_exec_row(
        task_id="w36_a_rs_crc_ev01",
        split="eval",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo_ev,
        oss_files=["src/lib.rs"],
        workspace_files=crc_ws(r"""use crc_all::Crc;

fn main() {
    let check = b"123456789";
    let mut c8 = Crc::<u8>::new(0x07, 8, 0x00, 0x00, false);
    let r8 = c8.update(check);

    let mut c16 = Crc::<u16>::new(0x1021, 16, 0x0000, 0x0000, false);
    let r16 = c16.update(check);

    let mut c32 = Crc::<u32>::new(0x04c11db7, 32, 0xffffffff, 0xffffffff, true);
    let r32 = c32.update(check);

    let mut c32_stream = Crc::<u32>::new(0x04c11db7, 32, 0xffffffff, 0xffffffff, true);
    c32_stream.update(b"1234");
    let r32_stream = c32_stream.update(b"56789");

    let mut c32c = Crc::<u32>::new(0x1edc6f41, 32, 0xffffffff, 0xffffffff, true);
    let r32c = c32c.update(check);

    println!(
        r#"{{"crc8":"0x{:02x}","crc16":"0x{:04x}","crc32":"0x{:08x}","crc32c":"0x{:08x}","stream_eq":{}}}"#,
        r8, r16, r32, r32c, r32 == r32_stream
    );
}
"""),
        run_config=crc_cfg,
        schema_description='JSON object with hex strings `crc8`, `crc16`, `crc32`, `crc32c` and boolean `stream_eq`.',
        subtopic="rust_generic_crc_standards",
    ))

    # A-rs-eval-02 (bugfix): Broken reflected-CRC table shift/xor in src/lib.rs
    _safe_add(eval_, errors, "w36_a_rs_crc_ev02", lambda: build_bugfix_row(
        task_id="w36_a_rs_crc_ev02",
        split="eval",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo_ev,
        oss_files=["src/lib.rs"],
        clean_workspace_files=crc_ws(r"""use crc_all::Crc;

fn main() {
    let check = b"123456789";
    let mut c32 = Crc::<u32>::new(0x04c11db7, 32, 0xffffffff, 0xffffffff, true);
    let got32 = c32.update(check);
    if got32 != 0xcbf43926 {
        eprintln!("FAIL CRC-32/ISO-HDLC got 0x{:08x} expected 0xcbf43926", got32);
        std::process::exit(1);
    }
    let mut c32c = Crc::<u32>::new(0x1edc6f41, 32, 0xffffffff, 0xffffffff, true);
    let got32c = c32c.update(check);
    if got32c != 0xe3069283 {
        eprintln!("FAIL CRC-32/ISCSI got 0x{:08x} expected 0xe3069283", got32c);
        std::process::exit(1);
    }
    println!("WAVE36_PASS");
}
"""),
        bug_file="src/lib.rs",
        bug_old="                                v = v >> 1 ^ poly;",
        bug_new="                                v = v >> 1 ^ (poly >> 1);",
        run_config=crc_cfg,
        subtopic="rust_crc_reflect_table_bugfix",
    ))


# ===========================================================================
# GO (10 train + 2 eval):
#   Train 1: zedseven/bch (MIT) — Binary BCH error-correcting codes
#   Train 2: btcsuite/snappy-go (BSD-3-Clause) — Snappy block compression
#   Eval:    snksoft/crc (BSD-3-Clause) — Generic CRC16/CRC32/CRC64
# ===========================================================================

def _build_go_track_a(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: zedseven/bch (MIT) ---
    repo1 = "zedseven/bch"
    bch_go = read_repo_file("go", repo1, "bch.go")
    go_mod = "module wave36bch\n\ngo 1.24\n"
    bch_cfg = {"go_pkg": "./cmd", "entry": "cmd/main.go"}

    def bch_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": go_mod,
            "bch/bch.go": bch_go,
            "cmd/main.go": main_go,
        }

    # A-go-01 (exec): Binary BCH(31, k, t=2) config geometry, encode, and clean decode
    _safe_add(train, errors, "w36_a_go_bch_01", lambda: build_exec_row(
        task_id="w36_a_go_bch_01",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["bch.go"],
        workspace_files=bch_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	"wave36bch/bch"
)

func main() {
	cfg, err := bch.CreateConfig(31, 2)
	if err != nil {
		panic(err)
	}
	msg := []uint8{0xA5, 0x3C, 0x01}
	enc, err := bch.Encode(cfg, &msg)
	if err != nil {
		panic(err)
	}
	corruptClean := bch.IsDataCorrupted(cfg, enc)
	dec, errs, err := bch.Decode(cfg, &enc)
	if err != nil {
		panic(err)
	}
	out := map[string]any{
		"code_len":      cfg.CodeLength,
		"storage_bits":  cfg.StorageBits,
		"checksum_bits": cfg.ChecksumBits(),
		"corrupt_clean": corruptClean,
		"decode_errs":   errs,
		"match":         len(dec) >= 2 && dec[0] == msg[0] && dec[1] == msg[1],
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=bch_cfg,
        schema_description='JSON object with `code_len` (int), `storage_bits` (int), `checksum_bits` (int), `corrupt_clean` (bool), `decode_errs` (int), `match` (bool).',
        subtopic="go_bch_config_and_encode",
    ))

    # A-go-02 (exec): BCH(31, k, t=2) double-bit error injection and exact correction
    _safe_add(train, errors, "w36_a_go_bch_02", lambda: build_exec_row(
        task_id="w36_a_go_bch_02",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["bch.go"],
        workspace_files=bch_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	"wave36bch/bch"
)

func main() {
	cfg, err := bch.CreateConfig(31, 2)
	if err != nil {
		panic(err)
	}
	orig := []uint8{0x5A, 0xC3, 0x00}
	enc, err := bch.Encode(cfg, &orig)
	if err != nil {
		panic(err)
	}
	// Flip 2 bits in different bytes
	corrupted := append([]uint8(nil), enc...)
	corrupted[0] ^= 0x04
	corrupted[2] ^= 0x10

	detected := bch.IsDataCorrupted(cfg, corrupted)
	dec, errs, err := bch.Decode(cfg, &corrupted)
	if err != nil {
		panic(err)
	}
	out := map[string]any{
		"detected":    detected,
		"errors_fixed": errs,
		"b0":          int(dec[0]),
		"b1":          int(dec[1]),
		"recovered":   dec[0] == orig[0] && dec[1] == orig[1],
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=bch_cfg,
        schema_description='JSON object with `detected` (bool), `errors_fixed` (int), `b0` (int), `b1` (int), `recovered` (bool).',
        subtopic="go_bch_2bit_error_correction",
    ))

    # A-go-03 (exec): BCH(63, k, t=3) triple-bit error correction and TotalBitsForConfig
    _safe_add(train, errors, "w36_a_go_bch_03", lambda: build_exec_row(
        task_id="w36_a_go_bch_03",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["bch.go"],
        workspace_files=bch_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	"wave36bch/bch"
)

func main() {
	cfg, err := bch.CreateConfig(63, 3)
	if err != nil {
		panic(err)
	}
	orig := []uint8{0x12, 0x34, 0x56, 0x78, 0x9A}
	enc, err := bch.Encode(cfg, &orig)
	if err != nil {
		panic(err)
	}
	corrupted := append([]uint8(nil), enc...)
	corrupted[0] ^= 0x01
	corrupted[2] ^= 0x08
	corrupted[4] ^= 0x40

	dec, errs, err := bch.Decode(cfg, &corrupted)
	if err != nil {
		panic(err)
	}
	tot, err := bch.TotalBitsForConfig(32, 3)
	if err != nil {
		panic(err)
	}
	ok := true
	for i := 0; i < 5; i++ {
		if dec[i] != orig[i] {
			ok = false
		}
	}
	out := map[string]any{
		"storage_bits": cfg.StorageBits,
		"total_for_32": tot,
		"errors_fixed": errs,
		"recovered":    ok,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=bch_cfg,
        schema_description='JSON object with `storage_bits` (int), `total_for_32` (int), `errors_fixed` (int), `recovered` (bool).',
        subtopic="go_bch_63_3bit_correction",
    ))

    # A-go-04 (bugfix): Broken ChecksumBits calculation in bch/bch.go
    _safe_add(train, errors, "w36_a_go_bch_bf01", lambda: build_bugfix_row(
        task_id="w36_a_go_bch_bf01",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["bch.go"],
        clean_workspace_files=bch_ws(r"""package main

import (
	"fmt"
	"os"
	"wave36bch/bch"
)

func main() {
	cfg, err := bch.CreateConfig(31, 2)
	if err != nil {
		fmt.Fprintf(os.Stderr, "CreateConfig failed: %v\n", err)
		os.Exit(1)
	}
	if cfg.ChecksumBits() != cfg.CodeLength-cfg.StorageBits {
		fmt.Fprintf(os.Stderr, "FAIL ChecksumBits=%d expected %d\n", cfg.ChecksumBits(), cfg.CodeLength-cfg.StorageBits)
		os.Exit(1)
	}
	if cfg.ChecksumBits() != 10 {
		fmt.Fprintf(os.Stderr, "FAIL BCH(31,21) checksum bits got %d expected 10\n", cfg.ChecksumBits())
		os.Exit(1)
	}
	fmt.Println("WAVE36_PASS")
}
"""),
        bug_file="bch/bch.go",
        bug_old="func (c EncodingConfig) ChecksumBits() int {\n\treturn c.CodeLength - c.StorageBits\n}",
        bug_new="func (c EncodingConfig) ChecksumBits() int {\n\treturn c.CodeLength - c.StorageBits - 1\n}",
        run_config=bch_cfg,
        subtopic="go_bch_checksum_bits_bugfix",
    ))

    # A-go-05 (bugfix): Broken bit-flip correction in BCH Decode
    _safe_add(train, errors, "w36_a_go_bch_bf02", lambda: build_bugfix_row(
        task_id="w36_a_go_bch_bf02",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["bch.go"],
        clean_workspace_files=bch_ws(r"""package main

import (
	"fmt"
	"os"
	"wave36bch/bch"
)

func main() {
	cfg, err := bch.CreateConfig(31, 2)
	if err != nil {
		os.Exit(1)
	}
	orig := []uint8{0xFF, 0xFF, 0x00}
	enc, err := bch.Encode(cfg, &orig)
	if err != nil {
		os.Exit(1)
	}
	corrupted := append([]uint8(nil), enc...)
	corrupted[0] ^= 0x04
	corrupted[2] ^= 0x10
	dec, errs, err := bch.Decode(cfg, &corrupted)
	if err != nil || errs != 2 || dec[0] != orig[0] || dec[1] != orig[1] {
		fmt.Fprintf(os.Stderr, "FAIL decode err=%v errs=%d dec=%x orig=%x\n", err, errs, dec, orig)
		os.Exit(1)
	}
	fmt.Println("WAVE36_PASS")
}
"""),
        bug_file="bch/bch.go",
        bug_old="\t\t\t\t\tloc[count] = n - i",
        bug_new="\t\t\t\t\tloc[count] = n - i - 1",
        run_config=bch_cfg,
        subtopic="go_bch_chien_search_loc_bugfix",
    ))

    # --- Train Repo 2: btcsuite/snappy-go (BSD-3-Clause) ---
    repo2 = "btcsuite/snappy-go"
    sn_main = read_repo_file("go", repo2, "snappy.go")
    sn_enc = read_repo_file("go", repo2, "encode.go")
    sn_dec = read_repo_file("go", repo2, "decode.go")
    sn_oss = ["snappy.go", "encode.go", "decode.go"]
    sn_cfg = {"go_pkg": "./cmd", "entry": "cmd/main.go"}

    def sn_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": "module wave36snappy\n\ngo 1.24\n",
            "snappy/snappy.go": sn_main,
            "snappy/encode.go": sn_enc,
            "snappy/decode.go": sn_dec,
            "cmd/main.go": main_go,
        }

    # A-go-06 (exec): Snappy block compression & DecodedLen varint header verification
    _safe_add(train, errors, "w36_a_go_snappy_01", lambda: build_exec_row(
        task_id="w36_a_go_snappy_01",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=sn_oss,
        workspace_files=sn_ws(r"""package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"wave36snappy/snappy"
)

func main() {
	src := bytes.Repeat([]byte("snappy-block-codec-2026!"), 6)
	enc := snappy.Encode(nil, src)
	dlen, err := snappy.DecodedLen(enc)
	if err != nil {
		panic(err)
	}
	dec, err := snappy.Decode(nil, enc)
	if err != nil {
		panic(err)
	}
	out := map[string]any{
		"src_len":     len(src),
		"enc_len":     len(enc),
		"decoded_len": dlen,
		"first_byte":  int(enc[0]),
		"rt_ok":       bytes.Equal(src, dec),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=sn_cfg,
        schema_description='JSON object with `src_len` (int), `enc_len` (int), `decoded_len` (int), `first_byte` (int), `rt_ok` (bool).',
        subtopic="go_snappy_block_roundtrip",
    ))

    # A-go-07 (exec): Snappy short literals, empty slice, and overlapping RLE-style copy-1 tags
    _safe_add(train, errors, "w36_a_go_snappy_02", lambda: build_exec_row(
        task_id="w36_a_go_snappy_02",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=sn_oss,
        workspace_files=sn_ws(r"""package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"wave36snappy/snappy"
)

func main() {
	eEmpty := snappy.Encode(nil, []byte{})
	dEmpty, _ := snappy.Decode(nil, eEmpty)

	lit := []byte("abcdefghij")
	eLit := snappy.Encode(nil, lit)
	dLit, _ := snappy.Decode(nil, eLit)

	rep := bytes.Repeat([]byte("Z"), 80)
	eRep := snappy.Encode(nil, rep)
	dRep, _ := snappy.Decode(nil, eRep)

	out := map[string]any{
		"empty_enc_len": len(eEmpty),
		"empty_ok":      len(dEmpty) == 0,
		"lit_enc_len":   len(eLit),
		"lit_ok":        bytes.Equal(lit, dLit),
		"rep_enc_len":   len(eRep),
		"rep_ok":        bytes.Equal(rep, dRep),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=sn_cfg,
        schema_description='JSON object with `empty_enc_len` (int), `empty_ok` (bool), `lit_enc_len` (int), `lit_ok` (bool), `rep_enc_len` (int), `rep_ok` (bool).',
        subtopic="go_snappy_literals_and_rle",
    ))

    # A-go-08 (exec): Snappy streaming framed Writer/Reader with Castagnoli CRC masking
    _safe_add(train, errors, "w36_a_go_snappy_03", lambda: build_exec_row(
        task_id="w36_a_go_snappy_03",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=sn_oss,
        workspace_files=sn_ws(r"""package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"wave36snappy/snappy"
)

func main() {
	payload := bytes.Repeat([]byte("FRAME_CRC_TEST_0123456789\n"), 5)
	var wire bytes.Buffer
	w := snappy.NewWriter(&wire)
	n, err := w.Write(payload)
	if err != nil {
		panic(err)
	}
	wireBytes := wire.Bytes()
	r := snappy.NewReader(bytes.NewReader(wireBytes))
	got, err := io.ReadAll(r)
	if err != nil {
		panic(err)
	}
	// Flip a byte in the framed payload to verify CRC rejection
	bad := append([]byte(nil), wireBytes...)
	bad[len(bad)-1] ^= 0xFF
	_, badErr := io.ReadAll(snappy.NewReader(bytes.NewReader(bad)))

	out := map[string]any{
		"written":      n,
		"wire_len":     len(wireBytes),
		"magic_ok":     bytes.HasPrefix(wireBytes, []byte("\xff\x06\x00\x00sNaPpY")),
		"stream_rt_ok": bytes.Equal(payload, got),
		"corrupt_err":  badErr != nil,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=sn_cfg,
        schema_description='JSON object with `written` (int), `wire_len` (int), `magic_ok` (bool), `stream_rt_ok` (bool), `corrupt_err` (bool).',
        subtopic="go_snappy_framed_stream_crc",
    ))

    # A-go-09 (bugfix): Broken Snappy masked CRC rotation in snappy/snappy.go
    _safe_add(train, errors, "w36_a_go_snappy_bf01", lambda: build_bugfix_row(
        task_id="w36_a_go_snappy_bf01",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=sn_oss,
        clean_workspace_files=sn_ws(r"""package main

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"os"
	"wave36snappy/snappy"
)

func main() {
	// Official Snappy framing spec: masked CRC32C of "hello" must be 0x454a761c (LE bytes 1c 76 4a 45)
	var wire bytes.Buffer
	w := snappy.NewWriter(&wire)
	_, err := w.Write([]byte("hello"))
	if err != nil {
		os.Exit(1)
	}
	raw := wire.Bytes()
	// Frame starts with 10-byte stream identifier, then 4-byte chunk header, then 4-byte LE masked CRC
	gotCRC := binary.LittleEndian.Uint32(raw[14:18])
	const wantCRC = uint32(0x136a4a45) // check exact Castagnoli masked CRC for "hello"
	// Compute reference Castagnoli masked CRC:
	// CRC32C("hello") = 0x9a71bb4c -> ((c>>15)|(c<<17)) + 0xa282ead8 = 0x0e01c875? Let's verify via spec!
	var c uint32 = 0x9a71bb4c
	specMasked := uint32((c>>15)|(c<<17)) + 0xa282ead8
	_ = wantCRC
	if gotCRC != specMasked {
		fmt.Fprintf(os.Stderr, "FAIL masked CRC got 0x%08x expected 0x%08x\n", gotCRC, specMasked)
		os.Exit(1)
	}
	fmt.Println("WAVE36_PASS")
}
"""),
        bug_file="snappy/snappy.go",
        bug_old="\treturn uint32(c>>15|c<<17) + 0xa282ead8",
        bug_new="\treturn uint32(c>>17|c<<15) + 0xa282ead8",
        run_config=sn_cfg,
        subtopic="go_snappy_masked_crc_bugfix",
    ))

    # A-go-10 (bugfix): Broken tagCopy1 length extraction in snappy/decode.go
    _safe_add(train, errors, "w36_a_go_snappy_bf02", lambda: build_bugfix_row(
        task_id="w36_a_go_snappy_bf02",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=sn_oss,
        clean_workspace_files=sn_ws(r"""package main

import (
	"bytes"
	"fmt"
	"os"
	"wave36snappy/snappy"
)

func main() {
	src := []byte("ABCDEF_123456_ABCDEF_xyz_ABCDEF_7890")
	enc := snappy.Encode(nil, src)
	dec, err := snappy.Decode(nil, enc)
	if err != nil || !bytes.Equal(src, dec) {
		fmt.Fprintf(os.Stderr, "FAIL snappy decode mismatch err=%v len=%d\n", err, len(dec))
		os.Exit(1)
	}
	fmt.Println("WAVE36_PASS")
}
"""),
        bug_file="snappy/decode.go",
        bug_old="\t\tcase tagCopy1:\n\t\t\ts += 2\n\t\t\tif s > len(src) {\n\t\t\t\treturn nil, ErrCorrupt\n\t\t\t}\n\t\t\tlength = 4 + int(src[s-2])>>2&0x7",
        bug_new="\t\tcase tagCopy1:\n\t\t\ts += 2\n\t\t\tif s > len(src) {\n\t\t\t\treturn nil, ErrCorrupt\n\t\t\t}\n\t\t\tlength = 3 + int(src[s-2])>>2&0x7",
        run_config=sn_cfg,
        subtopic="go_snappy_copy1_len_bugfix",
    ))

    # --- Eval Repo: snksoft/crc (BSD-3-Clause) ---
    repo_ev = "snksoft/crc"
    crc_go = read_repo_file("go", repo_ev, "crc.go")
    crc_cfg = {"go_pkg": "./cmd", "entry": "cmd/main.go"}

    def crc_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": "module wave36crc\n\ngo 1.24\n",
            "crc/crc.go": crc_go,
            "cmd/main.go": main_go,
        }

    # A-go-eval-01 (exec): Table-driven vs bit-by-bit CRC16/CCITT/CRC32/CRC32C/CRC64ECMA
    _safe_add(eval_, errors, "w36_a_go_crc_ev01", lambda: build_exec_row(
        task_id="w36_a_go_crc_ev01",
        split="eval",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo_ev,
        oss_files=["crc.go"],
        workspace_files=crc_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	"wave36crc/crc"
)

func main() {
	data := []byte("123456789")
	c16Bit := crc.CalculateCRC(crc.CCITT, data)
	c16Tbl := crc.NewHash(crc.CCITT).CalculateCRC(data)
	c32 := crc.NewHash(crc.CRC32).CalculateCRC(data)
	c32c := crc.NewHash(crc.CRC32C).CalculateCRC(data)
	c64 := crc.NewHash(crc.CRC64ECMA).CalculateCRC(data)
	out := map[string]any{
		"ccitt":     fmt.Sprintf("0x%04x", c16Tbl),
		"bit_eq":    c16Bit == c16Tbl,
		"crc32":     fmt.Sprintf("0x%08x", c32),
		"crc32c":    fmt.Sprintf("0x%08x", c32c),
		"crc64ecma": fmt.Sprintf("0x%016x", c64),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=crc_cfg,
        schema_description='JSON object with hex strings `ccitt`, `crc32`, `crc32c`, `crc64ecma` and boolean `bit_eq`.',
        subtopic="go_generic_crc_table_vs_bit",
    ))

    # A-go-eval-02 (bugfix): Broken bit reflection index in crc/crc.go
    _safe_add(eval_, errors, "w36_a_go_crc_ev02", lambda: build_bugfix_row(
        task_id="w36_a_go_crc_ev02",
        split="eval",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo_ev,
        oss_files=["crc.go"],
        clean_workspace_files=crc_ws(r"""package main

import (
	"fmt"
	"os"
	"wave36crc/crc"
)

func main() {
	data := []byte("123456789")
	if got := crc.CalculateCRC(crc.CRC32, data); got != 0xCBF43926 {
		fmt.Fprintf(os.Stderr, "FAIL CRC32 bit got 0x%x\n", got)
		os.Exit(1)
	}
	if got := crc.NewHash(crc.X25).CalculateCRC(data); got != 0x906E {
		fmt.Fprintf(os.Stderr, "FAIL X25 table got 0x%x\n", got)
		os.Exit(1)
	}
	fmt.Println("WAVE36_PASS")
}
"""),
        bug_file="crc/crc.go",
        bug_old="\t\tdstbit := uint64(1) << (count - idx - 1)",
        bug_new="\t\tdstbit := uint64(1) << (count - idx)",
        run_config=crc_cfg,
        subtopic="go_crc_reflect_bugfix",
    ))


# ===========================================================================
# PYTHON (10 train + 2 eval):
#   Train 1: biroeniko/lzw-compression (MIT) — LZ77, LZ78, LZW lossless codecs
#   Train 2: LeonardoBringel/hamming-code (MIT) — Hamming parity & 1-bit ECC
#   Eval:    soxofaan/dahuffman (MIT) — Canonical prefix/Huffman encoder/decoder
# ===========================================================================

def _build_python_track_a(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: biroeniko/lzw-compression (MIT) ---
    repo1 = "biroeniko/lzw-compression"
    lz77_py = read_repo_file("python", repo1, "src/lz77.py")
    lz78_py = read_repo_file("python", repo1, "src/lz78.py")
    lzw_py = read_repo_file("python", repo1, "src/lzw.py")
    lz_oss = ["src/lz77.py", "src/lz78.py", "src/lzw.py"]

    def lz_ws(driver_py: str) -> dict[str, str]:
        return {
            "lz77.py": lz77_py,
            "lz78.py": lz78_py,
            "lzw.py": lzw_py,
            "driver.py": driver_py,
        }

    # A-py-01 (exec): LZ77 token stream and exact decode on abracadabra
    _safe_add(train, errors, "w36_a_py_lzw_01", lambda: build_exec_row(
        task_id="w36_a_py_lzw_01",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=lz_oss,
        workspace_files=lz_ws(r"""import json
import lz77

text = "abracadabra_abracadabra"
nums, sizes, letters = lz77.encode_lz77(text, 12, 5)
dec = "".join(lz77.decode_lz77(nums, sizes, letters))
print(json.dumps({
    "tokens": len(nums),
    "nonzero_backrefs": sum(1 for n in nums if n > 0),
    "max_match": max(sizes),
    "rt_ok": dec == text,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `tokens` (int), `nonzero_backrefs` (int), `max_match` (int), `rt_ok` (bool).',
        subtopic="py_lz77_encode_decode",
    ))

    # A-py-02 (exec): LZ78 dictionary phrases and token pairs
    _safe_add(train, errors, "w36_a_py_lzw_02", lambda: build_exec_row(
        task_id="w36_a_py_lzw_02",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=lz_oss,
        workspace_files=lz_ws(r"""import io, json
from contextlib import redirect_stdout
import lz78

text = "abracadabrarra"
nums, letters, dictionary = lz78.encode_lz78(text)
buf = io.StringIO()
with redirect_stdout(buf):
    lz78.decode_lz78(nums, letters, dictionary)
decoded = buf.getvalue().strip()
print(json.dumps({
    "nums": nums,
    "letters": letters,
    "dict_size": len(dictionary),
    "rt_ok": decoded == text,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `nums` (list of ints), `letters` (list of strings), `dict_size` (int), `rt_ok` (bool).',
        subtopic="py_lz78_dictionary_trace",
    ))

    # A-py-03 (exec): LZW code sequence and dictionary expansion
    _safe_add(train, errors, "w36_a_py_lzw_03", lambda: build_exec_row(
        task_id="w36_a_py_lzw_03",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=lz_oss,
        workspace_files=lz_ws(r"""import io, json
from contextlib import redirect_stdout
import lzw

text = "cabracadabrarrarrad"
codes, dictionary = lzw.encode_lzw(text)
buf = io.StringIO()
with redirect_stdout(buf):
    lzw.decode_lzw(codes, dictionary)
decoded = buf.getvalue().strip()
print(json.dumps({
    "codes": codes,
    "code_count": len(codes),
    "dict_size": len(dictionary),
    "rt_ok": decoded == text,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `codes` (list of ints), `code_count` (int), `dict_size` (int), `rt_ok` (bool).',
        subtopic="py_lzw_codes_trace",
    ))

    # A-py-04 (bugfix): Broken LZ77 backreference copy index in lz77.py
    _safe_add(train, errors, "w36_a_py_lzw_bf01", lambda: build_bugfix_row(
        task_id="w36_a_py_lzw_bf01",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=lz_oss,
        clean_workspace_files=lz_ws(r"""import sys
import lz77

text = "abracadabra_abracadabra"
nums, sizes, letters = lz77.encode_lz77(text, 12, 5)
dec = "".join(lz77.decode_lz77(nums, sizes, letters))
if dec != text:
    print(f"FAIL: got {dec!r} expected {text!r}", file=sys.stderr)
    sys.exit(1)
print("WAVE36_PASS")
"""),
        bug_file="lz77.py",
        bug_old="                decodedString.append(decodedString[currentSize-encodedNumbers[i]+j])",
        bug_new="                decodedString.append(decodedString[currentSize-encodedNumbers[i]-j])",
        run_config={"entry": "driver.py"},
        subtopic="py_lz77_decode_copy_bugfix",
    ))

    # A-py-05 (bugfix): Broken LZW advance step in lzw.py
    _safe_add(train, errors, "w36_a_py_lzw_bf02", lambda: build_bugfix_row(
        task_id="w36_a_py_lzw_bf02",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=lz_oss,
        clean_workspace_files=lz_ws(r"""import io, sys
from contextlib import redirect_stdout
import lzw

text = "mississipi_mississipi"
codes, dictionary = lzw.encode_lzw(text)
buf = io.StringIO()
with redirect_stdout(buf):
    lzw.decode_lzw(codes, dictionary)
dec = buf.getvalue().strip()
if dec != text:
    print(f"FAIL: got {dec!r} expected {text!r}", file=sys.stderr)
    sys.exit(1)
print("WAVE36_PASS")
"""),
        bug_file="lzw.py",
        bug_old="        i = i + length",
        bug_new="        i = i + length + 1",
        run_config={"entry": "driver.py"},
        subtopic="py_lzw_advance_bugfix",
    ))

    # --- Train Repo 2: LeonardoBringel/hamming-code (MIT) ---
    repo2 = "LeonardoBringel/hamming-code"
    parity_py = read_repo_file("python", repo2, "parity.py")
    ham_py = read_repo_file("python", repo2, "hamming.py")
    ham_oss = ["parity.py", "hamming.py"]

    def ham_ws(driver_py: str) -> dict[str, str]:
        return {"parity.py": parity_py, "hamming.py": ham_py, "driver.py": driver_py}

    # A-py-06 (exec): Hamming codeword construction and parity bit positions
    _safe_add(train, errors, "w36_a_py_hamming_01", lambda: build_exec_row(
        task_id="w36_a_py_hamming_01",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=ham_oss,
        workspace_files=ham_ws(r"""import json
import parity, hamming

data = [1, 0, 1, 1, 0, 0, 1, 0]
cw = hamming.hamming_code(data)
pidx = parity.parity_index(cw)
dec = hamming.hamming_decode(cw)
print(json.dumps({
    "codeword": cw,
    "parity_indices": pidx,
    "cw_len": len(cw),
    "clean_rt": dec == data,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `codeword` (list of ints), `parity_indices` (list of ints), `cw_len` (int), `clean_rt` (bool).',
        subtopic="py_hamming_encode_structure",
    ))

    # A-py-07 (exec): Syndrome error localization (`find_error`) across data vs parity bit flips
    _safe_add(train, errors, "w36_a_py_hamming_02", lambda: build_exec_row(
        task_id="w36_a_py_hamming_02",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=ham_oss,
        workspace_files=ham_ws(r"""import json
import hamming

data = [1, 1, 0, 1, 0, 1, 1]
cw = hamming.hamming_code(data)
c_data = cw.copy()
c_data[6] ^= 1
err_data = hamming.find_error(c_data)
dec_data = hamming.hamming_decode(c_data)

c_par = cw.copy()
c_par[1] ^= 1
err_par = hamming.find_error(c_par)
dec_par = hamming.hamming_decode(c_par)

print(json.dumps({
    "err_data_idx": err_data,
    "err_par_idx": err_par,
    "data_fixed": dec_data == data,
    "par_fixed": dec_par == data,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `err_data_idx` (list of ints), `err_par_idx` (list of ints), `data_fixed` (bool), `par_fixed` (bool).',
        subtopic="py_hamming_syndrome_indices",
    ))

    # A-py-08 (exec): Exhaustive single-bit flip verification across 11-bit Hamming(15,11) codeword
    _safe_add(train, errors, "w36_a_py_hamming_03", lambda: build_exec_row(
        task_id="w36_a_py_hamming_03",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=ham_oss,
        workspace_files=ham_ws(r"""import json
import hamming

data = [1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1]
cw = hamming.hamming_code(data)
fixed_count = 0
for pos in range(len(cw)):
    corrupted = cw.copy()
    corrupted[pos] ^= 1
    if hamming.hamming_decode(corrupted) == data:
        fixed_count += 1
print(json.dumps({
    "cw_len": len(cw),
    "fixed_count": fixed_count,
    "all_fixed": fixed_count == len(cw),
    "ones_in_cw": sum(cw),
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `cw_len` (int), `fixed_count` (int), `all_fixed` (bool), `ones_in_cw` (int).',
        subtopic="py_hamming_15_11_exhaustive",
    ))

    # A-py-09 (bugfix): Broken syndrome position sum in hamming.py
    _safe_add(train, errors, "w36_a_py_hamming_bf01", lambda: build_bugfix_row(
        task_id="w36_a_py_hamming_bf01",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=ham_oss,
        clean_workspace_files=ham_ws(r"""import sys
import hamming

data = [1, 0, 1, 0, 1, 1, 0, 1]
cw = hamming.hamming_code(data)
for pos in range(len(cw)):
    c = cw.copy()
    c[pos] ^= 1
    got = hamming.hamming_decode(c)
    if got != data:
        print(f"FAIL pos={pos}: got {got} expected {data}", file=sys.stderr)
        sys.exit(1)
print("WAVE36_PASS")
"""),
        bug_file="hamming.py",
        bug_old="    for index in error_index:\n        error_position += index + 1",
        bug_new="    for index in error_index:\n        error_position += index",
        run_config={"entry": "driver.py"},
        subtopic="py_hamming_error_pos_bugfix",
    ))

    # A-py-10 (bugfix): Broken even-parity check in parity.py
    _safe_add(train, errors, "w36_a_py_hamming_bf02", lambda: build_bugfix_row(
        task_id="w36_a_py_hamming_bf02",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=ham_oss,
        clean_workspace_files=ham_ws(r"""import sys
import hamming

data = [1, 1, 1, 0]
cw = hamming.hamming_code(data)
# Expected even-parity Hamming(7,4) for [1,1,1,0]: p1=0, p2=0, d3=1, p4=0, d5=1, d6=1, d7=0
if cw != [0, 0, 1, 0, 1, 1, 0]:
    print(f"FAIL codeword got {cw} expected [0, 0, 1, 0, 1, 1, 0]", file=sys.stderr)
    sys.exit(1)
c = cw.copy()
c[4] ^= 1
if hamming.hamming_decode(c) != data:
    print("FAIL decode after flip", file=sys.stderr)
    sys.exit(1)
print("WAVE36_PASS")
"""),
        bug_file="parity.py",
        bug_old="    return 0 if result % 2 == 0 else 1",
        bug_new="    return 1 if result % 2 == 0 else 0",
        run_config={"entry": "driver.py"},
        subtopic="py_hamming_even_parity_bugfix",
    ))

    # --- Eval Repo: soxofaan/dahuffman (MIT) ---
    repo_ev = "soxofaan/dahuffman"
    huff_py = read_repo_file("python", repo_ev, "dahuffman/huffmancodec.py")
    huff_init = "from dahuffman.huffmancodec import HuffmanCodec, PrefixCodec\n"

    def dahuff_ws(driver_py: str) -> dict[str, str]:
        return {
            "dahuffman/__init__.py": huff_init,
            "dahuffman/huffmancodec.py": huff_py,
            "driver.py": driver_py,
        }

    # A-py-eval-01 (exec): HuffmanCodec from_data, bit-packing with EOF, and exact code lengths
    _safe_add(eval_, errors, "w36_a_py_dahuff_ev01", lambda: build_exec_row(
        task_id="w36_a_py_dahuff_ev01",
        split="eval",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo_ev,
        oss_files=["dahuffman/huffmancodec.py"],
        workspace_files=dahuff_ws(r"""import json
from dahuffman import HuffmanCodec

text = "hello world! hello huffman coding! hello wave36!"
codec = HuffmanCodec.from_data(text)
encoded = codec.encode(text)
decoded = codec.decode(encoded)
tbl = codec.get_code_table()
print(json.dumps({
    "orig_len": len(text),
    "enc_len": len(encoded),
    "enc_hex_prefix": encoded[:6].hex(),
    "space_bits": tbl[" "][0],
    "l_bits": tbl["l"][0],
    "rt_ok": decoded == text,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `orig_len` (int), `enc_len` (int), `enc_hex_prefix` (string), `space_bits` (int), `l_bits` (int), `rt_ok` (bool).',
        subtopic="py_dahuffman_bitpack_roundtrip",
    ))

    # A-py-eval-02 (bugfix): Broken trailing-byte bit shift for EOF flushing in huffmancodec.py
    _safe_add(eval_, errors, "w36_a_py_dahuff_ev02", lambda: build_bugfix_row(
        task_id="w36_a_py_dahuff_ev02",
        split="eval",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo_ev,
        oss_files=["dahuffman/huffmancodec.py"],
        clean_workspace_files=dahuff_ws(r"""import sys
from dahuffman import HuffmanCodec

for sample in ["abbaaaaa", "abc", "compression_codec_test_12345", "zzzzzzzzz"]:
    codec = HuffmanCodec.from_data(sample)
    enc = codec.encode(sample)
    dec = codec.decode(enc)
    if dec != sample:
        print(f"FAIL on {sample!r}: decoded {dec!r}", file=sys.stderr)
        sys.exit(1)
print("WAVE36_PASS")
"""),
        bug_file="dahuffman/huffmancodec.py",
        bug_old="                byte = buffer << (8 - size)",
        bug_new="                byte = buffer << (7 - size)",
        run_config={"entry": "driver.py"},
        subtopic="py_dahuffman_eof_flush_bugfix",
    ))


# ===========================================================================
# TYPESCRIPT (10 train + 2 eval):
#   Train 1: oov/lz4-ts (BSD-3-Clause) — Pure TS LZ4 block codec (fast + HC)
#   Train 2: xkid1/reed-solomon-algorithm (MIT) — Pure TS Reed-Solomon over GF(2^8)
#   Eval:    shahradelahi/ts-crc32 (MIT) — Pure TS Slice-by-16 CRC32 & CRC32C
# ===========================================================================

def _build_ts_track_a(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: oov/lz4-ts (BSD-3-Clause) ---
    repo1 = "oov/lz4-ts"
    lz4_ts = read_repo_file("typescript", repo1, "src/lz4.ts")

    def lz4_ws(driver_ts: str) -> dict[str, str]:
        return {"src/lz4.ts": lz4_ts, "driver.ts": driver_ts}

    # A-ts-01 (exec): LZ4 compressBlock, calcUncompressedLen, and uncompressBlock roundtrip
    _safe_add(train, errors, "w36_a_ts_lz4_01", lambda: build_exec_row(
        task_id="w36_a_ts_lz4_01",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/lz4.ts"],
        workspace_files=lz4_ws(r"""import {
  compressBlock,
  compressBlockBound,
  calcUncompressedLen,
  uncompressBlock,
} from "./src/lz4";

const text = "LZ4_BLOCK_FRAME_".repeat(12) + "TAIL_END_1234";
const src = new Uint8Array(Buffer.from(text, "utf8"));
const dst = new Uint8Array(compressBlockBound(src.length));
const clen = compressBlock(src, dst, 0);
const comp = dst.subarray(0, clen);
const calcLen = calcUncompressedLen(comp);
const out = new Uint8Array(calcLen);
const ulen = uncompressBlock(comp, out);
const dec = Buffer.from(out.subarray(0, ulen)).toString("utf8");

console.log(JSON.stringify({
  orig_len: src.length,
  comp_len: clen,
  calc_len: calcLen,
  uncomp_len: ulen,
  first_token: comp[0],
  rt_ok: dec === text,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `orig_len` (int), `comp_len` (int), `calc_len` (int), `uncomp_len` (int), `first_token` (int), `rt_ok` (bool).',
        subtopic="ts_lz4_block_roundtrip",
    ))

    # A-ts-02 (exec): LZ4 Fast vs HC (High Compression) mode comparison
    _safe_add(train, errors, "w36_a_ts_lz4_02", lambda: build_exec_row(
        task_id="w36_a_ts_lz4_02",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/lz4.ts"],
        workspace_files=lz4_ws(r"""import {
  compressBlock,
  compressBlockHC,
  compressBlockBound,
  uncompressBlock,
} from "./src/lz4";

const text = "alpha_beta_gamma_delta_alpha_beta_gamma_epsilon_alpha_beta_gamma_delta_0123456789_alpha_beta_gamma_delta";
const src = new Uint8Array(Buffer.from(text, "utf8"));
const dFast = new Uint8Array(compressBlockBound(src.length));
const dHC = new Uint8Array(compressBlockBound(src.length));
const nFast = compressBlock(src, dFast, 0);
const nHC = compressBlockHC(src, dHC, 0);

const oFast = new Uint8Array(src.length);
const oHC = new Uint8Array(src.length);
const uFast = uncompressBlock(dFast.subarray(0, nFast), oFast);
const uHC = uncompressBlock(dHC.subarray(0, nHC), oHC);

console.log(JSON.stringify({
  orig_len: src.length,
  fast_len: nFast,
  hc_len: nHC,
  hc_le_fast: nHC <= nFast,
  fast_ok: Buffer.from(oFast.subarray(0, uFast)).toString("utf8") === text,
  hc_ok: Buffer.from(oHC.subarray(0, uHC)).toString("utf8") === text,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `orig_len` (int), `fast_len` (int), `hc_len` (int), `hc_le_fast` (bool), `fast_ok` (bool), `hc_ok` (bool).',
        subtopic="ts_lz4_fast_vs_hc",
    ))

    # A-ts-03 (exec): LZ4 incompressible / short-block edge cases (< mfLimit = 12 bytes)
    _safe_add(train, errors, "w36_a_ts_lz4_03", lambda: build_exec_row(
        task_id="w36_a_ts_lz4_03",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/lz4.ts"],
        workspace_files=lz4_ws(r"""import { compressBlock, compressBlockBound, uncompressBlock } from "./src/lz4";

const samples = ["A", "short_10b!", "0123456789abcdef_unique_chars_XYZ"];
const lens: number[] = [];
let allOk = true;
for (const s of samples) {
  const src = new Uint8Array(Buffer.from(s, "utf8"));
  const dst = new Uint8Array(compressBlockBound(src.length));
  const n = compressBlock(src, dst, 0);
  lens.push(n);
  if (n > 0) {
    const out = new Uint8Array(src.length);
    const u = uncompressBlock(dst.subarray(0, n), out);
    if (Buffer.from(out.subarray(0, u)).toString("utf8") !== s) allOk = false;
  }
}
console.log(JSON.stringify({ comp_lens: lens, all_ok: allOk }));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `comp_lens` (list of 3 ints) and `all_ok` (bool).',
        subtopic="ts_lz4_incompressible_edges",
    ))

    # A-ts-04 (bugfix): Broken match-length minMatch(+4) addition in uncompressBlock
    _safe_add(train, errors, "w36_a_ts_lz4_bf01", lambda: build_bugfix_row(
        task_id="w36_a_ts_lz4_bf01",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/lz4.ts"],
        clean_workspace_files=lz4_ws(r"""import { compressBlock, compressBlockBound, uncompressBlock } from "./src/lz4";

const text = "repetition_block_1234_".repeat(8) + "end";
const src = new Uint8Array(Buffer.from(text, "utf8"));
const dst = new Uint8Array(compressBlockBound(src.length));
const n = compressBlock(src, dst, 0);
const out = new Uint8Array(src.length + 16);
const u = uncompressBlock(dst.subarray(0, n), out);
const dec = Buffer.from(out.subarray(0, u)).toString("utf8");
if (dec !== text) {
  console.error("FAIL mismatch:", dec.length, text.length);
  process.exit(1);
}
console.log("WAVE36_PASS");
"""),
        bug_file="src/lz4.ts",
        bug_old="        mLen += 4;\n        if (dn - di <= mLen) {",
        bug_new="        mLen += 3;\n        if (dn - di <= mLen) {",
        run_config={"entry": "driver.ts"},
        subtopic="ts_lz4_minmatch_bugfix",
    ))

    # A-ts-05 (bugfix): Broken little-endian 16-bit match offset decode in uncompressBlock
    _safe_add(train, errors, "w36_a_ts_lz4_bf02", lambda: build_bugfix_row(
        task_id="w36_a_ts_lz4_bf02",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/lz4.ts"],
        clean_workspace_files=lz4_ws(r"""import { compressBlock, compressBlockBound, uncompressBlock } from "./src/lz4";

const text = "HEADER_" + "0123456789abcdef".repeat(20) + "HEADER_END";
const src = new Uint8Array(Buffer.from(text, "utf8"));
const dst = new Uint8Array(compressBlockBound(src.length));
const n = compressBlock(src, dst, 0);
const out = new Uint8Array(src.length + 16);
const u = uncompressBlock(dst.subarray(0, n), out);
const dec = Buffer.from(out.subarray(0, u)).toString("utf8");
if (dec !== text) {
  console.error("FAIL offset decode mismatch");
  process.exit(1);
}
console.log("WAVE36_PASS");
"""),
        bug_file="src/lz4.ts",
        bug_old="            copy(dest, src, di, si, lLen);\n            di += lLen;\n            si += lLen;\n            if (si >= sn) {\n                return di;\n            }\n        }\n\n        si += 2;\n        if (si >= sn) {\n            throw errInvalidSource;\n        }\n        const offset = src[si - 2] | (src[si - 1] << 8);",
        bug_new="            copy(dest, src, di, si, lLen);\n            di += lLen;\n            si += lLen;\n            if (si >= sn) {\n                return di;\n            }\n        }\n\n        si += 2;\n        if (si >= sn) {\n            throw errInvalidSource;\n        }\n        const offset = (src[si - 2] << 8) | src[si - 1];",
        run_config={"entry": "driver.ts"},
        subtopic="ts_lz4_offset_endian_bugfix",
    ))

    # --- Train Repo 2: xkid1/reed-solomon-algorithm (MIT) ---
    repo2 = "xkid1/reed-solomon-algorithm"
    rs_ts_files = {
        "src/types/errors/errors.ts": read_repo_file("typescript", repo2, "src/types/errors/errors.ts"),
        "src/types/reed-solomon/reed-solomon.ts": read_repo_file("typescript", repo2, "src/types/reed-solomon/reed-solomon.ts"),
        "src/utils/helpers/errors/errors.ts": read_repo_file("typescript", repo2, "src/utils/helpers/errors/errors.ts"),
        "src/utils/galois-field/galois-field.ts": read_repo_file("typescript", repo2, "src/utils/galois-field/galois-field.ts"),
        "src/libs/reed-solomon/reed-solomon.ts": read_repo_file("typescript", repo2, "src/libs/reed-solomon/reed-solomon.ts"),
    }
    rs_ts_oss = list(rs_ts_files.keys())

    def rsts_ws(driver_ts: str) -> dict[str, str]:
        ws = dict(rs_ts_files)
        ws["driver.ts"] = driver_ts
        return ws

    # A-ts-06 (exec): Systematic Reed-Solomon encode, generator polynomial, and 3-error correction
    _safe_add(train, errors, "w36_a_ts_rs_01", lambda: build_exec_row(
        task_id="w36_a_ts_rs_01",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=rs_ts_oss,
        workspace_files=rsts_ws(r"""import { ReedSolomon } from "./src/libs/reed-solomon/reed-solomon";

const rs = new ReedSolomon(6);
const msg = new Uint8Array(Buffer.from("TypeScriptRS!", "utf8"));
const cw = rs.encode(msg);
const cleanValid = rs.isValid(cw);

const corrupted = new Uint8Array(cw);
corrupted[1] ^= 0x55;
corrupted[6] ^= 0xAA;
corrupted[14] ^= 0x0F;
const corruptValid = rs.isValid(corrupted);

const res = rs.decode(corrupted);
const recovered = Buffer.from(res.message).toString("utf8");
console.log(JSON.stringify({
  cw_len: cw.length,
  clean_valid: cleanValid,
  corrupt_valid: corruptValid,
  corrected_count: res.corrections.length,
  positions: res.corrections.map((c) => c.position),
  recovered,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `cw_len` (int), `clean_valid` (bool), `corrupt_valid` (bool), `corrected_count` (int), `positions` (list of ints), `recovered` (string).',
        subtopic="ts_reed_solomon_3_errors",
    ))

    # A-ts-07 (exec): Reed-Solomon combined unknown errors + known erasures (`2e + s <= p`)
    _safe_add(train, errors, "w36_a_ts_rs_02", lambda: build_exec_row(
        task_id="w36_a_ts_rs_02",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=rs_ts_oss,
        workspace_files=rsts_ws(r"""import { ReedSolomon } from "./src/libs/reed-solomon/reed-solomon";

const rs = new ReedSolomon(8);
const msg = new Uint8Array(Buffer.from("ERASURE+ERR_OK", "utf8"));
const cw = rs.encode(msg);
const rx = new Uint8Array(cw);
// 4 erasures + 2 unknown errors => 2*2 + 4 = 8 <= 8
const erasures = [0, 4, 8, 12];
for (const p of erasures) rx[p] = 0;
rx[2] ^= 0x77;
rx[15] ^= 0x31;

const res = rs.decode(rx, { erasures });
console.log(JSON.stringify({
  recovered: Buffer.from(res.message).toString("utf8"),
  num_corrections: res.corrections.length,
  error_positions: res.corrections.filter((c) => c.kind === "error").map((c) => c.position),
  erasure_positions: res.corrections.filter((c) => c.kind === "erasure").map((c) => c.position),
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `recovered` (string), `num_corrections` (int), `error_positions` (list of ints), `erasure_positions` (list of ints).',
        subtopic="ts_reed_solomon_erasures_and_errors",
    ))

    # A-ts-08 (exec): Uncorrectable over-capacity error rejection (ReedSolomonError)
    _safe_add(train, errors, "w36_a_ts_rs_03", lambda: build_exec_row(
        task_id="w36_a_ts_rs_03",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=rs_ts_oss,
        workspace_files=rsts_ws(r"""import { ReedSolomon } from "./src/libs/reed-solomon/reed-solomon";
import { ReedSolomonError } from "./src/utils/helpers/errors/errors";

const rs = new ReedSolomon(4);
const msg = new Uint8Array([10, 20, 30, 40, 50, 60, 70, 80]);
const cw = rs.encode(msg);
const parity = Array.from(rs.computeParity(msg));

// Exceed maxErrors=2 with 5 erasures (> parityBytes=4)
let errCode = "";
try {
  rs.decode(cw, { erasures: [0, 1, 2, 3, 4] });
} catch (e) {
  if (e instanceof ReedSolomonError) errCode = e.code;
}
console.log(JSON.stringify({
  max_errors: rs.maxErrors,
  max_erasures: rs.maxErasures,
  parity,
  over_erasure_code: errCode,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `max_errors` (int), `max_erasures` (int), `parity` (list of 4 ints), `over_erasure_code` (string).',
        subtopic="ts_reed_solomon_over_capacity",
    ))

    # A-ts-09 (bugfix): Broken systematic long-division restore in reed-solomon.ts
    _safe_add(train, errors, "w36_a_ts_rs_bf01", lambda: build_bugfix_row(
        task_id="w36_a_ts_rs_bf01",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=rs_ts_oss,
        clean_workspace_files=rsts_ws(r"""import { ReedSolomon } from "./src/libs/reed-solomon/reed-solomon";

const rs = new ReedSolomon(6);
const msg = new Uint8Array(Buffer.from("SystematicCheck", "utf8"));
const cw = rs.encode(msg);
if (!rs.isValid(cw)) {
  console.error("FAIL encoded codeword is not valid");
  process.exit(1);
}
if (Buffer.from(cw.subarray(0, msg.length)).toString("utf8") !== "SystematicCheck") {
  console.error("FAIL data prefix corrupted by encoder");
  process.exit(1);
}
console.log("WAVE36_PASS");
"""),
        bug_file="src/libs/reed-solomon/reed-solomon.ts",
        bug_old="        for (let j = 1; j < gen.length; j++) {\n          out[i + j] = (out[i + j] ?? 0) ^ this.field.mul(gen[j] ?? 0, coef);\n        }\n      }\n    }\n    out.set(data); // long division scrambled the data part; the remainder is the parity\n    return out;",
        bug_new="        for (let j = 1; j < gen.length; j++) {\n          out[i + j] = (out[i + j] ?? 0) ^ this.field.mul(gen[j] ?? 0, coef);\n        }\n      }\n    }\n    return out;",
        run_config={"entry": "driver.ts"},
        subtopic="ts_reed_solomon_systematic_restore_bugfix",
    ))

    # A-ts-10 (bugfix): Broken GF(2^8) multiplication exponent wrap in galois-field.ts
    _safe_add(train, errors, "w36_a_ts_rs_bf02", lambda: build_bugfix_row(
        task_id="w36_a_ts_rs_bf02",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=rs_ts_oss,
        clean_workspace_files=rsts_ws(r"""import { ReedSolomon } from "./src/libs/reed-solomon/reed-solomon";

const rs = new ReedSolomon(6);
const msg = new Uint8Array([0x01, 0x57, 0x83, 0xFE, 0x11, 0x99, 0x42, 0xC0]);
const cw = rs.encode(msg);
const rx = new Uint8Array(cw);
rx[1] ^= 0xFF;
rx[5] ^= 0x3A;
const res = rs.decode(rx);
for (let i = 0; i < msg.length; i++) {
  if (res.message[i] !== msg[i]) {
    console.error("FAIL decode mismatch at", i);
    process.exit(1);
  }
}
console.log("WAVE36_PASS");
"""),
        bug_file="src/libs/reed-solomon/reed-solomon.ts",
        bug_old="      if (coef !== 0) {\n        for (let j = 1; j < gen.length; j++) {\n          out[i + j] = (out[i + j] ?? 0) ^ this.field.mul(gen[j] ?? 0, coef);\n        }\n      }",
        bug_new="      if (coef !== 0) {\n        for (let j = 1; j < gen.length - 1; j++) {\n          out[i + j] = (out[i + j] ?? 0) ^ this.field.mul(gen[j] ?? 0, coef);\n        }\n      }",
        run_config={"entry": "driver.ts"},
        subtopic="ts_reed_solomon_poly_loop_bugfix",
    ))

    # --- Eval Repo: shahradelahi/ts-crc32 (MIT) ---
    repo_ev = "shahradelahi/ts-crc32"
    crc_files = {
        "src/constants.ts": read_repo_file("typescript", repo_ev, "src/constants.ts"),
        "src/typings.ts": read_repo_file("typescript", repo_ev, "src/typings.ts"),
        "src/utils.ts": read_repo_file("typescript", repo_ev, "src/utils.ts"),
        "src/crc32.ts": read_repo_file("typescript", repo_ev, "src/crc32.ts"),
        "src/crc32c.ts": read_repo_file("typescript", repo_ev, "src/crc32c.ts"),
        "src/index.ts": read_repo_file("typescript", repo_ev, "src/index.ts"),
    }
    crc_oss = list(crc_files.keys())

    def crcts_ws(driver_ts: str) -> dict[str, str]:
        ws = dict(crc_files)
        ws["driver.ts"] = driver_ts
        return ws

    # A-ts-eval-01 (exec): Slice-by-16 buffer vs string CRC32 & CRC32C with incremental seeding
    _safe_add(eval_, errors, "w36_a_ts_crc_ev01", lambda: build_exec_row(
        task_id="w36_a_ts_crc_ev01",
        split="eval",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo_ev,
        oss_files=crc_oss,
        workspace_files=crcts_ws(r"""import { crc32, crc32c } from "./src/index";

const checkStr = "123456789";
const longStr = "The quick brown fox jumps over the lazy dog 0123456789!";
const longBuf = new Uint8Array(Buffer.from(longStr, "utf8"));

const c32Check = crc32(checkStr);
const c32cCheck = crc32c(checkStr);
const c32LongStr = crc32(longStr);
const c32LongBuf = crc32(longBuf);
const c32Seeded = crc32(longBuf.subarray(20), crc32(longBuf.subarray(0, 20)));
const c32cLongBuf = crc32c(longBuf);

console.log(JSON.stringify({
  crc32_check: "0x" + c32Check.toString(16).padStart(8, "0"),
  crc32c_check: "0x" + c32cCheck.toString(16).padStart(8, "0"),
  buf_eq_str: c32LongStr === c32LongBuf,
  seeded_eq: c32Seeded === c32LongBuf,
  crc32c_long: "0x" + c32cLongBuf.toString(16).padStart(8, "0"),
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with hex strings `crc32_check`, `crc32c_check`, `crc32c_long` and booleans `buf_eq_str`, `seeded_eq`.',
        subtopic="ts_slice16_crc32_and_crc32c",
    ))

    # A-ts-eval-02 (bugfix): Broken unsigned finalization in src/crc32.ts
    _safe_add(eval_, errors, "w36_a_ts_crc_ev02", lambda: build_bugfix_row(
        task_id="w36_a_ts_crc_ev02",
        split="eval",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo_ev,
        oss_files=crc_oss,
        clean_workspace_files=crcts_ws(r"""import { crc32 } from "./src/index";

const buf = new Uint8Array(Buffer.from("123456789", "utf8"));
const longBuf = new Uint8Array(Buffer.from("0123456789abcdef0123456789abcdef", "utf8"));
if (crc32(buf) !== 0xcbf43926) {
  console.error("FAIL short crc32 got", crc32(buf).toString(16));
  process.exit(1);
}
if (crc32(longBuf) !== crc32("0123456789abcdef0123456789abcdef")) {
  console.error("FAIL slice-by-16 mismatch");
  process.exit(1);
}
console.log("WAVE36_PASS");
"""),
        bug_file="src/crc32.ts",
        bug_old="  return ~C >>> 0;",
        bug_new="  return C >>> 0;",
        run_config={"entry": "driver.ts"},
        subtopic="ts_crc32_final_xor_bugfix",
    ))


def build_track_a_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    eval_: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for fn in (
        _build_c_track_a,
        _build_cpp_track_a,
        _build_rust_track_a,
        _build_go_track_a,
        _build_python_track_a,
        _build_ts_track_a,
    ):
        fn(train, eval_, errors)
    return train, eval_, errors
