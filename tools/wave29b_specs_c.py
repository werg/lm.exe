#!/usr/bin/env python3
"""Wave 29B C Real-OSS Function-Boundary Task Catalog (30 Train / 9 Eval).

Strictly repo-disjoint:
  Train (10 repos x 3 = 30):
    1. B-Con/crypto-algorithms   (base64.c, arcfour.c, rot-13.c)
    2. benhoyt/inih              (ini.c, ini.h)
    3. kokke/tiny-AES-c          (aes.c, aes.h)
    4. rxi/map                   (src/map.c, src/map.h)
    5. zserge/jsmn               (jsmn.h)
    6. kokke/tiny-bignum-c       (bn.c, bn.h)
    7. clibs/list                (src/list.c, src/list_node.c, src/list.h)
    8. skeeto/optparse           (optparse.h)
    9. antirez/sds               (sds.c, sds.h, sdsalloc.h)
   10. likle/cwalk               (src/cwalk.c, include/cwalk.h)

  Eval (4 repos: 3 + 2 + 2 + 2 = 9):
    1. silentbicycle/heatshrink  (heatshrink_encoder.c, heatshrink_decoder.c)
    2. tidwall/hashmap.c         (hashmap.c, hashmap.h)
    3. clibs/buffer              (buffer.c, buffer.h)
    4. skeeto/branchless-utf8    (utf8.h)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

OSS_ROOT = Path("/tmp/wave29b_oss_repos")


@dataclass
class CTaskSpec:
    task_id: str
    split: str
    oss_repo: str
    family: str
    description: str
    repo_files: list[str]            # relative paths inside repo to copy & show in prompt
    compile_sources: list[str]       # relative .c files to pass to gcc (subset of repo_files)
    driver_c: str                    # clean C driver (ZERO printf!) defining wave29b_entry()
    observed_functions: list[str]
    final_fn: str = "wave29b_entry"
    extra_cflags: list[str] = field(default_factory=list)
    cstr_params: list[str] = field(default_factory=list)
    raw_ptr_params: list[str] = field(default_factory=list)
    prompt_files: list[str] | None = None  # subset of repo_files to display in prompt if headers are boilerplate


def repo_dir_for(oss_repo: str) -> Path:
    return OSS_ROOT / oss_repo.replace("/", "__")


def load_c_files(spec: CTaskSpec) -> dict[str, str]:
    rdir = repo_dir_for(spec.oss_repo)
    files: dict[str, str] = {}
    for rel in spec.repo_files:
        p = rdir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing OSS file {p}")
        files[rel] = p.read_text(encoding="utf-8", errors="replace")
    return files


def get_c_specs() -> list[CTaskSpec]:
    specs: list[CTaskSpec] = []

    # ------------------------------------------------------------------
    # TRAIN REPO 1: B-Con/crypto-algorithms (3 tasks)
    # ------------------------------------------------------------------
    specs.append(CTaskSpec(
        task_id="w29b-c-tr-bcon-b64-hi",
        split="train",
        oss_repo="B-Con/crypto-algorithms",
        family="c-bcon-base64",
        description="Base64 encode and decode 'Hi!' tracing revchar and top-level boundaries",
        repo_files=["base64.h", "base64.c"],
        compile_sources=["base64.c"],
        observed_functions=["revchar", "base64_encode", "base64_decode"],
        raw_ptr_params=["in", "out"],
        driver_c=r'''#include <stddef.h>
#include "base64.h"

size_t wave29b_entry(void) {
    const BYTE inp[] = "Hi!";
    BYTE enc[32] = {0};
    BYTE dec[32] = {0};
    size_t n = base64_encode(inp, enc, 3, 0);
    size_t m = base64_decode(enc, dec, n);
    return m * 1000 + dec[0];
}
int main(void) { return (int)(wave29b_entry() & 0); }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-bcon-b64-ab",
        split="train",
        oss_repo="B-Con/crypto-algorithms",
        family="c-bcon-base64",
        description="Base64 encode and decode 'AB42' with revchar boundary calls",
        repo_files=["base64.h", "base64.c"],
        compile_sources=["base64.c"],
        observed_functions=["revchar", "base64_encode", "base64_decode"],
        raw_ptr_params=["in", "out"],
        driver_c=r'''#include <stddef.h>
#include "base64.h"

size_t wave29b_entry(void) {
    const BYTE inp[] = "AB42";
    BYTE enc[32] = {0};
    BYTE dec[32] = {0};
    size_t n = base64_encode(inp, enc, 4, 0);
    size_t m = base64_decode(enc, dec, n);
    return m * 256 + dec[3];
}
int main(void) { return (int)(wave29b_entry() & 0); }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-bcon-arcfour",
        split="train",
        oss_repo="B-Con/crypto-algorithms",
        family="c-bcon-arcfour",
        description="ARCFOUR key setup and double stream encryption/decryption roundtrip",
        repo_files=["arcfour.h", "arcfour.c"],
        compile_sources=["arcfour.c"],
        observed_functions=["arcfour_key_setup", "arcfour_generate_stream"],
        raw_ptr_params=["state", "key", "out"],
        driver_c=r'''#include <stddef.h>
#include "arcfour.h"

unsigned int wave29b_entry(void) {
    BYTE s1[256], s2[256];
    BYTE key1[] = "Key";
    BYTE key2[] = "Wiki";
    BYTE out1[4] = {0}, out2[4] = {0};
    arcfour_key_setup(s1, key1, 3);
    arcfour_generate_stream(s1, out1, 4);
    arcfour_key_setup(s2, key2, 4);
    arcfour_generate_stream(s2, out2, 4);
    return ((unsigned int)out1[0] << 8) | (unsigned int)out2[0];
}
int main(void) { return (int)(wave29b_entry() & 0); }
''',
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 2: benhoyt/inih (3 tasks)
    # ------------------------------------------------------------------
    specs.append(CTaskSpec(
        task_id="w29b-c-tr-inih-basic",
        split="train",
        oss_repo="benhoyt/inih",
        family="c-inih-parser",
        description="INI parser helper boundaries on section and key-value string",
        repo_files=["ini.h", "ini.c"],
        compile_sources=["ini.c"],
        observed_functions=["ini_lskip", "ini_rstrip", "ini_find_chars_or_comment", "ini_parse_string"],
        cstr_params=["s", "chars", "string"],
        raw_ptr_params=["end", "handler", "user"],
        driver_c=r'''#include <string.h>
#include "ini.h"

static int cb_count(void *user, const char *sec, const char *name, const char *val) {
    int *acc = (int *)user;
    *acc += (int)strlen(sec) + (int)strlen(name) + (int)strlen(val);
    return 1;
}

int wave29b_entry(void) {
    int acc = 0;
    const char *doc = "[db]\nhost = 127\n";
    int rc = ini_parse_string(doc, cb_count, &acc);
    return rc * 1000 + acc;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-inih-comment",
        split="train",
        oss_repo="benhoyt/inih",
        family="c-inih-parser",
        description="INI parser boundaries with leading whitespace and inline comment",
        repo_files=["ini.h", "ini.c"],
        compile_sources=["ini.c"],
        observed_functions=["ini_lskip", "ini_rstrip", "ini_find_chars_or_comment", "ini_parse_string"],
        cstr_params=["s", "chars", "string"],
        raw_ptr_params=["end", "handler", "user"],
        driver_c=r'''#include <string.h>
#include "ini.h"

static int cb_sum(void *user, const char *sec, const char *name, const char *val) {
    int *acc = (int *)user;
    *acc += (int)(unsigned char)val[0] + (int)strlen(name);
    return 1;
}

int wave29b_entry(void) {
    int acc = 0;
    const char *doc = "  ; ignore\n[net]\nport = 80 ; web\n";
    int rc = ini_parse_string(doc, cb_sum, &acc);
    return rc * 1000 + acc;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-inih-error",
        split="train",
        oss_repo="benhoyt/inih",
        family="c-inih-parser",
        description="INI parser boundaries with colon separator and malformed line error",
        repo_files=["ini.h", "ini.c"],
        compile_sources=["ini.c"],
        observed_functions=["ini_lskip", "ini_rstrip", "ini_find_chars_or_comment", "ini_parse_string"],
        cstr_params=["s", "chars", "string"],
        raw_ptr_params=["end", "handler", "user"],
        driver_c=r'''#include <string.h>
#include "ini.h"

static int cb_cnt(void *user, const char *sec, const char *name, const char *val) {
    int *acc = (int *)user;
    *acc += 10 + (int)strlen(val);
    return 1;
}

int wave29b_entry(void) {
    int acc = 0;
    const char *doc = "[app]\nmode : prod\nbadline\n";
    int rc = ini_parse_string(doc, cb_cnt, &acc);
    return rc * 100 + acc;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 3: kokke/tiny-AES-c (3 tasks)
    # ------------------------------------------------------------------
    specs.append(CTaskSpec(
        task_id="w29b-c-tr-tinyaes-ecb",
        split="train",
        oss_repo="kokke/tiny-AES-c",
        family="c-tinyaes-cipher",
        description="Tiny-AES-c KeyExpansion and single-block ECB encrypt/decrypt roundtrip",
        repo_files=["aes.h", "aes.c"],
        compile_sources=["aes.c"],
        observed_functions=["KeyExpansion", "Cipher", "InvCipher", "AES_init_ctx", "AES_ECB_encrypt", "AES_ECB_decrypt"],
        raw_ptr_params=["RoundKey", "Key", "state", "ctx", "buf"],
        driver_c=r'''#include <stdint.h>
#include "aes.h"

uint32_t wave29b_entry(void) {
    uint8_t key[16] = {0x2b,0x7e,0x15,0x16,0x28,0xae,0xd2,0xa6,0xab,0xf7,0x15,0x88,0x09,0xcf,0x4f,0x3c};
    uint8_t buf[16] = {0x6b,0xc1,0xbe,0xe2,0x2e,0x40,0x9f,0x96,0xe9,0x3d,0x7e,0x11,0x73,0x93,0x17,0x2a};
    struct AES_ctx ctx;
    AES_init_ctx(&ctx, key);
    AES_ECB_encrypt(&ctx, buf);
    uint8_t c0 = buf[0];
    AES_ECB_decrypt(&ctx, buf);
    return ((uint32_t)c0 << 8) | (uint32_t)buf[0];
}
int main(void) { return (int)(wave29b_entry() & 0); }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-tinyaes-cbc",
        split="train",
        oss_repo="kokke/tiny-AES-c",
        family="c-tinyaes-cipher",
        description="Tiny-AES-c CBC 2-block encryption tracing XorWithIv and Cipher calls",
        repo_files=["aes.h", "aes.c"],
        compile_sources=["aes.c"],
        observed_functions=["KeyExpansion", "XorWithIv", "Cipher", "AES_init_ctx_iv", "AES_CBC_encrypt_buffer"],
        raw_ptr_params=["RoundKey", "Key", "buf", "Iv", "state", "ctx", "iv"],
        driver_c=r'''#include <stdint.h>
#include "aes.h"

uint32_t wave29b_entry(void) {
    uint8_t key[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    uint8_t iv[16]  = {16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1};
    uint8_t buf[32] = {0};
    buf[0] = 0x41; buf[16] = 0x42;
    struct AES_ctx ctx;
    AES_init_ctx_iv(&ctx, key, iv);
    AES_CBC_encrypt_buffer(&ctx, buf, 32);
    return ((uint32_t)buf[0] << 8) | (uint32_t)buf[16];
}
int main(void) { return (int)(wave29b_entry() & 0); }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-tinyaes-ctr",
        split="train",
        oss_repo="kokke/tiny-AES-c",
        family="c-tinyaes-cipher",
        description="Tiny-AES-c CTR stream xcrypt over 20 bytes (2 blocks) + roundtrip",
        repo_files=["aes.h", "aes.c"],
        compile_sources=["aes.c"],
        observed_functions=["KeyExpansion", "Cipher", "AES_init_ctx_iv", "AES_CTR_xcrypt_buffer"],
        raw_ptr_params=["RoundKey", "Key", "state", "ctx", "iv", "buf"],
        driver_c=r'''#include <stdint.h>
#include "aes.h"

uint32_t wave29b_entry(void) {
    uint8_t key[16] = {0x10,0x20,0x30,0x40,0x50,0x60,0x70,0x80,0x90,0xa0,0xb0,0xc0,0xd0,0xe0,0xf0,0x01};
    uint8_t iv[16]  = {0};
    uint8_t buf[20] = "HelloAES29B_Stream!";
    struct AES_ctx ctx;
    AES_init_ctx_iv(&ctx, key, iv);
    AES_CTR_xcrypt_buffer(&ctx, buf, 20);
    uint8_t b0 = buf[0];
    AES_init_ctx_iv(&ctx, key, iv);
    AES_CTR_xcrypt_buffer(&ctx, buf, 20);
    return ((uint32_t)b0 << 8) | (uint32_t)buf[0];
}
int main(void) { return (int)(wave29b_entry() & 0); }
''',
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 4: rxi/map (3 tasks)
    # ------------------------------------------------------------------
    specs.append(CTaskSpec(
        task_id="w29b-c-tr-rximap-insert-get",
        split="train",
        oss_repo="rxi/map",
        family="c-rxi-map",
        description="rxi/map hash, bucketidx, set, and get boundaries for 2 keys",
        repo_files=["src/map.h", "src/map.c"],
        compile_sources=["src/map.c"],
        observed_functions=["map_hash", "map_bucketidx", "map_set_", "map_get_"],
        cstr_params=["str", "key"],
        raw_ptr_params=["m", "value"],
        driver_c=r'''#include "src/map.h"

int wave29b_entry(void) {
    map_int_t m;
    map_init(&m);
    map_set(&m, "alpha", 11);
    map_set(&m, "beta", 29);
    int *a = map_get(&m, "alpha");
    int *b = map_get(&m, "beta");
    int res = (a ? *a : -1) + (b ? *b : -1);
    map_deinit(&m);
    return res;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-rximap-overwrite-del",
        split="train",
        oss_repo="rxi/map",
        family="c-rxi-map",
        description="rxi/map overwrite existing key and remove key boundaries",
        repo_files=["src/map.h", "src/map.c"],
        compile_sources=["src/map.c"],
        observed_functions=["map_hash", "map_set_", "map_get_", "map_remove_"],
        cstr_params=["str", "key"],
        raw_ptr_params=["m", "value"],
        driver_c=r'''#include "src/map.h"

int wave29b_entry(void) {
    map_int_t m;
    map_init(&m);
    map_set(&m, "k1", 5);
    map_set(&m, "k1", 42);
    int *v1 = map_get(&m, "k1");
    int r1 = v1 ? *v1 : -1;
    map_remove(&m, "k1");
    int *v2 = map_get(&m, "k1");
    int r2 = v2 ? *v2 : 0;
    map_deinit(&m);
    return r1 * 10 + r2;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-rximap-resize",
        split="train",
        oss_repo="rxi/map",
        family="c-rxi-map",
        description="rxi/map dynamic bucket resize and lookup boundaries",
        repo_files=["src/map.h", "src/map.c"],
        compile_sources=["src/map.c"],
        observed_functions=["map_resize", "map_set_", "map_get_"],
        cstr_params=["key"],
        raw_ptr_params=["m", "value"],
        driver_c=r'''#include "src/map.h"

int wave29b_entry(void) {
    map_int_t m;
    map_init(&m);
    map_set(&m, "a", 1);
    map_set(&m, "b", 2);
    map_set(&m, "c", 3);
    int *x = map_get(&m, "c");
    int *y = map_get(&m, "z");
    int res = (x ? *x : -1) + (y ? *y : 100);
    map_deinit(&m);
    return res;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 5: zserge/jsmn (3 tasks)
    # ------------------------------------------------------------------
    specs.append(CTaskSpec(
        task_id="w29b-c-tr-jsmn-obj",
        split="train",
        oss_repo="zserge/jsmn",
        family="c-jsmn-json",
        description="jsmn JSON parser tracing string, primitive, and fill_token on simple object",
        repo_files=["jsmn.h"],
        compile_sources=[],
        observed_functions=["jsmn_parse_string", "jsmn_parse_primitive", "jsmn_fill_token", "jsmn_parse"],
        cstr_params=["js"],
        raw_ptr_params=["parser", "tokens", "token"],
        driver_c=r'''#include <string.h>
#include "jsmn.h"

int wave29b_entry(void) {
    const char *js = "{\"k\":42}";
    jsmn_parser p;
    jsmntok_t toks[8];
    jsmn_init(&p);
    int r = jsmn_parse(&p, js, strlen(js), toks, 8);
    return r * 100 + toks[2].start * 10 + toks[2].end;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-jsmn-arr",
        split="train",
        oss_repo="zserge/jsmn",
        family="c-jsmn-json",
        description="jsmn JSON parser tracing mixed array [1,true,\"ok\"]",
        repo_files=["jsmn.h"],
        compile_sources=[],
        observed_functions=["jsmn_parse_string", "jsmn_parse_primitive", "jsmn_fill_token", "jsmn_parse"],
        cstr_params=["js"],
        raw_ptr_params=["parser", "tokens", "token"],
        driver_c=r'''#include <string.h>
#include "jsmn.h"

int wave29b_entry(void) {
    const char *js = "[1,true,\"ok\"]";
    jsmn_parser p;
    jsmntok_t toks[12];
    jsmn_init(&p);
    int r = jsmn_parse(&p, js, strlen(js), toks, 12);
    return r * 100 + (int)toks[3].type * 10 + toks[0].size;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-jsmn-nested",
        split="train",
        oss_repo="zserge/jsmn",
        family="c-jsmn-json",
        description="jsmn JSON parser tracing nested array inside object {\"a\":[7,8]}",
        repo_files=["jsmn.h"],
        compile_sources=[],
        observed_functions=["jsmn_parse_string", "jsmn_parse_primitive", "jsmn_fill_token", "jsmn_parse"],
        cstr_params=["js"],
        raw_ptr_params=["parser", "tokens", "token"],
        driver_c=r'''#include <string.h>
#include "jsmn.h"

int wave29b_entry(void) {
    const char *js = "{\"a\":[7,8]}";
    jsmn_parser p;
    jsmntok_t toks[12];
    jsmn_init(&p);
    int r = jsmn_parse(&p, js, strlen(js), toks, 12);
    return r * 100 + toks[2].size * 10 + toks[4].start;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 6: kokke/tiny-bignum-c (3 tasks)
    # ------------------------------------------------------------------
    specs.append(CTaskSpec(
        task_id="w29b-c-tr-bignum-add-mul",
        split="train",
        oss_repo="kokke/tiny-bignum-c",
        family="c-tiny-bignum",
        description="tiny-bignum-c arithmetic pipeline: (19 + 23) * 7, inc, zero-check, and cmp",
        repo_files=["bn.h", "bn.c"],
        compile_sources=["bn.c"],
        observed_functions=["bignum_mul", "bignum_inc", "bignum_cmp", "bignum_is_zero", "bignum_to_int"],
        raw_ptr_params=["n", "a", "b", "c"],
        driver_c=r'''#include "bn.h"

int wave29b_entry(void) {
    struct bn a, b, s, m, p;
    bignum_from_int(&a, 19);
    bignum_from_int(&b, 23);
    bignum_add(&a, &b, &s);
    bignum_from_int(&m, 7);
    bignum_mul(&s, &m, &p);
    bignum_inc(&p);
    int z = bignum_is_zero(&p);
    int cmp = bignum_cmp(&p, &s);
    return bignum_to_int(&p) + cmp + z;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-bignum-divmod",
        split="train",
        oss_repo="kokke/tiny-bignum-c",
        family="c-tiny-bignum",
        description="tiny-bignum-c divmod(250, 17) and subtraction check",
        repo_files=["bn.h", "bn.c"],
        compile_sources=["bn.c"],
        observed_functions=["bignum_divmod", "bignum_sub", "bignum_to_int"],
        raw_ptr_params=["n", "a", "b", "c", "d"],
        driver_c=r'''#include "bn.h"

int wave29b_entry(void) {
    struct bn a, b, q, r, diff;
    bignum_from_int(&a, 250);
    bignum_from_int(&b, 17);
    bignum_divmod(&a, &b, &q, &r);
    bignum_sub(&q, &r, &diff);
    return bignum_to_int(&q) * 100 + bignum_to_int(&r) + bignum_to_int(&diff);
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-bignum-pow-xor",
        split="train",
        oss_repo="kokke/tiny-bignum-c",
        family="c-tiny-bignum",
        description="tiny-bignum-c pow(3, 4), xor with 0x55, and and with 0x7f",
        repo_files=["bn.h", "bn.c"],
        compile_sources=["bn.c"],
        observed_functions=["bignum_pow", "bignum_xor", "bignum_and", "bignum_cmp", "bignum_to_int"],
        raw_ptr_params=["n", "a", "b", "c"],
        driver_c=r'''#include "bn.h"

int wave29b_entry(void) {
    struct bn a, b, p, mask1, x, mask2, out;
    bignum_from_int(&a, 3);
    bignum_from_int(&b, 4);
    bignum_pow(&a, &b, &p);
    bignum_from_int(&mask1, 0x55);
    bignum_xor(&p, &mask1, &x);
    bignum_from_int(&mask2, 0x7f);
    bignum_and(&x, &mask2, &out);
    int cmp = bignum_cmp(&out, &p);
    return bignum_to_int(&out) * 10 + (cmp + 2);
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 7: clibs/list (3 tasks)
    # ------------------------------------------------------------------
    specs.append(CTaskSpec(
        task_id="w29b-c-tr-clibslist-push-at",
        split="train",
        oss_repo="clibs/list",
        family="c-clibs-list",
        description="clibs/list push, lpush, index access, and pop boundaries",
        repo_files=["src/list.h", "src/list_node.c", "src/list_iterator.c", "src/list.c"],
        compile_sources=["src/list_node.c", "src/list_iterator.c", "src/list.c"],
        observed_functions=["list_rpush", "list_lpush", "list_at", "list_rpop"],
        raw_ptr_params=["self", "node", "val"],
        driver_c=r'''#include <stdint.h>
#include "src/list.h"

int wave29b_entry(void) {
    list_t *lst = list_new();
    list_rpush(lst, list_node_new((void *)(intptr_t)10));
    list_rpush(lst, list_node_new((void *)(intptr_t)20));
    list_lpush(lst, list_node_new((void *)(intptr_t)5));
    list_node_t *mid = list_at(lst, 1);
    list_node_t *tail = list_rpop(lst);
    int res = (int)(intptr_t)mid->val * 100 + (int)(intptr_t)tail->val + (int)lst->len;
    list_destroy(lst);
    return res;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-clibslist-find-remove",
        split="train",
        oss_repo="clibs/list",
        family="c-clibs-list",
        description="clibs/list find, negative index at(-1), remove, and lpop boundaries",
        repo_files=["src/list.h", "src/list_node.c", "src/list_iterator.c", "src/list.c"],
        compile_sources=["src/list_node.c", "src/list_iterator.c", "src/list.c"],
        observed_functions=["list_rpush", "list_find", "list_at", "list_remove", "list_lpop"],
        raw_ptr_params=["self", "node", "val"],
        driver_c=r'''#include <stdint.h>
#include "src/list.h"

int wave29b_entry(void) {
    list_t *lst = list_new();
    list_rpush(lst, list_node_new((void *)(intptr_t)3));
    list_rpush(lst, list_node_new((void *)(intptr_t)7));
    list_rpush(lst, list_node_new((void *)(intptr_t)11));
    list_node_t *found = list_find(lst, (void *)(intptr_t)7);
    list_remove(lst, found);
    list_node_t *last = list_at(lst, -1);
    list_node_t *first = list_lpop(lst);
    int res = (int)(intptr_t)last->val * 10 + (int)(intptr_t)first->val;
    list_destroy(lst);
    return res;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-clibslist-iter",
        split="train",
        oss_repo="clibs/list",
        family="c-clibs-list",
        description="clibs/list reverse iteration and length accounting boundaries",
        repo_files=["src/list.h", "src/list_node.c", "src/list_iterator.c", "src/list.c"],
        compile_sources=["src/list_node.c", "src/list_iterator.c", "src/list.c"],
        observed_functions=["list_rpush", "list_iterator_next"],
        raw_ptr_params=["self", "node"],
        driver_c=r'''#include <stdint.h>
#include "src/list.h"

int wave29b_entry(void) {
    list_t *lst = list_new();
    list_rpush(lst, list_node_new((void *)(intptr_t)4));
    list_rpush(lst, list_node_new((void *)(intptr_t)9));
    list_rpush(lst, list_node_new((void *)(intptr_t)2));
    list_iterator_t *it = list_iterator_new(lst, LIST_TAIL);
    list_node_t *n;
    int acc = 0;
    while ((n = list_iterator_next(it)) != NULL) {
        acc = acc * 10 + (int)(intptr_t)n->val;
    }
    list_iterator_destroy(it);
    list_destroy(lst);
    return acc;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 8: skeeto/optparse (3 tasks)
    # ------------------------------------------------------------------
    specs.append(CTaskSpec(
        task_id="w29b-c-tr-optparse-short",
        split="train",
        oss_repo="skeeto/optparse",
        family="c-skeeto-optparse",
        description="skeeto/optparse short flag parsing (-a -b foo) tracing helper predicates",
        repo_files=["optparse.h"],
        compile_sources=[],
        observed_functions=["optparse_is_dashdash", "optparse_is_shortopt", "optparse_argtype", "optparse"],
        cstr_params=["arg", "optstring"],
        raw_ptr_params=["options"],
        driver_c=r'''#define OPTPARSE_IMPLEMENTATION
#include <stddef.h>
#include "optparse.h"

int wave29b_entry(void) {
    char *argv[] = {"prog", "-a", "-b", "foo", NULL};
    struct optparse opts;
    optparse_init(&opts, argv);
    int opt, acc = 0;
    while ((opt = optparse(&opts, "ab:")) != -1) {
        acc = acc * 100 + opt;
    }
    return acc;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-optparse-grouped",
        split="train",
        oss_repo="skeeto/optparse",
        family="c-skeeto-optparse",
        description="skeeto/optparse grouped short flags (-vx) with dashdash terminator",
        repo_files=["optparse.h"],
        compile_sources=[],
        observed_functions=["optparse_is_dashdash", "optparse_is_shortopt", "optparse_argtype", "optparse"],
        cstr_params=["arg", "optstring"],
        raw_ptr_params=["options"],
        driver_c=r'''#define OPTPARSE_IMPLEMENTATION
#include <stddef.h>
#include "optparse.h"

int wave29b_entry(void) {
    char *argv[] = {"prog", "-vx", "--", "-z", NULL};
    struct optparse opts;
    optparse_init(&opts, argv);
    int opt, acc = 0;
    while ((opt = optparse(&opts, "vxz")) != -1) {
        acc += opt;
    }
    return acc * 10 + opts.optind;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-optparse-long",
        split="train",
        oss_repo="skeeto/optparse",
        family="c-skeeto-optparse",
        description="skeeto/optparse GNU long options (--verbose --out=hi) boundaries",
        repo_files=["optparse.h"],
        compile_sources=[],
        observed_functions=["optparse_is_longopt", "optparse_longopts_match", "optparse_long"],
        cstr_params=["arg", "longname", "option"],
        raw_ptr_params=["options", "longopts", "longindex"],
        driver_c=r'''#define OPTPARSE_IMPLEMENTATION
#include <string.h>
#include "optparse.h"

int wave29b_entry(void) {
    char *argv[] = {"prog", "--verbose", "--out=hi", NULL};
    struct optparse_long longopts[] = {
        {"verbose", 'v', OPTPARSE_NONE},
        {"out", 'o', OPTPARSE_REQUIRED},
        {0}
    };
    struct optparse opts;
    optparse_init(&opts, argv);
    int opt, acc = 0;
    while ((opt = optparse_long(&opts, longopts, NULL)) != -1) {
        acc += opt + (opts.optarg ? (int)strlen(opts.optarg) : 0);
    }
    return acc;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 9: antirez/sds (3 tasks)
    # ------------------------------------------------------------------
    specs.append(CTaskSpec(
        task_id="w29b-c-tr-sds-hex-ll2str",
        split="train",
        oss_repo="antirez/sds",
        family="c-antirez-sds",
        description="Redis SDS integer formatting (sdsfromlonglong), mapchars, range, and toupper",
        repo_files=["sdsalloc.h", "sds.h", "sds.c"],
        compile_sources=["sds.c"],
        observed_functions=["sdsll2str", "sdsfromlonglong", "sdsmapchars", "sdsrange", "sdstoupper"],
        cstr_params=["from", "to", "s"],
        driver_c=r'''#include "sds.h"

int wave29b_entry(void) {
    sds a = sdsfromlonglong(-4096);
    sds b = sdsfromlonglong(12345);
    sdsmapchars(a, "-", "x", 1);
    sdstoupper(a);
    sdsrange(b, 1, 3);
    int res = (int)sdslen(a) * 100 + (int)(unsigned char)a[0] + (int)sdslen(b);
    sdsfree(a);
    sdsfree(b);
    return res;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-sds-cat-trim",
        split="train",
        oss_repo="antirez/sds",
        family="c-antirez-sds",
        description="Redis SDS string creation, concatenation, trimming, and lowercase boundaries",
        repo_files=["sdsalloc.h", "sds.h", "sds.c"],
        compile_sources=["sds.c"],
        observed_functions=["sdsnew", "sdscat", "sdstrim", "sdstolower", "sdscmp"],
        cstr_params=["init", "t", "cset", "s", "s1", "s2"],
        driver_c=r'''#include "sds.h"

int wave29b_entry(void) {
    sds a = sdsnew("..Hi");
    a = sdscat(a, "There..");
    a = sdstrim(a, ".");
    sdstolower(a);
    sds b = sdsnew("hithere");
    int cmp = sdscmp(a, b);
    int len = (int)sdslen(a);
    sdsfree(a);
    sdsfree(b);
    return len * 10 + cmp;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-sds-splitargs",
        split="train",
        oss_repo="antirez/sds",
        family="c-antirez-sds",
        description="Redis SDS sdssplitargs parsing quoted hex-escaped argument line",
        repo_files=["sdsalloc.h", "sds.h", "sds.c"],
        compile_sources=["sds.c"],
        observed_functions=["is_hex_digit", "hex_digit_to_int", "sdssplitargs"],
        cstr_params=["line"],
        raw_ptr_params=["argc"],
        driver_c=r'''#include "sds.h"

int wave29b_entry(void) {
    int argc = 0;
    sds *argv = sdssplitargs("set \"\\x41\\x42\" ok", &argc);
    int res = argc * 100 + (int)(unsigned char)argv[1][0] + (int)sdslen(argv[2]);
    sdsfreesplitres(argv, argc);
    return res;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 10: likle/cwalk (3 tasks)
    # ------------------------------------------------------------------
    specs.append(CTaskSpec(
        task_id="w29b-c-tr-cwalk-normalize",
        split="train",
        oss_repo="likle/cwalk",
        family="c-likle-cwalk",
        description="cwalk path normalization and basename/extension extraction boundaries",
        repo_files=["include/cwalk.h", "src/cwalk.c"],
        compile_sources=["src/cwalk.c"],
        observed_functions=["cwk_path_normalize", "cwk_path_get_basename", "cwk_path_get_extension", "cwk_path_is_absolute"],
        cstr_params=["path"],
        raw_ptr_params=["buffer", "basename", "extension", "length"],
        driver_c=r'''#include <stddef.h>
#include "include/cwalk.h"

int wave29b_entry(void) {
    char out[64];
    size_t n = cwk_path_normalize("/a/b/../c/./file.tar.gz", out, sizeof(out));
    const char *base = NULL;
    size_t blen = 0;
    cwk_path_get_basename(out, &base, &blen);
    const char *ext = NULL;
    size_t elen = 0;
    bool has_ext = cwk_path_get_extension(out, &ext, &elen);
    bool is_abs = cwk_path_is_absolute(out);
    return (int)(n * 100 + blen * 10 + elen + (has_ext ? 1 : 0) + (is_abs ? 1 : 0));
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-cwalk-segments",
        split="train",
        oss_repo="likle/cwalk",
        family="c-likle-cwalk",
        description="cwalk segment iterator over '/usr/local/../bin/cc'",
        repo_files=["include/cwalk.h", "src/cwalk.c"],
        compile_sources=["src/cwalk.c"],
        observed_functions=["cwk_path_get_first_segment", "cwk_path_get_next_segment", "cwk_path_get_segment_type"],
        cstr_params=["path"],
        raw_ptr_params=["segment"],
        driver_c=r'''#include <stddef.h>
#include "include/cwalk.h"

int wave29b_entry(void) {
    struct cwk_segment seg;
    int count = 0;
    size_t total = 0;
    if (cwk_path_get_first_segment("/usr/local/../bin/cc", &seg)) {
        do {
            count++;
            total += seg.size + (size_t)cwk_path_get_segment_type(&seg);
        } while (cwk_path_get_next_segment(&seg));
    }
    return count * 100 + (int)total;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-tr-cwalk-join-rel",
        split="train",
        oss_repo="likle/cwalk",
        family="c-likle-cwalk",
        description="cwalk path join, relative path computation, and change extension boundaries",
        repo_files=["include/cwalk.h", "src/cwalk.c"],
        compile_sources=["src/cwalk.c"],
        observed_functions=["cwk_path_join", "cwk_path_get_relative", "cwk_path_change_extension", "cwk_path_is_relative"],
        cstr_params=["path_a", "path_b", "base_directory", "path", "new_extension"],
        raw_ptr_params=["buffer"],
        driver_c=r'''#include <stddef.h>
#include "include/cwalk.h"

int wave29b_entry(void) {
    char jbuf[64], rbuf[64], ebuf[64];
    size_t jn = cwk_path_join("/var/log", "app/out.txt", jbuf, sizeof(jbuf));
    size_t rn = cwk_path_get_relative("/var/cache", jbuf, rbuf, sizeof(rbuf));
    size_t en = cwk_path_change_extension(rbuf, "json", ebuf, sizeof(ebuf));
    bool is_rel = cwk_path_is_relative(ebuf);
    return (int)(jn * 100 + rn * 10 + en + (is_rel ? 1 : 0));
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    # ==================================================================
    # EVAL REPO 1: silentbicycle/heatshrink (3 tasks)
    # ==================================================================
    specs.append(CTaskSpec(
        task_id="w29b-c-ev-heatshrink-enc",
        split="eval",
        oss_repo="silentbicycle/heatshrink",
        family="c-eval-heatshrink",
        description="heatshrink LZSS encoder sink/poll/finish boundaries on repetitive string",
        repo_files=["heatshrink_common.h", "heatshrink_config.h", "heatshrink_encoder.h", "heatshrink_encoder.c"],
        compile_sources=["heatshrink_encoder.c"],
        extra_cflags=["-DHEATSHRINK_DYNAMIC_ALLOC=0"],
        observed_functions=["heatshrink_encoder_reset", "heatshrink_encoder_sink", "heatshrink_encoder_poll", "heatshrink_encoder_finish"],
        raw_ptr_params=["hse", "in_buf", "input_size", "out_buf", "output_size"],
        driver_c=r'''#include <stdint.h>
#include <stddef.h>
#include "heatshrink_encoder.h"

int wave29b_entry(void) {
    heatshrink_encoder hse;
    heatshrink_encoder_reset(&hse);
    uint8_t inp[] = "ABABABAB";
    uint8_t out[64] = {0};
    size_t sunk = 0, polled = 0, total = 0;
    heatshrink_encoder_sink(&hse, inp, 8, &sunk);
    heatshrink_encoder_poll(&hse, out, sizeof(out), &polled);
    total += polled;
    while (heatshrink_encoder_finish(&hse) == HSER_FINISH_MORE) {
        heatshrink_encoder_poll(&hse, out + total, sizeof(out) - total, &polled);
        total += polled;
    }
    return (int)(total * 256 + out[0]);
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-ev-heatshrink-dec",
        split="eval",
        oss_repo="silentbicycle/heatshrink",
        family="c-eval-heatshrink",
        description="heatshrink LZSS encode-then-decode roundtrip tracing decoder boundaries",
        repo_files=[
            "heatshrink_common.h", "heatshrink_config.h",
            "heatshrink_encoder.h", "heatshrink_encoder.c",
            "heatshrink_decoder.h", "heatshrink_decoder.c",
        ],
        compile_sources=["heatshrink_encoder.c", "heatshrink_decoder.c"],
        extra_cflags=["-DHEATSHRINK_DYNAMIC_ALLOC=0"],
        prompt_files=["heatshrink_common.h", "heatshrink_config.h", "heatshrink_decoder.h", "heatshrink_decoder.c"],
        observed_functions=["heatshrink_decoder_reset", "heatshrink_decoder_sink", "heatshrink_decoder_poll", "heatshrink_decoder_finish"],
        raw_ptr_params=["hsd", "in_buf", "input_size", "out_buf", "output_size"],
        driver_c=r'''#include <stdint.h>
#include <stddef.h>
#include "heatshrink_encoder.h"
#include "heatshrink_decoder.h"

int wave29b_entry(void) {
    heatshrink_encoder hse;
    heatshrink_encoder_reset(&hse);
    uint8_t inp[] = "XYZXYZXY";
    uint8_t comp[64] = {0};
    size_t sunk = 0, polled = 0, clen = 0;
    heatshrink_encoder_sink(&hse, inp, 8, &sunk);
    heatshrink_encoder_poll(&hse, comp, sizeof(comp), &polled);
    clen += polled;
    while (heatshrink_encoder_finish(&hse) == HSER_FINISH_MORE) {
        heatshrink_encoder_poll(&hse, comp + clen, sizeof(comp) - clen, &polled);
        clen += polled;
    }

    heatshrink_decoder hsd;
    heatshrink_decoder_reset(&hsd);
    uint8_t dec[64] = {0};
    size_t dsunk = 0, dpolled = 0, dlen = 0;
    heatshrink_decoder_sink(&hsd, comp, clen, &dsunk);
    heatshrink_decoder_poll(&hsd, dec, sizeof(dec), &dpolled);
    dlen += dpolled;
    heatshrink_decoder_finish(&hsd);
    return (int)(dlen * 256 + dec[0]);
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-ev-heatshrink-chunks",
        split="eval",
        oss_repo="silentbicycle/heatshrink",
        family="c-eval-heatshrink",
        description="heatshrink encoder streaming two 4-byte chunks with poll and finish boundaries",
        repo_files=["heatshrink_common.h", "heatshrink_config.h", "heatshrink_encoder.h", "heatshrink_encoder.c"],
        compile_sources=["heatshrink_encoder.c"],
        extra_cflags=["-DHEATSHRINK_DYNAMIC_ALLOC=0"],
        observed_functions=["heatshrink_encoder_sink", "heatshrink_encoder_poll", "heatshrink_encoder_finish"],
        raw_ptr_params=["hse", "in_buf", "input_size", "out_buf", "output_size"],
        driver_c=r'''#include <stdint.h>
#include <stddef.h>
#include "heatshrink_encoder.h"

int wave29b_entry(void) {
    heatshrink_encoder hse;
    heatshrink_encoder_reset(&hse);
    uint8_t c1[] = "TEST";
    uint8_t c2[] = "TEST";
    uint8_t out[64] = {0};
    size_t sunk = 0, polled = 0, total = 0;
    heatshrink_encoder_sink(&hse, c1, 4, &sunk);
    heatshrink_encoder_poll(&hse, out + total, sizeof(out) - total, &polled);
    total += polled;
    heatshrink_encoder_sink(&hse, c2, 4, &sunk);
    heatshrink_encoder_poll(&hse, out + total, sizeof(out) - total, &polled);
    total += polled;
    while (heatshrink_encoder_finish(&hse) == HSER_FINISH_MORE) {
        heatshrink_encoder_poll(&hse, out + total, sizeof(out) - total, &polled);
        total += polled;
    }
    return (int)(total * 256 + out[0]);
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    # ------------------------------------------------------------------
    # EVAL REPO 2: tidwall/hashmap.c (2 tasks)
    # ------------------------------------------------------------------
    specs.append(CTaskSpec(
        task_id="w29b-c-ev-hashmap-hashes",
        split="eval",
        oss_repo="tidwall/hashmap.c",
        family="c-eval-tidwall-hashmap",
        description="tidwall/hashmap.c SipHash and Murmur3 hash boundary calls on strings",
        repo_files=["hashmap.h", "hashmap.c"],
        compile_sources=["hashmap.c"],
        observed_functions=["hashmap_sip", "hashmap_murmur", "clip_hash"],
        raw_ptr_params=["data"],
        driver_c=r'''#include <stdint.h>
#include "hashmap.h"

uint64_t wave29b_entry(void) {
    uint64_t h1 = hashmap_sip("alpha", 5, 1, 2);
    uint64_t h2 = hashmap_sip("beta", 4, 1, 2);
    uint64_t m1 = hashmap_murmur("alpha", 5, 3, 4);
    uint64_t m2 = hashmap_murmur("beta", 4, 3, 4);
    return (h1 ^ h2 ^ m1 ^ m2) & 0xffffffffULL;
}
int main(void) { return (int)(wave29b_entry() & 0); }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-ev-hashmap-crud",
        split="eval",
        oss_repo="tidwall/hashmap.c",
        family="c-eval-tidwall-hashmap",
        description="tidwall/hashmap.c insert, lookup, count, and delete boundary trace",
        repo_files=["hashmap.h", "hashmap.c"],
        compile_sources=["hashmap.c"],
        observed_functions=["hashmap_set", "hashmap_get", "hashmap_count", "hashmap_delete"],
        raw_ptr_params=["map", "item"],
        driver_c=r'''#include <stdint.h>
#include <string.h>
#include "hashmap.h"

struct kv { int id; int val; };

static int kv_cmp(const void *a, const void *b, void *udata) {
    (void)udata;
    return ((const struct kv *)a)->id - ((const struct kv *)b)->id;
}
static uint64_t kv_hash(const void *item, uint64_t s0, uint64_t s1) {
    const struct kv *k = (const struct kv *)item;
    return hashmap_sip(&k->id, sizeof(k->id), s0, s1);
}

int wave29b_entry(void) {
    struct hashmap *m = hashmap_new(sizeof(struct kv), 4, 7, 13, kv_hash, kv_cmp, NULL, NULL);
    struct kv a = {1, 100}, b = {2, 250}, q1 = {2, 0}, q2 = {1, 0};
    hashmap_set(m, &a);
    hashmap_set(m, &b);
    size_t c1 = hashmap_count(m);
    const struct kv *got = (const struct kv *)hashmap_get(m, &q1);
    int v = got ? got->val : -1;
    hashmap_delete(m, &q2);
    size_t c2 = hashmap_count(m);
    hashmap_free(m);
    return (int)(c1 * 1000 + v + c2);
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    # ------------------------------------------------------------------
    # EVAL REPO 3: clibs/buffer (2 tasks)
    # ------------------------------------------------------------------
    specs.append(CTaskSpec(
        task_id="w29b-c-ev-buffer-build",
        split="eval",
        oss_repo="clibs/buffer",
        family="c-eval-clibs-buffer",
        description="clibs/buffer append, prepend, indexof, and length boundaries",
        repo_files=["buffer.h", "buffer.c"],
        compile_sources=["buffer.c"],
        observed_functions=["buffer_append", "buffer_prepend", "buffer_indexof", "buffer_length"],
        cstr_params=["str"],
        raw_ptr_params=["self"],
        driver_c=r'''#include "buffer.h"

int wave29b_entry(void) {
    buffer_t *b = buffer_new_with_copy("world");
    buffer_prepend(b, "hello ");
    buffer_append(b, "!");
    ssize_t idx = buffer_indexof(b, "world");
    size_t len = buffer_length(b);
    buffer_free(b);
    return (int)(idx * 100 + len);
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-ev-buffer-trim-slice",
        split="eval",
        oss_repo="clibs/buffer",
        family="c-eval-clibs-buffer",
        description="clibs/buffer trim, slice, equals, and length boundaries",
        repo_files=["buffer.h", "buffer.c"],
        compile_sources=["buffer.c"],
        observed_functions=["buffer_trim_left", "buffer_trim_right", "buffer_trim", "buffer_equals", "buffer_length"],
        raw_ptr_params=["self", "other"],
        driver_c=r'''#include "buffer.h"

int wave29b_entry(void) {
    buffer_t *a = buffer_new_with_copy("  core42  ");
    buffer_trim(a);
    buffer_t *b = buffer_new_with_copy("core42");
    int eq = buffer_equals(a, b);
    size_t len = buffer_length(a);
    buffer_free(a);
    buffer_free(b);
    return eq * 100 + (int)len;
}
int main(void) { return wave29b_entry() & 0; }
''',
    ))

    # ------------------------------------------------------------------
    # EVAL REPO 4: skeeto/branchless-utf8 (2 tasks)
    # ------------------------------------------------------------------
    specs.append(CTaskSpec(
        task_id="w29b-c-ev-brutf8-ascii-multi",
        split="eval",
        oss_repo="skeeto/branchless-utf8",
        family="c-eval-branchless-utf8",
        description="skeeto/branchless-utf8 encode + branchless decode roundtrip (ASCII, 2B, 3B, 4B)",
        repo_files=["utf8.h", "test/utf8-encode.h"],
        compile_sources=[],
        observed_functions=["utf8_encode", "utf8_decode"],
        raw_ptr_params=["buf", "c", "e"],
        driver_c=r'''#include <stdint.h>
#include "utf8.h"
#include "test/utf8-encode.h"

uint32_t wave29b_entry(void) {
    long cps[4] = {0x41, 0xE9, 0x20AC, 0x1F600};
    uint8_t buf[32] = {0};
    void *w = buf;
    for (int i = 0; i < 4; i++) {
        w = utf8_encode(w, cps[i]);
    }
    void *r = buf;
    uint32_t sum = 0;
    for (int i = 0; i < 4; i++) {
        uint32_t cp = 0;
        int err = 0;
        r = utf8_decode(r, &cp, &err);
        sum += cp + (uint32_t)(err ? 1 : 0);
    }
    return sum;
}
int main(void) { return (int)(wave29b_entry() & 0); }
''',
    ))

    specs.append(CTaskSpec(
        task_id="w29b-c-ev-brutf8-invalid",
        split="eval",
        oss_repo="skeeto/branchless-utf8",
        family="c-eval-branchless-utf8",
        description="skeeto/branchless-utf8 encode Greek/Latin codepoints + decode overlong sequence",
        repo_files=["utf8.h", "test/utf8-encode.h"],
        compile_sources=[],
        observed_functions=["utf8_encode", "utf8_decode"],
        raw_ptr_params=["buf", "c", "e"],
        driver_c=r'''#include <stdint.h>
#include "utf8.h"
#include "test/utf8-encode.h"

uint32_t wave29b_entry(void) {
    uint8_t buf[32] = {0};
    uint8_t *w = (uint8_t *)utf8_encode(buf, 0x5A);
    w = (uint8_t *)utf8_encode(w, 0x03C0);
    *w++ = 0xC0; *w++ = 0xAF; /* overlong invalid sequence */
    w = (uint8_t *)utf8_encode(w, 0x03A9);
    void *r = buf;
    uint32_t acc = 0;
    for (int i = 0; i < 4; i++) {
        uint32_t cp = 0;
        int err = 0;
        r = utf8_decode(r, &cp, &err);
        acc += (err ? 999u : cp);
    }
    return acc;
}
int main(void) { return (int)(wave29b_entry() & 0); }
''',
    ))

    return specs
