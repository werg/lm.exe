#!/usr/bin/env node
import { homedir } from 'node:os';
/**
 * Wave 14 — Move #2: Real GitHub OSS C Libraries Compiled to LLVM `wasm32-freestanding`
 *
 * Shallow-clones (`--depth 1`) real open-source pure-C libraries from GitHub into
 * `/tmp/wave14-oss-c/`, compiles thin freestanding C export wrappers via:
 *   ~/.local/bin/zig cc -target wasm32-freestanding -Os -nostdlib
 *     -Wl,--no-entry -Wl,--export=<fn> ...
 * -> /usr/bin/wasm2wat -> `src/training/tinker-wasm.js` (`~70% compact-ir` + `~30% flat-wat`)
 * -> 100% 2x Node V8 WebAssembly.Instance execution + linear-memory diff + bijective roundtrip.
 *
 * Fault-tolerant: skips any single repo cleanly on clone/compile/budget failure.
 * Strict disk hygiene: deletes `/tmp/wave14-oss-c/` immediately on exit.
 */

import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {existsSync, mkdirSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {
  compileAndVerifyWasmFormats,
  exportWasmExample,
} from '../src/training/tinker-wasm.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);
const REPO = resolve(__dirname, '..');
const DEFAULT_OUT_DIR = resolve(REPO, 'runs/wave14-zig-osswasm');
const CLONE_ROOT = '/tmp/wave14-oss-c';

const ZIG_BIN = existsSync(`${homedir()}/.local/bin/zig`) ? `${homedir()}/.local/bin/zig` : 'zig';
const WASM2WAT_BIN = existsSync('/usr/bin/wasm2wat') ? '/usr/bin/wasm2wat' : 'wasm2wat';

// High scratch addresses well above stack (0..4096) and static .data/.bss (4096..~28KB)
const A = 49152; // 0xC000
const B = 49408; // 0xC100
const C = 49664; // 0xC200
const D = 49920; // 0xC300

const sha256 = v => createHash('sha256').update(typeof v === 'string' ? v : JSON.stringify(v)).digest('hex');

function utf8Hex(str) {
  return Buffer.from(str, 'utf8').toString('hex');
}

function u8Hex(bytes) {
  return Buffer.from(bytes.map(b => b & 0xff)).toString('hex');
}

/**
 * Tiny deterministic freestanding libc shim headers for `-target wasm32-freestanding -nostdlib`.
 * Provides string/mem/ctype/stdlib/assert/stdio-minimal definitions with a 12KB static bump heap.
 */
function writeFreestandingShims(shimDir) {
  mkdirSync(shimDir, {recursive: true});

  writeFileSync(join(shimDir, 'string.h'), `
#ifndef _TINKER_FREESTANDING_STRING_H
#define _TINKER_FREESTANDING_STRING_H
#include <stddef.h>
#include <stdint.h>

static inline void *memcpy(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
    return dst;
}
static inline void *memmove(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    if (d < s) {
        for (size_t i = 0; i < n; i++) d[i] = s[i];
    } else if (d > s) {
        for (size_t i = n; i > 0; i--) d[i - 1] = s[i - 1];
    }
    return dst;
}
static inline void *memset(void *dst, int c, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    for (size_t i = 0; i < n; i++) d[i] = (unsigned char)c;
    return dst;
}
static inline int memcmp(const void *a, const void *b, size_t n) {
    const unsigned char *x = (const unsigned char *)a;
    const unsigned char *y = (const unsigned char *)b;
    for (size_t i = 0; i < n; i++) {
        if (x[i] != y[i]) return (int)x[i] - (int)y[i];
    }
    return 0;
}
static inline void *memchr(const void *s, int c, size_t n) {
    const unsigned char *p = (const unsigned char *)s;
    for (size_t i = 0; i < n; i++) {
        if (p[i] == (unsigned char)c) return (void *)(p + i);
    }
    return NULL;
}
static inline size_t strlen(const char *s) {
    size_t n = 0;
    while (s[n]) n++;
    return n;
}
static inline size_t strnlen(const char *s, size_t maxn) {
    size_t n = 0;
    while (n < maxn && s[n]) n++;
    return n;
}
static inline int strcmp(const char *a, const char *b) {
    while (*a && *a == *b) { a++; b++; }
    return (int)(unsigned char)*a - (int)(unsigned char)*b;
}
static inline int strncmp(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (a[i] != b[i] || !a[i]) return (int)(unsigned char)a[i] - (int)(unsigned char)b[i];
    }
    return 0;
}
static inline char *strchr(const char *s, int c) {
    while (*s) {
        if (*s == (char)c) return (char *)s;
        s++;
    }
    return c == 0 ? (char *)s : NULL;
}
static inline char *strrchr(const char *s, int c) {
    const char *last = NULL;
    while (*s) {
        if (*s == (char)c) last = s;
        s++;
    }
    if (c == 0) return (char *)s;
    return (char *)last;
}
static inline char *strcpy(char *dst, const char *src) {
    char *d = dst;
    while ((*d++ = *src++)) {}
    return dst;
}
static inline char *strncpy(char *dst, const char *src, size_t n) {
    size_t i = 0;
    for (; i < n && src[i]; i++) dst[i] = src[i];
    for (; i < n; i++) dst[i] = '\\0';
    return dst;
}
static inline char *strstr(const char *hay, const char *needle) {
    size_t nlen = strlen(needle);
    if (!nlen) return (char *)hay;
    for (; *hay; hay++) {
        if (*hay == *needle && strncmp(hay, needle, nlen) == 0) return (char *)hay;
    }
    return NULL;
}
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'memory.h'), '#include <string.h>\n', 'utf8');

  writeFileSync(join(shimDir, 'ctype.h'), `
#ifndef _TINKER_FREESTANDING_CTYPE_H
#define _TINKER_FREESTANDING_CTYPE_H
static inline int isspace(int c) { return c == ' ' || c == '\\t' || c == '\\n' || c == '\\r' || c == '\\f' || c == '\\v'; }
static inline int isdigit(int c) { return c >= '0' && c <= '9'; }
static inline int isxdigit(int c) { return isdigit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
static inline int isalpha(int c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
static inline int isalnum(int c) { return isalpha(c) || isdigit(c); }
static inline int isupper(int c) { return c >= 'A' && c <= 'Z'; }
static inline int islower(int c) { return c >= 'a' && c <= 'z'; }
static inline int tolower(int c) { return isupper(c) ? (c + 32) : c; }
static inline int toupper(int c) { return islower(c) ? (c - 32) : c; }
static inline int isprint(int c) { return c >= 0x20 && c <= 0x7e; }
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'stdlib.h'), `
#ifndef _TINKER_FREESTANDING_STDLIB_H
#define _TINKER_FREESTANDING_STDLIB_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>

static uint8_t __tinker_heap[12288];
static size_t __tinker_heap_pos = 0;

static inline void *malloc(size_t sz) {
    size_t aligned = (sz + 7u) & ~7u;
    if (aligned == 0) aligned = 8;
    if (__tinker_heap_pos + aligned + 8u > sizeof(__tinker_heap)) return NULL;
    size_t *hdr = (size_t *)(__tinker_heap + __tinker_heap_pos);
    *hdr = aligned;
    void *ptr = (void *)(__tinker_heap + __tinker_heap_pos + 8u);
    __tinker_heap_pos += aligned + 8u;
    return ptr;
}
static inline void *calloc(size_t nmemb, size_t sz) {
    size_t total = nmemb * sz;
    void *p = malloc(total);
    if (p) memset(p, 0, total);
    return p;
}
static inline void *realloc(void *ptr, size_t sz) {
    if (!ptr) return malloc(sz);
    size_t old_sz = *((size_t *)((uint8_t *)ptr - 8u));
    if (sz <= old_sz) return ptr;
    void *np = malloc(sz);
    if (!np) return NULL;
    memcpy(np, ptr, old_sz);
    return np;
}
static inline void free(void *ptr) { (void)ptr; }
static inline int abs(int x) { return x < 0 ? -x : x; }
static inline long strtol(const char *s, char **endp, int base) {
    while (isspace((unsigned char)*s)) s++;
    int neg = 0;
    if (*s == '-') { neg = 1; s++; } else if (*s == '+') { s++; }
    if (base == 0) {
        if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) { base = 16; s += 2; }
        else if (s[0] == '0') { base = 8; }
        else { base = 10; }
    } else if (base == 16 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        s += 2;
    }
    long v = 0;
    while (*s) {
        int d = -1;
        if (*s >= '0' && *s <= '9') d = *s - '0';
        else if (*s >= 'a' && *s <= 'z') d = *s - 'a' + 10;
        else if (*s >= 'A' && *s <= 'Z') d = *s - 'A' + 10;
        if (d < 0 || d >= base) break;
        v = v * base + d;
        s++;
    }
    if (endp) *endp = (char *)s;
    return neg ? -v : v;
}
static inline long long strtoll(const char *s, char **endp, int base) {
    return (long long)strtol(s, endp, base);
}
static inline unsigned long strtoul(const char *s, char **endp, int base) {
    return (unsigned long)strtol(s, endp, base);
}
static inline int atoi(const char *s) { return (int)strtol(s, NULL, 10); }
static inline double strtod(const char *s, char **endp) {
    while (isspace((unsigned char)*s)) s++;
    int neg = 0;
    if (*s == '-') { neg = 1; s++; } else if (*s == '+') { s++; }
    double v = 0.0;
    while (*s >= '0' && *s <= '9') { v = v * 10.0 + (*s - '0'); s++; }
    if (*s == '.') {
        s++;
        double frac = 0.1;
        while (*s >= '0' && *s <= '9') { v += (*s - '0') * frac; frac *= 0.1; s++; }
    }
    if (endp) *endp = (char *)s;
    return neg ? -v : v;
}
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'assert.h'), `
#ifndef _TINKER_FREESTANDING_ASSERT_H
#define _TINKER_FREESTANDING_ASSERT_H
#define assert(expr) ((void)0)
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'stdio.h'), `
#ifndef _TINKER_FREESTANDING_STDIO_H
#define _TINKER_FREESTANDING_STDIO_H
#include <stddef.h>
#include <stdarg.h>
typedef struct { int _unused; } FILE;
#define EOF (-1)
static inline FILE *fopen(const char *p, const char *m) { (void)p; (void)m; return NULL; }
static inline int fclose(FILE *f) { (void)f; return 0; }
static inline char *fgets(char *s, int n, FILE *f) { (void)s; (void)n; (void)f; return NULL; }
static inline int sprintf(char *buf, const char *fmt, ...) { (void)buf; (void)fmt; return 0; }
static inline int snprintf(char *buf, size_t n, const char *fmt, ...) { (void)buf; (void)n; (void)fmt; return 0; }
static inline int printf(const char *fmt, ...) { (void)fmt; return 0; }
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'errno.h'), `
#ifndef _TINKER_FREESTANDING_ERRNO_H
#define _TINKER_FREESTANDING_ERRNO_H
static int errno = 0;
#define EINVAL 22
#define ERANGE 34
#endif
`, 'utf8');

  mkdirSync(join(shimDir, 'sys'), {recursive: true});
  writeFileSync(join(shimDir, 'sys', 'types.h'), `
#ifndef _TINKER_SYS_TYPES_H
#define _TINKER_SYS_TYPES_H
#include <stddef.h>
#include <stdint.h>
typedef intptr_t ssize_t;
#endif
`, 'utf8');
  writeFileSync(join(shimDir, 'inttypes.h'), '#include <stdint.h>\n', 'utf8');
  writeFileSync(join(shimDir, 'math.h'), `
#ifndef _TINKER_FREESTANDING_MATH_H
#define _TINKER_FREESTANDING_MATH_H
#define INFINITY __builtin_inff()
#define NAN __builtin_nanf("")
static inline double fabs(double x) { return x < 0.0 ? -x : x; }
static inline double floor(double x) { long long i = (long long)x; return (x < (double)i) ? (double)(i - 1) : (double)i; }
static inline double ceil(double x) { long long i = (long long)x; return (x > (double)i) ? (double)(i + 1) : (double)i; }
static inline int isnan(double x) { return x != x; }
static inline int isinf(double x) { return x == INFINITY || x == -INFINITY; }
#endif
`, 'utf8');
}

function buildOssCatalog() {
  return [
    // 1. zserge/jsmn (MIT) — JSON tokenizer
    {
      slug: 'jsmn',
      family: 'wave14-osswasm-jsmn',
      repo: 'zserge/jsmn',
      license: 'MIT',
      category: 'parser_json',
      exports: ['jsmn_count_tokens'],
      wrapper: `
#include <stdint.h>
#include "jsmn.h"

__attribute__((export_name("jsmn_count_tokens")))
int32_t jsmn_count_tokens(const char *json, uint32_t len, uint32_t max_toks) {
    jsmn_parser p;
    jsmntok_t toks[32];
    if (max_toks > 32) max_toks = 32;
    jsmn_init(&p);
    int r = jsmn_parse(&p, json, len, toks, max_toks);
    if (r < 0) return r;
    int32_t score = r * 100;
    for (int i = 0; i < r; i++) {
        score += (int32_t)toks[i].type * 10 + (toks[i].end - toks[i].start);
    }
    return score;
}
`,
      pairs: [
        {
          kind: 'valid-object-vs-array',
          a: {entry: 'jsmn_count_tokens', args: [A, 17, 16], initialMemory: [{offset: A, hex: utf8Hex('{"a":1,"b":[2,3]}')}], format: 'compact-ir'},
          b: {entry: 'jsmn_count_tokens', args: [A, 14, 16], initialMemory: [{offset: A, hex: utf8Hex('[1,"two",true]')}], format: 'compact-ir'},
        },
        {
          kind: 'enough-tokens-vs-nomem',
          a: {entry: 'jsmn_count_tokens', args: [A, 11, 8], initialMemory: [{offset: A, hex: utf8Hex('{"k":[1,2]}')}], format: 'compact-ir'},
          b: {entry: 'jsmn_count_tokens', args: [A, 11, 3], initialMemory: [{offset: A, hex: utf8Hex('{"k":[1,2]}')}], format: 'compact-ir'},
        },
        {
          kind: 'valid-vs-truncated-json',
          a: {entry: 'jsmn_count_tokens', args: [A, 8, 16], initialMemory: [{offset: A, hex: utf8Hex('{"x":42}')}], format: 'compact-ir'},
          b: {entry: 'jsmn_count_tokens', args: [A, 7, 16], initialMemory: [{offset: A, hex: utf8Hex('{"x":42')}], format: 'compact-ir'},
        },
      ],
    },

    // 2. tidwall/match.c (MIT) — Glob/wildcard matcher
    {
      slug: 'tidwall-match',
      family: 'wave14-osswasm-tidwall-match',
      repo: 'tidwall/match.c',
      license: 'MIT',
      category: 'string_match',
      exports: ['glob_match'],
      extraSources: ['match.c'],
      wrapper: `
#include <stdint.h>
#include "match.h"

__attribute__((export_name("glob_match")))
int32_t glob_match(const char *str, int32_t slen, const char *pat, int32_t plen) {
    return match(str, slen, pat, plen) ? 1 : 0;
}
`,
      pairs: [
        {
          kind: 'wildcard-hit-vs-miss',
          a: {entry: 'glob_match', args: [A, 10, B, 8], initialMemory: [{offset: A, hex: utf8Hex('hello.wasm')}, {offset: B, hex: utf8Hex('he*.w?sm')}], format: 'compact-ir'},
          b: {entry: 'glob_match', args: [A, 10, B, 8], initialMemory: [{offset: A, hex: utf8Hex('hello.rust')}, {offset: B, hex: utf8Hex('he*.w?sm')}], format: 'compact-ir'},
        },
        {
          kind: 'flat-wat-qmark-exact-len',
          a: {entry: 'glob_match', args: [A, 4, B, 4], initialMemory: [{offset: A, hex: utf8Hex('v1.2')}, {offset: B, hex: utf8Hex('v?.?')}], format: 'flat-wat'},
          b: {entry: 'glob_match', args: [A, 5, B, 4], initialMemory: [{offset: A, hex: utf8Hex('v10.2')}, {offset: B, hex: utf8Hex('v?.?')}], format: 'flat-wat'},
        },
      ],
    },

    // 3. jwerle/murmurhash.c (MIT) — MurmurHash3-32
    {
      slug: 'murmurhash',
      family: 'wave14-osswasm-murmurhash',
      repo: 'jwerle/murmurhash.c',
      license: 'MIT',
      category: 'checksum_hash',
      exports: ['mmh3_32'],
      extraSources: ['murmurhash.c'],
      wrapper: `
#include <stdint.h>
#include "murmurhash.h"

__attribute__((export_name("mmh3_32")))
uint32_t mmh3_32(const char *key, uint32_t len, uint32_t seed) {
    return murmurhash(key, len, seed);
}
`,
      pairs: [
        {
          kind: 'seed-flip',
          a: {entry: 'mmh3_32', args: [A, 6, 0], initialMemory: [{offset: A, hex: utf8Hex('murmur')}], format: 'compact-ir'},
          b: {entry: 'mmh3_32', args: [A, 6, 42], initialMemory: [{offset: A, hex: utf8Hex('murmur')}], format: 'compact-ir'},
        },
        {
          kind: 'flat-wat-tail-bytes',
          a: {entry: 'mmh3_32', args: [A, 5, 7], initialMemory: [{offset: A, hex: utf8Hex('abcdefg')}], format: 'flat-wat'},
          b: {entry: 'mmh3_32', args: [A, 7, 7], initialMemory: [{offset: A, hex: utf8Hex('abcdefg')}], format: 'flat-wat'},
        },
      ],
    },

    // 4. amosnier/sha-2 (0BSD) — Real SHA-256
    {
      slug: 'sha256',
      family: 'wave14-osswasm-sha256',
      repo: 'amosnier/sha-2',
      license: '0BSD',
      category: 'crypto',
      exports: ['sha256_hash'],
      extraSources: ['sha-256.c'],
      wrapper: `
#include <stdint.h>
#include "sha-256.h"

__attribute__((export_name("sha256_hash")))
uint32_t sha256_hash(const uint8_t *in, uint32_t len, uint8_t *out32) {
    calc_sha_256(out32, in, len);
    return ((uint32_t)out32[0] << 24) | ((uint32_t)out32[1] << 16) | ((uint32_t)out32[2] << 8) | (uint32_t)out32[3];
}
`,
      pairs: [
        {
          kind: 'avalanche-1-bit',
          a: {entry: 'sha256_hash', args: [A, 3, B], initialMemory: [{offset: A, hex: utf8Hex('abc')}], format: 'compact-ir'},
          b: {entry: 'sha256_hash', args: [A, 3, B], initialMemory: [{offset: A, hex: utf8Hex('abd')}], format: 'compact-ir'},
        },
        {
          kind: 'flat-wat-empty-vs-single',
          a: {entry: 'sha256_hash', args: [A, 0, B], initialMemory: [{offset: A, hex: utf8Hex('Z')}], format: 'flat-wat'},
          b: {entry: 'sha256_hash', args: [A, 1, B], initialMemory: [{offset: A, hex: utf8Hex('Z')}], format: 'flat-wat'},
        },
      ],
    },

    // 5. sheredom/utf8.h (Unlicense) — UTF-8 validation & codepoint length
    {
      slug: 'utf8h',
      family: 'wave14-osswasm-utf8h',
      repo: 'sheredom/utf8.h',
      license: 'Unlicense',
      category: 'encoding',
      exports: ['utf8_inspect'],
      wrapper: `
#include <stdint.h>
#include "utf8.h"

__attribute__((export_name("utf8_inspect")))
int32_t utf8_inspect(const uint8_t *buf) {
    const void *bad = utf8valid(buf);
    if (bad != NULL) {
        return -(int32_t)((const uint8_t *)bad - buf) - 1;
    }
    return (int32_t)utf8len(buf);
}
`,
      pairs: [
        {
          kind: 'multibyte-utf8-vs-ascii',
          a: {entry: 'utf8_inspect', args: [A], initialMemory: [{offset: A, hex: utf8Hex('café\0')}], format: 'compact-ir'},
          b: {entry: 'utf8_inspect', args: [A], initialMemory: [{offset: A, hex: utf8Hex('cafe!\0')}], format: 'compact-ir'},
        },
        {
          kind: 'flat-wat-valid-euro-vs-bad-cont',
          a: {entry: 'utf8_inspect', args: [A], initialMemory: [{offset: A, hex: u8Hex([0x61, 0xE2, 0x82, 0xAC, 0x00])}], format: 'flat-wat'},
          b: {entry: 'utf8_inspect', args: [A], initialMemory: [{offset: A, hex: u8Hex([0x61, 0xE2, 0x28, 0xA1, 0x00])}], format: 'flat-wat'},
        },
      ],
    },

    // 6. benhoyt/inih (BSD-3-Clause) — Real INI parser
    {
      slug: 'inih',
      family: 'wave14-osswasm-inih',
      repo: 'benhoyt/inih',
      license: 'BSD-3-Clause',
      category: 'parser_config',
      exports: ['parse_ini_sum'],
      extraSources: ['ini.c'],
      extraFlags: ['-DINI_USE_STACK=1', '-DINI_ALLOW_MULTILINE=0', '-DINI_STOP_ON_FIRST_ERROR=1', '-DINI_MAX_LINE=128'],
      wrapper: `
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "ini.h"

typedef struct {
    int32_t count;
    int32_t sum;
    int32_t prod_hits;
} IniAcc;

static int ini_cb(void *user, const char *section, const char *name, const char *value) {
    IniAcc *acc = (IniAcc *)user;
    acc->count += 1;
    acc->sum += atoi(value);
    if (strcmp(section, "prod") == 0 && strcmp(name, "workers") == 0) {
        acc->prod_hits += 1;
    }
    return 1;
}

__attribute__((export_name("parse_ini_sum")))
int32_t parse_ini_sum(const char *src) {
    IniAcc acc = {0, 0, 0};
    int err = ini_parse_string(src, ini_cb, &acc);
    if (err != 0) return -err;
    return acc.prod_hits * 10000 + acc.count * 100 + acc.sum;
}
`,
      pairs: [
        {
          kind: 'prod-section-hit-vs-dev',
          a: {entry: 'parse_ini_sum', args: [A], initialMemory: [{offset: A, hex: utf8Hex('[prod]\nworkers=4\nport=80\n\0')}], format: 'compact-ir'},
          b: {entry: 'parse_ini_sum', args: [A], initialMemory: [{offset: A, hex: utf8Hex('[dev]\nworkers=4\nport=80\n\0')}], format: 'compact-ir'},
        },
        {
          kind: 'flat-wat-valid-vs-syntax-error',
          a: {entry: 'parse_ini_sum', args: [A], initialMemory: [{offset: A, hex: utf8Hex('[db]\nmax=12\n\0')}], format: 'flat-wat'},
          b: {entry: 'parse_ini_sum', args: [A], initialMemory: [{offset: A, hex: utf8Hex('[db\nmax=12\n\0')}], format: 'flat-wat'},
        },
      ],
    },

    // 7. veorq/SipHash (CC0) — Real SipHash-2-4
    {
      slug: 'siphash',
      family: 'wave14-osswasm-siphash',
      repo: 'veorq/SipHash',
      license: 'CC0-1.0',
      category: 'crypto',
      exports: ['siphash24_u32'],
      extraSources: ['siphash.c'],
      wrapper: `
#include <stdint.h>
#include <stddef.h>
int siphash(const void *in, const size_t inlen, const void *k, uint8_t *out, const size_t outlen);

__attribute__((export_name("siphash24_u32")))
uint32_t siphash24_u32(const uint8_t *in, uint32_t inlen, const uint8_t *key16, uint8_t *out8) {
    siphash(in, inlen, key16, out8, 8);
    return (uint32_t)out8[0] | ((uint32_t)out8[1] << 8) | ((uint32_t)out8[2] << 16) | ((uint32_t)out8[3] << 24);
}
`,
      pairs: [
        {
          kind: 'key-byte-flip',
          a: {
            entry: 'siphash24_u32', args: [A, 5, B, C],
            initialMemory: [
              {offset: A, hex: utf8Hex('hello')},
              {offset: B, hex: u8Hex([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15])},
            ],
            format: 'compact-ir',
          },
          b: {
            entry: 'siphash24_u32', args: [A, 5, B, C],
            initialMemory: [
              {offset: A, hex: utf8Hex('hello')},
              {offset: B, hex: u8Hex([1,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15])},
            ],
            format: 'compact-ir',
          },
        },
        {
          kind: 'flat-wat-msg-len-4-vs-5',
          a: {
            entry: 'siphash24_u32', args: [A, 4, B, C],
            initialMemory: [
              {offset: A, hex: utf8Hex('sip45')},
              {offset: B, hex: u8Hex([15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0])},
            ],
            format: 'flat-wat',
          },
          b: {
            entry: 'siphash24_u32', args: [A, 5, B, C],
            initialMemory: [
              {offset: A, hex: utf8Hex('sip45')},
              {offset: B, hex: u8Hex([15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0])},
            ],
            format: 'flat-wat',
          },
        },
      ],
    },

    // 8. jacquesf/COBS-Consistent-Overhead-Byte-Stuffing (MIT) — COBS framing
    {
      slug: 'cobs',
      family: 'wave14-osswasm-cobs',
      repo: 'jacquesf/COBS-Consistent-Overhead-Byte-Stuffing',
      license: 'MIT',
      category: 'encoding',
      exports: ['cobs_enc', 'cobs_dec'],
      extraSources: ['cobs.c'],
      wrapper: `
#include <stdint.h>
#include "cobs.h"

__attribute__((export_name("cobs_enc")))
int32_t cobs_enc(const uint8_t *in, uint32_t len, uint8_t *out) {
    return (int32_t)cobs_encode(in, len, out);
}

__attribute__((export_name("cobs_dec")))
int32_t cobs_dec(const uint8_t *in, uint32_t len, uint8_t *out) {
    return (int32_t)cobs_decode(in, len, out);
}
`,
      pairs: [
        {
          kind: 'encode-zero-interior-vs-nonzero',
          a: {entry: 'cobs_enc', args: [A, 4, B], initialMemory: [{offset: A, hex: u8Hex([11, 22, 0, 33])}], format: 'compact-ir'},
          b: {entry: 'cobs_enc', args: [A, 4, B], initialMemory: [{offset: A, hex: u8Hex([11, 22, 44, 33])}], format: 'compact-ir'},
        },
        {
          kind: 'flat-wat-decode-zeros',
          a: {entry: 'cobs_dec', args: [A, 5, B], initialMemory: [{offset: A, hex: u8Hex([3, 11, 22, 2, 33])}], format: 'flat-wat'},
          b: {entry: 'cobs_dec', args: [A, 5, B], initialMemory: [{offset: A, hex: u8Hex([2, 11, 3, 22, 33])}], format: 'flat-wat'},
        },
      ],
    },

    // 9. kokke/tiny-AES-c (Unlicense) — AES-128 ECB
    {
      slug: 'tiny-aes',
      family: 'wave14-osswasm-tiny-aes',
      repo: 'kokke/tiny-AES-c',
      license: 'Unlicense',
      category: 'crypto',
      exports: ['aes128_ecb_enc'],
      extraSources: ['aes.c'],
      extraFlags: ['-DAES128=1', '-DECB=1', '-DCBC=0', '-DCTR=0'],
      wrapper: `
#include <stdint.h>
#include "aes.h"

__attribute__((export_name("aes128_ecb_enc")))
uint32_t aes128_ecb_enc(const uint8_t *key16, uint8_t *block16) {
    struct AES_ctx ctx;
    AES_init_ctx(&ctx, key16);
    AES_ECB_encrypt(&ctx, block16);
    return ((uint32_t)block16[0] << 24) | ((uint32_t)block16[1] << 16) | ((uint32_t)block16[2] << 8) | (uint32_t)block16[3];
}
`,
      pairs: [
        {
          kind: 'plaintext-lsb-flip',
          a: {
            entry: 'aes128_ecb_enc', args: [A, B],
            initialMemory: [
              {offset: A, hex: u8Hex([0x2b,0x7e,0x15,0x16,0x28,0xae,0xd2,0xa6,0xab,0xf7,0x15,0x88,0x09,0xcf,0x4f,0x3c])},
              {offset: B, hex: u8Hex([0x32,0x43,0xf6,0xa8,0x88,0x5a,0x30,0x8d,0x31,0x31,0x98,0xa2,0xe0,0x37,0x07,0x34])},
            ],
            format: 'compact-ir',
          },
          b: {
            entry: 'aes128_ecb_enc', args: [A, B],
            initialMemory: [
              {offset: A, hex: u8Hex([0x2b,0x7e,0x15,0x16,0x28,0xae,0xd2,0xa6,0xab,0xf7,0x15,0x88,0x09,0xcf,0x4f,0x3c])},
              {offset: B, hex: u8Hex([0x32,0x43,0xf6,0xa8,0x88,0x5a,0x30,0x8d,0x31,0x31,0x98,0xa2,0xe0,0x37,0x07,0x35])},
            ],
            format: 'compact-ir',
          },
        },
        {
          kind: 'flat-wat-key-byte-flip',
          a: {
            entry: 'aes128_ecb_enc', args: [A, B],
            initialMemory: [
              {offset: A, hex: u8Hex([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15])},
              {offset: B, hex: u8Hex([0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1])},
            ],
            format: 'flat-wat',
          },
          b: {
            entry: 'aes128_ecb_enc', args: [A, B],
            initialMemory: [
              {offset: A, hex: u8Hex([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,16])},
              {offset: B, hex: u8Hex([0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1])},
            ],
            format: 'flat-wat',
          },
        },
      ],
    },

    // 10. kokke/tiny-regex-c (Unlicense) — Real Regex Engine
    {
      slug: 'tiny-regex',
      family: 'wave14-osswasm-tiny-regex',
      repo: 'kokke/tiny-regex-c',
      license: 'Unlicense',
      category: 'regex',
      exports: ['regex_find'],
      extraSources: ['re.c'],
      wrapper: `
#include <stdint.h>
#include "re.h"

__attribute__((export_name("regex_find")))
int32_t regex_find(const char *pattern, const char *text) {
    int match_len = 0;
    int idx = re_match(pattern, text, &match_len);
    if (idx < 0) return -1;
    return idx * 100 + match_len;
}
`,
      pairs: [
        {
          kind: 'digit-class-hit-vs-miss',
          a: {entry: 'regex_find', args: [A, B], initialMemory: [{offset: A, hex: utf8Hex('\\d+\0')}, {offset: B, hex: utf8Hex('id=482!\0')}], format: 'compact-ir'},
          b: {entry: 'regex_find', args: [A, B], initialMemory: [{offset: A, hex: utf8Hex('\\d+\0')}, {offset: B, hex: utf8Hex('id=abc!\0')}], format: 'compact-ir'},
        },
        {
          kind: 'anchored-start-vs-unanchored',
          a: {entry: 'regex_find', args: [A, B], initialMemory: [{offset: A, hex: utf8Hex('^foo\0')}, {offset: B, hex: utf8Hex('barfoo\0')}], format: 'compact-ir'},
          b: {entry: 'regex_find', args: [A, B], initialMemory: [{offset: A, hex: utf8Hex('foo\0')}, {offset: B, hex: utf8Hex('barfoo\0')}], format: 'compact-ir'},
        },
      ],
    },

    // 11. Cyan4973/xxHash (BSD-2-Clause) — Real XXH32
    {
      slug: 'xxhash',
      family: 'wave14-osswasm-xxhash',
      repo: 'Cyan4973/xxHash',
      license: 'BSD-2-Clause',
      category: 'checksum_hash',
      exports: ['xxh32_run'],
      extraFlags: ['-DXXH_INLINE_ALL', '-DXXH_NO_LONG_LONG', '-DXXH_NO_STDLIB'],
      wrapper: `
#include <stdint.h>
#include "xxhash.h"

__attribute__((export_name("xxh32_run")))
uint32_t xxh32_run(const uint8_t *buf, uint32_t len, uint32_t seed) {
    return XXH32(buf, len, seed);
}
`,
      pairs: [
        {
          kind: 'short-vs-stripe-16b',
          a: {entry: 'xxh32_run', args: [A, 8, 0], initialMemory: [{offset: A, hex: utf8Hex('0123456789abcdef')}], format: 'compact-ir'},
          b: {entry: 'xxh32_run', args: [A, 16, 0], initialMemory: [{offset: A, hex: utf8Hex('0123456789abcdef')}], format: 'compact-ir'},
        },
        {
          kind: 'flat-wat-seed-flip',
          a: {entry: 'xxh32_run', args: [A, 5, 1], initialMemory: [{offset: A, hex: utf8Hex('xxh32')}], format: 'flat-wat'},
          b: {entry: 'xxh32_run', args: [A, 5, 2], initialMemory: [{offset: A, hex: utf8Hex('xxh32')}], format: 'flat-wat'},
        },
      ],
    },

    // 12. antirez/smaz (BSD-3-Clause) — Short string compressor
    {
      slug: 'smaz',
      family: 'wave14-osswasm-smaz',
      repo: 'antirez/smaz',
      license: 'BSD-3-Clause',
      category: 'compression',
      exports: ['smaz_roundtrip'],
      extraSources: ['smaz.c'],
      wrapper: `
#include <stdint.h>
#include "smaz.h"

__attribute__((export_name("smaz_roundtrip")))
int32_t smaz_roundtrip(const char *in, int32_t len, char *comp_out, char *decomp_out) {
    int clen = smaz_compress((char *)in, len, comp_out, 128);
    int dlen = smaz_decompress(comp_out, clen, decomp_out, 128);
    int eq = (dlen == len);
    for (int i = 0; i < len && eq; i++) {
        if (in[i] != decomp_out[i]) eq = 0;
    }
    return eq ? (clen * 100 + dlen) : -1;
}
`,
      pairs: [
        {
          kind: 'english-compresses-vs-random',
          a: {entry: 'smaz_roundtrip', args: [A, 13, B, C], initialMemory: [{offset: A, hex: utf8Hex('the quick fox')}], format: 'compact-ir'},
          b: {entry: 'smaz_roundtrip', args: [A, 8, B, C], initialMemory: [{offset: A, hex: utf8Hex('ZQ9#X7!K')}], format: 'compact-ir'},
        },
        {
          kind: 'url-vs-word',
          a: {entry: 'smaz_roundtrip', args: [A, 11, B, C], initialMemory: [{offset: A, hex: utf8Hex('http://a.io')}], format: 'compact-ir'},
          b: {entry: 'smaz_roundtrip', args: [A, 11, B, C], initialMemory: [{offset: A, hex: utf8Hex('hello world')}], format: 'compact-ir'},
        },
      ],
    },

    // 13. skeeto/optparse (Unlicense) — Real POSIX getopt option parser
    {
      slug: 'optparse',
      family: 'wave14-osswasm-optparse',
      repo: 'skeeto/optparse',
      license: 'Unlicense',
      category: 'parser_cli',
      exports: ['parse_flags'],
      extraFlags: ['-DOPTPARSE_IMPLEMENTATION'],
      wrapper: `
#include <stdint.h>
#include <stdlib.h>
#include "optparse.h"

__attribute__((export_name("parse_flags")))
int32_t parse_flags(char *cmdline) {
    char *argv[12];
    int argc = 0;
    char *p = cmdline;
    while (*p && argc < 11) {
        while (*p == ' ') p++;
        if (!*p) break;
        argv[argc++] = p;
        while (*p && *p != ' ') p++;
        if (*p) *p++ = '\\0';
    }
    argv[argc] = NULL;

    struct optparse opts;
    optparse_init(&opts, argv);
    int32_t verbose = 0;
    int32_t count = 1;
    int opt;
    while ((opt = optparse(&opts, "vn:")) != -1) {
        if (opt == 'v') verbose++;
        else if (opt == 'n') count = atoi(opts.optarg);
        else return -1;
    }
    int32_t positional = 0;
    while (optparse_arg(&opts) != NULL) positional++;
    return verbose * 1000 + count * 10 + positional;
}
`,
      pairs: [
        {
          kind: 'bundled-flags-vs-unknown-flag',
          a: {entry: 'parse_flags', args: [A], initialMemory: [{offset: A, hex: utf8Hex('app -vv -n 7 a b\0')}], format: 'compact-ir'},
          b: {entry: 'parse_flags', args: [A], initialMemory: [{offset: A, hex: utf8Hex('app -vz -n 7 a b\0')}], format: 'compact-ir'},
        },
        {
          kind: 'flat-wat-double-dash',
          a: {entry: 'parse_flags', args: [A], initialMemory: [{offset: A, hex: utf8Hex('app -v -- -v x\0')}], format: 'flat-wat'},
          b: {entry: 'parse_flags', args: [A], initialMemory: [{offset: A, hex: utf8Hex('app -v -v x\0')}], format: 'flat-wat'},
        },
      ],
    },

    // 14. B-Con/crypto-algorithms (Public Domain) — SHA-1 & Base64
    {
      slug: 'bcon-crypto',
      family: 'wave14-osswasm-bcon-sha1',
      repo: 'B-Con/crypto-algorithms',
      license: 'Public-Domain',
      category: 'crypto',
      exports: ['sha1_head', 'b64_enc_len'],
      extraSources: ['sha1.c', 'base64.c'],
      wrapper: `
#include <stdint.h>
#include "sha1.h"
#include "base64.h"

__attribute__((export_name("sha1_head")))
uint32_t sha1_head(const uint8_t *in, uint32_t len, uint8_t *out20) {
    SHA1_CTX ctx;
    sha1_init(&ctx);
    sha1_update(&ctx, in, len);
    sha1_final(&ctx, out20);
    return ((uint32_t)out20[0] << 24) | ((uint32_t)out20[1] << 16) | ((uint32_t)out20[2] << 8) | (uint32_t)out20[3];
}

__attribute__((export_name("b64_enc_len")))
uint32_t b64_enc_len(const uint8_t *in, uint32_t len, uint8_t *out) {
    return (uint32_t)base64_encode(in, out, len, 0);
}
`,
      pairs: [
        {
          kind: 'sha1-byte-flip',
          a: {entry: 'sha1_head', args: [A, 3, B], initialMemory: [{offset: A, hex: utf8Hex('abc')}], format: 'compact-ir'},
          b: {entry: 'sha1_head', args: [A, 3, B], initialMemory: [{offset: A, hex: utf8Hex('abC')}], format: 'compact-ir'},
        },
        {
          kind: 'flat-wat-b64-padding',
          a: {entry: 'b64_enc_len', args: [A, 4, B], initialMemory: [{offset: A, hex: utf8Hex('Man!')}], format: 'flat-wat'},
          b: {entry: 'b64_enc_len', args: [A, 5, B], initialMemory: [{offset: A, hex: utf8Hex('Man!5')}], format: 'flat-wat'},
        },
      ],
    },

    // 15. rafagafe/tiny-json (MIT) — Static-pool JSON parser
    {
      slug: 'tiny-json',
      family: 'wave14-osswasm-tiny-json',
      repo: 'rafagafe/tiny-json',
      license: 'MIT',
      category: 'parser_json',
      exports: ['tjson_sum_scores'],
      extraSources: ['tiny-json.c'],
      wrapper: `
#include <stdint.h>
#include "tiny-json.h"

__attribute__((export_name("tjson_sum_scores")))
int32_t tjson_sum_scores(char *json_mut) {
    json_t pool[24];
    const json_t *root = json_create(json_mut, pool, 24);
    if (!root) return -1;
    const json_t *active = json_getProperty(root, "active");
    if (!active || json_getType(active) != JSON_BOOLEAN || !json_getBoolean(active)) {
        return 0;
    }
    const json_t *scores = json_getProperty(root, "scores");
    if (!scores || json_getType(scores) != JSON_ARRAY) return -2;
    int32_t sum = 0;
    for (const json_t *c = json_getChild(scores); c != NULL; c = json_getSibling(c)) {
        sum += (int32_t)json_getInteger(c);
    }
    return sum;
}
`,
      pairs: [
        {
          kind: 'active-true-vs-false',
          a: {entry: 'tjson_sum_scores', args: [A], initialMemory: [{offset: A, hex: utf8Hex('{"active":true,"scores":[10,25,7]}\0')}], format: 'compact-ir'},
          b: {entry: 'tjson_sum_scores', args: [A], initialMemory: [{offset: A, hex: utf8Hex('{"active":false,"scores":[10,25,7]}\0')}], format: 'compact-ir'},
        },
        {
          kind: 'missing-scores-vs-present',
          a: {entry: 'tjson_sum_scores', args: [A], initialMemory: [{offset: A, hex: utf8Hex('{"active":true,"scores":[3,9]}\0')}], format: 'compact-ir'},
          b: {entry: 'tjson_sum_scores', args: [A], initialMemory: [{offset: A, hex: utf8Hex('{"active":true,"other":1}\0')}], format: 'compact-ir'},
        },
      ],
    },

    // 16. h2o/picohttpparser (MIT) — HTTP/1.1 chunked decoder (lean with --gc-sections)
    {
      slug: 'picohttpparser',
      family: 'wave14-osswasm-picohttpparser',
      repo: 'h2o/picohttpparser',
      license: 'MIT',
      category: 'parser_http',
      exports: ['decode_http_chunked'],
      extraSources: ['picohttpparser.c'],
      wrapper: `
#include <stdint.h>
#include <string.h>
#include "picohttpparser.h"

__attribute__((export_name("decode_http_chunked")))
int32_t decode_http_chunked(char *buf, uint32_t len) {
    struct phr_chunked_decoder dec;
    memset(&dec, 0, sizeof(dec));
    size_t sz = len;
    ssize_t r = phr_decode_chunked(&dec, buf, &sz);
    if (r < 0) return (int32_t)r;
    return (int32_t)sz;
}
`,
      pairs: [
        {
          kind: 'two-chunks-vs-one-chunk',
          a: {entry: 'decode_http_chunked', args: [A, 19], initialMemory: [{offset: A, hex: utf8Hex('3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n')}], format: 'compact-ir'},
          b: {entry: 'decode_http_chunked', args: [A, 12], initialMemory: [{offset: A, hex: utf8Hex('3\r\nabc\r\n0\r\n\r\n')}], format: 'compact-ir'},
        },
        {
          kind: 'flat-wat-valid-vs-incomplete',
          a: {entry: 'decode_http_chunked', args: [A, 13], initialMemory: [{offset: A, hex: utf8Hex('4\r\nhttp\r\n0\r\n\r\n')}], format: 'flat-wat'},
          b: {entry: 'decode_http_chunked', args: [A, 9], initialMemory: [{offset: A, hex: utf8Hex('4\r\nhttp\r\n')}], format: 'flat-wat'},
        },
      ],
    },

    // 17. kokke/tiny-bignum-c (Unlicense) — Arbitrary-precision bignum (compact BN_ARRAY_SIZE=2)
    {
      slug: 'tiny-bignum',
      family: 'wave14-osswasm-tiny-bignum',
      repo: 'kokke/tiny-bignum-c',
      license: 'Unlicense',
      category: 'bigint',
      exports: ['bn_arith'],
      extraSources: ['bn.c'],
      extraFlags: ['-DBN_ARRAY_SIZE=2'],
      wrapper: `
#include <stdint.h>
#include "bn.h"

__attribute__((export_name("bn_arith")))
uint32_t bn_arith(uint32_t a_val, uint32_t b_val, uint32_t c_val, uint32_t sub_mode) {
    struct bn a, b, c, prod, res;
    bignum_from_int(&a, a_val);
    bignum_from_int(&b, b_val);
    bignum_from_int(&c, c_val);
    bignum_mul(&a, &b, &prod);
    if (sub_mode) {
        bignum_sub(&prod, &c, &res);
    } else {
        bignum_add(&prod, &c, &res);
    }
    return (uint32_t)bignum_to_int(&res);
}
`,
      pairs: [
        {
          kind: 'add-vs-sub-after-mul',
          a: {entry: 'bn_arith', args: [120, 120, 44, 0], format: 'compact-ir'},
          b: {entry: 'bn_arith', args: [120, 120, 44, 1], format: 'compact-ir'},
        },
        {
          kind: 'flat-wat-word-carry',
          a: {entry: 'bn_arith', args: [65536, 16, 100, 0], format: 'flat-wat'},
          b: {entry: 'bn_arith', args: [65536, 16, 100, 1], format: 'flat-wat'},
        },
      ],
    },

    // 18. lz4/lz4 (BSD-2-Clause) — Real LZ4 Block Decompressor
    {
      slug: 'lz4',
      family: 'wave14-osswasm-lz4',
      repo: 'lz4/lz4',
      license: 'BSD-2-Clause',
      category: 'compression',
      exports: ['lz4_decomp'],
      extraSources: ['lib/lz4.c'],
      extraFlags: ['-Ilib', '-DLZ4_FREESTANDING=1', '-DLZ4_memcpy=memcpy', '-DLZ4_memmove=memmove', '-DLZ4_memset=memset'],
      wrapper: `
#include <stdint.h>
#include <string.h>
#include "lib/lz4.h"

__attribute__((export_name("lz4_decomp")))
int32_t lz4_decomp(const char *src, int32_t src_len, char *dst, int32_t dst_cap) {
    return (int32_t)LZ4_decompress_safe(src, dst, src_len, dst_cap);
}
`,
      pairs: [
        {
          kind: 'full-cap-vs-overflow-cap',
          a: {entry: 'lz4_decomp', args: [A, 12, B, 64], initialMemory: [{offset: A, hex: u8Hex([0x30, 0x61, 0x62, 0x63, 0x03, 0x00, 0x50, 0x31, 0x32, 0x33, 0x34, 0x35])}], format: 'compact-ir'},
          b: {entry: 'lz4_decomp', args: [A, 12, B, 10], initialMemory: [{offset: A, hex: u8Hex([0x30, 0x61, 0x62, 0x63, 0x03, 0x00, 0x50, 0x31, 0x32, 0x33, 0x34, 0x35])}], format: 'compact-ir'},
        },
        {
          kind: 'offset-1-rle-vs-offset-2',
          a: {entry: 'lz4_decomp', args: [A, 11, B, 64], initialMemory: [{offset: A, hex: u8Hex([0x20, 0x61, 0x62, 0x01, 0x00, 0x50, 0x78, 0x79, 0x7a, 0x21, 0x21])}], format: 'compact-ir'},
          b: {entry: 'lz4_decomp', args: [A, 11, B, 64], initialMemory: [{offset: A, hex: u8Hex([0x20, 0x61, 0x62, 0x02, 0x00, 0x50, 0x78, 0x79, 0x7a, 0x21, 0x21])}], format: 'compact-ir'},
        },
      ],
    },

    // 19. lammertb/libcrc (MIT) — Real CRC-16 CCITT
    {
      slug: 'libcrc',
      family: 'wave14-osswasm-libcrc',
      repo: 'lammertb/libcrc',
      license: 'MIT',
      category: 'checksum_hash',
      exports: ['crc16_ccitt_calc'],
      extraSources: ['src/crcccitt.c'],
      extraFlags: ['-Iinclude'],
      wrapper: `
#include <stdint.h>
#include "checksum.h"

__attribute__((export_name("crc16_ccitt_calc")))
uint32_t crc16_ccitt_calc(const uint8_t *buf, uint32_t len, uint32_t ffff_init) {
    if (ffff_init) {
        return (uint32_t)crc_ccitt_ffff(buf, len);
    }
    return (uint32_t)crc_ccitt_1d0f(buf, len);
}
`,
      pairs: [
        {
          kind: 'init-ffff-vs-1d0f',
          a: {entry: 'crc16_ccitt_calc', args: [A, 9, 1], initialMemory: [{offset: A, hex: utf8Hex('123456789')}], format: 'compact-ir'},
          b: {entry: 'crc16_ccitt_calc', args: [A, 9, 0], initialMemory: [{offset: A, hex: utf8Hex('123456789')}], format: 'compact-ir'},
        },
        {
          kind: 'flat-wat-byte-flip',
          a: {entry: 'crc16_ccitt_calc', args: [A, 4, 1], initialMemory: [{offset: A, hex: utf8Hex('TEST')}], format: 'flat-wat'},
          b: {entry: 'crc16_ccitt_calc', args: [A, 4, 1], initialMemory: [{offset: A, hex: utf8Hex('TESU')}], format: 'flat-wat'},
        },
      ],
    },

    // 20. antirez/sds (BSD-2-Clause) — Redis Simple Dynamic Strings
    {
      slug: 'antirez-sds',
      family: 'wave14-osswasm-sds',
      repo: 'antirez/sds',
      license: 'BSD-2-Clause',
      category: 'string_ops',
      exports: ['sds_trim_upper_len'],
      extraSources: ['sds.c'],
      wrapper: `
#include <stdint.h>
#include <string.h>
#include "sds.h"

__attribute__((export_name("sds_trim_upper_len")))
int32_t sds_trim_upper_len(const char *src, const char *cset, uint32_t do_upper, char *out) {
    sds s = sdsnew(src);
    if (!s) return -1;
    s = sdstrim(s, cset);
    if (do_upper) sdstoupper(s);
    size_t n = sdslen(s);
    memcpy(out, s, n);
    out[n] = '\\0';
    return (int32_t)n;
}
`,
      pairs: [
        {
          kind: 'upper-toggle',
          a: {entry: 'sds_trim_upper_len', args: [A, B, 1, C], initialMemory: [{offset: A, hex: utf8Hex('..hello-zig..\0')}, {offset: B, hex: utf8Hex('.\0')}], format: 'compact-ir'},
          b: {entry: 'sds_trim_upper_len', args: [A, B, 0, C], initialMemory: [{offset: A, hex: utf8Hex('..hello-zig..\0')}, {offset: B, hex: utf8Hex('.\0')}], format: 'compact-ir'},
        },
        {
          kind: 'trim-chars-diff',
          a: {entry: 'sds_trim_upper_len', args: [A, B, 0, C], initialMemory: [{offset: A, hex: utf8Hex('  --redis--  \0')}, {offset: B, hex: utf8Hex(' -\0')}], format: 'compact-ir'},
          b: {entry: 'sds_trim_upper_len', args: [A, B, 0, C], initialMemory: [{offset: A, hex: utf8Hex('  --redis--  \0')}, {offset: B, hex: utf8Hex(' \0')}], format: 'compact-ir'},
        },
      ],
    },

    // 21. cesanta/mjson (MIT) — Real Embedded JSON Path Query
    {
      slug: 'mjson',
      family: 'wave14-osswasm-mjson',
      repo: 'cesanta/mjson',
      license: 'MIT',
      category: 'parser_json',
      exports: ['mjson_query_val'],
      extraSources: ['src/mjson.c'],
      extraFlags: ['-Isrc', '-DMJSON_ENABLE_PRINT=0', '-DMJSON_ENABLE_RPC=0', '-DMJSON_ENABLE_MERGE=0', '-DMJSON_ENABLE_PRETTY=0'],
      wrapper: `
#include <stdint.h>
#include "mjson.h"

__attribute__((export_name("mjson_query_val")))
int32_t mjson_query_val(const char *json, int32_t len, const char *path) {
    double val = 0.0;
    if (mjson_get_number(json, len, path, &val)) {
        return (int32_t)val;
    }
    int b = 0;
    if (mjson_get_bool(json, len, path, &b)) {
        return b ? 1 : 0;
    }
    return -999;
}
`,
      pairs: [
        {
          kind: 'nested-array-path-0-vs-1',
          a: {entry: 'mjson_query_val', args: [A, 32, B], initialMemory: [{offset: A, hex: utf8Hex('{"users":[{"age":29},{"age":41}]}')}, {offset: B, hex: utf8Hex('$.users[0].age\0')}], format: 'compact-ir'},
          b: {entry: 'mjson_query_val', args: [A, 32, B], initialMemory: [{offset: A, hex: utf8Hex('{"users":[{"age":29},{"age":41}]}')}, {offset: B, hex: utf8Hex('$.users[1].age\0')}], format: 'compact-ir'},
        },
        {
          kind: 'bool-hit-vs-missing-path',
          a: {entry: 'mjson_query_val', args: [A, 19, B], initialMemory: [{offset: A, hex: utf8Hex('{"cfg":{"ok":true}}')}, {offset: B, hex: utf8Hex('$.cfg.ok\0')}], format: 'compact-ir'},
          b: {entry: 'mjson_query_val', args: [A, 19, B], initialMemory: [{offset: A, hex: utf8Hex('{"cfg":{"ok":true}}')}, {offset: B, hex: utf8Hex('$.cfg.no\0')}], format: 'compact-ir'},
        },
      ],
    },

    // 22. skeeto/branchless-utf8 (Unlicense) — Branchless UTF-8 Decoder
    {
      slug: 'branchless-utf8',
      family: 'wave14-osswasm-branchless-utf8',
      repo: 'skeeto/branchless-utf8',
      license: 'Unlicense',
      category: 'encoding',
      exports: ['utf8_decode_sum'],
      wrapper: `
#include <stdint.h>
#include "utf8.h"

__attribute__((export_name("utf8_decode_sum")))
int32_t utf8_decode_sum(const uint8_t *buf, uint32_t len) {
    const uint8_t *p = buf;
    const uint8_t *end = buf + len;
    uint32_t sum = 0;
    while (p < end) {
        uint32_t cp = 0;
        int err = 0;
        p = (const uint8_t *)utf8_decode((void *)p, &cp, &err);
        if (err) return -1;
        sum += cp;
    }
    return (int32_t)sum;
}
`,
      pairs: [
        {
          kind: 'ascii-vs-2byte-utf8',
          a: {entry: 'utf8_decode_sum', args: [A, 4], initialMemory: [{offset: A, hex: utf8Hex('cafe\0\0\0\0')}], format: 'compact-ir'},
          b: {entry: 'utf8_decode_sum', args: [A, 5], initialMemory: [{offset: A, hex: utf8Hex('café\0\0\0\0')}], format: 'compact-ir'},
        },
        {
          kind: 'flat-wat-valid-3byte-vs-overlong',
          a: {entry: 'utf8_decode_sum', args: [A, 3], initialMemory: [{offset: A, hex: u8Hex([0xE2, 0x82, 0xAC, 0, 0, 0, 0])}], format: 'flat-wat'},
          b: {entry: 'utf8_decode_sum', args: [A, 2], initialMemory: [{offset: A, hex: u8Hex([0xC0, 0xAF, 0, 0, 0, 0, 0])}], format: 'flat-wat'},
        },
      ],
    },

    // 23. h5p9sl/hmac_sha256 (Unlicense) — Real HMAC-SHA256
    {
      slug: 'hmac-sha256',
      family: 'wave14-osswasm-hmac-sha256',
      repo: 'h5p9sl/hmac_sha256',
      license: 'Unlicense',
      category: 'crypto',
      exports: ['hmac_sha256_head'],
      extraSources: ['hmac_sha256.c', 'sha256.c'],
      wrapper: `
#include <stdint.h>
#include "hmac_sha256.h"

__attribute__((export_name("hmac_sha256_head")))
uint32_t hmac_sha256_head(const uint8_t *key, uint32_t klen, const uint8_t *data, uint32_t dlen, uint8_t *out32) {
    hmac_sha256(key, klen, data, dlen, out32, 32);
    return ((uint32_t)out32[0] << 24) | ((uint32_t)out32[1] << 16) | ((uint32_t)out32[2] << 8) | (uint32_t)out32[3];
}
`,
      pairs: [
        {
          kind: 'key-change-avalanche',
          a: {
            entry: 'hmac_sha256_head', args: [A, 3, B, 5, C],
            initialMemory: [{offset: A, hex: utf8Hex('key')}, {offset: B, hex: utf8Hex('hello')}],
            format: 'compact-ir',
          },
          b: {
            entry: 'hmac_sha256_head', args: [A, 3, B, 5, C],
            initialMemory: [{offset: A, hex: utf8Hex('kez')}, {offset: B, hex: utf8Hex('hello')}],
            format: 'compact-ir',
          },
        },
        {
          kind: 'data-change-avalanche',
          a: {
            entry: 'hmac_sha256_head', args: [A, 4, B, 4, C],
            initialMemory: [{offset: A, hex: utf8Hex('hmac')}, {offset: B, hex: utf8Hex('msg1')}],
            format: 'compact-ir',
          },
          b: {
            entry: 'hmac_sha256_head', args: [A, 4, B, 4, C],
            initialMemory: [{offset: A, hex: utf8Hex('hmac')}, {offset: B, hex: utf8Hex('msg2')}],
            format: 'compact-ir',
          },
        },
      ],
    },
  ];
}

function cloneAndCompileOss(entry, shimDir) {
  const repoDir = join(CLONE_ROOT, entry.slug);
  rmSync(repoDir, {recursive: true, force: true});
  execFileSync('git', ['clone', '--depth', '1', '--quiet', `https://github.com/${entry.repo}.git`, repoDir], {
    stdio: ['ignore', 'pipe', 'pipe'],
    timeout: 45000,
  });
  const commit = execFileSync('git', ['-C', repoDir, 'rev-parse', 'HEAD'], {
    stdio: ['ignore', 'pipe', 'pipe'],
    timeout: 10000,
  }).toString('utf8').trim();

  const wrapperPath = join(repoDir, '__tinker_wrapper.c');
  writeFileSync(wrapperPath, entry.wrapper, 'utf8');
  const wasmPath = join(repoDir, '__tinker_mod.wasm');

  const ccArgs = [
    'cc',
    '-target', 'wasm32-freestanding',
    '-Os',
    '-nostdlib',
    '-fno-builtin',
    '-Wno-everything',
    `-I${shimDir}`,
    `-I${repoDir}`,
    '-Wl,--no-entry',
    '-Wl,--gc-sections',
    '-Wl,-z,stack-size=4096',
    '-Wl,--initial-memory=65536',
    ...(entry.extraFlags || []),
  ];
  for (const fn of entry.exports) {
    ccArgs.push(`-Wl,--export=${fn}`);
  }
  ccArgs.push('-o', wasmPath, wrapperPath);
  for (const src of entry.extraSources || []) {
    ccArgs.push(join(repoDir, src));
  }

  execFileSync(ZIG_BIN, ccArgs, {
    cwd: repoDir,
    stdio: ['ignore', 'pipe', 'pipe'],
    timeout: 45000,
  });

  const wat = execFileSync(WASM2WAT_BIN, [wasmPath], {
    stdio: ['ignore', 'pipe', 'pipe'],
    timeout: 20000,
    maxBuffer: 16 * 1024 * 1024,
  }).toString('utf8').trim();

  return {commit, wat};
}

async function main() {
  const outDir = process.argv[2] ? resolve(process.argv[2]) : DEFAULT_OUT_DIR;
  mkdirSync(outDir, {recursive: true});
  const outPath = join(outDir, 'oss-wasm.jsonl');
  const shimDir = join(CLONE_ROOT, '_shims');

  const catalog = buildOssCatalog();
  const rows = [];
  const formatCounts = {'compact-ir': 0, 'flat-wat': 0};
  const repoStats = [];
  const skippedRepos = [];
  let seq = 0;
  let pairSeq = 0;

  try {
    rmSync(CLONE_ROOT, {recursive: true, force: true});
    mkdirSync(CLONE_ROOT, {recursive: true});
    writeFreestandingShims(shimDir);

    for (let idx = 0; idx < catalog.length; idx++) {
      const entry = catalog[idx];
      let compiled;
      try {
        compiled = cloneAndCompileOss(entry, shimDir);
      } catch (err) {
        const msg = String(err?.stderr || err?.message || err).slice(0, 300);
        process.stderr.write(`[oss-wasm] SKIP ${entry.repo} (clone/compile failed): ${msg}\n`);
        skippedRepos.push({repo: entry.repo, stage: 'clone/compile', error: msg});
        continue;
      }

      let verified;
      try {
        const firstSpec = entry.pairs[0].a;
        verified = compileAndVerifyWasmFormats(compiled.wat, {
          entry: firstSpec.entry,
          args: firstSpec.args,
          initialMemory: firstSpec.initialMemory ?? [],
        });
      } catch (err) {
        const msg = String(err?.message || err).slice(0, 300);
        process.stderr.write(`[oss-wasm] SKIP ${entry.repo} (wasm verify failed): ${msg}\n`);
        skippedRepos.push({repo: entry.repo, stage: 'verify', error: msg});
        continue;
      }

      const compactChars = verified.compactIr.length;
      const flatChars = verified.flatWat.length;
      if (compactChars > 26000) {
        process.stderr.write(`[oss-wasm] SKIP ${entry.repo} (compact-ir too large: ${compactChars} chars)\n`);
        skippedRepos.push({repo: entry.repo, stage: 'size', compactChars, flatChars});
        continue;
      }

      const repoRows = [];
      let repoPairsOk = 0;
      for (const pair of entry.pairs) {
        pairSeq++;
        const pairId = `wave14-osswasm-pair:${entry.slug}:${pair.kind}:${String(pairSeq).padStart(3, '0')}`;
        const pairExported = [];
        const pairSigs = [];
        let pairFailed = false;

        for (const [role, rawSpec] of [['base', pair.a], ['counterfactual', pair.b]]) {
          let fmt = rawSpec.format ?? 'compact-ir';
          if (fmt === 'flat-wat' && flatChars > 24000) {
            fmt = 'compact-ir';
          }
          seq++;
          const id = `wasm-w14-${entry.slug}-${String(seq).padStart(3, '0')}`;
          const feats = Array.from(new Set([
            'wasm',
            'oss-c-wasm',
            'llvm-compiled-wasm',
            'wave14',
            fmt,
            entry.category,
            ...(rawSpec.initialMemory ? ['linear-memory'] : []),
          ])).sort();

          const taskInput = {
            id,
            family: entry.family,
            language: 'wasm',
            format: fmt,
            wasmBase64: verified.wasmBase64,
            entry: rawSpec.entry,
            args: rawSpec.args,
            ...(rawSpec.initialMemory ? {initialMemory: rawSpec.initialMemory} : {}),
            tier: 4,
            features: feats,
            metadata: {
              track: 'wave14-oss-c-wasm',
              language: 'wasm',
              oss_repo: entry.repo,
              oss_license: entry.license,
              oss_commit: compiled.commit,
              compiled_from: 'zig-cc-wasm32-Os',
              category: entry.category,
              format: fmt,
              pairId,
              pairRole: role,
              pairKind: pair.kind,
              tier: 4,
              features: feats,
              compactIrSavingsVsFolded: verified.tokenStats.compactIrSavingsVsFolded,
            },
          };

          try {
            const exported = await exportWasmExample(taskInput, {
              traceFormat: 'compact',
              reasoningChannel: 'thinking',
            });
            if (!exported.metadata?.v8Verified2x || !exported.metadata?.traceAudit?.replayVerified) {
              throw new Error(`Verification flags missing on ${id}`);
            }
            exported.split_component = `${entry.family}::${pairId}`;
            exported.taskHash = sha256(exported.task);

            const lastMsg = exported.messages[exported.messages.length - 1];
            const lastVisible = Array.isArray(lastMsg.content)
              ? lastMsg.content.find(p => p.type === 'text')?.text ?? ''
              : String(lastMsg.content ?? '');
            pairExported.push({exported, fmt});
            pairSigs.push({id, sig: lastVisible});
          } catch (err) {
            process.stderr.write(`[oss-wasm] SKIP pair ${pairId} (${id}): ${err?.message || err}\n`);
            pairFailed = true;
            break;
          }
        }

        if (pairFailed || pairExported.length !== 2) continue;
        if (pairSigs[0].sig === pairSigs[1].sig) {
          process.stderr.write(`[oss-wasm] SKIP non-divergent pair ${pairId}: ${pairSigs[0].id} == ${pairSigs[1].id}\n`);
          continue;
        }
        for (const item of pairExported) {
          repoRows.push(item.exported);
          formatCounts[item.fmt] = (formatCounts[item.fmt] || 0) + 1;
        }
        repoPairsOk++;
      }

      if (repoRows.length > 0) {
        rows.push(...repoRows);
        repoStats.push({
          repo: entry.repo,
          license: entry.license,
          commit: compiled.commit.slice(0, 12),
          family: entry.family,
          tasks: repoRows.length,
          pairs: repoPairsOk,
          compactChars,
          flatChars,
        });
        process.stderr.write(
          `[oss-wasm] OK ${entry.repo} (${compiled.commit.slice(0, 8)}): +${repoRows.length} tasks (compact=${compactChars}c, flat=${flatChars}c) -> total=${rows.length}\n`,
        );
      }

      rmSync(join(CLONE_ROOT, entry.slug), {recursive: true, force: true});
    }
  } finally {
    rmSync(CLONE_ROOT, {recursive: true, force: true});
  }

  writeFileSync(outPath, rows.map(r => JSON.stringify(r)).join('\n') + '\n', 'utf8');
  console.log(JSON.stringify({
    output: outPath,
    tasks: rows.length,
    reposSucceeded: repoStats.length,
    reposSkipped: skippedRepos.length,
    pairs: rows.length / 2,
    formats: formatCounts,
    repos: repoStats,
    skipped: skippedRepos,
  }, null, 2));
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
