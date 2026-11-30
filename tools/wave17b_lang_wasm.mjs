#!/usr/bin/env node
import { homedir } from 'node:os';
/**
 * Wave 17B + RealPolyglotBench v2 Part 2 — Real-OSS C -> LLVM `wasm32-freestanding` Builder
 *
 * Harvests 100% REAL open-source pure-C repositories from GitHub (100% DISJOINT from
 * Wave 12A / 13C / 14 / 17A!), compiles thin freestanding C export wrappers with
 * REAL imported host side-effect functions (`env.env_get`, `env.kv_get`, `env.kv_set`)
 * + real linear memory diffs via:
 *   ~/.local/bin/zig cc -target wasm32-freestanding -Os -nostdlib
 *     -Wl,--no-entry -Wl,--allow-undefined -Wl,--export=<fn> ...
 * -> /usr/bin/wasm2wat -> `src/training/tinker-wasm.js` (BOTH `compact-ir` AND `flat-wat`)
 * -> 100% 2x V8 WebAssembly.Instance verified + live trace replay audit!
 *
 * Train (20 tasks, 10 divergent pairs, 5 disjoint GitHub OSS C repos):
 *   1. tidwall/match.c       (wildcard pattern matching)
 *   2. rxi/vec               (generic dynamic vector)
 *   3. rxi/map               (generic string hashmap)
 *   4. clibs/wildcardcmp     (glob wildcard matcher)
 *   5. skeeto/pdjson         (streaming JSON parser)
 *
 * Benchmark Part 2 `wasm-oss-real` (10 tasks, 5 divergent pairs, 3 completely disjoint GitHub OSS C repos):
 *   6. jibsen/tinf           (CRC32 & Adler32 checksums from tiny inflate library)
 *   7. jwerle/b64.c          (Base64 encoder/decoder)
 *   8. h2non/semver.c        (SemVer 2.0 parser & comparator)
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
const TRAIN_SHARD = resolve(REPO, 'runs/wave17b-real-io-remaining8/shards/wasm.jsonl');
const BENCH_SHARD = resolve(REPO, 'runs/real-polyglot-bench-v2/part2_shards/wasm.jsonl');
const CLONE_ROOT = '/tmp/wave17b-oss/wasm';

const ZIG_BIN = existsSync(`${homedir()}/.local/bin/zig`) ? `${homedir()}/.local/bin/zig` : 'zig';
const WASM2WAT_BIN = existsSync('/usr/bin/wasm2wat') ? '/usr/bin/wasm2wat' : 'wasm2wat';

const sha256 = v => createHash('sha256').update(typeof v === 'string' ? v : JSON.stringify(v)).digest('hex');

const HOST_DECLS = `
__attribute__((import_module("env"), import_name("env_get")))
extern int env_get(const char *key, int klen, char *out, int out_cap);

__attribute__((import_module("env"), import_name("kv_get")))
extern int kv_get(const char *key, int klen, char *out, int out_cap);

__attribute__((import_module("env"), import_name("kv_set")))
extern int kv_set(const char *key, int klen, const char *val, int vlen);

static int u32_to_hex(unsigned int v, char *out) {
    static const char H[] = "0123456789abcdef";
    for (int i = 7; i >= 0; i--) {
        out[i] = H[v & 0xfu];
        v >>= 4;
    }
    out[8] = '\\0';
    return 8;
}

static int i32_to_dec(int v, char *out) {
    char tmp[16];
    int neg = 0;
    unsigned int u;
    if (v < 0) { neg = 1; u = (unsigned int)(-v); } else { u = (unsigned int)v; }
    int n = 0;
    if (u == 0) tmp[n++] = '0';
    while (u > 0) { tmp[n++] = (char)('0' + (u % 10u)); u /= 10u; }
    int k = 0;
    if (neg) out[k++] = '-';
    for (int i = n - 1; i >= 0; i--) out[k++] = tmp[i];
    out[k] = '\\0';
    return k;
}
`;

function writeFreestandingShims(shimDir) {
  mkdirSync(shimDir, {recursive: true});
  writeFileSync(join(shimDir, 'string.h'), `
#ifndef _TINKER_STRING_H
#define _TINKER_STRING_H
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
    if (d < s) { for (size_t i = 0; i < n; i++) d[i] = s[i]; }
    else if (d > s) { for (size_t i = n; i > 0; i--) d[i - 1] = s[i - 1]; }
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
    for (size_t i = 0; i < n; i++) if (x[i] != y[i]) return (int)x[i] - (int)y[i];
    return 0;
}
static inline size_t strlen(const char *s) { size_t n = 0; while (s[n]) n++; return n; }
static inline int strcmp(const char *a, const char *b) {
    while (*a && *a == *b) { a++; b++; }
    return (int)(unsigned char)*a - (int)(unsigned char)*b;
}
static inline int strncmp(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) if (a[i] != b[i] || !a[i]) return (int)(unsigned char)a[i] - (int)(unsigned char)b[i];
    return 0;
}
static inline char *strchr(const char *s, int c) {
    while (*s) { if (*s == (char)c) return (char *)s; s++; }
    return c == 0 ? (char *)s : NULL;
}
static inline char *strstr(const char *h, const char *n) {
    size_t nl = strlen(n);
    if (!nl) return (char *)h;
    for (; *h; h++) if (*h == *n && strncmp(h, n, nl) == 0) return (char *)h;
    return NULL;
}
static inline char *strcpy(char *d, const char *s) { char *r = d; while ((*d++ = *s++)) {} return r; }
static inline char *strncpy(char *d, const char *s, size_t n) {
    size_t i = 0; for (; i < n && s[i]; i++) d[i] = s[i];
    for (; i < n; i++) d[i] = '\\0'; return d;
}
static inline char *strcat(char *d, const char *s) { strcpy(d + strlen(d), s); return d; }
static inline char *strncat(char *d, const char *s, size_t n) {
    size_t dl = strlen(d), i = 0; for (; i < n && s[i]; i++) d[dl + i] = s[i];
    d[dl + i] = '\\0'; return d;
}
static inline size_t strcspn(const char *s, const char *rej) {
    size_t i = 0; while (s[i] && !strchr(rej, s[i])) i++; return i;
}
static inline char *strdup(const char *s);
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'ctype.h'), `
#ifndef _TINKER_CTYPE_H
#define _TINKER_CTYPE_H
static inline int isdigit(int c) { return c >= '0' && c <= '9'; }
static inline int isxdigit(int c) { return isdigit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
static inline int isalpha(int c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
static inline int isalnum(int c) { return isalpha(c) || isdigit(c); }
static inline int isspace(int c) { return c == ' ' || c == '\\t' || c == '\\n' || c == '\\r' || c == '\\f' || c == '\\v'; }
static inline int tolower(int c) { return (c >= 'A' && c <= 'Z') ? (c + 32) : c; }
static inline int toupper(int c) { return (c >= 'a' && c <= 'z') ? (c - 32) : c; }
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'stdlib.h'), `
#ifndef _TINKER_STDLIB_H
#define _TINKER_STDLIB_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>
static unsigned char __tinker_heap[16384];
static size_t __tinker_hp = 0;
static inline void *malloc(size_t n) {
    size_t a = (n + 7u) & ~7u;
    if (__tinker_hp + a + 8u > sizeof(__tinker_heap)) return NULL;
    size_t *hdr = (size_t *)(__tinker_heap + __tinker_hp);
    *hdr = n;
    void *p = (void *)(hdr + 1);
    __tinker_hp += a + 8u;
    return p;
}
static inline void *calloc(size_t nmemb, size_t sz) {
    size_t tot = nmemb * sz;
    void *p = malloc(tot);
    if (p) memset(p, 0, tot);
    return p;
}
static inline void *realloc(void *ptr, size_t n) {
    if (!ptr) return malloc(n);
    size_t old_n = *((size_t *)ptr - 1);
    void *np = malloc(n);
    if (np) memcpy(np, ptr, old_n < n ? old_n : n);
    return np;
}
static inline void free(void *p) { (void)p; }
static inline int atoi(const char *s) {
    int neg = 0, v = 0;
    while (*s == ' ' || *s == '\\t') s++;
    if (*s == '-') { neg = 1; s++; } else if (*s == '+') s++;
    while (*s >= '0' && *s <= '9') { v = v * 10 + (*s - '0'); s++; }
    return neg ? -v : v;
}
static inline long strtol(const char *s, char **endp, int base) {
    if (base == 0) base = 10;
    long v = 0; int neg = 0;
    while (*s == ' ' || *s == '\\t') s++;
    if (*s == '-') { neg = 1; s++; } else if (*s == '+') s++;
    while (*s >= '0' && *s <= '9') { v = v * base + (*s - '0'); s++; }
    if (endp) *endp = (char *)s;
    return neg ? -v : v;
}
static inline double strtod(const char *s, char **endp) {
    double v = 0.0; int neg = 0;
    if (*s == '-') { neg = 1; s++; }
    while (*s >= '0' && *s <= '9') { v = v * 10.0 + (*s - '0'); s++; }
    if (*s == '.') {
        s++; double f = 0.1;
        while (*s >= '0' && *s <= '9') { v += (*s - '0') * f; f *= 0.1; s++; }
    }
    if (endp) *endp = (char *)s;
    return neg ? -v : v;
}
static inline char *strdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'stdio.h'), `
#ifndef _TINKER_STDIO_H
#define _TINKER_STDIO_H
#include <stddef.h>
typedef struct { int _dummy; } FILE;
#define EOF (-1)
static inline int fgetc(FILE *f) { (void)f; return EOF; }
static inline int ungetc(int c, FILE *f) { (void)f; return c; }
static inline int ferror(FILE *f) { (void)f; return 0; }
static inline int sprintf(char *buf, const char *fmt, ...) { (void)fmt; buf[0] = '\\0'; return 0; }
static inline int snprintf(char *buf, size_t n, const char *fmt, ...) { (void)fmt; if (n) buf[0] = '\\0'; return 0; }
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'assert.h'), '#ifndef _TINKER_ASSERT_H\n#define _TINKER_ASSERT_H\n#define assert(x) ((void)0)\n#endif\n', 'utf8');
  writeFileSync(join(shimDir, 'errno.h'), '#ifndef _TINKER_ERRNO_H\n#define _TINKER_ERRNO_H\nstatic int errno = 0;\n#define EINVAL 22\n#define ERANGE 34\n#endif\n', 'utf8');
}

function detectLicense(repoDir) {
  for (const name of ['LICENSE', 'LICENSE.txt', 'LICENSE.md', 'COPYING', 'UNLICENSE']) {
    const p = join(repoDir, name);
    if (!existsSync(p)) continue;
    const head = readFileSync(p, 'utf8').slice(0, 2000).toLowerCase();
    if (head.includes('mit license') || head.includes('permission is hereby granted, free of charge')) return 'MIT';
    if (head.includes('apache license') && head.includes('2.0')) return 'Apache-2.0';
    if (head.includes('zlib') || head.includes('altered source versions must be plainly marked')) return 'Zlib';
    if (head.includes('unlicense') || head.includes('public domain')) return 'Unlicense';
    if (head.includes('redistribution and use')) return 'BSD';
    return name;
  }
  return 'OSS';
}

function cloneAndCompileOss(entry, shimDir) {
  const dest = join(CLONE_ROOT, entry.slug);
  rmSync(dest, {recursive: true, force: true});
  mkdirSync(CLONE_ROOT, {recursive: true});
  try {
    execFileSync('git', ['clone', '--depth', '1', '--quiet', `https://github.com/${entry.repo}.git`, dest], {
      timeout: 45000,
      stdio: 'pipe',
    });
    const commit = execFileSync('git', ['-C', dest, 'rev-parse', 'HEAD'], {encoding: 'utf8'}).trim();
    const license = detectLicense(dest);
    const wrapPath = join(dest, '__tinker_wrap.c');
    writeFileSync(wrapPath, HOST_DECLS + '\n' + entry.wrapperC, 'utf8');
    const wasmPath = join(dest, 'out.wasm');
    const watPath = join(dest, 'out.wat');
    const srcArgs = entry.cFiles.map(f => join(dest, f));
    const incArgs = ['-I', shimDir, '-I', dest, ...(entry.includeDirs || []).flatMap(d => ['-I', join(dest, d)])];
    const exportArgs = entry.exports.map(e => `-Wl,--export=${e}`);
    execFileSync(ZIG_BIN, [
      'cc',
      '-target', 'wasm32-freestanding',
      '-Os',
      '-nostdlib',
      '-fno-builtin',
      '-Wl,--no-entry',
      '-Wl,-z,stack-size=4096',
      '-Wl,--initial-memory=65536',
      '-Wl,--max-memory=65536',
      ...exportArgs,
      ...incArgs,
      ...srcArgs,
      wrapPath,
      '-o', wasmPath,
    ], {timeout: 45000, stdio: 'pipe'});
    execFileSync(WASM2WAT_BIN, [wasmPath, '-o', watPath], {timeout: 15000, stdio: 'pipe'});
    const wat = readFileSync(watPath, 'utf8');
    return {wat, commit, license, ossFiles: entry.cFiles};
  } finally {
    rmSync(dest, {recursive: true, force: true});
  }
}

const TRAIN_CATALOG = [
  {
    slug: 'tidwall_match',
    repo: 'tidwall/match.c',
    family: 'w17b-wasm-tidwall-match',
    category: 'wildcard-matcher',
    cFiles: ['match.c'],
    exports: ['run_match'],
    wrapperC: `
#include "match.h"
int run_match(int mode) {
    char pat[64];
    char txt[64];
    int plen = env_get("PATTERN", 7, pat, 63);
    int tlen = kv_get("subject", 7, txt, 63);
    if (plen < 0) plen = 0;
    if (tlen < 0) tlen = 0;
    pat[plen] = '\\0';
    txt[tlen] = '\\0';
    int matched = match(pat, plen, txt, tlen) ? 1 : 0;
    char res[16];
    int rlen = i32_to_dec(matched * 10 + (mode & 7), res);
    kv_set("verdict", 7, res, rlen);
    return matched ? (100 + plen + tlen) : -(plen + tlen);
}
`,
    pairs: [
      {
        kind: 'env-pattern-flip',
        a: {entry: 'run_match', args: [1], format: 'compact-ir', initialWorld: {env: {PATTERN: 'prod-*-v?'}, kv: {subject: 'prod-eu-v2'}}},
        b: {entry: 'run_match', args: [1], format: 'compact-ir', initialWorld: {env: {PATTERN: 'stage-*-v?'}, kv: {subject: 'prod-eu-v2'}}},
      },
      {
        kind: 'format-and-subject-flip',
        a: {entry: 'run_match', args: [2], format: 'flat-wat', initialWorld: {env: {PATTERN: 'api/*.json'}, kv: {subject: 'api/orders.json'}}},
        b: {entry: 'run_match', args: [2], format: 'compact-ir', initialWorld: {env: {PATTERN: 'api/*.json'}, kv: {subject: 'api/orders.yaml'}}},
      },
    ],
  },
  {
    slug: 'clibs_wildcardcmp',
    repo: 'clibs/wildcardcmp',
    family: 'w17b-wasm-wildcardcmp',
    category: 'glob-matcher',
    cFiles: ['wildcardcmp.c'],
    exports: ['check_glob'],
    wrapperC: `
#include "wildcardcmp.h"
int check_glob(int bias) {
    char pat[64];
    char val[64];
    int pl = env_get("GLOB", 4, pat, 63);
    int vl = kv_get("path", 4, val, 63);
    pat[pl > 0 ? pl : 0] = '\\0';
    val[vl > 0 ? vl : 0] = '\\0';
    int ok = wildcardcmp(pat, val);
    char out[16];
    int ol = i32_to_dec(ok ? (bias + vl) : 0, out);
    kv_set("score", 5, out, ol);
    return ok ? (bias + vl) : -bias;
}
`,
    pairs: [
      {
        kind: 'kv-path-flip',
        a: {entry: 'check_glob', args: [10], format: 'compact-ir', initialWorld: {env: {GLOB: 'svc-*.log'}, kv: {path: 'svc-auth.log'}}},
        b: {entry: 'check_glob', args: [10], format: 'compact-ir', initialWorld: {env: {GLOB: 'svc-*.log'}, kv: {path: 'svc-auth.tmp'}}},
      },
      {
        kind: 'flat-wat-bias-flip',
        a: {entry: 'check_glob', args: [5], format: 'flat-wat', initialWorld: {env: {GLOB: '*/v1/*'}, kv: {path: 'edge/v1/jobs'}}},
        b: {entry: 'check_glob', args: [25], format: 'compact-ir', initialWorld: {env: {GLOB: '*/v1/*'}, kv: {path: 'edge/v1/jobs'}}},
      },
    ],
  },
  {
    slug: 'rxi_vec',
    repo: 'rxi/vec',
    family: 'w17b-wasm-rxi-vec',
    category: 'dynamic-vector',
    cFiles: ['src/vec.c'],
    includeDirs: ['src'],
    exports: ['vec_pipeline'],
    wrapperC: `
#include "vec.h"
int vec_pipeline(int mult) {
    char mode[16];
    char raw[64];
    int ml = env_get("OP", 2, mode, 15);
    int rl = kv_get("bytes", 5, raw, 63);
    mode[ml > 0 ? ml : 0] = '\\0';
    vec_int_t v;
    vec_init(&v);
    for (int i = 0; i < rl; i++) {
        int x = ((unsigned char)raw[i]) - '0';
        vec_push(&v, x * mult);
    }
    if (ml > 0 && mode[0] == 'R') {
        vec_reverse(&v);
    }
    int acc = 0;
    for (int i = 0; i < v.length; i++) {
        acc += v.data[i] * (i + 1);
    }
    char out[16];
    int ol = i32_to_dec(acc, out);
    kv_set("weighted", 8, out, ol);
    vec_deinit(&v);
    return acc;
}
`,
    pairs: [
      {
        kind: 'env-reverse-flip',
        a: {entry: 'vec_pipeline', args: [2], format: 'compact-ir', initialWorld: {env: {OP: 'FWD'}, kv: {bytes: '1234'}}},
        b: {entry: 'vec_pipeline', args: [2], format: 'compact-ir', initialWorld: {env: {OP: 'REV'}, kv: {bytes: '1234'}}},
      },
      {
        kind: 'flat-wat-mult-flip',
        a: {entry: 'vec_pipeline', args: [3], format: 'flat-wat', initialWorld: {env: {OP: 'FWD'}, kv: {bytes: '251'}}},
        b: {entry: 'vec_pipeline', args: [5], format: 'compact-ir', initialWorld: {env: {OP: 'FWD'}, kv: {bytes: '251'}}},
      },
    ],
  },
  {
    slug: 'rxi_map',
    repo: 'rxi/map',
    family: 'w17b-wasm-rxi-map',
    category: 'string-hashmap',
    cFiles: ['src/map.c'],
    includeDirs: ['src'],
    exports: ['map_lookup'],
    wrapperC: `
#include <stdlib.h>
#include "map.h"
int map_lookup(int bonus) {
    char qk[32];
    char extra[32];
    int ql = env_get("KEY", 3, qk, 31);
    int el = kv_get("base", 4, extra, 31);
    qk[ql > 0 ? ql : 0] = '\\0';
    extra[el > 0 ? el : 0] = '\\0';
    int base_v = atoi(extra);
    map_int_t m;
    map_init(&m);
    map_set(&m, "alpha", base_v + 10);
    map_set(&m, "beta", base_v + 25);
    map_set(&m, "gamma", base_v + 50);
    int *p = map_get(&m, qk);
    int val = p ? (*p + bonus) : -1;
    char out[16];
    int ol = i32_to_dec(val, out);
    kv_set("found", 5, out, ol);
    map_deinit(&m);
    return val;
}
`,
    pairs: [
      {
        kind: 'env-key-flip',
        a: {entry: 'map_lookup', args: [7], format: 'compact-ir', initialWorld: {env: {KEY: 'alpha'}, kv: {base: '100'}}},
        b: {entry: 'map_lookup', args: [7], format: 'compact-ir', initialWorld: {env: {KEY: 'gamma'}, kv: {base: '100'}}},
      },
      {
        kind: 'flat-wat-miss-flip',
        a: {entry: 'map_lookup', args: [3], format: 'flat-wat', initialWorld: {env: {KEY: 'beta'}, kv: {base: '40'}}},
        b: {entry: 'map_lookup', args: [3], format: 'compact-ir', initialWorld: {env: {KEY: 'delta'}, kv: {base: '40'}}},
      },
    ],
  },
  {
    slug: 'skeeto_pdjson',
    repo: 'skeeto/pdjson',
    family: 'w17b-wasm-skeeto-pdjson',
    category: 'streaming-json-parser',
    cFiles: ['pdjson.c'],
    exports: ['count_json_tokens'],
    wrapperC: `
#include <string.h>
#include "pdjson.h"
int count_json_tokens(int weight) {
    char target[32];
    char doc[128];
    int tl = env_get("FIELD", 5, target, 31);
    int dl = kv_get("doc", 3, doc, 127);
    target[tl > 0 ? tl : 0] = '\\0';
    doc[dl > 0 ? dl : 0] = '\\0';
    json_stream s;
    json_open_buffer(&s, doc, (size_t)dl);
    int toks = 0;
    int matched_num = 0;
    int next_is_val = 0;
    enum json_type t;
    while ((t = json_next(&s)) != JSON_DONE && t != JSON_ERROR) {
        toks++;
        if (next_is_val && t == JSON_NUMBER) {
            matched_num = (int)json_get_number(&s);
            next_is_val = 0;
        } else if (t == JSON_STRING) {
            const char *str = json_get_string(&s, NULL);
            if (str && strcmp(str, target) == 0) next_is_val = 1;
        }
    }
    json_close(&s);
    int score = matched_num * weight + toks;
    char out[16];
    int ol = i32_to_dec(score, out);
    kv_set("json_score", 10, out, ol);
    return score;
}
`,
    pairs: [
      {
        kind: 'env-field-flip',
        a: {entry: 'count_json_tokens', args: [10], format: 'compact-ir', initialWorld: {env: {FIELD: 'a'}, kv: {doc: '{"a":4,"b":9}'}}},
        b: {entry: 'count_json_tokens', args: [10], format: 'compact-ir', initialWorld: {env: {FIELD: 'b'}, kv: {doc: '{"a":4,"b":9}'}}},
      },
      {
        kind: 'kv-doc-flip',
        a: {entry: 'count_json_tokens', args: [5], format: 'compact-ir', initialWorld: {env: {FIELD: 'n'}, kv: {doc: '{"n":7,"ok":true}'}}},
        b: {entry: 'count_json_tokens', args: [5], format: 'compact-ir', initialWorld: {env: {FIELD: 'n'}, kv: {doc: '{"n":12,"ok":false,"x":1}'}}},
      },
    ],
  },
];

const BENCH_CATALOG = [
  {
    slug: 'jibsen_tinf',
    repo: 'jibsen/tinf',
    family: 'rpbv2-wasm-jibsen-tinf',
    category: 'checksum-codec',
    cFiles: ['src/crc32.c', 'src/adler32.c'],
    includeDirs: ['src'],
    exports: ['hash_payload'],
    wrapperC: `
#include "tinf.h"
int hash_payload(int use_adler) {
    char algo[16];
    char buf[64];
    int al = env_get("ALGO", 4, algo, 15);
    int bl = kv_get("payload", 7, buf, 63);
    algo[al > 0 ? al : 0] = '\\0';
    unsigned int h = (use_adler || (al > 0 && algo[0] == 'A'))
        ? tinf_adler32(buf, (unsigned int)bl)
        : tinf_crc32(buf, (unsigned int)bl);
    char hex[16];
    u32_to_hex(h, hex);
    kv_set("digest", 6, hex, 8);
    return (int)(h & 0x7fffffffu);
}
`,
    pairs: [
      {
        kind: 'algo-flip',
        a: {entry: 'hash_payload', args: [0], format: 'compact-ir', initialWorld: {env: {ALGO: 'CRC'}, kv: {payload: 'hello-wasm'}}},
        b: {entry: 'hash_payload', args: [0], format: 'compact-ir', initialWorld: {env: {ALGO: 'ADLER'}, kv: {payload: 'hello-wasm'}}},
      },
      {
        kind: 'flat-wat-payload-flip',
        a: {entry: 'hash_payload', args: [0], format: 'flat-wat', initialWorld: {env: {ALGO: 'CRC'}, kv: {payload: 'frame-01'}}},
        b: {entry: 'hash_payload', args: [0], format: 'compact-ir', initialWorld: {env: {ALGO: 'CRC'}, kv: {payload: 'frame-02'}}},
      },
    ],
  },
  {
    slug: 'jwerle_b64',
    repo: 'jwerle/b64.c',
    family: 'rpbv2-wasm-jwerle-b64',
    category: 'base64-codec',
    cFiles: ['buffer.c', 'encode.c', 'decode.c'],
    exports: ['b64_transform'],
    wrapperC: `
#include <stddef.h>
#include <string.h>
#include "b64.h"
int b64_transform(int mode) {
    char op[16];
    char src[64];
    int ol = env_get("MODE", 4, op, 15);
    int sl = kv_get("input", 5, src, 63);
    op[ol > 0 ? ol : 0] = '\\0';
    src[sl > 0 ? sl : 0] = '\\0';
    if (mode == 0 && (ol == 0 || op[0] == 'E')) {
        char *enc = b64_encode((const unsigned char *)src, (size_t)sl);
        int elen = enc ? (int)strlen(enc) : 0;
        if (enc) kv_set("output", 6, enc, elen);
        return elen;
    } else {
        size_t dlen = 0;
        unsigned char *dec = b64_decode_ex(src, (size_t)sl, &dlen);
        if (dec) kv_set("output", 6, (const char *)dec, (int)dlen);
        return (int)dlen;
    }
}
`,
    pairs: [
      {
        kind: 'encode-payload-flip',
        a: {entry: 'b64_transform', args: [0], format: 'compact-ir', initialWorld: {env: {MODE: 'ENC'}, kv: {input: 'wasm-oss'}}},
        b: {entry: 'b64_transform', args: [0], format: 'compact-ir', initialWorld: {env: {MODE: 'ENC'}, kv: {input: 'real-io!'}}},
      },
      {
        kind: 'flat-wat-decode-flip',
        a: {entry: 'b64_transform', args: [1], format: 'flat-wat', initialWorld: {env: {MODE: 'DEC'}, kv: {input: 'b2stMQ=='}}},
        b: {entry: 'b64_transform', args: [1], format: 'compact-ir', initialWorld: {env: {MODE: 'DEC'}, kv: {input: 'b2stMjIy'}}},
      },
    ],
  },
  {
    slug: 'h2non_semver',
    repo: 'h2non/semver.c',
    family: 'rpbv2-wasm-h2non-semver',
    category: 'semver-parser',
    cFiles: ['semver.c'],
    exports: ['compare_versions'],
    wrapperC: `
#include "semver.h"
int compare_versions(int check_satisfies) {
    char va[32];
    char vb[32];
    int la = env_get("CUR_VER", 7, va, 31);
    int lb = kv_get("REQ_VER", 7, vb, 31);
    va[la > 0 ? la : 0] = '\\0';
    vb[lb > 0 ? lb : 0] = '\\0';
    semver_t sa = {0}, sb = {0};
    if (semver_parse(va, &sa) != 0 || semver_parse(vb, &sb) != 0) return -99;
    int r = check_satisfies ? semver_satisfies(sa, sb, "^") : semver_compare(sa, sb);
    char out[16];
    int ol = i32_to_dec(r, out);
    kv_set("cmp", 3, out, ol);
    return r;
}
`,
    pairs: [
      {
        kind: 'semver-compare-flip',
        a: {entry: 'compare_versions', args: [0], format: 'compact-ir', initialWorld: {env: {CUR_VER: '1.4.2'}, kv: {REQ_VER: '1.9.0'}}},
        b: {entry: 'compare_versions', args: [0], format: 'compact-ir', initialWorld: {env: {CUR_VER: '2.1.0'}, kv: {REQ_VER: '1.9.0'}}},
      },
    ],
  },
];

async function runCatalog(catalog, {wave, track, prefix, outShard}) {
  const shimDir = join(CLONE_ROOT, '_shims');
  writeFreestandingShims(shimDir);
  const rows = [];
  const errors = [];
  let seq = 0;

  for (const entry of catalog) {
    let compiled;
    try {
      compiled = cloneAndCompileOss(entry, shimDir);
    } catch (err) {
      const msg = String(err?.stderr || err?.message || err).slice(0, 300);
      process.stderr.write(`[wasm/${track}] COMPILE FAIL ${entry.repo}: ${msg}\n`);
      errors.push({repo: entry.repo, stage: 'compile', error: msg});
      continue;
    }

    let verified;
    try {
      const first = entry.pairs[0].a;
      verified = compileAndVerifyWasmFormats(compiled.wat, {
        entry: first.entry,
        args: first.args,
        initialWorld: first.initialWorld,
      });
    } catch (err) {
      const msg = String(err?.message || err).slice(0, 300);
      process.stderr.write(`[wasm/${track}] VERIFY FAIL ${entry.repo}: ${msg}\n`);
      errors.push({repo: entry.repo, stage: 'verify', error: msg});
      continue;
    }

    const flatChars = verified.flatWat.length;
    for (let pi = 0; pi < entry.pairs.length; pi++) {
      const pair = entry.pairs[pi];
      const pairId = `${prefix}-${entry.slug}-${String(pi + 1).padStart(2, '0')}`;
      const pairOut = [];
      const sigs = [];
      let failed = false;

      for (const [role, spec] of [['base', pair.a], ['counterfactual', pair.b]]) {
        let fmt = spec.format || 'compact-ir';
        if (fmt === 'flat-wat' && flatChars > 24000) fmt = 'compact-ir';
        seq++;
        const id = `${prefix}-${entry.slug}-${String(seq).padStart(3, '0')}`;
        const feats = Array.from(new Set([
          'wasm', 'oss-c-wasm', 'host-imports', 'linear-memory', fmt, entry.category,
        ])).sort();
        const taskInput = {
          id,
          family: entry.family,
          language: 'wasm',
          format: fmt,
          wasmBase64: verified.wasmBase64,
          entry: spec.entry,
          args: spec.args,
          initialWorld: spec.initialWorld,
          tier: 4,
          features: feats,
          metadata: {
            wave,
            track,
            language: 'wasm',
            oss_repo: entry.repo,
            oss_url: `https://github.com/${entry.repo}`,
            oss_ref: 'HEAD',
            oss_commit: compiled.commit,
            oss_license: compiled.license,
            oss_files: compiled.ossFiles,
            compiled_from: 'zig-cc-wasm32-Os',
            category: entry.category,
            format: fmt,
            pairId,
            pairRole: role,
            pairKind: pair.kind,
            features: feats,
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
          exported.pairId = pairId;
          exported.track = track;
          exported.wave = wave;
          exported.split_component = `${entry.family}::${pairId}`;
          exported.taskHash = sha256(exported.task);
          const lastMsg = exported.messages[exported.messages.length - 1];
          const lastText = Array.isArray(lastMsg.content)
            ? lastMsg.content.find(p => p.type === 'text')?.text ?? ''
            : String(lastMsg.content ?? '');
          sigs.push(sha256({lastText, calls: exported.task?.fixture?.calls, world: exported.task?.expectedFinalWorld}));
          pairOut.push(exported);
        } catch (err) {
          const msg = String(err?.message || err).slice(0, 300);
          process.stderr.write(`[wasm/${track}] EXPORT FAIL ${pairId} (${id}): ${msg}\n`);
          errors.push({repo: entry.repo, pairId, error: msg});
          failed = true;
          break;
        }
      }
      if (!failed && pairOut.length === 2) {
        if (sigs[0] === sigs[1]) {
          process.stderr.write(`[wasm/${track}] SKIP non-divergent ${pairId}\n`);
          errors.push({repo: entry.repo, pairId, error: 'non-divergent'});
        } else {
          rows.push(...pairOut);
          process.stderr.write(`[wasm/${track}] OK ${pairId} (${entry.repo})\n`);
        }
      }
    }
  }

  mkdirSync(dirname(outShard), {recursive: true});
  writeFileSync(outShard, rows.map(r => JSON.stringify(r)).join('\n') + (rows.length ? '\n' : ''), 'utf8');
  process.stderr.write(`[wasm/${track}] wrote ${rows.length} rows, ${errors.length} errors -> ${outShard}\n`);
  return {rows, errors};
}

async function main() {
  try {
    rmSync(CLONE_ROOT, {recursive: true, force: true});
    mkdirSync(CLONE_ROOT, {recursive: true});
    await runCatalog(TRAIN_CATALOG, {
      wave: 'wave17b-real-io-remaining8',
      track: 'wave17b-wasm-oss-real',
      prefix: 'w17b-wasm',
      outShard: TRAIN_SHARD,
    });
    await runCatalog(BENCH_CATALOG, {
      wave: 'real-polyglot-bench-v2-part2',
      track: 'wasm-oss-real',
      prefix: 'rpbv2-wasm',
      outShard: BENCH_SHARD,
    });
  } finally {
    rmSync(CLONE_ROOT, {recursive: true, force: true});
  }
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
