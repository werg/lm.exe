#!/usr/bin/env node
import { homedir } from 'node:os';
/**
 * Wave 19 — Real-OSS C -> LLVM `wasm32-freestanding` Bottleneck Scaling Builder
 *
 * Harvests 8 brand-new, 100% DISJOINT real GitHub OSS C repos -> 32 verified WASM tasks
 * (16 divergent causal pairs: 24 `compact-ir` [75%] + 8 `flat-wat` [25%]),
 * with REAL imported host side-effect calls (`env.env_get`, `env.kv_get`, `env.kv_set`)
 * + real linear memory diffs + 2x V8 WebAssembly.Instance verification + live trace replay!
 *
 * 8 Disjoint GitHub OSS Repos:
 *   1. zserge/jsmn              (minimalist JSON tokenizer)
 *   2. b-con/crypto-algorithms  (freestanding Base64 codec)
 *   3. jwerle/murmurhash.c      (MurmurHash3 32-bit hash)
 *   4. kokke/tiny-bignum-c      (arbitrary-precision big-integer arithmetic)
 *   5. clibs/list               (doubly-linked list library)
 *   6. skeeto/optparse          (portable POSIX CLI option parser)
 *   7. clibs/ms                 (human-readable duration parser)
 *   8. kokke/tiny-AES-c         (portable freestanding AES-128 CTR cipher)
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
const OUT_SHARD = resolve(REPO, 'runs/wave19-bottleneck-oss/shards/wasm.jsonl');
const CLONE_ROOT = '/tmp/wave19-oss/wasm';

const ZIG_BIN = existsSync(`${homedir()}/.local/bin/zig`) ? `${homedir()}/.local/bin/zig` : 'zig';
const WASM2WAT_BIN = existsSync('/usr/bin/wasm2wat') ? '/usr/bin/wasm2wat' : 'wasm2wat';

const sha256 = v => createHash('sha256').update(typeof v === 'string' ? v : JSON.stringify(v)).digest('hex');

const HOST_DECLS = `
#include <stddef.h>
#include <stdint.h>
#include <string.h>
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

static int parse_dec(const char *s, int n) {
    int neg = 0, i = 0, v = 0;
    if (n > 0 && s[0] == '-') { neg = 1; i = 1; }
    for (; i < n; i++) {
        if (s[i] < '0' || s[i] > '9') break;
        v = v * 10 + (s[i] - '0');
    }
    return neg ? -v : v;
}
`;

function writeFreestandingShims(shimDir) {
  mkdirSync(shimDir, {recursive: true});
  writeFileSync(join(shimDir, 'string.h'), `
#ifndef _W19_STRING_H
#define _W19_STRING_H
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
static inline char *strcpy(char *d, const char *s) { char *r = d; while ((*d++ = *s++)) {} return r; }
static inline char *strncpy(char *d, const char *s, size_t n) {
    size_t i = 0; for (; i < n && s[i]; i++) d[i] = s[i];
    for (; i < n; i++) d[i] = '\\0'; return d;
}
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'ctype.h'), `
#ifndef _W19_CTYPE_H
#define _W19_CTYPE_H
static inline int isdigit(int c) { return c >= '0' && c <= '9'; }
static inline int isxdigit(int c) { return isdigit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
static inline int isalpha(int c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
static inline int isalnum(int c) { return isalpha(c) || isdigit(c); }
static inline int isspace(int c) { return c == ' ' || c == '\\t' || c == '\\n' || c == '\\r'; }
static inline int tolower(int c) { return (c >= 'A' && c <= 'Z') ? (c + 32) : c; }
static inline int toupper(int c) { return (c >= 'a' && c <= 'z') ? (c - 32) : c; }
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'stdlib.h'), `
#ifndef _W19_STDLIB_H
#define _W19_STDLIB_H
#include <stddef.h>
#include <stdint.h>
static unsigned char _w19_heap[16384];
static size_t _w19_off = 0;
static inline void *malloc(size_t n) {
    n = (n + 7u) & ~7u;
    if (_w19_off + n > sizeof(_w19_heap)) return NULL;
    void *p = &_w19_heap[_w19_off];
    _w19_off += n;
    return p;
}
static inline void *calloc(size_t nm, size_t sz) {
    size_t tot = nm * sz;
    unsigned char *p = (unsigned char *)malloc(tot);
    if (!p) return NULL;
    for (size_t i = 0; i < tot; i++) p[i] = 0;
    return p;
}
static inline void free(void *p) { (void)p; }
static inline long long strtoll(const char *s, char **endp, int base) {
    (void)base;
    long long v = 0;
    int neg = 0;
    while (*s == ' ') s++;
    if (*s == '-') { neg = 1; s++; }
    while (*s >= '0' && *s <= '9') { v = v * 10 + (*s - '0'); s++; }
    if (endp) *endp = (char *)s;
    return neg ? -v : v;
}
static inline int atoi(const char *s) { return (int)strtoll(s, NULL, 10); }
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'stdio.h'), `
#ifndef _W19_STDIO_H
#define _W19_STDIO_H
#include <stddef.h>
static inline int snprintf(char *buf, size_t n, const char *fmt, ...) { (void)fmt; if (n) buf[0] = '\\0'; return 0; }
static inline int sprintf(char *buf, const char *fmt, ...) { (void)fmt; buf[0] = '\\0'; return 0; }
static inline int sscanf(const char *s, const char *fmt, unsigned int *out) {
    (void)fmt;
    unsigned int v = 0;
    while (*s) {
        char c = *s++;
        if (c >= '0' && c <= '9') v = (v << 4) | (unsigned int)(c - '0');
        else if (c >= 'a' && c <= 'f') v = (v << 4) | (unsigned int)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v = (v << 4) | (unsigned int)(c - 'A' + 10);
        else break;
    }
    *out = v;
    return 1;
}
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'assert.h'), '#ifndef _W19_ASSERT_H\n#define _W19_ASSERT_H\n#define assert(x) ((void)0)\n#endif\n', 'utf8');
  writeFileSync(join(shimDir, 'errno.h'), '#ifndef _W19_ERRNO_H\n#define _W19_ERRNO_H\nstatic int errno = 0;\n#define EINVAL 22\n#define ERANGE 34\n#endif\n', 'utf8');
}

function detectLicense(repoDir) {
  for (const name of ['LICENSE', 'LICENSE.txt', 'LICENSE.md', 'COPYING', 'UNLICENSE']) {
    const p = join(repoDir, name);
    if (!existsSync(p)) continue;
    const head = readFileSync(p, 'utf8').slice(0, 2000).toLowerCase();
    if (head.includes('mit license') || head.includes('permission is hereby granted, free of charge')) return 'MIT';
    if (head.includes('apache license') && head.includes('2.0')) return 'Apache-2.0';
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
    const wrapPath = join(dest, '__w19_wrap.c');
    writeFileSync(wrapPath, HOST_DECLS + '\n' + entry.wrapperC, 'utf8');
    const wasmPath = join(dest, 'out.wasm');
    const watPath = join(dest, 'out.wat');
    const srcArgs = entry.cFiles.map(f => join(dest, f));
    const incArgs = ['-I', shimDir, '-I', dest, ...(entry.includeDirs || []).flatMap(d => ['-I', join(dest, d)])];
    const exportArgs = entry.exports.map(e => `-Wl,--export=${e}`);
    const extraFlags = entry.cFlags || [];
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
      ...extraFlags,
      ...exportArgs,
      ...incArgs,
      ...srcArgs,
      wrapPath,
      '-o', wasmPath,
    ], {timeout: 45000, stdio: 'pipe'});
    execFileSync(WASM2WAT_BIN, [wasmPath, '-o', watPath], {timeout: 15000, stdio: 'pipe'});
    const wat = readFileSync(watPath, 'utf8');
    return {wat, commit, license, ossFiles: entry.ossFiles || entry.cFiles};
  } finally {
    rmSync(dest, {recursive: true, force: true});
  }
}

// 8 brand-new disjoint OSS C repos -> 16 divergent pairs = 32 tasks (24 compact-ir [75%] + 8 flat-wat [25%])
const CATALOG = [
  // 1. zserge/jsmn — JSON token counter & key extractor
  {
    slug: 'zserge_jsmn',
    repo: 'zserge/jsmn',
    family: 'w19-wasm-jsmn',
    category: 'json-tokenizer',
    cFiles: [],
    ossFiles: ['jsmn.h'],
    exports: ['parse_json_kv'],
    wrapperC: `
#include "jsmn.h"
int parse_json_kv(int bonus) {
    char key[32];
    char doc[128];
    int kl = env_get("KEY", 3, key, 31);
    int dl = kv_get("doc", 3, doc, 127);
    if (kl < 0) kl = 0;
    if (dl < 0) dl = 0;
    key[kl] = '\\0';
    doc[dl] = '\\0';

    jsmn_parser p;
    jsmntok_t toks[24];
    jsmn_init(&p);
    int r = jsmn_parse(&p, doc, (size_t)dl, toks, 24);
    int found_val = -1;
    for (int i = 1; i + 1 < r; i += 2) {
        int tlen = toks[i].end - toks[i].start;
        if (tlen == kl && memcmp(doc + toks[i].start, key, (size_t)kl) == 0) {
            int vlen = toks[i + 1].end - toks[i + 1].start;
            found_val = parse_dec(doc + toks[i + 1].start, vlen);
            break;
        }
    }
    int res = found_val >= 0 ? (found_val + bonus) : -r;
    char out[16];
    int ol = i32_to_dec(res, out);
    kv_set("parsed", 6, out, ol);
    return res;
}
`,
    pairs: [
      {
        kind: 'env-key-flip',
        a: {entry: 'parse_json_kv', args: [10], format: 'compact-ir', initialWorld: {env: {KEY: 'qty'}, kv: {doc: '{"qty":14,"tax":3}'}}},
        b: {entry: 'parse_json_kv', args: [10], format: 'compact-ir', initialWorld: {env: {KEY: 'tax'}, kv: {doc: '{"qty":14,"tax":3}'}}},
      },
      {
        kind: 'flat-wat-doc-flip',
        a: {entry: 'parse_json_kv', args: [5], format: 'flat-wat', initialWorld: {env: {KEY: 'port'}, kv: {doc: '{"port":8080,"tls":1}'}}},
        b: {entry: 'parse_json_kv', args: [5], format: 'compact-ir', initialWorld: {env: {KEY: 'missing'}, kv: {doc: '{"port":8080,"tls":1}'}}},
      },
    ],
  },

  // 2. b-con/crypto-algorithms — freestanding Base64 encode & decode pipeline
  {
    slug: 'bcon_base64',
    repo: 'b-con/crypto-algorithms',
    family: 'w19-wasm-bcon-b64',
    category: 'base64-codec',
    cFiles: ['base64.c'],
    ossFiles: ['base64.c', 'base64.h'],
    exports: ['b64_transform'],
    wrapperC: `
#include "base64.h"
int b64_transform(int mode) {
    char op[16];
    char inbuf[64];
    int ol = env_get("OP", 2, op, 15);
    int il = kv_get("msg", 3, inbuf, 63);
    if (ol < 0) ol = 0;
    if (il < 0) il = 0;
    BYTE out[96];
    size_t n = 0;
    if (ol > 0 && op[0] == 'D') {
        n = base64_decode((const BYTE *)inbuf, out, (size_t)il);
    } else {
        n = base64_encode((const BYTE *)inbuf, out, (size_t)il, 0);
    }
    kv_set("b64_out", 7, (const char *)out, (int)n);
    return (int)n + mode;
}
`,
    pairs: [
      {
        kind: 'encode-vs-decode',
        a: {entry: 'b64_transform', args: [1], format: 'compact-ir', initialWorld: {env: {OP: 'E'}, kv: {msg: 'hello!'}}},
        b: {entry: 'b64_transform', args: [1], format: 'compact-ir', initialWorld: {env: {OP: 'D'}, kv: {msg: 'aGVsbG8h'}}},
      },
      {
        kind: 'flat-wat-msg-flip',
        a: {entry: 'b64_transform', args: [2], format: 'flat-wat', initialWorld: {env: {OP: 'E'}, kv: {msg: 'wasm19'}}},
        b: {entry: 'b64_transform', args: [2], format: 'compact-ir', initialWorld: {env: {OP: 'E'}, kv: {msg: 'wave19-ok'}}},
      },
    ],
  },

  // 3. jwerle/murmurhash.c — MurmurHash3 32-bit digest with env seed
  {
    slug: 'jwerle_murmurhash',
    repo: 'jwerle/murmurhash.c',
    family: 'w19-wasm-murmurhash',
    category: 'noncrypto-hash',
    cFiles: ['murmurhash.c'],
    ossFiles: ['murmurhash.c', 'murmurhash.h'],
    exports: ['hash_key'],
    wrapperC: `
#include "murmurhash.h"
int hash_key(int buckets) {
    char seed_s[16];
    char key[64];
    int sl = env_get("SEED", 4, seed_s, 15);
    int kl = kv_get("key", 3, key, 63);
    if (sl < 0) sl = 0;
    if (kl < 0) kl = 0;
    uint32_t seed = (uint32_t)parse_dec(seed_s, sl);
    uint32_t h = murmurhash(key, (uint32_t)kl, seed);
    char hex[12];
    u32_to_hex(h, hex);
    kv_set("hash", 4, hex, 8);
    int b = buckets > 0 ? (int)(h % (uint32_t)buckets) : 0;
    return b;
}
`,
    pairs: [
      {
        kind: 'seed-flip',
        a: {entry: 'hash_key', args: [64], format: 'compact-ir', initialWorld: {env: {SEED: '7'}, kv: {key: 'shard-alpha'}}},
        b: {entry: 'hash_key', args: [64], format: 'compact-ir', initialWorld: {env: {SEED: '99'}, kv: {key: 'shard-alpha'}}},
      },
      {
        kind: 'flat-wat-key-flip',
        a: {entry: 'hash_key', args: [32], format: 'flat-wat', initialWorld: {env: {SEED: '42'}, kv: {key: 'user-101'}}},
        b: {entry: 'hash_key', args: [32], format: 'compact-ir', initialWorld: {env: {SEED: '42'}, kv: {key: 'user-202'}}},
      },
    ],
  },

  // 4. kokke/tiny-bignum-c — arbitrary-precision big integer arithmetic (add / sub / lshift)
  {
    slug: 'kokke_bignum',
    repo: 'kokke/tiny-bignum-c',
    family: 'w19-wasm-bignum',
    category: 'bignum-arithmetic',
    cFiles: ['bn.c'],
    ossFiles: ['bn.c', 'bn.h'],
    exports: ['bn_calc'],
    wrapperC: `
#include "bn.h"
int bn_calc(int delta) {
    char op[8];
    char val_s[32];
    int ol = env_get("OP", 2, op, 7);
    int vl = kv_get("num", 3, val_s, 31);
    if (ol < 0) ol = 0;
    if (vl < 0) vl = 0;
    int v = parse_dec(val_s, vl);
    struct bn a, b, c;
    bignum_from_int(&a, (DTYPE_TMP)(v > 0 ? v : 1));
    bignum_from_int(&b, (DTYPE_TMP)(delta > 0 ? delta : 2));
    if (ol > 0 && op[0] == 'S') {
        bignum_sub(&a, &b, &c);
    } else if (ol > 0 && op[0] == 'X') {
        bignum_xor(&a, &b, &c);
    } else {
        bignum_add(&a, &b, &c);
    }
    int out_v = bignum_to_int(&c);
    char out[16];
    int n = i32_to_dec(out_v, out);
    kv_set("bn_res", 6, out, n);
    return out_v;
}
`,
    pairs: [
      {
        kind: 'add-vs-sub',
        a: {entry: 'bn_calc', args: [45], format: 'compact-ir', initialWorld: {env: {OP: 'A'}, kv: {num: '250'}}},
        b: {entry: 'bn_calc', args: [45], format: 'compact-ir', initialWorld: {env: {OP: 'S'}, kv: {num: '250'}}},
      },
      {
        kind: 'flat-wat-xor-flip',
        a: {entry: 'bn_calc', args: [15], format: 'flat-wat', initialWorld: {env: {OP: 'X'}, kv: {num: '90'}}},
        b: {entry: 'bn_calc', args: [15], format: 'compact-ir', initialWorld: {env: {OP: 'A'}, kv: {num: '90'}}},
      },
    ],
  },

  // 5. clibs/list — doubly-linked list push/rpop/lpop & weighted checksum
  {
    slug: 'clibs_list',
    repo: 'clibs/list',
    family: 'w19-wasm-clibs-list',
    category: 'linked-list',
    cFiles: ['src/list.c', 'src/list_node.c', 'src/list_iterator.c'],
    includeDirs: ['src'],
    ossFiles: ['src/list.c', 'src/list_node.c', 'src/list_iterator.c', 'src/list.h'],
    exports: ['list_score'],
    wrapperC: `
#include "list.h"
int list_score(int mult) {
    char dir[8];
    char digits[32];
    int dl = env_get("DIR", 3, dir, 7);
    int n = kv_get("digits", 6, digits, 31);
    if (dl < 0) dl = 0;
    if (n < 0) n = 0;

    list_t *l = list_new();
    for (int i = 0; i < n; i++) {
        intptr_t v = (intptr_t)(digits[i] - '0');
        if (dl > 0 && dir[0] == 'L') {
            list_lpush(l, list_node_new((void *)v));
        } else {
            list_rpush(l, list_node_new((void *)v));
        }
    }
    int acc = 0;
    int pos = 1;
    list_iterator_t *it = list_iterator_new(l, LIST_HEAD);
    list_node_t *nd;
    while ((nd = list_iterator_next(it)) != NULL) {
        acc += (int)(intptr_t)nd->val * pos * mult;
        pos++;
    }
    char out[16];
    int ol = i32_to_dec(acc, out);
    kv_set("list_acc", 8, out, ol);
    return acc;
}
`,
    pairs: [
      {
        kind: 'lpush-vs-rpush',
        a: {entry: 'list_score', args: [2], format: 'compact-ir', initialWorld: {env: {DIR: 'R'}, kv: {digits: '1234'}}},
        b: {entry: 'list_score', args: [2], format: 'compact-ir', initialWorld: {env: {DIR: 'L'}, kv: {digits: '1234'}}},
      },
      {
        kind: 'flat-wat-mult-flip',
        a: {entry: 'list_score', args: [3], format: 'flat-wat', initialWorld: {env: {DIR: 'R'}, kv: {digits: '251'}}},
        b: {entry: 'list_score', args: [5], format: 'compact-ir', initialWorld: {env: {DIR: 'R'}, kv: {digits: '251'}}},
      },
    ],
  },

  // 6. skeeto/optparse — POSIX CLI flag parser over tokenized kv argv
  {
    slug: 'skeeto_optparse',
    repo: 'skeeto/optparse',
    family: 'w19-wasm-optparse',
    category: 'cli-optparse',
    cFiles: [],
    ossFiles: ['optparse.h'],
    exports: ['parse_cli'],
    wrapperC: `
#define OPTPARSE_IMPLEMENTATION
#include "optparse.h"
int parse_cli(int base_port) {
    char line[96];
    char def_s[16];
    int dl = env_get("DEF_W", 5, def_s, 15);
    int ll = kv_get("argv", 4, line, 95);
    if (dl < 0) dl = 0;
    if (ll < 0) ll = 0;
    line[ll] = '\\0';

    char *argv[12];
    argv[0] = (char *)"prog";
    int argc = 1;
    char *p = line;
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
    int workers = parse_dec(def_s, dl);
    int verbose = 0;
    int port = base_port;
    int opt;
    while ((opt = optparse(&opts, "vw:p:")) != -1) {
        if (opt == 'v') verbose++;
        else if (opt == 'w' && opts.optarg) workers = parse_dec(opts.optarg, (int)strlen(opts.optarg));
        else if (opt == 'p' && opts.optarg) port = parse_dec(opts.optarg, (int)strlen(opts.optarg));
    }
    int score = port + workers * 10 + verbose;
    char out[16];
    int ol = i32_to_dec(score, out);
    kv_set("cli_score", 9, out, ol);
    return score;
}
`,
    pairs: [
      {
        kind: 'flag-override-flip',
        a: {entry: 'parse_cli', args: [8000], format: 'compact-ir', initialWorld: {env: {DEF_W: '2'}, kv: {argv: '-v -w 6 -p 8080'}}},
        b: {entry: 'parse_cli', args: [8000], format: 'compact-ir', initialWorld: {env: {DEF_W: '2'}, kv: {argv: '-v -v -p 9000'}}},
      },
      {
        kind: 'flat-wat-default-flip',
        a: {entry: 'parse_cli', args: [7000], format: 'flat-wat', initialWorld: {env: {DEF_W: '4'}, kv: {argv: '-v'}}},
        b: {entry: 'parse_cli', args: [7000], format: 'compact-ir', initialWorld: {env: {DEF_W: '9'}, kv: {argv: '-w 3'}}},
      },
    ],
  },

  // 7. sheredom/utf8.h — freestanding UTF-8 string length, case-insensitive compare, and codepoint metrics
  {
    slug: 'sheredom_utf8',
    repo: 'sheredom/utf8.h',
    family: 'w19-wasm-utf8',
    category: 'utf8-strings',
    cFiles: [],
    ossFiles: ['utf8.h'],
    exports: ['utf8_inspect'],
    wrapperC: `
#include "utf8.h"
int utf8_inspect(int weight) {
    char target[48];
    char text[64];
    int tl = env_get("TARGET", 6, target, 47);
    int sl = kv_get("text", 4, text, 63);
    if (tl < 0) tl = 0;
    if (sl < 0) sl = 0;
    target[tl] = '\\0';
    text[sl] = '\\0';
    int nchars = (int)utf8len(text);
    int eq = utf8casecmp(text, target) == 0 ? 1 : 0;
    int score = nchars * weight + (eq ? 100 : 0);
    char out[16];
    int ol = i32_to_dec(score, out);
    kv_set("utf8_score", 10, out, ol);
    return score;
}
`,
    pairs: [
      {
        kind: 'case-match-flip',
        a: {entry: 'utf8_inspect', args: [3], format: 'compact-ir', initialWorld: {env: {TARGET: 'HELLO-WASM'}, kv: {text: 'hello-wasm'}}},
        b: {entry: 'utf8_inspect', args: [3], format: 'compact-ir', initialWorld: {env: {TARGET: 'OTHER-WASM'}, kv: {text: 'hello-wasm'}}},
      },
      {
        kind: 'flat-wat-multibyte-flip',
        a: {entry: 'utf8_inspect', args: [5], format: 'flat-wat', initialWorld: {env: {TARGET: 'cafe'}, kv: {text: 'cafe'}}},
        b: {entry: 'utf8_inspect', args: [5], format: 'compact-ir', initialWorld: {env: {TARGET: 'cafe'}, kv: {text: 'caf\\xc3\\xa9'}}},
      },
    ],
  },

  // 8. kokke/tiny-AES-c — freestanding AES-128 CTR encryption & hex digest
  {
    slug: 'kokke_aes',
    repo: 'kokke/tiny-AES-c',
    family: 'w19-wasm-tiny-aes',
    category: 'aes128-ctr',
    cFiles: ['aes.c'],
    ossFiles: ['aes.c', 'aes.h'],
    cFlags: ['-DCBC=0', '-DECB=0', '-DCTR=1'],
    exports: ['aes_ctr_tag'],
    wrapperC: `
#include "aes.h"
int aes_ctr_tag(int rounds_bias) {
    uint8_t key[16];
    uint8_t iv[16];
    uint8_t buf[16];
    memset(key, 0x11, 16);
    memset(iv, 0x22, 16);
    memset(buf, 0, 16);

    char k_in[16];
    char p_in[16];
    int kl = env_get("AES_KEY", 7, k_in, 16);
    int pl = kv_get("plain", 5, p_in, 16);
    if (kl > 0) memcpy(key, k_in, (size_t)kl);
    if (pl > 0) memcpy(buf, p_in, (size_t)pl);

    struct AES_ctx ctx;
    AES_init_ctx_iv(&ctx, key, iv);
    AES_CTR_xcrypt_buffer(&ctx, buf, 16);

    unsigned int tag = ((unsigned int)buf[0] << 24) | ((unsigned int)buf[1] << 16) |
                       ((unsigned int)buf[2] << 8) | (unsigned int)buf[3];
    char hex[12];
    u32_to_hex(tag, hex);
    kv_set("ct_head", 7, hex, 8);
    return (int)((tag & 0xffffu) + (unsigned int)rounds_bias);
}
`,
    pairs: [
      {
        kind: 'key-flip',
        a: {entry: 'aes_ctr_tag', args: [1], format: 'compact-ir', initialWorld: {env: {AES_KEY: 'key-alpha-000001'}, kv: {plain: 'hello-wasm-19'}}},
        b: {entry: 'aes_ctr_tag', args: [1], format: 'compact-ir', initialWorld: {env: {AES_KEY: 'key-beta--000002'}, kv: {plain: 'hello-wasm-19'}}},
      },
      {
        kind: 'flat-wat-plain-flip',
        a: {entry: 'aes_ctr_tag', args: [7], format: 'flat-wat', initialWorld: {env: {AES_KEY: 'secret-key-12345'}, kv: {plain: 'block-A'}}},
        b: {entry: 'aes_ctr_tag', args: [7], format: 'compact-ir', initialWorld: {env: {AES_KEY: 'secret-key-12345'}, kv: {plain: 'block-B'}}},
      },
    ],
  },
];

async function main() {
  const shimDir = join(CLONE_ROOT, '_shims');
  const rows = [];
  const errors = [];
  const wave = 'wave19-bottleneck-oss';
  const track = 'wave19-wasm-oss-real';

  try {
    rmSync(CLONE_ROOT, {recursive: true, force: true});
    mkdirSync(CLONE_ROOT, {recursive: true});
    writeFreestandingShims(shimDir);

    for (const entry of CATALOG) {
      let compiled;
      try {
        compiled = cloneAndCompileOss(entry, shimDir);
      } catch (err) {
        const msg = String(err?.stderr || err?.message || err).slice(0, 400);
        process.stderr.write(`[wave19/wasm] COMPILE FAIL ${entry.repo}: ${msg}\n`);
        errors.push({repo: entry.repo, pairId: '*', error: msg});
        continue;
      }

      const verified = compileAndVerifyWasmFormats(compiled.wat);

      for (let pi = 0; pi < entry.pairs.length; pi++) {
        const pair = entry.pairs[pi];
        const pairId = `w19-wasm-${entry.slug}-p${pi + 1}`;
        const pairOut = [];
        const sigs = [];
        let failed = false;

        for (const [role, spec] of [['base', pair.a], ['counterfactual', pair.b]]) {
          const suffix = role === 'base' ? 'a' : 'b';
          const id = `${pairId}${suffix}`;
          const fmt = spec.format || 'compact-ir';
          const feats = ['wasm', 'oss-real', fmt, entry.category, 'host-imports', 'linear-memory'];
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
              realOss: true,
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
            process.stderr.write(`[wave19/wasm] EXPORT FAIL ${pairId} (${id}): ${msg}\n`);
            errors.push({repo: entry.repo, pairId, error: msg});
            failed = true;
            break;
          }
        }
        if (!failed && pairOut.length === 2) {
          if (sigs[0] === sigs[1]) {
            process.stderr.write(`[wave19/wasm] SKIP non-divergent ${pairId}\n`);
            errors.push({repo: entry.repo, pairId, error: 'non-divergent'});
          } else {
            rows.push(...pairOut);
            process.stderr.write(`[wave19/wasm] OK ${pairId} (${entry.repo})\n`);
          }
        }
      }
    }

    mkdirSync(dirname(OUT_SHARD), {recursive: true});
    writeFileSync(OUT_SHARD, rows.map(r => JSON.stringify(r)).join('\n') + (rows.length ? '\n' : ''), 'utf8');
    process.stderr.write(`[wave19/wasm] DONE rows=${rows.length} errors=${errors.length} -> ${OUT_SHARD}\n`);
    if (errors.length) {
      for (const e of errors) process.stderr.write(`  ERR: ${JSON.stringify(e)}\n`);
    }
  } finally {
    rmSync(CLONE_ROOT, {recursive: true, force: true});
  }
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
