#!/usr/bin/env node
/**
 * Wave 55 — Track 3 (`wasm_lazy_multifunc_bridge`): Real-OSS Multi-Function C -> LLVM
 * `wasm32-freestanding` + `wasm2wat` Disassembly, Early/Mid Host Imports, & Lazy WAT Lifting.
 *
 * 5 brand-new disjoint permissive-licensed GitHub OSS C repos x 6 tasks (3 divergent pairs) = 30 rows:
 *   Train (4 repos, 24 rows):
 *     1. willemt/pseudolru        (BSD-2-Clause) - pseudo-LRU binary tree cache (`pseudolru.c`, `pseudolru.h`)
 *     2. semitrivial/csv_parser   (MIT)          - RFC-style CSV line & quote parser (`csv.c`, `csv.h`, `split.c`)
 *     3. LoupVaillant/Monocypher  (BSD-2-Clause) - Poly1305 MAC & BLAKE2b cryptographic primitives (`src/monocypher.c`)
 *     4. MightyPork/TinyFrame     (MIT)          - binary serial frame encoder & CRC16 parser (`TinyFrame.c`, `TinyFrame.h`)
 *   Eval (1 repo, 6 rows):
 *     5. clibs/flag               (MIT)          - Go-style flagset CLI parser (`flag.c`, `flag.h`)
 *
 * Each `.wasm` module exposes 3 exported functions + non-inlined internal helper functions so the WAT
 * is genuinely multi-function and invokes host imports (`fs_exists`, `env_get`, `fs_read`, `kv_get`,
 * `kv_set`, `fs_write`) EARLY (Turn 1) and MID-EXECUTION.
 * `mechanistic_trace` explicitly includes `[LAZY_WAT_LIFT_PLAN]` demonstrating lazy lifting up to the
 * next host import call instead of lifting unreached exports/helpers on Turn 1.
 * Format mix: 20 `compact-ir` + 10 `flat-wat` (exact 2:1 across both train and eval).
 */

import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {homedir} from 'node:os';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {
  compileAndVerifyWasmFormats,
  exportWasmExample,
} from '../src/training/tinker-wasm.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);
const REPO = resolve(__dirname, '..');
const WAVE_NAME = 'wave55-stateful-concurrent-cbw';
const TRACK_NAME = 'wasm_lazy_multifunc_bridge';
const OUT_SHARD = resolve(REPO, `runs/${WAVE_NAME}/shards/wasm.jsonl`);
const CLONE_ROOT = '/tmp/wave55_oss_repos/wasm';
const BUILD_ROOT = '/tmp/wave55_wasm_build';

const ZIG_BIN = existsSync(`${homedir()}/.local/bin/zig`) ? `${homedir()}/.local/bin/zig` : 'zig';
const WASM2WAT_BIN = existsSync('/usr/bin/wasm2wat') ? '/usr/bin/wasm2wat' : 'wasm2wat';

const sha256 = v => createHash('sha256').update(typeof v === 'string' ? v : JSON.stringify(v)).digest('hex');

const HOST_DECLS = `
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

__attribute__((import_module("env"), import_name("env_get")))
extern int env_get(const char *key, int klen, char *out, int out_cap);

__attribute__((import_module("env"), import_name("kv_get")))
extern int kv_get(const char *key, int klen, char *out, int out_cap);

__attribute__((import_module("env"), import_name("kv_set")))
extern int kv_set(const char *key, int klen, const char *val, int vlen);

__attribute__((import_module("env"), import_name("fs_read")))
extern int fs_read(const char *path, int plen, char *out, int out_cap);

__attribute__((import_module("env"), import_name("fs_write")))
extern int fs_write(const char *path, int plen, const char *val, int vlen);

__attribute__((import_module("env"), import_name("fs_exists")))
extern int fs_exists(const char *path, int plen);

__attribute__((noinline))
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

__attribute__((noinline))
static int parse_dec(const char *s, int n) {
    int neg = 0, i = 0, v = 0;
    while (i < n && (s[i] == ' ' || s[i] == '\\n' || s[i] == '\\r' || s[i] == '\\t')) i++;
    if (i < n && s[i] == '-') { neg = 1; i++; }
    for (; i < n; i++) {
        if (s[i] < '0' || s[i] > '9') break;
        v = v * 10 + (s[i] - '0');
    }
    return neg ? -v : v;
}

__attribute__((noinline))
static int bytes_to_hex(const unsigned char *in, int len, char *out, int cap) {
    static const char H[] = "0123456789abcdef";
    int pos = 0;
    for (int i = 0; i < len && pos + 2 < cap; i++) {
        out[pos++] = H[(in[i] >> 4) & 0xf];
        out[pos++] = H[in[i] & 0xf];
    }
    out[pos] = '\\0';
    return pos;
}

__attribute__((noinline))
static int put_s(char *dst, int pos, const char *s) {
    while (*s) dst[pos++] = *s++;
    dst[pos] = '\\0';
    return pos;
}

__attribute__((noinline))
static int put_d(char *dst, int pos, int v) {
    return pos + i32_to_dec(v, dst + pos);
}
`;

function writeFreestandingShims(shimDir) {
  mkdirSync(shimDir, {recursive: true});

  writeFileSync(join(shimDir, '_w55_mem.h'), `
#ifndef _W55_MEM_H
#define _W55_MEM_H
#include <stddef.h>
static unsigned char _w55_heap[16384];
static size_t _w55_off = 0;
static inline void *malloc(size_t n) {
    if (n == 0) n = 8;
    n = (n + 7u) & ~7u;
    if (_w55_off + n > sizeof(_w55_heap)) return NULL;
    void *p = &_w55_heap[_w55_off];
    _w55_off += n;
    return p;
}
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'string.h'), `
#ifndef _W55_STRING_H
#define _W55_STRING_H
#include <stddef.h>
#include <stdint.h>
#include <_w55_mem.h>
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
    unsigned char b = (unsigned char)c;
    for (size_t i = 0; i < n; i++) d[i] = b;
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
static inline char *strcpy(char *dst, const char *src) {
    char *r = dst;
    while ((*dst++ = *src++)) {}
    return r;
}
static inline char *strchr(const char *s, int c) {
    while (*s) { if (*s == (char)c) return (char *)s; s++; }
    return c == 0 ? (char *)s : NULL;
}
static inline char *strdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'stdlib.h'), `
#ifndef _W55_STDLIB_H
#define _W55_STDLIB_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <_w55_mem.h>
#define EXIT_FAILURE 1
#define EXIT_SUCCESS 0
static inline void *calloc(size_t nm, size_t sz) {
    size_t tot = nm * sz;
    unsigned char *p = (unsigned char *)malloc(tot);
    if (!p) return NULL;
    memset(p, 0, tot);
    return p;
}
static inline void *realloc(void *ptr, size_t n) {
    void *p = malloc(n);
    if (p && ptr) memcpy(p, ptr, n);
    return p;
}
static inline void free(void *p) { (void)p; }
static inline void exit(int code) { (void)code; __builtin_trap(); }
static inline void abort(void) { __builtin_trap(); }
static inline int abs(int x) { return x < 0 ? -x : x; }
static inline int atoi(const char *s) {
    int neg = 0, v = 0;
    while (*s == ' ' || *s == '\\t' || *s == '\\n' || *s == '\\r') s++;
    if (*s == '-') { neg = 1; s++; } else if (*s == '+') s++;
    while (*s >= '0' && *s <= '9') { v = v * 10 + (*s - '0'); s++; }
    return neg ? -v : v;
}
static inline float strtof(const char *s, char **endptr) {
    const char *p = s;
    while (*p == ' ' || *p == '\\t' || *p == '\\n' || *p == '\\r') p++;
    int neg = 0;
    if (*p == '-') { neg = 1; p++; } else if (*p == '+') { p++; }
    float v = 0.0f;
    while (*p >= '0' && *p <= '9') { v = v * 10.0f + (float)(*p - '0'); p++; }
    if (*p == '.') {
        p++;
        float scale = 0.1f;
        while (*p >= '0' && *p <= '9') { v += (float)(*p - '0') * scale; scale *= 0.1f; p++; }
    }
    if (endptr) *endptr = (char *)p;
    return neg ? -v : v;
}
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'stdio.h'), `
#ifndef _W55_STDIO_H
#define _W55_STDIO_H
#include <stddef.h>
#include <stdint.h>
#include <stdarg.h>
typedef struct _w55_file { int dummy; } FILE;
#define EOF (-1)
static FILE _w55_stderr_obj = {2};
static FILE _w55_stdout_obj = {1};
#define stderr (&_w55_stderr_obj)
#define stdout (&_w55_stdout_obj)
static inline int printf(const char *fmt, ...) { (void)fmt; return 0; }
static inline int fprintf(FILE *f, const char *fmt, ...) { (void)f; (void)fmt; return 0; }
static inline int sscanf(const char *str, const char *fmt, ...) {
    (void)fmt;
    va_list ap;
    va_start(ap, fmt);
    int *out = va_arg(ap, int *);
    va_end(ap);
    const char *p = str;
    while (*p == ' ' || *p == '\\t' || *p == '\\n' || *p == '\\r') p++;
    int neg = 0;
    if (*p == '-') { neg = 1; p++; } else if (*p == '+') p++;
    if (*p < '0' || *p > '9') return 0;
    int v = 0;
    while (*p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); p++; }
    if (out) *out = neg ? -v : v;
    return 1;
}
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'assert.h'), '#ifndef _W55_ASSERT_H\n#define _W55_ASSERT_H\n#define assert(x) ((void)0)\n#endif\n', 'utf8');
  writeFileSync(join(shimDir, 'errno.h'), '#ifndef _W55_ERRNO_H\n#define _W55_ERRNO_H\nstatic int _w55_errno = 0;\n#define errno (_w55_errno)\n#endif\n', 'utf8');
  writeFileSync(join(shimDir, 'ctype.h'), '#ifndef _W55_CTYPE_H\n#define _W55_CTYPE_H\nstatic inline int isdigit(int c){return c>=\'0\'&&c<=\'9\';}\nstatic inline int isspace(int c){return c==\' \'||c==\'\\t\'||c==\'\\n\'||c==\'\\r\';}\n#endif\n', 'utf8');
}

function detectPermissiveLicense(repoDir) {
  for (const name of ['LICENSE', 'LICENCE.md', 'LICENSE.md', 'LICENSE.txt', 'COPYING', 'README.md']) {
    const p = join(repoDir, name);
    if (!existsSync(p)) continue;
    const head = readFileSync(p, 'utf8').slice(0, 4000).toLowerCase();
    if (head.includes('cc0 1.0')) return 'CC0-1.0';
    if (head.includes('unlicense') || head.includes('released into the public domain')) return 'Unlicense';
    if (head.includes('mit license') || head.includes('permission is hereby granted, free of charge')) return 'MIT';
    if (head.includes('apache license') && head.includes('2.0')) return 'Apache-2.0';
    if (head.includes('2-clause bsd') || head.includes('two-clause bsd')) return 'BSD-2-Clause';
    if (head.includes('redistribution and use')) {
      return head.includes('neither the name of') ? 'BSD-3-Clause' : 'BSD-2-Clause';
    }
    if (head.includes('zlib license')) return 'Zlib';
  }
  return 'UNKNOWN';
}

function ensureRepo(repo, slug) {
  const dest = join(CLONE_ROOT, slug);
  if (!existsSync(join(dest, '.git'))) {
    mkdirSync(CLONE_ROOT, {recursive: true});
    let reused = false;
    for (const probe of ['/tmp/wave55_probe_new', '/tmp/wave55_probe']) {
      const cand = join(probe, slug);
      if (existsSync(join(cand, '.git'))) {
        rmSync(dest, {recursive: true, force: true});
        cpSync(cand, dest, {recursive: true});
        reused = true;
        break;
      }
    }
    if (!reused) {
      rmSync(dest, {recursive: true, force: true});
      execFileSync('git', ['clone', '--depth', '1', '--quiet', `https://github.com/${repo}.git`, dest], {
        timeout: 60000,
        stdio: 'pipe',
      });
    }
  }
  const commit = execFileSync('git', ['-C', dest, 'rev-parse', 'HEAD'], {encoding: 'utf8'}).trim();
  const license = detectPermissiveLicense(dest);
  if (license === 'UNKNOWN') throw new Error(`Unknown license for ${repo}`);
  return {dest, commit, license};
}

function compileOssToWasm(entry, shimDir) {
  const {dest, commit, license} = ensureRepo(entry.repo, entry.slug);
  const workDir = join(BUILD_ROOT, entry.slug);
  rmSync(workDir, {recursive: true, force: true});
  mkdirSync(workDir, {recursive: true});

  if (entry.extraHeaders) {
    for (const [hname, htext] of Object.entries(entry.extraHeaders)) {
      writeFileSync(join(workDir, hname), htext, 'utf8');
    }
  }

  const wrapPath = join(workDir, '__w55_wrap.c');
  writeFileSync(wrapPath, HOST_DECLS + '\n' + entry.wrapperC, 'utf8');
  const wasmPath = join(workDir, 'out.wasm');
  const watPath = join(workDir, 'out.wat');
  const srcArgs = (entry.cFiles || []).map(f => join(dest, f));
  const incArgs = ['-I', workDir, '-I', shimDir, '-I', dest, ...(entry.includeDirs || []).flatMap(d => ['-I', join(dest, d)])];
  const exportArgs = entry.exports.map(e => `-Wl,--export=${e}`);
  const memBytes = String(entry.memoryBytes || 65536);

  execFileSync(ZIG_BIN, [
    'cc',
    '-target', 'wasm32-freestanding',
    '-Oz',
    '-nostdlib',
    '-fno-builtin',
    '-ffunction-sections',
    '-fdata-sections',
    '-Wl,--no-entry',
    '-Wl,--gc-sections',
    '-Wl,-z,stack-size=4096',
    `-Wl,--initial-memory=${memBytes}`,
    `-Wl,--max-memory=${memBytes}`,
    ...(entry.cFlags || []),
    ...exportArgs,
    ...incArgs,
    ...srcArgs,
    wrapPath,
    '-o', wasmPath,
  ], {timeout: 60000, stdio: 'pipe'});

  execFileSync(WASM2WAT_BIN, [wasmPath, '-o', watPath], {timeout: 15000, stdio: 'pipe'});
  const wat = readFileSync(watPath, 'utf8');
  const funcCount = (wat.match(/\(func\s/g) || []).length;
  return {wat, funcCount, commit, license, ossFiles: entry.ossFiles || entry.cFiles};
}

function extractThinkingTrace(messages) {
  const chunks = [];
  for (const m of messages || []) {
    if (m.role !== 'assistant') continue;
    if (Array.isArray(m.content)) {
      for (const part of m.content) {
        if (part && part.type === 'thinking' && part.thinking) {
          chunks.push(String(part.thinking).trim());
        }
      }
    }
  }
  return chunks.join('\n---\n').trim();
}

function buildLazyWasmMechanisticTrace({repo, entry, allExports, funcCount, args, fmt, semanticTrace, calls, memDiffBytes, lastText}) {
  const otherExports = allExports.filter(e => e !== entry);
  const firstCall = calls[0] ? `${calls[0].operation}(${JSON.stringify(calls[0].arguments || []).slice(0, 60)})` : 'none';
  const midCalls = calls.slice(1, 5).map((c, idx) => `#${idx + 2}:${c.operation}`).join(', ') || 'none';
  const lines = [];
  lines.push(`exec wasm entry=$${entry} exports=${JSON.stringify(allExports)} funcs=${funcCount} args=${JSON.stringify(args)} format=${fmt} repo=${repo}`);
  lines.push('[LAZY_WAT_LIFT_PLAN]');
  lines.push(`  turn_1: lift ONLY exported fn $${entry} prologue up to first host import (${firstCall}); DO NOT lift sibling exports ${JSON.stringify(otherExports)} or unreached helpers.`);
  lines.push(`  mid_turns: after each host return, lazily lift only the active branch + invoked helper(s) up to next host import (${midCalls}).`);
  lines.push(`  final_turn: finalize linear memory diff (${memDiffBytes} bytes) and return scalar result.`);
  if (semanticTrace) {
    const semLines = semanticTrace.split('\n').map(l => l.trim()).filter(Boolean).slice(0, 24);
    lines.push('[WASM_SEMANTIC_TRACE]');
    lines.push(...semLines);
  }
  lines.push('[HOST_IMPORTS]');
  const fsWritten = [];
  const kvWritten = [];
  for (let i = 0; i < Math.min(calls.length, 20); i++) {
    const c = calls[i];
    const op = c.operation;
    const cargs = JSON.stringify(c.arguments || []).slice(0, 96);
    const cres = JSON.stringify(c.result).slice(0, 80);
    lines.push(`  #${i + 1} ${op} ${cargs} -> ${cres}`);
    if (op === 'fs.writeText' && c.arguments?.[0]) fsWritten.push(String(c.arguments[0]));
    if (op === 'kv.set' && c.arguments?.[0]) kvWritten.push(`${c.arguments[0]}=${String(c.arguments[1] ?? '').slice(0, 32)}`);
  }
  lines.push(`[STATE_NOTE] mem_diff_bytes=${memDiffBytes} fs_written=${JSON.stringify(fsWritten)} kv_written=${JSON.stringify(kvWritten)}`);
  lines.push(`[OUTCOME] ${String(lastText || '').replace(/\s+/g, ' ').slice(0, 180)}`);
  return lines.join('\n');
}

const TINYFRAME_CONFIG_H = `
#ifndef TF_CONFIG_H
#define TF_CONFIG_H
#include <stdint.h>
#include <stddef.h>
#define TF_ID_BYTES     1
#define TF_LEN_BYTES    2
#define TF_TYPE_BYTES   1
#define TF_CKSUM_TYPE   TF_CKSUM_XOR
#define TF_USE_SOF_BYTE 1
#define TF_SOF_BYTE     0x01
typedef uint16_t TF_TICKS;
typedef uint8_t TF_COUNT;
#define TF_MAX_PAYLOAD_RX 256
#define TF_SENDBUF_LEN    256
#define TF_MAX_ID_LST     4
#define TF_MAX_TYPE_LST   4
#define TF_MAX_GEN_LST    2
#define TF_PARSER_TIMEOUT_TICKS 10
#define TF_Error(format, ...) ((void)0)
#endif
`;

const CATALOG = [
  // ---- Train 1: willemt/pseudolru (BSD-2-Clause) ----
  {
    repo: 'willemt/pseudolru',
    slug: 'willemt__pseudolru',
    split: 'train',
    family: 'w55-wasm-pseudolru-lazy',
    category: 'pseudolru-multifunc-lazy',
    cFiles: ['pseudolru.c'],
    ossFiles: ['pseudolru.c', 'pseudolru.h'],
    exports: ['cache_replay', 'cache_evict_probe', 'cache_health_code'],
    wrapperC: `
#include "pseudolru.h"

static int int_cmp(const void *a, const void *b) {
    int va = *(const int *)a;
    int vb = *(const int *)b;
    return (va > vb) - (va < vb);
}

__attribute__((noinline))
static int run_plru_ops(const char *raw, int n, int max_cap, int *hits_out, int *evicts_out, int *top_out) {
    static int keys[32];
    static int vals[32];
    int kn = 0;
    pseudolru_t *c = pseudolru_new(int_cmp);
    int hits = 0, evicts = 0;
    int i = 0;
    while (i < n) {
        while (i < n && (raw[i] == ' ' || raw[i] == '\\n' || raw[i] == '\\r' || raw[i] == ';')) i++;
        if (i >= n) break;
        char op = raw[i++];
        int st = i;
        while (i < n && raw[i] != '\\n' && raw[i] != ';' && raw[i] != ':') i++;
        int k = parse_dec(raw + st, i - st);
        if (op == 'P') {
            int v = k * 3;
            if (i < n && raw[i] == ':') {
                i++;
                int vst = i;
                while (i < n && raw[i] != '\\n' && raw[i] != ';') i++;
                v = parse_dec(raw + vst, i - vst);
            }
            if (pseudolru_count(c) >= max_cap) {
                pseudolru_pop_lru(c);
                evicts++;
            }
            if (kn < 32) {
                keys[kn] = k;
                vals[kn] = v;
                pseudolru_put(c, &keys[kn], &vals[kn]);
                kn++;
            }
        } else if (op == 'G') {
            int tmp = k;
            int *found = (int *)pseudolru_get(c, &tmp);
            if (found) hits += *found;
        }
    }
    int *pk = (int *)pseudolru_peek(c);
    *top_out = pk ? *pk : -1;
    *hits_out = hits;
    *evicts_out = evicts;
    int cnt = pseudolru_count(c);
    pseudolru_free(c);
    return cnt;
}

int cache_replay(int max_cap) {
    /* Turn 1 EARLY host imports: check lockfile & read ops before touching pseudolru! */
    if (fs_exists("locks/cache.lock", 16) > 0) {
        kv_set("cache_state", 11, "locked", 6);
        return -10;
    }
    char raw[256];
    int n = fs_read("in/cache.ops", 12, raw, (int)sizeof(raw) - 1);
    if (n < 0) return -2;
    raw[n] = '\\0';

    char cap_s[24];
    int clen = env_get("CACHE_CAP_OVR", 13, cap_s, (int)sizeof(cap_s) - 1);
    if (clen > 0) max_cap = parse_dec(cap_s, clen);
    if (max_cap < 2) max_cap = 2;

    int hits = 0, evicts = 0, top = -1;
    int cnt = run_plru_ops(raw, n, max_cap, &hits, &evicts, &top);

    /* Mid-execution host import: record top & hits in KV, then write report file */
    char kvb[24];
    int kvl = i32_to_dec(hits, kvb);
    kv_set("cache_hits", 10, kvb, kvl);

    char rep[128];
    int p = 0;
    p = put_s(rep, p, "cnt="); p = put_d(rep, p, cnt);
    p = put_s(rep, p, " hits="); p = put_d(rep, p, hits);
    p = put_s(rep, p, " evicts="); p = put_d(rep, p, evicts);
    p = put_s(rep, p, " top="); p = put_d(rep, p, top);
    p = put_s(rep, p, "\\n");
    fs_write("out/cache.rep", 13, rep, p);
    return hits * 10 + evicts;
}

int cache_evict_probe(int seed_cap) {
    /* Turn 1 EARLY host imports */
    char prev[32];
    int plen = kv_get("prev_evict", 10, prev, (int)sizeof(prev) - 1);
    int bonus = plen > 0 ? parse_dec(prev, plen) : 0;

    char raw[256];
    int n = fs_read("in/cache.ops", 12, raw, (int)sizeof(raw) - 1);
    if (n < 0) n = 0;
    raw[n] = '\\0';

    int hits = 0, evicts = 0, top = -1;
    int cnt = run_plru_ops(raw, n, seed_cap < 2 ? 2 : seed_cap, &hits, &evicts, &top);
    int score = cnt + evicts * 7 + bonus;

    char out[64];
    int p = 0;
    p = put_s(out, p, "probe="); p = put_d(out, p, score);
    p = put_s(out, p, " top="); p = put_d(out, p, top);
    p = put_s(out, p, "\\n");
    fs_write("out/evict.txt", 13, out, p);
    return score;
}

int cache_health_code(int limit) {
    char s[32];
    int n = env_get("HEALTH_MODE", 11, s, (int)sizeof(s) - 1);
    int base = (n > 0 && s[0] == 's') ? 100 : 10;
    kv_set("health", 6, base > 50 ? "strict" : "normal", 6);
    return base + limit;
}
`,
    pairs: [
      {
        pairId: 'w55-wasm-plru-p1',
        kind: 'lock-vs-replay',
        fmt: 'compact-ir',
        a: {
          entry: 'cache_replay',
          args: [3],
          initialWorld: {
            env: {},
            kv: {},
            fs: {'in/cache.ops': 'P1:10;P2:20;P3:30;G1;P4:40;G2;G1\n'},
          },
        },
        b: {
          entry: 'cache_replay',
          args: [3],
          initialWorld: {
            env: {},
            kv: {},
            fs: {'locks/cache.lock': 'busy\n', 'in/cache.ops': 'P1:10;P2:20;P3:30;G1;P4:40;G2;G1\n'},
          },
        },
      },
      {
        pairId: 'w55-wasm-plru-p2',
        kind: 'env-cap-override',
        fmt: 'compact-ir',
        a: {
          entry: 'cache_replay',
          args: [4],
          initialWorld: {
            env: {CACHE_CAP_OVR: '2'},
            kv: {},
            fs: {'in/cache.ops': 'P5:11;P6:22;P7:33;G5;G7\n'},
          },
        },
        b: {
          entry: 'cache_replay',
          args: [4],
          initialWorld: {
            env: {CACHE_CAP_OVR: '5'},
            kv: {},
            fs: {'in/cache.ops': 'P5:11;P6:22;P7:33;G5;G7\n'},
          },
        },
      },
      {
        pairId: 'w55-wasm-plru-p3',
        kind: 'second-export-kv-probe',
        fmt: 'flat-wat',
        a: {
          entry: 'cache_evict_probe',
          args: [2],
          initialWorld: {
            env: {},
            kv: {prev_evict: '4'},
            fs: {'in/cache.ops': 'P1:5;P2:6;P3:7;P4:8\n'},
          },
        },
        b: {
          entry: 'cache_evict_probe',
          args: [4],
          initialWorld: {
            env: {},
            kv: {prev_evict: '1'},
            fs: {'in/cache.ops': 'P1:5;P2:6;P3:7;P4:8\n'},
          },
        },
      },
    ],
  },

  // ---- Train 2: semitrivial/csv_parser (MIT) ----
  {
    repo: 'semitrivial/csv_parser',
    slug: 'semitrivial__csv_parser',
    split: 'train',
    family: 'w55-wasm-csv-parser-lazy',
    category: 'csv-parser-multifunc-lazy',
    cFiles: ['csv.c', 'split.c'],
    ossFiles: ['csv.c', 'csv.h', 'split.c'],
    exports: ['csv_sum_col', 'csv_count_rows', 'csv_header_check'],
    wrapperC: `
#include "csv.h"

__attribute__((noinline))
static int sum_csv_column(const char *doc, int target_col, int scale, int *rows_out, int *fields_out) {
    char **lines = split_on_unescaped_newlines(doc);
    if (!lines) return -1;
    int sum = 0, rcnt = 0, fcnt = 0;
    for (int r = 0; lines[r] != NULL; r++) {
        if (lines[r][0] == '\\0') continue;
        char **cols = parse_csv(lines[r]);
        if (!cols) continue;
        rcnt++;
        for (int c = 0; cols[c] != NULL; c++) {
            fcnt++;
            if (c == target_col) {
                sum += parse_dec(cols[c], (int)strlen(cols[c])) * scale;
            }
        }
        free_csv_line(cols);
    }
    *rows_out = rcnt;
    *fields_out = fcnt;
    return sum;
}

int csv_sum_col(int col_idx) {
    /* Turn 1 EARLY host imports: env scale + file existence + read */
    char sc_s[16];
    int scl = env_get("COL_SCALE", 9, sc_s, (int)sizeof(sc_s) - 1);
    int scale = scl > 0 ? parse_dec(sc_s, scl) : 1;

    if (fs_exists("in/table.csv", 12) <= 0) {
        kv_set("csv_err", 7, "missing", 7);
        return -3;
    }
    char raw[512];
    int n = fs_read("in/table.csv", 12, raw, (int)sizeof(raw) - 1);
    if (n < 0) return -4;
    raw[n] = '\\0';

    int rows = 0, fields = 0;
    int total = sum_csv_column(raw, col_idx, scale, &rows, &fields);

    char kvb[24];
    int kvl = i32_to_dec(total, kvb);
    kv_set("csv_total", 9, kvb, kvl);

    char rep[128];
    int p = 0;
    p = put_s(rep, p, "rows="); p = put_d(rep, p, rows);
    p = put_s(rep, p, " fields="); p = put_d(rep, p, fields);
    p = put_s(rep, p, " total="); p = put_d(rep, p, total);
    p = put_s(rep, p, "\\n");
    fs_write("out/csv.sum", 11, rep, p);
    return total;
}

int csv_count_rows(int min_fields) {
    char raw[512];
    int n = fs_read("in/table.csv", 12, raw, (int)sizeof(raw) - 1);
    if (n < 0) return -1;
    raw[n] = '\\0';
    int rows = 0, fields = 0;
    sum_csv_column(raw, 0, 1, &rows, &fields);
    int ok = fields >= min_fields ? 1 : 0;
    kv_set("csv_ok", 6, ok ? "yes" : "no", ok ? 3 : 2);
    char out[64];
    int p = 0;
    p = put_s(out, p, "rows="); p = put_d(out, p, rows);
    p = put_s(out, p, " ok="); p = put_d(out, p, ok);
    p = put_s(out, p, "\\n");
    fs_write("out/csv.cnt", 11, out, p);
    return rows * 10 + ok;
}

int csv_header_check(int expected_cols) {
    char buf[128];
    int n = kv_get("hdr_hint", 8, buf, (int)sizeof(buf) - 1);
    int h = n > 0 ? parse_dec(buf, n) : 0;
    return h == expected_cols ? 1 : 0;
}
`,
    pairs: [
      {
        pairId: 'w55-wasm-csv-p1',
        kind: 'present-vs-missing-early',
        fmt: 'compact-ir',
        a: {
          entry: 'csv_sum_col',
          args: [1],
          initialWorld: {
            env: {COL_SCALE: '2'},
            kv: {},
            fs: {'in/table.csv': '"a,1",15,ok\n"b,2",25,ok\n'},
          },
        },
        b: {
          entry: 'csv_sum_col',
          args: [1],
          initialWorld: {
            env: {COL_SCALE: '2'},
            kv: {},
            fs: {'in/other.txt': 'noop\n'},
          },
        },
      },
      {
        pairId: 'w55-wasm-csv-p2',
        kind: 'scale-and-col-divergence',
        fmt: 'compact-ir',
        a: {
          entry: 'csv_sum_col',
          args: [1],
          initialWorld: {
            env: {COL_SCALE: '3'},
            kv: {},
            fs: {'in/table.csv': 'x,10,4\ny,20,6\n'},
          },
        },
        b: {
          entry: 'csv_sum_col',
          args: [2],
          initialWorld: {
            env: {COL_SCALE: '1'},
            kv: {},
            fs: {'in/table.csv': 'x,10,4\ny,20,6\n'},
          },
        },
      },
      {
        pairId: 'w55-wasm-csv-p3',
        kind: 'second-export-count-rows',
        fmt: 'flat-wat',
        a: {
          entry: 'csv_count_rows',
          args: [5],
          initialWorld: {
            env: {},
            kv: {},
            fs: {'in/table.csv': 'k1,1,2\nk2,3,4\n'},
          },
        },
        b: {
          entry: 'csv_count_rows',
          args: [9],
          initialWorld: {
            env: {},
            kv: {},
            fs: {'in/table.csv': 'k1,1,2\nk2,3,4\n'},
          },
        },
      },
    ],
  },

  // ---- Train 3: LoupVaillant/Monocypher (BSD-2-Clause) ----
  {
    repo: 'LoupVaillant/Monocypher',
    slug: 'LoupVaillant__Monocypher',
    split: 'train',
    family: 'w55-wasm-monocypher-poly1305',
    category: 'monocypher-mac-multifunc-lazy',
    cFiles: ['src/monocypher.c'],
    includeDirs: ['src'],
    ossFiles: ['src/monocypher.c', 'src/monocypher.h'],
    exports: ['mac_sign_file', 'mac_verify_tag', 'mac_key_len'],
    wrapperC: `
#include "monocypher.h"

__attribute__((noinline))
static void derive_key32(const char *seed, int slen, uint8_t key[32]) {
    for (int i = 0; i < 32; i++) {
        uint8_t b = slen > 0 ? (uint8_t)seed[i % slen] : (uint8_t)0x5a;
        key[i] = (uint8_t)(b ^ (uint8_t)(i * 13 + 7));
    }
}

__attribute__((noinline))
static int compute_poly_hex(const char *seed, int slen, const char *msg, int mlen, char hex_out[33]) {
    uint8_t key[32];
    uint8_t mac[16];
    derive_key32(seed, slen, key);
    crypto_poly1305(mac, (const uint8_t *)msg, (size_t)mlen, key);
    bytes_to_hex(mac, 16, hex_out, 33);
    return (int)mac[0] + (int)mac[15];
}

int mac_sign_file(int tag_bytes) {
    /* Turn 1 EARLY host imports: env key seed + payload file read */
    char seed[64];
    int slen = env_get("MAC_SEED", 8, seed, (int)sizeof(seed) - 1);
    if (slen <= 0) {
        kv_set("mac_err", 7, "no_seed", 7);
        return -1;
    }
    seed[slen] = '\\0';

    char msg[256];
    int mlen = fs_read("in/payload.txt", 14, msg, (int)sizeof(msg) - 1);
    if (mlen < 0) return -2;
    msg[mlen] = '\\0';

    char hex[33];
    int sig = compute_poly_hex(seed, slen, msg, mlen, hex);
    int out_chars = (tag_bytes > 0 && tag_bytes <= 16) ? (tag_bytes * 2) : 16;

    /* Mid-execution KV write + FS write */
    kv_set("mac_tag", 7, hex, out_chars);
    char rep[96];
    int p = 0;
    p = put_s(rep, p, "tag=");
    for (int i = 0; i < out_chars; i++) rep[p++] = hex[i];
    p = put_s(rep, p, " sig="); p = put_d(rep, p, sig);
    p = put_s(rep, p, "\\n");
    fs_write("out/mac.sig", 11, rep, p);
    return sig;
}

int mac_verify_tag(int prefix_chars) {
    char seed[64];
    int slen = env_get("MAC_SEED", 8, seed, (int)sizeof(seed) - 1);
    if (slen <= 0) return -1;
    char expected[40];
    int elen = kv_get("expected_mac", 12, expected, (int)sizeof(expected) - 1);
    if (elen <= 0) return -2;
    char msg[256];
    int mlen = fs_read("in/payload.txt", 14, msg, (int)sizeof(msg) - 1);
    if (mlen < 0) return -3;

    char hex[33];
    compute_poly_hex(seed, slen, msg, mlen, hex);
    int n = prefix_chars < elen ? prefix_chars : elen;
    if (n > 32) n = 32;
    int match = (memcmp(hex, expected, (size_t)n) == 0) ? 1 : 0;
    kv_set("mac_valid", 9, match ? "1" : "0", 1);
    fs_write("out/verify.txt", 14, match ? "valid\\n" : "invalid\\n", match ? 6 : 8);
    return match;
}

int mac_key_len(int pad) {
    char s[32];
    int n = env_get("MAC_SEED", 8, s, (int)sizeof(s) - 1);
    return (n > 0 ? n : 0) + pad;
}
`,
    pairs: [
      {
        pairId: 'w55-wasm-mono-p1',
        kind: 'seed-present-vs-missing-early',
        fmt: 'compact-ir',
        a: {
          entry: 'mac_sign_file',
          args: [8],
          initialWorld: {
            env: {MAC_SEED: 'k_alpha_9'},
            kv: {},
            fs: {'in/payload.txt': 'transfer:420'},
          },
        },
        b: {
          entry: 'mac_sign_file',
          args: [8],
          initialWorld: {
            env: {},
            kv: {},
            fs: {'in/payload.txt': 'transfer:420'},
          },
        },
      },
      {
        pairId: 'w55-wasm-mono-p2',
        kind: 'different-payload-tags',
        fmt: 'compact-ir',
        a: {
          entry: 'mac_sign_file',
          args: [6],
          initialWorld: {
            env: {MAC_SEED: 'key-prod-1'},
            kv: {},
            fs: {'in/payload.txt': 'order=100'},
          },
        },
        b: {
          entry: 'mac_sign_file',
          args: [6],
          initialWorld: {
            env: {MAC_SEED: 'key-prod-1'},
            kv: {},
            fs: {'in/payload.txt': 'order=999'},
          },
        },
      },
      {
        pairId: 'w55-wasm-mono-p3',
        kind: 'second-export-verify-mismatch-vs-match',
        fmt: 'flat-wat',
        a: {
          entry: 'mac_verify_tag',
          args: [8],
          initialWorld: {
            env: {MAC_SEED: 'v_seed'},
            kv: {expected_mac: '00000000'},
            fs: {'in/payload.txt': 'hello-mac'},
          },
        },
        b: {
          entry: 'mac_verify_tag',
          args: [8],
          initialWorld: {
            env: {},
            kv: {expected_mac: '00000000'},
            fs: {'in/payload.txt': 'hello-mac'},
          },
        },
      },
    ],
  },

  // ---- Train 4: MightyPork/TinyFrame (MIT) ----
  {
    repo: 'MightyPork/TinyFrame',
    slug: 'MightyPork__TinyFrame',
    split: 'train',
    family: 'w55-wasm-tinyframe-serial',
    category: 'tinyframe-multifunc-lazy',
    cFiles: ['TinyFrame.c'],
    ossFiles: ['TinyFrame.c', 'TinyFrame.h'],
    extraHeaders: {'TF_Config.h': TINYFRAME_CONFIG_H},
    exports: ['frame_roundtrip', 'frame_corrupt_check', 'frame_type_tag'],
    wrapperC: `
#include "TinyFrame.h"

static uint8_t g_wire[256];
static uint32_t g_wire_len = 0;
static int g_rx_count = 0;
static int g_rx_type = 0;
static int g_rx_len = 0;
static uint8_t g_rx_first = 0;
static int g_corrupt_idx = -1;

void TF_WriteImpl(TinyFrame *tf, const uint8_t *buff, uint32_t len) {
    (void)tf;
    if (len > sizeof(g_wire)) len = sizeof(g_wire);
    memcpy(g_wire, buff, len);
    g_wire_len = len;
}

static TF_Result rx_listener(TinyFrame *tf, TF_Msg *msg) {
    (void)tf;
    g_rx_count++;
    g_rx_type = (int)msg->type;
    g_rx_len = (int)msg->len;
    g_rx_first = (msg->len > 0 && msg->data) ? msg->data[0] : 0;
    return TF_STAY;
}

__attribute__((noinline))
static int run_tf_loopback(int msg_type, const char *payload, int plen, int corrupt_pos) {
    g_wire_len = 0;
    g_rx_count = 0;
    g_rx_type = 0;
    g_rx_len = 0;
    g_rx_first = 0;
    g_corrupt_idx = corrupt_pos;

    TinyFrame *tf = TF_Init(TF_MASTER);
    TF_AddGenericListener(tf, rx_listener);
    TF_Msg msg;
    TF_ClearMsg(&msg);
    msg.type = (TF_TYPE)msg_type;
    msg.data = (const uint8_t *)payload;
    msg.len = (TF_LEN)plen;
    TF_Send(tf, &msg);

    if (corrupt_pos >= 0 && (uint32_t)corrupt_pos < g_wire_len) {
        g_wire[corrupt_pos] ^= 0x55u;
    }
    TF_Accept(tf, g_wire, g_wire_len);
    TF_DeInit(tf);
    return g_rx_count;
}

int frame_roundtrip(int msg_type) {
    /* Turn 1 EARLY host imports */
    if (fs_exists("locks/uart.busy", 15) > 0) {
        kv_set("uart_state", 10, "busy", 4);
        return -5;
    }
    char body[128];
    int blen = fs_read("in/frame.txt", 12, body, (int)sizeof(body) - 1);
    if (blen < 0) return -2;
    body[blen] = '\\0';

    int rx = run_tf_loopback(msg_type, body, blen, -1);

    char hex[64];
    int hlen = bytes_to_hex(g_wire, g_wire_len > 12 ? 12 : (int)g_wire_len, hex, (int)sizeof(hex));
    kv_set("wire_head", 9, hex, hlen);

    char rep[128];
    int p = 0;
    p = put_s(rep, p, "rx="); p = put_d(rep, p, rx);
    p = put_s(rep, p, " wlen="); p = put_d(rep, p, (int)g_wire_len);
    p = put_s(rep, p, " type="); p = put_d(rep, p, g_rx_type);
    p = put_s(rep, p, " plen="); p = put_d(rep, p, g_rx_len);
    p = put_s(rep, p, "\\n");
    fs_write("out/frame.log", 13, rep, p);
    return (int)g_wire_len * 10 + rx;
}

int frame_corrupt_check(int corrupt_idx) {
    char t_s[16];
    int tl = env_get("FRAME_TYPE", 10, t_s, (int)sizeof(t_s) - 1);
    int mtype = tl > 0 ? parse_dec(t_s, tl) : 34;

    char body[128];
    int blen = fs_read("in/frame.txt", 12, body, (int)sizeof(body) - 1);
    if (blen < 0) return -2;
    body[blen] = '\\0';

    int rx = run_tf_loopback(mtype, body, blen, corrupt_idx);
    kv_set("rx_accepted", 11, rx > 0 ? "1" : "0", 1);
    fs_write("out/chk.txt", 11, rx > 0 ? "accepted\\n" : "rejected\\n", 9);
    return rx * 100 + (int)g_wire_len;
}

int frame_type_tag(int t) {
    char buf[16];
    int n = i32_to_dec(t, buf);
    kv_set("last_type", 9, buf, n);
    return t & 0xff;
}
`,
    pairs: [
      {
        pairId: 'w55-wasm-tf-p1',
        kind: 'busy-lock-vs-roundtrip',
        fmt: 'compact-ir',
        a: {
          entry: 'frame_roundtrip',
          args: [0x22],
          initialWorld: {
            env: {},
            kv: {},
            fs: {'in/frame.txt': 'PING-42'},
          },
        },
        b: {
          entry: 'frame_roundtrip',
          args: [0x22],
          initialWorld: {
            env: {},
            kv: {},
            fs: {'locks/uart.busy': '1\n', 'in/frame.txt': 'PING-42'},
          },
        },
      },
      {
        pairId: 'w55-wasm-tf-p2',
        kind: 'different-type-and-payload',
        fmt: 'compact-ir',
        a: {
          entry: 'frame_roundtrip',
          args: [0x11],
          initialWorld: {
            env: {},
            kv: {},
            fs: {'in/frame.txt': 'AB'},
          },
        },
        b: {
          entry: 'frame_roundtrip',
          args: [0x33],
          initialWorld: {
            env: {},
            kv: {},
            fs: {'in/frame.txt': 'HELLO-TF'},
          },
        },
      },
      {
        pairId: 'w55-wasm-tf-p3',
        kind: 'second-export-valid-vs-corrupted-checksum',
        fmt: 'flat-wat',
        a: {
          entry: 'frame_corrupt_check',
          args: [-1],
          initialWorld: {
            env: {FRAME_TYPE: '25'},
            kv: {},
            fs: {'in/frame.txt': 'DATA-OK'},
          },
        },
        b: {
          entry: 'frame_corrupt_check',
          args: [6],
          initialWorld: {
            env: {FRAME_TYPE: '25'},
            kv: {},
            fs: {'in/frame.txt': 'DATA-OK'},
          },
        },
      },
    ],
  },

  // ---- Eval 5: clibs/flag (MIT) ----
  {
    repo: 'clibs/flag',
    slug: 'clibs__flag',
    split: 'eval',
    family: 'w55-wasm-clibs-flag-lazy',
    category: 'clibs-flag-multifunc-lazy',
    cFiles: ['flag.c'],
    ossFiles: ['flag.c', 'flag.h'],
    exports: ['cli_flag_eval', 'cli_flag_strict_count', 'cli_mode_hint'],
    wrapperC: `
#include "flag.h"

__attribute__((noinline))
static int split_argv_line(char *buf, const char **argv_out, int max_args) {
    int argc = 0;
    char *p = buf;
    while (*p && argc < max_args) {
        while (*p == ' ' || *p == '\\t' || *p == '\\n' || *p == '\\r') p++;
        if (!*p) break;
        argv_out[argc++] = p;
        while (*p && *p != ' ' && *p != '\\t' && *p != '\\n' && *p != '\\r') p++;
        if (*p) *p++ = '\\0';
    }
    return argc;
}

__attribute__((noinline))
static int run_flagset(char *line, int *workers_out, int *strict_out, int *tag_len_out, int *pos_args_out) {
    const char *args[16];
    int argc = split_argv_line(line, args, 16);
    int workers = 2;
    bool strict = false;
    const char *env_name = "dev";

    flagset_t *fs = flagset_new();
    flagset_int(fs, &workers, "workers", "Worker count");
    flagset_bool(fs, &strict, "strict", "Strict mode");
    flagset_string(fs, &env_name, "env", "Environment");
    flag_error err = flagset_parse(fs, argc, args);
    *workers_out = workers;
    *strict_out = strict ? 1 : 0;
    *tag_len_out = env_name ? (int)strlen(env_name) : 0;
    *pos_args_out = fs->argc;
    flagset_free(fs);
    return (int)err;
}

int cli_flag_eval(int min_workers) {
    /* Turn 1 EARLY host imports: check lockfile & read cmdline before lifting flag.c! */
    if (fs_exists("locks/cli.lock", 14) > 0) {
        kv_set("cli_state", 9, "locked", 6);
        return -9;
    }
    char ovr[16];
    int ol = env_get("MIN_WORKERS", 11, ovr, (int)sizeof(ovr) - 1);
    if (ol > 0) min_workers = parse_dec(ovr, ol);

    char raw[256];
    int n = fs_read("in/cmd.args", 11, raw, (int)sizeof(raw) - 1);
    if (n < 0) return -2;
    raw[n] = '\\0';

    int workers = 0, strict = 0, tlen = 0, pos = 0;
    int err = run_flagset(raw, &workers, &strict, &tlen, &pos);
    if (err != FLAG_OK) {
        kv_set("cli_err", 7, "parse", 5);
        fs_write("out/cli.err", 11, "parse_err\\n", 10);
        return -10 - err;
    }

    int ok = (workers >= min_workers) ? 1 : 0;
    kv_set("cli_ok", 6, ok ? "pass" : "fail", 4);
    char out[96];
    int p = 0;
    p = put_s(out, p, "ok="); p = put_d(out, p, ok);
    p = put_s(out, p, " workers="); p = put_d(out, p, workers);
    p = put_s(out, p, " strict="); p = put_d(out, p, strict);
    p = put_s(out, p, " pos="); p = put_d(out, p, pos);
    p = put_s(out, p, "\\n");
    fs_write("out/cli.out", 11, out, p);
    return ok * 100 + workers * 10 + strict * 5 + pos;
}

int cli_flag_strict_count(int base_bonus) {
    char raw[256];
    int n = fs_read("in/cmd.args", 11, raw, (int)sizeof(raw) - 1);
    if (n < 0) return -2;
    raw[n] = '\\0';
    int workers = 0, strict = 0, tlen = 0, pos = 0;
    int err = run_flagset(raw, &workers, &strict, &tlen, &pos);
    int score = (err == FLAG_OK) ? (base_bonus + workers + tlen + strict * 20) : -err;
    char kvb[24];
    int kvl = i32_to_dec(score, kvb);
    kv_set("flag_score", 10, kvb, kvl);
    char out[64];
    int p = 0;
    p = put_s(out, p, "score="); p = put_d(out, p, score);
    p = put_s(out, p, " err="); p = put_d(out, p, err);
    p = put_s(out, p, "\\n");
    fs_write("out/score.txt", 13, out, p);
    return score;
}

int cli_mode_hint(int def_val) {
    char b[16];
    int n = kv_get("cli_hint", 8, b, (int)sizeof(b) - 1);
    return n > 0 ? parse_dec(b, n) : def_val;
}
`,
    pairs: [
      {
        pairId: 'w55-wasm-flag-p1',
        kind: 'lock-vs-parse-pass',
        fmt: 'compact-ir',
        a: {
          entry: 'cli_flag_eval',
          args: [3],
          initialWorld: {
            env: {},
            kv: {},
            fs: {'in/cmd.args': '-workers 4 -strict -env prod target1 target2'},
          },
        },
        b: {
          entry: 'cli_flag_eval',
          args: [3],
          initialWorld: {
            env: {},
            kv: {},
            fs: {'locks/cli.lock': 'busy\n', 'in/cmd.args': '-workers 4 -strict -env prod target1 target2'},
          },
        },
      },
      {
        pairId: 'w55-wasm-flag-p2',
        kind: 'env-min-workers-pass-vs-undefined-flag',
        fmt: 'compact-ir',
        a: {
          entry: 'cli_flag_eval',
          args: [2],
          initialWorld: {
            env: {MIN_WORKERS: '3'},
            kv: {},
            fs: {'in/cmd.args': '-workers 5 -env staging jobA'},
          },
        },
        b: {
          entry: 'cli_flag_eval',
          args: [2],
          initialWorld: {
            env: {MIN_WORKERS: '3'},
            kv: {},
            fs: {'in/cmd.args': '-unknown 9 -env staging'},
          },
        },
      },
      {
        pairId: 'w55-wasm-flag-p3',
        kind: 'second-export-strict-vs-non-strict',
        fmt: 'flat-wat',
        a: {
          entry: 'cli_flag_strict_count',
          args: [10],
          initialWorld: {
            env: {},
            kv: {},
            fs: {'in/cmd.args': '-workers 6 -strict -env prod'},
          },
        },
        b: {
          entry: 'cli_flag_strict_count',
          args: [10],
          initialWorld: {
            env: {},
            kv: {},
            fs: {'in/cmd.args': '-workers 2 -env dev'},
          },
        },
      },
    ],
  },
];

async function main() {
  const shimDir = join(BUILD_ROOT, '_shims');
  rmSync(BUILD_ROOT, {recursive: true, force: true});
  writeFreestandingShims(shimDir);

  const rows = [];
  const errors = [];

  try {
    for (const entry of CATALOG) {
      let compiled;
      try {
        compiled = compileOssToWasm(entry, shimDir);
        process.stderr.write(
          `[wave55-wasm] compiled ${entry.repo} (${compiled.license}): ` +
          `${compiled.wat.length} WAT chars, ${compiled.funcCount} funcs, exports=${entry.exports.join(',')}\n`,
        );
      } catch (err) {
        const msg = String(err?.stderr?.toString?.() || err?.message || err).slice(0, 600);
        process.stderr.write(`[wave55-wasm] COMPILE FAIL ${entry.repo}: ${msg}\n`);
        errors.push({repo: entry.repo, error: msg});
        continue;
      }

      const verified = compileAndVerifyWasmFormats(compiled.wat);

      for (const pair of entry.pairs) {
        const fmt = pair.fmt;
        const pairId = pair.pairId;
        const pairOut = [];
        const sigs = [];
        let failed = false;

        for (const [role, spec] of [['a', pair.a], ['b', pair.b]]) {
          const id = `${pairId}${role}`;
          const feats = [
            'wasm',
            'real-oss',
            'real-io',
            'bridge-rl',
            'stateful-world',
            'opsd-mechanistic-trace',
            'wasm-lazy-lift',
            'wasm-multi-func',
            'wasm-multi-export',
            'wasm-linear-memory',
            `wasm-format-${fmt}`,
            entry.category,
          ];
          const baseMeta = {
            wave: WAVE_NAME,
            track: TRACK_NAME,
            realOss: true,
            realIo: true,
            oss_repo: entry.repo,
            oss_url: `https://github.com/${entry.repo}`,
            oss_ref: 'HEAD',
            oss_commit: compiled.commit,
            oss_license: compiled.license,
            oss_files: compiled.ossFiles,
            wasm_exports: entry.exports,
            wasm_func_count: compiled.funcCount,
            compiled_from: 'zig-cc-wasm32-Oz-gc',
            category: entry.category,
            format: fmt,
            wasmFormat: fmt,
            pairId,
            pair_id: pairId,
            pairRole: role,
            pairKind: pair.kind,
            split: entry.split,
            tier: 4,
            features: feats,
          };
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
            metadata: baseMeta,
          };
          try {
            const withTrace = await exportWasmExample(taskInput, {
              traceFormat: 'compact',
              reasoningChannel: 'thinking',
            });
            const exported = await exportWasmExample(taskInput, {
              traceFormat: 'actions-only',
              reasoningChannel: 'thinking',
            });
            if (!exported.metadata?.v8Verified2x || !exported.metadata?.traceAudit?.replayVerified) {
              throw new Error(`Verification flags missing on ${id}`);
            }

            const calls = exported.task?.fixture?.calls || [];
            const fsReadCount = calls.filter(c => c.operation === 'fs.readText').length;
            const fsWriteCount = calls.filter(c => c.operation === 'fs.writeText').length;
            const envReadCount = calls.filter(c => c.operation === 'env.get').length;
            const kvCallCount = calls.filter(c => c.operation === 'kv.get' || c.operation === 'kv.set').length;
            const lastMsg = exported.messages[exported.messages.length - 1];
            const lastText = Array.isArray(lastMsg.content)
              ? lastMsg.content.find(p => p.type === 'text')?.text ?? ''
              : String(lastMsg.content ?? '');

            const semanticTrace = extractThinkingTrace(withTrace.messages);
            const mechTrace = buildLazyWasmMechanisticTrace({
              repo: entry.repo,
              entry: spec.entry,
              allExports: entry.exports,
              funcCount: compiled.funcCount,
              args: spec.args,
              fmt,
              semanticTrace,
              calls,
              memDiffBytes: Number(exported.metadata?.memoryDiffBytes ?? 0),
              lastText,
            });

            exported.language = 'wasm';
            exported.mechanistic_trace = mechTrace;
            exported.split = entry.split;
            exported.split_component = `w55::${TRACK_NAME}::${entry.repo.toLowerCase()}`;
            exported.pairId = pairId;
            exported.pair_id = pairId;
            exported.pairRole = role;
            exported.wave = WAVE_NAME;
            exported.track = TRACK_NAME;
            exported.tier = 4;
            exported.features = feats;
            exported.metadata = {
              ...exported.metadata,
              ...baseMeta,
              httpCallCount: 0,
              fsReadCount,
              fsWriteCount,
              fsDeleteCount: 0,
              envReadCount,
              kvCallCount,
              hasRealSideEffects: calls.length > 0,
            };
            exported.task.pairId = pairId;
            exported.task.metadata = {
              ...(exported.task.metadata || {}),
              oss_repo: entry.repo,
              oss_url: `https://github.com/${entry.repo}`,
              oss_ref: 'HEAD',
              oss_commit: compiled.commit,
              oss_license: compiled.license,
              oss_files: compiled.ossFiles,
              wasm_exports: entry.exports,
              wasm_func_count: compiled.funcCount,
              realOss: true,
              realIo: true,
              pairId,
              pair_id: pairId,
              pairRole: role,
              wave: WAVE_NAME,
              track: TRACK_NAME,
              split: entry.split,
              tier: 4,
            };
            exported.taskHash = sha256(exported.task);

            sigs.push(sha256({lastText, calls}));
            pairOut.push(exported);
          } catch (err) {
            const msg = String(err?.message || err).slice(0, 500);
            process.stderr.write(`[wave55-wasm] EXPORT FAIL ${pairId} (${id}): ${msg}\n`);
            errors.push({repo: entry.repo, pairId, id, error: msg});
            failed = true;
            break;
          }
        }
        if (!failed && pairOut.length === 2) {
          if (sigs[0] === sigs[1]) {
            errors.push({repo: entry.repo, pairId, error: 'non-divergent'});
          } else {
            rows.push(...pairOut);
            process.stderr.write(`[wave55-wasm] OK pair ${pairId} (${entry.repo}, ${fmt})\n`);
          }
        }
      }
    }

    mkdirSync(dirname(OUT_SHARD), {recursive: true});
    writeFileSync(OUT_SHARD, rows.map(r => JSON.stringify(r)).join('\n') + (rows.length ? '\n' : ''), 'utf8');
    process.stderr.write(`[wave55-wasm] DONE rows=${rows.length} errors=${errors.length} -> ${OUT_SHARD}\n`);
    if (errors.length) {
      for (const e of errors) process.stderr.write(`  ERR: ${JSON.stringify(e)}\n`);
      process.exitCode = 1;
    }
  } finally {
    rmSync(BUILD_ROOT, {recursive: true, force: true});
  }
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
