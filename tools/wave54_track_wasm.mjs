#!/usr/bin/env node
/**
 * Wave 54 — Track 3 (`wasm_hard_bridge`): Real-OSS C -> LLVM `wasm32-freestanding`
 * + `wasm2wat` Disassembly, Linear Memory, Multiple Exports, & WAT Lift-First Execution.
 *
 * 5 brand-new disjoint permissive-licensed GitHub OSS C repos x 6 tasks (3 divergent pairs) = 30 rows:
 *   Train (4 repos, 24 rows):
 *     1. willemt/arrayqueue (BSD-2-Clause) - circular resizing array queue in linear memory
 *     2. willemt/skiplist   (BSD-2-Clause) - multi-level forward-pointer skiplist with seeded PRNG
 *     3. willemt/raft       (BSD-2-Clause) - Raft replicated log ring buffer with snapshot compaction
 *     4. tidwall/pogocache  (MIT)          - byte buffer + uvarint/varint binary frame encoder
 *   Eval (1 repo, 6 rows):
 *     5. camgunz/cmp        (MIT)          - MessagePack binary encoder & roundtrip decoder
 *
 * Each compiled `.wasm` module exposes MULTIPLE exports (2 per module) and uses linear memory
 * + stateful host imports (`env_get`, `kv_get`, `kv_set`, `fs_read`, `fs_write`, `fs_exists`).
 * Format mix: 20 `compact-ir` + 10 `flat-wat` (exact 2:1 ratio across both train and eval).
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
const WAVE_NAME = 'wave54-hard-c-bash-wasm-compressed';
const TRACK_NAME = 'wasm_hard_bridge';
const OUT_SHARD = resolve(REPO, `runs/${WAVE_NAME}/shards/wasm.jsonl`);
const CLONE_ROOT = '/tmp/wave54_oss_repos/wasm';
const BUILD_ROOT = '/tmp/wave54_wasm_build';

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
    while (i < n && (s[i] == ' ' || s[i] == '\\n' || s[i] == '\\r' || s[i] == '\\t')) i++;
    if (i < n && s[i] == '-') { neg = 1; i++; }
    for (; i < n; i++) {
        if (s[i] < '0' || s[i] > '9') break;
        v = v * 10 + (s[i] - '0');
    }
    return neg ? -v : v;
}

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

static int put_s(char *dst, int pos, const char *s) {
    while (*s) dst[pos++] = *s++;
    dst[pos] = '\\0';
    return pos;
}

static int put_d(char *dst, int pos, int v) {
    return pos + i32_to_dec(v, dst + pos);
}
`;

function writeFreestandingShims(shimDir) {
  mkdirSync(shimDir, {recursive: true});

  writeFileSync(join(shimDir, '_w54_mem.h'), `
#ifndef _W54_MEM_H
#define _W54_MEM_H
#include <stddef.h>
static unsigned char _w54_heap[24576];
static size_t _w54_off = 0;
static inline void *malloc(size_t n) {
    if (n == 0) n = 8;
    n = (n + 7u) & ~7u;
    if (_w54_off + n > sizeof(_w54_heap)) return NULL;
    void *p = &_w54_heap[_w54_off];
    _w54_off += n;
    return p;
}
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'string.h'), `
#ifndef _W54_STRING_H
#define _W54_STRING_H
#include <stddef.h>
#include <stdint.h>
#include <_w54_mem.h>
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
static inline char *strchr(const char *s, int c) {
    while (*s) { if (*s == (char)c) return (char *)s; s++; }
    return c == 0 ? (char *)s : NULL;
}
static inline char *strstr(const char *h, const char *n) {
    size_t nl = strlen(n);
    if (!nl) return (char *)h;
    for (; *h; h++) if (strncmp(h, n, nl) == 0) return (char *)h;
    return NULL;
}
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'strings.h'), `#ifndef _W54_STRINGS_H\n#define _W54_STRINGS_H\n#include <string.h>\n#endif\n`, 'utf8');

  writeFileSync(join(shimDir, 'stdlib.h'), `
#ifndef _W54_STDLIB_H
#define _W54_STDLIB_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <_w54_mem.h>
#define EXIT_FAILURE 1
#define EXIT_SUCCESS 0
#define RAND_MAX 0x7fff
static uint32_t _w54_rng_state = 1337u;
static inline void srand(unsigned int seed) { _w54_rng_state = seed ? seed : 1u; }
static inline int rand(void) {
    _w54_rng_state = _w54_rng_state * 1103515245u + 12345u;
    return (int)((_w54_rng_state >> 16) & 0x7fffu);
}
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
static inline long long strtoll(const char *s, char **e, int b) {
    if (b == 0) b = 10; long long v = 0; int neg = 0;
    while (*s == ' ') s++;
    if (*s == '-') { neg = 1; s++; }
    while (*s >= '0' && *s <= '9') { v = v * b + (*s - '0'); s++; }
    if (e) *e = (char *)s;
    return neg ? -v : v;
}
static inline unsigned long long strtoull(const char *s, char **e, int b) {
    return (unsigned long long)strtoll(s, e, b);
}
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'stdio.h'), `
#ifndef _W54_STDIO_H
#define _W54_STDIO_H
#include <stddef.h>
#include <stdint.h>
#include <stdarg.h>
typedef struct _w54_file { int dummy; } FILE;
#define EOF (-1)
static FILE _w54_stderr_obj = {2};
static FILE _w54_stdout_obj = {1};
#define stderr (&_w54_stderr_obj)
#define stdout (&_w54_stdout_obj)
static inline int printf(const char *fmt, ...) { (void)fmt; return 0; }
static inline int fprintf(FILE *f, const char *fmt, ...) { (void)f; (void)fmt; return 0; }
static inline int vsnprintf(char *buf, size_t cap, const char *fmt, va_list ap) {
    size_t pos = 0;
    for (const char *p = fmt; *p; p++) {
        if (*p != '%') { if (pos + 1 < cap) buf[pos] = *p; pos++; continue; }
        p++;
        while (*p == '.' || (*p >= '0' && *p <= '9') || *p == 'l') p++;
        if (*p == 'd' || *p == 'u' || *p == 'x') {
            int base = (*p == 'x') ? 16 : 10;
            unsigned int u; int neg = 0;
            if (*p == 'd') { int v = va_arg(ap, int); if (v < 0) { neg = 1; u = (unsigned int)(-v); } else u = (unsigned int)v; }
            else u = va_arg(ap, unsigned int);
            char tmp[24]; int tn = 0;
            if (u == 0) tmp[tn++] = '0';
            while (u > 0) { unsigned int rem = u % (unsigned int)base; tmp[tn++] = (char)(rem < 10 ? ('0' + rem) : ('a' + rem - 10)); u /= (unsigned int)base; }
            if (neg) { if (pos + 1 < cap) buf[pos] = '-'; pos++; }
            for (int k = tn - 1; k >= 0; k--) { if (pos + 1 < cap) buf[pos] = tmp[k]; pos++; }
        } else if (*p == 's') {
            const char *s = va_arg(ap, const char *);
            if (!s) s = "";
            while (*s) { if (pos + 1 < cap) buf[pos] = *s; pos++; s++; }
        }
    }
    if (cap > 0) buf[pos < cap ? pos : cap - 1] = '\\0';
    return (int)pos;
}
static inline int snprintf(char *buf, size_t n, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); int r = vsnprintf(buf, n, fmt, ap); va_end(ap); return r;
}
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'assert.h'), '#ifndef _W54_ASSERT_H\n#define _W54_ASSERT_H\n#define assert(x) ((void)0)\n#endif\n', 'utf8');
  writeFileSync(join(shimDir, 'xmalloc.h'), `
#ifndef _W54_XMALLOC_H
#define _W54_XMALLOC_H
#include <stdlib.h>
static inline void *xmalloc(size_t n) { return malloc(n); }
static inline void *xrealloc(void *p, size_t n) { return realloc(p, n); }
static inline void xfree(void *p) { free(p); }
#endif
`, 'utf8');
  writeFileSync(join(shimDir, 'util.h'), '#ifndef _W54_UTIL_H\n#define _W54_UTIL_H\n#include <stdint.h>\n#include <stddef.h>\n#endif\n', 'utf8');
  writeFileSync(join(shimDir, 'sched.h'), '#ifndef _W54_SCHED_H\n#define _W54_SCHED_H\ntypedef long ssize_t;\n#endif\n', 'utf8');
  writeFileSync(join(shimDir, 'ctype.h'), '#ifndef _W54_CTYPE_H\n#define _W54_CTYPE_H\nstatic inline int tolower(int c){return (c>=\'A\'&&c<=\'Z\')?c+32:c;}\nstatic inline int toupper(int c){return (c>=\'a\'&&c<=\'z\')?c-32:c;}\nstatic inline int isdigit(int c){return c>=\'0\'&&c<=\'9\';}\nstatic inline int isspace(int c){return c==\' \'||c==\'\\t\'||c==\'\\n\'||c==\'\\r\';}\n#endif\n', 'utf8');
  writeFileSync(join(shimDir, 'errno.h'), '#ifndef _W54_ERRNO_H\n#define _W54_ERRNO_H\nstatic int _w54_errno = 0;\n#define errno (_w54_errno)\n#define EINTR 4\n#define EAGAIN 11\n#endif\n', 'utf8');
  writeFileSync(join(shimDir, 'unistd.h'), '#ifndef _W54_UNISTD_H\n#define _W54_UNISTD_H\n#include <stddef.h>\n#include <sched.h>\nstatic inline ssize_t read(int fd, void *b, size_t n){(void)fd;(void)b;(void)n;return -1;}\nstatic inline ssize_t write(int fd, const void *b, size_t n){(void)fd;(void)b;(void)n;return -1;}\n#endif\n', 'utf8');
}

function detectPermissiveLicense(repoDir) {
  for (const name of ['LICENSE', 'license', 'LICENSE.txt', 'LICENSE.md', 'COPYING', 'README.md']) {
    const p = join(repoDir, name);
    if (!existsSync(p)) continue;
    const head = readFileSync(p, 'utf8').slice(0, 4000).toLowerCase();
    if (head.includes('mit-0') || head.includes('public domain or mit-0')) return 'MIT-0';
    if (head.includes('cc0 1.0')) return 'CC0-1.0';
    if (head.includes('unlicense') || head.includes('released into the public domain')) return 'Unlicense';
    if (head.includes('mit license') || head.includes('permission is hereby granted, free of charge')) return 'MIT';
    if (head.includes('apache license') && head.includes('2.0')) return 'Apache-2.0';
    if (head.includes('2-clause bsd') || head.includes('two-clause bsd')) return 'BSD-2-Clause';
    if (head.includes('bsd-style license') || head.includes('redistribution and use')) {
      return head.includes('neither the name of') ? 'BSD-3-Clause' : 'BSD-2-Clause';
    }
  }
  return 'UNKNOWN';
}

function ensureRepo(repo, slug) {
  const dest = join(CLONE_ROOT, slug);
  if (!existsSync(join(dest, '.git'))) {
    mkdirSync(CLONE_ROOT, {recursive: true});
    let reused = false;
    for (const probe of ['/tmp/wave54_probe', '/tmp/wave54_probe2', '/tmp/wave54_probe3']) {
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

  const wrapPath = join(workDir, '__w54_wrap.c');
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
  return {wat, commit, license, ossFiles: entry.ossFiles || entry.cFiles};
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

function buildWasmMechanisticTrace({repo, entry, allExports, args, fmt, semanticTrace, calls, memDiffBytes, lastText}) {
  const lines = [];
  lines.push(`exec wasm entry=$${entry} exports=${JSON.stringify(allExports)} args=${JSON.stringify(args)} format=${fmt} repo=${repo}`);
  lines.push(`[WAT_LIFT_SUMMARY] lift exported fn $${entry} + linear memory buffers + env host imports before stepping`);
  if (semanticTrace) {
    const semLines = semanticTrace.split('\n').map(l => l.trim()).filter(Boolean).slice(0, 28);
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

const CATALOG = [
  // ---- Train 1: willemt/arrayqueue (BSD-2-Clause) ----
  {
    repo: 'willemt/arrayqueue',
    slug: 'willemt__arrayqueue',
    split: 'train',
    family: 'w54-wasm-arrayqueue-ring',
    category: 'arrayqueue-linear-mem',
    cFiles: ['arrayqueue.c'],
    ossFiles: ['arrayqueue.c', 'arrayqueue.h'],
    exports: ['queue_replay', 'queue_drain_audit'],
    wrapperC: `
#include "arrayqueue.h"

int queue_replay(int init_cap) {
    if (init_cap < 2) init_cap = 2;
    char raw[256];
    int n = fs_read("in/ops.txt", 10, raw, (int)sizeof(raw) - 1);
    if (n < 0) n = 0;
    raw[n] = '\\0';
    char bias_s[32];
    int blen = env_get("VAL_BIAS", 8, bias_s, (int)sizeof(bias_s) - 1);
    int bias = blen > 0 ? parse_dec(bias_s, blen) : 0;

    arrayqueue_t *q = aqueue_new((size_t)init_cap, sizeof(int));
    int polled_sum = 0, polled_cnt = 0;
    int i = 0;
    while (i < n) {
        while (i < n && (raw[i] == ' ' || raw[i] == '\\n' || raw[i] == '\\r')) i++;
        if (i >= n) break;
        char op = raw[i++];
        if (op == 'P') {
            int start = i;
            while (i < n && raw[i] != '\\n' && raw[i] != ';') i++;
            int v = parse_dec(raw + start, i - start) + bias;
            aqueue_offerensure(&q, &v);
        } else if (op == 'D') {
            int *head = (int *)aqueue_peek(q);
            if (head) { polled_sum += *head; polled_cnt++; aqueue_poll(q); }
            while (i < n && raw[i] != '\\n' && raw[i] != ';') i++;
        }
        if (i < n && (raw[i] == ';' || raw[i] == '\\n')) i++;
    }
    int *peekp = (int *)aqueue_peek(q);
    int head_val = peekp ? *peekp : -1;
    int cnt = (int)aqueue_count(q);
    int cap = (int)q->size;

    char kvb[24];
    int kvl = i32_to_dec(head_val, kvb);
    kv_set("q_head", 6, kvb, kvl);

    char out[96];
    int ol = 0;
    ol = put_s(out, ol, "c="); ol = put_d(out, ol, cnt);
    ol = put_s(out, ol, " cap="); ol = put_d(out, ol, cap);
    ol = put_s(out, ol, " h="); ol = put_d(out, ol, head_val);
    ol = put_s(out, ol, " p="); ol = put_d(out, ol, polled_cnt);
    ol = put_s(out, ol, " s="); ol = put_d(out, ol, polled_sum);
    ol = put_s(out, ol, "\\n");
    fs_write("out/queue.txt", 13, out, ol);
    return cnt * 100 + polled_sum;
}

int queue_drain_audit(int mult) {
    char raw[256];
    int n = fs_read("in/nums.txt", 11, raw, (int)sizeof(raw) - 1);
    if (n < 0) n = 0;
    raw[n] = '\\0';
    arrayqueue_t *q = aqueue_new(2, sizeof(int));
    int i = 0;
    while (i < n) {
        while (i < n && (raw[i] == ' ' || raw[i] == ',' || raw[i] == '\\n')) i++;
        if (i >= n) break;
        int st = i;
        while (i < n && raw[i] != ',' && raw[i] != '\\n' && raw[i] != ' ') i++;
        int v = parse_dec(raw + st, i - st) * mult;
        aqueue_offerensure(&q, &v);
    }
    int total = 0, idx = 1;
    while (!aqueue_is_empty(q)) {
        int *hp = (int *)aqueue_peek(q);
        total += (*hp) * idx;
        idx++;
        aqueue_poll(q);
    }
    char kvb[24];
    int kvl = i32_to_dec(total, kvb);
    kv_set("drain_wsum", 10, kvb, kvl);
    char out[96];
    int ol = 0;
    ol = put_s(out, ol, "d="); ol = put_d(out, ol, idx - 1);
    ol = put_s(out, ol, " w="); ol = put_d(out, ol, total);
    ol = put_s(out, ol, " cap="); ol = put_d(out, ol, (int)q->size);
    ol = put_s(out, ol, "\\n");
    fs_write("out/drain.txt", 13, out, ol);
    return total;
}
`,
    pairs: [
      {
        kind: 'resize-vs-wrap',
        format: 'compact-ir',
        a: {
          entry: 'queue_replay', args: [2],
          initialWorld: {env: {VAL_BIAS: '1'}, kv: {}, fs: {'in/ops.txt': 'P 10;P 20;P 30;D;P 40;P 50'}},
        },
        b: {
          entry: 'queue_replay', args: [2],
          initialWorld: {env: {VAL_BIAS: '5'}, kv: {}, fs: {'in/ops.txt': 'P 10;D;P 20;D;P 30'}},
        },
      },
      {
        kind: 'empty-poll-vs-nonempty',
        format: 'flat-wat',
        a: {
          entry: 'queue_replay', args: [4],
          initialWorld: {env: {VAL_BIAS: '0'}, kv: {}, fs: {'in/ops.txt': 'P 7;P 9;D;D;D;P 12'}},
        },
        b: {
          entry: 'queue_replay', args: [4],
          initialWorld: {env: {VAL_BIAS: '0'}, kv: {}, fs: {'in/ops.txt': 'P 7;P 9;P 12;D'}},
        },
      },
      {
        kind: 'second-export-drain',
        format: 'compact-ir',
        a: {
          entry: 'queue_drain_audit', args: [2],
          initialWorld: {env: {}, kv: {}, fs: {'in/nums.txt': '3,5,7,9'}},
        },
        b: {
          entry: 'queue_drain_audit', args: [3],
          initialWorld: {env: {}, kv: {}, fs: {'in/nums.txt': '3,5,7'}},
        },
      },
    ],
  },

  // ---- Train 2: willemt/skiplist (BSD-2-Clause) ----
  {
    repo: 'willemt/skiplist',
    slug: 'willemt__skiplist',
    split: 'train',
    family: 'w54-wasm-skiplist-levels',
    category: 'skiplist-linear-mem',
    cFiles: ['skiplist.c'],
    ossFiles: ['skiplist.c', 'skiplist.h'],
    exports: ['sl_upsert_query', 'sl_remove_audit'],
    wrapperC: `
#include "skiplist.h"

static long int_cmp(const void *a, const void *b, const void *udata) {
    (void)udata;
    long x = (long)(intptr_t)a;
    long y = (long)(intptr_t)b;
    return x - y;
}

int sl_upsert_query(int target_key) {
    char seed_s[32];
    int slen = kv_get("rng_seed", 8, seed_s, (int)sizeof(seed_s) - 1);
    srand(slen > 0 ? (unsigned int)parse_dec(seed_s, slen) : 42u);

    char raw[256];
    int n = fs_read("in/kv.txt", 9, raw, (int)sizeof(raw) - 1);
    if (n < 0) n = 0;
    raw[n] = '\\0';

    skiplist_t *sl = skiplist_new(int_cmp, NULL);
    int i = 0;
    while (i < n) {
        while (i < n && (raw[i] == ' ' || raw[i] == '\\n' || raw[i] == ';')) i++;
        if (i >= n) break;
        int ks = i;
        while (i < n && raw[i] != ':' && raw[i] != ';') i++;
        int k = parse_dec(raw + ks, i - ks);
        if (i < n && raw[i] == ':') i++;
        int vs = i;
        while (i < n && raw[i] != ';' && raw[i] != '\\n') i++;
        int v = parse_dec(raw + vs, i - vs);
        skiplist_put(sl, (void *)(intptr_t)k, (void *)(intptr_t)v);
    }
    void *found = skiplist_get(sl, (void *)(intptr_t)target_key);
    int fval = found ? (int)(intptr_t)found : -1;
    int cnt = (int)skiplist_count(sl);

    char kvb[24];
    int kvl = i32_to_dec(fval, kvb);
    kv_set("lookup_val", 10, kvb, kvl);
    char out[96];
    int ol = 0;
    ol = put_s(out, ol, "c="); ol = put_d(out, ol, cnt);
    ol = put_s(out, ol, " k="); ol = put_d(out, ol, target_key);
    ol = put_s(out, ol, " v="); ol = put_d(out, ol, fval);
    ol = put_s(out, ol, "\\n");
    fs_write("out/sl.txt", 10, out, ol);
    return cnt * 10 + (fval > 0 ? fval : 0);
}

int sl_remove_audit(int del_key) {
    char env_s[32];
    int el = env_get("SEED", 4, env_s, (int)sizeof(env_s) - 1);
    srand(el > 0 ? (unsigned int)parse_dec(env_s, el) : 7u);

    char raw[256];
    int n = fs_read("in/kv.txt", 9, raw, (int)sizeof(raw) - 1);
    if (n < 0) n = 0;
    raw[n] = '\\0';

    skiplist_t *sl = skiplist_new(int_cmp, NULL);
    int i = 0, inserted = 0;
    while (i < n) {
        while (i < n && (raw[i] == ' ' || raw[i] == '\\n' || raw[i] == ';')) i++;
        if (i >= n) break;
        int ks = i;
        while (i < n && raw[i] != ':' && raw[i] != ';') i++;
        int k = parse_dec(raw + ks, i - ks);
        if (i < n && raw[i] == ':') i++;
        int vs = i;
        while (i < n && raw[i] != ';' && raw[i] != '\\n') i++;
        int v = parse_dec(raw + vs, i - vs);
        skiplist_put(sl, (void *)(intptr_t)k, (void *)(intptr_t)v);
        inserted++;
    }
    void *removed = skiplist_remove(sl, (void *)(intptr_t)del_key);
    int rval = removed ? (int)(intptr_t)removed : -1;
    int after = (int)skiplist_count(sl);
    char kvb[24];
    int kvl = i32_to_dec(after, kvb);
    kv_set("sl_after", 8, kvb, kvl);
    char out[96];
    int ol = 0;
    ol = put_s(out, ol, "in="); ol = put_d(out, ol, inserted);
    ol = put_s(out, ol, " r="); ol = put_d(out, ol, rval);
    ol = put_s(out, ol, " a="); ol = put_d(out, ol, after);
    ol = put_s(out, ol, "\\n");
    fs_write("out/sl_del.txt", 14, out, ol);
    return after * 100 + (rval > 0 ? rval : 0);
}
`,
    pairs: [
      {
        kind: 'hit-vs-miss',
        format: 'compact-ir',
        a: {
          entry: 'sl_upsert_query', args: [20],
          initialWorld: {env: {}, kv: {rng_seed: '17'}, fs: {'in/kv.txt': '10:111;20:222;30:333;15:155'}},
        },
        b: {
          entry: 'sl_upsert_query', args: [25],
          initialWorld: {env: {}, kv: {rng_seed: '17'}, fs: {'in/kv.txt': '10:111;20:222;30:333;15:155'}},
        },
      },
      {
        kind: 'overwrite-key',
        format: 'flat-wat',
        a: {
          entry: 'sl_upsert_query', args: [10],
          initialWorld: {env: {}, kv: {rng_seed: '9'}, fs: {'in/kv.txt': '10:50;20:60;10:95'}},
        },
        b: {
          entry: 'sl_upsert_query', args: [10],
          initialWorld: {env: {}, kv: {rng_seed: '9'}, fs: {'in/kv.txt': '10:50;20:60;30:95'}},
        },
      },
      {
        kind: 'second-export-remove',
        format: 'compact-ir',
        a: {
          entry: 'sl_remove_audit', args: [20],
          initialWorld: {env: {SEED: '11'}, kv: {}, fs: {'in/kv.txt': '10:4;20:8;30:12'}},
        },
        b: {
          entry: 'sl_remove_audit', args: [99],
          initialWorld: {env: {SEED: '11'}, kv: {}, fs: {'in/kv.txt': '10:4;20:8;30:12'}},
        },
      },
    ],
  },

  // ---- Train 3: willemt/raft (`raft_log.c`, BSD-2-Clause) ----
  {
    repo: 'willemt/raft',
    slug: 'willemt__raft',
    split: 'train',
    family: 'w54-wasm-raft-log-ring',
    category: 'raft-log-linear-mem',
    cFiles: ['src/raft_log.c'],
    includeDirs: ['include'],
    ossFiles: ['src/raft_log.c', 'include/raft_log.h', 'include/raft_types.h'],
    exports: ['raft_log_replay', 'raft_snapshot_compact'],
    wrapperC: `
#include "raft.h"
#include "raft_log.h"

void *(*__raft_calloc)(size_t nmemb, size_t size) = calloc;
void (*__raft_free)(void *ptr) = free;
void *raft_get_udata(raft_server_t *me_) { (void)me_; return NULL; }
void raft_offer_log(raft_server_t *m, raft_entry_t *e, const raft_index_t idx) { (void)m; (void)e; (void)idx; }
void raft_pop_log(raft_server_t *m, raft_entry_t *e, const raft_index_t idx) { (void)m; (void)e; (void)idx; }

int raft_log_replay(int rollback_idx) {
    char raw[256];
    int n = fs_read("in/wal.txt", 10, raw, (int)sizeof(raw) - 1);
    if (n < 0) n = 0;
    raw[n] = '\\0';
    char term_s[24];
    int tl = env_get("BASE_TERM", 9, term_s, (int)sizeof(term_s) - 1);
    int base_term = tl > 0 ? parse_dec(term_s, tl) : 1;

    log_t *lg = log_alloc(4);
    int i = 0, id_seq = 1;
    while (i < n) {
        while (i < n && (raw[i] == ' ' || raw[i] == '\\n' || raw[i] == ';')) i++;
        if (i >= n) break;
        int st = i;
        while (i < n && raw[i] != ';' && raw[i] != '\\n') i++;
        int delta = parse_dec(raw + st, i - st);
        raft_entry_t ety;
        memset(&ety, 0, sizeof(ety));
        ety.term = base_term + delta;
        ety.id = (unsigned int)id_seq++;
        ety.type = RAFT_LOGTYPE_NORMAL;
        log_append_entry(lg, &ety);
    }
    if (rollback_idx > 0) {
        log_delete(lg, rollback_idx);
    }
    int cnt = (int)log_count(lg);
    int cur_idx = (int)log_get_current_idx(lg);
    raft_entry_t *tail = log_peektail(lg);
    int tail_term = tail ? (int)tail->term : 0;

    char kvb[24];
    int kvl = i32_to_dec(cur_idx, kvb);
    kv_set("last_idx", 8, kvb, kvl);
    char out[96];
    int ol = 0;
    ol = put_s(out, ol, "c="); ol = put_d(out, ol, cnt);
    ol = put_s(out, ol, " i="); ol = put_d(out, ol, cur_idx);
    ol = put_s(out, ol, " t="); ol = put_d(out, ol, tail_term);
    ol = put_s(out, ol, "\\n");
    fs_write("out/wal.txt", 11, out, ol);
    return cur_idx * 10 + tail_term;
}

int raft_snapshot_compact(int snap_idx, int snap_term) {
    char raw[128];
    int n = fs_read("in/extra.txt", 12, raw, (int)sizeof(raw) - 1);
    if (n < 0) n = 0;
    raw[n] = '\\0';
    int extra_n = parse_dec(raw, n);

    log_t *lg = log_alloc(4);
    log_load_from_snapshot(lg, snap_idx, snap_term);
    for (int k = 1; k <= extra_n; k++) {
        raft_entry_t ety;
        memset(&ety, 0, sizeof(ety));
        ety.term = snap_term + (k / 2);
        ety.id = (unsigned int)(100 + k);
        ety.type = RAFT_LOGTYPE_NORMAL;
        log_append_entry(lg, &ety);
    }
    int base = (int)log_get_base(lg);
    int cur = (int)log_get_current_idx(lg);
    int cnt = (int)log_count(lg);
    raft_entry_t *at = log_get_at_idx(lg, cur);
    int at_term = at ? (int)at->term : -1;

    char kvb[24];
    int kvl = i32_to_dec(base, kvb);
    kv_set("snap_base", 9, kvb, kvl);
    char out[96];
    int ol = 0;
    ol = put_s(out, ol, "b="); ol = put_d(out, ol, base);
    ol = put_s(out, ol, " i="); ol = put_d(out, ol, cur);
    ol = put_s(out, ol, " c="); ol = put_d(out, ol, cnt);
    ol = put_s(out, ol, " t="); ol = put_d(out, ol, at_term);
    ol = put_s(out, ol, "\\n");
    fs_write("out/snap.txt", 12, out, ol);
    return cur * 10 + at_term;
}
`,
    pairs: [
      {
        kind: 'rollback-vs-keep',
        format: 'compact-ir',
        a: {
          entry: 'raft_log_replay', args: [0],
          initialWorld: {env: {BASE_TERM: '2'}, kv: {}, fs: {'in/wal.txt': '0;0;1;2;2'}},
        },
        b: {
          entry: 'raft_log_replay', args: [4],
          initialWorld: {env: {BASE_TERM: '2'}, kv: {}, fs: {'in/wal.txt': '0;0;1;2;2'}},
        },
      },
      {
        kind: 'term-shift-rollback',
        format: 'flat-wat',
        a: {
          entry: 'raft_log_replay', args: [3],
          initialWorld: {env: {BASE_TERM: '5'}, kv: {}, fs: {'in/wal.txt': '0;1;1;3'}},
        },
        b: {
          entry: 'raft_log_replay', args: [2],
          initialWorld: {env: {BASE_TERM: '5'}, kv: {}, fs: {'in/wal.txt': '0;1;1;3'}},
        },
      },
      {
        kind: 'second-export-snapshot',
        format: 'compact-ir',
        a: {
          entry: 'raft_snapshot_compact', args: [10, 4],
          initialWorld: {env: {}, kv: {}, fs: {'in/extra.txt': '3'}},
        },
        b: {
          entry: 'raft_snapshot_compact', args: [10, 4],
          initialWorld: {env: {}, kv: {}, fs: {'in/extra.txt': '5'}},
        },
      },
    ],
  },

  // ---- Train 4: tidwall/pogocache (`src/buf.c`, MIT) ----
  {
    repo: 'tidwall/pogocache',
    slug: 'tidwall__pogocache',
    split: 'train',
    family: 'w54-wasm-pogocache-varint',
    category: 'varint-buf-linear-mem',
    cFiles: ['src/buf.c', 'src/util.c'],
    includeDirs: ['src'],
    ossFiles: ['src/buf.c', 'src/buf.h', 'src/util.c'],
    exports: ['varint_encode_batch', 'buf_pack_records'],
    wrapperC: `
#include "buf.h"
void *xmalloc(size_t n) { return malloc(n); }
void *xrealloc(void *p, size_t n) { return realloc(p, n); }
void xfree(void *p) { free(p); }

int varint_encode_batch(int signed_mode) {
    char raw[256];
    int n = fs_read("in/nums.txt", 11, raw, (int)sizeof(raw) - 1);
    if (n < 0) n = 0;
    raw[n] = '\\0';
    char hdr_s[16];
    int hl = env_get("HDR_BYTE", 8, hdr_s, (int)sizeof(hdr_s) - 1);
    int hdr = hl > 0 ? parse_dec(hdr_s, hl) : 0;

    struct buf b = {0, 0, 0};
    if (hdr > 0) buf_append_byte(&b, (char)(hdr & 0xff));

    int i = 0, count = 0;
    while (i < n) {
        while (i < n && (raw[i] == ' ' || raw[i] == ',' || raw[i] == '\\n')) i++;
        if (i >= n) break;
        int st = i;
        while (i < n && raw[i] != ',' && raw[i] != '\\n' && raw[i] != ' ') i++;
        int v = parse_dec(raw + st, i - st);
        if (signed_mode) buf_append_varint(&b, (int64_t)v);
        else buf_append_uvarint(&b, (uint64_t)(v < 0 ? 0 : v));
        count++;
    }
    char hex[256];
    int hex_len = bytes_to_hex((const unsigned char *)b.data, (int)b.len, hex, (int)sizeof(hex));
    char kvb[24];
    int kvl = i32_to_dec((int)b.len, kvb);
    kv_set("frame_bytes", 11, kvb, kvl);
    char out[320];
    int ol = 0;
    ol = put_s(out, ol, "n="); ol = put_d(out, ol, count);
    ol = put_s(out, ol, " l="); ol = put_d(out, ol, (int)b.len);
    ol = put_s(out, ol, " h="); ol = put_s(out, ol, hex);
    ol = put_s(out, ol, "\\n");
    fs_write("out/frame.txt", 13, out, ol);
    return (int)b.len * 100 + hex_len;
}

int buf_pack_records(int sep_byte) {
    char raw[256];
    int n = fs_read("in/recs.txt", 11, raw, (int)sizeof(raw) - 1);
    if (n < 0) n = 0;
    raw[n] = '\\0';

    struct buf b = {0, 0, 0};
    int i = 0, recs = 0;
    while (i < n) {
        int st = i;
        while (i < n && raw[i] != '\\n') i++;
        int rlen = i - st;
        if (rlen > 0) {
            buf_append_uvarint(&b, (uint64_t)rlen);
            buf_append(&b, raw + st, (size_t)rlen);
            if (sep_byte > 0) buf_append_byte(&b, (char)sep_byte);
            recs++;
        }
        if (i < n && raw[i] == '\\n') i++;
    }
    char hex[256];
    bytes_to_hex((const unsigned char *)b.data, (int)b.len, hex, (int)sizeof(hex));
    char kvb[24];
    int kvl = i32_to_dec((int)b.len, kvb);
    kv_set("packed_len", 10, kvb, kvl);
    char out[320];
    int ol = 0;
    ol = put_s(out, ol, "r="); ol = put_d(out, ol, recs);
    ol = put_s(out, ol, " l="); ol = put_d(out, ol, (int)b.len);
    ol = put_s(out, ol, " h="); ol = put_s(out, ol, hex);
    ol = put_s(out, ol, "\\n");
    fs_write("out/packed.txt", 14, out, ol);
    return (int)b.len;
}
`,
    pairs: [
      {
        kind: 'unsigned-vs-zigzag',
        format: 'compact-ir',
        a: {
          entry: 'varint_encode_batch', args: [0],
          initialWorld: {env: {HDR_BYTE: '165'}, kv: {}, fs: {'in/nums.txt': '5,127,128,300'}},
        },
        b: {
          entry: 'varint_encode_batch', args: [1],
          initialWorld: {env: {HDR_BYTE: '165'}, kv: {}, fs: {'in/nums.txt': '-1,5,-64,128'}},
        },
      },
      {
        kind: 'header-vs-noheader',
        format: 'flat-wat',
        a: {
          entry: 'varint_encode_batch', args: [0],
          initialWorld: {env: {HDR_BYTE: '10'}, kv: {}, fs: {'in/nums.txt': '1,200,16384'}},
        },
        b: {
          entry: 'varint_encode_batch', args: [0],
          initialWorld: {env: {HDR_BYTE: '0'}, kv: {}, fs: {'in/nums.txt': '1,200,16384'}},
        },
      },
      {
        kind: 'second-export-pack',
        format: 'compact-ir',
        a: {
          entry: 'buf_pack_records', args: [0],
          initialWorld: {env: {}, kv: {}, fs: {'in/recs.txt': 'hi\nok\n'}},
        },
        b: {
          entry: 'buf_pack_records', args: [124],
          initialWorld: {env: {}, kv: {}, fs: {'in/recs.txt': 'hi\nok\n'}},
        },
      },
    ],
  },

  // ---- Eval 5: camgunz/cmp (MIT) — Strictly Disjoint Held-Out Eval ----
  {
    repo: 'camgunz/cmp',
    slug: 'camgunz__cmp',
    split: 'eval',
    family: 'w54-wasm-cmp-msgpack',
    category: 'msgpack-codec-linear-mem',
    cFiles: ['cmp.c'],
    ossFiles: ['cmp.c', 'cmp.h'],
    exports: ['msgpack_roundtrip', 'msgpack_tag_encode'],
    wrapperC: `
#include <stdbool.h>
#include "cmp.h"

static unsigned char g_mp[256];
static size_t g_pos = 0;

static bool mp_read(cmp_ctx_t *ctx, void *data, size_t limit) {
    (void)ctx;
    if (g_pos + limit > sizeof(g_mp)) return false;
    memcpy(data, g_mp + g_pos, limit);
    g_pos += limit;
    return true;
}

static size_t mp_write(cmp_ctx_t *ctx, const void *data, size_t count) {
    (void)ctx;
    if (g_pos + count > sizeof(g_mp)) return 0;
    memcpy(g_mp + g_pos, data, count);
    g_pos += count;
    return count;
}

int msgpack_roundtrip(int include_tag) {
    char raw[128];
    int n = fs_read("in/ints.txt", 11, raw, (int)sizeof(raw) - 1);
    if (n < 0) n = 0;
    raw[n] = '\\0';

    int vals[8];
    int cnt = 0, i = 0;
    while (i < n && cnt < 8) {
        while (i < n && (raw[i] == ' ' || raw[i] == ',' || raw[i] == '\\n')) i++;
        if (i >= n) break;
        int st = i;
        while (i < n && raw[i] != ',' && raw[i] != '\\n' && raw[i] != ' ') i++;
        vals[cnt++] = parse_dec(raw + st, i - st);
    }

    cmp_ctx_t ctx;
    g_pos = 0;
    cmp_init(&ctx, NULL, mp_read, NULL, mp_write);
    cmp_write_array(&ctx, (uint32_t)(cnt + (include_tag ? 1 : 0)));
    if (include_tag) cmp_write_sint(&ctx, 1);
    int val_sum = 0;
    for (int k = 0; k < cnt; k++) {
        cmp_write_sint(&ctx, (int64_t)vals[k]);
        val_sum += vals[k];
    }
    int encoded_bytes = (int)g_pos;

    char hex[256];
    bytes_to_hex(g_mp, encoded_bytes, hex, (int)sizeof(hex));
    char kvb[24];
    int kvl = i32_to_dec(encoded_bytes, kvb);
    kv_set("mp_bytes", 8, kvb, kvl);
    char out[320];
    int ol = 0;
    ol = put_s(out, ol, "b="); ol = put_d(out, ol, encoded_bytes);
    ol = put_s(out, ol, " s="); ol = put_d(out, ol, val_sum);
    ol = put_s(out, ol, " h="); ol = put_s(out, ol, hex);
    ol = put_s(out, ol, "\\n");
    fs_write("out/mp.txt", 10, out, ol);
    return encoded_bytes * 100 + val_sum;
}

int msgpack_tag_encode(int code) {
    char tag[32];
    int tl = env_get("MP_TAG", 6, tag, (int)sizeof(tag) - 1);
    int tag_num = tl > 0 ? parse_dec(tag, tl) : 1;

    cmp_ctx_t ctx;
    g_pos = 0;
    cmp_init(&ctx, NULL, mp_read, NULL, mp_write);
    cmp_write_array(&ctx, 2);
    cmp_write_sint(&ctx, (int64_t)tag_num);
    cmp_write_sint(&ctx, (int64_t)code);
    int bytes = (int)g_pos;

    char hex[128];
    bytes_to_hex(g_mp, bytes, hex, (int)sizeof(hex));
    char kvb[24];
    int kvl = i32_to_dec(bytes, kvb);
    kv_set("map_bytes", 9, kvb, kvl);
    char out[200];
    int ol = 0;
    ol = put_s(out, ol, "b="); ol = put_d(out, ol, bytes);
    ol = put_s(out, ol, " t="); ol = put_d(out, ol, tag_num);
    ol = put_s(out, ol, " c="); ol = put_d(out, ol, code);
    ol = put_s(out, ol, " h="); ol = put_s(out, ol, hex);
    ol = put_s(out, ol, "\\n");
    fs_write("out/map.txt", 11, out, ol);
    return bytes;
}
`,
    pairs: [
      {
        kind: 'fixint-vs-int16',
        format: 'compact-ir',
        a: {
          entry: 'msgpack_roundtrip', args: [0],
          initialWorld: {env: {}, kv: {}, fs: {'in/ints.txt': '1,-5,42'}},
        },
        b: {
          entry: 'msgpack_roundtrip', args: [1],
          initialWorld: {env: {}, kv: {}, fs: {'in/ints.txt': '1,-5,300'}},
        },
      },
      {
        kind: 'negative-boundary-wat',
        format: 'flat-wat',
        a: {
          entry: 'msgpack_roundtrip', args: [0],
          initialWorld: {env: {}, kv: {}, fs: {'in/ints.txt': '-32,127'}},
        },
        b: {
          entry: 'msgpack_roundtrip', args: [0],
          initialWorld: {env: {}, kv: {}, fs: {'in/ints.txt': '-33,128'}},
        },
      },
      {
        kind: 'second-export-map',
        format: 'compact-ir',
        a: {
          entry: 'msgpack_tag_encode', args: [200],
          initialWorld: {env: {MP_TAG: '7'}, kv: {}, fs: {}},
        },
        b: {
          entry: 'msgpack_tag_encode', args: [-404],
          initialWorld: {env: {MP_TAG: '99'}, kv: {}, fs: {}},
        },
      },
    ],
  },
];

async function main() {
  const shimDir = join(BUILD_ROOT, '__shims');
  rmSync(BUILD_ROOT, {recursive: true, force: true});
  writeFreestandingShims(shimDir);

  const rows = [];
  const errors = [];

  try {
    for (const entry of CATALOG) {
      let compiled;
      try {
        compiled = compileOssToWasm(entry, shimDir);
      } catch (err) {
        const msg = String(err?.stderr || err?.message || err).slice(0, 800);
        process.stderr.write(`[wave54-wasm] COMPILE FAIL ${entry.repo}: ${msg}\n`);
        errors.push({repo: entry.repo, error: msg});
        continue;
      }

      const verified = compileAndVerifyWasmFormats(compiled.wat);
      process.stderr.write(
        `[wave54-wasm] COMPILED ${entry.repo} (${compiled.license}): exports=${entry.exports.join(',')} compactIr=${verified.compactIr.length}B flatWat=${verified.flatWat.length}B\n`
      );

      for (let pi = 0; pi < entry.pairs.length; pi++) {
        const pair = entry.pairs[pi];
        const pairId = `w54-wasm-${entry.slug.toLowerCase().replace(/[^a-z0-9]+/g, '_')}-p${pi + 1}`;
        const fmt = pair.format || 'compact-ir';
        const pairOut = [];
        const sigs = [];
        let failed = false;

        for (const [role, spec] of [['a', pair.a], ['b', pair.b]]) {
          const id = `${pairId}${role}`;
          const feats = [
            'wasm', 'real-oss', 'real-io', 'bridge-rl', 'stateful-world',
            'opsd-mechanistic-trace', 'wat-lift-first', 'multi-export',
            fmt, entry.category, 'host-imports', 'fs-host-imports', 'linear-memory',
          ];
          const baseMeta = {
            wave: WAVE_NAME,
            track: TRACK_NAME,
            language: 'wasm',
            realOss: true,
            realIo: true,
            hasRealSideEffects: true,
            oss_repo: entry.repo,
            oss_url: `https://github.com/${entry.repo}`,
            oss_ref: 'HEAD',
            oss_commit: compiled.commit,
            oss_license: compiled.license,
            oss_files: compiled.ossFiles,
            wasm_exports: entry.exports,
            compiled_from: 'zig-cc-wasm32-Os-gc',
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
            const mechTrace = buildWasmMechanisticTrace({
              repo: entry.repo,
              entry: spec.entry,
              allExports: entry.exports,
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
            exported.split_component = `w54::${TRACK_NAME}::${entry.repo.toLowerCase()}`;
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
            process.stderr.write(`[wave54-wasm] EXPORT FAIL ${pairId} (${id}): ${msg}\n`);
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
            process.stderr.write(`[wave54-wasm] OK pair ${pairId} (${entry.repo}, ${fmt})\n`);
          }
        }
      }
    }

    mkdirSync(dirname(OUT_SHARD), {recursive: true});
    writeFileSync(OUT_SHARD, rows.map(r => JSON.stringify(r)).join('\n') + (rows.length ? '\n' : ''), 'utf8');
    process.stderr.write(`[wave54-wasm] DONE rows=${rows.length} errors=${errors.length} -> ${OUT_SHARD}\n`);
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
