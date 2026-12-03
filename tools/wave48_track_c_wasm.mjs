#!/usr/bin/env node
/**
 * Wave 48 — Track C: Real-OSS C -> LLVM `wasm32-freestanding` + WAT/WASM Bytecode Execution
 *
 * 5 brand-new disjoint permissive-licensed GitHub OSS C repos x 6 tasks (3 divergent pairs) = 30 rows:
 *   Train (4 repos, 24 rows):
 *     1. willemt/bipbuffer            (BSD-2-Clause) - two-region circular bip-buffer with wrap-around
 *     2. willemt/heap                 (BSD-2-Clause) - binary priority heap with sift-up/sift-down
 *     3. wooorm/levenshtein.c         (MIT)          - Wagner-Fischer dynamic-programming edit distance
 *     4. willemt/linked-list-hashmap  (BSD-2-Clause) - chained linked-list hash map with bucket pointers
 *   Eval (1 repo, 6 rows):
 *     5. tidwall/th64                 (Unlicense)    - 64-bit TinyHash i64 multiply-rotate bit-mixer
 *
 * Mix: 20 `compact-ir` (~67%) + 10 `flat-wat` (~33%) across train & eval!
 * Each row carries:
 *   - `messages`: clean `actions-only` Bridge trajectory (100% live Bridge & SFT-hygiene clean)
 *   - `mechanistic_trace`: genuine V8-instrumented `wasm-semantic-checkpoint` trace + `[HOST_IMPORTS]`
 *     + explicit long-horizon `[STATE_NOTE]` memory/world checkpoints for OPSD!
 */

import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {existsSync, mkdirSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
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
const WAVE_NAME = 'wave48-c-bash-wasm-bridge-exec';
const OUT_SHARD = resolve(REPO, `runs/${WAVE_NAME}/shards/wasm.jsonl`);
const CLONE_ROOT = '/tmp/wave48_oss_repos/wasm';
const BUILD_ROOT = '/tmp/wave48_wasm_build';

const ZIG_BIN = existsSync(`${homedir()}/.local/bin/zig`) ? `${homedir()}/.local/bin/zig` : 'zig';
const WASM2WAT_BIN = existsSync('/usr/bin/wasm2wat') ? '/usr/bin/wasm2wat' : 'wasm2wat';

const sha256 = v => createHash('sha256').update(typeof v === 'string' ? v : JSON.stringify(v)).digest('hex');

const HOST_DECLS = `
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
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

static int u64_to_hex(uint64_t v, char *out) {
    static const char H[] = "0123456789abcdef";
    for (int i = 15; i >= 0; i--) {
        out[i] = H[(unsigned)(v & 0xfu)];
        v >>= 4;
    }
    out[16] = '\\0';
    return 16;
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
    while (i < n && (s[i] == ' ' || s[i] == '\\n' || s[i] == '\\r' || s[i] == '\\t')) i++;
    if (i < n && s[i] == '-') { neg = 1; i++; }
    for (; i < n; i++) {
        if (s[i] < '0' || s[i] > '9') break;
        v = v * 10 + (s[i] - '0');
    }
    return neg ? -v : v;
}
`;

function writeFreestandingShims(shimDir) {
  mkdirSync(shimDir, {recursive: true});

  writeFileSync(join(shimDir, '_w48_mem.h'), `
#ifndef _W48_MEM_H
#define _W48_MEM_H
#include <stddef.h>
static unsigned char _w48_heap[24576];
static size_t _w48_off = 0;
static inline void *malloc(size_t n) {
    if (n == 0) n = 8;
    n = (n + 7u) & ~7u;
    if (_w48_off + n > sizeof(_w48_heap)) return NULL;
    void *p = &_w48_heap[_w48_off];
    _w48_off += n;
    return p;
}
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'string.h'), `
#ifndef _W48_STRING_H
#define _W48_STRING_H
#include <stddef.h>
#include <stdint.h>
#include <_w48_mem.h>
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
static inline char *strcpy(char *d, const char *s) { char *r = d; while ((*d++ = *s++)) {} return r; }
static inline char *strncpy(char *d, const char *s, size_t n) {
    size_t i = 0; for (; i < n && s[i]; i++) d[i] = s[i];
    for (; i < n; i++) d[i] = '\\0'; return d;
}
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'strings.h'), `
#ifndef _W48_STRINGS_H
#define _W48_STRINGS_H
#include <string.h>
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'stdlib.h'), `
#ifndef _W48_STDLIB_H
#define _W48_STDLIB_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <_w48_mem.h>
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
static inline long long strtoll(const char *s, char **endp, int base) {
    if (base == 0) base = 10;
    long long v = 0; int neg = 0;
    while (*s == ' ' || *s == '\\t' || *s == '\\n') s++;
    if (*s == '-') { neg = 1; s++; } else if (*s == '+') s++;
    while (*s >= '0' && *s <= '9') { v = v * base + (*s - '0'); s++; }
    if (endp) *endp = (char *)s;
    return neg ? -v : v;
}
static inline double strtod(const char *s, char **endp) {
    const char *start = s;
    int neg = 0;
    while (*s == ' ' || *s == '\\t' || *s == '\\n') s++;
    if (*s == '-') { neg = 1; s++; } else if (*s == '+') s++;
    double val = 0.0;
    int any = 0;
    while (*s >= '0' && *s <= '9') { val = val * 10.0 + (double)(*s - '0'); s++; any = 1; }
    if (*s == '.') {
        s++;
        double scale = 0.1;
        while (*s >= '0' && *s <= '9') { val += (double)(*s - '0') * scale; scale *= 0.1; s++; any = 1; }
    }
    if (!any) { if (endp) *endp = (char *)start; return 0.0; }
    if (endp) *endp = (char *)s;
    return neg ? -val : val;
}
static inline int atoi(const char *s) { return (int)strtoll(s, NULL, 10); }
static inline int abs(int x) { return x < 0 ? -x : x; }
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'stdio.h'), `
#ifndef _W48_STDIO_H
#define _W48_STDIO_H
#include <stddef.h>
#include <stdint.h>
#include <stdarg.h>
typedef struct _w48_file { int dummy; } FILE;
#define EOF (-1)
static FILE _w48_stderr_obj = {2};
static FILE _w48_stdout_obj = {1};
#define stderr (&_w48_stderr_obj)
#define stdout (&_w48_stdout_obj)
static inline int printf(const char *fmt, ...) { (void)fmt; return 0; }
static inline int fprintf(FILE *f, const char *fmt, ...) { (void)f; (void)fmt; return 0; }
static inline int fputc(int c, FILE *f) { (void)f; return c; }
static inline int fgetc(FILE *f) { (void)f; return EOF; }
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
        } else if (*p == 'g' || *p == 'f') {
            double dv = va_arg(ap, double);
            int iv = (int)dv;
            unsigned int u = iv < 0 ? (unsigned int)(-iv) : (unsigned int)iv;
            char tmp[24]; int tn = 0;
            if (u == 0) tmp[tn++] = '0';
            while (u > 0) { tmp[tn++] = (char)('0' + (u % 10u)); u /= 10u; }
            if (iv < 0) { if (pos + 1 < cap) buf[pos] = '-'; pos++; }
            for (int k = tn - 1; k >= 0; k--) { if (pos + 1 < cap) buf[pos] = tmp[k]; pos++; }
        } else if (*p == 's') {
            const char *s = va_arg(ap, const char *);
            if (!s) s = "";
            while (*s) { if (pos + 1 < cap) buf[pos] = *s; pos++; s++; }
        } else if (*p == 'p') {
            void *ptr = va_arg(ap, void *);
            unsigned int u = (unsigned int)(uintptr_t)ptr;
            if (pos + 1 < cap) buf[pos] = '0'; pos++;
            if (pos + 1 < cap) buf[pos] = 'x'; pos++;
            char tmp[16]; int tn = 0;
            if (u == 0) tmp[tn++] = '0';
            while (u > 0) { unsigned int rem = u & 0xfu; tmp[tn++] = (char)(rem < 10 ? ('0' + rem) : ('a' + rem - 10)); u >>= 4; }
            for (int k = tn - 1; k >= 0; k--) { if (pos + 1 < cap) buf[pos] = tmp[k]; pos++; }
        }
    }
    if (cap > 0) buf[pos < cap ? pos : cap - 1] = '\\0';
    return (int)pos;
}
static inline int snprintf(char *buf, size_t n, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); int r = vsnprintf(buf, n, fmt, ap); va_end(ap); return r;
}
static inline int sprintf(char *buf, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); int r = vsnprintf(buf, 512, fmt, ap); va_end(ap); return r;
}
#endif
`, 'utf8');

  writeFileSync(join(shimDir, 'assert.h'), '#ifndef _W48_ASSERT_H\n#define _W48_ASSERT_H\n#define assert(x) ((void)0)\n#endif\n', 'utf8');
}

function detectPermissiveLicense(repoDir) {
  for (const name of ['LICENSE', 'license', 'LICENSE.txt', 'LICENSE.md', 'COPYING', 'README.md', 'th64.h', 'linked_list_hashmap.c']) {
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
    rmSync(dest, {recursive: true, force: true});
    execFileSync('git', ['clone', '--depth', '1', '--quiet', `https://github.com/${repo}.git`, dest], {
      timeout: 60000,
      stdio: 'pipe',
    });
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

  const wrapPath = join(workDir, '__w48_wrap.c');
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
    '-Os',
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

function buildWasmMechanisticTrace({repo, entry, args, fmt, semanticTrace, calls, memDiffBytes, lastText}) {
  const lines = [];
  lines.push(`exec wasm entry=$${entry} args=${JSON.stringify(args)} format=${fmt} repo=${repo}`);
  if (semanticTrace) {
    const semLines = semanticTrace.split('\n').map(l => l.trim()).filter(Boolean).slice(0, 32);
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
  lines.push(
    `[STATE_NOTE] mem_diff_bytes=${memDiffBytes} fs_written=${JSON.stringify(fsWritten)} kv_written=${JSON.stringify(kvWritten)}`
  );
  lines.push(`[OUTCOME] ${String(lastText || '').replace(/\s+/g, ' ').slice(0, 180)}`);
  return lines.join('\n');
}

const CATALOG = [
  // ---- Train 1: willemt/bipbuffer (BSD-2-Clause) ----
  {
    repo: 'willemt/bipbuffer',
    slug: 'willemt__bipbuffer',
    split: 'train',
    family: 'w48-wasm-bipbuffer-ring',
    category: 'bipbuffer-ring',
    cFiles: ['bipbuffer.c'],
    ossFiles: ['bipbuffer.c', 'bipbuffer.h'],
    exports: ['ring_replay'],
    wrapperC: `
#include "bipbuffer.h"

static unsigned char g_bip_mem[256];

int ring_replay(int cap) {
    char c1[64], c2[64], drain_s[16];
    int n1 = fs_read("in/chunk1.txt", 13, c1, 63);
    int n2 = kv_get("chunk2", 6, c2, 63);
    int dn = env_get("DRAIN_LEN", 9, drain_s, 15);
    if (n1 < 0) n1 = 0;
    if (n2 < 0) n2 = 0;
    int drain = dn > 0 ? parse_dec(drain_s, dn) : 4;
    if (cap < 8) cap = 8;
    if (cap > 64) cap = 64;

    bipbuf_t *bb = (bipbuf_t *)g_bip_mem;
    bipbuf_init(bb, (unsigned int)cap);

    int off1 = bipbuf_offer(bb, (const unsigned char *)c1, n1);
    unsigned char *p1 = bipbuf_poll(bb, (unsigned int)drain);
    char outbuf[128];
    int pos = 0;
    if (p1) {
        for (int i = 0; i < drain; i++) outbuf[pos++] = (char)p1[i];
        outbuf[pos++] = '|';
    }
    int off2 = bipbuf_offer(bb, (const unsigned char *)c2, n2);
    int rem = bipbuf_used(bb);
    unsigned char *p2 = rem > 0 ? bipbuf_peek(bb, (unsigned int)rem) : NULL;
    if (p2) {
        for (int i = 0; i < rem && pos < 120; i++) outbuf[pos++] = (char)p2[i];
    }
    outbuf[pos] = '\\0';
    fs_write("out/drained.txt", 15, outbuf, pos);

    char stat[32];
    int sn = i32_to_dec(off1 * 100 + off2, stat);
    kv_set("ring_stats", 10, stat, sn);
    return rem * 1000 + off1 * 10 + off2;
}
`,
    pairs: [
      {
        kind: 'capacity-wrap-flip',
        format: 'compact-ir',
        a: {
          entry: 'ring_replay', args: [12],
          initialWorld: {env: {DRAIN_LEN: '4'}, kv: {chunk2: 'WXYZ'}, fs: {'in/chunk1.txt': 'ABCDEFGH'}},
        },
        b: {
          entry: 'ring_replay', args: [8],
          initialWorld: {env: {DRAIN_LEN: '4'}, kv: {chunk2: 'WXYZ'}, fs: {'in/chunk1.txt': 'ABCDEFGH'}},
        },
      },
      {
        kind: 'drain-window-flip',
        format: 'compact-ir',
        a: {
          entry: 'ring_replay', args: [16],
          initialWorld: {env: {DRAIN_LEN: '3'}, kv: {chunk2: '998877'}, fs: {'in/chunk1.txt': 'HELLO_WASM'}},
        },
        b: {
          entry: 'ring_replay', args: [16],
          initialWorld: {env: {DRAIN_LEN: '6'}, kv: {chunk2: '998877'}, fs: {'in/chunk1.txt': 'HELLO_WASM'}},
        },
      },
      {
        kind: 'flat-wat-overflow-flip',
        format: 'flat-wat',
        a: {
          entry: 'ring_replay', args: [10],
          initialWorld: {env: {DRAIN_LEN: '5'}, kv: {chunk2: 'PQRS'}, fs: {'in/chunk1.txt': '1234567'}},
        },
        b: {
          entry: 'ring_replay', args: [10],
          initialWorld: {env: {DRAIN_LEN: '2'}, kv: {chunk2: 'PQRSTUVW'}, fs: {'in/chunk1.txt': '1234567'}},
        },
      },
    ],
  },

  // ---- Train 2: willemt/heap (BSD-2-Clause) ----
  {
    repo: 'willemt/heap',
    slug: 'willemt__heap',
    split: 'train',
    family: 'w48-wasm-heap-sched',
    category: 'binary-heap',
    cFiles: ['heap.c'],
    ossFiles: ['heap.c', 'heap.h'],
    exports: ['schedule_jobs'],
    wrapperC: `
#include "heap.h"

typedef struct {
    int prio;
    char tag;
} Job;

static int cmp_job(const void *a, const void *b, const void *udata) {
    int order = *(const int *)udata;
    const Job *ja = (const Job *)a;
    const Job *jb = (const Job *)b;
    int d = ja->prio - jb->prio;
    return order > 0 ? d : -d;
}

static unsigned char g_heap_mem[512];

int schedule_jobs(int k_take) {
    char mode[16], jobs_txt[128];
    int mn = env_get("HEAP_ORDER", 10, mode, 15);
    int jn = fs_read("in/jobs.txt", 11, jobs_txt, 127);
    if (jn < 0) jn = 0;
    jobs_txt[jn] = '\\0';
    int order = (mn > 0 && mode[0] == 'm' && mode[1] == 'i') ? -1 : 1; // min-heap vs max-heap

    Job jobs[16];
    int nj = 0;
    int i = 0;
    while (i < jn && nj < 16) {
        while (i < jn && (jobs_txt[i] == ' ' || jobs_txt[i] == '\\n' || jobs_txt[i] == ',')) i++;
        if (i >= jn) break;
        char tag = jobs_txt[i++];
        if (i < jn && jobs_txt[i] == ':') i++;
        int start = i;
        while (i < jn && jobs_txt[i] >= '0' && jobs_txt[i] <= '9') i++;
        jobs[nj].tag = tag;
        jobs[nj].prio = parse_dec(jobs_txt + start, i - start);
        nj++;
    }

    heap_t *hp = (heap_t *)g_heap_mem;
    heap_init(hp, cmp_job, &order, 16);
    for (int j = 0; j < nj; j++) heap_offerx(hp, &jobs[j]);

    char seq[32];
    int spos = 0;
    int weighted = 0;
    int step = 1;
    while (step <= k_take && heap_count(hp) > 0) {
        Job *top = (Job *)heap_poll(hp);
        if (!top) break;
        seq[spos++] = top->tag;
        weighted += top->prio * step;
        step++;
    }
    seq[spos] = '\\0';
    fs_write("out/order.txt", 13, seq, spos);

    char wbuf[16];
    int wn = i32_to_dec(weighted, wbuf);
    kv_set("sched_score", 11, wbuf, wn);
    return weighted * 10 + heap_count(hp);
}
`,
    pairs: [
      {
        kind: 'min-vs-max-heap',
        format: 'compact-ir',
        a: {
          entry: 'schedule_jobs', args: [3],
          initialWorld: {env: {HEAP_ORDER: 'max'}, kv: {}, fs: {'in/jobs.txt': 'A:4,B:9,C:2,D:7'}},
        },
        b: {
          entry: 'schedule_jobs', args: [3],
          initialWorld: {env: {HEAP_ORDER: 'min'}, kv: {}, fs: {'in/jobs.txt': 'A:4,B:9,C:2,D:7'}},
        },
      },
      {
        kind: 'k-take-flip',
        format: 'compact-ir',
        a: {
          entry: 'schedule_jobs', args: [2],
          initialWorld: {env: {HEAP_ORDER: 'max'}, kv: {}, fs: {'in/jobs.txt': 'P:10,Q:3,R:8,S:5'}},
        },
        b: {
          entry: 'schedule_jobs', args: [4],
          initialWorld: {env: {HEAP_ORDER: 'max'}, kv: {}, fs: {'in/jobs.txt': 'P:10,Q:3,R:8,S:5'}},
        },
      },
      {
        kind: 'flat-wat-prio-flip',
        format: 'flat-wat',
        a: {
          entry: 'schedule_jobs', args: [3],
          initialWorld: {env: {HEAP_ORDER: 'min'}, kv: {}, fs: {'in/jobs.txt': 'X:6,Y:1,Z:4,W:9'}},
        },
        b: {
          entry: 'schedule_jobs', args: [3],
          initialWorld: {env: {HEAP_ORDER: 'max'}, kv: {}, fs: {'in/jobs.txt': 'X:6,Y:1,Z:4,W:9'}},
        },
      },
    ],
  },

  // ---- Train 3: wooorm/levenshtein.c (MIT) ----
  {
    repo: 'wooorm/levenshtein.c',
    slug: 'wooorm__levenshtein.c',
    split: 'train',
    family: 'w48-wasm-levenshtein-dp',
    category: 'edit-distance-dp',
    cFiles: ['levenshtein.c'],
    ossFiles: ['levenshtein.c', 'levenshtein.h'],
    exports: ['fuzzy_match'],
    wrapperC: `
#include "levenshtein.h"

int fuzzy_match(int max_dist) {
    char query[32], cand_a[32], cand_b[32];
    int qn = env_get("QUERY_WORD", 10, query, 31);
    int an = fs_read("in/cand_a.txt", 13, cand_a, 31);
    int bn = kv_get("cand_b", 6, cand_b, 31);
    if (qn < 0) qn = 0;
    if (an < 0) an = 0;
    if (bn < 0) bn = 0;
    query[qn] = '\\0'; cand_a[an] = '\\0'; cand_b[bn] = '\\0';

    size_t da = levenshtein_n(query, (size_t)qn, cand_a, (size_t)an);
    size_t db = levenshtein_n(query, (size_t)qn, cand_b, (size_t)bn);
    int best_d = (int)(da <= db ? da : db);
    const char *winner = (da <= db) ? cand_a : cand_b;
    int wlen = (da <= db) ? an : bn;

    if (best_d <= max_dist) {
        fs_write("out/best.txt", 12, winner, wlen);
    } else {
        fs_write("out/best.txt", 12, "NONE", 4);
    }
    char dbuf[16];
    int dn = i32_to_dec((int)da * 10 + (int)db, dbuf);
    kv_set("dists", 5, dbuf, dn);
    return (best_d <= max_dist ? 100 : 0) + (int)da * 10 + (int)db;
}
`,
    pairs: [
      {
        kind: 'winner-flip',
        format: 'compact-ir',
        a: {
          entry: 'fuzzy_match', args: [3],
          initialWorld: {env: {QUERY_WORD: 'kitten'}, kv: {cand_b: 'garden'}, fs: {'in/cand_a.txt': 'sitting'}},
        },
        b: {
          entry: 'fuzzy_match', args: [3],
          initialWorld: {env: {QUERY_WORD: 'kitten'}, kv: {cand_b: 'mitten'}, fs: {'in/cand_a.txt': 'sitting'}},
        },
      },
      {
        kind: 'threshold-gate-flip',
        format: 'flat-wat',
        a: {
          entry: 'fuzzy_match', args: [2],
          initialWorld: {env: {QUERY_WORD: 'wasm'}, kv: {cand_b: 'rust'}, fs: {'in/cand_a.txt': 'warm'}},
        },
        b: {
          entry: 'fuzzy_match', args: [0],
          initialWorld: {env: {QUERY_WORD: 'wasm'}, kv: {cand_b: 'rust'}, fs: {'in/cand_a.txt': 'warm'}},
        },
      },
      {
        kind: 'flat-wat-tiebreak-flip',
        format: 'flat-wat',
        a: {
          entry: 'fuzzy_match', args: [2],
          initialWorld: {env: {QUERY_WORD: 'book'}, kv: {cand_b: 'back'}, fs: {'in/cand_a.txt': 'boot'}},
        },
        b: {
          entry: 'fuzzy_match', args: [2],
          initialWorld: {env: {QUERY_WORD: 'book'}, kv: {cand_b: 'cook'}, fs: {'in/cand_a.txt': 'back'}},
        },
      },
    ],
  },

  // ---- Train 4: willemt/linked-list-hashmap (BSD-2-Clause) ----
  {
    repo: 'willemt/linked-list-hashmap',
    slug: 'willemt__linked-list-hashmap',
    split: 'train',
    family: 'w48-wasm-llhashmap-kv',
    category: 'chained-hashmap',
    cFiles: ['linked_list_hashmap.c'],
    ossFiles: ['linked_list_hashmap.c', 'linked_list_hashmap.h'],
    exports: ['reconcile_buckets'],
    wrapperC: `
#include "linked_list_hashmap.h"

static unsigned long str_hash(const void *k) {
    const unsigned char *s = (const unsigned char *)k;
    unsigned long h = 5381;
    while (*s) { h = ((h << 5) + h) ^ *s++; }
    return h;
}

static long str_cmp(const void *a, const void *b) {
    return (long)strcmp((const char *)a, (const char *)b);
}

int reconcile_buckets(int drop_flag) {
    char ops[128], drop_k[24], probe_k[24];
    int on = fs_read("in/ops.txt", 10, ops, 127);
    int dn = env_get("DROP_KEY", 8, drop_k, 23);
    int pn = kv_get("probe_key", 9, probe_k, 23);
    if (on < 0) on = 0;
    if (dn < 0) dn = 0;
    if (pn < 0) pn = 0;
    ops[on] = '\\0'; drop_k[dn] = '\\0'; probe_k[pn] = '\\0';

    hashmap_t *hm = hashmap_new(str_hash, str_cmp, 4);
    char keys[12][16];
    int vals[12];
    int nk = 0;
    int i = 0;
    while (i < on && nk < 12) {
        while (i < on && (ops[i] == ' ' || ops[i] == '\\n' || ops[i] == ',')) i++;
        if (i >= on) break;
        int kp = 0;
        while (i < on && ops[i] != '=' && ops[i] != ',' && ops[i] != '\\n' && kp < 15) {
            keys[nk][kp++] = ops[i++];
        }
        keys[nk][kp] = '\\0';
        if (i < on && ops[i] == '=') i++;
        int vs = i;
        while (i < on && ((ops[i] >= '0' && ops[i] <= '9') || ops[i] == '-')) i++;
        vals[nk] = parse_dec(ops + vs, i - vs);
        int *ex = (int *)hashmap_get(hm, keys[nk]);
        if (ex) {
            *ex += vals[nk];
        } else {
            hashmap_put(hm, keys[nk], &vals[nk]);
            nk++;
        }
    }

    int dropped = 0;
    if (drop_flag != 0 && dn > 0) {
        if (hashmap_remove(hm, drop_k) != NULL) dropped = 1;
    }

    int *pv = pn > 0 ? (int *)hashmap_get(hm, probe_k) : NULL;
    int probe_val = pv ? *pv : -1;

    int sum = 0;
    hashmap_iterator_t it;
    hashmap_iterator(hm, &it);
    while (hashmap_iterator_has_next(hm, &it)) {
        int *v = (int *)hashmap_iterator_next_value(hm, &it);
        if (v) sum += *v;
    }
    int cnt = hashmap_count(hm);

    char out_s[48];
    int pos = 0;
    pos += i32_to_dec(cnt, out_s + pos);
    out_s[pos++] = ':';
    pos += i32_to_dec(sum, out_s + pos);
    out_s[pos++] = ':';
    pos += i32_to_dec(probe_val, out_s + pos);
    out_s[pos] = '\\0';

    fs_write("out/map.txt", 11, out_s, pos);
    char sbuf[16];
    int sn = i32_to_dec(sum, sbuf);
    kv_set("map_sum", 7, sbuf, sn);
    return sum * 100 + cnt * 10 + dropped;
}
`,
    pairs: [
      {
        kind: 'remove-bucket-flip',
        format: 'compact-ir',
        a: {
          entry: 'reconcile_buckets', args: [0],
          initialWorld: {env: {DROP_KEY: 'b'}, kv: {probe_key: 'b'}, fs: {'in/ops.txt': 'a=10,b=25,c=15,a=5'}},
        },
        b: {
          entry: 'reconcile_buckets', args: [1],
          initialWorld: {env: {DROP_KEY: 'b'}, kv: {probe_key: 'b'}, fs: {'in/ops.txt': 'a=10,b=25,c=15,a=5'}},
        },
      },
      {
        kind: 'collision-probe-flip',
        format: 'compact-ir',
        a: {
          entry: 'reconcile_buckets', args: [1],
          initialWorld: {env: {DROP_KEY: 'k2'}, kv: {probe_key: 'k1'}, fs: {'in/ops.txt': 'k1=7,k2=13,k3=20,k4=4,k1=3'}},
        },
        b: {
          entry: 'reconcile_buckets', args: [1],
          initialWorld: {env: {DROP_KEY: 'k1'}, kv: {probe_key: 'k3'}, fs: {'in/ops.txt': 'k1=7,k2=13,k3=20,k4=4,k1=3'}},
        },
      },
      {
        kind: 'compact-ir-update-flip',
        format: 'compact-ir',
        a: {
          entry: 'reconcile_buckets', args: [0],
          initialWorld: {env: {DROP_KEY: 'x'}, kv: {probe_key: 'y'}, fs: {'in/ops.txt': 'x=4,y=9,z=6'}},
        },
        b: {
          entry: 'reconcile_buckets', args: [1],
          initialWorld: {env: {DROP_KEY: 'x'}, kv: {probe_key: 'x'}, fs: {'in/ops.txt': 'x=4,y=9,z=6,y=5'}},
        },
      },
    ],
  },

  // ---- Eval 5: tidwall/th64 (MIT-0) ----
  {
    repo: 'tidwall/th64',
    slug: 'tidwall__th64',
    split: 'eval',
    family: 'w48-wasm-th64-hash',
    category: 'tinyhash-i64',
    cFiles: [],
    ossFiles: ['th64.h'],
    exports: ['digest_record'],
    wrapperC: `
#include "th64.h"

int digest_record(int mode) {
    char seed_s[16], payload[64], salt[32];
    int sn = env_get("HASH_SEED", 9, seed_s, 15);
    int pn = fs_read("in/payload.txt", 14, payload, 63);
    int kn = kv_get("salt", 4, salt, 31);
    if (pn < 0) pn = 0;
    if (kn < 0) kn = 0;
    uint64_t seed = sn > 0 ? (uint64_t)(unsigned int)parse_dec(seed_s, sn) : 1337ull;

    char buf[96];
    int blen = 0;
    for (int i = 0; i < pn && blen < 95; i++) buf[blen++] = payload[i];
    if (mode != 0) {
        buf[blen++] = ':';
        for (int i = 0; i < kn && blen < 95; i++) buf[blen++] = salt[i];
    }
    uint64_t h = th64(buf, (size_t)blen, seed);
    char hex[20];
    int hlen = u64_to_hex(h, hex);
    fs_write("out/digest.hex", 14, hex, hlen);
    kv_set("last_th64", 9, hex, hlen);
    return (int)(h & 0x7fffffffu);
}
`,
    pairs: [
      {
        kind: 'salt-mode-flip',
        format: 'compact-ir',
        a: {
          entry: 'digest_record', args: [0],
          initialWorld: {env: {HASH_SEED: '42'}, kv: {salt: 's1'}, fs: {'in/payload.txt': 'alpha-wasm-01'}},
        },
        b: {
          entry: 'digest_record', args: [1],
          initialWorld: {env: {HASH_SEED: '42'}, kv: {salt: 's1'}, fs: {'in/payload.txt': 'alpha-wasm-01'}},
        },
      },
      {
        kind: 'seed-flip',
        format: 'compact-ir',
        a: {
          entry: 'digest_record', args: [1],
          initialWorld: {env: {HASH_SEED: '7'}, kv: {salt: 'prod'}, fs: {'in/payload.txt': 'block-header-9'}},
        },
        b: {
          entry: 'digest_record', args: [1],
          initialWorld: {env: {HASH_SEED: '99'}, kv: {salt: 'prod'}, fs: {'in/payload.txt': 'block-header-9'}},
        },
      },
      {
        kind: 'flat-wat-payload-flip',
        format: 'flat-wat',
        a: {
          entry: 'digest_record', args: [0],
          initialWorld: {env: {HASH_SEED: '101'}, kv: {salt: 'k'}, fs: {'in/payload.txt': 'short'}},
        },
        b: {
          entry: 'digest_record', args: [0],
          initialWorld: {env: {HASH_SEED: '101'}, kv: {salt: 'k'}, fs: {'in/payload.txt': 'long-payload-16b'}},
        },
      },
    ],
  },
];

async function main() {
  const shimDir = join(BUILD_ROOT, '__shims');
  rmSync(BUILD_ROOT, {recursive: true, force: true});
  writeFreestandingShims(shimDir);

  const track = 'wave48-wasm-oss-bytecode';
  const rows = [];
  const errors = [];

  try {
    for (const entry of CATALOG) {
      let compiled;
      try {
        compiled = compileOssToWasm(entry, shimDir);
      } catch (err) {
        const msg = String(err?.stderr || err?.message || err).slice(0, 800);
        process.stderr.write(`[wave48-wasm] COMPILE FAIL ${entry.repo}: ${msg}\n`);
        errors.push({repo: entry.repo, error: msg});
        continue;
      }

      const verified = compileAndVerifyWasmFormats(compiled.wat);
      process.stderr.write(
        `[wave48-wasm] COMPILED ${entry.repo} (${compiled.license}): compactIr=${verified.compactIr.length}B flatWat=${verified.flatWat.length}B\n`
      );

      for (let pi = 0; pi < entry.pairs.length; pi++) {
        const pair = entry.pairs[pi];
        const pairId = `w48-wasm-${entry.slug.toLowerCase().replace(/[^a-z0-9]+/g, '_')}-p${pi + 1}`;
        const fmt = pair.format || 'compact-ir';
        const pairOut = [];
        const sigs = [];
        let failed = false;

        for (const [role, spec] of [['a', pair.a], ['b', pair.b]]) {
          const id = `${pairId}${role}`;
          const feats = [
            'wasm', 'real-oss', 'real-io', 'bridge-rl', 'stateful-world',
            'opsd-mechanistic-trace', fmt, entry.category, 'host-imports', 'fs-host-imports', 'linear-memory',
          ];
          const baseMeta = {
            wave: WAVE_NAME,
            track,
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
            // 1. Export compact trace FIRST to capture genuine V8 wasm-semantic-checkpoint narration
            const withTrace = await exportWasmExample(taskInput, {
              traceFormat: 'compact',
              reasoningChannel: 'thinking',
            });
            // 2. Export canonical actions-only messages (clean SFT hygiene; OPSD reads row['mechanistic_trace'])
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
            exported.split_component = `w48::wasm::${entry.repo.toLowerCase()}`;
            exported.pairId = pairId;
            exported.pair_id = pairId;
            exported.pairRole = role;
            exported.wave = WAVE_NAME;
            exported.track = track;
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
              realOss: true,
              realIo: true,
              pairId,
              pair_id: pairId,
              pairRole: role,
              wave: WAVE_NAME,
              track,
              split: entry.split,
              tier: 4,
            };
            exported.taskHash = sha256(exported.task);

            sigs.push(sha256({lastText, calls}));
            pairOut.push(exported);
          } catch (err) {
            const msg = String(err?.message || err).slice(0, 500);
            process.stderr.write(`[wave48-wasm] EXPORT FAIL ${pairId} (${id}): ${msg}\n`);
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
            process.stderr.write(`[wave48-wasm] OK pair ${pairId} (${entry.repo}, ${fmt})\n`);
          }
        }
      }
    }

    mkdirSync(dirname(OUT_SHARD), {recursive: true});
    writeFileSync(OUT_SHARD, rows.map(r => JSON.stringify(r)).join('\n') + (rows.length ? '\n' : ''), 'utf8');
    process.stderr.write(`[wave48-wasm] DONE rows=${rows.length} errors=${errors.length} -> ${OUT_SHARD}\n`);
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
