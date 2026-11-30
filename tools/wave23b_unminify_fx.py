"""Wave 23B Part C: Effectful Real-OSS JS Un-Minification (`unminify-js-effectful`).

Strictly repo-disjoint Train vs Eval, and disjoint from Wave 23 JS repos:
  Train: ~40 standalone effectful real OSS JS modules across 20+ repos
  Eval:  ~15 standalone effectful real OSS JS modules across 14+ strictly disjoint repos

Every module exercises real side effects (Node fs/path, HTTP/fetch/XHR/WebSocket,
EventEmitters, async timers/AbortController/Promises, streams/IPC, stateful LRU/caches)
and is verified by:
  1. `/usr/bin/terser --compress --mangle` minification
  2. Acorn AST validity + readability score
  3. Executable Node.js side-effect oracle suite run on BOTH minified input and un-minified output!
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import wave23_web_vision_lib as lib
import wave23b_verifiers as v23b


SYSTEM_UNMINIFY_FX = (
    "You are an expert JavaScript reverse-engineering and refactoring specialist. "
    "Given terser-minified JavaScript source code and its module contract, produce clean, "
    "idiomatic, properly indented, readable un-minified JavaScript with meaningful identifiers "
    "that preserves 100% exact runtime side effects, async/error behavior, and exports. "
    "Return only the JavaScript source code."
)


def _strip_js_comments_if_needed(code: str, max_chars: int = 11500) -> str:
    """Keep authentic source formatting; trim leading license banner only if very large."""
    s = code.strip()
    if len(s) > max_chars:
        s = re.sub(r"^/\*\*?[\s\S]*?\*/\s*", "", s, count=1).strip()
    return s


# ---------------------------------------------------------------------------
# Effectful Real-OSS JS Specs (Train ~40, Eval ~15)
# ---------------------------------------------------------------------------

FX_JS_SPECS: list[dict[str, Any]] = [
    # ======================== TRAIN (40 modules) ========================
    {
        "split": "train", "repo": "ai/nanoevents", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["EventEmitter pub/sub", "listener unsubscribe closures"],
        "exports": ["createNanoEvents"],
        "hint": "Exports `createNanoEvents()`: lightweight event emitter with `on(event, cb)` returning an unsubscribe closure and `emit(event, ...args)`.",
        "oracle_js": """
const { createNanoEvents } = __cand_ns;
const bus = createNanoEvents();
const log = [];
const unsubA = bus.on('tick', (n) => log.push('A:' + n));
const unsubB = bus.on('tick', (n) => log.push('B:' + n));
bus.emit('tick', 1);
unsubA();
bus.emit('tick', 2);
unsubB();
bus.emit('tick', 3);
assert.deepEqual(log, ['A:1', 'B:1', 'B:2']);
""",
    },
    {
        "split": "train", "repo": "developit/redaxios", "license": "Apache-2.0", "file": "src/index.js", "is_esm": True,
        "effects": ["HTTP fetch() requests", "request/response headers", "JSON serialization & status errors"],
        "exports": ["default"],
        "hint": "Default export is an axios-compatible `fetch` client (`redaxios.get`, `redaxios.post`, `redaxios.create`) handling query params, JSON bodies, headers, and non-2xx rejection.",
        "oracle_js": """
const axios = __cand_default;
const calls = [];
globalThis.fetch = async (url, opts) => {
  calls.push({ url, method: opts.method, headers: opts.headers, body: opts.body });
  if (String(url).includes('/fail')) {
    return new Response(JSON.stringify({ err: 'denied' }), { status: 403, statusText: 'Forbidden', headers: { 'content-type': 'application/json' } });
  }
  return new Response(JSON.stringify({ ok: true, echo: opts.body || null }), { status: 200, statusText: 'OK', headers: { 'content-type': 'application/json' } });
};
const client = axios.create({ baseURL: 'https://api.test.local', headers: { 'x-token': 'abc' } });
const r1 = await client.post('/items', { name: 'widget' }, { params: { v: 2 } });
assert.equal(r1.status, 200);
assert.equal(r1.data.ok, true);
assert.equal(calls[0].url, 'https://api.test.local/items?v=2');
assert.equal(calls[0].headers['x-token'], 'abc');
await assert.rejects(() => client.get('/fail'), (err) => err.status === 403 && err.data.err === 'denied');
""",
    },
    {
        "split": "train", "repo": "developit/unfetch", "license": "MIT", "file": "src/index.mjs", "is_esm": True,
        "effects": ["XMLHttpRequest network dispatch", "response headers parsing", "Promise resolution/rejection"],
        "exports": ["default"],
        "hint": "Default export `unfetch(url, options)`: fetch polyfill built over `XMLHttpRequest` supporting method, headers, body, credentials, and `.json()`/`.text()`/`.headers`.",
        "oracle_js": """
const unfetch = __cand_default;
const sent = [];
globalThis.XMLHttpRequest = class MockXHR {
  constructor() { this.reqHeaders = {}; this.status = 201; this.statusText = 'Created'; this.responseText = '{"id":7}'; this.responseURL = 'https://ex.test/v1'; }
  open(method, url) { this.method = method; this.url = url; }
  setRequestHeader(k, v) { this.reqHeaders[k] = v; }
  getAllResponseHeaders() { return 'Content-Type: application/json\\r\\nX-Trace: xyz'; }
  getResponseHeader(k) { return ({ 'content-type': 'application/json', 'x-trace': 'xyz' })[k.toLowerCase()] ?? null; }
  send(body) { sent.push({ method: this.method, url: this.url, headers: this.reqHeaders, body }); queueMicrotask(() => this.onload()); }
};
const res = await unfetch('https://ex.test/v1', { method: 'POST', headers: { 'X-Api': '1' }, body: 'hi' });
assert.equal(res.ok, true);
assert.equal(res.status, 201);
assert.equal(res.headers.get('x-trace'), 'xyz');
assert.deepEqual(await res.json(), { id: 7 });
assert.equal(sent[0].method, 'POST');
assert.equal(sent[0].headers['X-Api'], '1');
""",
    },
    {
        "split": "train", "repo": "developit/greenlet", "license": "MIT", "file": "greenlet.js", "is_esm": True,
        "effects": ["Worker/Blob/URL.createObjectURL", "postMessage async RPC"],
        "exports": ["default"],
        "hint": "Default export `greenlet(asyncFunction)`: moves an async function into an inline Web Worker via `Blob` + `URL.createObjectURL` and resolves/rejects RPC Promises via `postMessage`.",
        "oracle_js": """
const greenlet = __cand_default;
const createdBlobs = [];
globalThis.self = globalThis;
globalThis.Blob = class MockBlob { constructor(parts) { this.parts = parts; createdBlobs.push(parts.join('')); } };
globalThis.URL = { createObjectURL: () => 'blob:mock-1' };
globalThis.Worker = class MockWorker {
  constructor(url) { this.url = url; this.onmessage = null; }
  postMessage(msg) {
    const [id, args] = msg;
    queueMicrotask(() => {
      if (args[0] < 0) this.onmessage({ data: [id, 1, 'Error: negative'] });
      else this.onmessage({ data: [id, 0, args[0] * 10] });
    });
  }
};
const fn = greenlet(async (x) => x * 10);
assert.equal(createdBlobs.length, 1);
assert.equal(await fn(4), 40);
await assert.rejects(() => fn(-1), (e) => String(e).includes('negative'));
""",
    },
    {
        "split": "train", "repo": "developit/workerize", "license": "MIT", "file": "src/index.js", "is_esm": True,
        "effects": ["Worker/Blob/URL/setTimeout", "async RPC message correlation"],
        "exports": ["default"],
        "hint": "Default export `workerize(code, options)`: wraps module exports inside a Web Worker with `Blob` URL and exposes async RPC methods plus `.kill()` / `.terminate()`.",
        "oracle_js": """
const workerize = __cand_default;
let terminated = false;
const posted = [];
globalThis.Blob = class MockBlob { constructor(parts) { this.parts = parts; } };
globalThis.URL = { createObjectURL: () => 'blob:w2', revokeObjectURL: () => {} };
globalThis.Worker = class MockWorker {
  constructor() { this.listeners = []; }
  addEventListener(ev, fn) { if (ev === 'message') this.listeners.push(fn); }
  postMessage(msg) {
    posted.push(msg);
    if (msg.type === 'RPC') {
      queueMicrotask(() => {
        for (const fn of this.listeners) fn({ data: { type: 'RPC', id: msg.id, result: msg.params[0] + msg.params[1] } });
      });
    }
  }
  terminate() { terminated = true; }
};
const w = workerize('export function add(a,b){return a+b;}');
assert.equal(await w.add(5, 7), 12);
w.terminate();
assert.equal(terminated, true);
assert.equal(posted[0].method, 'add');
""",
    },
    {
        "split": "train", "repo": "developit/unistore", "license": "MIT", "file": "devtools.js", "is_esm": False,
        "effects": ["window.__REDUX_DEVTOOLS_EXTENSION__ bridge", "store state subscription"],
        "exports": ["default"],
        "hint": "Exports `unistoreDevTools(store)`: connects a Unistore store to Redux DevTools extension, syncing dispatched actions and time-travel state updates.",
        "oracle_js": """
const devtools = __cand_default;
const sent = [];
let subCb = null;
globalThis.window = {
  __REDUX_DEVTOOLS_EXTENSION__: {
    connect() {
      return {
        init(s) { sent.push(['init', s]); },
        send(action, state) { sent.push(['send', action, state]); },
        subscribe(cb) { subCb = cb; },
      };
    }
  }
};
let state = { count: 0 };
const listeners = [];
const store = {
  getState: () => state,
  setState: (next) => { state = Object.assign({}, state, next); listeners.forEach(fn => fn(state)); },
  subscribe: (fn) => listeners.push(fn),
};
devtools(store);
store.setState({ count: 3 }, false, { type: 'INC' });
subCb({ type: 'DISPATCH', state: JSON.stringify({ count: 99 }), payload: { type: 'JUMP_TO_STATE' } });
assert.equal(state.count, 99);
assert.equal(sent[0][0], 'init');
assert.equal(sent[1][0], 'send');
""",
    },
    {
        "split": "train", "repo": "lukeed/escalade", "license": "MIT", "file": "src/async.js", "is_esm": True,
        "effects": ["node:fs readdir/stat", "node:path upward directory traversal"],
        "exports": ["default"],
        "hint": "Default export async `escalade(start, callback)`: traverses parent directories via `fs.readdir` + `fs.stat` until `callback(dir, names)` returns a truthy match.",
        "oracle_js": """
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
const escalade = __cand_default;
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'w23b_esc_'));
const nested = path.join(root, 'a', 'b');
fs.mkdirSync(nested, { recursive: true });
fs.writeFileSync(path.join(root, 'marker.json'), '{}');
try {
  const found = await escalade(nested, (dir, names) => names.includes('marker.json') && 'marker.json');
  assert.equal(found, path.join(root, 'marker.json'));
  const missing = await escalade(nested, () => false);
  assert.equal(missing, undefined);
} finally {
  fs.rmSync(root, { recursive: true, force: true });
}
""",
    },
    {
        "split": "train", "repo": "lukeed/escalade", "license": "MIT", "file": "src/sync.js", "is_esm": True,
        "effects": ["node:fs readdirSync/statSync", "node:path upward directory traversal"],
        "exports": ["default"],
        "hint": "Default export sync `escalade(start, callback)`: synchronously walks parent directories via `fs.readdirSync` + `fs.statSync`.",
        "oracle_js": """
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
const escalade = __cand_default;
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'w23b_escs_'));
const nested = path.join(root, 'x', 'y');
fs.mkdirSync(nested, { recursive: true });
fs.writeFileSync(path.join(root, 'x', 'cfg.toml'), 'ok=1');
try {
  const found = escalade(nested, (dir, names) => names.includes('cfg.toml') && 'cfg.toml');
  assert.equal(found, path.join(root, 'x', 'cfg.toml'));
} finally {
  fs.rmSync(root, { recursive: true, force: true });
}
""",
    },
    {
        "split": "train", "repo": "lukeed/mk-dirs", "license": "MIT", "file": "src/async.js", "is_esm": True,
        "effects": ["node:fs async mkdir/stat", "filesystem directory creation"],
        "exports": ["mkdir"],
        "hint": "Exports async `mkdir(dir)`: recursively creates directories using `fs.mkdir` and `fs.stat`.",
        "oracle_js": """
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
const { mkdir } = __cand_ns;
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'w23b_mkd_'));
const target = path.join(root, 'one', 'two', 'three');
try {
  const res = await mkdir('one/two/three', { cwd: root });
  assert.equal(res, target);
  assert.equal(fs.statSync(target).isDirectory(), true);
} finally {
  fs.rmSync(root, { recursive: true, force: true });
}
""",
    },
    {
        "split": "train", "repo": "lukeed/mk-dirs", "license": "MIT", "file": "src/sync.js", "is_esm": True,
        "effects": ["node:fs sync mkdirSync/statSync", "filesystem directory creation"],
        "exports": ["mkdir"],
        "hint": "Exports sync `mkdir(dir)`: synchronously creates nested directories via `fs.mkdirSync`.",
        "oracle_js": """
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
const { mkdir } = __cand_ns;
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'w23b_mkds_'));
const target = path.join(root, 'p', 'q', 'r');
try {
  assert.equal(mkdir('p/q/r', { cwd: root }), target);
  assert.equal(fs.existsSync(target), true);
} finally {
  fs.rmSync(root, { recursive: true, force: true });
}
""",
    },
    {
        "split": "train", "repo": "lukeed/premove", "license": "MIT", "file": "src/async.js", "is_esm": True,
        "effects": ["node:fs recursive unlink & rmdir", "filesystem deletion"],
        "exports": ["premove"],
        "hint": "Exports async `premove(path)`: recursively deletes files and directories asynchronously.",
        "oracle_js": """
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
const { premove } = __cand_ns;
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'w23b_prm_'));
const sub = path.join(root, 'sub');
fs.mkdirSync(sub, { recursive: true });
fs.writeFileSync(path.join(sub, 'a.txt'), 'hello');
await premove(root);
assert.equal(fs.existsSync(root), false);
""",
    },
    {
        "split": "train", "repo": "lukeed/premove", "license": "MIT", "file": "src/sync.js", "is_esm": True,
        "effects": ["node:fs recursive unlinkSync & rmdirSync", "filesystem deletion"],
        "exports": ["premove"],
        "hint": "Exports sync `premove(path)`: synchronously removes nested directories and files.",
        "oracle_js": """
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
const { premove } = __cand_ns;
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'w23b_prms_'));
fs.mkdirSync(path.join(root, 'd1', 'd2'), { recursive: true });
fs.writeFileSync(path.join(root, 'd1', 'd2', 'f.txt'), 'data');
premove(root);
assert.equal(fs.existsSync(root), false);
""",
    },
    {
        "split": "train", "repo": "lukeed/totalist", "license": "MIT", "file": "src/async.js", "is_esm": True,
        "effects": ["node:fs async directory walk", "callback side-effect per file"],
        "exports": ["totalist"],
        "hint": "Exports async `totalist(dir, callback, prefix)`: recursively walks a directory and invokes `callback(relPath, absPath, stats)` for every file.",
        "oracle_js": """
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
const { totalist } = __cand_ns;
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'w23b_tot_'));
fs.mkdirSync(path.join(root, 'sub'), { recursive: true });
fs.writeFileSync(path.join(root, 'a.js'), '1');
fs.writeFileSync(path.join(root, 'sub', 'b.js'), '22');
const seen = [];
try {
  await totalist(root, (rel, abs, stats) => { seen.push([rel, stats.size]); });
  seen.sort((x, y) => x[0].localeCompare(y[0]));
  assert.deepEqual(seen, [['a.js', 1], [path.join('sub', 'b.js'), 2]]);
} finally {
  fs.rmSync(root, { recursive: true, force: true });
}
""",
    },
    {
        "split": "train", "repo": "lukeed/totalist", "license": "MIT", "file": "src/sync.js", "is_esm": True,
        "effects": ["node:fs sync directory walk", "callback side-effect per file"],
        "exports": ["totalist"],
        "hint": "Exports sync `totalist(dir, callback, prefix)`: synchronously walks a directory tree and calls `callback(relPath, absPath, stats)`.",
        "oracle_js": """
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
const { totalist } = __cand_ns;
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'w23b_tots_'));
fs.mkdirSync(path.join(root, 'nested'), { recursive: true });
fs.writeFileSync(path.join(root, 'x.txt'), 'abc');
fs.writeFileSync(path.join(root, 'nested', 'y.txt'), 'defg');
const files = [];
try {
  totalist(root, (rel) => files.push(rel));
  files.sort();
  assert.deepEqual(files, [path.join('nested', 'y.txt'), 'x.txt']);
} finally {
  fs.rmSync(root, { recursive: true, force: true });
}
""",
    },
    {
        "split": "train", "repo": "lukeed/throttles", "license": "MIT", "file": "src/single.js", "is_esm": True,
        "effects": ["async concurrency limiter", "Promise queue & active count tracking"],
        "exports": ["default"],
        "hint": "Default export `throttles(limit)`: returns `[add, done]` tuple to bound concurrent tasks.",
        "oracle_js": """
const throttles = __cand_default;
const [add, done] = throttles(2);
let active = 0, maxActive = 0;
const finished = [];
await new Promise((resolve) => {
  for (let i = 0; i < 5; i++) {
    add(() => {
      active++;
      maxActive = Math.max(maxActive, active);
      setTimeout(() => {
        finished.push(i);
        active--;
        done();
        if (finished.length === 5) resolve();
      }, 10);
    });
  }
});
assert.equal(maxActive, 2);
assert.equal(finished.length, 5);
""",
    },
    {
        "split": "train", "repo": "lukeed/throttles", "license": "MIT", "file": "src/priority.js", "is_esm": True,
        "effects": ["priority async task queue", "concurrency bounding"],
        "exports": ["default"],
        "hint": "Default export `throttles(limit)`: returns `[add, done]` tuple supporting `add(fn, isHighPriority)`.",
        "oracle_js": """
const throttles = __cand_default;
const [add, done] = throttles(1);
const order = [];
await new Promise((resolve) => {
  add(() => setTimeout(() => { order.push('first'); done(); }, 15));
  add(() => setTimeout(() => { order.push('low'); done(); if (order.length === 3) resolve(); }, 5), false);
  add(() => setTimeout(() => { order.push('high'); done(); if (order.length === 3) resolve(); }, 5), true);
});
assert.deepEqual(order, ['first', 'high', 'low']);
""",
    },
    {
        "split": "train", "repo": "lukeed/polka", "license": "MIT", "file": "packages/send-type/index.js", "is_esm": False,
        "effects": ["HTTP ServerResponse mutation", "Content-Type/Content-Length headers & statusCode"],
        "exports": ["default"],
        "hint": "Exports `send(res, code, data, headers)`: mutates Node HTTP `ServerResponse` status, JSON/Buffer headers, and calls `res.end(data)`.",
        "oracle_js": """
const send = __cand_default;
const headers = {};
let ended = null;
const res = {
  statusCode: 0,
  getHeader: (k) => headers[k.toLowerCase()],
  setHeader: (k, v) => { headers[k.toLowerCase()] = v; },
  writeHead: (c, h) => { res.statusCode = c; Object.assign(headers, h); },
  end: (body) => { ended = body; },
};
send(res, 201, { created: true }, { 'x-req': '7' });
assert.equal(res.statusCode, 201);
assert.equal(headers['content-type'], 'application/json;charset=utf-8');
assert.equal(headers['x-req'], '7');
assert.equal(ended, '{"created":true}');
""",
    },
    {
        "split": "train", "repo": "lukeed/polka", "license": "MIT", "file": "packages/url/index.js", "is_esm": False,
        "effects": ["HTTP req._parsedUrl caching", "URL pathname/query parsing"],
        "exports": ["default"],
        "hint": "Exports `parseUrl(req)`: parses `req.url` into pathname/query/search and caches on `req._parsedUrl`.",
        "oracle_js": """
const parse = __cand_default;
const req = { url: '/users/42?role=admin&page=2' };
const p1 = parse(req);
assert.equal(p1.pathname, '/users/42');
assert.equal(p1.query, 'role=admin&page=2');
const p2 = parse(req);
assert.equal(p1, p2);
""",
    },
    {
        "split": "train", "repo": "lukeed/kleur", "license": "MIT", "file": "index.mjs", "is_esm": True,
        "effects": ["process.env / TTY inspection", "ANSI escape sequence formatting"],
        "exports": ["default", "red", "bold", "green"],
        "hint": "Exports `kleur` chainable ANSI colorizer (`red`, `bold`, `green`, etc.) reacting to `enabled` and `process.env`.",
        "oracle_js": """
const kleur = __cand_default;
kleur.enabled = true;
const s = kleur.bold().red('FAIL');
assert.ok(s.includes('\\x1b[1m') && s.includes('\\x1b[31m') && s.includes('FAIL'));
kleur.enabled = false;
assert.equal(kleur.green('OK'), 'OK');
kleur.enabled = true;
""",
    },
    {
        "split": "train", "repo": "mafintosh/thunky", "license": "MIT", "file": "index.js", "is_esm": False,
        "effects": ["stateful once-only async callback memoization", "process.nextTick scheduling"],
        "exports": ["default"],
        "hint": "Exports `thunky(fn)`: memoizes an async `(cb) => ...` initializer so `fn` runs only once across concurrent and subsequent callers.",
        "oracle_js": """
const thunky = __cand_default;
let calls = 0;
const getVal = thunky((cb) => {
  calls++;
  setTimeout(() => cb(null, 42), 10);
});
const results = await Promise.all([
  new Promise((res, rej) => getVal((e, v) => e ? rej(e) : res(v))),
  new Promise((res, rej) => getVal((e, v) => e ? rej(e) : res(v))),
]);
const third = await new Promise((res, rej) => getVal((e, v) => e ? rej(e) : res(v)));
assert.deepEqual(results, [42, 42]);
assert.equal(third, 42);
assert.equal(calls, 1);
""",
    },
    {
        "split": "train", "repo": "mafintosh/thunky", "license": "MIT", "file": "promise.js", "is_esm": False,
        "effects": ["stateful async Promise memoization", "error retry reset"],
        "exports": ["default"],
        "hint": "Exports `thunky(asyncFn)`: memoizes a Promise-returning function while allowing retries if the promise rejects.",
        "oracle_js": """
const thunkyP = __cand_default;
let calls = 0;
const load = thunkyP(async () => {
  calls++;
  if (calls === 1) throw new Error('transient');
  return 'ok-' + calls;
});
await assert.rejects(() => load(), /transient/);
assert.equal(await load(), 'ok-2');
assert.equal(await load(), 'ok-2');
assert.equal(calls, 2);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/make-dir", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["node:fs/promises mkdir", "node:fs mkdirSync with permissions mode"],
        "exports": ["makeDirectory", "makeDirectorySync"],
        "hint": "Exports `makeDirectory` and `makeDirectorySync`: recursively creates directories via `fs` / `fsPromises` with custom `mode` support.",
        "oracle_js": """
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
const { makeDirectory, makeDirectorySync } = __cand_ns;
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'w23b_md_'));
try {
  const p1 = await makeDirectory(path.join(root, 'async', 'nested'));
  const p2 = makeDirectorySync(path.join(root, 'sync', 'nested'));
  assert.equal(fs.statSync(p1).isDirectory(), true);
  assert.equal(fs.statSync(p2).isDirectory(), true);
} finally {
  fs.rmSync(root, { recursive: true, force: true });
}
""",
    },
    {
        "split": "train", "repo": "sindresorhus/quick-lru", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["stateful LRU cache eviction", "onEviction callback & TTL expiration"],
        "exports": ["default"],
        "hint": "Default export `QuickLRU`: `Map`-compatible LRU cache supporting `maxSize`, `maxAge`, and `onEviction(key, value)` side effects.",
        "oracle_js": """
const QuickLRU = __cand_default;
const evicted = [];
const lru = new QuickLRU({ maxSize: 2, onEviction: (k, v) => evicted.push([k, v]) });
lru.set('a', 1);
lru.set('b', 2);
assert.equal(lru.get('a'), 1); // 'a' becomes MRU, 'b' is LRU
lru.set('c', 3); // evicts 'b'
assert.equal(lru.has('b'), false);
assert.equal(lru.get('a'), 1);
assert.equal(lru.get('c'), 3);
assert.deepEqual(evicted, [['b', 2]]);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/p-defer", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["deferred Promise settlement", "external resolve/reject control"],
        "exports": ["default"],
        "hint": "Default export `pDefer()`: creates `{ promise, resolve, reject }` deferred Promise object.",
        "oracle_js": """
const pDefer = __cand_default;
const d1 = pDefer();
setTimeout(() => d1.resolve('done'), 10);
assert.equal(await d1.promise, 'done');
const d2 = pDefer();
setTimeout(() => d2.reject(new Error('boom')), 5);
await assert.rejects(() => d2.promise, /boom/);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/p-do-whilst", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["async do-while loop", "sequential side-effect accumulation"],
        "exports": ["default"],
        "hint": "Default export async `pDoWhilst(action, condition)`: repeatedly awaits `action(prev)` while `condition(val)` holds.",
        "oracle_js": """
const pDoWhilst = __cand_default;
const trace = [];
let n = 0;
const finalVal = await pDoWhilst(async () => {
  await new Promise(r => setTimeout(r, 5));
  n++;
  trace.push(n);
  return n;
}, (v) => v < 3);
assert.equal(finalVal, 3);
assert.deepEqual(trace, [1, 2, 3]);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/p-forever", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["async continuation loop", "Symbol.end termination sentinel"],
        "exports": ["default"],
        "hint": "Default export async `pForever(fn, initialValue)`: loops awaiting `fn(prev)` until `pForever.end` sentinel is returned.",
        "oracle_js": """
const pForever = __cand_default;
const steps = [];
await pForever(async (i) => {
  steps.push(i);
  await new Promise(r => setTimeout(r, 5));
  return i >= 3 ? pForever.end : i + 1;
}, { initialValue: 1 });
assert.deepEqual(steps, [1, 2, 3]);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/p-pipe", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["async Promise composition pipeline", "sequential side effects"],
        "exports": ["default"],
        "hint": "Default export `pPipe(...fns)`: composes async/sync functions into a sequential pipeline.",
        "oracle_js": """
const pPipe = __cand_default;
const log = [];
const run = pPipe(
  async (x) => { log.push('s1'); return x + 2; },
  async (x) => { log.push('s2'); return x * 3; },
  (x) => { log.push('s3'); return x - 1; }
);
assert.equal(await run(4), 17);
assert.deepEqual(log, ['s1', 's2', 's3']);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/p-reduce", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["async iterable reduction", "Promise resolution per step"],
        "exports": ["default"],
        "hint": "Default export async `pReduce(iterable, reducer, initialValue)`: awaits Promises in `iterable` and reduces sequentially.",
        "oracle_js": """
const pReduce = __cand_default;
const items = [Promise.resolve(2), 5, new Promise(r => setTimeout(() => r(8), 5))];
const order = [];
const total = await pReduce(items, async (acc, val, idx) => {
  order.push([idx, val]);
  return acc + val;
}, 10);
assert.equal(total, 25);
assert.deepEqual(order, [[0, 2], [1, 5], [2, 8]]);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/p-reflect", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["async Promise settlement capture", "fulfillment vs rejection inspection"],
        "exports": ["default", "isFulfilled", "isRejected"],
        "hint": "Exports `pReflect(promise)`, `isFulfilled`, `isRejected`: converts Promise settlement into `{isFulfilled, isRejected, value/reason}`.",
        "oracle_js": """
const pReflect = __cand_default;
const { isFulfilled, isRejected } = __cand_ns;
const r1 = await pReflect(Promise.resolve('ok'));
const r2 = await pReflect(Promise.reject(new Error('nope')));
assert.equal(isFulfilled(r1), true);
assert.equal(r1.value, 'ok');
assert.equal(isRejected(r2), true);
assert.match(r2.reason.message, /nope/);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/p-series", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["sequential async task execution", "strict execution order"],
        "exports": ["default"],
        "hint": "Default export async `pSeries(tasks)`: executes Promise-returning task functions strictly one after another.",
        "oracle_js": """
const pSeries = __cand_default;
const events = [];
const res = await pSeries([
  async () => { events.push('start1'); await new Promise(r => setTimeout(r, 10)); events.push('end1'); return 1; },
  async () => { events.push('start2'); return 2; },
]);
assert.deepEqual(res, [1, 2]);
assert.deepEqual(events, ['start1', 'end1', 'start2']);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/p-some", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["async race-N Promise combinator", "AggregateError & FilterError handling"],
        "exports": ["default", "pEvery", "FilterError"],
        "hint": "Exports `pSome(iterable, {count, filter})` and `pEvery`: resolves as soon as `count` promises fulfill and match filter, or rejects with `AggregateError`.",
        "oracle_js": """
const pSome = __cand_default;
const res = await pSome([
  new Promise(r => setTimeout(() => r('slow'), 40)),
  Promise.resolve('fast1'),
  Promise.reject(new Error('bad')),
  Promise.resolve('fast2'),
], { count: 2 });
assert.deepEqual(res, ['fast1', 'fast2']);
await assert.rejects(() => pSome([Promise.reject(new Error('e1')), Promise.reject(new Error('e2'))], { count: 1 }));
""",
    },
    {
        "split": "train", "repo": "sindresorhus/p-wait-for", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["setTimeout/clearTimeout polling", "AbortSignal & TimeoutError"],
        "exports": ["default", "TimeoutError"],
        "hint": "Exports async `pWaitFor(condition, {interval, timeout, signal})` and `TimeoutError`: polls async condition until truthy or timed out/aborted.",
        "oracle_js": """
const pWaitFor = __cand_default;
const { TimeoutError } = __cand_ns;
let ready = 0;
setTimeout(() => { ready = 1; }, 25);
await pWaitFor(() => ready === 1, { interval: 8, timeout: 300 });
assert.equal(ready, 1);
await assert.rejects(() => pWaitFor(() => false, { interval: 8, timeout: 30 }), (e) => e instanceof TimeoutError);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/p-whilst", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["async while loop", "mutating state predicate"],
        "exports": ["default"],
        "hint": "Default export async `pWhilst(condition, action)`: awaits `action()` repeatedly while `condition()` returns truthy.",
        "oracle_js": """
const pWhilst = __cand_default;
let count = 0;
const log = [];
await pWhilst(() => count < 3, async () => {
  await new Promise(r => setTimeout(r, 5));
  count++;
  log.push(count);
});
assert.deepEqual(log, [1, 2, 3]);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/execa", "license": "MIT", "file": "lib/ipc/reference.js", "is_esm": True,
        "effects": ["IPC channel ref/unref counter state", "subprocess reference tracking"],
        "exports": ["addReference", "removeReference", "undoAddedReferences", "redoAddedReferences"],
        "hint": "Exports IPC reference tracking helpers (`addReference`, `removeReference`, `undoAddedReferences`, `redoAddedReferences`) managing `channel.refCounted()`/`unrefCounted()`.",
        "oracle_js": """
const { addReference, removeReference, undoAddedReferences, redoAddedReferences } = __cand_ns;
let refs = 0, unrefs = 0;
const ch = { refCounted: () => refs++, unrefCounted: () => unrefs++ };
const r1 = Symbol('r1');
addReference(ch, r1);
undoAddedReferences(ch, true);
assert.equal(unrefs, 2);
redoAddedReferences(ch, true);
assert.equal(refs, 3);
removeReference(ch, r1);
assert.equal(unrefs, 3);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/execa", "license": "MIT", "file": "lib/resolve/wait-stream.js", "is_esm": True,
        "effects": ["node:stream/promises finished()", "stream close/error handling"],
        "exports": ["waitForStream"],
        "hint": "Exports async `waitForStream(stream, fdNumber, streamInfo, opts)`: awaits `stream/promises.finished(stream)` while handling premature stdin close/abort.",
        "oracle_js": """
import { PassThrough } from 'node:stream';
const { waitForStream } = __cand_ns;
const pt = new PassThrough();
const streamInfo = {
  exitPromise: Promise.resolve(),
  originalStreams: [null, pt],
  subprocess: { stdin: null, exitCode: 0, signalCode: null },
  fileDescriptors: [
    { stdioItems: [{ type: 'pipe' }], direction: 'input' },
    { stdioItems: [{ type: 'pipe' }], direction: 'output' },
  ],
};
const p = waitForStream(pt, 1, streamInfo, { isSameDirection: true });
pt.end('hello');
pt.resume();
await p;
assert.equal(pt.writableEnded, true);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/execa", "license": "MIT", "file": "lib/transform/run-async.js", "is_esm": True,
        "effects": ["async generator stream transform", "callbackify & stream write/destroy"],
        "exports": ["pushChunks", "transformChunk", "finalChunks", "destroyTransform"],
        "hint": "Exports async stream transform helpers (`transformChunk`, `finalChunks`, `pushChunks`, `destroyTransform`) driving async generator pipelines.",
        "oracle_js": """
const { transformChunk, finalChunks } = __cand_ns;
const gens = [
  { transform: async function * (c) { yield c.toUpperCase(); }, final: async function * () { yield 'END'; } }
];
const out = [];
for await (const c of transformChunk('abc', gens, 0)) out.push(c);
for await (const c of finalChunks(gens)) out.push(c);
assert.deepEqual(out, ['ABC', 'END']);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/execa", "license": "MIT", "file": "lib/utils/abort-signal.js", "is_esm": True,
        "effects": ["node:events once(signal, 'abort')", "AbortController signal racing"],
        "exports": ["onAbortedSignal", "validateAbortSignal"],
        "hint": "Exports `onAbortedSignal(mainSignal, stopSignal)` and `validateAbortSignal(signal, optionName)` using `node:events` `once()`.",
        "oracle_js": """
const { onAbortedSignal, validateAbortSignal } = __cand_ns;
assert.throws(() => validateAbortSignal(123, 'cancelSignal'), TypeError);
const main = new AbortController();
const stop = new AbortController();
const p = onAbortedSignal(main.signal, stop.signal);
main.abort();
await p;
""",
    },
    {
        "split": "train", "repo": "sindresorhus/execa", "license": "MIT", "file": "lib/utils/max-listeners.js", "is_esm": True,
        "effects": ["EventEmitter setMaxListeners mutation", "AbortSignal cleanup listener"],
        "exports": ["incrementMaxListeners"],
        "hint": "Exports `incrementMaxListeners(emitter, inc, signal)`: increments EventEmitter maxListeners and decrements via `addAbortListener` when aborted.",
        "oracle_js": """
import { EventEmitter } from 'node:events';
const { incrementMaxListeners } = __cand_ns;
const ee = new EventEmitter();
ee.setMaxListeners(10);
const ac = new AbortController();
incrementMaxListeners(ee, 5, ac.signal);
assert.equal(ee.getMaxListeners(), 15);
ac.abort();
assert.equal(ee.getMaxListeners(), 10);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/execa", "license": "MIT", "file": "lib/transform/run-sync.js", "is_esm": True,
        "effects": ["sync generator stream transform", "stream write/callback coordination"],
        "exports": ["pushChunksSync", "runTransformSync", "transformChunkSync", "finalChunksSync"],
        "hint": "Exports synchronous stream transform pipeline helpers (`runTransformSync`, `transformChunkSync`, `finalChunksSync`, `pushChunksSync`).",
        "oracle_js": """
const { runTransformSync } = __cand_ns;
const gens = [
  { transform: function * (c) { yield c + '!'; }, final: function * () { yield 'DONE'; } }
];
const out = [...runTransformSync(gens, ['a', 'b'])];
assert.deepEqual(out, ['a!', 'b!', 'DONE']);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/execa", "license": "MIT", "file": "lib/utils/deferred.js", "is_esm": True,
        "effects": ["deferred Promise factory", "external resolve/reject handles"],
        "exports": ["createDeferred"],
        "hint": "Exports `createDeferred()`: returns a Promise instance with `.resolve` and `.reject` attached.",
        "oracle_js": """
const { createDeferred } = __cand_ns;
const d = createDeferred();
setTimeout(() => d.resolve(99), 5);
assert.equal(await d, 99);
""",
    },

    # ======================== EVAL (15 strictly repo-disjoint modules) ========================
    {
        "split": "eval", "repo": "lukeed/sockette", "license": "MIT", "file": "src/index.js", "is_esm": True,
        "effects": ["WebSocket lifecycle & events", "setTimeout reconnect backoff"],
        "exports": ["default"],
        "hint": "Default export `sockette(url, opts)`: WebSocket wrapper managing `open`, `send`, `json`, `close`, and `setTimeout`-based auto-reconnect.",
        "oracle_js": """
const sockette = __cand_default;
const sockets = [];
globalThis.WebSocket = class MockWS {
  constructor(url, protocols) { this.url = url; this.protocols = protocols; this.sent = []; sockets.push(this); }
  send(d) { this.sent.push(d); }
  close(c, r) { this.closed = [c, r]; }
};
const events = [];
const ws = sockette('wss://stream.test/ws', {
  timeout: 15,
  maxAttempts: 2,
  onopen: () => events.push('open'),
  onmessage: (e) => events.push('msg:' + e.data),
  onreconnect: () => events.push('reconnect'),
});
sockets[0].onopen({});
ws.json({ ping: 1 });
sockets[0].onmessage({ data: 'pong' });
sockets[0].onclose({ code: 1006 });
await new Promise(r => setTimeout(r, 40));
assert.equal(sockets[0].sent[0], '{"ping":1}');
assert.deepEqual(events, ['open', 'msg:pong', 'reconnect']);
assert.equal(sockets.length, 2);
ws.close(1000, 'bye');
""",
    },
    {
        "split": "eval", "repo": "sindresorhus/p-cancelable", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["Cancelable Promise", "onCancel hooks & AbortSignal"],
        "exports": ["default", "CancelError"],
        "hint": "Exports `PCancelable` and `CancelError`: Promise subclass supporting `.cancel(reason)`, `onCancel(cb)`, and `onCancel.shouldReject`.",
        "oracle_js": """
const PCancelable = __cand_default;
const { CancelError } = __cand_ns;
let cleaned = false;
const p = new PCancelable((resolve, reject, onCancel) => {
  const t = setTimeout(() => resolve('late'), 200);
  onCancel(() => { clearTimeout(t); cleaned = true; });
});
p.cancel('user aborted');
assert.equal(p.isCanceled, true);
assert.equal(cleaned, true);
await assert.rejects(() => p, (e) => e instanceof CancelError && /user aborted/.test(e.message));
""",
    },
    {
        "split": "eval", "repo": "sindresorhus/p-debounce", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["setTimeout/clearTimeout debouncing", "shared Promise resolution"],
        "exports": ["default"],
        "hint": "Default export `pDebounce(fn, wait, options)`: debounces async functions using `setTimeout`/`clearTimeout`, returning a Promise resolved with the latest call.",
        "oracle_js": """
const pDebounce = __cand_default;
let calls = 0;
const debounced = pDebounce(async (x) => { calls++; return x * 2; }, 25);
const p1 = debounced(3);
const p2 = debounced(5);
const [r1, r2] = await Promise.all([p1, p2]);
assert.equal(calls, 1);
assert.equal(r1, 10);
assert.equal(r2, 10);
""",
    },
    {
        "split": "eval", "repo": "sindresorhus/p-each-series", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["sequential async side-effect iteration", "Promise resolution"],
        "exports": ["default"],
        "hint": "Default export async `pEachSeries(iterable, iterator)`: sequentially awaits `iterator(element, index)` and returns the original elements.",
        "oracle_js": """
const pEachSeries = __cand_default;
const log = [];
const res = await pEachSeries([Promise.resolve('a'), 'b', 'c'], async (el, idx) => {
  await new Promise(r => setTimeout(r, 5));
  log.push(idx + ':' + el);
});
assert.equal(res.length, 3);
assert.deepEqual(log, ['0:a', '1:b', '2:c']);
""",
    },
    {
        "split": "eval", "repo": "sindresorhus/p-map-series", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["sequential async mapping", "ordered async side effects"],
        "exports": ["default"],
        "hint": "Default export async `pMapSeries(iterable, mapper)`: sequentially maps each resolved element through async `mapper(el, index)`.",
        "oracle_js": """
const pMapSeries = __cand_default;
const seen = [];
const out = await pMapSeries([10, Promise.resolve(20), 30], async (v, i) => {
  await new Promise(r => setTimeout(r, 5));
  seen.push(v);
  return v + i;
});
assert.deepEqual(seen, [10, 20, 30]);
assert.deepEqual(out, [10, 21, 32]);
""",
    },
    {
        "split": "eval", "repo": "sindresorhus/p-throttle", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["setTimeout rate-limiting", "AbortSignal cancellation & onDelay hook"],
        "exports": ["default", "AbortError"],
        "hint": "Exports `pThrottle({limit, interval, strict, signal, onDelay})` and `AbortError`: rate-limits async function invocations over sliding intervals.",
        "oracle_js": """
const pThrottle = __cand_default;
const delayed = [];
const throttle = pThrottle({ limit: 2, interval: 40, onDelay: (...args) => delayed.push(args) });
const fn = throttle(async (x) => x * 3);
const res = await Promise.all([fn(1), fn(2), fn(3)]);
assert.deepEqual(res, [3, 6, 9]);
assert.equal(delayed.length, 1);
""",
    },
    {
        "split": "eval", "repo": "sindresorhus/p-timeout", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["setTimeout/clearTimeout", "AbortSignal & TimeoutError fallback"],
        "exports": ["default", "TimeoutError"],
        "hint": "Exports `pTimeout(promise, options)` and `TimeoutError`: rejects or executes fallback if `promise` does not settle within `milliseconds`.",
        "oracle_js": """
const pTimeout = __cand_default;
const { TimeoutError } = __cand_ns;
const fast = await pTimeout(Promise.resolve('yes'), { milliseconds: 100 });
assert.equal(fast, 'yes');
await assert.rejects(
  () => pTimeout(new Promise(r => setTimeout(() => r('late'), 200)), { milliseconds: 15 }),
  (e) => e instanceof TimeoutError
);
const fb = await pTimeout(new Promise(r => setTimeout(() => r('late'), 200)), { milliseconds: 15, fallback: () => 'fallback-val' });
assert.equal(fb, 'fallback-val');
""",
    },
    {
        "split": "eval", "repo": "sindresorhus/path-exists", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["node:fs/promises access()", "node:fs accessSync()"],
        "exports": ["pathExists", "pathExistsSync"],
        "hint": "Exports `pathExists(path)` and `pathExistsSync(path)` checking filesystem existence via `fsPromises.access` / `fs.accessSync`.",
        "oracle_js": """
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
const { pathExists, pathExistsSync } = __cand_ns;
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'w23b_pe_'));
const fp = path.join(tmp, 'file.txt');
fs.writeFileSync(fp, 'ok');
try {
  assert.equal(await pathExists(fp), true);
  assert.equal(await pathExists(path.join(tmp, 'missing.txt')), false);
  assert.equal(pathExistsSync(fp), true);
  assert.equal(pathExistsSync(path.join(tmp, 'missing.txt')), false);
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}
""",
    },
    {
        "split": "eval", "repo": "sindresorhus/emittery", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["async EventEmitter", "AbortSignal, once(), meta-events, serial emit"],
        "exports": ["default"],
        "hint": "Default export `Emittery`: async event emitter supporting `on`, `once`, `emit`, `emitSerial`, `events` async iterator, and `AbortSignal`.",
        "oracle_js": """
const Emittery = __cand_default;
const ee = new Emittery();
const log = [];
const ac = new AbortController();
const off = ee.on('data', async ({ data }) => { await new Promise(r => setTimeout(r, 5)); log.push('on:' + data); }, { signal: ac.signal });
const onceP = ee.once('ready');
await ee.emitSerial('data', 1);
await ee.emit('ready', 'go');
assert.equal((await onceP).data, 'go');
ac.abort();
await ee.emit('data', 2);
assert.deepEqual(log, ['on:1']);
off();
""",
    },
    {
        "split": "eval", "repo": "component/emitter", "license": "MIT", "file": "index.js", "is_esm": False,
        "effects": ["EventEmitter mixin", "on/once/off/emit listener state"],
        "exports": ["default"],
        "hint": "Exports `Emitter(obj)`: event emitter constructor and object mixin providing `.on`, `.once`, `.off`, `.emit`, `.listeners`, `.hasListeners`.",
        "oracle_js": """
const Emitter = __cand_default;
const target = Emitter({});
const seen = [];
target.on('msg', (v) => seen.push('on:' + v));
target.once('msg', (v) => seen.push('once:' + v));
target.emit('msg', 1);
target.emit('msg', 2);
assert.deepEqual(seen, ['on:1', 'once:1', 'on:2']);
assert.equal(target.hasListeners('msg'), true);
target.off('msg');
assert.equal(target.hasListeners('msg'), false);
""",
    },
    {
        "split": "eval", "repo": "primus/eventemitter3", "license": "MIT", "file": "index.js", "is_esm": False,
        "effects": ["EventEmitter3 listener table", "context binding & once/removeListener"],
        "exports": ["default"],
        "hint": "Exports `EventEmitter`: fast Node-compatible EventEmitter with `on`, `once`, `emit`, `removeListener`, `eventNames`, and bound `context`.",
        "oracle_js": """
const EventEmitter = __cand_default;
const ee = new EventEmitter();
const ctx = { tag: 'C' };
const out = [];
ee.on('ev', function(x) { out.push(this.tag + ':' + x); }, ctx);
ee.once('ev', (x) => out.push('once:' + x));
assert.equal(ee.emit('ev', 7), true);
assert.equal(ee.emit('ev', 8), true);
assert.deepEqual(out, ['C:7', 'once:7', 'C:8']);
assert.deepEqual(ee.eventNames(), ['ev']);
ee.removeAllListeners('ev');
assert.equal(ee.emit('ev', 9), false);
""",
    },
    {
        "split": "eval", "repo": "tj/co", "license": "MIT", "file": "index.js", "is_esm": False,
        "effects": ["generator coroutine runner", "async yield Promise/thunk/error propagation"],
        "exports": ["default", "wrap"],
        "hint": "Exports `co(gen)` and `co.wrap(fn)`: drives generator functions yielding Promises, thunks, arrays, and objects into a Promise.",
        "oracle_js": """
const co = __cand_default;
const out = await co(function * () {
  const a = yield Promise.resolve(10);
  const b = yield (cb) => setTimeout(() => cb(null, 5), 5);
  const pair = yield [Promise.resolve(1), Promise.resolve(2)];
  return a + b + pair[0] + pair[1];
});
assert.equal(out, 18);
const wrapped = co.wrap(function * (x) {
  try { yield Promise.reject(new Error('boom')); } catch (e) { return x + ':' + e.message; }
});
assert.equal(await wrapped('caught'), 'caught:boom');
""",
    },
    {
        "split": "eval", "repo": "dominictarr/through", "license": "MIT", "file": "index.js", "is_esm": False,
        "effects": ["Node Stream readable/writable transform", "backpressure pause/resume & data/end events"],
        "exports": ["default"],
        "hint": "Exports `through(write, end, opts)`: creates a paused-aware readable/writable Node Stream transform emitting `data` and `end` events.",
        "oracle_js": """
const through = __cand_default;
const seen = [];
let ended = false;
const s = through(
  function(chunk) { this.queue(String(chunk).toUpperCase()); },
  function() { this.queue('!'); this.queue(null); }
);
s.on('data', (d) => seen.push(d));
s.on('end', () => { ended = true; });
s.write('ab');
s.pause();
s.write('cd');
assert.deepEqual(seen, ['AB']);
s.resume();
s.end();
assert.equal(ended, true);
assert.deepEqual(seen, ['AB', 'CD', '!']);
""",
    },
    {
        "split": "eval", "repo": "sindresorhus/yocto-queue", "license": "MIT", "file": "index.js", "is_esm": True,
        "effects": ["stateful FIFO linked queue", "drain iterator & size mutation"],
        "exports": ["default"],
        "hint": "Default export `Queue`: O(1) linked FIFO queue with `enqueue`, `dequeue`, `peek`, `clear`, `size`, and `drain()` generator.",
        "oracle_js": """
const Queue = __cand_default;
const q = new Queue();
q.enqueue('first');
q.enqueue('second');
q.enqueue('third');
assert.equal(q.size, 3);
assert.equal(q.peek(), 'first');
assert.equal(q.dequeue(), 'first');
assert.deepEqual([...q.drain()], ['second', 'third']);
assert.equal(q.size, 0);
assert.equal(q.dequeue(), undefined);
""",
    },
    {
        "split": "eval", "repo": "developit/stockroom", "license": "MIT", "file": "src/util.js", "is_esm": True,
        "effects": ["stateful store patch mutation", "nested key deletion & merge"],
        "exports": ["assign", "applyUpdate", "diff"],
        "hint": "Exports `assign`, `applyUpdate`, and `diff`: applies nested state updates with `undefined` key deletion for worker store syncing.",
        "oracle_js": """
const { assign, applyUpdate, diff } = __cand_ns;
const s0 = { user: { name: 'Ada', role: 'user' }, count: 1 };
const s1 = applyUpdate(s0, { user: { role: 'admin' }, count: undefined });
assert.deepEqual(s1, { user: { name: 'Ada', role: 'admin' } });
assert.equal(s0.count, 1);
assert.deepEqual(assign({ a: 1 }, { b: 2 }), { a: 1, b: 2 });
assert.deepEqual(diff({ a: 2 }, { a: 1 }), { a: 2 });
""",
    },
]


def _build_one_fx_js(job: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    idx, spec = job
    split = spec["split"]
    repo = spec["repo"]
    repo_dir, commit = lib.ensure_oss_repo(repo)
    src_path = repo_dir / spec["file"]
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing {src_path}")

    original = _strip_js_comments_if_needed(src_path.read_text(encoding="utf-8", errors="ignore"))
    is_esm = bool(spec["is_esm"])
    minified = lib.minify_js_with_terser(original, is_esm=is_esm)

    # Verify BOTH minified and original pass Acorn + executable Node side-effect oracle!
    read_orig = lib.check_js_acorn_and_readability(original, min_lines=4)
    if not (read_orig.get("valid") and read_orig.get("readable")):
        raise RuntimeError(f"Original readability check failed for {repo}/{spec['file']}: {read_orig}")

    orig_oracle = lib.run_js_oracle_suite(original, spec["oracle_js"], is_esm=is_esm)
    if not orig_oracle.get("passed"):
        raise RuntimeError(f"Original oracle failed for {repo}/{spec['file']}: {orig_oracle}")

    min_oracle = lib.run_js_oracle_suite(minified, spec["oracle_js"], is_esm=is_esm)
    if not min_oracle.get("passed"):
        raise RuntimeError(f"Minified oracle failed for {repo}/{spec['file']}: {min_oracle}")

    module_kind = "ESM" if is_esm else "CommonJS"
    user_text = v23b.pick_prompt(
        v23b.UNMINIFY_EFFECTFUL_PROMPTS,
        idx,
        oss_file=spec["file"],
        module_kind=module_kind,
        hint=spec["hint"],
        minified=minified,
    )
    thinking = v23b.build_unminify_thinking(
        oss_file=spec["file"],
        is_esm=is_esm,
        code=original,
        effects=spec["effects"],
        exports_list=spec["exports"],
    )
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", f"{repo}_{spec['file']}").strip("_").lower()
    row_id = f"w23b_unmin_fx_{split}_{slug}"

    verifier = {
        "kind": "js_unminify_effectful_oracle",
        "is_esm": is_esm,
        "min_lines": 4,
        "oracle_js": spec["oracle_js"].strip(),
        "effects": spec["effects"],
        "minified_bytes": len(minified.encode("utf-8")),
        "original_bytes": len(original.encode("utf-8")),
    }
    return {
        "id": row_id,
        "split": split,
        "family": "unminify",
        "track": "unminify-js-effectful",
        "task_type": "unminify_js_effectful",
        "oss_repo": repo,
        "oss_license": spec["license"],
        "oss_file": spec["file"],
        "oss_commit": commit,
        "image_paths": [],
        "messages": [
            {"role": "system", "content": SYSTEM_UNMINIFY_FX},
            {"role": "user", "content": [{"type": "text", "text": user_text}]},
            {"role": "assistant", "content": v23b.make_structured_assistant(thinking, original)},
        ],
        "verifier": verifier,
        "meta": {
            "prompt_template_idx": idx % len(v23b.UNMINIFY_EFFECTFUL_PROMPTS),
            "effects": spec["effects"],
            "has_side_effects": True,
        },
    }


def build_unminify_effectful(max_workers: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_jobs = [(i, s) for i, s in enumerate([x for x in FX_JS_SPECS if x["split"] == "train"])]
    eval_jobs = [(i, s) for i, s in enumerate([x for x in FX_JS_SPECS if x["split"] == "eval"])]
    train_rows = lib.run_parallel(_build_one_fx_js, train_jobs, max_workers=max_workers)
    eval_rows = lib.run_parallel(_build_one_fx_js, eval_jobs, max_workers=max_workers)
    return train_rows, eval_rows
