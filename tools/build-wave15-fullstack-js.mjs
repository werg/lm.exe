#!/usr/bin/env node
/**
 * Wave 15 Track B — Multi-Request Fullstack & Stateful Dev-Server Counterfactuals
 * (JS/TS Part: 30 tasks across 8 brand-new families, 15 causal pairs).
 *
 * - 6 Multi-file JS & TS Dev-Server families (22 tasks, 11 pairs):
 *     POST create -> PATCH/PUT mutate -> GET inspect -> DELETE / conflict (409/403/422/401)
 *     with Node FS/env I/O, cookie sessions, CSRF & Idempotency-Key headers, webhook fetch()
 *     (retry vs abort rollback), exact header casing & JSON key-ordering parity.
 * - 2 Multi-file JS & TS Fullstack Browser-DOM + API Router families (8 tasks, 4 pairs):
 *     window.localStorage (browser.storageGet/Set) + DOM state + backend HTTP router dispatch
 *     with optimistic UI commit vs rollback on 409/403/422.
 *
 * Strictly sequential, live-recorded & replay-verified via exportTinkerExample(..., {batchParallelReads: true}).
 */

import {createHash} from 'node:crypto';
import {mkdirSync, mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';
import vm from 'node:vm';

import {encodeReadable, exportTinkerExample} from '../src/training/tinker-execution.js';
import {executeVirtualCodebaseInContext} from '../src/training/tinker-codebase.js';
import {createLiveNodeIoRecorder, VM_NODE_IO_RUNTIME_SCRIPT} from '../src/training/tinker-node-io.js';
import {normalizeFetchRequest, VM_FETCH_RUNTIME_SCRIPT} from '../src/training/tinker-http-fetch.js';
import {
  DEFAULT_BROWSER_HTML,
  DEFAULT_BROWSER_URL,
  VM_BROWSER_DOM_RUNTIME_SCRIPT,
} from '../src/training/tinker-browser-dom.js';

process.on('unhandledRejection', () => {});

const __dirname = dirname(fileURLToPath(import.meta.url));
const DEFAULT_OUT = resolve(__dirname, '../runs/wave15-deep-oss-fullstack/track-b-js.jsonl');

function sha256(text) {
  return createHash('sha256').update(String(text), 'utf8').digest('hex');
}

function seedWorkDir(workDir, worldFiles) {
  for (const [rel, text] of Object.entries(worldFiles ?? {})) {
    const clean = rel.replace(/^\/+/, '');
    const full = join(workDir, clean);
    mkdirSync(dirname(full), {recursive: true});
    writeFileSync(full, String(text), 'utf8');
  }
}

async function recordScenario({
  files,
  entryFile,
  entry,
  args,
  mode = 'devserver',
  worldFiles = {},
  worldEnv = {},
  initialHtml = DEFAULT_BROWSER_HTML,
  initialUrl = DEFAULT_BROWSER_URL,
  storage = {},
  httpSeq = [],
}) {
  const workDir = mkdtempSync(join(tmpdir(), 'w15-fs-js-'));
  try {
    seedWorkDir(workDir, worldFiles);
    const recordedCalls = [];

    const liveIo = createLiveNodeIoRecorder(recordedCalls, {
      workDir,
      env: {...worldEnv},
      timeoutMs: 4000,
      maxCalls: 128,
      encodeReadable,
    });

    let httpIdx = 0;
    const fetchFn = async (reqInput, reqInit) => {
      const norm = normalizeFetchRequest(reqInput, reqInit);
      const [url] = norm;
      const outcome = httpSeq[httpIdx++] ?? {status: 200, body: '{"ok":true}'};
      const payload = {
        status: outcome.status ?? 200,
        statusText: outcome.status === 200 ? 'OK' : 'ERR',
        url: outcome.url ?? url,
        headers: outcome.headers ?? {'content-type': 'application/json'},
        body: typeof outcome.body === 'string' ? outcome.body : JSON.stringify(outcome.body ?? {}),
      };
      recordedCalls.push({
        operation: 'http.request',
        arguments: encodeReadable(norm),
        status: 'fulfilled',
        result: encodeReadable(payload),
      });
      return payload;
    };

    const localMap = new Map(Object.entries(storage.local ?? {}));
    const sessionMap = new Map(Object.entries(storage.session ?? {}));
    const getMap = area => (area === 'session' ? sessionMap : localMap);

    const browserInvoke = (op, rawArgs) => {
      const opArgs = Array.from(rawArgs ?? []);
      let result = null;
      if (op === 'browser.storageGet') result = getMap(opArgs[0]).has(opArgs[1]) ? getMap(opArgs[0]).get(opArgs[1]) : null;
      else if (op === 'browser.storageSet') { getMap(opArgs[0]).set(opArgs[1], String(opArgs[2])); result = null; }
      else if (op === 'browser.storageRemove') { getMap(opArgs[0]).delete(opArgs[1]); result = null; }
      else if (op === 'browser.storageClear') { getMap(opArgs[0]).clear(); result = null; }
      recordedCalls.push({operation: op, arguments: encodeReadable(opArgs), status: 'fulfilled', result: encodeReadable(result)});
      return result;
    };

    const context = vm.createContext({
      URL, URLSearchParams, TextEncoder, TextDecoder, atob, btoa, structuredClone, Buffer,
      __platformNodeIo: liveIo,
      __platformFetch: fetchFn,
      ...(mode === 'fullstack' ? {
        __browserInvoke: browserInvoke,
        __browserInitialHtml: initialHtml,
        __browserInitialUrl: initialUrl,
      } : {}),
      queueMicrotask: cb => queueMicrotask(cb),
      console: Object.fromEntries(['log', 'info', 'warn', 'error'].map(level => [level, (...xs) => {
        recordedCalls.push({
          operation: 'platform.console.' + level,
          arguments: encodeReadable(xs),
          status: 'fulfilled',
          result: {$js: 'undefined'},
        });
      }])),
    }, {codeGeneration: {strings: false, wasm: false}});

    new vm.Script(VM_FETCH_RUNTIME_SCRIPT).runInContext(context, {timeout: 4000});
    new vm.Script(VM_NODE_IO_RUNTIME_SCRIPT).runInContext(context, {timeout: 4000});
    if (mode === 'fullstack') {
      new vm.Script(VM_BROWSER_DOM_RUNTIME_SCRIPT).runInContext(context, {timeout: 4000});
    }

    const res = await executeVirtualCodebaseInContext({
      context,
      files,
      entryFile,
      entry,
      initialLoadedFiles: [entryFile],
      args: structuredClone(args),
      timeoutMs: 8000,
      traceMode: false,
      onCodeLoadEvent() {},
      setTraceActive() {},
    });
    if (res.kind === 'throw') {
      throw new Error(`Guest threw: ${res.value?.name ?? 'Error'}: ${res.value?.message ?? String(res.value)}`);
    }
    return {calls: recordedCalls, value: res.value};
  } finally {
    rmSync(workDir, {recursive: true, force: true});
  }
}

function buildDevServerFiles(dom) {
  const isTs = dom.lang === 'ts';
  const ext = isTs ? 'ts' : 'js';
  const T = s => (isTs ? s : '');

  const files = {};
  files[`src/config.${ext}`] = [
    `export const SERVICE = ${JSON.stringify(dom.service)};`,
    `export const ENV_REGION = ${JSON.stringify(dom.envKey)};`,
    `export const ENV_STAGE = ${JSON.stringify(dom.envStageKey)};`,
    `export const POLICY_FILE = ${JSON.stringify(dom.policyPath)};`,
    `export const AUDIT_FILE = ${JSON.stringify(dom.auditPath)};`,
    `export const WEBHOOK_URL = ${JSON.stringify(dom.webhookUrl)};`,
    `export const COOKIE_KEY = ${JSON.stringify(dom.cookieKey)};`,
  ].join('\n') + '\n';

  files[`src/headers.${ext}`] = [
    `export function normalizeHeaders(raw${T(': Record<string, string>')})${T(': Record<string, string>')} {`,
    `  const out${T(': Record<string, string>')} = {};`,
    `  for (const [k, v] of Object.entries(raw || {})) out[k.toLowerCase()] = String(v);`,
    `  return out;`,
    `}`,
    `export function canonicalizeJson(obj${T(': Record<string, unknown>')}, sortKeys${T(': boolean')})${T(': string')} {`,
    `  if (!sortKeys) return JSON.stringify(obj);`,
    `  const sorted${T(': Record<string, unknown>')} = {};`,
    `  for (const k of Object.keys(obj).sort()) sorted[k] = obj[k];`,
    `  return JSON.stringify(sorted);`,
    `}`,
  ].join('\n') + '\n';

  files[`src/auth.${ext}`] = [
    `import {COOKIE_KEY} from './config.${ext}';`,
    `import {normalizeHeaders} from './headers.${ext}';`,
    `const TOKENS${T(': Record<string, {user: string; role: string; csrf: string}>')} = {`,
    `  'sid-admin-9': {user: 'ada', role: 'admin', csrf: 'csrf-adm'},`,
    `  'sid-ops-4': {user: 'grace', role: 'ops', csrf: 'csrf-ops'},`,
    `  'sid-view-1': {user: 'linus', role: 'viewer', csrf: 'csrf-vw'},`,
    `};`,
    `export function checkAuth(rawHeaders${T(': Record<string, string>')}, allowed${T(': string[]')}, requireCsrf${T(': boolean')})${T(': {ok: boolean; status: number; err?: string; session?: {user: string; role: string; csrf: string}}')} {`,
    `  const hdrs = normalizeHeaders(rawHeaders);`,
    `  const cookieStr = hdrs['cookie'] || '';`,
    `  let tok = '';`,
    `  for (const part of cookieStr.split(';')) {`,
    `    const idx = part.indexOf('=');`,
    `    if (idx > 0 && part.slice(0, idx).trim() === COOKIE_KEY) tok = part.slice(idx + 1).trim();`,
    `  }`,
    `  const session = TOKENS[tok];`,
    `  if (!session) return {ok: false, status: 401, err: 'unauthenticated'};`,
    `  if (!allowed.includes(session.role)) return {ok: false, status: 403, err: 'forbidden_role'};`,
    `  if (requireCsrf && hdrs['x-csrf-token'] !== session.csrf) return {ok: false, status: 403, err: 'csrf_mismatch'};`,
    `  return {ok: true, status: 200, session};`,
    `}`,
  ].join('\n') + '\n';

  files[`src/store.${ext}`] = [
    `export class MemoryStore {`,
    ...(isTs ? [
      `  items: Map<string, {id: string; owner: string; qty: number; status: string; rev: number; idemKey: string | null}>;`,
      `  idemIndex: Map<string, string>;`,
    ] : []),
    `  constructor() {`,
    `    this.items = new Map();`,
    `    this.idemIndex = new Map();`,
    `  }`,
    `  get(id${T(': string')}) { return this.items.get(id) ?? null; }`,
    `  byIdem(k${T(': string')}) { const id = this.idemIndex.get(k); return id ? (this.items.get(id) ?? null) : null; }`,
    `  create(id${T(': string')}, owner${T(': string')}, qty${T(': number')}, idemKey${T(': string | null')}) {`,
    `    const rec = {id, owner, qty, status: 'open', rev: 1, idemKey};`,
    `    this.items.set(id, rec);`,
    `    if (idemKey) this.idemIndex.set(idemKey, id);`,
    `    return {...rec};`,
    `  }`,
    `  patch(id${T(': string')}, qty${T(': number')}, status${T(': string')}) {`,
    `    const cur = this.items.get(id);`,
    `    if (!cur) return null;`,
    `    const next = {...cur, qty, status, rev: cur.rev + 1};`,
    `    this.items.set(id, next);`,
    `    return {...next};`,
    `  }`,
    `  del(id${T(': string')}) { return this.items.delete(id); }`,
    `  size() { return this.items.size; }`,
    `}`,
  ].join('\n') + '\n';

  files[`src/router.${ext}`] = [
    `import {checkAuth} from './auth.${ext}';`,
    `import {COOKIE_KEY, SERVICE, WEBHOOK_URL} from './config.${ext}';`,
    `import {canonicalizeJson, normalizeHeaders} from './headers.${ext}';`,
    `import {MemoryStore} from './store.${ext}';`,
    `function reply(status${T(': number')}, payload${T(': Record<string, unknown>')}, sortKeys${T(': boolean')}, extra${T(': Record<string, string>')} = {}) {`,
    `  return {`,
    `    status,`,
    `    headers: {'content-type': 'application/json', 'x-service': SERVICE, ...extra},`,
    `    body: canonicalizeJson(payload, sortKeys),`,
    `  };`,
    `}`,
    `export async function dispatchOne(store${T(': MemoryStore')}, req${T(': any')}, policy${T(': any')}, region${T(': string')}, sortKeys${T(': boolean')}) {`,
    `  const method = String(req.method || 'GET').toUpperCase();`,
    `  const parts = String(req.path || '/').split('/').filter(Boolean);`,
    `  const hdrs = normalizeHeaders(req.headers || {});`,
    `  const body = req.body || {};`,
    `  const maxQty = Number(policy.maxQty ?? 100);`,
    `  const requireCsrf = Boolean(policy.requireCsrf);`,
    `  if (method === 'POST' && parts.length === 2 && parts[0] === 'auth' && parts[1] === 'session') {`,
    `    const role = String(body.role || 'viewer');`,
    `    const map${T(': Record<string, string>')} = {admin: 'sid-admin-9', ops: 'sid-ops-4', viewer: 'sid-view-1'};`,
    `    if (!map[role]) return reply(422, {error: 'invalid_role', role}, sortKeys);`,
    `    return reply(200, {role, ok: true}, sortKeys, {'set-cookie': COOKIE_KEY + '=' + map[role] + '; HttpOnly; Path=/'});`,
    `  }`,
    `  if (method === 'POST' && parts.length === 1 && parts[0] === 'items') {`,
    `    const auth = checkAuth(hdrs, ['admin', 'ops'], requireCsrf);`,
    `    if (!auth.ok) return reply(auth.status, {error: auth.err}, sortKeys);`,
    `    const id = String(body.id || '');`,
    `    const qty = Number(body.qty ?? -1);`,
    `    if (!id || qty <= 0 || qty > maxQty) return reply(422, {error: 'validation_failed', maxQty}, sortKeys);`,
    `    const idem = hdrs['idempotency-key'] || null;`,
    `    if (idem) {`,
    `      const prev = store.byIdem(idem);`,
    `      if (prev) {`,
    `        if (prev.id === id && prev.qty === qty) return reply(200, {replayed: true, id: prev.id, qty: prev.qty}, sortKeys, {'x-idempotent-replay': '1'});`,
    `        return reply(409, {error: 'idempotency_conflict', existingId: prev.id}, sortKeys);`,
    `      }`,
    `    }`,
    `    if (store.get(id)) return reply(409, {error: 'duplicate_id', id}, sortKeys);`,
    `    const rec = store.create(id, auth.session${isTs ? '!' : ''}.user, qty, idem);`,
    `    return reply(201, {created: true, id: rec.id, qty: rec.qty, rev: rec.rev}, sortKeys, {'etag': 'v1'});`,
    `  }`,
    `  if (parts.length === 2 && parts[0] === 'items') {`,
    `    const id = parts[1];`,
    `    if (method === 'GET') {`,
    `      const auth = checkAuth(hdrs, ['admin', 'ops', 'viewer'], false);`,
    `      if (!auth.ok) return reply(auth.status, {error: auth.err}, sortKeys);`,
    `      const rec = store.get(id);`,
    `      if (!rec) return reply(404, {error: 'not_found', id}, sortKeys);`,
    `      return reply(200, {id: rec.id, status: rec.status, qty: rec.qty, rev: rec.rev}, sortKeys, {'etag': 'v' + rec.rev});`,
    `    }`,
    `    if (method === 'PATCH' || method === 'PUT') {`,
    `      const auth = checkAuth(hdrs, ['admin', 'ops'], requireCsrf);`,
    `      if (!auth.ok) return reply(auth.status, {error: auth.err}, sortKeys);`,
    `      const rec = store.get(id);`,
    `      if (!rec) return reply(404, {error: 'not_found', id}, sortKeys);`,
    `      const nextQty = Number(body.qty ?? rec.qty);`,
    `      const nextStatus = String(body.status ?? rec.status);`,
    `      if (nextQty <= 0 || nextQty > maxQty || !['open', 'confirmed', 'locked'].includes(nextStatus)) {`,
    `        return reply(422, {error: 'invalid_patch'}, sortKeys);`,
    `      }`,
    `      if (body.notifyWebhook) {`,
    `        const evBody = canonicalizeJson({service: SERVICE, id, qty: nextQty, status: nextStatus}, sortKeys);`,
    `        let whOk = false, whStatus = 0, attempts = 0;`,
    `        while (attempts < 2) {`,
    `          attempts++;`,
    `          const r = await fetch(WEBHOOK_URL, {`,
    `            method: 'POST',`,
    `            headers: {'content-type': 'application/json', 'x-region': region, 'x-attempt': String(attempts)},`,
    `            body: evBody,`,
    `          });`,
    `          whStatus = r.status;`,
    `          if (whStatus >= 200 && whStatus < 300) { whOk = true; break; }`,
    `          if (whStatus !== 503) break;`,
    `        }`,
    `        if (!whOk) return reply(502, {error: 'webhook_failed', rollback: true, whStatus, attempts}, sortKeys);`,
    `        const updated = store.patch(id, nextQty, nextStatus)${isTs ? '!' : ''};`,
    `        return reply(200, {updated: true, id: updated.id, qty: updated.qty, status: updated.status, attempts}, sortKeys, {'etag': 'v' + updated.rev});`,
    `      }`,
    `      const updated = store.patch(id, nextQty, nextStatus)${isTs ? '!' : ''};`,
    `      return reply(200, {updated: true, id: updated.id, qty: updated.qty, status: updated.status}, sortKeys, {'etag': 'v' + updated.rev});`,
    `    }`,
    `    if (method === 'DELETE') {`,
    `      const auth = checkAuth(hdrs, ['admin'], requireCsrf);`,
    `      if (!auth.ok) return reply(auth.status, {error: auth.err}, sortKeys);`,
    `      if (!store.del(id)) return reply(404, {error: 'not_found', id}, sortKeys);`,
    `      return reply(200, {deleted: true, id}, sortKeys);`,
    `    }`,
    `  }`,
    `  return reply(404, {error: 'route_not_found'}, sortKeys);`,
    `}`,
  ].join('\n') + '\n';

  files[`src/entry.${ext}`] = [
    `const __require = globalThis.require;`,
    `const fs = __require('node:fs');`,
    `import {AUDIT_FILE, ENV_REGION, ENV_STAGE, POLICY_FILE, SERVICE} from './config.${ext}';`,
    `import {canonicalizeJson} from './headers.${ext}';`,
    `import {dispatchOne} from './router.${ext}';`,
    `import {MemoryStore} from './store.${ext}';`,
    `export async function run(requests${T(': any[]')}, sortKeys${T(': boolean')}) {`,
    `  const region = process.env[ENV_REGION] || 'us-east';`,
    `  const stage = process.env[ENV_STAGE] || 'prod';`,
    `  const policy = JSON.parse(fs.readFileSync(POLICY_FILE, 'utf8'));`,
    `  const store = new MemoryStore();`,
    `  const responses = [];`,
    `  for (const req of requests) {`,
    `    responses.push(await dispatchOne(store, req, policy, region, sortKeys));`,
    `  }`,
    `  const summary = {service: SERVICE, stage, region, statuses: responses.map(r => r.status), remaining: store.size()};`,
    `  const auditText = canonicalizeJson(summary, sortKeys);`,
    `  fs.writeFileSync(AUDIT_FILE, auditText, 'utf8');`,
    `  return {summary, auditLen: auditText.length, responses};`,
    `}`,
  ].join('\n') + '\n';

  for (const w of dom.padWords) {
    files[`src/helpers/${w}.${ext}`] = `export const TAG_${w.toUpperCase()} = ${JSON.stringify(dom.service + ':' + w)};\nexport function label_${w}(x${T(': string')}) { return TAG_${w.toUpperCase()} + '/' + x; }\n`;
  }
  return files;
}

function buildBrowserFullstackFiles(dom) {
  const isTs = dom.lang === 'ts';
  const ext = isTs ? 'ts' : 'js';
  const T = s => (isTs ? s : '');

  const files = {};
  files[`src/storage.${ext}`] = [
    `export function readPrefs() {`,
    `  const rawAuth = window.localStorage.getItem('auth_cookie') || '';`,
    `  const rawState = window.localStorage.getItem('cached_items') || '[]';`,
    `  return {cookie: rawAuth, items: JSON.parse(rawState)};`,
    `}`,
    `export function writeItems(items${T(': any[]')}) {`,
    `  window.localStorage.setItem('cached_items', JSON.stringify(items));`,
    `}`,
  ].join('\n') + '\n';

  files[`src/view.${ext}`] = [
    `export function renderDom(items${T(': any[]')}, banner${T(': string')}, statusCode${T(': number')}) {`,
    `  const stEl = document.getElementById('api-status');`,
    `  const bnEl = document.getElementById('banner');`,
    `  const ulEl = document.getElementById('items');`,
    `  if (stEl) stEl.textContent = String(statusCode);`,
    `  if (bnEl) bnEl.textContent = banner;`,
    `  if (ulEl) {`,
    `    ulEl.innerHTML = '';`,
    `    for (const it of items) {`,
    `      const li = document.createElement('li');`,
    `      li.textContent = it.id + ':' + it.val;`,
    `      ulEl.appendChild(li);`,
    `    }`,
    `  }`,
    `}`,
  ].join('\n') + '\n';

  files[`src/client.${ext}`] = [
    `export async function mutateRemote(endpoint${T(': string')}, cookie${T(': string')}, method${T(': string')}, payload${T(': Record<string, unknown>')}) {`,
    `  const resp = await fetch(endpoint, {`,
    `    method,`,
    `    headers: {'content-type': 'application/json', 'cookie': cookie},`,
    `    body: JSON.stringify(payload),`,
    `  });`,
    `  const data = JSON.parse(await resp.text());`,
    `  return {status: resp.status, data};`,
    `}`,
  ].join('\n') + '\n';

  files[`src/entry.${ext}`] = [
    `import {mutateRemote} from './client.${ext}';`,
    `import {readPrefs, writeItems} from './storage.${ext}';`,
    `import {renderDom} from './view.${ext}';`,
    `export async function run(action${T(': {method: string; id: string; val: number; endpoint: string}')}) {`,
    `  const prefs = readPrefs();`,
    `  const before = prefs.items.map((x${T(': any')}) => ({...x}));`,
    `  // Optimistic local update before remote API round-trip`,
    `  const optimistic = before.filter((x${T(': any')}) => x.id !== action.id);`,
    `  if (action.method !== 'DELETE') optimistic.push({id: action.id, val: action.val});`,
    `  renderDom(optimistic, 'pending', 0);`,
    `  const res = await mutateRemote(action.endpoint, prefs.cookie, action.method, {id: action.id, val: action.val});`,
    `  if (res.status >= 200 && res.status < 300) {`,
    `    writeItems(optimistic);`,
    `    renderDom(optimistic, 'committed', res.status);`,
    `    return {committed: true, status: res.status, domBanner: document.getElementById('banner')${isTs ? '!' : ''}.textContent, count: optimistic.length};`,
    `  }`,
    `  // Rollback UI and storage snapshot on 401/403/409/422`,
    `  renderDom(before, 'rolled_back:' + (res.data.error || 'err'), res.status);`,
    `  return {committed: false, status: res.status, domBanner: document.getElementById('banner')${isTs ? '!' : ''}.textContent, count: before.length};`,
    `}`,
  ].join('\n') + '\n';

  for (const w of dom.padWords) {
    files[`src/ui/${w}.${ext}`] = `export const UI_${w.toUpperCase()} = ${JSON.stringify(w)};\n`;
  }
  return files;
}

function buildSpecs() {
  const specs = [];
  let pairSeq = 0;

  const devDomains = [
    {
      family: 'wave15-fs-ts/order-checkout-fullstack',
      slug: 'ord-chk',
      lang: 'ts',
      service: 'order-checkout',
      envKey: 'ORD_REGION',
      envStageKey: 'ORD_STAGE',
      region: 'us-east-1',
      stage: 'prod',
      policyPath: 'policy.json',
      auditPath: 'audit.json',
      webhookUrl: 'https://hooks.orders.test/v1/checkout',
      cookieKey: 'ord_sid',
      policy: {maxQty: 50, requireCsrf: false},
      padWords: ['cart', 'tax', 'coupon'],
      pairs: [
        {
          kind: 'idem-replay-vs-409-conflict',
          a: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'ord_sid=sid-admin-9', 'Idempotency-Key': 'ord-k1'}, body: {id: 'o-1', qty: 10}},
              {method: 'POST', path: '/items', headers: {Cookie: 'ord_sid=sid-admin-9', 'Idempotency-Key': 'ord-k1'}, body: {id: 'o-1', qty: 10}},
              {method: 'GET', path: '/items/o-1', headers: {Cookie: 'ord_sid=sid-view-1'}},
            ],
            sortKeys: true, httpSeq: [],
          },
          b: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'ord_sid=sid-admin-9', 'Idempotency-Key': 'ord-k1'}, body: {id: 'o-1', qty: 10}},
              {method: 'POST', path: '/items', headers: {Cookie: 'ord_sid=sid-admin-9', 'Idempotency-Key': 'ord-k1'}, body: {id: 'o-1', qty: 15}},
              {method: 'GET', path: '/items/o-1', headers: {Cookie: 'ord_sid=sid-view-1'}},
            ],
            sortKeys: true, httpSeq: [],
          },
        },
        {
          kind: 'role-ops-200-vs-viewer-403',
          a: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'ord_sid=sid-ops-4'}, body: {id: 'o-2', qty: 8}},
              {method: 'PATCH', path: '/items/o-2', headers: {Cookie: 'ord_sid=sid-ops-4'}, body: {qty: 12, status: 'confirmed'}},
            ],
            sortKeys: false, httpSeq: [],
          },
          b: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'ord_sid=sid-ops-4'}, body: {id: 'o-2', qty: 8}},
              {method: 'PATCH', path: '/items/o-2', headers: {Cookie: 'ord_sid=sid-view-1'}, body: {qty: 12, status: 'confirmed'}},
            ],
            sortKeys: false, httpSeq: [],
          },
        },
      ],
    },
    {
      family: 'wave15-fs-js/ticket-triage-devserver',
      slug: 'tkt-triage',
      lang: 'js',
      service: 'ticket-triage',
      envKey: 'TKT_REGION',
      envStageKey: 'TKT_STAGE',
      region: 'eu-west-1',
      stage: 'staging',
      policyPath: 'policy.json',
      auditPath: 'audit.json',
      webhookUrl: 'https://hooks.triage.test/v1/notify',
      cookieKey: 'tkt_sid',
      policy: {maxQty: 20, requireCsrf: false},
      padWords: ['sla', 'queue', 'router'],
      pairs: [
        {
          kind: 'validation-422-vs-200-patch',
          a: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'tkt_sid=sid-ops-4'}, body: {id: 'tk-1', qty: 5}},
              {method: 'PATCH', path: '/items/tk-1', headers: {Cookie: 'tkt_sid=sid-admin-9'}, body: {qty: 10, status: 'confirmed'}},
              {method: 'DELETE', path: '/items/tk-1', headers: {Cookie: 'tkt_sid=sid-admin-9'}},
            ],
            sortKeys: true, httpSeq: [],
          },
          b: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'tkt_sid=sid-ops-4'}, body: {id: 'tk-1', qty: 5}},
              {method: 'PATCH', path: '/items/tk-1', headers: {Cookie: 'tkt_sid=sid-admin-9'}, body: {qty: 99, status: 'confirmed'}},
              {method: 'DELETE', path: '/items/tk-1', headers: {Cookie: 'tkt_sid=sid-admin-9'}},
            ],
            sortKeys: true, httpSeq: [],
          },
        },
        {
          kind: 'webhook-503-retry-200-vs-503-rollback',
          a: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'tkt_sid=sid-admin-9'}, body: {id: 'tk-2', qty: 4}},
              {method: 'PATCH', path: '/items/tk-2', headers: {Cookie: 'tkt_sid=sid-admin-9'}, body: {qty: 6, status: 'locked', notifyWebhook: true}},
              {method: 'GET', path: '/items/tk-2', headers: {Cookie: 'tkt_sid=sid-view-1'}},
            ],
            sortKeys: true, httpSeq: [{status: 503, body: '{"err":"busy"}'}, {status: 200, body: '{"ok":true}'}],
          },
          b: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'tkt_sid=sid-admin-9'}, body: {id: 'tk-2', qty: 4}},
              {method: 'PATCH', path: '/items/tk-2', headers: {Cookie: 'tkt_sid=sid-admin-9'}, body: {qty: 6, status: 'locked', notifyWebhook: true}},
              {method: 'GET', path: '/items/tk-2', headers: {Cookie: 'tkt_sid=sid-view-1'}},
            ],
            sortKeys: true, httpSeq: [{status: 503, body: '{"err":"busy"}'}, {status: 503, body: '{"err":"down"}'}],
          },
        },
      ],
    },
    {
      family: 'wave15-fs-ts/session-workspace-api',
      slug: 'sess-ws',
      lang: 'ts',
      service: 'workspace-api',
      envKey: 'WS_REGION',
      envStageKey: 'WS_STAGE',
      region: 'us-west-2',
      stage: 'prod',
      policyPath: 'policy.json',
      auditPath: 'audit.json',
      webhookUrl: 'https://hooks.ws.test/v1/sync',
      cookieKey: 'ws_sid',
      policy: {maxQty: 100, requireCsrf: true},
      padWords: ['csrf', 'acl', 'tenant'],
      pairs: [
        {
          kind: 'csrf-match-vs-mismatch-403',
          a: {
            reqs: [
              {method: 'POST', path: '/auth/session', headers: {}, body: {role: 'admin'}},
              {method: 'POST', path: '/items', headers: {Cookie: 'ws_sid=sid-admin-9', 'X-Csrf-Token': 'csrf-adm'}, body: {id: 'ws-1', qty: 30}},
              {method: 'GET', path: '/items/ws-1', headers: {Cookie: 'ws_sid=sid-admin-9'}},
            ],
            sortKeys: true, httpSeq: [],
          },
          b: {
            reqs: [
              {method: 'POST', path: '/auth/session', headers: {}, body: {role: 'admin'}},
              {method: 'POST', path: '/items', headers: {Cookie: 'ws_sid=sid-admin-9', 'X-Csrf-Token': 'csrf-wrong'}, body: {id: 'ws-1', qty: 30}},
              {method: 'GET', path: '/items/ws-1', headers: {Cookie: 'ws_sid=sid-admin-9'}},
            ],
            sortKeys: true, httpSeq: [],
          },
        },
        {
          kind: 'json-key-order-sorted-vs-insertion',
          a: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'ws_sid=sid-ops-4', 'x-csrf-token': 'csrf-ops'}, body: {id: 'ws-2', qty: 15}},
              {method: 'PUT', path: '/items/ws-2', headers: {Cookie: 'ws_sid=sid-ops-4', 'x-csrf-token': 'csrf-ops'}, body: {qty: 25, status: 'confirmed'}},
            ],
            sortKeys: true, httpSeq: [],
          },
          b: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'ws_sid=sid-ops-4', 'x-csrf-token': 'csrf-ops'}, body: {id: 'ws-2', qty: 15}},
              {method: 'PUT', path: '/items/ws-2', headers: {Cookie: 'ws_sid=sid-ops-4', 'x-csrf-token': 'csrf-ops'}, body: {qty: 25, status: 'confirmed'}},
            ],
            sortKeys: false, httpSeq: [],
          },
        },
      ],
    },
    {
      family: 'wave15-fs-js/inventory-reservation-api',
      slug: 'inv-res',
      lang: 'js',
      service: 'inventory-res',
      envKey: 'INV_REGION',
      envStageKey: 'INV_STAGE',
      region: 'ap-east-1',
      stage: 'prod',
      policyPath: 'policy.json',
      auditPath: 'audit.json',
      webhookUrl: 'https://hooks.inv.test/v1/reserve',
      cookieKey: 'inv_sid',
      policy: {maxQty: 40, requireCsrf: false},
      padWords: ['stock', 'warehouse', 'hold'],
      pairs: [
        {
          kind: 'duplicate-409-vs-new-201',
          a: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'inv_sid=sid-ops-4'}, body: {id: 'sku-a', qty: 12}},
              {method: 'POST', path: '/items', headers: {Cookie: 'inv_sid=sid-ops-4'}, body: {id: 'sku-a', qty: 5}},
              {method: 'GET', path: '/items/sku-a', headers: {Cookie: 'inv_sid=sid-view-1'}},
            ],
            sortKeys: false, httpSeq: [],
          },
          b: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'inv_sid=sid-ops-4'}, body: {id: 'sku-a', qty: 12}},
              {method: 'POST', path: '/items', headers: {Cookie: 'inv_sid=sid-ops-4'}, body: {id: 'sku-b', qty: 5}},
              {method: 'GET', path: '/items/sku-b', headers: {Cookie: 'inv_sid=sid-view-1'}},
            ],
            sortKeys: false, httpSeq: [],
          },
        },
        {
          kind: 'webhook-500-abort-vs-200-commit',
          a: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'inv_sid=sid-admin-9'}, body: {id: 'sku-c', qty: 10}},
              {method: 'PATCH', path: '/items/sku-c', headers: {Cookie: 'inv_sid=sid-admin-9'}, body: {qty: 20, status: 'confirmed', notifyWebhook: true}},
              {method: 'GET', path: '/items/sku-c', headers: {Cookie: 'inv_sid=sid-admin-9'}},
            ],
            sortKeys: true, httpSeq: [{status: 500, body: '{"err":"crash"}'}],
          },
          b: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'inv_sid=sid-admin-9'}, body: {id: 'sku-c', qty: 10}},
              {method: 'PATCH', path: '/items/sku-c', headers: {Cookie: 'inv_sid=sid-admin-9'}, body: {qty: 20, status: 'confirmed', notifyWebhook: true}},
              {method: 'GET', path: '/items/sku-c', headers: {Cookie: 'inv_sid=sid-admin-9'}},
            ],
            sortKeys: true, httpSeq: [{status: 200, body: '{"ok":true}'}],
          },
        },
      ],
    },
    {
      family: 'wave15-fs-ts/billing-plan-fullstack',
      slug: 'bill-plan',
      lang: 'ts',
      service: 'billing-plan',
      envKey: 'BILL_REGION',
      envStageKey: 'BILL_STAGE',
      region: 'eu-central-1',
      stage: 'prod',
      policyPath: 'policy.json',
      auditPath: 'audit.json',
      webhookUrl: 'https://hooks.billing.test/v2/plan',
      cookieKey: 'bl_sid',
      policy: {maxQty: 250, requireCsrf: false},
      padWords: ['seats', 'invoice', 'prorate'],
      pairs: [
        {
          kind: 'invalid-status-422-vs-locked-200',
          a: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'bl_sid=sid-admin-9'}, body: {id: 'sub-1', qty: 25}},
              {method: 'PATCH', path: '/items/sub-1', headers: {Cookie: 'bl_sid=sid-admin-9'}, body: {qty: 30, status: 'canceled'}},
              {method: 'GET', path: '/items/sub-1', headers: {Cookie: 'bl_sid=sid-view-1'}},
            ],
            sortKeys: true, httpSeq: [],
          },
          b: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'bl_sid=sid-admin-9'}, body: {id: 'sub-1', qty: 25}},
              {method: 'PATCH', path: '/items/sub-1', headers: {Cookie: 'bl_sid=sid-admin-9'}, body: {qty: 30, status: 'locked'}},
              {method: 'GET', path: '/items/sub-1', headers: {Cookie: 'bl_sid=sid-view-1'}},
            ],
            sortKeys: true, httpSeq: [],
          },
        },
        {
          kind: 'admin-delete-vs-ops-delete-403',
          a: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'bl_sid=sid-ops-4'}, body: {id: 'sub-2', qty: 50}},
              {method: 'DELETE', path: '/items/sub-2', headers: {Cookie: 'bl_sid=sid-admin-9'}},
              {method: 'GET', path: '/items/sub-2', headers: {Cookie: 'bl_sid=sid-admin-9'}},
            ],
            sortKeys: false, httpSeq: [],
          },
          b: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'bl_sid=sid-ops-4'}, body: {id: 'sub-2', qty: 50}},
              {method: 'DELETE', path: '/items/sub-2', headers: {Cookie: 'bl_sid=sid-ops-4'}},
              {method: 'GET', path: '/items/sub-2', headers: {Cookie: 'bl_sid=sid-admin-9'}},
            ],
            sortKeys: false, httpSeq: [],
          },
        },
      ],
    },
    {
      family: 'wave15-fs-js/webhook-relay-devserver',
      slug: 'wh-relay',
      lang: 'js',
      service: 'webhook-relay',
      envKey: 'RLY_REGION',
      envStageKey: 'RLY_STAGE',
      region: 'ca-central-1',
      stage: 'canary',
      policyPath: 'policy.json',
      auditPath: 'audit.json',
      webhookUrl: 'https://hooks.relay.test/v2/deliver',
      cookieKey: 'rly_sid',
      policy: {maxQty: 60, requireCsrf: false},
      padWords: ['retry', 'hmac', 'sink'],
      pairs: [
        {
          kind: 'unauth-401-vs-auth-201-webhook',
          a: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'rly_sid=bad-tok'}, body: {id: 'ep-9', qty: 10}},
              {method: 'GET', path: '/items/ep-9', headers: {Cookie: 'rly_sid=sid-admin-9'}},
            ],
            sortKeys: true, httpSeq: [],
          },
          b: {
            reqs: [
              {method: 'POST', path: '/items', headers: {Cookie: 'rly_sid=sid-admin-9'}, body: {id: 'ep-9', qty: 10}},
              {method: 'PATCH', path: '/items/ep-9', headers: {Cookie: 'rly_sid=sid-admin-9'}, body: {qty: 12, status: 'confirmed', notifyWebhook: true}},
            ],
            sortKeys: true, httpSeq: [{status: 200, body: '{"ack":true}'}],
          },
        },
      ],
    },
  ];

  for (const dom of devDomains) {
    const files = buildDevServerFiles(dom);
    const ext = dom.lang === 'ts' ? 'ts' : 'js';
    for (const pair of dom.pairs) {
      pairSeq++;
      const pid = `wave15-fs-js-pair:${dom.slug}:${pair.kind}:${String(pairSeq).padStart(2, '0')}`;
      for (const [variant, cfg] of [['a', pair.a], ['b', pair.b]]) {
        specs.push({
          mode: 'devserver',
          id: `w15-fs-${dom.lang}-${dom.slug}-${String(pairSeq).padStart(2, '0')}-${variant}`,
          family: dom.family,
          language: dom.lang,
          files,
          entryFile: `src/entry.${ext}`,
          entry: 'run',
          args: [cfg.reqs, cfg.sortKeys],
          worldFiles: {[dom.policyPath]: JSON.stringify(dom.policy)},
          worldEnv: {[dom.envKey]: dom.region, [dom.envStageKey]: dom.stage},
          httpSeq: cfg.httpSeq,
          pairId: pid,
          pairRole: variant === 'a' ? 'base' : 'counterfactual',
          pairKind: pair.kind,
          features: ['wave15', dom.lang === 'ts' ? 'typescript' : 'javascript', 'multifile', 'code-load', 'parallel-batched-reads', 'devserver-multirequest', 'cookie-auth', 'causal-pair'],
        });
      }
    }
  }

  // 2 Fullstack Browser-DOM + API Router families (8 tasks, 4 pairs)
  const htmlShell = '<!doctype html><html><body><span id="api-status">0</span><div id="banner">idle</div><ul id="items"></ul></body></html>';
  const browserDomains = [
    {
      family: 'wave15-fs-js/browser-sync-notes-fullstack',
      slug: 'br-notes',
      lang: 'js',
      url: 'https://notes.app.test/workspace',
      padWords: ['editor', 'sync', 'toast'],
      pairs: [
        {
          kind: 'optimistic-200-vs-409-rollback',
          a: {
            action: {method: 'PATCH', id: 'n1', val: 42, endpoint: 'https://notes.app.test/api/notes/n1'},
            storage: {local: {auth_cookie: 'sid=ok', cached_items: JSON.stringify([{id: 'n1', val: 10}])}},
            httpSeq: [{status: 200, body: '{"ok":true}'}],
          },
          b: {
            action: {method: 'PATCH', id: 'n1', val: 42, endpoint: 'https://notes.app.test/api/notes/n1'},
            storage: {local: {auth_cookie: 'sid=ok', cached_items: JSON.stringify([{id: 'n1', val: 10}])}},
            httpSeq: [{status: 409, body: '{"error":"version_conflict"}'}],
          },
        },
        {
          kind: 'unauth-401-rollback-vs-post-201',
          a: {
            action: {method: 'POST', id: 'n2', val: 7, endpoint: 'https://notes.app.test/api/notes'},
            storage: {local: {auth_cookie: '', cached_items: JSON.stringify([{id: 'n1', val: 10}])}},
            httpSeq: [{status: 401, body: '{"error":"login_required"}'}],
          },
          b: {
            action: {method: 'POST', id: 'n2', val: 7, endpoint: 'https://notes.app.test/api/notes'},
            storage: {local: {auth_cookie: 'sid=admin', cached_items: JSON.stringify([{id: 'n1', val: 10}])}},
            httpSeq: [{status: 201, body: '{"created":true}'}],
          },
        },
      ],
    },
    {
      family: 'wave15-fs-ts/browser-flags-console-fullstack',
      slug: 'br-flags',
      lang: 'ts',
      url: 'https://flags.app.test/console',
      padWords: ['toggle', 'badge', 'guard'],
      pairs: [
        {
          kind: 'admin-delete-200-vs-viewer-403-rollback',
          a: {
            action: {method: 'DELETE', id: 'beta', val: 0, endpoint: 'https://flags.app.test/api/flags/beta'},
            storage: {local: {auth_cookie: 'sid=admin', cached_items: JSON.stringify([{id: 'beta', val: 50}, {id: 'dark', val: 100}])}},
            httpSeq: [{status: 200, body: '{"deleted":true}'}],
          },
          b: {
            action: {method: 'DELETE', id: 'beta', val: 0, endpoint: 'https://flags.app.test/api/flags/beta'},
            storage: {local: {auth_cookie: 'sid=viewer', cached_items: JSON.stringify([{id: 'beta', val: 50}, {id: 'dark', val: 100}])}},
            httpSeq: [{status: 403, body: '{"error":"admin_only"}'}],
          },
        },
        {
          kind: 'validation-422-rollback-vs-200-commit',
          a: {
            action: {method: 'PATCH', id: 'dark', val: 150, endpoint: 'https://flags.app.test/api/flags/dark'},
            storage: {local: {auth_cookie: 'sid=admin', cached_items: JSON.stringify([{id: 'dark', val: 25}])}},
            httpSeq: [{status: 422, body: '{"error":"pct_out_of_range"}'}],
          },
          b: {
            action: {method: 'PATCH', id: 'dark', val: 75, endpoint: 'https://flags.app.test/api/flags/dark'},
            storage: {local: {auth_cookie: 'sid=admin', cached_items: JSON.stringify([{id: 'dark', val: 25}])}},
            httpSeq: [{status: 200, body: '{"updated":true}'}],
          },
        },
      ],
    },
  ];

  for (const dom of browserDomains) {
    const files = buildBrowserFullstackFiles(dom);
    const ext = dom.lang === 'ts' ? 'ts' : 'js';
    for (const pair of dom.pairs) {
      pairSeq++;
      const pid = `wave15-fs-js-pair:${dom.slug}:${pair.kind}:${String(pairSeq).padStart(2, '0')}`;
      for (const [variant, cfg] of [['a', pair.a], ['b', pair.b]]) {
        specs.push({
          mode: 'fullstack',
          id: `w15-fs-${dom.lang}-${dom.slug}-${String(pairSeq).padStart(2, '0')}-${variant}`,
          family: dom.family,
          language: dom.lang,
          files,
          entryFile: `src/entry.${ext}`,
          entry: 'run',
          args: [cfg.action],
          initialHtml: htmlShell,
          initialUrl: dom.url,
          storage: cfg.storage,
          httpSeq: cfg.httpSeq,
          pairId: pid,
          pairRole: variant === 'a' ? 'base' : 'counterfactual',
          pairKind: pair.kind,
          features: ['wave15', dom.lang === 'ts' ? 'typescript' : 'javascript', 'browser-dom', 'multifile', 'code-load', 'parallel-batched-reads', 'fullstack-optimistic-rollback', 'causal-pair'],
        });
      }
    }
  }

  return specs;
}

function finalSig(row) {
  const msg = row.messages[row.messages.length - 1];
  if (Array.isArray(msg.content)) {
    const t = msg.content.find(p => p && p.type === 'text');
    return t ? String(t.text) : '';
  }
  return String(msg.content ?? '');
}

async function main() {
  const {values} = parseArgs({options: {output: {type: 'string', default: DEFAULT_OUT}}});
  const outPath = resolve(values.output);
  mkdirSync(dirname(outPath), {recursive: true});

  const specs = buildSpecs();
  const rows = [];
  const pairSigs = new Map();
  let parallelTurnsTotal = 0;

  for (let i = 0; i < specs.length; i++) {
    const spec = specs[i];
    const rec = await recordScenario(spec);
    const taskInput = {
      id: spec.id,
      family: spec.family,
      language: spec.language,
      files: spec.files,
      entryFile: spec.entryFile,
      initialLoadedFiles: [spec.entryFile],
      entry: spec.entry,
      args: spec.args,
      ...(spec.mode === 'fullstack' ? {
        environment: 'browser',
        initialHtml: spec.initialHtml,
        initialUrl: spec.initialUrl,
      } : {}),
      fixture: {calls: rec.calls},
      features: spec.features,
      tier: 5,
      metadata: {
        wave: 'wave15-deep-oss-fullstack',
        track: 'track-b-fullstack-devserver',
        language: spec.language,
        mode: spec.mode,
        pairId: spec.pairId,
        pairRole: spec.pairRole,
        pairKind: spec.pairKind,
        fileCount: Object.keys(spec.files).length,
      },
    };
    const exported = await exportTinkerExample(taskInput, {
      traceFormat: 'compact',
      reasoningChannel: 'thinking',
      batchParallelReads: true,
      maxBatchSize: 6,
    });
    if (!exported.metadata?.traceAudit?.replayVerified) {
      throw new Error(`Replay verification failed on ${spec.id}`);
    }
    let pt = 0;
    for (const m of exported.messages) {
      if (m.role === 'assistant' && Array.isArray(m.tool_calls) && m.tool_calls.length >= 2) pt++;
    }
    if (pt < 1) {
      throw new Error(`Expected >= 1 parallel batched tool turn on ${spec.id}`);
    }
    parallelTurnsTotal += pt;

    const row = {
      schema: exported.schema,
      id: exported.id,
      family: exported.family,
      language: spec.language,
      sourceHash: exported.sourceHash,
      taskHash: sha256(JSON.stringify(exported.task)),
      split: 'train',
      split_component: `${exported.family}::${spec.pairId}`,
      task: exported.task,
      messages: exported.messages,
      metadata: {...exported.metadata, parallelBatchedToolTurns: pt},
    };
    rows.push(row);
    const arr = pairSigs.get(spec.pairId) ?? [];
    arr.push([row.id, finalSig(row)]);
    pairSigs.set(spec.pairId, arr);
    if ((i + 1) % 10 === 0 || i + 1 === specs.length) {
      console.error(`[wave15-track-b-js] ${i + 1}/${specs.length} exported (parallel_turns=${parallelTurnsTotal})`);
    }
  }

  for (const [pid, members] of pairSigs.entries()) {
    if (members.length !== 2) throw new Error(`Pair ${pid} has ${members.length} members`);
    if (members[0][1] === members[1][1]) throw new Error(`Non-divergent JS Track B pair ${pid}: ${members[0][0]} vs ${members[1][0]}`);
  }

  writeFileSync(outPath, rows.map(r => JSON.stringify(r)).join('\n') + '\n', 'utf8');
  const byLang = {};
  for (const r of rows) byLang[r.language] = (byLang[r.language] ?? 0) + 1;
  console.log(JSON.stringify({
    output: outPath,
    tasks: rows.length,
    byLanguage: byLang,
    families: new Set(rows.map(r => r.family)).size,
    pairs: pairSigs.size,
    parallelBatchedTurns: parallelTurnsTotal,
  }, null, 2));
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
