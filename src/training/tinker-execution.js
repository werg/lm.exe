// Readable execution training. Private teacher state never enters a live prompt.
import {createHash, randomBytes} from 'node:crypto';
import nodePath from 'node:path';
import {isDeepStrictEqual} from 'node:util';
import {parse} from 'acorn';
import {executeWithNativeServices} from '../host/native-driver.js';
import {hostOperation, HOST_METHODS, HOST_OPERATIONS} from '../host/operations.js';
import {encodeNativeGraph, decodeOwnedGraph} from '../host/graph-codec.js';
import {createFixtureBroker, canonicalFixturePlan} from './fixture-broker.js';
import {describeGraph, realizeGraph} from './graph.js';
import {
  inspectDataObject,
  inspectObservableValue,
  createDecodedInstance,
  decodeTypedArray,
} from './data-graph-contract.js';
import {normalizeJournal} from '../semantic/normalize.js';
import {independentEffectfulReference} from '../semantic/source-reference.js';
import {compileBoundedTypeScript} from '../typescript.js';
import {decode} from '../values.js';
import {sourceUsesGlobalFetch} from './tinker-http-fetch.js';
import {
  NODE_IO_OPERATIONS,
  resolveOperationSpec,
  canonicalNativeFixturePlan,
  scanPublicSourceNodeIoTools,
} from './tinker-node-io.js';
import {normalizeCodebaseSpec, codebaseSourceHash, renderRepoManifest,
  serveCodeLoad, serveCodeSearch, serveCodeList, codeLoadResultBytes,
  CODE_SEARCH_TOOL_SPEC, CODE_LIST_TOOL_SPEC, ADAPTIVE_MANIFEST_FILE_THRESHOLD,
  transpileSingleModuleToCjs} from './tinker-codebase.js';
import {BROWSER_TOOL_DESCRIPTIONS, DEFAULT_BROWSER_HTML, DEFAULT_BROWSER_URL, scanPublicSourceBrowserTools} from './tinker-browser-dom.js';
import {prepareWasmTask, createWasmSession, readableWasmMessages, auditWasmConversation, exportWasmExample} from './tinker-wasm.js';

export const TINKER_EXECUTION_SCHEMA = 'readable-js-execution/1';
export const TINKER_TRACE_FORMATS = Object.freeze(['full', 'compact', 'actions-only']);
export const TINKER_REASONING_CHANNELS = Object.freeze(['thinking', 'text']);
export const CONTEXT_HANDOVER_OPERATION = 'context.handover';
export const CONTEXT_HANDOVER_TOOL_SPEC = Object.freeze({
  type: 'function',
  function: {
    name: CONTEXT_HANDOVER_OPERATION,
    description:
      'Compact conversation history mid-episode into a fresh lean window while preserving all live runtime/world state and completed external effects. ' +
      'Pass {"state":"...","load":[...],"drop_previous_code":true} (or {"arguments":[{"state":"...","load":[...],"drop_previous_code":true}]}). ' +
      'state must describe active call stack, line/phase, live mutated variables & aliases, completed external effects, and exact next step; ' +
      'load is an optional array of code.load directives ({path, mode: "file"|"range"|"outline"|"imports", startLine?, endLine?, symbol?}) to preload into the fresh window.',
    parameters: {
      type: 'object',
      properties: {
        state: {
          type: 'string',
          description: 'Structured prose describing active call stack, line/phase, live mutated variables & aliases, completed external effects, and exact next step.',
        },
        load: {
          type: 'array',
          description: 'Optional list of code.load directives ({path, mode?, startLine?, endLine?, symbol?}) to preload into the compacted window.',
        },
        drop_previous_code: {
          type: 'boolean',
          description: 'Whether to drop previously loaded code from the compacted window (default true).',
        },
      },
      required: ['state'],
    },
  },
});
const clone = structuredClone;
const demand = (condition, message) => { if (!condition) throw new TypeError(message); };
const hash = value => createHash('sha256').update(typeof value === 'string' ? value : JSON.stringify(value)).digest('hex');
const own = Object.hasOwn;
const plain = value => value !== null && typeof value === 'object' && !Array.isArray(value) &&
  [Object.prototype, null].includes(Object.getPrototypeOf(value));
const pointer = (path, key) => path + '/' + String(key).replaceAll('~', '~0').replaceAll('/', '~1');
const setOwn = (object, key, value) => Object.defineProperty(object, key,
  {value, writable: true, configurable: true, enumerable: true});

function graphValue(value) {
  return Array.isArray(value) && ['undefined', 'null', 'bool', 'num', 'str', 'bigint', 'ref'].includes(value[0]);
}

export function ownedEffectfulOutcome(bundle) {
  const entryId = bundle.initialState.control.a0.activeFrameId;
  const entry = bundle.initialState.frames[entryId], frame = bundle.finalState.frames[entryId];
  demand(!entry?.asyncPromiseId || (frame?.asyncPromiseId === entry.asyncPromiseId &&
    ['completed', 'thrown'].includes(frame.status)), 'async root body has not completed');
  const root = entry?.asyncPromiseId ? {kind: 'return', value: ['promise', entry.asyncPromiseId]} :
    ['completed', 'thrown'].includes(frame?.status) && frame.completion?.value ?
      {kind: frame.completion.type, value: frame.completion.value.value} :
      bundle.finalState.control.a0.completion;
  demand(root, 'missing completed root outcome');
  let kind = root.kind, value = root.value;
  if (value?.[0] === 'promise') {
    const promise = bundle.finalState.promises[value[1]];
    demand(promise && promise.status !== 'pending', 'root returned an unsettled Promise');
    kind = promise.status === 'fulfilled' ? 'return' : 'throw'; value = promise.value?.value;
  }
  demand(graphValue(value), 'completion is outside the declared data boundary');
  return {kind, graph: describeGraph(realizeGraph(bundle.finalState.heap,
    [...bundle.entrySpec.arguments, value], {exceptionProfile: true}))};
}

export function assistantVisibleText(message) {
  const content = typeof message === 'string' ? message : message?.content ?? '';
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) return content.filter(part => part?.type === 'text').map(part => part.text ?? '').join('');
  return '';
}

export function assistantThinkingText(message) {
  const content = message?.content;
  if (!Array.isArray(content)) return '';
  return content.filter(part => part?.type === 'thinking').map(part => part.thinking ?? '').join('\n');
}

/** JSON with readable JavaScript scalar/built-in tags and semantic paths for aliases.
 * Paths name argument/property locations, never owned-runtime object handles. */
export function encodeReadable(value) {
  const seen = new WeakMap();
  let nodes = 0;
  function visit(item, path, depth) {
    demand(depth <= 64 && ++nodes <= 16384, 'Readable value budget exceeded');
    if (item === undefined) return {$js: 'undefined'};
    if (typeof item === 'number') {
      if (Number.isNaN(item)) return {$js: 'NaN'};
      if (Object.is(item, -0)) return {$js: '-0'};
      if (!Number.isFinite(item)) return {$js: item > 0 ? 'Infinity' : '-Infinity'};
      return item;
    }
    if (typeof item === 'bigint') return {$js: 'bigint', value: String(item)};
    if (item === null || typeof item === 'string' || typeof item === 'boolean') return item;
    demand(typeof item === 'object', 'Only data values cross the training boundary');
    if (seen.has(item)) return {$js: 'ref', path: seen.get(item)};
    seen.set(item, path);
    const info = inspectObservableValue(item, {allowErrors: true});
    if (info.kind === 'error') {
      return {name: info.name, message: info.message};
    }
    if (info.kind === 'date') {
      return {$js: 'date', ms: Number.isNaN(info.ms) ? {$js: 'NaN'} : info.ms};
    }
    if (info.kind === 'regexp') {
      return {$js: 'regexp', source: info.source, flags: info.flags};
    }
    if (info.kind === 'typedarray') {
      return {$js: 'typedarray', type: info.type, b64: info.b64};
    }
    if (info.kind === 'map') {
      const entries = info.entries.map(([k, v], idx) => [
        visit(k, pointer(pointer(pointer(path, 'entries'), idx), 0), depth + 1),
        visit(v, pointer(pointer(pointer(path, 'entries'), idx), 1), depth + 1),
      ]);
      return {$js: 'map', entries};
    }
    if (info.kind === 'set') {
      const items = info.items.map((el, idx) =>
        visit(el, pointer(pointer(path, 'items'), idx), depth + 1),
      );
      return {$js: 'set', items};
    }
    if (info.kind === 'instance') {
      const props = {};
      for (const [key, desc] of info.descriptors) {
        setOwn(props, key, visit(desc.value, pointer(pointer(path, 'props'), key), depth + 1));
      }
      return {$js: 'instance', class: info.className, props};
    }
    const {kind, prototype, descriptors} = info;
    if (kind === 'array') {
      const length = descriptors.get('length').value;
      const dense = descriptors.size === length + 1 && Array.from({length}, (_, i) => descriptors.has(String(i))).every(Boolean);
      if (dense) return Array.from({length}, (_, i) => visit(descriptors.get(String(i)).value, pointer(path, i), depth + 1));
      const entries = {};
      for (const [key, desc] of descriptors) if (key !== 'length')
        setOwn(entries, key, visit(desc.value, pointer(path, key), depth + 1));
      return {$js: 'array', length, entries};
    }
    const result = {};
    for (const [key, desc] of descriptors) setOwn(result, key, visit(desc.value, pointer(path, key), depth + 1));
    return prototype === null || descriptors.has('$js') ? {$js: 'object', nullPrototype: prototype === null, entries: result} : result;
  }
  return visit(value, '', 0);
}

export function decodeReadable(value) {
  const locations = new Map(), references = [], pendingMaps = [], pendingSets = [];
  const atomicObjects = new WeakSet();
  let nodes = 0;
  function visit(item, path, depth) {
    demand(depth <= 64 && ++nodes <= 16384, 'Readable value budget exceeded');
    if (item === null || ['string', 'boolean', 'number', 'undefined', 'bigint'].includes(typeof item)) return item;
    demand(plain(item) || Array.isArray(item), 'Expected a JSON data value');
    if (plain(item) && own(item, '$js')) {
      const tag = item.$js;
      const scalars = {undefined: undefined, NaN: NaN, '-0': -0, Infinity: Infinity, '-Infinity': -Infinity};
      if (own(scalars, tag)) {
        demand(Object.keys(item).length === 1, 'Unexpected JavaScript scalar fields');
        return scalars[tag];
      }
      if (tag === 'bigint') {
        demand(Object.keys(item).length === 2 && typeof item.value === 'string' && /^(0|-?[1-9][0-9]*)$/.test(item.value), 'Invalid bigint');
        return BigInt(item.value);
      }
      if (tag === 'date') {
        demand(Object.keys(item).length === 2, 'Invalid date');
        let ms;
        if (plain(item.ms) && own(item.ms, '$js') && item.ms.$js === 'NaN' && Object.keys(item.ms).length === 1) {
          ms = NaN;
        } else {
          demand(typeof item.ms === 'number' && Number.isFinite(item.ms) && Math.abs(item.ms) <= 8.64e15, 'Invalid date timestamp');
          ms = item.ms;
        }
        const output = new Date(ms);
        locations.set(path, output);
        atomicObjects.add(output);
        return output;
      }
      if (tag === 'regexp') {
        demand(Object.keys(item).length === 3 && typeof item.source === 'string' && typeof item.flags === 'string', 'Invalid regexp');
        const output = new RegExp(item.source, item.flags);
        locations.set(path, output);
        atomicObjects.add(output);
        return output;
      }
      if (tag === 'typedarray') {
        demand(Object.keys(item).length === 3 && typeof item.type === 'string' && typeof item.b64 === 'string', 'Invalid typedarray');
        const output = decodeTypedArray(item.type, item.b64);
        locations.set(path, output);
        atomicObjects.add(output);
        return output;
      }
      if (tag === 'map') {
        demand(Object.keys(item).length === 2 && Array.isArray(item.entries), 'Invalid map');
        const output = new Map();
        locations.set(path, output);
        atomicObjects.add(output);
        const pairs = [];
        pendingMaps.push({map: output, pairs});
        for (let idx = 0; idx < item.entries.length; idx++) {
          const entry = item.entries[idx];
          demand(Array.isArray(entry) && entry.length === 2, 'Invalid map entry');
          pairs.push([
            visit(entry[0], pointer(pointer(pointer(path, 'entries'), idx), 0), depth + 1),
            visit(entry[1], pointer(pointer(pointer(path, 'entries'), idx), 1), depth + 1),
          ]);
        }
        return output;
      }
      if (tag === 'set') {
        demand(Object.keys(item).length === 2 && Array.isArray(item.items), 'Invalid set');
        const output = new Set();
        locations.set(path, output);
        atomicObjects.add(output);
        const items = [];
        pendingSets.push({set: output, items});
        for (let idx = 0; idx < item.items.length; idx++) {
          items.push(visit(item.items[idx], pointer(pointer(path, 'items'), idx), depth + 1));
        }
        return output;
      }
      if (tag === 'instance') {
        demand(Object.keys(item).length === 3 && typeof item.class === 'string' && item.class.length > 0 && plain(item.props), 'Invalid class instance');
        const output = createDecodedInstance(item.class);
        locations.set(path, output);
        for (const [key, child] of Object.entries(item.props)) {
          demand(key !== '__proto__', 'Invalid class instance property');
          setOwn(output, key, visit(child, pointer(pointer(path, 'props'), key), depth + 1));
        }
        return output;
      }
      if (tag === 'ref') {
        demand(Object.keys(item).length === 2 && typeof item.path === 'string', 'Invalid reference path');
        const marker = {}; references.push({marker, path: item.path}); return marker;
      }
      if (tag === 'array') {
        demand(Object.keys(item).length === 3 && Number.isSafeInteger(item.length) && item.length >= 0 && item.length <= 4096 && plain(item.entries), 'Invalid sparse array');
        const output = new Array(item.length); locations.set(path, output);
        for (const [key, child] of Object.entries(item.entries)) {
          demand(key !== 'length' && (!/^(0|[1-9][0-9]*)$/.test(key) || Number(key) < item.length), 'Array property outside length');
          setOwn(output, key, visit(child, pointer(path, key), depth + 1));
        }
        return output;
      }
      if (tag === 'object') {
        demand(Object.keys(item).length === 3 && typeof item.nullPrototype === 'boolean' && plain(item.entries), 'Invalid escaped object');
        const output = item.nullPrototype ? Object.create(null) : {}; locations.set(path, output);
        for (const [key, child] of Object.entries(item.entries)) setOwn(output, key, visit(child, pointer(path, key), depth + 1));
        return output;
      }
      throw new TypeError('Unknown JavaScript value tag');
    }
    if (plain(item) && Object.keys(item).length === 1 && typeof item.$ref === 'string' && item.$ref.startsWith('/')) {
      const marker = {};
      references.push({marker, path: item.$ref, optional: true});
      return marker;
    }
    const output = Array.isArray(item) ? [] : {}; locations.set(path, output);
    for (const [key, child] of Object.entries(item)) setOwn(output, key, visit(child, pointer(path, key), depth + 1));
    return output;
  }
  const root = visit(value, '', 0), replacements = new Map();
  for (const {marker, path, optional} of references) {
    if (optional && !locations.has(path)) {
      replacements.set(marker, {$ref: path});
      continue;
    }
    demand(locations.has(path), 'Reference must identify an existing data object');
    replacements.set(marker, locations.get(path));
  }
  const visited = new WeakSet();
  function fix(item) {
    if (replacements.has(item)) return fix(replacements.get(item));
    if (!item || typeof item !== 'object' || atomicObjects.has(item) || visited.has(item)) return item;
    visited.add(item);
    for (const key of Object.keys(item)) setOwn(item, key, fix(item[key]));
    return item;
  }
  const resolvedRoot = fix(root);
  for (const {map, pairs} of pendingMaps) {
    for (const [k, v] of pairs) map.set(fix(k), fix(v));
  }
  for (const {set, items} of pendingSets) {
    for (const el of items) set.add(fix(el));
  }
  return resolvedRoot;
}

function graphRoots(graph) {
  return realizeGraph(graph);
}

export function normalizedSourceHash(source) {
  const ast = parse(source, {ecmaVersion: 'latest', sourceType: 'script'});
  const clean = value => Array.isArray(value) ? value.map(clean) : value && typeof value === 'object' ?
    Object.fromEntries(Object.entries(value).filter(([key]) => !['start', 'end', 'loc', 'raw'].includes(key)).map(([key, item]) => [key, clean(item)])) :
    typeof value === 'bigint' ? String(value) + 'n' : value;
  return hash(clean(ast));
}

const SYSTEM = `Execute the supplied JavaScript program directly and accurately.
- Never invoke undeclared tools or attempt to run the program via an external shell or interpreter.
- When execution finishes, end with one JSON completion in a \`\`\`json code fence (or bare JSON):
  {"type":"complete","kind":"return"|"throw","arguments":[final input args],"value":resultOrError}
- Final "arguments" must reflect all input mutations and aliases. Error throws/values use {"name":"ErrorName","message":"..."}.
- Special JS values: {"$js":"undefined"|"NaN"|"-0"|"Infinity"|"-Infinity"}, {"$js":"bigint","value":"123"}, {"$js":"date","ms":1700000000000}, {"$js":"regexp","source":"abc","flags":"gi"}, {"$js":"map","entries":[[k,v],...]}, {"$js":"set","items":[...]}, {"$js":"typedarray","type":"Uint8Array","b64":"..."}, {"$js":"instance","class":"Name","props":{...}}, {"$js":"ref","path":"/arguments/0"} (paths rooted at {arguments,value} for completions or at the arguments array for tool calls), {"$js":"array","length":3,"entries":{"1":2}} for sparse arrays, {"$js":"object","nullPrototype":true,"entries":{...}} for null-prototype or $js-keyed objects.`;

const CLI_SYSTEM = `Execute the supplied JavaScript/TypeScript CLI command directly and accurately.
- Never invoke undeclared tools or attempt to run the program via an external shell or interpreter.
- When execution finishes, end with one JSON completion in a \`\`\`json code fence (or bare JSON):
  {"kind":"cli","exitCode":0,"stdout":"...","stderr":"..."}
  ({"type":"complete","kind":"cli","exitCode":0,"stdout":"...","stderr":"..."} is also accepted.)
- Report the exact integer exitCode, exact stdout string, and exact stderr string produced by running the command with the given argv and stdin.`;

export const OPERATION_ALIASES = Object.freeze({
  fs_read_text: 'fs.readText',
  fs_write_text: 'fs.writeText',
  fs_exists: 'fs.exists',
  fs_listdir: 'fs.readdir',
  'fs.listdir': 'fs.readdir',
  fs_stat: 'fs.stat',
  fs_read_bytes: 'fs.readBytes',
  fs_write_bytes: 'fs.writeBytes',
  fs_mkdir: 'fs.mkdir',
  fs_unlink: 'fs.unlink',
  'fs.remove': 'fs.unlink',
  fs_remove: 'fs.unlink',
  fs_rename: 'fs.rename',
  fs_append_text: 'fs.appendText',
  fs_copy_file: 'fs.copyFile',
  fs_is_file: 'fs.isFile',
  fs_is_dir: 'fs.isDir',
  http_request: 'http.request',
  http_get: 'http.get',
  kv_get: 'kv.get',
  kv_set: 'kv.set',
  kv_del: 'kv.delete',
  kv_delete: 'kv.delete',
  kv_has: 'kv.has',
  kv_keys: 'kv.keys',
  env_get: 'env.get',
  env_has: 'env.has',
  env_keys: 'env.keys',
});

export function canonicalizeOperationName(op) {
  if (typeof op !== 'string') return op;
  return own(OPERATION_ALIASES, op) ? OPERATION_ALIASES[op] : op;
}

export const BUILTIN_OPERATIONS = Object.freeze({
  'fs.mkdir': Object.freeze({
    kind: 'synchronous',
    arity: 1,
    commutativeRead: false,
    description: 'Invoke JS external operation fs.mkdir (1-2 arguments: [path, options?]). Creates directory and returns undefined.',
  }),
  'fs.unlink': Object.freeze({
    kind: 'synchronous',
    arity: 1,
    commutativeRead: false,
    description: 'Invoke JS external operation fs.unlink (1 argument: [path]). Deletes file and returns undefined.',
  }),
  'fs.rename': Object.freeze({
    kind: 'synchronous',
    arity: 2,
    commutativeRead: false,
    description: 'Invoke JS external operation fs.rename (2 arguments: [oldPath, newPath]). Moves/renames path and returns undefined.',
  }),
  'fs.appendText': Object.freeze({
    kind: 'synchronous',
    arity: 2,
    commutativeRead: false,
    description: 'Invoke JS external operation fs.appendText (2 arguments: [path, text]). Appends UTF-8 text and returns undefined.',
  }),
  'fs.copyFile': Object.freeze({
    kind: 'synchronous',
    arity: 2,
    commutativeRead: false,
    description: 'Invoke JS external operation fs.copyFile (2 arguments: [srcPath, destPath]). Copies file and returns undefined.',
  }),
  'fs.writeBytes': Object.freeze({
    kind: 'synchronous',
    arity: 2,
    commutativeRead: false,
    description: 'Invoke JS external operation fs.writeBytes (2 arguments: [path, bytes]). Writes binary bytes and returns undefined.',
  }),
  'fs.isFile': Object.freeze({
    kind: 'synchronous',
    arity: 1,
    commutativeRead: true,
    description: 'Invoke JS external operation fs.isFile (1 argument: [path]). Returns boolean.',
  }),
  'fs.isDir': Object.freeze({
    kind: 'synchronous',
    arity: 1,
    commutativeRead: true,
    description: 'Invoke JS external operation fs.isDir (1 argument: [path]). Returns boolean.',
  }),
  'kv.get': Object.freeze({
    kind: 'synchronous',
    arity: 1,
    commutativeRead: true,
    description: 'Read value for key from virtual KV store (1 argument: [key]).',
  }),
  'kv.set': Object.freeze({
    kind: 'synchronous',
    arity: 2,
    commutativeRead: false,
    description: 'Set value for key in virtual KV store (2 arguments: [key, value]).',
  }),
  'kv.delete': Object.freeze({
    kind: 'synchronous',
    arity: 1,
    commutativeRead: false,
    description: 'Delete key from virtual KV store (1 argument: [key]). Returns boolean.',
  }),
  'kv.has': Object.freeze({
    kind: 'synchronous',
    arity: 1,
    commutativeRead: true,
    description: 'Check whether key exists in virtual KV store (1 argument: [key]). Returns boolean.',
  }),
  'kv.keys': Object.freeze({
    kind: 'synchronous',
    arity: 0,
    commutativeRead: true,
    description: 'List sorted keys in virtual KV store (0 arguments: []).',
  }),
  'env.has': Object.freeze({
    kind: 'synchronous',
    arity: 1,
    commutativeRead: true,
    description: 'Check whether environment variable is set (1 argument: [name]). Returns boolean.',
  }),
  'env.keys': Object.freeze({
    kind: 'synchronous',
    arity: 0,
    commutativeRead: true,
    description: 'List sorted environment variable names (0 arguments: []).',
  }),
});

export const STATEFUL_WORLD_OPERATIONS = Object.freeze(new Set([
  'fs.exists', 'fs.isFile', 'fs.isDir', 'fs.stat', 'fs.readdir',
  'fs.readText', 'fs.readBytes', 'fs.writeText', 'fs.writeBytes',
  'fs.appendText', 'fs.mkdir', 'fs.unlink', 'fs.rename', 'fs.copyFile',
  'kv.get', 'kv.set', 'kv.delete', 'kv.has', 'kv.keys',
  'env.get', 'env.has', 'env.keys',
]));

export function isStatefulWorldOperation(op) {
  return typeof op === 'string' && STATEFUL_WORLD_OPERATIONS.has(canonicalizeOperationName(op));
}

function resolveExecutionOperationSpec(operation, {nativeMode = true} = {}) {
  if (own(BUILTIN_OPERATIONS, operation)) return BUILTIN_OPERATIONS[operation];
  const canon = canonicalizeOperationName(operation);
  if (own(BUILTIN_OPERATIONS, canon)) return BUILTIN_OPERATIONS[canon];
  if (nativeMode && own(NODE_IO_OPERATIONS, canon)) return NODE_IO_OPERATIONS[canon];
  if (own(HOST_OPERATIONS, canon)) return HOST_OPERATIONS[canon];
  return resolveOperationSpec(operation, {nativeMode});
}

function normalizeVirtualPath(rawPath) {
  demand(typeof rawPath === 'string' && rawPath.length > 0, 'Virtual path must be a non-empty string');
  let norm = nodePath.posix.normalize(rawPath);
  if (norm.length > 1 && norm.endsWith('/')) norm = norm.slice(0, -1);
  if (norm.startsWith('./')) norm = norm.slice(2);
  return norm || '.';
}

function virtualParentDirs(normPath) {
  const parents = [];
  let cur = normPath;
  while (true) {
    const dir = nodePath.posix.dirname(cur);
    if (!dir || dir === cur) break;
    parents.push(dir);
    cur = dir;
    if (dir === '/' || dir === '.') break;
  }
  return parents;
}

export function createStatefulWorld(initialWorld = {}) {
  const init = plain(initialWorld) ? initialWorld : {};
  const files = new Map();
  const dirs = new Set(['/', '.']);
  const kv = new Map();
  const env = new Map();

  function recordAncestors(normPath) {
    for (const parent of virtualParentDirs(normPath)) dirs.add(parent);
  }

  if (plain(init.fs)) {
    for (const [rawPath, content] of Object.entries(init.fs)) {
      const p = normalizeVirtualPath(rawPath);
      files.set(p, typeof content === 'string' ? content : clone(content));
      recordAncestors(p);
    }
  }
  if (plain(init.kv)) {
    for (const [k, v] of Object.entries(init.kv)) {
      kv.set(String(k), clone(v));
    }
  }
  if (plain(init.env)) {
    for (const [k, v] of Object.entries(init.env)) {
      if (v !== undefined && v !== null) env.set(String(k), String(v));
    }
  }

  function isDirPath(p) {
    if (files.has(p)) return false;
    if (p === '/' || p === '.' || dirs.has(p)) return true;
    const prefix = p === '/' ? '/' : (p === '.' ? '' : p + '/');
    for (const key of files.keys()) {
      if (p === '/') {
        if (key.startsWith('/')) return true;
      } else if (p === '.') {
        if (!key.startsWith('/')) return true;
      } else if (key.startsWith(prefix)) {
        return true;
      }
    }
    for (const d of dirs) {
      if (p !== '/' && p !== '.' && d.startsWith(prefix)) return true;
    }
    return false;
  }

  function toUtf8Text(val) {
    if (typeof val === 'string') return val;
    if (val instanceof Uint8Array || ArrayBuffer.isView(val)) {
      return Buffer.from(val.buffer, val.byteOffset, val.byteLength).toString('utf8');
    }
    return String(val);
  }

  function toUint8Bytes(val) {
    if (val instanceof Uint8Array) return new Uint8Array(val);
    if (ArrayBuffer.isView(val)) return new Uint8Array(val.buffer.slice(val.byteOffset, val.byteOffset + val.byteLength));
    if (typeof val === 'string') {
      const buf = Buffer.from(val, 'utf8');
      return new Uint8Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
    }
    throw new TypeError('Expected string or Uint8Array for binary write');
  }

  function execute(operation, args) {
    demand(Array.isArray(args), 'World call arguments must be an array');
    const op = canonicalizeOperationName(operation);
    switch (op) {
      case 'fs.exists': {
        demand(args.length === 1 && typeof args[0] === 'string', 'fs.exists expects [path]');
        const p = normalizeVirtualPath(args[0]);
        return {status: 'fulfilled', value: files.has(p) || isDirPath(p)};
      }
      case 'fs.isFile': {
        demand(args.length === 1 && typeof args[0] === 'string', 'fs.isFile expects [path]');
        return {status: 'fulfilled', value: files.has(normalizeVirtualPath(args[0]))};
      }
      case 'fs.isDir': {
        demand(args.length === 1 && typeof args[0] === 'string', 'fs.isDir expects [path]');
        return {status: 'fulfilled', value: isDirPath(normalizeVirtualPath(args[0]))};
      }
      case 'fs.stat': {
        demand(args.length === 1 && typeof args[0] === 'string', 'fs.stat expects [path]');
        const p = normalizeVirtualPath(args[0]);
        if (files.has(p)) {
          const val = files.get(p);
          const size = typeof val === 'string' ? Buffer.byteLength(val, 'utf8') : val.byteLength;
          return {status: 'fulfilled', value: {isFile: true, isDirectory: false, size}};
        }
        if (isDirPath(p)) {
          return {status: 'fulfilled', value: {isFile: false, isDirectory: true, size: 0}};
        }
        return {status: 'rejected', value: {name: 'Error', message: `ENOENT: no such file or directory, stat '${args[0]}'`}};
      }
      case 'fs.readdir': {
        demand(args.length === 1 && typeof args[0] === 'string', 'fs.readdir expects [path]');
        const p = normalizeVirtualPath(args[0]);
        if (files.has(p)) {
          return {status: 'rejected', value: {name: 'Error', message: `ENOTDIR: not a directory, scandir '${args[0]}'`}};
        }
        if (!isDirPath(p)) {
          return {status: 'rejected', value: {name: 'Error', message: `ENOENT: no such file or directory, scandir '${args[0]}'`}};
        }
        const entries = new Set();
        const collect = key => {
          if (p === '/') {
            if (key.startsWith('/') && key.length > 1) entries.add(key.slice(1).split('/')[0]);
          } else if (p === '.') {
            if (!key.startsWith('/') && key !== '.') entries.add(key.split('/')[0]);
          } else if (key.startsWith(p + '/')) {
            entries.add(key.slice(p.length + 1).split('/')[0]);
          }
        };
        for (const key of files.keys()) collect(key);
        for (const d of dirs) collect(d);
        return {status: 'fulfilled', value: [...entries].sort()};
      }
      case 'fs.readText': {
        demand(args.length === 1 && typeof args[0] === 'string', 'fs.readText expects [path]');
        const p = normalizeVirtualPath(args[0]);
        if (!files.has(p)) {
          return {status: 'rejected', value: {name: 'Error', message: `ENOENT: no such file or directory, open '${args[0]}'`}};
        }
        return {status: 'fulfilled', value: toUtf8Text(files.get(p))};
      }
      case 'fs.readBytes': {
        demand(args.length === 1 && typeof args[0] === 'string', 'fs.readBytes expects [path]');
        const p = normalizeVirtualPath(args[0]);
        if (!files.has(p)) {
          return {status: 'rejected', value: {name: 'Error', message: `ENOENT: no such file or directory, open '${args[0]}'`}};
        }
        return {status: 'fulfilled', value: toUint8Bytes(files.get(p))};
      }
      case 'fs.writeText': {
        demand(args.length === 2 && typeof args[0] === 'string' && typeof args[1] === 'string', 'fs.writeText expects [path, text]');
        const p = normalizeVirtualPath(args[0]);
        files.set(p, args[1]);
        recordAncestors(p);
        return {status: 'fulfilled', value: undefined};
      }
      case 'fs.writeBytes': {
        demand(args.length === 2 && typeof args[0] === 'string', 'fs.writeBytes expects [path, bytes]');
        const p = normalizeVirtualPath(args[0]);
        files.set(p, toUint8Bytes(args[1]));
        recordAncestors(p);
        return {status: 'fulfilled', value: undefined};
      }
      case 'fs.appendText': {
        demand(args.length === 2 && typeof args[0] === 'string' && typeof args[1] === 'string', 'fs.appendText expects [path, text]');
        const p = normalizeVirtualPath(args[0]);
        const prev = files.has(p) ? toUtf8Text(files.get(p)) : '';
        files.set(p, prev + args[1]);
        recordAncestors(p);
        return {status: 'fulfilled', value: undefined};
      }
      case 'fs.mkdir': {
        demand((args.length === 1 || args.length === 2) && typeof args[0] === 'string', 'fs.mkdir expects [path, options?]');
        const p = normalizeVirtualPath(args[0]);
        if (files.has(p)) {
          return {status: 'rejected', value: {name: 'Error', message: `EEXIST: file already exists, mkdir '${args[0]}'`}};
        }
        const opts = args.length === 2 && plain(args[1]) ? args[1] : {};
        if (opts.recursive === false) {
          const parent = nodePath.posix.dirname(p);
          if (parent !== p && !isDirPath(parent)) {
            return {status: 'rejected', value: {name: 'Error', message: `ENOENT: no such file or directory, mkdir '${args[0]}'`}};
          }
        }
        dirs.add(p);
        recordAncestors(p);
        return {status: 'fulfilled', value: undefined};
      }
      case 'fs.unlink': {
        demand(args.length === 1 && typeof args[0] === 'string', 'fs.unlink expects [path]');
        const p = normalizeVirtualPath(args[0]);
        if (!files.has(p)) {
          return {status: 'rejected', value: {name: 'Error', message: `ENOENT: no such file or directory, unlink '${args[0]}'`}};
        }
        files.delete(p);
        return {status: 'fulfilled', value: undefined};
      }
      case 'fs.rename': {
        demand(args.length === 2 && typeof args[0] === 'string' && typeof args[1] === 'string', 'fs.rename expects [oldPath, newPath]');
        const src = normalizeVirtualPath(args[0]);
        const dst = normalizeVirtualPath(args[1]);
        if (files.has(src)) {
          const content = files.get(src);
          files.delete(src);
          files.set(dst, content);
          recordAncestors(dst);
          return {status: 'fulfilled', value: undefined};
        }
        if (isDirPath(src) && src !== '/' && src !== '.') {
          const prefix = src + '/';
          const movedFiles = [];
          for (const [k, v] of files.entries()) {
            if (k.startsWith(prefix)) movedFiles.push([k, v]);
          }
          for (const [k, v] of movedFiles) {
            files.delete(k);
            const nextKey = dst + k.slice(src.length);
            files.set(nextKey, v);
            recordAncestors(nextKey);
          }
          const movedDirs = [...dirs].filter(d => d === src || d.startsWith(prefix));
          for (const d of movedDirs) dirs.delete(d);
          for (const d of movedDirs) {
            const nextDir = dst + d.slice(src.length);
            dirs.add(nextDir);
            recordAncestors(nextDir);
          }
          dirs.add(dst);
          recordAncestors(dst);
          return {status: 'fulfilled', value: undefined};
        }
        return {status: 'rejected', value: {name: 'Error', message: `ENOENT: no such file or directory, rename '${args[0]}' -> '${args[1]}'`}};
      }
      case 'fs.copyFile': {
        demand(args.length === 2 && typeof args[0] === 'string' && typeof args[1] === 'string', 'fs.copyFile expects [src, dest]');
        const src = normalizeVirtualPath(args[0]);
        const dst = normalizeVirtualPath(args[1]);
        if (!files.has(src)) {
          return {status: 'rejected', value: {name: 'Error', message: `ENOENT: no such file or directory, copyfile '${args[0]}' -> '${args[1]}'`}};
        }
        files.set(dst, clone(files.get(src)));
        recordAncestors(dst);
        return {status: 'fulfilled', value: undefined};
      }
      case 'kv.get': {
        demand(args.length === 1 && typeof args[0] === 'string', 'kv.get expects [key]');
        return {status: 'fulfilled', value: kv.has(args[0]) ? clone(kv.get(args[0])) : null};
      }
      case 'kv.set': {
        demand(args.length === 2 && typeof args[0] === 'string', 'kv.set expects [key, value]');
        kv.set(args[0], clone(args[1]));
        return {status: 'fulfilled', value: undefined};
      }
      case 'kv.delete': {
        demand(args.length === 1 && typeof args[0] === 'string', 'kv.delete expects [key]');
        return {status: 'fulfilled', value: kv.delete(args[0])};
      }
      case 'kv.has': {
        demand(args.length === 1 && typeof args[0] === 'string', 'kv.has expects [key]');
        return {status: 'fulfilled', value: kv.has(args[0])};
      }
      case 'kv.keys': {
        demand(args.length === 0, 'kv.keys expects []');
        return {status: 'fulfilled', value: [...kv.keys()].sort()};
      }
      case 'env.get': {
        demand(args.length === 1 && typeof args[0] === 'string', 'env.get expects [name]');
        return {status: 'fulfilled', value: env.has(args[0]) ? env.get(args[0]) : null};
      }
      case 'env.has': {
        demand(args.length === 1 && typeof args[0] === 'string', 'env.has expects [name]');
        return {status: 'fulfilled', value: env.has(args[0])};
      }
      case 'env.keys': {
        demand(args.length === 0, 'env.keys expects []');
        return {status: 'fulfilled', value: [...env.keys()].sort()};
      }
      default:
        throw new TypeError(`Unsupported stateful world operation ${operation}`);
    }
  }

  function snapshot() {
    const fsObj = {};
    for (const key of [...files.keys()].sort()) setOwn(fsObj, key, clone(files.get(key)));
    const kvObj = {};
    for (const key of [...kv.keys()].sort()) setOwn(kvObj, key, clone(kv.get(key)));
    const envObj = {};
    for (const key of [...env.keys()].sort()) setOwn(envObj, key, env.get(key));
    return {fs: fsObj, kv: kvObj, env: envObj};
  }

  function matchesExpectedFinalWorld(expectedFinalWorld) {
    if (!expectedFinalWorld) return true;
    if (expectedFinalWorld.fs !== undefined) {
      if (!plain(expectedFinalWorld.fs)) return false;
      const expectedFs = new Map();
      for (const [k, v] of Object.entries(expectedFinalWorld.fs)) {
        expectedFs.set(normalizeVirtualPath(k), v);
      }
      if (files.size !== expectedFs.size) return false;
      for (const [k, expectedVal] of expectedFs.entries()) {
        if (!files.has(k)) return false;
        if (!isDeepStrictEqual(files.get(k), expectedVal)) return false;
      }
    }
    if (expectedFinalWorld.kv !== undefined) {
      if (!plain(expectedFinalWorld.kv)) return false;
      const expectedKeys = Object.keys(expectedFinalWorld.kv);
      if (kv.size !== expectedKeys.length) return false;
      for (const k of expectedKeys) {
        if (!kv.has(k)) return false;
        if (!isDeepStrictEqual(describeGraph([kv.get(k)]), describeGraph([expectedFinalWorld.kv[k]]))) return false;
      }
    }
    return true;
  }

  return {execute, snapshot, matchesExpectedFinalWorld};
}

function buildSystemPrompt(operations, prepared) {
  const basePrompt = prepared.executionKind === 'cli' ? CLI_SYSTEM : SYSTEM;
  const extra = [];
  if (operations.length) {
    extra.push('- Only invoke tools explicitly declared in tool_declare with {"arguments":[...]} in exact execution order for external calls made by the program; never invent observations.');
  }
  if (prepared.worldMode === 'stateful') {
    extra.push('- Stateful virtual world mode: fs.*, kv.*, and env.* operations execute live against the mutable virtual world and reflect prior mutations.');
  }
  if (operations.includes('http.request')) {
    extra.push('- For fetch(url, init), invoke http.request with {"arguments":[url, method, headersObject, bodyOrNull]}.');
  }
  const nodeHints = [];
  if (operations.some(op => op.startsWith('fs.'))) {
    nodeHints.push('fs read/write/exists/readdir/stat invoke fs.readText/fs.readBytes/fs.writeText/fs.exists/fs.readdir/fs.stat');
  }
  if (operations.includes('env.get')) {
    nodeHints.push('process.env[k] invokes env.get([k])');
  }
  if (operations.includes('shell.exec')) {
    nodeHints.push('execFileSync/execSync invoke shell.exec([{"command":...,"args":[...]}])');
  }
  if (operations.includes('platform.uuid') || operations.includes('platform.randomBytes')) {
    nodeHints.push('crypto.randomUUID()/randomBytes(n) invoke platform.uuid([])/platform.randomBytes([n])');
  }
  if (nodeHints.length) {
    extra.push('- Node I/O calls: ' + nodeHints.join('; ') + '.');
  }
  if (operations.some(op => op.startsWith('browser.'))) {
    extra.push('- Browser I/O calls (localStorage/sessionStorage/alert/confirm/prompt) invoke the declared browser.* tools in execution order.');
  }
  if (prepared.files || operations.includes('code.load')) {
    extra.push('- For unloaded repository files, invoke code.load with {"arguments":[...]} on demand (supports mode: "file"|"range"|"outline"|"imports", or symbol snippets; you may batch multiple requests).');
  }
  if (operations.includes(CONTEXT_HANDOVER_OPERATION)) {
    extra.push('- Context compaction: you may invoke context.handover with {"state":"...","load":[...],"drop_previous_code":true} to compact conversation history into a fresh lean window while preserving all completed external effects and mutable virtual world state.');
  }
  return extra.length ? basePrompt + '\n' + extra.join('\n') : basePrompt;
}

function normalizeWorldSpec(raw, {allowEnv = true} = {}) {
  if (raw === undefined || raw === null) return null;
  demand(plain(raw), 'World spec must be a plain object');
  const out = {};
  if (raw.fs !== undefined) {
    demand(plain(raw.fs), 'World fs must be a plain object');
    out.fs = {};
    for (const [k, v] of Object.entries(raw.fs)) {
      const p = normalizeVirtualPath(k);
      const val = typeof v === 'string' ? v : decodeReadable(v);
      setOwn(out.fs, p, val);
    }
  }
  if (raw.kv !== undefined) {
    demand(plain(raw.kv), 'World kv must be a plain object');
    out.kv = {};
    for (const [k, v] of Object.entries(raw.kv)) {
      setOwn(out.kv, k, decodeReadable(v));
    }
  }
  if (allowEnv && raw.env !== undefined) {
    demand(plain(raw.env), 'World env must be a plain object');
    out.env = {};
    for (const [k, v] of Object.entries(raw.env)) {
      if (v !== undefined && v !== null) setOwn(out.env, k, String(v));
    }
  }
  return out;
}

function encodeWorldSpec(world) {
  if (!world) return undefined;
  const out = {};
  if (world.fs !== undefined) {
    out.fs = {};
    for (const [k, v] of Object.entries(world.fs)) setOwn(out.fs, k, encodeReadable(v));
  }
  if (world.kv !== undefined) {
    out.kv = {};
    for (const [k, v] of Object.entries(world.kv)) setOwn(out.kv, k, encodeReadable(v));
  }
  if (world.env !== undefined) {
    out.env = {...world.env};
  }
  return out;
}

function normalizeTask(input) {
  demand(plain(input), 'Task must be an object');
  demand(typeof input.id === 'string' && input.id.length > 0 && input.id.length <= 256, 'Task id required');
  demand(typeof input.family === 'string' && input.family.length > 0, 'Source family required');
  const executionKind = input.executionKind ?? 'function';
  demand(['function', 'cli'].includes(executionKind), 'executionKind must be function or cli');
  const worldMode = input.worldMode ?? 'scripted';
  demand(['scripted', 'stateful'].includes(worldMode), 'worldMode must be scripted or stateful');
  const initialWorld = normalizeWorldSpec(input.initialWorld, {allowEnv: true});
  const expectedFinalWorld = normalizeWorldSpec(input.expectedFinalWorld, {allowEnv: false});
  const declaredTools = input.declaredTools === undefined ? null : clone(input.declaredTools);
  if (declaredTools !== null) {
    demand(Array.isArray(declaredTools) && declaredTools.every(t => typeof t === 'string' && t.length > 0), 'declaredTools must be an array of non-empty strings');
  }
  const enableHandover = Boolean(input.enableHandover ?? false);
  const handoverPressureTokens = input.handoverPressureTokens === undefined || input.handoverPressureTokens === null
    ? null : input.handoverPressureTokens;
  if (handoverPressureTokens !== null) {
    demand(Number.isSafeInteger(handoverPressureTokens) && handoverPressureTokens > 0, 'handoverPressureTokens must be a positive integer');
  }
  let argv = null, stdin = '', expectedCli = null;
  if (executionKind === 'cli') {
    argv = clone(input.argv ?? []);
    demand(Array.isArray(argv) && argv.length <= 256 && argv.every(a => typeof a === 'string'), 'CLI argv must be an array of strings');
    stdin = input.stdin ?? '';
    demand(typeof stdin === 'string', 'CLI stdin must be a string');
    if (input.expectedCli !== undefined && input.expectedCli !== null) {
      demand(plain(input.expectedCli), 'expectedCli must be a plain object');
      const exitCode = input.expectedCli.exitCode ?? 0;
      const stdout = input.expectedCli.stdout ?? '';
      const stderr = input.expectedCli.stderr ?? '';
      demand(Number.isInteger(exitCode), 'expectedCli.exitCode must be an integer');
      demand(typeof stdout === 'string', 'expectedCli.stdout must be a string');
      demand(typeof stderr === 'string', 'expectedCli.stderr must be a string');
      expectedCli = {exitCode, stdout, stderr};
    } else {
      expectedCli = {exitCode: 0, stdout: '', stderr: ''};
    }
  }
  const hasFiles = input.files !== undefined && input.files !== null;
  const codebase = hasFiles ? normalizeCodebaseSpec(input) : null;
  if (!hasFiles) {
    demand(typeof input.source === 'string' && input.source.length > 0 && input.source.length <= 262144, 'Bounded source required');
  }
  const entry = input.entry ?? (executionKind === 'cli' ? 'main' : 'run');
  demand(/^[A-Za-z_$][\w$]*$/.test(entry), 'Entry must be an identifier');
  const environment = input.environment ?? null;
  demand(environment === null || environment === 'browser', 'environment must be omitted or "browser"');
  const executionMode = input.executionMode ?? (hasFiles || environment === 'browser' || executionKind === 'cli' || worldMode === 'stateful' ? 'native' : 'owned');
  demand(['owned', 'native'].includes(executionMode), 'executionMode must be owned or native');
  if (hasFiles) demand(executionMode === 'native', 'Multi-file tasks require executionMode: "native"');
  demand(environment !== 'browser' || executionMode === 'native', 'Browser environment requires executionMode "native"');
  if (executionKind === 'cli') demand(executionMode === 'native', 'CLI tasks require executionMode: "native"');
  const initialUrl = environment === 'browser' ? (input.initialUrl ?? DEFAULT_BROWSER_URL) : undefined;
  const initialHtml = environment === 'browser' ? (input.initialHtml ?? DEFAULT_BROWSER_HTML) : undefined;
  if (environment === 'browser') {
    demand(typeof initialUrl === 'string' && initialUrl.length > 0 && initialUrl.length <= 4096, 'Invalid browser initialUrl');
    demand(typeof initialHtml === 'string' && initialHtml.length <= 131072, 'Invalid browser initialHtml');
  }
  const args = input.inputGraph
    ? (executionMode === 'native' ? realizeGraph(input.inputGraph) : decodeOwnedGraph(JSON.stringify(input.inputGraph)))
    : decodeReadable(input.args ?? []);
  demand(Array.isArray(args) && args.length <= 32, 'At most 32 input arguments are supported');
  const language = input.language ?? (hasFiles && /\.(?:ts|tsx|mts|cts)$/i.test(codebase.entryFile) ? 'ts' : 'js');
  demand(['js', 'ts'].includes(language), 'Language must be js or ts');
  let source = hasFiles
    ? codebase.files[codebase.entryFile]
    : (language === 'ts' ? compileBoundedTypeScript(input.source, {path: input.path ?? 'training.ts'}).javascript : input.source);
  const randomSeed = input.randomSeed ?? 17;
  demand(Number.isInteger(randomSeed) && randomSeed >= 0 && randomSeed <= 0xffffffff, 'randomSeed must be uint32');
  const nativeBindings = clone(input.nativeBindings ?? []), names = new Set();
  demand(Array.isArray(nativeBindings) && nativeBindings.length <= 32, 'Invalid native binding list');
  for (const binding of nativeBindings) {
    demand(plain(binding) && /^[A-Za-z_$][\w$]*$/.test(binding.name) && !names.has(binding.name) &&
      ['synchronous', 'promise'].includes(binding.kind ?? 'synchronous'), 'Invalid native binding');
    names.add(binding.name); binding.kind ??= 'synchronous';
  }
  const calls = clone(input.fixture?.calls ?? []);
  demand(Array.isArray(calls) && calls.length <= 1024, 'Bounded fixture calls required');
  const freshCount = input.freshRandomCalls ?? 0;
  demand(Number.isSafeInteger(freshCount) && freshCount >= 0 && freshCount <= 128, 'Invalid freshRandomCalls');
  if (freshCount) {
    if (!names.has('freshRandom')) { nativeBindings.push({name: 'freshRandom', kind: 'synchronous', description: 'Fresh random number in [0,1)'}); names.add('freshRandom'); }
    for (let i = 0; i < freshCount; i++) calls.push({operation: 'natlang.callSync', arguments: ['freshRandom', {$js: 'undefined'}, []],
      result: randomBytes(6).readUIntBE(0, 6) / 281474976710656});
  }
  const isNative = executionMode === 'native';
  const decodedCalls = calls.map(call => {
    demand(plain(call) && !call.callbacks && call.resultFromCallback === undefined, 'Callback fixtures require a separate execution profile');
    const spec = resolveExecutionOperationSpec(call.operation, {nativeMode: isNative});
    demand(spec.callbackLifetime !== 'subscription', 'Subscription fixtures require a separate execution profile');
    const callArgs = call.argumentGraph ? graphRoots(call.argumentGraph) : decodeReadable(call.arguments ?? []);
    demand(Array.isArray(callArgs), 'External arguments must be an array');
    return {...call, arguments: callArgs, result: call.resultGraph ? graphRoots(call.resultGraph)[0] : decodeReadable(call.result)};
  });
  const fixture = isNative
    ? canonicalNativeFixturePlan({calls: decodedCalls, settlementOrder: input.fixture?.settlementOrder ?? null})
    : canonicalFixturePlan({calls: decodedCalls, settlementOrder: input.fixture?.settlementOrder ?? null});
  if (fixture.settlementOrder !== null) {
    if (isNative) {
      const ok = Array.isArray(fixture.settlementOrder) &&
        fixture.settlementOrder.every((idx, pos) => Number.isSafeInteger(idx) && idx >= 0 && idx < fixture.calls.length && (pos === 0 || idx > fixture.settlementOrder[pos - 1]));
      demand(ok, 'Out-of-order concurrent observations require a separate execution profile');
    } else {
      const sequential = fixture.calls.flatMap((call, index) => hostOperation(call.operation).kind === 'promise' ? [index] : []);
      demand(isDeepStrictEqual(fixture.settlementOrder, sequential), 'Out-of-order concurrent observations require a separate execution profile');
    }
  }
  let sourceHash, executableSource;
  if (hasFiles) {
    sourceHash = codebaseSourceHash(codebase.files, codebase.entryFile, entry);
    executableSource = source;
  } else if (executionKind === 'cli') {
    const cleaned = source.replace(/^#![^\n]*\n/, '');
    try {
      sourceHash = normalizedSourceHash(cleaned);
    } catch {
      sourceHash = hash(source);
    }
    executableSource = source;
  } else {
    const parsedSource = parse(source, {ecmaVersion: 'latest', sourceType: 'script'});
    for (const declaration of parsedSource.body) if (declaration.type === 'FunctionDeclaration')
      demand(!names.has(declaration.id.name), 'Native binding shadows a source function');
    if (parsedSource.body[0]?.directive !== 'use strict') source = '"use strict";\n' + source;
    sourceHash = normalizedSourceHash(source);
    const preamble = nativeBindings.map(binding => 'function ' + binding.name + '(...args){return host.' +
      (binding.kind === 'promise' ? 'natlangCall' : 'natlangCallSync') + '(' + JSON.stringify(binding.name) + ',undefined,args);}').join('\n');
    executableSource = source + '\n' + preamble;
  }
  let expectedOutcome = null;
  if (input.expectedOutcome !== undefined && input.expectedOutcome !== null) {
    demand(plain(input.expectedOutcome) && ['return', 'throw'].includes(input.expectedOutcome.kind), 'Invalid expectedOutcome');
    const rawOutArgs = input.expectedOutcome.arguments !== undefined ? input.expectedOutcome.arguments : encodeReadable(args);
    const decodedEo = decodeReadable({arguments: rawOutArgs, value: input.expectedOutcome.value});
    const outArgs = decodedEo.arguments;
    demand(Array.isArray(outArgs) && outArgs.length === args.length, 'expectedOutcome.arguments arity mismatch');
    expectedOutcome = {kind: input.expectedOutcome.kind, graph: describeGraph([...outArgs, decodedEo.value])};
  }
  const randomMode = input.randomMode ?? 'seeded';
  demand(['seeded', 'tool'].includes(randomMode), 'randomMode must be seeded or tool');
  const maxSteps = input.maxSteps ?? 100000, timeoutMs = input.timeoutMs ?? 10000;
  demand(Number.isSafeInteger(maxSteps) && maxSteps > 0 && maxSteps <= 1000000, 'Invalid teacher step limit');
  demand(Number.isSafeInteger(timeoutMs) && timeoutMs > 0 && timeoutMs <= 60000, 'Invalid teacher timeout');
  const task = {...clone(input), ...(hasFiles ? {source, files: codebase.files, entryFile: codebase.entryFile,
    initialLoadedFiles: codebase.initialLoadedFiles} : {}), entry, language, ...(executionMode !== 'owned' ? {executionMode} : {}),
    ...(executionKind !== 'function' ? {executionKind, argv, stdin, expectedCli} : {}),
    ...(worldMode !== 'scripted' ? {worldMode} : {}),
    ...(initialWorld ? {initialWorld: encodeWorldSpec(initialWorld)} : {}),
    ...(expectedFinalWorld ? {expectedFinalWorld: encodeWorldSpec(expectedFinalWorld)} : {}),
    ...(declaredTools ? {declaredTools} : {}),
    ...(enableHandover ? {enableHandover: true} : {}),
    ...(handoverPressureTokens !== null ? {handoverPressureTokens} : {}),
    ...(environment ? {environment, initialUrl, initialHtml} : {}),
    ...(randomMode !== 'seeded' ? {randomMode} : {}), randomSeed, nativeBindings, args: encodeReadable(args), freshRandomCalls: 0,
    fixture: {calls: decodedCalls.map(call => ({operation: call.operation, arguments: encodeReadable(call.arguments),
      status: call.status ?? 'fulfilled', result: encodeReadable(call.result)})), settlementOrder: fixture.settlementOrder}, maxSteps, timeoutMs};
  return {id: input.id, family: input.family, sourceHash, source, executableSource, entry, args, fixture, nativeBindings,
    ...(hasFiles ? {files: codebase.files, entryFile: codebase.entryFile, initialLoadedFiles: codebase.initialLoadedFiles} : {}),
    executionKind, ...(executionKind === 'cli' ? {argv, stdin, expectedCli} : {}),
    worldMode, ...(initialWorld ? {initialWorld} : {}), ...(expectedFinalWorld ? {expectedFinalWorld} : {}),
    ...(declaredTools ? {declaredTools} : {}),
    ...(enableHandover ? {enableHandover: true} : {}),
    ...(handoverPressureTokens !== null ? {handoverPressureTokens} : {}),
    ...(expectedOutcome ? {expectedOutcome} : {}),
    environment, initialUrl, initialHtml, executionMode, randomMode, randomSeed, maxSteps, timeoutMs, task};
}

function publicOperation(prepared, operation, args) {
  if (['natlang.call', 'natlang.callSync'].includes(operation)) {
    const binding = prepared.nativeBindings.find(item => item.name === args[0] &&
      (item.kind === 'promise' ? 'natlang.call' : 'natlang.callSync') === operation);
    if (binding && args[1] === undefined && Array.isArray(args[2])) return {operation: binding.name, arguments: args[2]};
  }
  return {operation, arguments: args};
}

function privateOperation(prepared, operation, args) {
  let binding = prepared.nativeBindings.find(item => item.name === operation);
  if (!binding) {
    const canon = canonicalizeOperationName(operation);
    binding = prepared.nativeBindings.find(item => canonicalizeOperationName(item.name) === canon);
  }
  return binding ? {operation: binding.kind === 'promise' ? 'natlang.call' : 'natlang.callSync', arguments: [binding.name, undefined, args]} :
    {operation, arguments: args};
}

const scanUnitsCache = new WeakMap();

function publicScanUnits(prepared) {
  if (!prepared.files) return [prepared.source];
  const cached = scanUnitsCache.get(prepared.files);
  if (cached) return cached;
  const units = [];
  for (const relPath of Object.keys(prepared.files).sort()) {
    if (relPath.toLowerCase().endsWith('.json')) continue;
    const raw = prepared.files[relPath];
    if (/\.(?:ts|tsx|mts|cts)$/i.test(relPath)) {
      try {
        units.push(transpileSingleModuleToCjs(raw, relPath));
        continue;
      } catch {
        // Fall through to raw source if transpilation fails during scanning.
      }
    }
    units.push(raw);
  }
  scanUnitsCache.set(prepared.files, units);
  return units;
}

function isHandoverEnabled(prepared) {
  return Boolean(
    (prepared.files && (Object.keys(prepared.files).length > ADAPTIVE_MANIFEST_FILE_THRESHOLD ||
      !prepared.initialLoadedFiles?.includes(prepared.entryFile))) ||
    prepared.enableHandover ||
    prepared.task?.enableHandover ||
    (Number.isSafeInteger(prepared.handoverPressureTokens) && prepared.handoverPressureTokens > 0) ||
    (Number.isSafeInteger(prepared.task?.handoverPressureTokens) && prepared.task.handoverPressureTokens > 0) ||
    (Array.isArray(prepared.declaredTools) && prepared.declaredTools.includes(CONTEXT_HANDOVER_OPERATION)),
  );
}

function toolDeclaration(operation, prepared) {
  if (operation === CONTEXT_HANDOVER_OPERATION) return CONTEXT_HANDOVER_TOOL_SPEC;
  if (operation === 'code.search') return CODE_SEARCH_TOOL_SPEC;
  if (operation === 'code.list') return CODE_LIST_TOOL_SPEC;
  if (operation === 'code.load') {
    return {
      type: 'function',
      function: {
        name: 'code.load',
        description:
          'Load source code on demand from repository files. Pass {"arguments":[req1, ...]} where each request supports optional "mode": "file" | "range" | "outline" | "imports": ' +
          '{"path":"rel/path.js"} (whole file), {"path":"rel/path.js","mode":"outline"} (compact structural outline of functions, classes, methods, exports, constants with exact line ranges), ' +
          '{"path":"rel/path.js","mode":"imports"} (imports & exports with resolved repo-relative paths), ' +
          '{"path":"rel/path.js","symbol":"name"} (symbol snippet with imports and top-level consts), or {"path":"rel/path.js","startLine":1,"endLine":50} (1-based inclusive line range). Set maxBytes for a smaller text page. Repeat the same request with cursor set to nextCursor to continue. retryFrom indexes the first unserved batch request.',
        parameters: {
          type: 'object',
          properties: {
            arguments: {
              type: 'array',
              description: 'Ordered list of code.load request objects ({path, mode?: "file"|"range"|"outline"|"imports", symbol?, startLine?, endLine?}).',
            },
          },
          required: ['arguments'],
        },
      },
    };
  }
  const binding = prepared.nativeBindings.find(item => item.name === operation);
  const canonOp = canonicalizeOperationName(operation);
  const builtinSpec = own(BUILTIN_OPERATIONS, operation)
    ? BUILTIN_OPERATIONS[operation]
    : (own(BUILTIN_OPERATIONS, canonOp) ? BUILTIN_OPERATIONS[canonOp] : null);
  const nodeIoSpec = own(NODE_IO_OPERATIONS, operation)
    ? NODE_IO_OPERATIONS[operation]
    : (own(NODE_IO_OPERATIONS, canonOp) ? NODE_IO_OPERATIONS[canonOp] : null);
  const spec = own(HOST_OPERATIONS, operation)
    ? HOST_OPERATIONS[operation]
    : (own(HOST_OPERATIONS, canonOp) ? HOST_OPERATIONS[canonOp] : null);
  const arity = spec ? spec.arity : null;
  const fetchHint = canonOp === 'http.request' && (prepared.environment === 'browser' || publicScanUnits(prepared).some(sourceUsesGlobalFetch))
    ? 'Invoke JS external operation http.request (promise, 4 arguments: [url, method, headersObject, bodyOrNull]).'
    : null;
  const browserHint = own(BROWSER_TOOL_DESCRIPTIONS, operation) ? BROWSER_TOOL_DESCRIPTIONS[operation] : null;
  const description = binding?.description ?? fetchHint ?? browserHint ?? builtinSpec?.description ?? nodeIoSpec?.description ?? (spec
    ? `Invoke JS external operation ${operation} (${spec.kind}, ${arity} argument${arity === 1 ? '' : 's'}).`
    : `Invoke JS external operation ${operation}.`);
  return {
    type: 'function',
    function: {
      name: operation,
      description,
      parameters: {
        type: 'object',
        properties: {
          arguments: {
            type: 'array',
            description: `Ordered JS arguments passed to ${operation}.`,
          },
        },
        required: ['arguments'],
      },
    },
  };
}

function initialMessages(prepared) {
  // Derive available tools only from public source/bindings, never the private
  // expected call inventory (which could reveal which branch will execute).
  const scanUnits = publicScanUnits(prepared);
  const names = new Set(prepared.nativeBindings.map(binding => binding.name));
  if (prepared.files) {
    names.add('code.load');
    if (Object.keys(prepared.files).length > ADAPTIVE_MANIFEST_FILE_THRESHOLD || prepared.task?.enableCodeSearch) {
      names.add('code.search');
      names.add('code.list');
    }
  }
  let usesMathRandom = false;
  for (const unit of scanUnits) {
    for (const match of unit.matchAll(/\bhost\.([A-Za-z_$][\w$]*)/g)) {
      const operation = HOST_METHODS[match[1]] ?? 'demo.' + match[1];
      if (own(HOST_OPERATIONS, operation)) names.add(operation);
    }
    if (/\bDate\.now\b/.test(unit)) names.add('platform.dateNow');
    for (const match of unit.matchAll(/\bconsole\.(log|info|warn|error)\b/g)) names.add('platform.console.' + match[1]);
    if (/\bMath\.random\b/.test(unit)) usesMathRandom = true;
    if (sourceUsesGlobalFetch(unit)) names.add('http.request');
    for (const op of scanPublicSourceNodeIoTools(unit)) names.add(op);
    if (prepared.environment === 'browser') {
      for (const op of scanPublicSourceBrowserTools(unit)) names.add(op);
    }
  }
  if (usesMathRandom && prepared.randomMode === 'tool') names.add('platform.random');
  if (prepared.worldMode === 'stateful') {
    const iw = prepared.initialWorld ?? prepared.task?.initialWorld ?? {};
    const ew = prepared.expectedFinalWorld ?? prepared.task?.expectedFinalWorld ?? {};
    if (iw.fs !== undefined || ew.fs !== undefined) {
      for (const op of ['fs.exists', 'fs.isFile', 'fs.isDir', 'fs.stat', 'fs.readdir', 'fs.readText', 'fs.writeText', 'fs.appendText', 'fs.mkdir', 'fs.unlink', 'fs.rename', 'fs.copyFile']) {
        names.add(op);
      }
    }
    if (iw.kv !== undefined || ew.kv !== undefined) {
      for (const op of ['kv.get', 'kv.set', 'kv.delete', 'kv.has', 'kv.keys']) names.add(op);
    }
    if (iw.env !== undefined) {
      for (const op of ['env.get', 'env.has', 'env.keys']) names.add(op);
    }
  }
  if (Array.isArray(prepared.declaredTools)) {
    for (const op of prepared.declaredTools) names.add(op);
  }
  if (isHandoverEnabled(prepared)) {
    names.add(CONTEXT_HANDOVER_OPERATION);
  }
  const operations = [...names].sort();
  let parts;
  if (prepared.files) {
    parts = [
      prepared.executionKind === 'cli'
        ? 'Execute this multi-file JavaScript/TypeScript CLI program. Use code.load to inspect unloaded files or symbols on demand.'
        : 'Execute this multi-file JavaScript/TypeScript program. Use code.load to inspect unloaded files or symbols on demand.',
      renderRepoManifest(prepared.files, prepared.entryFile, prepared.initialLoadedFiles),
    ];
    if (!prepared.initialLoadedFiles.includes(prepared.entryFile)) parts.push("Entry file: " + prepared.entryFile + " (use code.load on demand).");
    for (const relPath of prepared.initialLoadedFiles) {
      const fenceLang = /\.(?:ts|tsx|mts|cts)$/i.test(relPath) ? 'typescript' : 'javascript';
      parts.push('File: ' + relPath + '\n```' + fenceLang + '\n' + prepared.files[relPath] + '\n```');
    }
    if (prepared.executionKind === 'cli') {
      parts.push('Command argv: ' + JSON.stringify(prepared.argv ?? []));
      parts.push('Stdin: ' + JSON.stringify(prepared.stdin ?? ''));
    } else {
      parts.push('Entry: ' + prepared.entry + ' in ' + prepared.entryFile + ' with arguments ' + JSON.stringify(encodeReadable(prepared.args)));
    }
  } else if (prepared.executionKind === 'cli') {
    parts = [
      'Execute this JavaScript CLI program:',
      '```javascript\n' + prepared.source + '\n```',
      'Command argv: ' + JSON.stringify(prepared.argv ?? []),
      'Stdin: ' + JSON.stringify(prepared.stdin ?? ''),
    ];
  } else {
    parts = [
      'Execute this JavaScript program:',
      '```javascript\n' + prepared.source + '\n```',
      'Entry: ' + prepared.entry + ' with arguments ' + JSON.stringify(encodeReadable(prepared.args)),
    ];
  }
  if (prepared.environment === 'browser') {
    parts.push('Initial URL: ' + prepared.initialUrl);
    parts.push('Initial DOM:\n```html\n' + prepared.initialHtml + '\n```');
  }
  if (usesMathRandom) {
    if (prepared.randomMode === 'tool') {
      parts.push('Math.random() is non-deterministic: invoke the platform.random tool with {"arguments":[]} for each Math.random() call.');
    } else {
      parts.push('Math.random() uses uint32 seed ' + prepared.randomSeed +
        ' with state=(Math.imul(state,1664525)+1013904223)>>>0; return state/4294967296.');
    }
  }
  const systemPrompt = buildSystemPrompt(operations, prepared);
  const messages = [{role: 'system', content: systemPrompt}];
  if (operations.length) {
    const tools = operations.map(op => toolDeclaration(op, prepared));
    messages.push({role: 'tool_declare', content: JSON.stringify(tools)});
  }
  messages.push({role: 'user', content: parts.join('\n')});
  return messages;
}

function syntheticFixtureEffects(fixtureCalls) {
  const effects = [];
  for (let i = 0; i < fixtureCalls.length; i++) {
    const c = fixtureCalls[i];
    effects.push({kind: 'dispatch', call: i, operation: c.operation, arguments: c.argumentGraph});
    effects.push({kind: 'settlement', call: i, status: c.status ?? 'fulfilled', result: c.resultGraph});
  }
  return effects;
}

/** Execute trusted dataset source on the existing CPU host boundary and compare
 * the complete result/effects to a separate native Node reference.
 * In executionMode === 'native', execute directly in real Node/V8 without the
 * bounded owned-interpreter subset restriction. */
export async function prepareTinkerTask(input, options = {}) {
  if (input?.language === 'wasm') return await prepareWasmTask(input, options);
  const prepared = normalizeTask(input);
  if (prepared.executionKind === 'cli') {
    const format = options.traceFormat ? traceFormat(options) : 'actions-only';
    const outcome = {
      kind: 'cli',
      exitCode: prepared.expectedCli.exitCode,
      stdout: prepared.expectedCli.stdout,
      stderr: prepared.expectedCli.stderr,
    };
    const effects = syntheticFixtureEffects(prepared.fixture.calls);
    const result = {...prepared, bundle: null, outcome, effects, traceTurns: null};
    readableMessagesFromJournal(null, result, {traceFormat: format});
    return result;
  }
  if (prepared.worldMode === 'stateful' && prepared.expectedOutcome) {
    const format = options.traceFormat ? traceFormat(options) : 'actions-only';
    const effects = syntheticFixtureEffects(prepared.fixture.calls);
    const result = {...prepared, bundle: null, outcome: prepared.expectedOutcome, effects, traceTurns: null};
    readableMessagesFromJournal(null, result, {traceFormat: format});
    return result;
  }
  if (prepared.executionMode === 'native') {
    const format = options.traceFormat ? traceFormat(options) : 'actions-only';
    const baseRefInput = {source: prepared.executableSource, entry: prepared.entry,
      ...(prepared.files ? {files: prepared.files, entryFile: prepared.entryFile,
        initialLoadedFiles: prepared.initialLoadedFiles, nativeBindings: prepared.nativeBindings} : {}),
      inputGraph: describeGraph(prepared.args), fixture: prepared.fixture,
      randomSeed: prepared.randomMode === 'tool' ? null : prepared.randomSeed,
      randomMode: prepared.randomMode, executionMode: 'native',
      ...(prepared.environment ? {environment: prepared.environment, initialHtml: prepared.initialHtml, initialUrl: prepared.initialUrl} : {})};
    let reference, traceTurns = null;
    if (format !== 'actions-only') {
      try {
        reference = await independentEffectfulReference(
          {...baseRefInput, mode: 'trace', traceSourceLength: prepared.source.length},
          {timeoutMs: prepared.timeoutMs},
        );
        traceTurns = Array.isArray(reference.traceTurns) ? reference.traceTurns : null;
      } catch (error) {
        if (!['reference_instrumentation_unsupported', 'reference_resource_limit'].includes(error?.category)) throw error;
        reference = await independentEffectfulReference(baseRefInput, {timeoutMs: prepared.timeoutMs});
        traceTurns = null;
      }
    } else {
      reference = await independentEffectfulReference(baseRefInput, {timeoutMs: prepared.timeoutMs});
    }
    demand(reference.callbackFailures.length === 0 && (reference.unhandledRejections ?? []).length === 0, 'Unsettled guest failures cannot be admitted');
    const turnEvents = Array.isArray(reference.turnEvents) ? reference.turnEvents : null;
    const result = {...prepared, bundle: null, outcome: reference.outcome, effects: reference.effects, traceTurns,
      ...(turnEvents ? {turnEvents} : {})};
    readableMessagesFromJournal(null, result, {traceFormat: format});
    return result;
  }
  const broker = createFixtureBroker(prepared.fixture), abort = new AbortController();
  const timer = setTimeout(() => { const error = new Error('Teacher execution timed out'); broker.abort(error); abort.abort(error); }, prepared.timeoutMs);
  try {
    const run = await executeWithNativeServices({entry: {text: prepared.executableSource, functionName: prepared.entry, args: prepared.args},
      services: broker.services, maxSteps: prepared.maxSteps, randomSeed: prepared.randomSeed, signal: abort.signal});
    const outcome = ownedEffectfulOutcome(run.bundle), effects = broker.finish();
    const reference = await independentEffectfulReference({source: prepared.executableSource, entry: prepared.entry,
      inputGraph: encodeNativeGraph(prepared.args), fixture: prepared.fixture, randomSeed: prepared.randomSeed}, {timeoutMs: prepared.timeoutMs});
    demand(reference.callbackFailures.length === 0 && (reference.unhandledRejections ?? []).length === 0, 'Unsettled guest failures cannot be admitted');
    demand(isDeepStrictEqual(outcome, reference.outcome) && isDeepStrictEqual(effects, reference.effects), 'Owned execution and native reference disagree');
    const result = {...prepared, bundle: run.bundle, outcome, effects};
    // Check that this conversation profile can preserve the entire episode before admission.
    readableMessagesFromJournal(run.bundle, result);
    return result;
  } finally { clearTimeout(timer); broker.abort(); }
}

function scalarText(token) {
  if (!Array.isArray(token) || !['undefined', 'null', 'bool', 'str', 'num', 'bigint'].includes(token[0])) return null;
  try { return JSON.stringify(encodeReadable(decode(token))); } catch { return null; }
}

function traceFormat(options = {}) {
  const value = options.traceFormat ?? 'full';
  demand(TINKER_TRACE_FORMATS.includes(value), 'traceFormat must be full, compact, or actions-only');
  return value;
}

function reasoningChannel(options = {}) {
  const value = options.reasoningChannel ?? 'thinking';
  demand(TINKER_REASONING_CHANNELS.includes(value), 'reasoningChannel must be thinking or text');
  return value;
}

function sourceNodes(source) {
  const nodes = new Map();
  function visit(node, owner = null) {
    if (!node || typeof node !== 'object') return;
    if (['FunctionDeclaration', 'FunctionExpression', 'ArrowFunctionExpression'].includes(node.type))
      owner = node.id?.name ?? (node.type === 'ArrowFunctionExpression' ? 'callback' : 'anonymous');
    if (typeof node.type === 'string' && Number.isInteger(node.start) && Number.isInteger(node.end))
      nodes.set(node.start + ':' + node.end, {node, owner});
    for (const value of Object.values(node)) {
      if (Array.isArray(value)) value.forEach(child => visit(child, owner));
      else if (value && typeof value === 'object') visit(value, owner);
    }
  }
  visit(parse(source, {ecmaVersion: 'latest', sourceType: 'script'}));
  return nodes;
}

const sourceText = (source, node) => node ? source.slice(node.start, node.end).replace(/\s+/g, ' ').trim() : '';
const isReference = token => Array.isArray(token) && token[0] === 'ref';

/** Describe only this event's source and recorded scalar/write values in a
 * concise, natural scratchpad format without duplicating branch/write steps
 * or inspecting the future heap. */
function traceLines(row, source, nodes, format, entryName) {
  if (format === 'actions-only' || !row.source || !['value', 'branch', 'return', 'throw', 'write'].includes(row.op)) return [];
  const code = sourceText(source, row.source), {node, owner} = nodes.get(row.source.start + ':' + row.source.end) ?? {};
  if (!code || code.length > 512) return [];
  const value = scalarText(row.result);
  if (row.op === 'branch') {
    // result/decision is a VM jump decision, which can invert the condition.
    // test is the actual JavaScript condition evaluated at this event.
    const condition = scalarText(row.test ?? row.operands?.[0]);
    const path = ['then', 'else'].includes(row.path) ? ' (' + row.path + ')' : '';
    return ['branch ' + code + (condition === null ? '' : ' => ' + condition) + path];
  }
  const lines = [];
  const operand = node?.type === 'VariableDeclarator' ? node.init : node?.type === 'AssignmentExpression' ? node.right : null;
  const referenceText = expression => expression && ['Identifier', 'MemberExpression'].includes(expression.type) ?
    sourceText(source, expression) : 'object';
  let coveredByWrite = false;
  for (const write of row.writes ?? []) {
    if (write.kind === 'property') {
      const target = node?.type === 'AssignmentExpression' ? node.left :
        ['UpdateExpression', 'UnaryExpression'].includes(node?.type) ? node.argument : null;
      if (format === 'compact' && !target && ['ArrayExpression', 'ObjectExpression', 'Literal', 'Property', 'SpreadElement', 'Identifier'].includes(node?.type)) continue;
      const name = target ? sourceText(source, target) : JSON.stringify(write.key) + ' in ' + code;
      if (write.present === false) { lines.push('delete ' + name); coveredByWrite = true; }
      else {
        const written = scalarText(write.value);
        if (written !== null) { lines.push(name + ' = ' + written); coveredByWrite = true; }
        else if (isReference(write.value)) { lines.push(name + ' -> ' + referenceText(operand)); coveredByWrite = true; }
      }
    } else if (write.kind === 'cell' && /^[A-Za-z_$][\w$]*$/.test(write.key)) {
      const written = scalarText(write.value);
      if (written !== null) { lines.push(write.key + ' = ' + written); coveredByWrite = true; }
      else if (isReference(write.value)) { lines.push(write.key + ' -> ' + referenceText(operand)); coveredByWrite = true; }
    }
  }
  if (['return', 'throw'].includes(row.op)) {
    const scope = owner && owner !== entryName ? ' (' + owner + ')' : '';
    if (isReference(row.result)) lines.push(row.op + scope + ' -> ' + referenceText(node?.argument));
    else if (value !== null) lines.push(row.op + scope + ' ' + value);
    return lines;
  }
  if (format === 'full' && value !== null && !coveredByWrite) lines.unshift(code + ' => ' + value);
  return lines;
}

function appendTraceLines(trace, added, row, source) {
  if (!added.length) return;
  // When a branch immediately follows the evaluation of its own condition
  // (`i<xs.length => true` -> `branch i<xs.length => true (then)`), or follows
  // a pathless short-circuit sub-branch on the same span, drop the redundant line.
  if (row.op === 'branch' && trace.length) {
    const code = sourceText(source, row.source);
    const cond = scalarText(row.test ?? row.operands?.[0]);
    if (cond !== null && trace.at(-1) === code + ' => ' + cond) trace.pop();
    else if (['then', 'else'].includes(row.path) && trace.at(-1).startsWith('branch ' + code + ' => ') &&
      !trace.at(-1).endsWith(' (then)') && !trace.at(-1).endsWith(' (else)')) trace.pop();
  }
  for (const line of added) {
    if (trace.at(-1) !== line) trace.push(line);
  }
}

function assistantMessage(action, trace, channel) {
  const actionBlock = '```json\n' + JSON.stringify(action) + '\n```';
  if (channel === 'thinking') {
    if (!trace.length) return {role: 'assistant', content: actionBlock};
    return {role: 'assistant', content: [
      {type: 'thinking', thinking: trace.join('\n')},
      {type: 'text', text: actionBlock},
    ]};
  }
  return {role: 'assistant', content: (trace.length ? trace.join('\n') + '\n' : '') + actionBlock};
}

function assistantToolCallMessage(operation, args, trace, channel, callId) {
  const tool_calls = [{
    type: 'function',
    id: callId,
    function: {name: operation, arguments: JSON.stringify({arguments: args})},
  }];
  if (channel === 'thinking') {
    if (!trace.length) return {role: 'assistant', content: '', tool_calls};
    return {role: 'assistant', content: [{type: 'thinking', thinking: trace.join('\n')}], tool_calls};
  }
  return {role: 'assistant', content: trace.join('\n'), tool_calls};
}

function observation(operation, status, value, toolCallId = null) {
  return {
    role: 'tool',
    ...(toolCallId ? {tool_call_id: toolCallId} : {}),
    name: operation,
    content: JSON.stringify({status, value: encodeReadable(value)}),
  };
}

function completionActionFromOutcome(outcome) {
  if (outcome.kind === 'cli') {
    return {type: 'complete', kind: 'cli', exitCode: outcome.exitCode, stdout: outcome.stdout, stderr: outcome.stderr};
  }
  const roots = graphRoots(outcome.graph), value = roots.pop();
  const completion = encodeReadable({arguments: roots, value});
  return {type: 'complete', kind: outcome.kind, arguments: completion.arguments, value: completion.value};
}

/** Converts canonical journal events into causal readable turns, using source
 * text and values rather than event IDs, heap IDs, hashes, or controller state. */
export function readableMessagesFromJournal(bundle, prepared, options = {}) {
  if (prepared?.language === 'wasm' || prepared?.task?.language === 'wasm') {
    return readableWasmMessages(prepared, options);
  }
  const format = traceFormat(options), channel = reasoningChannel(options);
  const batchParallelReads = Boolean(options.batchParallelReads);
  const maxBatchSize = options.maxBatchSize ?? 6;
  const finalize = msgs => batchParallelReads
    ? coalesceParallelToolMessages(msgs, {maxBatchSize, reasoningChannel: channel}).messages
    : msgs;
  const messages = initialMessages(prepared);
  const dispatches = prepared.effects.filter(row => row.kind === 'dispatch');
  const settlements = new Map(prepared.effects.filter(row => row.kind === 'settlement').map(row => [row.call, row]));
  if (bundle === null) {
    // Native V8 execution mode: emit exact recorded external tool-call sequence (and causal
    // code.load turns for multi-file tasks) plus final completion, attaching causal per-turn
    // native compact trace lines when available and requested.
    const turns = format !== 'actions-only' && Array.isArray(prepared.traceTurns) ? prepared.traceTurns : null;
    if (prepared.files && Array.isArray(prepared.turnEvents)) {
      let emittedDispatches = 0;
      for (let index = 0; index < prepared.turnEvents.length; index++) {
        const event = prepared.turnEvents[index];
        const callId = 'call_' + (index + 1);
        if (event.kind === 'code.load') {
          messages.push(assistantToolCallMessage('code.load', event.arguments, turns?.[index] ?? [], channel, callId));
          const loadResults = serveCodeLoad(prepared.files, event.arguments);
          messages.push(observation('code.load', 'fulfilled', loadResults, callId));
        } else {
          const receipt = dispatches[event.dispatchIndex];
          demand(receipt, 'Missing external dispatch for turn event');
          emittedDispatches++;
          const call = publicOperation(prepared, receipt.operation, graphRoots(receipt.arguments));
          messages.push(assistantToolCallMessage(call.operation, encodeReadable(call.arguments), turns?.[index] ?? [], channel, callId));
          const settlement = settlements.get(receipt.call);
          demand(settlement, 'Missing external settlement');
          messages.push(observation(call.operation, settlement.status, graphRoots(settlement.result)[0], callId));
        }
      }
      demand(emittedDispatches === dispatches.length, 'Multi-file turnEvents/dispatch count mismatch');
      messages.push(assistantMessage(completionActionFromOutcome(prepared.outcome), turns?.[prepared.turnEvents.length] ?? [], channel));
      return finalize(messages);
    }
    for (let index = 0; index < dispatches.length; index++) {
      const receipt = dispatches[index];
      const call = publicOperation(prepared, receipt.operation, graphRoots(receipt.arguments));
      const callId = 'call_' + (index + 1);
      messages.push(assistantToolCallMessage(call.operation, encodeReadable(call.arguments), turns?.[index] ?? [], channel, callId));
      const settlement = settlements.get(receipt.call);
      demand(settlement, 'Missing external settlement');
      messages.push(observation(call.operation, settlement.status, graphRoots(settlement.result)[0], callId));
    }
    messages.push(assistantMessage(completionActionFromOutcome(prepared.outcome), turns?.[dispatches.length] ?? [], channel));
    return finalize(messages);
  }
  const nodes = format === 'actions-only' ? null : sourceNodes(prepared.source);
  const rows = normalizeJournal(bundle).events;
  let called = 0, pending = null, trace = [];
  for (const row of rows) {
    if (row.op === 'request') {
      demand(pending === null, 'Concurrent requests require a separate execution profile');
      const receipt = dispatches[called++];
      demand(receipt && receipt.operation === row.operation, 'Journal request/receipt mismatch');
      const call = publicOperation(prepared, receipt.operation, graphRoots(receipt.arguments));
      const callId = 'call_' + called;
      messages.push(assistantToolCallMessage(call.operation, encodeReadable(call.arguments), trace, channel, callId));
      trace = []; pending = {effect: row.effect, call: receipt.call, operation: call.operation, callId};
    } else if (row.op === 'observe' && row.effect) {
      demand(pending && row.effect === pending.effect, 'Observation without its pending request');
      const receipt = settlements.get(pending.call);
      demand(receipt, 'Missing external settlement');
      messages.push(observation(pending.operation, receipt.status, graphRoots(receipt.result)[0], pending.callId)); pending = null;
    } else {
      if (row.source?.end <= prepared.source.length)
        appendTraceLines(trace, traceLines(row, prepared.source, nodes, format, prepared.entry), row, prepared.source);
    }
  }
  demand(pending === null && called === dispatches.length, 'Incomplete readable episode');
  const roots = graphRoots(prepared.outcome.graph), value = roots.pop();
  const completion = encodeReadable({arguments: roots, value});
  messages.push(assistantMessage({type: 'complete', kind: prepared.outcome.kind,
    arguments: completion.arguments, value: completion.value}, trace, channel));
  return finalize(messages);
}

export async function exportTinkerExample(input, options = {}) {
  if (input?.language === 'wasm') return await exportWasmExample(input, options);
  const format = traceFormat(options), channel = reasoningChannel(options);
  const batchParallelReads = Boolean(options.batchParallelReads);
  const maxBatchSize = options.maxBatchSize ?? 6;
  const prepared = await prepareTinkerTask(input, {traceFormat: format});
  const messages = readableMessagesFromJournal(prepared.bundle, prepared, {
    traceFormat: format, reasoningChannel: channel, batchParallelReads, maxBatchSize,
  });
  const traceAudit = await auditTeacherConversation(prepared, messages, {
    traceFormat: format, reasoningChannel: channel, batchParallelReads, maxBatchSize,
  });
  return {schema: TINKER_EXECUTION_SCHEMA, id: prepared.id, family: prepared.family, sourceHash: prepared.sourceHash,
    task: prepared.task, messages,
    metadata: {...clone(input.metadata ?? {}),
      ...(input.features ? {features: clone(input.features)} : {}), ...(input.tier !== undefined ? {tier: input.tier} : {}),
      sourceVerified: true, teacher: prepared.executionMode === 'native' ? 'native-v8-reference' : 'owned-runtime+native-reference', traceFormat: format, reasoningChannel: channel, traceAudit,
      ...(batchParallelReads ? {batchParallelReads: true, maxBatchSize} : {}),
      traceRenderer: 'causal-event-source', referenceNarrationScope: 'event-source-aliases-without-final-heap-inference',
      externalObservationsTrainable: false, runtimeIdentifiersInTargets: false,
      externalCalls: prepared.fixture.calls.length,
      ...(prepared.files ? {codeLoadCalls: (prepared.turnEvents ?? []).filter(e => e.kind === 'code.load').length,
        fileCount: Object.keys(prepared.files).length, entryFile: prepared.entryFile} : {}),
      profile: 'sequential-data-execution',
      exceptionProfile: 'declared-error/name-message/1', optimizerSteps: 0}};
}

/** Replay all teacher actions through a fresh student boundary and match every
 * observation byte-for-byte. Canonical comparison additionally establishes
 * that narration came only from the causal event renderer for the named
 * format and reasoning channel. */
export async function auditTeacherConversation(prepared, messages, options = {}) {
  if (prepared?.language === 'wasm' || prepared?.task?.language === 'wasm') {
    return await auditWasmConversation(prepared, messages, options);
  }
  const format = traceFormat(options), channel = reasoningChannel(options);
  const batchParallelReads = Boolean(options.batchParallelReads);
  const maxBatchSize = options.maxBatchSize ?? 6;
  demand(Array.isArray(messages), 'Teacher conversation must be an array');
  const initial = initialMessages(prepared);
  demand(isDeepStrictEqual(messages.slice(0, initial.length), initial), 'Teacher initial prompt differs from live prompt');
  demand(isDeepStrictEqual(messages, readableMessagesFromJournal(prepared.bundle, prepared, {
    traceFormat: format, reasoningChannel: channel, batchParallelReads, maxBatchSize,
  })),
    'Teacher narration or observations differ from causal source events');
  const session = createTinkerSession(prepared);
  let index = initial.length, calls = 0, narrationLines = 0, assistantBytes = 0, observationBytes = 0;
  try {
    while (index < messages.length) {
      const message = messages[index++];
      demand(message.role === 'assistant' && (typeof message.content === 'string' || Array.isArray(message.content)), 'Expected a teacher action');
      const visible = assistantVisibleText(message);
      const thinking = assistantThinkingText(message);
      const action = parseStudentAction(message);
      const fence = visible.indexOf('```');
      const prose = Array.isArray(message.tool_calls) && message.tool_calls.length
        ? visible.trim()
        : (fence < 0 ? '' : visible.slice(0, fence).trim());
      const narration = [thinking.trim(), prose].filter(Boolean).join('\n');
      if (narration) narrationLines += narration.split('\n').length;
      assistantBytes += Buffer.byteLength(visible) + Buffer.byteLength(thinking) +
        (message.tool_calls ? Buffer.byteLength(JSON.stringify(message.tool_calls)) : 0);
      const next = await session.step(message, 0);
      demand(!next.done || next.grade.success, 'Teacher replay failed complete execution');
      if (action.type === 'call') calls++;
      else if (action.type === 'calls') calls += action.calls.length;
      for (const obs of next.messages) {
        demand(isDeepStrictEqual(messages[index++], obs), 'Teacher observation differs from the actual environment');
        observationBytes += Buffer.byteLength(obs.content);
      }
      demand(!next.done || index === messages.length, 'Teacher conversation continues after completion');
    }
    demand(session.grade().success, 'Teacher conversation never completed');
    if (format === 'actions-only') demand(narrationLines === 0, 'Removed teacher narration remains in the input');
    return {replayVerified: true, canonicalCausalNarration: true, observationsMatched: true,
      traceFormat: format, reasoningChannel: channel, messages: messages.length, calls, narrationLines, assistantBytes, observationBytes};
  } finally { session.close(); }
}

const ARGUMENTS_PROVIDED = Symbol('argumentsProvided');

function validateActionObject(action) {
  demand(plain(action), 'Expected a JSON action object');
  if (action.type === 'call') {
    const fields = Object.keys(action).sort().join(',');
    demand(fields === 'arguments,operation,type' && typeof action.operation === 'string', 'Invalid external call action');
    if (action.operation === CONTEXT_HANDOVER_OPERATION && plain(action.arguments)) {
      return {...action, arguments: [action.arguments]};
    }
    return action;
  }
  if ((action.type === 'complete' || !own(action, 'type')) && action.kind === 'cli') {
    const keys = Object.keys(action).sort().join(',');
    const allowed = keys === 'exitCode,kind,stderr,stdout,type' || keys === 'exitCode,kind,stderr,stdout';
    demand(
      allowed &&
      Number.isInteger(action.exitCode) &&
      typeof action.stdout === 'string' &&
      typeof action.stderr === 'string',
      'Invalid CLI completion action',
    );
    return {type: 'complete', kind: 'cli', exitCode: action.exitCode, stdout: action.stdout, stderr: action.stderr};
  }
  if ((action.type === 'complete' || !own(action, 'type')) && ['return', 'throw'].includes(action.kind)) {
    const keys = Object.keys(action).sort().join(',');
    const allowed = keys === 'arguments,kind,type,value'
      || keys === 'kind,type,value'
      || keys === 'arguments,kind,value'
      || keys === 'kind,value';
    demand(allowed, 'Invalid completion action');
    const hasArgs = own(action, 'arguments');
    const out = {
      type: 'complete',
      kind: action.kind,
      arguments: hasArgs ? action.arguments : [],
      value: action.value,
    };
    Object.defineProperty(out, ARGUMENTS_PROVIDED, {value: hasArgs, enumerable: false});
    return out;
  }
  throw new TypeError('Unknown action type');
}

function parseToolCall(tc) {
  const fn = tc?.function;
  demand(fn && typeof fn.name === 'string' && fn.name.length > 0, 'Invalid tool call function');
  let rawArgs = fn.arguments;
  if (typeof rawArgs === 'string') {
    const trimmedArgs = rawArgs.trim();
    rawArgs = trimmedArgs ? JSON.parse(trimmedArgs) : {};
  }
  let args;
  if (Array.isArray(rawArgs)) args = rawArgs;
  else if (plain(rawArgs) && Array.isArray(rawArgs.arguments) && Object.keys(rawArgs).length === 1) args = rawArgs.arguments;
  else if (fn.name === 'code.load' && plain(rawArgs) && plain(rawArgs.arguments) && Object.keys(rawArgs).length === 1) args = [rawArgs.arguments];
  else if (fn.name === 'code.load' && plain(rawArgs) && typeof rawArgs.path === 'string') args = [rawArgs];
  else if (fn.name === CONTEXT_HANDOVER_OPERATION && plain(rawArgs) && plain(rawArgs.arguments) && Object.keys(rawArgs).length === 1) args = [rawArgs.arguments];
  else if (fn.name === CONTEXT_HANDOVER_OPERATION && plain(rawArgs) && typeof rawArgs.state === 'string') args = [rawArgs];
  else if (plain(rawArgs) && Object.keys(rawArgs).length === 0) args = [];
  else throw new TypeError('Invalid tool call arguments');
  const toolCallId = typeof tc.id === 'string' && tc.id.length > 0 ? tc.id : null;
  return {type: 'call', operation: fn.name, arguments: args, ...(toolCallId ? {toolCallId} : {})};
}

export function parseStudentAction(input) {
  if (input && typeof input === 'object' && !Array.isArray(input) && Array.isArray(input.tool_calls) && input.tool_calls.length > 0) {
    if (input.tool_calls.length === 1) return parseToolCall(input.tool_calls[0]);
    return {type: 'calls', calls: input.tool_calls.map(parseToolCall)};
  }
  const text = typeof input === 'string' ? input : assistantVisibleText(input);
  demand(typeof text === 'string' && text.length <= 1048576, 'Invalid action text');
  const trimmed = text.trim();
  // Match fenced json or unfenced-language blocks; ignore non-action code fences (e.g. ```js ...```) in reasoning prose.
  const fenced = [...trimmed.matchAll(/```(?:json)?[ \t]*\r?\n?([\s\S]*?)```/g)];
  const actionFences = [];
  for (const match of fenced) {
    try {
      const parsed = JSON.parse(match[1].trim());
      if (plain(parsed) && (typeof parsed.type === 'string' || ['cli', 'return', 'throw'].includes(parsed.kind))) actionFences.push({match, parsed});
    } catch { /* Non-JSON prose code block; ignore. */ }
  }
  if (actionFences.length) {
    demand(actionFences.length === 1, 'Expected exactly one action fence');
    const {match, parsed} = actionFences[0];
    const trailing = trimmed.slice(match.index + match[0].length).trim();
    demand(trailing.length === 0 || /^[.!?]+$/.test(trailing), 'Action fence must end the turn');
    return validateActionObject(parsed);
  }
  if (fenced.length) {
    // There was a json/plain fence at the end that failed JSON parsing.
    const last = fenced.at(-1);
    const trailing = trimmed.slice(last.index + last[0].length).trim();
    demand(trailing.length === 0 || /^[.!?]+$/.test(trailing), 'Action fence must end the turn');
    let parsed;
    try { parsed = JSON.parse(last[1].trim()); } catch { throw new TypeError('Expected one JSON action'); }
    return validateActionObject(parsed);
  }
  let action;
  try {
    action = JSON.parse(trimmed);
  } catch {
    // Allow concise reasoning prose followed by a single trailing bare JSON completion object.
    const body = trimmed.replace(/[.!?]+$/, '').trimEnd();
    if (body.endsWith('}')) {
      let attempts = 0;
      for (let pos = body.lastIndexOf('{'); pos >= 0 && attempts < 64; pos = pos > 0 ? body.lastIndexOf('{', pos - 1) : -1) {
        attempts++;
        try {
          const cand = JSON.parse(body.slice(pos));
          if (plain(cand) && (typeof cand.type === 'string' || ['cli', 'return', 'throw'].includes(cand.kind))) {
            action = cand;
            break;
          }
        } catch { /* Keep scanning backwards for outer object start. */ }
      }
    }
    if (!action) throw new TypeError('Expected one JSON action');
  }
  return validateActionObject(action);
}

const PURE_COMMUTATIVE_READ_OPS = new Set([
  'env.get', 'env.has', 'env.list', 'env.keys', 'env.cwd',
  'fs.exists', 'fs.stat', 'fs.isFile', 'fs.isDir', 'fs.listdir', 'fs.readdir', 'fs.list',
  'fs.readText', 'fs.readBytes',
  'kv_get', 'kv.get', 'kv.has', 'kv.list', 'kv.keys',
  'browser.storageGet', 'browser.storage.getItem', 'browser.storage.length', 'browser.storage.key',
  'http.get',
  'db.table_stats', 'db.index_lookup', 'db.scan_table',
]);

const NAV_READ_OPS = new Set(['code.load', 'code.search', 'code.list']);
const FS_PROBE_OPS = new Set(['fs.exists', 'fs.isFile', 'fs.isDir', 'fs.stat', 'fs.readdir', 'fs.listdir', 'fs.list']);
const FS_READ_OPS = new Set(['fs.readText', 'fs.readBytes', 'fs.readdir', 'fs.listdir', 'fs.list', 'fs.stat', 'fs.isFile', 'fs.isDir']);
const KV_PROBE_OPS = new Set(['kv.has', 'kv.keys', 'kv.list']);
const KV_READ_OPS = new Set(['kv.get', 'kv_get', 'kv.has']);
const ENV_PROBE_OPS = new Set(['env.has', 'env.keys', 'env.list']);
const ENV_READ_OPS = new Set(['env.get', 'env.has']);
const NAV_PROBE_OPS = new Set(['code.search', 'code.list']);

function extractTextTokens(text, out = new Set()) {
  if (typeof text !== 'string' || !text) return out;
  for (const m of text.matchAll(/[A-Za-z_][A-Za-z0-9_]{1,}/g)) out.add(m[0]);
  for (const m of text.matchAll(/[A-Za-z0-9_./:-]{3,}/g)) {
    const tok = m[0];
    if (tok.includes('/') || tok.includes('.') || tok.includes(':') || tok.includes('-')) out.add(tok);
  }
  for (const m of text.matchAll(/\b\d+(?:\.\d+)?\b/g)) out.add(m[0]);
  return out;
}

function extractValueTokens(value, out = new Set(), depth = 0) {
  if (depth > 16 || value === null || value === undefined) return out;
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (trimmed.length >= 2) out.add(trimmed);
    extractTextTokens(value, out);
    for (const seg of value.split('/')) {
      if (seg.length >= 2) out.add(seg);
    }
    return out;
  }
  if (typeof value === 'number' && Number.isFinite(value)) {
    out.add(String(value));
    return out;
  }
  if (Array.isArray(value)) {
    for (const item of value) extractValueTokens(item, out, depth + 1);
    return out;
  }
  if (typeof value === 'object') {
    for (const v of Object.values(value)) extractValueTokens(v, out, depth + 1);
  }
  return out;
}

function extractObservationTokens(obsMessage, out = new Set()) {
  const content = typeof obsMessage?.content === 'string' ? obsMessage.content : '';
  if (!content) return out;
  try {
    const parsed = JSON.parse(content);
    if (plain(parsed) && own(parsed, 'value')) {
      extractValueTokens(parsed.value, out);
      return out;
    }
  } catch { /* fall back to raw text */ }
  extractTextTokens(content, out);
  return out;
}

function messageAllText(message) {
  const parts = [];
  if (typeof message?.content === 'string') parts.push(message.content);
  else if (Array.isArray(message?.content)) {
    for (const part of message.content) {
      if (part?.type === 'thinking' && typeof part.thinking === 'string') parts.push(part.thinking);
      else if (part?.type === 'text' && typeof part.text === 'string') parts.push(part.text);
    }
  }
  if (Array.isArray(message?.tool_calls)) {
    for (const tc of message.tool_calls) {
      if (tc?.function?.name) parts.push(tc.function.name);
      if (typeof tc?.function?.arguments === 'string') parts.push(tc.function.arguments);
    }
  }
  return parts.join('\n');
}

function isCoalesceableCall(operation, args) {
  return NAV_READ_OPS.has(operation) || isCommutativeReadCall(operation, args);
}

function parseCallEntry(tc) {
  try {
    const parsed = parseToolCall(tc);
    const canonOp = canonicalizeOperationName(parsed.operation);
    return {tc, parsed, canonOp, signature: canonOp + ':' + JSON.stringify(parsed.arguments)};
  } catch {
    return null;
  }
}

function isControlDependentProbe(batchEntries, batchObsList, nextEntry) {
  const nextOp = nextEntry.canonOp;
  const nextArgs = nextEntry.parsed.arguments;
  const nextTarget = typeof nextArgs[0] === 'string' ? nextArgs[0] : null;
  for (let i = 0; i < batchEntries.length; i++) {
    const prev = batchEntries[i];
    const prevOp = prev.canonOp;
    const prevArgs = prev.parsed.arguments;
    const prevTarget = typeof prevArgs[0] === 'string' ? prevArgs[0] : null;
    if (FS_PROBE_OPS.has(prevOp) && FS_READ_OPS.has(nextOp)) {
      if (prevOp === 'fs.readdir' || prevOp === 'fs.listdir' || prevOp === 'fs.list') return true;
      if (prevTarget !== null && nextTarget !== null &&
          normalizeVirtualPath(prevTarget) === normalizeVirtualPath(nextTarget)) return true;
    }
    if (KV_PROBE_OPS.has(prevOp) && KV_READ_OPS.has(nextOp)) {
      if (prevOp === 'kv.keys' || prevOp === 'kv.list') return true;
      if (prevTarget !== null && prevTarget === nextTarget) return true;
    }
    if (ENV_PROBE_OPS.has(prevOp) && ENV_READ_OPS.has(nextOp)) {
      if (prevOp === 'env.keys' || prevOp === 'env.list') return true;
      if (prevTarget !== null && prevTarget === nextTarget) return true;
    }
    if (NAV_PROBE_OPS.has(prevOp) && nextOp === 'code.load') {
      const obsText = typeof batchObsList[i]?.content === 'string' ? batchObsList[i].content : '';
      for (const req of nextArgs) {
        if (plain(req)) {
          if (typeof req.path === 'string' && req.path && obsText.includes(req.path)) return true;
          if (typeof req.symbol === 'string' && req.symbol && obsText.includes(req.symbol)) return true;
        }
      }
    }
  }
  return false;
}

function hasControlFlowThinking(thinkingText) {
  if (!thinkingText) return false;
  return /(?:^|\n)\s*(?:branch|throw|catch)\b/.test(thinkingText);
}

function extractTurnReasoning(message) {
  const thinking = assistantThinkingText(message).trim();
  if (thinking) return thinking;
  if (Array.isArray(message.tool_calls) && message.tool_calls.length && typeof message.content === 'string') {
    return message.content.trim();
  }
  return '';
}

function prependDeferredThinking(message, deferredLines, channel) {
  if (!deferredLines.length) return message;
  const prefix = deferredLines.join('\n').trim();
  if (!prefix) return message;
  const out = clone(message);
  const hasTools = Array.isArray(out.tool_calls) && out.tool_calls.length > 0;
  if (Array.isArray(out.content)) {
    const thinkPart = out.content.find(p => p?.type === 'thinking');
    if (thinkPart) {
      thinkPart.thinking = thinkPart.thinking ? prefix + '\n' + thinkPart.thinking : prefix;
    } else {
      out.content.unshift({type: 'thinking', thinking: prefix});
    }
    return out;
  }
  const existing = typeof out.content === 'string' ? out.content : '';
  if (channel === 'thinking') {
    if (hasTools) {
      const combined = existing.trim() ? prefix + '\n' + existing.trim() : prefix;
      out.content = [{type: 'thinking', thinking: combined}];
    } else {
      out.content = [{type: 'thinking', thinking: prefix}, {type: 'text', text: existing}];
    }
    return out;
  }
  out.content = existing ? prefix + '\n' + existing : prefix;
  return out;
}

/** Deterministically coalesce consecutive independent pure-read / navigation
 * tool-call turns in the same causal epoch into parallel multi-tool_calls turns,
 * deferring intermediate post-observation reasoning to the next turn so no
 * future observation ever leaks into an earlier assistant turn. */
export function coalesceParallelToolMessages(messages, {maxBatchSize = 6, reasoningChannel: optChannel} = {}) {
  demand(Array.isArray(messages), 'messages must be an array');
  demand(Number.isSafeInteger(maxBatchSize) && maxBatchSize >= 2 && maxBatchSize <= 64,
    'maxBatchSize must be an integer in [2, 64]');
  const inferredChannel = optChannel ?? (messages.some(m =>
    m?.role === 'assistant' && Array.isArray(m.tool_calls) && m.tool_calls.length > 0 &&
    typeof m.content === 'string' && m.content.trim().length > 0)
    ? 'text' : 'thinking');
  const firstAssistant = messages.findIndex(m => m?.role === 'assistant');
  if (firstAssistant < 0) {
    return {messages: clone(messages), turnsBefore: 0, turnsAfter: 0, parallelTurns: 0, coalescedCalls: 0};
  }
  const knownTokens = new Set();
  const output = [];
  for (let i = 0; i < firstAssistant; i++) {
    output.push(clone(messages[i]));
    extractTextTokens(messageAllText(messages[i]), knownTokens);
  }
  // Parse assistant turns paired with their consecutive tool observations.
  const turns = [];
  let idx = firstAssistant;
  while (idx < messages.length) {
    const msg = messages[idx];
    if (msg?.role !== 'assistant') {
      turns.push({kind: 'passthrough', message: clone(msg), observations: []});
      idx++;
      continue;
    }
    const toolCalls = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];
    const obs = [];
    idx++;
    while (idx < messages.length && messages[idx]?.role === 'tool') {
      obs.push(clone(messages[idx]));
      idx++;
    }
    const entries = toolCalls.length ? toolCalls.map(parseCallEntry) : [];
    const validTools = toolCalls.length > 0 && entries.every(Boolean) && obs.length === toolCalls.length;
    turns.push({kind: validTools ? 'tool' : 'other', message: clone(msg), entries, observations: obs});
  }

  let turnsBefore = 0, turnsAfter = 0, parallelTurns = 0, coalescedCalls = 0;
  for (const t of turns) if (t.kind !== 'passthrough') turnsBefore++;

  let deferredThinking = [];
  let cursor = 0;
  while (cursor < turns.length) {
    const first = turns[cursor];
    if (first.kind === 'passthrough') {
      output.push(first.message);
      extractTextTokens(messageAllText(first.message), knownTokens);
      cursor++;
      continue;
    }
    const startMsg = prependDeferredThinking(first.message, deferredThinking, inferredChannel);
    deferredThinking = [];
    if (first.kind !== 'tool' || !first.entries.every(e => isCoalesceableCall(e.canonOp, e.parsed.arguments))) {
      output.push(startMsg);
      extractTextTokens(messageAllText(startMsg), knownTokens);
      for (const o of first.observations) {
        output.push(o);
        extractObservationTokens(o, knownTokens);
      }
      turnsAfter++;
      if (Array.isArray(startMsg.tool_calls) && startMsg.tool_calls.length > 1) parallelTurns++;
      cursor++;
      continue;
    }

    const batchEntries = [...first.entries];
    const batchObs = [...first.observations];
    const batchSignatures = new Set(batchEntries.map(e => e.signature));
    const batchObsTokens = new Set();
    for (const o of batchObs) extractObservationTokens(o, batchObsTokens);
    const nextDeferred = [];
    let mergedCount = 1;

    while (cursor + mergedCount < turns.length) {
      const next = turns[cursor + mergedCount];
      if (next.kind !== 'tool') break;
      if (batchEntries.length + next.entries.length > maxBatchSize) break;
      if (!next.entries.every(e => isCoalesceableCall(e.canonOp, e.parsed.arguments))) break;
      const nextThinking = extractTurnReasoning(next.message);
      if (hasControlFlowThinking(nextThinking)) break;
      let canMerge = true;
      for (const entry of next.entries) {
        if (batchSignatures.has(entry.signature)) { canMerge = false; break; }
        if (isControlDependentProbe(batchEntries, batchObs, entry)) { canMerge = false; break; }
        const argTokens = extractValueTokens(entry.parsed.arguments);
        for (const tok of argTokens) {
          if (batchObsTokens.has(tok) && !knownTokens.has(tok)) {
            canMerge = false;
            break;
          }
        }
        if (!canMerge) break;
      }
      if (!canMerge) break;
      if (nextThinking) nextDeferred.push(nextThinking);
      for (const entry of next.entries) {
        batchEntries.push(entry);
        batchSignatures.add(entry.signature);
      }
      for (const o of next.observations) {
        batchObs.push(o);
        extractObservationTokens(o, batchObsTokens);
      }
      mergedCount++;
    }

    // Ensure unique tool_call_ids inside the merged turn.
    const seenIds = new Set();
    const mergedToolCalls = [];
    const mergedObs = [];
    for (let i = 0; i < batchEntries.length; i++) {
      const tc = clone(batchEntries[i].tc);
      const o = clone(batchObs[i]);
      let cid = tc.id || o.tool_call_id || ('call_' + (i + 1));
      if (seenIds.has(cid)) {
        let suffix = 2;
        while (seenIds.has(`${cid}_${suffix}`)) suffix++;
        cid = `${cid}_${suffix}`;
      }
      seenIds.add(cid);
      tc.id = cid;
      o.tool_call_id = cid;
      mergedToolCalls.push(tc);
      mergedObs.push(o);
    }

    const emittedMsg = {...startMsg, tool_calls: mergedToolCalls};
    output.push(emittedMsg);
    extractTextTokens(messageAllText(emittedMsg), knownTokens);
    for (const o of mergedObs) {
      output.push(o);
      extractObservationTokens(o, knownTokens);
    }
    turnsAfter++;
    if (mergedToolCalls.length > 1) parallelTurns++;
    if (mergedCount > 1) coalescedCalls += mergedToolCalls.length;
    deferredThinking = nextDeferred;
    cursor += mergedCount;
  }

  return {messages: output, turnsBefore, turnsAfter, parallelTurns, coalescedCalls};
}

const HTTP_METHOD_CHECKED_OPS = new Set(['http.request', 'browser.fetch']);
const READ_ONLY_HTTP_METHODS = new Set(['GET', 'HEAD']);

function extractHttpRequestMethod(args) {
  if (!Array.isArray(args) || args.length === 0) return null;
  const first = args[0];
  if (plain(first)) {
    if (!own(first, 'method') || first.method === undefined || first.method === null) return 'GET';
    if (typeof first.method === 'string') {
      const method = first.method.trim().toUpperCase();
      return method.length > 0 ? method : null;
    }
    return null;
  }
  if (typeof first === 'string') {
    if (args.length === 1) return 'GET';
    const second = args[1];
    if (second === undefined || second === null) return 'GET';
    if (typeof second === 'string') {
      const method = second.trim().toUpperCase();
      return method.length > 0 ? method : null;
    }
    if (plain(second)) {
      if (!own(second, 'method') || second.method === undefined || second.method === null) return 'GET';
      if (typeof second.method === 'string') {
        const method = second.method.trim().toUpperCase();
        return method.length > 0 ? method : null;
      }
      return null;
    }
    return null;
  }
  return null;
}

function isReadOnlySqliteSelect(args) {
  if (!Array.isArray(args) || args.length === 0) return false;
  const first = args[0];
  let sql = null;
  if (typeof first === 'string') sql = first;
  else if (plain(first)) {
    if (typeof first.sql === 'string') sql = first.sql;
    else if (typeof first.query === 'string') sql = first.query;
  }
  if (typeof sql !== 'string') return false;
  let rest = sql;
  while (true) {
    const trimmed = rest.trimStart();
    if (trimmed.startsWith('--')) {
      const nl = trimmed.indexOf('\n');
      rest = nl < 0 ? '' : trimmed.slice(nl + 1);
    } else if (trimmed.startsWith('/*')) {
      const end = trimmed.indexOf('*/', 2);
      if (end < 0) return false;
      rest = trimmed.slice(end + 2);
    } else {
      rest = trimmed;
      break;
    }
  }
  const body = rest.replace(/;+\s*$/, '');
  return /^SELECT\b/i.test(body) && !body.includes(';');
}

/** Return true iff (operation, args) is a pure/commutative read that may
 * reorder freely within its causal epoch before the next mutating/nondeterministic barrier.
 * Unknown operations conservatively default to strict barriers (false). */
export function isCommutativeReadCall(operation, args = []) {
  if (typeof operation !== 'string') return false;
  const canon = canonicalizeOperationName(operation);
  if (PURE_COMMUTATIVE_READ_OPS.has(canon)) return true;
  if (HTTP_METHOD_CHECKED_OPS.has(canon)) {
    const method = extractHttpRequestMethod(args);
    return method !== null && READ_ONLY_HTTP_METHODS.has(method);
  }
  if (canon === 'sqlite3.query') {
    return isReadOnlySqliteSelect(args);
  }
  return false;
}

function expectedFixtureCallIsRead(call, isNative) {
  const canon = canonicalizeOperationName(call.operation);
  if (PURE_COMMUTATIVE_READ_OPS.has(canon)) return true;
  if (HTTP_METHOD_CHECKED_OPS.has(canon) || canon === 'sqlite3.query') {
    const decodedArgs = call.arguments !== undefined
      ? call.arguments
      : (isNative ? realizeGraph(call.argumentGraph) : decodeOwnedGraph(JSON.stringify(call.argumentGraph)));
    return isCommutativeReadCall(canon, decodedArgs);
  }
  return false;
}

function normalizeHttpHeadersArg(value) {
  if (value === null || value === undefined || value === '') return {};
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (!trimmed) return {};
    if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
      try {
        const parsed = JSON.parse(trimmed);
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed;
      } catch {
        return null;
      }
    }
    return null;
  }
  if (plain(value)) return value;
  return null;
}

function normalizeHttpBodyArg(value) {
  return value === undefined || value === null ? '' : value;
}

const ALLOWED_HTTP_REQUEST_KEYS = new Set(['url', 'method', 'headers', 'body']);

export function canonicalizeHttpRequestArgs(args) {
  if (!Array.isArray(args)) return null;
  if (args.length === 1 && plain(args[0])) {
    const req = args[0];
    for (const k of Object.keys(req)) {
      if (!ALLOWED_HTTP_REQUEST_KEYS.has(k)) return null;
    }
    if (typeof req.url !== 'string') return null;
    let method;
    if (req.method === undefined || req.method === null) method = 'GET';
    else if (typeof req.method === 'string') {
      method = req.method.trim().toUpperCase();
      if (!method) return null;
    } else return null;
    const headers = normalizeHttpHeadersArg(req.headers);
    if (headers === null) return null;
    const body = normalizeHttpBodyArg(req.body);
    return {url: req.url, method, headers, body};
  }
  if (args.length === 4 && typeof args[0] === 'string') {
    let method;
    if (args[1] === undefined || args[1] === null) method = 'GET';
    else if (typeof args[1] === 'string') {
      method = args[1].trim().toUpperCase();
      if (!method) return null;
    } else return null;
    const headers = normalizeHttpHeadersArg(args[2]);
    if (headers === null) return null;
    const body = normalizeHttpBodyArg(args[3]);
    return {url: args[0], method, headers, body};
  }
  return null;
}

const DEFAULT_TRANSPORT_CONTENT_TYPES = new Set([
  'application/x-www-form-urlencoded',
  'text/plain',
]);

function normalizeContentTypeMediaType(value) {
  if (typeof value !== 'string') return null;
  const mediaType = value.split(';')[0].trim().toLowerCase();
  return mediaType || null;
}

function isDefaultTransportContentType(value) {
  const media = normalizeContentTypeMediaType(value);
  return media !== null && DEFAULT_TRANSPORT_CONTENT_TYPES.has(media);
}

function httpBodyIsPresent(body) {
  if (body === null || body === undefined || body === '') return false;
  if (typeof body === 'string') return body.length > 0;
  if (ArrayBuffer.isView(body)) return body.byteLength > 0;
  return true;
}

function normalizeHeaderEntries(headers) {
  if (!plain(headers)) return null;
  const out = new Map();
  for (const [k, v] of Object.entries(headers)) {
    const lk = String(k).trim().toLowerCase();
    if (!lk || out.has(lk)) return null;
    out.set(lk, typeof v === 'string' ? v.trim() : v);
  }
  return out;
}

export function httpHeadersSemanticallyEqual(actualHeaders, expectedHeaders, hasBody = false) {
  if (isDeepStrictEqual(actualHeaders, expectedHeaders)) return true;
  const actualMap = normalizeHeaderEntries(actualHeaders);
  const expectedMap = normalizeHeaderEntries(expectedHeaders);
  if (actualMap === null || expectedMap === null) return false;

  for (const [key, actualVal] of actualMap.entries()) {
    if (key === 'content-type') continue;
    if (!expectedMap.has(key)) return false;
    const expectedVal = expectedMap.get(key);
    if (typeof actualVal === 'string' && typeof expectedVal === 'string') {
      const aCmp = key === 'accept' ? actualVal.toLowerCase() : actualVal;
      const eCmp = key === 'accept' ? expectedVal.toLowerCase() : expectedVal;
      if (aCmp !== eCmp) return false;
    } else if (!isDeepStrictEqual(actualVal, expectedVal)) {
      return false;
    }
  }
  for (const key of expectedMap.keys()) {
    if (key === 'content-type') continue;
    if (!actualMap.has(key)) return false;
  }

  const actualHasCt = actualMap.has('content-type');
  const expectedHasCt = expectedMap.has('content-type');
  if (!actualHasCt && !expectedHasCt) return true;
  if (actualHasCt && expectedHasCt) {
    const actualMedia = normalizeContentTypeMediaType(actualMap.get('content-type'));
    const expectedMedia = normalizeContentTypeMediaType(expectedMap.get('content-type'));
    if (actualMedia !== null && expectedMedia !== null) {
      return actualMedia === expectedMedia;
    }
    return isDeepStrictEqual(actualMap.get('content-type'), expectedMap.get('content-type'));
  }
  if (!actualHasCt && expectedHasCt) {
    return Boolean(hasBody) && isDefaultTransportContentType(expectedMap.get('content-type'));
  }
  return false;
}

function httpBodiesSemanticallyEqual(actualBody, expectedBody, strictBytes = false) {
  if (isDeepStrictEqual(actualBody, expectedBody)) return true;
  if (strictBytes || typeof actualBody !== 'string' || typeof expectedBody !== 'string') return false;
  const aTrim = actualBody.trim();
  const bTrim = expectedBody.trim();
  if (!aTrim || !bTrim) return false;
  if ((aTrim[0] === '{' || aTrim[0] === '[') && (bTrim[0] === '{' || bTrim[0] === '[')) {
    try {
      return isDeepStrictEqual(JSON.parse(aTrim), JSON.parse(bTrim));
    } catch {
      return false;
    }
  }
  return false;
}

function semanticFlatEqual(a, b, seenA = new Set(), seenB = new Set()) {
  if (Object.is(a, b)) return true;
  if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') return false;
  if (seenA.has(a) || seenB.has(b)) {
    // Cyclic structure: fall back to canonical graph equality.
    return isDeepStrictEqual(describeGraph([a]), describeGraph([b]));
  }
  if (a instanceof Error || b instanceof Error) {
    if (!(a instanceof Error && b instanceof Error)) return false;
    return a.name === b.name && a.message === b.message;
  }
  if (a instanceof Date || b instanceof Date) {
    return a instanceof Date && b instanceof Date && Object.is(a.getTime(), b.getTime());
  }
  if (a instanceof RegExp || b instanceof RegExp) {
    return a instanceof RegExp && b instanceof RegExp && a.source === b.source && a.flags === b.flags;
  }
  if (ArrayBuffer.isView(a) || ArrayBuffer.isView(b)) {
    return isDeepStrictEqual(a, b);
  }
  if (a instanceof Map || b instanceof Map) {
    if (!(a instanceof Map && b instanceof Map) || a.size !== b.size) return false;
    const nextA = new Set(seenA); nextA.add(a);
    const nextB = new Set(seenB); nextB.add(b);
    const ea = [...a.entries()], eb = [...b.entries()];
    return ea.every(([ka, va], i) => semanticFlatEqual(ka, eb[i][0], nextA, nextB) && semanticFlatEqual(va, eb[i][1], nextA, nextB));
  }
  if (a instanceof Set || b instanceof Set) {
    if (!(a instanceof Set && b instanceof Set) || a.size !== b.size) return false;
    const nextA = new Set(seenA); nextA.add(a);
    const nextB = new Set(seenB); nextB.add(b);
    const va = [...a.values()], vb = [...b.values()];
    return va.every((x, i) => semanticFlatEqual(x, vb[i], nextA, nextB));
  }
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!(Array.isArray(a) && Array.isArray(b)) || a.length !== b.length) return false;
    const nextA = new Set(seenA); nextA.add(a);
    const nextB = new Set(seenB); nextB.add(b);
    for (let i = 0; i < a.length; i++) {
      if (Object.hasOwn(a, i) !== Object.hasOwn(b, i)) return false;
      if (!semanticFlatEqual(a[i], b[i], nextA, nextB)) return false;
    }
    return true;
  }
  const keysA = Object.keys(a).sort();
  const keysB = Object.keys(b).sort();
  if (keysA.length !== keysB.length) return false;
  const nextA = new Set(seenA); nextA.add(a);
  const nextB = new Set(seenB); nextB.add(b);
  for (let i = 0; i < keysA.length; i++) {
    if (keysA[i] !== keysB[i]) return false;
    if (!semanticFlatEqual(a[keysA[i]], b[keysB[i]], nextA, nextB)) return false;
  }
  return true;
}

function expectedArgumentsMatch(operation, callArgs, encodedArgs, candidate, isNative, strictHttpBodyBytes = false) {
  if (isDeepStrictEqual(encodedArgs, candidate.argumentGraph)) return true;
  const canonOp = canonicalizeOperationName(operation);
  if (canonOp === 'http.request' || canonOp === 'browser.fetch') {
    const expectedArgs = candidate.arguments !== undefined
      ? candidate.arguments
      : (isNative ? realizeGraph(candidate.argumentGraph) : decodeOwnedGraph(JSON.stringify(candidate.argumentGraph)));
    const actualCanon = canonicalizeHttpRequestArgs(callArgs);
    const expectedCanon = canonicalizeHttpRequestArgs(expectedArgs);
    if (actualCanon !== null && expectedCanon !== null) {
      return actualCanon.url === expectedCanon.url
        && actualCanon.method === expectedCanon.method
        && httpBodiesSemanticallyEqual(actualCanon.body, expectedCanon.body, strictHttpBodyBytes)
        && httpHeadersSemanticallyEqual(
          actualCanon.headers,
          expectedCanon.headers,
          httpBodyIsPresent(expectedCanon.body),
        );
    }
  }
  // Fallback: semantic flat value match on non-HTTP external calls (no $ref pointer ceremony).
  const expectedArgs = candidate.arguments !== undefined
    ? candidate.arguments
    : (isNative ? realizeGraph(candidate.argumentGraph) : decodeOwnedGraph(JSON.stringify(candidate.argumentGraph)));
  if (Array.isArray(callArgs) && Array.isArray(expectedArgs) && callArgs.length === expectedArgs.length) {
    if (callArgs.every((v, i) => semanticFlatEqual(v, expectedArgs[i]))) return true;
  }
  return false;
}

function isPreparedCallWorldOp(prepared, call, isNative) {
  if (isStatefulWorldOperation(call.operation)) return true;
  if (['natlang.call', 'natlang.callSync'].includes(call.operation)) {
    const callArgs = call.arguments !== undefined
      ? call.arguments
      : (isNative ? realizeGraph(call.argumentGraph) : decodeOwnedGraph(JSON.stringify(call.argumentGraph)));
    const pub = publicOperation(prepared, call.operation, callArgs);
    return isStatefulWorldOperation(pub.operation);
  }
  return false;
}

function filterNonWorldEffects(prepared, rawEffects, isNative) {
  const worldCallIds = new Set();
  for (const eff of rawEffects) {
    if (eff.kind === 'dispatch') {
      const args = isNative ? realizeGraph(eff.arguments) : decodeOwnedGraph(JSON.stringify(eff.arguments));
      const pub = publicOperation(prepared, eff.operation, args);
      if (isStatefulWorldOperation(eff.operation) || isStatefulWorldOperation(pub.operation)) {
        worldCallIds.add(eff.call);
      }
    }
  }
  const idMap = new Map();
  const out = [];
  for (const eff of rawEffects) {
    if (worldCallIds.has(eff.call)) continue;
    if (!idMap.has(eff.call)) idMap.set(eff.call, idMap.size);
    out.push({...eff, call: idMap.get(eff.call)});
  }
  return out;
}

function buildCompactInitialUserMessage(prepared, baseUserMessage, dropPreviousCode) {
  if (!dropPreviousCode || !prepared.files) {
    return baseUserMessage;
  }
  const parts = [
    prepared.executionKind === 'cli'
      ? 'Execute this multi-file JavaScript/TypeScript CLI program (compacted window; use code.load for additional slices).'
      : 'Execute this multi-file JavaScript/TypeScript program (compacted window; use code.load for additional slices).',
    renderRepoManifest(prepared.files, prepared.entryFile, []),
  ];
  if (prepared.executionKind === 'cli') {
    parts.push('Command argv: ' + JSON.stringify(prepared.argv ?? []));
    parts.push('Stdin: ' + JSON.stringify(prepared.stdin ?? ''));
  } else {
    parts.push('Entry: ' + prepared.entry + ' in ' + prepared.entryFile + ' with arguments ' + JSON.stringify(encodeReadable(prepared.args)));
  }
  if (prepared.environment === 'browser') {
    parts.push('Initial URL: ' + prepared.initialUrl);
  }
  return {role: 'user', content: parts.join('\n')};
}

function formatHandoverContinuationMessage(handoverCount, state, loadResults, opts = {}) {
  const {aliases = null, completedExternalCalls = 0, completedWorldCalls = 0} = opts;
  const sections = [
    `[Context Handover #${handoverCount}]`,
    'Continue execution from this exact handover checkpoint. All completed external effects and mutable virtual world state remain intact—do NOT repeat already-completed external calls.',
    `Completed runtime summary (harness-verified): external calls=${completedExternalCalls}, world calls=${completedWorldCalls}.`,
    '',
    '### Handover State',
    state.trim(),
  ];
  if (typeof aliases === 'string' && aliases.trim().length > 0) {
    sections.push('', '### Live Mutations & Aliases', aliases.trim());
  } else if (Array.isArray(aliases) && aliases.length > 0) {
    const lines = aliases.map(a => String(a ?? '').trim()).filter(Boolean);
    if (lines.length > 0) {
      sections.push('', '### Live Mutations & Aliases', ...lines.map(l => `- ${l}`));
    }
  }
  if (Array.isArray(loadResults) && loadResults.length > 0) {
    sections.push('', '### Preloaded Code Slices');
    for (const item of loadResults) {
      if (item.error) {
        sections.push(`- ${item.path || '(unknown)'}: ERROR: ${item.error}`);
        continue;
      }
      const mode = item.mode ?? 'file';
      const rangeTag = item.startLine !== undefined && item.endLine !== undefined
        ? `, L${item.startLine}-L${item.endLine}`
        : (item.symbol ? `, symbol=${item.symbol}` : '');
      const fenceLang = /\.(?:ts|tsx|mts|cts)$/i.test(item.path ?? '') ? 'typescript'
        : (/\.json$/i.test(item.path ?? '') ? 'json' : 'javascript');
      sections.push(`File: ${item.path} (${mode}${rangeTag})`);
      sections.push('```' + (mode === 'outline' || mode === 'imports' ? 'text' : fenceLang) + '\n' + (item.content ?? '') + '\n```');
    }
  }
  return {role: 'user', content: sections.join('\n')};
}

/** Live student state has no teacher trace continuation. A rejected request
 * ends the rollout without disclosing the expected next operation or result.
 * Independent pure reads within the current causal epoch (before the next barrier)
 * may execute in any order, while barriers and cross-epoch ordering remain strict. */
export function createTinkerSession(prepared) {
  if (prepared?.language === 'wasm' || prepared?.task?.language === 'wasm') {
    return createWasmSession(prepared);
  }
  const isNative = prepared.executionMode === 'native';
  const executionKind = prepared.executionKind ?? prepared.task?.executionKind ?? 'function';
  const worldMode = prepared.worldMode ?? prepared.task?.worldMode ?? 'scripted';
  const isStateful = worldMode === 'stateful';
  const handoverEnabled = isHandoverEnabled(prepared);
  const world = isStateful ? createStatefulWorld(prepared.initialWorld ?? prepared.task?.initialWorld ?? {}) : null;
  const expectedFinalWorld = isStateful ? (prepared.expectedFinalWorld ?? prepared.task?.expectedFinalWorld ?? null) : null;
  const rawCalls = prepared.fixture.calls;
  const expectedCalls = isStateful
    ? rawCalls.filter(call => !isPreparedCallWorldOp(prepared, call, isNative))
    : rawCalls;
  const expectedExternalCalls = expectedCalls.length;
  for (const call of expectedCalls) {
    resolveExecutionOperationSpec(call.operation, {nativeMode: isNative});
  }
  const expectedIsRead = expectedCalls.map(call => expectedFixtureCallIsRead(call, isNative));
  const consumed = new Array(expectedExternalCalls).fill(false);
  const recordedDispatches = new Array(expectedExternalCalls);
  const recordedSettlements = new Array(expectedExternalCalls);
  let epochStart = 0;
  let done = false, completed = false, success = false, reason = 'incomplete', failureCategory = 'incomplete',
    generatedTokens = 0, calls = 0, worldCalls = 0, totalToolCalls = 0, turns = 0, codeLoadCalls = 0, codeLoadBytes = 0,
    handoverCount = 0;
  const baseMessages = initialMessages(prepared);
  const maxTurns = prepared.task.maxTurns ?? 256;
  demand(Number.isSafeInteger(maxTurns) && maxTurns > 0 && maxTurns <= 4096, 'Invalid rollout turn limit');
  const count = total => {
    demand(Number.isSafeInteger(total) && total >= generatedTokens, 'Generated token count must be cumulative and monotonic');
    generatedTokens = total;
  };
  const grade = total => {
    if (total !== undefined) count(total);
    return {success: done && success, reward: done && success ? 1 / (1 + generatedTokens / 1000) : 0,
      reason, failureCategory, generatedTokens, externalCalls: calls,
      matchedExternalCalls: calls, expectedExternalCalls, complete: completed,
      ...(isStateful ? {worldCalls, finalWorld: world.snapshot()} : {}),
      ...(prepared.files ? {codeLoadCalls, codeLoadBytes} : {}),
      ...(handoverEnabled || handoverCount > 0 ? {handoverCount} : {})};
  };
  const reject = (why, category = why) => { done = true; success = false; reason = why; failureCategory = category;
    return {messages: [], done, grade: grade()}; };
  function matchExpectedCall(operation, callArgs, encodedArgs) {
    if (epochStart >= expectedExternalCalls) return -1;
    const canonOp = canonicalizeOperationName(operation);
    if (expectedIsRead[epochStart]) {
      // Unconsumed pure reads remain in the current epoch: barrier calls cannot bypass them.
      if (!isCommutativeReadCall(canonOp, callArgs)) return -1;
      let epochEnd = epochStart;
      while (epochEnd < expectedExternalCalls && expectedIsRead[epochEnd]) epochEnd++;
      // Scan in ascending index order so duplicate identical reads observe FIFO causal order.
      for (let idx = epochStart; idx < epochEnd; idx++) {
        if (consumed[idx]) continue;
        const candidate = expectedCalls[idx];
        if (canonicalizeOperationName(candidate.operation) === canonOp && expectedArgumentsMatch(canonOp, callArgs, encodedArgs, candidate, isNative)) {
          return idx;
        }
      }
      return -1;
    }
    const barrier = expectedCalls[epochStart];
    if (canonicalizeOperationName(barrier.operation) === canonOp && expectedArgumentsMatch(canonOp, callArgs, encodedArgs, barrier, isNative)) {
      return epochStart;
    }
    return -1;
  }
  return {
    messages: clone(baseMessages),
    async step(text, total = generatedTokens) {
      count(total);
      if (done) return {messages: [], done, grade: grade()};
      if (++turns > maxTurns) return reject('turn-limit');
      let action;
      try { action = parseStudentAction(text); } catch { return reject('invalid-action', 'malformed-action'); }
      if (action.type === 'complete') {
        try {
          if (calls !== expectedExternalCalls || epochStart !== expectedExternalCalls) {
            return reject('incomplete-or-invalid-completion', 'missing-external-effects');
          }
          const rawEffects = Array.isArray(prepared.effects) ? prepared.effects : [];
          const expectedEffects = isStateful ? filterNonWorldEffects(prepared, rawEffects, isNative) : rawEffects;
          const expectedDispatches = expectedEffects.filter(e => e.kind === 'dispatch').sort((a, b) => a.call - b.call);
          const expectedSettlements = expectedEffects.filter(e => e.kind === 'settlement').sort((a, b) => a.call - b.call);
          const effectsOk = expectedEffects.length === expectedExternalCalls * 2 &&
            isDeepStrictEqual(recordedDispatches, expectedDispatches) &&
            isDeepStrictEqual(recordedSettlements, expectedSettlements);
          const worldStateOk = !isStateful || world.matchesExpectedFinalWorld(expectedFinalWorld);

          if (executionKind === 'cli') {
            completed = true;
            done = true;
            const expCli = prepared.expectedCli ?? prepared.outcome ?? {exitCode: 0, stdout: '', stderr: ''};
            if (action.kind !== 'cli') {
              success = false; reason = 'outcome-mismatch'; failureCategory = 'wrong-completion-kind';
            } else if (action.exitCode !== expCli.exitCode) {
              success = false; reason = 'outcome-mismatch'; failureCategory = 'wrong-exit-code';
            } else if (action.stdout !== expCli.stdout) {
              success = false; reason = 'outcome-mismatch'; failureCategory = 'wrong-stdout';
            } else if (action.stderr !== expCli.stderr) {
              success = false; reason = 'outcome-mismatch'; failureCategory = 'wrong-stderr';
            } else if (!effectsOk) {
              success = false; reason = 'outcome-mismatch'; failureCategory = 'effect-mismatch';
            } else if (!worldStateOk) {
              success = false; reason = 'world-state-mismatch'; failureCategory = 'world-state-mismatch';
            } else {
              success = true; reason = 'verified-complete-execution'; failureCategory = null;
            }
            return {messages: [], done, grade: grade()};
          }

          if (action.kind === 'cli') {
            completed = true;
            done = true;
            success = false;
            reason = 'outcome-mismatch';
            failureCategory = 'wrong-completion-kind';
            return {messages: [], done, grade: grade()};
          }

          const argsProvided = action[ARGUMENTS_PROVIDED] !== false;
          const result = decodeReadable({arguments: argsProvided ? action.arguments : [], value: action.value});
          const expectedRoots = isNative
            ? realizeGraph(prepared.outcome.graph)
            : graphRoots(prepared.outcome.graph);
          const expectedVal = expectedRoots.pop();
          if (argsProvided) {
            demand(Array.isArray(result.arguments) && result.arguments.length === prepared.args.length, 'Input argument arity changed');
          }
          completed = true;
          done = true;
          const kindOk = action.kind === prepared.outcome.kind;
          const valueOk = semanticFlatEqual(result.value, expectedVal);
          const argsOk = !argsProvided || result.arguments.every((a, i) => semanticFlatEqual(a, expectedRoots[i]));
          const outcomeOk = kindOk && valueOk && argsOk;
          success = outcomeOk && effectsOk && worldStateOk;
          reason = success ? 'verified-complete-execution' : (!outcomeOk || !effectsOk ? 'outcome-mismatch' : 'world-state-mismatch');
          failureCategory = null;
          if (!success) {
            if (!kindOk) failureCategory = 'wrong-completion-kind';
            else if (!argsOk) failureCategory = 'mutation-mismatch';
            else if (!valueOk) failureCategory = action.kind === 'throw' ? 'wrong-exception' : 'wrong-return';
            else if (!effectsOk) failureCategory = 'effect-mismatch';
            else failureCategory = 'world-state-mismatch';
          }
          return {messages: [], done, grade: grade()};
        } catch { return reject('incomplete-or-invalid-completion', 'invalid-completion'); }
      }
      try {
        const batch = action.type === 'calls' ? action.calls : [action];
        const observations = [];
        let compacted = false;
        let compactedMessages = null;
        for (const item of batch) {
          if (item.operation === CONTEXT_HANDOVER_OPERATION) {
            demand(handoverEnabled, 'context.handover is not enabled for this task');
            const rawArgs = decodeReadable(item.arguments);
            const payload = Array.isArray(rawArgs) ? (rawArgs.length === 1 ? rawArgs[0] : null) : rawArgs;
            demand(plain(payload) && typeof payload.state === 'string' && payload.state.trim().length > 0 && payload.state.length <= 65536,
              'context.handover requires a non-empty bounded state string');
            const rawAliases = payload.aliases ?? payload.mutations ?? null;
            demand(
              rawAliases === null
              || (typeof rawAliases === 'string' && rawAliases.length <= 8192)
              || (Array.isArray(rawAliases) && rawAliases.length <= 64),
              'context.handover aliases must be a bounded string or array',
            );
            const rawLoad = payload.load ?? [];
            demand(Array.isArray(rawLoad), 'context.handover load must be an array of code.load directives');
            const dropPreviousCode = payload.drop_previous_code ?? payload.dropPreviousCode ?? true;
            demand(typeof dropPreviousCode === 'boolean', 'context.handover drop_previous_code must be a boolean');
            let loadResults = [];
            if (rawLoad.length > 0) {
              if (prepared.files) {
                loadResults = serveCodeLoad(prepared.files, rawLoad);
                codeLoadCalls++;
                codeLoadBytes += codeLoadResultBytes(loadResults);
              } else {
                loadResults = rawLoad.map(r => ({path: String(r?.path ?? ''), error: 'No multi-file codebase attached'}));
              }
            }
            handoverCount++;
            totalToolCalls++;
            const systemMsg = baseMessages.find(m => m.role === 'system');
            const toolDeclareMsg = baseMessages.find(m => m.role === 'tool_declare');
            const baseUserMsg = baseMessages.find(m => m.role === 'user');
            const compactTaskMsg = buildCompactInitialUserMessage(prepared, baseUserMsg, dropPreviousCode);
            const continuationMsg = formatHandoverContinuationMessage(handoverCount, payload.state, loadResults, {
              aliases: rawAliases,
              completedExternalCalls: calls,
              completedWorldCalls: worldCalls,
            });
            const mergedUserMsg = {
              role: 'user',
              content: `${compactTaskMsg.content}\n\n${continuationMsg.content}`,
            };
            compacted = true;
            compactedMessages = [
              clone(systemMsg),
              ...(toolDeclareMsg ? [clone(toolDeclareMsg)] : []),
              mergedUserMsg,
            ];
            const toolCallId = item.toolCallId ?? ('handover_' + handoverCount);
            observations.push(observation(CONTEXT_HANDOVER_OPERATION, 'fulfilled', {
              compacted: true,
              handoverCount,
              drop_previous_code: dropPreviousCode,
              loaded: loadResults,
            }, toolCallId));
            continue;
          }
          if (prepared.files && item.operation === 'code.load') {
            const args = decodeReadable(item.arguments);
            const loadResults = serveCodeLoad(prepared.files, args);
            codeLoadCalls++;
            totalToolCalls++;
            codeLoadBytes += codeLoadResultBytes(loadResults);
            const toolCallId = item.toolCallId ?? ('code_load_' + codeLoadCalls);
            observations.push(observation('code.load', 'fulfilled', loadResults, toolCallId));
            continue;
          }
          if (prepared.files && (item.operation === 'code.search' || item.operation === 'code.list')) {
            const args = decodeReadable(item.arguments);
            const navResult = item.operation === 'code.search'
              ? serveCodeSearch(prepared.files, args)
              : serveCodeList(prepared.files, args);
            codeLoadCalls++;
            totalToolCalls++;
            codeLoadBytes += Buffer.byteLength(JSON.stringify(navResult), 'utf8');
            const toolCallId = item.toolCallId ?? (`${item.operation.replace('.', '_')}_${codeLoadCalls}`);
            observations.push(observation(item.operation, 'fulfilled', navResult, toolCallId));
            continue;
          }
          const args = decodeReadable(item.arguments);
          demand(Array.isArray(args), 'Call arguments must be an array');
          if (isStateful && isStatefulWorldOperation(item.operation)) {
            const res = world.execute(item.operation, args);
            worldCalls++;
            totalToolCalls++;
            const toolCallId = item.toolCallId ?? ('world_' + worldCalls);
            observations.push(observation(item.operation, res.status, res.value, toolCallId));
            continue;
          }
          const request = privateOperation(prepared, item.operation, args);
          // No counterfactual fixture result may be exposed to a different request.
          const encodedArgs = isNative ? describeGraph(request.arguments) : encodeNativeGraph(request.arguments);
          const matchedIdx = matchExpectedCall(request.operation, request.arguments, encodedArgs);
          demand(matchedIdx >= 0, 'External request mismatch');
          const expected = expectedCalls[matchedIdx];
          const status = expected.status ?? 'fulfilled';
          demand(status === 'fulfilled' || status === 'rejected', 'Invalid fixture outcome');
          const value = isNative
            ? realizeGraph(expected.resultGraph)[0]
            : decodeOwnedGraph(JSON.stringify(expected.resultGraph))[0];
          const encodedResult = isNative ? describeGraph([value]) : encodeNativeGraph([value]);
          consumed[matchedIdx] = true;
          while (epochStart < expectedExternalCalls && consumed[epochStart]) epochStart++;
          recordedDispatches[matchedIdx] = {kind: 'dispatch', call: matchedIdx, operation: expected.operation, arguments: expected.argumentGraph};
          recordedSettlements[matchedIdx] = {kind: 'settlement', call: matchedIdx, status, result: encodedResult};
          calls++;
          totalToolCalls++;
          const toolCallId = item.toolCallId ?? ('call_' + calls);
          observations.push(observation(item.operation, status, value, toolCallId));
        }
        return compacted
          ? {messages: observations, done: false, compacted: true, handoverCount, compactedMessages}
          : {messages: observations, done: false};
      } catch { return reject('external-request-mismatch', 'incorrect-external-request'); }
    },
    grade,
    close() { done = true; }
  };
}

/** Convenience helper to construct a live CLI grading session from either a raw
 * CLI task object or an already-prepared CLI task. */
export function createCliSession(taskOrPrepared) {
  if (taskOrPrepared?.outcome?.kind === 'cli' && taskOrPrepared.task && taskOrPrepared.fixture) {
    return createTinkerSession(taskOrPrepared);
  }
  const prepared = normalizeTask({...taskOrPrepared, executionKind: 'cli'});
  const outcome = {
    kind: 'cli',
    exitCode: prepared.expectedCli.exitCode,
    stdout: prepared.expectedCli.stdout,
    stderr: prepared.expectedCli.stderr,
  };
  const effects = syntheticFixtureEffects(prepared.fixture.calls);
  return createTinkerSession({...prepared, bundle: null, outcome, effects, traceTurns: null});
}
