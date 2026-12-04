// Runs only inside the launcher namespace. stdin is supplied by the harness.
import fs from 'node:fs';
import path from 'node:path';
import util from 'node:util';
import Module, {createRequire} from 'node:module';
import {instantiate} from './core.mjs';

const request = JSON.parse(fs.readFileSync(0, 'utf8'));
const {entry, modules, fixture, engine, specialize} = request;
const world = '/tmp/world';
const packages = '/tmp/node_modules';

function relativePath(value) {
  if (typeof value !== 'string' || value.split('/').some(part => !part || part === '..' || part === '.')) {
    throw new Error('Expected safe relative fixture path');
  }
  return value;
}

function installSources(sources) {
  for (const [file, contents] of Object.entries(sources)) {
    const target = path.join(packages, relativePath(file));
    fs.mkdirSync(path.dirname(target), {recursive: true});
    fs.writeFileSync(target, contents, {flag: 'wx'});
  }
}

function snapshot(root, prefix = '') {
  return fs.readdirSync(root).sort().flatMap(name => {
    const full = path.join(root, name);
    const rel = prefix + name;
    const stat = fs.lstatSync(full);
    const mode = stat.mode & 0o777;
    if (stat.isDirectory()) return [{path: rel, type: 'dir', mode}, ...snapshot(full, rel + '/')];
    if (stat.isSymbolicLink()) return [{path: rel, type: 'symlink', target: fs.readlinkSync(full)}];
    if (!stat.isFile()) return [{path: rel, type: 'other', mode}];
    const bytes = fs.readFileSync(full);
    const text = bytes.toString('utf8');
    return [{path: rel, type: 'file', mode, ...(Buffer.from(text).equals(bytes) ? {text} : {base64: bytes.toString('base64')})}];
  });
}

const dateEpoch = Function.prototype.call.bind(Date.prototype.getTime);

function flatValue(value, typedDates = false) {
  if (value === undefined) return {$undefined: true};
  if (typeof value === 'number' && (!Number.isFinite(value) || Object.is(value, -0))) {
    return {$number: Object.is(value, -0) ? '-0' : String(value)};
  }
  if (typedDates && value instanceof Date) {
    const time = dateEpoch(value);
    return {$dateUtc: Number.isFinite(time) ? time : null};
  }
  if (Array.isArray(value)) return value.map(item => flatValue(item, typedDates));
  if (value instanceof Error) return {name: value.name, message: value.message, ...flatValue({...value}, typedDates)};
  if (value && typeof value === 'object') {
    if (typedDates && Object.hasOwn(value, '$dateUtc')) throw new TypeError('Reserved Date observation key');
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, flatValue(v, typedDates)]));
  }
  return value;
}

function fromInput(value) {
  if (value?.$undefined === true && Object.keys(value).length === 1) return undefined;
  if (typeof value?.$number === 'string' && Object.keys(value).length === 1) return Number(value.$number);
  if (Object.hasOwn(value ?? {}, '$dateUtc') && Object.keys(value).length === 1) {
    if (value.$dateUtc === null) return new Date(NaN);
    if (!Number.isSafeInteger(value.$dateUtc) || Math.abs(value.$dateUtc) > 8640000000000000) {
      throw new Error('Unsupported Date fixture');
    }
    return new Date(value.$dateUtc);
  }
  if (typeof value?.$fs === 'string' && Object.keys(value).length === 1) {
    if (!['mkdir', 'mkdirSync', 'stat', 'statSync'].includes(value.$fs)) throw new Error('Unknown fixture filesystem function');
    return fs[value.$fs];
  }
  if (typeof value?.$utf8Buffer === 'string' && Object.keys(value).length === 1) return Buffer.from(value.$utf8Buffer);
  if (Array.isArray(value)) return value.map(fromInput);
  if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, fromInput(v)]));
  return value;
}

const slots = new Map();

async function observe(pkg, step) {
  if (step.observe === 'environment') {
    return {return: Object.fromEntries(step.args.map(key => [key, flatValue(Object.hasOwn(process.env, key) ? process.env[key] : undefined)]))};
  }
  if (step.observe === 'environmentDelta') {
    const keys = new Set([...Object.keys(initialEnv), ...Object.keys(process.env)]);
    const changes = [...keys].sort().filter(key => initialEnv[key] !== process.env[key]);
    return {return: Object.fromEntries(changes.map(key => [key, {before: flatValue(initialEnv[key]), after: flatValue(process.env[key])}]))};
  }
  if (step.observe === 'debugLog') return {return: logs.slice()};
  try {
    const saved = step.receiver !== undefined ? slots.get(step.receiver) : pkg;
    if (step.receiver !== undefined && (!slots.has(step.receiver) ||
        (step.method !== null && !Object.hasOwn(saved, step.method)))) {
      throw new Error('Unknown continuation receiver or method');
    }
    if (step.saveAs !== undefined && (typeof step.saveAs !== 'string' || !/^[a-z][a-z0-9_]{0,31}$/.test(step.saveAs) ||
        slots.has(step.saveAs) || slots.size >= 16)) {
      throw new Error('Invalid continuation slot');
    }
    const fn = step.method === null ? saved : saved[step.method];
    const receiver = step.method === null ? undefined : saved;
    const args = step.args.map(fromInput);
    const value = step.callback ? await new Promise((resolve, reject) => {
      args.push((error, result) => error ? reject(error) : resolve(result));
      Reflect.apply(fn, receiver, args);
    }) : await Reflect.apply(fn, receiver, args);
    if (step.saveAs !== undefined) {
      if (!value || !['object', 'function'].includes(typeof value)) throw new Error('Expected continuation object or function');
      slots.set(step.saveAs, value);
      return {return: {$slot: step.saveAs}};
    }
    if (step.returnType === 'date') {
      if (!(value instanceof Date)) throw new TypeError('Expected Date result');
      return {return: flatValue(value, true)};
    }
    return {return: flatValue(value, step.returnType === 'json-with-dates')};
  } catch (error) {
    return {error: {name: error.name, message: error.message, ...(error.code && {code: error.code})}};
  }
}

process.umask(0o022);
fs.mkdirSync(world, {recursive: true});
process.chdir(world);
for (const [key, value] of Object.entries(fixture.env ?? {})) process.env[key] = value;
for (const dir of fixture.dirs ?? []) fs.mkdirSync(relativePath(dir), {recursive: true});
for (const {path: name, text} of fixture.files ?? []) fs.writeFileSync(relativePath(name), text, {flag: 'wx'});
if (fixture.argv) process.argv = [process.argv[0], '/tmp/entry.cjs', ...fixture.argv];
const initialEnv = Object.assign(Object.create(null), process.env);
const logs = [];
console.log = (...args) => { logs.push(util.format(...args)); };
const pseudoProcess = {env: process.env, platform: process.platform, version: process.version, argv: process.argv, cwd: process.cwd};

function portableProbeArgument(value) {
  if (value === null || ['undefined', 'string', 'number', 'boolean'].includes(typeof value)) {
    return flatValue(value);
  }
  if (Array.isArray(value) && Object.keys(value).length === value.length) {
    return value.map(portableProbeArgument);
  }
  if (value && Object.getPrototypeOf(value) === Object.prototype) {
    return Object.fromEntries(Object.entries(Object.getOwnPropertyDescriptors(value)).map(([key, field]) => {
      if (!field.enumerable || !Object.hasOwn(field, 'value') || key.startsWith('$')) {
        throw new Error('Unsupported dependency argument');
      }
      return [key, portableProbeArgument(field.value)];
    }));
  }
  throw new Error('Unsupported dependency argument');
}

const dependencyCalls = [];
if (request.dependencyProbe !== undefined) {
  if (engine !== 'native' || !/^[a-z0-9._-]+$/.test(request.dependencyProbe)) {
    throw new Error('Expected an exact native CommonJS dependency name');
  }
  const load = Module._load;
  const proxies = new WeakMap();
  Module._load = function(specifier, parent, isMain) {
    const exported = Reflect.apply(load, this, [specifier, parent, isMain]);
    if (specifier !== request.dependencyProbe || typeof exported !== 'function') return exported;
    if (!proxies.has(exported)) {
      proxies.set(exported, new Proxy(exported, {
        apply(target, receiver, args) {
          const index = dependencyCalls.length;
          // Freeze arguments before execution and keep only portable observations.
          let entry;
          if (index < 64) {
            try {
              const encoded = JSON.stringify(args.map(portableProbeArgument));
              if (encoded.length <= 4096) entry = {args: JSON.parse(encoded), consumerModule: path.relative(packages, parent.filename)};
            } catch {}
          }
          const value = Reflect.apply(target, receiver, args);
          if (entry && ['boolean', 'string', 'number'].includes(typeof value)) {
            dependencyCalls.push({...entry, value: flatValue(value)});
          }
          return value;
        },
      }));
    }
    return proxies.get(exported);
  };
}
const calledModules = request.trace && engine === 'pseudo' ? new Set() : undefined;
let loaded;
if (engine === 'native') {
  installSources(modules);
  loaded = {exports: createRequire('/tmp/entry.cjs')(entry)};
} else if (engine === 'pseudo') {
  loaded = instantiate(modules, entry, {imports: {fs, path, util}, globals: {process: pseudoProcess, console: {log: console.log}}, specialize, calledModules});
} else {
  throw new Error('Unknown engine');
}
const initialization = request.initialization ? {
  modules: (engine === 'pseudo' ? loaded.stats.modules : Object.keys(Module._cache)
    .filter(file => file.startsWith(packages + '/')).map(file => path.relative(packages, file))).slice().sort(),
  exports: Object.keys(loaded.exports).sort(),
} : undefined;
const calls = [];
const controlTrace = [];
for (const step of fixture.calls) {
  calledModules?.clear();
  calls.push(await observe(loaded.exports, step));
  if (request.trace && engine === 'pseudo') {
    // Capture only VM control-flow counters. Arguments, return values and file bytes stay outside the hint.
    const {calls, branches, caught, modules} = loaded.stats;
    controlTrace.push({calls, taken:branches.taken, skipped:branches.skipped, caught, modules:[...modules], calledModules:[...calledModules]});
  }
}
const worldState = snapshot(world);
process.stdout.write(JSON.stringify({observable: {calls, world: worldState}, profile: loaded.stats, initialization, ...(request.trace ? {controlTrace} : {}),
  ...(request.dependencyProbe !== undefined ? {dependencyCalls} : {})}) + '\n');
