import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {parse} from '../../../node_modules/acorn/dist/acorn.mjs';
import {compile} from '../../lm_pseudo/core.mjs';

const request = JSON.parse(fs.readFileSync(0, 'utf8'));
const builtins = new Set(['fs', 'path', 'util']);
const maxSource = 96 * 1024;
const maxFile = 48 * 1024;
const maxFixture = 4 * 1024;
const maxModules = 24;
const posix = path.posix;
const scope = /^[a-z0-9._-]+$/;
const {satisfies} = createRequire('/usr/share/nodejs/semver/package.json')('/usr/share/nodejs/semver');
const sha = value => createHash('sha256').update(value).digest('hex');

function walk(node, visit) {
  if (!node || typeof node !== 'object') return;
  if (typeof node.type === 'string') visit(node);
  for (const value of Object.values(node)) {
    if (Array.isArray(value)) value.forEach(child => walk(child, visit));
    else if (value && typeof value === 'object') walk(value, visit);
  }
}

function ast(text, sourceType = 'script') {
  return parse(text, {ecmaVersion: 2022, sourceType, allowHashBang: true});
}

function fileWithin(root, member) {
  const resolved = fs.realpathSync(posix.join(root, member));
  if (!resolved.startsWith(root + '/')) throw Error('source escapes npm package');
  const stat = fs.statSync(resolved);
  if (!stat.isFile() || stat.size > maxFile) throw Error('unsupported source file or size');
  return fs.readFileSync(resolved, 'utf8');
}

function resolveFile(root, raw) {
  for (const member of [raw, raw + '.js', raw + '/index.js']) {
    if (!/\.(?:js|cjs)$/.test(member) || member.startsWith('../') || member.startsWith('/')) continue;
    if (fs.existsSync(posix.join(root, member)) && fs.statSync(posix.join(root, member)).isFile()) return member;
  }
  throw Error('unsupported or missing CommonJS module');
}

function requireName(node) {
  return node?.type === 'CallExpression' && node.callee.type === 'Identifier' && node.callee.name === 'require' &&
    node.arguments.length === 1 && typeof node.arguments[0].value === 'string' ? node.arguments[0].value : null;
}

function screen(name, catalog) {
  const sources = {};
  const modules = {};
  const members = {};
  const records = {};
  let total = 0;
  function packageInfo(pkg) {
    if (records[pkg]) return records[pkg];
    if (!scope.test(pkg) || !catalog[pkg]) throw Error('dependency unavailable in the pinned catalog');
    const root = fs.realpathSync(catalog[pkg]);
    const meta = JSON.parse(fileWithin(root, 'package.json'));
    if (meta.name !== pkg || meta.type === 'module' || typeof meta.version !== 'string') throw Error('not CommonJS');
    const main = resolveFile(root, posix.normalize(meta.main ?? 'index.js'));
    return records[pkg] = {root, main, version: meta.version, ranges: {...meta.dependencies, ...meta.optionalDependencies}};
  }
  function load(pkg, raw, target) {
    const {root} = packageInfo(pkg);
    const id = pkg + '/' + target;
    if (Object.hasOwn(sources, id)) {
      if (members[id].file !== raw) throw Error('inconsistent installed module alias');
      return;
    }
    const source = fileWithin(root, raw);
    total += Buffer.byteLength(source);
    if (total > maxSource || Object.keys(sources).length >= maxModules) throw Error('closure exceeds size limits');
    modules[id] = compile(source);
    sources[id] = source;
    members[id] = {package: pkg, file: raw};
    walk(ast(source), node => {
      if (node.type !== 'CallExpression' || node.callee.type !== 'Identifier' || node.callee.name !== 'require') return;
      const reference = requireName(node);
      if (reference === null) throw Error('dynamic require outside supported closure');
      if (builtins.has(reference)) return;
      if (reference.startsWith('.')) {
        const dependency = resolveFile(root, posix.normalize(posix.join(posix.dirname(raw), reference)));
        load(pkg, dependency, dependency);
      } else {
        const {main, version} = packageInfo(reference);
        const range = packageInfo(pkg).ranges[reference];
        if (!range || !satisfies(version, range)) throw Error('dependency version outside declared CommonJS package range');
        if (posix.dirname(main) !== '.') throw Error('nested bare dependency main unsupported');
        load(reference, main, 'index.js');
      }
    });
  }
  const main = packageInfo(name).main;
  load(name, main, main);

  const semantic = Object.values(modules).map(value => sha(JSON.stringify(value))).sort();
  return {name, entry: name + '/' + main, sources, modules, members,
    versions: Object.fromEntries(Object.entries(records).map(([pkg, item]) => [pkg, item.version])),
    sourceBytes: total, irDigest: sha(JSON.stringify(semantic))};
}

function literal(node, resolve = literal) {
  if (node?.type === 'Literal' && !node.regex && !node.bigint) return node.value;
  if (node?.type === 'Identifier' && node.name === 'undefined') return {$undefined: true};
  if (node?.type === 'UnaryExpression' && ['-', '+'].includes(node.operator) &&
      typeof node.argument.value === 'number') return node.operator === '-' ? -node.argument.value : node.argument.value;
  if (node?.type === 'ArrayExpression' && node.elements.every(Boolean)) return node.elements.map(child => resolve(child));
  if (node?.type === 'ObjectExpression' && node.properties.every(property => property.type === 'Property' &&
      !property.computed && !property.shorthand && !property.method && property.kind === 'init')) {
    return Object.fromEntries(node.properties.map(property => [property.key.name ?? property.key.value, resolve(property.value)]));
  }
  throw Error('unsupported portable literal');
}

function member(node) {
  return node?.type === 'MemberExpression' && !node.optional &&
    (!node.computed ? node.property.name : typeof node.property.value === 'string' ? node.property.value : null);
}

function caseRows(name, main, file, text, files) {
  let parsed;
  try { parsed = ast(text); }
  catch { parsed = ast(text, 'module'); }
  // Only test-local bindings whose initializer explicitly imports this package.
  const bindings = new Map();
  function importsRoot(reference) {
    if (reference === name) return true;
    if (!reference?.startsWith('.')) return false;
    const relative = posix.normalize(posix.join(posix.dirname(file), reference)).replace(/\/$/, '');
    return ['.', main, main.replace(/\.js$/, ''), 'index', 'index.js'].includes(relative);
  }
  const environment = {};
  const constants = new Map();
  const writes = new Map();
  const companions = new Set();
  function localLiteral(node, active = new Map()) {
    const reference = requireName(node);
    if (reference?.startsWith('.') && reference.endsWith('.json')) {
      const fixturePath = posix.normalize(posix.join(posix.dirname(file), reference));
      if (!fixturePath.startsWith('../') && Object.hasOwn(files, fixturePath)) {
        const value = JSON.parse(files[fixturePath]);
        companions.add(fixturePath);
        return value;
      }
    }
    if (node?.type === 'Identifier' && active.has(node.name)) return active.get(node.name);
    if (node?.type === 'MemberExpression') {
      const key = !node.computed ? node.property.name : localLiteral(node.property, active);
      const object = localLiteral(node.object, active);
      if (object !== null && ['object', 'string'].includes(typeof object) &&
          ['string', 'number'].includes(typeof key) && Object.hasOwn(Object(object), key)) {
        return object[key];
      }
      throw Error('unresolved static fixture member');
    }
    if (node?.type === 'Identifier' && constants.has(node.name)) {
      const stored = constants.get(node.name);
      if (stored.offset < node.start && !(writes.get(node.name) || []).some(offset => offset < node.start)) return stored.value;
    }
    return literal(node, child => localLiteral(child, active));
  }
  walk(parsed, node => {
    if (node.type === 'ImportDeclaration' && importsRoot(node.source.value)) {
      for (const specifier of node.specifiers) {
        if (specifier.type === 'ImportDefaultSpecifier' || specifier.type === 'ImportSpecifier') {
          const method = specifier.imported?.name === 'default' ? null : specifier.imported?.name ?? null;
          bindings.set(specifier.local.name, {method, offset: node.start});
        }
      }
    } else if (node.type === 'VariableDeclarator' && node.id.type === 'Identifier') {
      try {
        if (!constants.has(node.id.name)) constants.set(node.id.name, {value: localLiteral(node.init), offset: node.start});
        else writes.set(node.id.name, [...(writes.get(node.id.name) || []), node.start]);
      } catch { }
      const direct = requireName(node.init);
      const field = member(node.init);
      if (importsRoot(direct)) bindings.set(node.id.name, {method: null, offset: node.start});
      else if (field && importsRoot(requireName(node.init.object))) bindings.set(node.id.name, {method: field, offset: node.start});
    } else if (node.type === 'AssignmentExpression' && node.left.type === 'Identifier') {
      writes.set(node.left.name, [...(writes.get(node.left.name) || []), node.start]);
    }
  });
  const interference = parsed.body.find(statement => {
    const left = statement.expression?.left;
    return member(left) === 'process' && left.object.name === 'global';
  })?.start ?? Infinity;
  for (const statement of parsed.body) {
    const item = statement.expression;
    const field = member(item?.left);
    if (item?.type !== 'AssignmentExpression' || item.operator !== '=' ||
        typeof field !== 'string' || !/^[A-Z][A-Z0-9_]{0,80}$/.test(field) ||
        ['PATH','HOME','NODE_OPTIONS','NODE_PATH','LD_PRELOAD','LD_LIBRARY_PATH'].includes(field) ||
        member(item.left.object) !== 'env' || item.left.object.object.name !== 'process' ||
        typeof item.right.value !== 'string') continue;
    (environment[field] ??= []).push({offset: item.start, value: item.right.value});
  }
  const tables = [];
  function bindTable(pattern, value, names) {
    if (pattern.type === 'Identifier') names.set(pattern.name, value);
    else if (pattern.type === 'ArrayPattern' && Array.isArray(value)) {
      pattern.elements.forEach((element, index) => {
        if (element && index >= value.length) throw Error('missing fixture table entry');
        if (element) bindTable(element, value[index], names);
      });
    } else if (pattern.type === 'ObjectPattern' && value && typeof value === 'object') {
      for (const property of pattern.properties) {
        const key = property.key?.name ?? property.key?.value;
        if (property.computed || typeof key !== 'string' || !Object.hasOwn(value, key)) {
          throw Error('unsupported table pattern');
        }
        bindTable(property.value, value[key], names);
      }
    } else throw Error('unsupported static table binding');
  }
  walk(parsed, node => {
    try {
      if (node.type === 'CallExpression' && member(node.callee) === 'forEach' &&
          ['FunctionExpression', 'ArrowFunctionExpression'].includes(node.arguments[0]?.type)) {
        const items = localLiteral(node.callee.object);
        const callback = node.arguments[0];
        if (!Array.isArray(items) || items.length > 128 || !callback.params.length) return;
        tables.push({body: callback.body, setups: items.map((value, index) => {
          const names = new Map();
          bindTable(callback.params[0], value, names);
          if (callback.params[1]) bindTable(callback.params[1], index, names);
          return names;
        })});
      } else if (node.type === 'ForOfStatement' && node.left.type === 'VariableDeclaration' &&
          node.left.declarations.length === 1) {
        const items = localLiteral(node.right);
        if (!Array.isArray(items) || items.length > 128) return;
        tables.push({body: node.body, setups: items.map(value => {
          const names = new Map();
          bindTable(node.left.declarations[0].id, value, names);
          return names;
        })});
      }
    } catch { }
  });
  const result = [];
  function input(node, active) {
    if (node?.type === 'AwaitExpression') node = node.argument;
    if (node?.type !== 'CallExpression' || node.optional) throw Error('not a direct fixture call');
    const callee = node.callee;
    let method = null;
    const available = name => bindings.has(name) && bindings.get(name).offset < node.start &&
      !(writes.get(name) || []).some(offset => offset < node.start);
    if (callee.type === 'Identifier' && available(callee.name)) {
      method = bindings.get(callee.name).method;
    } else if (typeof member(callee) === 'string' && (
      importsRoot(requireName(callee.object)) || (callee.object.type === 'Identifier' &&
        available(callee.object.name) && bindings.get(callee.object.name).method === null))) {
      method = member(callee);
    } else if (!importsRoot(requireName(callee))) throw Error('not a package root invocation');
    return {method, args: node.arguments.map(arg => localLiteral(arg, active))};
  }
  walk(parsed, node => {
    if (node.type !== 'CallExpression' || node.start >= interference) return;
    const assertion = member(node.callee);
    const receiver = node.callee.object?.name;
    if (!['assert', 't', 'test', 'tt', 'st'].includes(receiver) &&
        !(node.callee.type === 'Identifier' && node.callee.name === 'assert')) return;
    const equal = ['strictEqual','deepStrictEqual','deepEqual','deepEquals','equal','equals','is','same'].includes(assertion);
    const truth = node.callee.name === 'assert' || ['ok','truthy','notOk','falsy'].includes(assertion);
    if (!equal && !truth) return;
    const enclosing = tables.filter(table => node.start >= table.body.start && node.end <= table.body.end);
    if (enclosing.length > 1) return;
    const table = enclosing[0];
    for (const active of table?.setups ?? [new Map()]) {
      try {
        const first = node.arguments[0];
        const negated = truth && first?.type === 'UnaryExpression' && first.operator === '!';
        const firstCall = negated ? first.argument : first;
        let fixture, expected;
        if (equal) {
          try {
            fixture = input(first, active);
            expected = {equal: localLiteral(node.arguments[1], active)};
          } catch {
            fixture = input(node.arguments[1], active);
            expected = {equal: localLiteral(first, active)};
          }
        } else {
          fixture = input(firstCall, active);
          expected = {truth: negated === ['notOk','falsy'].includes(assertion)};
        }
        const env = Object.fromEntries(Object.entries(environment).flatMap(([key, entries]) => {
          const setting = entries.findLast(entry => entry.offset < node.start);
          return setting ? [[key, setting.value]] : [];
        }));
        if (Buffer.byteLength(JSON.stringify([fixture, expected, env])) > maxFixture) return;
        result.push({fixture, expected, env, file, offset: node.start, suite_probe: Boolean(table)});
      } catch { }
    }
  });
  return result.map(row => ({...row, companions: [...companions].sort()}));
}

function consumerRows(text, targets, inferred, file, main) {
  let parsed;
  try { parsed = ast(text, 'module'); }
  catch { parsed = ast(text); }
  const uses = new Map();
  const shadows = new Map();
  const literals = new Map();
  const observations = [];
  const allowed = new Set(targets);
  const mark = (pattern, offset) => {
    if (!pattern) return;
    if (pattern.type === 'Identifier') shadows.set(pattern.name, [...shadows.get(pattern.name) ?? [], offset]);
    else if (pattern.type === 'RestElement') mark(pattern.argument, offset);
    else if (pattern.type === 'AssignmentPattern') mark(pattern.left, offset);
    else if (pattern.type === 'ObjectPattern') pattern.properties.forEach(p => mark(p.value ?? p.argument, offset));
    else if (pattern.type === 'ArrayPattern') pattern.elements.forEach(p => mark(p, offset));
  };
  function packageName(raw) {
    if (allowed.has(raw)) return raw;
    if (main) {
      if (!raw?.startsWith('.')) return null;
      const local = posix.normalize(posix.join(posix.dirname(file), raw)).replace(/\/$/, '');
      return ['.', main, main.replace(/\.(?:js|cjs)$/, '')].includes(local) ? inferred : null;
    }
    if (inferred && allowed.has(inferred) && ['.', './', '..', '../', './index.js', '../index.js'].includes(raw)) return inferred;
    return null;
  }
  for (const statement of parsed.body) {
    if (statement.type === 'ImportDeclaration') {
      const pkg = packageName(statement.source.value);
      if (!pkg) continue;
      for (const entry of statement.specifiers) {
        uses.set(entry.local.name, {pkg, method: entry.imported?.name ?? null, offset: entry.local.start});
      }
    }
    const declarations = statement.type === 'VariableDeclaration' ? statement.declarations : [];
    for (const d of declarations) {
      const pkg = packageName(requireName(d.init) ?? requireName(d.init?.object));
      if (pkg && d.id.type === 'Identifier') {
        uses.set(d.id.name, {pkg, method: member(d.init) || null, offset: d.id.start});
      } else if (pkg && d.id.type === 'ObjectPattern' && !member(d.init)) {
        for (const p of d.id.properties) {
          if (!p.computed && p.value?.type === 'Identifier' && p.key?.type === 'Identifier') {
            uses.set(p.value.name, {pkg, method: p.key.name, offset: p.value.start});
          }
        }
      } else if (d.id.type === 'Identifier' && statement.kind === 'const') {
        try { literals.set(d.id.name, {value: literal(d.init), offset: d.id.start}); } catch {}
      }
    }
  }
  walk(parsed, node => {
    if (node.type === 'VariableDeclarator') mark(node.id, node.id.start);
    else if (node.type === 'ImportDeclaration') node.specifiers.forEach(p => mark(p.local, p.local.start));
    else if (node.type === 'AssignmentExpression') mark(node.left, node.start);
    else if (node.type === 'UpdateExpression') mark(node.argument, node.start);
    else if (/Function|MethodDefinition/.test(node.type)) {
      if (node.id) mark(node.id, node.id.start);
      node.params?.forEach(p => mark(p, p.start));
    } else if (node.type === 'CatchClause' && node.param) mark(node.param, node.param.start);
    else if ((node.type === 'ClassDeclaration' || node.type === 'ClassExpression') && node.id) mark(node.id, node.id.start);
  });

  function resolve(node, at) {
    if (node?.type === 'Identifier' && literals.has(node.name)) {
      const found = literals.get(node.name);
      if (found.offset < at && shadows.get(node.name)?.length === 1 &&
          (found.value === null || typeof found.value !== 'object')) return found.value;
    }
    return literal(node, child => resolve(child, at));
  }
  function call(node) {
    if (node?.type === 'AwaitExpression') node = node.argument;
    if (node?.type !== 'CallExpression' || node.optional || node.arguments.some(p => p.type === 'SpreadElement')) return null;
    const c = node.callee;
    const calleeIsMember = c.type === 'MemberExpression';
    const target = calleeIsMember ? c.object : c;
    let found;
    if (target.type === 'Identifier') {
      found = uses.get(target.name);
      if (!found || found.offset >= node.start || shadows.get(target.name)?.length !== 1) return null;
    } else {
      const pkg = packageName(requireName(target));
      if (!pkg) return null;
      found = {pkg, method: null};
    }
    if (calleeIsMember && (found.method !== null || !member(c))) return null;
    const method = calleeIsMember ? member(c) : found.method;
    const args = node.arguments.map(a => resolve(a, node.start));
    return {pkg: found.pkg, step: {method, args}, offset: node.start};
  }
  walk(parsed, node => {
    // A module loader expression is never an observed package call.
    if (node.type !== "CallExpression" || requireName(node)) return;
    try {
      const found = call(node);
      if (found) observations.push({package: found.pkg, offset: found.offset, calls: [found.step]});
    } catch {}
  });
  // Preserve contiguous factory/receiver continuations within their original lexical block.
  function receiverCalls(node, receiver) {
    const found = [];
    function descend(item) {
      if (!item || typeof item !== 'object' ||
          ['BlockStatement', 'ConditionalExpression', 'LogicalExpression'].includes(item.type) ||
          /Function/.test(item.type)) return;
      if (item.type === 'CallExpression' && !item.optional) {
        const owner = item.callee.type === 'MemberExpression' ? item.callee.object : item.callee;
        if (owner.type === 'Identifier' && owner.name === receiver) {
          const method = item.callee.type === 'MemberExpression' ? member(item.callee) : null;
          if (item.callee.type === 'MemberExpression' && !method) throw Error('dynamic receiver');
          found.push({receiver: 'instance', method, args: item.arguments.map(a => resolve(a, item.start))});
          return;
        }
      }
      for (const value of Object.values(item)) {
        if (Array.isArray(value)) value.forEach(descend);
        else descend(value);
      }
    }
    descend(node);
    return found;
  }
  walk(parsed, block => {
    if (!['BlockStatement', 'Program'].includes(block.type)) return;
    for (const [index, statement] of block.body.entries()) {
      if (statement.type !== 'VariableDeclaration' || statement.declarations.length !== 1) continue;
      const {id, init} = statement.declarations[0];
      if (id.type !== 'Identifier' || shadows.get(id.name)?.length !== 1) continue;
      let found;
      try { found = call(init); } catch { continue; }
      if (!found) continue;
      const calls = [{...found.step, saveAs: 'instance'}];
      for (const following of block.body.slice(index + 1)) {
        if (!['ExpressionStatement', 'VariableDeclaration'].includes(following.type)) break;
        try {
          const extra = receiverCalls(following, id.name);
          if (extra.length !== 1 || calls.length >= 12) break;
          calls.push(extra[0]);
        } catch { break; }
      }
      if (calls.length >= 3) observations.unshift({package: found.pkg, offset: found.offset, calls});
    }
  });
  return observations.filter(o => Buffer.byteLength(JSON.stringify(o.calls)) <= maxFixture);
}

if (request.mode === 'screen') {
  const records = request.names.map(name => {
    try { return {name, value: screen(name, request.catalog)}; }
    catch (error) { return {name, error: error.message}; }
  });
  process.stdout.write(JSON.stringify(records));
} else if (request.mode === 'consumer') {
  const observations = [];
  for (const item of request.documents) {
    const {file, consumer, source} = item;
    if (!file.endsWith('.md')) {
      try { observations.push(...consumerRows(source, request.targets, consumer, file, request.main).map(row => ({...row, consumer, file}))); }
      catch {}
      continue;
    }
    for (const fence of source.matchAll(/^```(?:javascript|js|node|cjs)?[ \t]*\r?\n([\s\S]*?)^```[ \t]*$/gm)) {
      try {
        const offset = fence.index + fence[0].indexOf(fence[1]);
        observations.push(...consumerRows(fence[1], request.targets, consumer, file, request.main)
          .map(row => ({...row, offset: row.offset + offset, consumer, file})));
      } catch {}
    }
  }
  process.stdout.write(JSON.stringify(observations));
} else if (request.mode === 'tests') {
  const records = [];
  for (const [file, text] of Object.entries(request.files)) {
    if (!/\.(?:js|cjs)$/.test(file)) continue;
    try { records.push(...caseRows(request.name, request.main, file, text, request.files)); } catch {}
  }
  process.stdout.write(JSON.stringify(records));
}
