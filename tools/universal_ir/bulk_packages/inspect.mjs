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

function ast(text) {
  return parse(text, {ecmaVersion: 2022, sourceType: 'script', allowHashBang: true});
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
    if (!member.endsWith('.js') || member.startsWith('../') || member.startsWith('/')) continue;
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

function literal(node) {
  if (node?.type === 'Literal' && !node.regex && !node.bigint) return node.value;
  if (node?.type === 'Identifier' && node.name === 'undefined') return {$undefined: true};
  if (node?.type === 'UnaryExpression' && ['-', '+'].includes(node.operator) &&
      typeof node.argument.value === 'number') return node.operator === '-' ? -node.argument.value : node.argument.value;
  if (node?.type === 'ArrayExpression' && node.elements.every(Boolean)) return node.elements.map(literal);
  if (node?.type === 'ObjectExpression' && node.properties.every(property => property.type === 'Property' &&
      !property.computed && !property.shorthand && !property.method && property.kind === 'init')) {
    return Object.fromEntries(node.properties.map(property => [property.key.name ?? property.key.value, literal(property.value)]));
  }
  throw Error('unsupported portable literal');
}

function member(node) {
  return node?.type === 'MemberExpression' && !node.optional &&
    (!node.computed ? node.property.name : typeof node.property.value === 'string' ? node.property.value : null);
}

function caseRows(name, main, file, text) {
  const parsed = ast(text);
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
  function localLiteral(node) {
    if (node?.type === 'Identifier' && constants.has(node.name)) {
      const stored = constants.get(node.name);
      if (stored.offset < node.start && !(writes.get(node.name) || []).some(offset => offset < node.start)) return stored.value;
    }
    return literal(node);
  }
  walk(parsed, node => {
    if (node.type === 'VariableDeclarator' && node.id.type === 'Identifier') {
      try {
        if (!constants.has(node.id.name)) constants.set(node.id.name, {value: literal(node.init), offset: node.start});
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
  const result = [];
  function input(node) {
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
    return {method, args: node.arguments.map(localLiteral)};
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
    try {
      const first = node.arguments[0];
      const negated = truth && first?.type === 'UnaryExpression' && first.operator === '!';
      const firstCall = negated ? first.argument : first;
      let fixture, expected;
      if (equal) {
        try {
          fixture = input(first);
          expected = {equal: localLiteral(node.arguments[1])};
        } catch {
          fixture = input(node.arguments[1]);
          expected = {equal: localLiteral(first)};
        }
      } else {
        fixture = input(firstCall);
        expected = {truth: negated === ['notOk','falsy'].includes(assertion)};
      }
      const env = Object.fromEntries(Object.entries(environment).flatMap(([key, entries]) => {
        const setting = entries.findLast(entry => entry.offset < node.start);
        return setting ? [[key, setting.value]] : [];
      }));
      if (Buffer.byteLength(JSON.stringify([fixture, expected, env])) > maxFixture) return;
      result.push({fixture, expected, env, file, offset: node.start});
    } catch { }
  });
  return result;
}

if (request.mode === 'screen') {
  const records = request.names.map(name => {
    try { return {name, value: screen(name, request.catalog)}; }
    catch (error) { return {name, error: error.message}; }
  });
  process.stdout.write(JSON.stringify(records));
} else if (request.mode === 'tests') {
  const records = [];
  for (const [file, text] of Object.entries(request.files)) {
    try { records.push(...caseRows(request.name, request.main, file, text)); } catch {}
  }
  process.stdout.write(JSON.stringify(records));
}
