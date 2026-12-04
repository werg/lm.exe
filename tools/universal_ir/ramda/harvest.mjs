import {createHash} from 'node:crypto';
import {parse} from 'acorn';
import fs from 'node:fs';
import path from 'node:path';
import {compile, instantiate} from '../../lm_pseudo/core.mjs';

const [published, tests, output] = process.argv.slice(2);
const sha = data => createHash('sha256').update(data).digest('hex');
fs.mkdirSync(output, {recursive: true});

function files(dir, root = dir) {
  return fs.readdirSync(dir, {withFileTypes: true}).flatMap(entry => {
    const file = path.join(dir, entry.name);
    if (entry.isDirectory()) return files(file, root);
    return entry.isFile() && entry.name.endsWith('.js') ? [path.relative(root, file)] : [];
  }).sort();
}

const modules = {};
const sources = {};
for (const name of files(path.join(published, 'src'))) {
  const relative = 'src/' + name;
  const source = fs.readFileSync(path.join(published, relative), 'utf8');
  sources[relative] = source;
  modules[relative] = compile(source);
}
if (Object.keys(modules).length !== 344) throw new Error('incomplete published CommonJS directory');
fs.writeFileSync(path.join(output, 'ir.json'), JSON.stringify(modules) + '\n');

const ident = (node, name) => node?.type === 'Identifier' && node.name === name;
const unsupported = () => { throw new Error('outside the portable literal subset'); };

function numeric(number) {
  return Number.isFinite(number) && !Object.is(number, -0) ? number
    : {$number: Object.is(number, -0) ? '-0' : String(number)};
}
function literal(node) {
  if (node?.type === 'Literal' && !node.regex && !node.bigint) {
    if (typeof node.value === 'number') return numeric(node.value);
    if (typeof node.value === 'string' && node.value.includes('\0')) return unsupported();
    return node.value;
  }
  if (ident(node, 'undefined')) return {$undefined: true};
  if (ident(node, 'NaN') || ident(node, 'Infinity')) return {$number: node.name};
  if (node?.type === 'UnaryExpression' && ['+', '-'].includes(node.operator)) {
    const value = literal(node.argument);
    if (typeof value !== 'number' && typeof value?.$number !== 'string') return unsupported();
    const number = typeof value === 'number' ? value : Number(value.$number);
    return numeric(node.operator === '-' ? -number : +number);
  }
  if (node?.type === 'ArrayExpression') return node.elements.map(literal);
  if (node?.type === 'ObjectExpression') {
    const fields = new Map();
    for (const prop of node.properties) {
      if (prop.type !== 'Property' || prop.computed || prop.kind !== 'init' || prop.shorthand || prop.method) {
        return unsupported();
      }
      const key = prop.key.type === 'Identifier' ? prop.key.name : String(prop.key.value);
      if (key === '__proto__' || key.startsWith('$') || key.includes('\0') || fields.has(key)) return unsupported();
      fields.set(key, literal(prop.value));
    }
    return Object.fromEntries(fields);
  }
  return unsupported();
}
function walker(node, visit) {
  if (node === null || typeof node !== 'object') return;
  if (typeof node.type === 'string') visit(node);
  for (const value of Object.values(node)) {
    if (Array.isArray(value)) value.forEach(child => walker(child, visit));
    else if (value?.type) walker(value, visit);
  }
}

function imported(tree, name, request) {
  return tree.body.some(stmt => stmt.type === 'VariableDeclaration' &&
    stmt.declarations.some(dec => ident(dec.id, name) && dec.init?.type === 'CallExpression' &&
      ident(dec.init.callee, 'require') && dec.init.arguments.length === 1 && dec.init.arguments[0].value === request));
}

const corpus = [];
const extraction = {test_files: 0, direct_eq_calls: 0, nonportable_calls: 0};
for (const name of files(tests)) {
  const source = fs.readFileSync(path.join(tests, name), 'utf8');
  const ast = parse(source, {ecmaVersion: 2022, locations: true});
  if (!imported(ast, 'R', '../source') || !imported(ast, 'eq', './shared/eq')) continue;
  extraction.test_files++;
  walker(ast, node => {
    if (node.type !== 'CallExpression' || !ident(node.callee, 'eq') || node.arguments.length !== 2) return;
    const [observed, expected] = node.arguments;
    if (observed.type !== 'CallExpression' || observed.callee.type !== 'MemberExpression' ||
        observed.callee.computed || !ident(observed.callee.object, 'R')) return;
    extraction.direct_eq_calls++;
    try {
      const row = {
        id: 'ramda-0.28.0/' + name + ':' + node.loc.start.line + ':' + node.loc.start.column,
        file: 'test/' + name, start_line: node.loc.start.line, end_line: node.loc.end.line,
        assertion: source.slice(node.start, node.end), file_sha256: sha(source),
        fixture: {method: observed.callee.property.name, args: observed.arguments.map(literal)},
        expected: literal(expected),
      };
      corpus.push(row);
    } catch (error) {
      if (error.message !== 'outside the portable literal subset') throw error;
      extraction.nonportable_calls++;
    }
  });
}
fs.writeFileSync(path.join(output, 'candidate-fixtures.jsonl'), corpus.map(row => JSON.stringify(row)).join('\n') + '\n');
fs.writeFileSync(path.join(output, 'extraction.json'), JSON.stringify(extraction, null, 2) + '\n');
const loaded = instantiate(modules, 'src/index.js');
console.log(JSON.stringify({modules: Object.keys(modules).length, initialized: loaded.stats.modules.length,
  exports: Object.keys(loaded.exports).length, fixtures: corpus.length, ...extraction}));
