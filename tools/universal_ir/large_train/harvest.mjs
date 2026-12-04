import fs from 'node:fs';
import path from 'node:path';
import {parse} from 'acorn';
import {compile} from '../../lm_pseudo/core.mjs';

const [rootArg, out] = process.argv.slice(2);
const root = fs.realpathSync(rootArg);
const manifest = JSON.parse(fs.readFileSync(path.join(root, 'package.json'), 'utf8'));
const sources = {};
const modules = {};
const findings = [];
const edges = {};
const builtins = new Set(['fs', 'path', 'util']);
const resolve = file => {
  for (const candidate of [file, file + '.js', path.join(file, 'index.js')]) {
    const absolute = path.resolve(root, candidate);
    const rel = path.relative(root, absolute);
    if (!rel || rel.startsWith('..' + path.sep) || path.isAbsolute(rel)) continue;
    if (fs.existsSync(absolute) && fs.statSync(absolute).isFile() && /\.(?:js|cjs)$/.test(rel)) return rel;
  }
  throw Error('unresolved require: ' + file);
};
function visit(node, callback) {
  if (!node || typeof node !== 'object') return;
  if (typeof node.type === 'string') callback(node);
  for (const value of Object.values(node)) {
    if (Array.isArray(value)) value.forEach(child => visit(child, callback));
    else visit(value, callback);
  }
}
function lower(file) {
  if (Object.hasOwn(sources, file)) return;
  const source = fs.readFileSync(path.join(root, file), 'utf8');
  sources[file] = source;
  edges[file] = [];
  function failed(error) {
    const offset = / at (\d+)$/.exec(error.message);
    findings.push({file, error: error.message, line: offset ? source.slice(0, +offset[1]).split('\n').length : null});
  }
  try {
    modules[file] = compile(source);
  } catch (error) {
    failed(error);
  }
  try {
    const program = parse(source, {ecmaVersion: 2022});
    visit(program, node => {
      if (node.type !== 'CallExpression' || node.callee.type !== 'Identifier' || node.callee.name !== 'require') return;
      const name = node.arguments[0]?.value;
      if (builtins.has(name)) return;
      try {
        if (typeof name !== 'string' || !name.startsWith('.') || node.arguments.length !== 1) {
          throw Error('unsupported package require: ' + String(name));
        }
        const imported = resolve(path.join(path.dirname(file), name));
        edges[file].push(imported);
        lower(imported);
      } catch (error) {
        failed(error);
      }
    });
  } catch (error) {
    failed(error);
  }
}
const entry = resolve(manifest.main ?? 'index.js');
lower(entry);
const receipt = {entry, package: manifest.name, version: manifest.version, package_modules: Object.keys(sources).length,
  compiled: Object.keys(modules).length, findings};
fs.writeFileSync(out, JSON.stringify({...receipt, modules, sources, edges}) + '\n');
console.log(JSON.stringify(receipt));
