import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';

const [lineage, selector, ...files] = process.argv.slice(2);
const expr = lineage === 'expr' ? createRequire(import.meta.url)('/oracle/expr.cjs') : null;
if (files.length === 0) {
  process.stdout.write(JSON.stringify(expr ? expr.normalizePath(selector) : selector.split('.')));
} else {
  const dlv = expr === null ? (await import('/oracle/dlv.mjs')).default : null;
  const getter = expr ? expr.getter(selector, true) : document => dlv(document, selector);
  process.stdout.write(JSON.stringify(files.map(file => ({value: getter(JSON.parse(readFileSync(file, 'utf8')))}))));
}
