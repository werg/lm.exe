// Gettext catalog expressions use C integer predicates. Lower their qualified
// count/decision subset to the same executable module format as OSS JS packages.
import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
import {parse} from 'acorn';
import {isDeepStrictEqual} from 'node:util';
import {compile, instantiate} from '../lm_pseudo/core.mjs';

const comparators = new Map([['==', '==='], ['!=', '!=='], ['<', '<'], ['<=', '<='], ['>', '>'], ['>=', '>=']]);
const integer = value => ({op: 'literal', value});
const conditional = (test, yes, no) => ({op: 'conditional', test, yes, no});
const truth = value => conditional(value, integer(1), integer(0));

function lower(node) {
  switch (node.type) {
    case 'Literal':
      if (Number.isSafeInteger(node.value) && /^\d+$/.test(node.raw)) return integer(node.value);
      break;
    case 'Identifier':
      if (node.name === 'n') return {op: 'get', name: 'n'};
      break;
    case 'UnaryExpression':
      if (node.operator === '!') return conditional(lower(node.argument), integer(0), integer(1));
      break;
    case 'BinaryExpression': {
      const left = lower(node.left);
      const right = lower(node.right);
      if (node.operator === '%' && right.op === 'literal' && right.value > 0) {
        return {op: 'binary', operator: '%', left, right};
      }
      if (comparators.has(node.operator)) {
        return truth({op: 'binary', operator: comparators.get(node.operator), left, right});
      }
      break;
    }
    case 'LogicalExpression':
      if (node.operator === '&&') return conditional(lower(node.left), truth(lower(node.right)), integer(0));
      if (node.operator === '||') return conditional(lower(node.left), integer(1), truth(lower(node.right)));
      break;
    case 'ConditionalExpression':
      return conditional(lower(node.test), lower(node.consequent), lower(node.alternate));
  }
  throw new Error('Unqualified plural expression: ' + node.type + ' ' + (node.operator ?? ''));
}

const moduleShell = compile('module.exports = function(n) { return 0; };');

export function lowerPlural(expression) {
  if (!/^[\dn\s()!%<>=&|?:]+$/.test(expression)) throw new Error('Unsupported plural syntax');
  const ast = parse('(' + expression + ')', {ecmaVersion: 2022});
  const result = structuredClone(moduleShell);
  result.body[0].value.value.body.body[0].value = lower(ast.body[0].expression);
  return result;
}

const cOperators = new Map([['===', '=='], ['!==', '!='], ['%', '%'], ['<', '<'], ['<=', '<='], ['>', '>'], ['>=', '>=']]);

function emit(node) {
  if (node.op === 'literal' && Number.isSafeInteger(node.value) && node.value >= 0) return node.value + 'ULL';
  if (node.op === 'get' && node.name === 'n') return 'n';
  if (node.op === 'conditional') return '(' + emit(node.test) + ' ? ' + emit(node.yes) + ' : ' + emit(node.no) + ')';
  if (node.op === 'binary' && cOperators.has(node.operator)) {
    if (node.operator === '%' && !(node.right.op === 'literal' && node.right.value > 0)) throw new Error('unbounded divisor');
    return '(' + emit(node.left) + ' ' + cOperators.get(node.operator) + ' ' + emit(node.right) + ')';
  }
  throw new Error('Unsupported native IR operation: ' + node.op);
}

// The backend receives only a module and emits a standalone binary's source.
// Validate the ABI and every emitted operator before interpolating source text.
export function emitC(ir) {
  const shape = structuredClone(ir);
  const statement = shape.body[0].value.value.body.body[0];
  const expression = statement.value;
  statement.value = integer(0);
  if (!Object.hasOwn(shape, 'format') || !isDeepStrictEqual(shape, moduleShell)) throw new Error('Unsupported module ABI');
  return `#include <stdio.h>
int main(void) {
    unsigned long long n;
    while (scanf("%llu", &n) == 1) {
        if (n > 9007199254740991ULL) return 2;
        printf("%llu\\n", (unsigned long long)(${emit(expression)}));
    }
    return ferror(stdin) || ferror(stdout);
}
`;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const args = JSON.parse(readFileSync(0, 'utf8'));
  if (args.action === 'compile') {
    console.log(JSON.stringify(compile(args.source, {compactData: args.compactData === true})));
  } else if (args.action === 'apply-one') {
    const fn = instantiate({entry: args.ir}, 'entry').exports;
    console.log(JSON.stringify(fn(...args.args)));
  } else if (args.action === 'lower') {
    console.log(JSON.stringify(lowerPlural(args.expression)));
  } else if (args.action === 'emit') {
    console.log(JSON.stringify(emitC(args.ir)));
  } else if (args.action === 'apply') {
    if (!args.counts.every(n => Number.isSafeInteger(n) && n >= 0)) throw new Error('count outside qualified integer range');
    const fn = instantiate({entry: args.ir}, 'entry').exports;
    console.log(JSON.stringify(args.counts.map(n => fn(n))));
  } else {
    throw new Error('unknown action');
  }
}
