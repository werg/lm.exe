// Lower the numeric easing factory of the pinned Lua Flux program to lm.pseudo.
import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
import {isDeepStrictEqual} from 'node:util';
import {compile, instantiate} from '../lm_pseudo/core.mjs';

const literal = value => ({op: 'literal', value});
const parameter = {op: 'get', name: 'p'};
const binary = (operator, left, right) => ({op: 'binary', operator, left, right});
const mathCall = (name, args) => ({op: 'call', callee: {op: 'member', object: {op: 'get', name: 'Math'}, property: literal(name)}, args});
const precedence = new Map([['<', 1], ['+', 2], ['-', 2], ['*', 3], ['/', 3], ['^', 5]]);
const shell = compile('module.exports = function(p) { return 0; };');

function moduleWith(value) {
  const result = structuredClone(shell);
  result.body[0].value.value.body.body[0].value = value;
  return result;
}

function readExpression(ir) {
  const value = ir?.body?.[0]?.value?.value?.body?.body?.[0]?.value;
  if (!value || !isDeepStrictEqual(ir, moduleWith(value))) throw new Error('Unsupported Flux IR module shape');
  return value;
}

function tokenize(text) {
  const pattern = /\s+|(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|(?:math\.[a-z]+)|[a-z][a-z0-9_]*|[=+*/^<()\-]/gy;
  const tokens = [];
  while (pattern.lastIndex < text.length) {
    const offset = pattern.lastIndex;
    const match = pattern.exec(text);
    if (!match) throw new Error(`Unsupported Lua easing syntax at ${offset}`);
    if (match[0].trim()) tokens.push(match[0]);
  }
  return tokens;
}

function lowerBody(text) {
  const tokens = tokenize(text);
  let cursor = 0;
  const peek = () => tokens[cursor];
  const next = () => tokens[cursor++];
  function expect(value) {
    if (next() !== value) throw new Error(`Expected Lua token ${value}`);
  }
  function expr(input, minimum = 0) {
    const token = next();
    let value;
    if (token === '-') value = {op: 'unary', operator: '-', arg: expr(input, 4)};
    else if (token === '(') {
      value = expr(input);
      expect(')');
    } else if (token === 'p') value = input;
    else if (token === 'math.pi') value = literal(Math.PI);
    else if (['math.sin', 'math.cos', 'math.sqrt'].includes(token)) {
      expect('(');
      value = mathCall(token.slice(5), [expr(input)]);
      expect(')');
    } else if (token && /^(?:[0-9]|\.)/.test(token) && Number.isFinite(Number(token))) value = literal(Number(token));
    else throw new Error(`Unsupported Lua easing operand ${token}`);

    while ((precedence.get(peek()) ?? -1) >= minimum) {
      const operator = next();
      const rank = precedence.get(operator);
      const right = expr(input, operator === '^' ? rank : rank + 1);
      value = operator === '^' ? mathCall('pow', [value, right]) : binary(operator, value, right);
    }
    return value;
  }
  function body(input) {
    while (peek() === 'p') {
      next();
      expect('=');
      input = expr(input);
    }
    if (peek() === 'return') {
      next();
      return expr(input);
    }
    expect('if');
    const test = expr(input);
    expect('then');
    const yes = body(input);
    expect('else');
    const no = body(input);
    expect('end');
    return {op: 'conditional', test, yes, no};
  }
  const value = body(parameter);
  if (cursor !== tokens.length) throw new Error(`Unexpected Lua easing token ${peek()}`);
  return value;
}

export function lowerFlux(source, curve, mode) {
  if (!/^[a-z]+$/.test(curve) || !['in', 'out', 'inout'].includes(mode)) throw new Error('Unsupported Flux easing selector');
  const table = source.match(/^local easing = \{\n([\s\S]+?)^\}$/m)?.[1];
  if (!table) throw new Error('Missing Lua Flux easing table');
  const formula = table.match(new RegExp(`^  ${curve}\\s*= "([^"\\n]+)",?$`, 'm'))?.[1];
  const template = [...source.matchAll(/flux\.easing\[k \.\. "(in|out|inout)"\] = makefunc\((?:"([^"\n]+)"|\[\[([\s\S]+?)\]\]), v\)/g)]
    .find(match => match[1] === mode);
  if (!formula || !template) throw new Error('Missing Flux curve expression or direction template');
  const text = (template[2] ?? template[3]).replaceAll('$e', () => formula);
  return moduleWith(lowerBody(text));
}

export function retimeFlux(ir, start, end) {
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end > 1 || start >= end) {
    throw new Error('Expected a non-empty Flux playback interval inside [0, 1]');
  }
  const affine = binary('+', literal(start), binary('*', literal(end - start), parameter));
  function replace(node) {
    if (Array.isArray(node)) return node.map(replace);
    if (node?.op === 'get' && node.name === 'p') return affine;
    if (node && typeof node === 'object') return Object.fromEntries(Object.entries(node).map(([key, value]) => [key, replace(value)]));
    return node;
  }
  return moduleWith(replace(readExpression(ir)));
}

function emit(node) {
  if (node.op === 'literal' && typeof node.value === 'number' && Number.isFinite(node.value)) return `(${node.value.toExponential(17)})`;
  if (node.op === 'get' && node.name === 'p') return 'p';
  if (node.op === 'binary' && ['+', '-', '*', '/', '<'].includes(node.operator)) {
    return `(${emit(node.left)} ${node.operator} ${emit(node.right)})`;
  }
  if (node.op === 'unary' && node.operator === '-') return `(-${emit(node.arg)})`;
  if (node.op === 'conditional') return `(${emit(node.test)} ? ${emit(node.yes)} : ${emit(node.no)})`;
  if (node.op === 'call' && node.callee.op === 'member' &&
      isDeepStrictEqual(node.callee.object, {op: 'get', name: 'Math'}) && node.callee.property.op === 'literal') {
    const name = node.callee.property.value;
    if ((['sin', 'cos', 'sqrt'].includes(name) && node.args.length === 1) || (name === 'pow' && node.args.length === 2)) {
      return `${name}(${node.args.map(emit).join(', ')})`;
    }
  }
  throw new Error(`Unqualified operation for Flux C backend: ${node.op}`);
}

export function emitC(ir) {
  return `#include <math.h>
#include <stdio.h>

static double ease(double p) {
    return ${emit(readExpression(ir))};
}

int main(void) {
    double progress;
    int scanned;
    while ((scanned = scanf("%lf", &progress)) == 1) {
        if (!isfinite(progress) || progress < 0.0 || progress > 1.0) return 2;
        double result = ease(progress);
        if (!isfinite(result)) return 3;
        printf("%.17g\\n", result);
    }
    return scanned == EOF && !ferror(stdin) && !ferror(stdout) ? 0 : 4;
}
`;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const input = JSON.parse(readFileSync(0, 'utf8'));
  let response;
  switch (input.action) {
    case 'lower': response = lowerFlux(input.source, input.curve, input.mode); break;
    case 'retime': response = retimeFlux(input.ir, input.start, input.end); break;
    case 'emit': response = emitC(input.ir); break;
    case 'apply': {
      if (!input.points.every(point => Number.isFinite(point) && point >= 0 && point <= 1)) throw new Error('Progress must be in [0, 1]');
      const fn = instantiate({entry: input.ir}, 'entry').exports;
      response = input.points.map(point => {
        const value = fn(point);
        if (!Number.isFinite(value)) throw new Error('Nonfinite Flux result');
        return value;
      });
      break;
    }
    default: throw new Error('Unknown Flux IR stage');
  }
  console.log(JSON.stringify(response));
}
