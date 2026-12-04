// Lower the exact first-order Scheme interpreter used in the cogen panel.
// Unsupported primitives remain explicit failures outside the observed domain.
import {compile} from '../../lm_pseudo/core.mjs';

const print = JSON.stringify;
const symbol = node => node?.symbol;
const unary = {
  'boolean?': arg => `(typeof ${arg} === 'boolean')`,
  'number?': arg => `(typeof ${arg} === 'number')`,
  'integer?': arg => `Number.isInteger(${arg})`,
  'symbol?': arg => `isSymbol(${arg})`,
  'string?': arg => `(typeof ${arg} === 'string')`,
  'char?': () => 'false',
  'null?': arg => `(${arg}.length === 0)`,
  'pair?': arg => `(Array.isArray(${arg}) && ${arg}.length > 0)`,
  'list?': arg => `Array.isArray(${arg})`,
  'not': arg => `(${arg} === false)`,
  'zero?': arg => `(${arg} === 0)`,
  'even?': arg => `(${arg} % 2 === 0)`,
  'odd?': arg => `(${arg} % 2 !== 0)`,
  'abs': arg => `Math.abs(${arg})`,
  'length': arg => `${arg}.length`,
};
const binary = {
  'cons': (a, b) => `[${a}, ...${b}]`,
  'append': (a, b) => `${a}.concat(${b})`,
  'eq?': (a, b) => `equalAtom(${a}, ${b})`,
  'eqv?': (a, b) => `equalAtom(${a}, ${b})`,
  'memq': (a, b) => `memberAtom(${a}, ${b})`,
  'memv': (a, b) => `memberAtom(${a}, ${b})`,
  'remainder': (a, b) => `(${a} % ${b})`,
};

function datum(value) {
  if (Array.isArray(value)) return value.map(datum);
  if (value && Object.hasOwn(value, 'string')) return value.string;
  return value;
}

function expression(form, locals, functions) {
  if (!Array.isArray(form)) {
    if (symbol(form)) {
      if (!locals.has(symbol(form))) throw new Error('unbound Scheme variable: ' + symbol(form));
      return locals.get(symbol(form));
    }
    return print(datum(form));
  }
  const op = symbol(form[0]);
  if (op === 'quote') return print(datum(form[1]));
  const args = form.slice(1).map(arg => expression(arg, locals, functions));
  if (op === 'if') return `(${args[0]} !== false ? ${args[1]} : ${args[2]})`;
  if (functions.has(op)) return `${functions.get(op)}(${args.join(', ')})`;
  if (Object.hasOwn(unary, op)) return unary[op](...args);
  if (Object.hasOwn(binary, op)) return binary[op](...args);
  if (/^c[ad]{1,4}r$/.test(op)) {
    return [...op.slice(1, -1)].reverse().reduce((term, axis) =>
      axis === 'a' ? `${term}[0]` : `${term}.slice(1)`, args[0]);
  }
  const operator = ({'=': '===', expt: '**'})[op] ?? op;
  if (['+', '-', '*', '/', '===', '<', '>', '<=', '>=', '**'].includes(operator)) {
    return `(${args[0]} ${operator} ${args[1]})`;
  }
  return `unsupportedPrimitive(${print(op)})`;
}

export function lowerInterpreter(forms) {
  const functions = new Map(forms.map((form, i) => {
    const name = symbol(form[1][0]);
    return [name, name === 'run' ? 'run' : 'scheme_' + i];
  }));
  const lines = forms.map(form => {
    if (symbol(form[0]) !== 'define' || form.length !== 3 || !Array.isArray(form[1])) {
      throw new Error('expected a first-order procedure definition');
    }
    const [fn, ...params] = form[1].map(symbol);
    const locals = new Map(params.map((param, i) => [param, fn === 'run' ? ['defs', 'name', 'args'][i] : 'arg' + i]));
    const body = expression(form[2], locals, functions);
    return `function ${functions.get(fn)}(${[...locals.values()].join(', ')}) { return ${body}; }`;
  });
  const result = compile(`
function isSymbol(item) {
  return item !== null && typeof item === 'object' && !Array.isArray(item) && Object.hasOwn(item, 'symbol');
}
function equalAtom(a, b) {
  return isSymbol(a) && isSymbol(b) ? a.symbol === b.symbol : a === b;
}
function memberAtom(item, list) {
  return list.length === 0 ? false : equalAtom(item, list[0]) ? list : memberAtom(item, list.slice(1));
}
function unsupportedPrimitive(name) {
  throw 'Scheme primitive outside the executable port: ' + name;
}
${lines.join('\n')}
module.exports = run;
`);
  return {...result, entry: 'run'};
}
