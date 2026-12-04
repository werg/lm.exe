import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import ts from 'typescript';

const [profile, upstream, output] = process.argv.slice(2);
process.env.TZ = 'UTC';
const sourceRoot = path.join(upstream, 'src');
const hash = raw => createHash('sha256').update(raw).digest('hex');
const rows = [];
const extraction = {test_files: 0, accepted_test_bodies: 0, unsupported_test_bodies: 0};
const invalid = () => { throw Error('unsupported authored expression'); };

function files(folder) {
  return fs.readdirSync(folder, {withFileTypes: true}).flatMap(item => {
    const file = path.join(folder, item.name);
    if (item.isDirectory()) return files(file);
    return /(?:^|\.)test\.ts$/.test(item.name) ? [file] : [];
  }).sort();
}

function unwrap(node) {
  while (node && (ts.isParenthesizedExpression(node) || ts.isAsExpression(node) ||
      ts.isTypeAssertionExpression(node) || ts.isNonNullExpression(node) || ts.isSatisfiesExpression(node))) {
    node = node.expression;
  }
  return node;
}

function numeric(value) {
  return !Number.isFinite(value) || Object.is(value, -0)
    ? {$number: Object.is(value, -0) ? '-0' : String(value)} : value;
}

function literal(expression, scope = new Map()) {
  const node = unwrap(expression);
  if (!node) return invalid();
  if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) return node.text;
  if (ts.isNumericLiteral(node)) return Number(node.text);
  if (node.kind === ts.SyntaxKind.TrueKeyword) return true;
  if (node.kind === ts.SyntaxKind.FalseKeyword) return false;
  if (node.kind === ts.SyntaxKind.NullKeyword) return null;
  if (ts.isIdentifier(node)) {
    if (scope.has(node.text)) {
      const bound = scope.get(node.text);
      return bound.hasOwnProperty('value') ? bound.value : invalid();
    }
    if (node.text === 'undefined') return {$undefined: true};
    if (['NaN', 'Infinity'].includes(node.text)) return {$number: node.text};
    return invalid();
  }
  if (ts.isPrefixUnaryExpression(node) &&
      [ts.SyntaxKind.MinusToken, ts.SyntaxKind.PlusToken].includes(node.operator)) {
    const raw = literal(node.operand, scope);
    if (typeof raw !== 'number' && typeof raw?.$number !== 'string') return invalid();
    const value = typeof raw === 'number' ? raw : Number(raw.$number);
    return numeric(node.operator === ts.SyntaxKind.MinusToken ? -value : value);
  }
  if (ts.isArrayLiteralExpression(node)) return node.elements.map(child => literal(child, scope));
  if (ts.isObjectLiteralExpression(node)) {
    const values = new Map();
    for (const property of node.properties) {
      if (!ts.isPropertyAssignment(property) || !(ts.isIdentifier(property.name) ||
          ts.isStringLiteral(property.name) || ts.isNumericLiteral(property.name))) return invalid();
      const key = property.name.text;
      if (key === '__proto__' || key.startsWith('$') || values.has(key)) return invalid();
      values.set(key, literal(property.initializer, scope));
    }
    return Object.fromEntries(values);
  }
  if (ts.isNewExpression(node) && ts.isIdentifier(node.expression) && node.expression.text === 'Date' &&
      !scope.has('Date') && node.arguments?.length >= 1 && node.arguments.length <= 7) {
    const values = node.arguments.map(arg => literal(arg, scope)).map(arg =>
      typeof arg?.$number === 'string' ? Number(arg.$number) : arg);
    if (values.some(value => typeof value !== 'number') &&
        !(values.length === 1 && typeof values[0] === 'string' && /^\d{4}-\d{2}-\d{2}T.*Z$/.test(values[0]))) return invalid();
    const epoch = new Date(...values).getTime();
    return {$dateUtc: Number.isFinite(epoch) ? epoch : null};
  }
  if (ts.isCallExpression(node) && !node.arguments.length && ts.isPropertyAccessExpression(node.expression) &&
      node.expression.name.text === 'getTime') {
    const value = literal(node.expression.expression, scope);
    if (!Object.hasOwn(value ?? {}, '$dateUtc')) return invalid();
    return value.$dateUtc === null ? {$number: 'NaN'} : value.$dateUtc;
  }
  return invalid();
}

function capture(expression, scope, imported) {
  const node = unwrap(expression);
  if (ts.isIdentifier(node) && scope.get(node.text)?.call) return scope.get(node.text).call;
  if (!ts.isCallExpression(node) || !ts.isIdentifier(node.expression) ||
      !imported.has(node.expression.text) || scope.has(node.expression.text)) return invalid();
  return {method: imported.get(node.expression.text), args: node.arguments.map(arg => literal(arg, scope))};
}

function assertion(expr, scope, imported, assertName) {
  if (!ts.isCallExpression(expr)) return invalid();
  const outer = expr.expression;
  if (profile === 'date-fns' && ts.isIdentifier(outer) && outer.text === assertName &&
      !scope.has(assertName) && expr.arguments.length === 1) {
    const compare = unwrap(expr.arguments[0]);
    if (!ts.isBinaryExpression(compare) || compare.operatorToken.kind !== ts.SyntaxKind.EqualsEqualsEqualsToken) return invalid();
    const expected = literal(compare.right, scope);
    if (expected !== null && typeof expected === 'object') return invalid();
    return [capture(compare.left, scope, imported), expected];
  }
  if (!ts.isPropertyAccessExpression(outer) || expr.arguments.length < 1) return invalid();
  if (profile === 'date-fns' && ts.isIdentifier(outer.expression) && outer.expression.text === assertName &&
      !scope.has(assertName) && ['strictEqual', 'deepStrictEqual'].includes(outer.name.text) && expr.arguments.length >= 2) {
    const expected = literal(expr.arguments[1], scope);
    if (outer.name.text === 'strictEqual' && expected !== null && typeof expected === 'object') return invalid();
    return [capture(expr.arguments[0], scope, imported), expected];
  }
  if (profile === 'remeda' && ['toEqual', 'toStrictEqual', 'toBe'].includes(outer.name.text) &&
      ts.isCallExpression(outer.expression) && ts.isIdentifier(outer.expression.expression) &&
      outer.expression.expression.text === 'expect' && !scope.has('expect') &&
      outer.expression.arguments.length === 1 && expr.arguments.length === 1) {
    const expected = literal(expr.arguments[0], scope);
    if (outer.name.text === 'toBe' && expected !== null && typeof expected === 'object') return invalid();
    return [capture(outer.expression.arguments[0], scope, imported), expected];
  }
  return invalid();
}

for (const filename of files(sourceRoot)) {
  const raw = fs.readFileSync(filename, 'utf8');
  const rel = path.relative(upstream, filename);
  const tree = ts.createSourceFile(rel, raw, ts.ScriptTarget.Latest, true);
  if (tree.parseDiagnostics.length) continue;
  const imported = new Map();
  let assertName;
  for (const statement of tree.statements) {
    if (!ts.isImportDeclaration(statement) || !ts.isStringLiteral(statement.moduleSpecifier)) continue;
    const target = statement.moduleSpecifier.text;
    const clause = statement.importClause;
    if (profile === 'date-fns' && clause?.name) {
      if (target === '.') imported.set(clause.name.text, path.basename(path.dirname(filename)));
      if (target === 'assert') assertName = clause.name.text;
    }
    if (profile === 'remeda' && /^\.\/\w+$/.test(target) && clause?.namedBindings &&
        ts.isNamedImports(clause.namedBindings)) {
      for (const specifier of clause.namedBindings.elements) {
        const name = specifier.propertyName?.text ?? specifier.name.text;
        if (target === './' + name) imported.set(specifier.name.text, name);
      }
    }
  }
  if (!imported.size || (profile === 'date-fns' && !assertName)) continue;
  extraction.test_files++;
  function visit(node) {
    if (ts.isCallExpression(node) && ts.isIdentifier(node.expression) && ['test', 'it'].includes(node.expression.text)) {
      const body = node.arguments[1]?.body;
      if (!body || !ts.isBlock(body) || !ts.isStringLiteral(node.arguments[0])) return;
      const scope = new Map();
      for (const statement of body.statements) {
        try {
          if (ts.isVariableStatement(statement) && (statement.declarationList.flags & ts.NodeFlags.Const)) {
            for (const declaration of statement.declarationList.declarations) {
              if (!ts.isIdentifier(declaration.name) || scope.has(declaration.name.text) ||
                  imported.has(declaration.name.text)) return invalid();
              let bound;
              try { bound = {value: literal(declaration.initializer, scope)}; }
              catch { bound = {call: capture(declaration.initializer, scope, imported)}; }
              scope.set(declaration.name.text, bound);
            }
            continue;
          }
          if (!ts.isExpressionStatement(statement)) return invalid();
          const [fixture, expected] = assertion(unwrap(statement.expression), scope, imported, assertName);
          fixture.returnType = Object.hasOwn(expected ?? {}, '$dateUtc') ? 'date' : 'json-with-dates';
          if (Buffer.byteLength(JSON.stringify([fixture, expected])) > 4096) return invalid();
          const line = tree.getLineAndCharacterOfPosition(statement.getStart(tree)).line + 1;
          rows.push({file: rel, sha256: hash(raw), line, title: node.arguments[0].text, fixture, expected});
          extraction.accepted_test_bodies++;
          return;
        } catch {
          extraction.unsupported_test_bodies++;
          return;
        }
      }
      return;
    }
    ts.forEachChild(node, visit);
  }
  visit(tree);
}
fs.writeFileSync(output, rows.map(row => JSON.stringify(row)).join('\n') + '\n');
console.log(JSON.stringify(extraction));
