// Extract data from upstream AVA assertions without executing the test suite.
import {readFileSync} from 'node:fs';
import {parse} from 'acorn';

function literal(node) {
  switch (node.type) {
    case 'Literal':
      if (node.regex || typeof node.value === 'bigint') break;
      return node.value;
    case 'ArrayExpression':
      return node.elements.map(literal);
    case 'ObjectExpression':
      return Object.fromEntries(node.properties.map(property => {
        if (property.type !== 'Property' || property.kind !== 'init' || property.computed) {
          throw new Error('Unsupported option expression');
        }
        return [property.key.name ?? property.key.value, literal(property.value)];
      }));
  }
  throw new Error('Nonliteral assertion argument: ' + node.type);
}

const rows = [];
function visit(node) {
  if (!node || typeof node !== 'object') return;
  if (node.type === 'CallExpression' && node.callee.object?.name === 't' &&
      node.callee.property?.name === 'is' && node.arguments[0]?.callee?.name === 'camelCase') {
    const [guest, expected] = node.arguments;
    rows.push({args: guest.arguments.map(literal), expected: literal(expected), line: node.loc.start.line});
    return;
  }
  Object.values(node).forEach(visit);
}
visit(parse(readFileSync(0, 'utf8'), {ecmaVersion: 2022, sourceType: 'module', locations: true}));
process.stdout.write(JSON.stringify(rows));
