// Convert Acorn UTF-16 offsets to Unicode code point offsets for Python's source slicing.
import fs from 'node:fs';
import {parse} from 'acorn';
const text = fs.readFileSync(0,'utf8');
const source = parse(text,{ecmaVersion:2022});
const outer = source.body.find(s => s.type === 'ExpressionStatement' && s.expression.type === 'AssignmentExpression');
const result = {};
for (const statement of outer.expression.right.body.body) {
  const values = statement.type==='FunctionDeclaration' ? [[statement.id.name,statement]]
    : statement.type==='VariableDeclaration' ? statement.declarations.map(d=>[d.id.name,d.init]) : [];
  for (const [name,fn] of values) {
    if (!fn || !['FunctionExpression','FunctionDeclaration'].includes(fn.type)) continue;
    const start = [...text.slice(0,fn.body.start+1)].length;
    const end = [...text.slice(0,fn.body.end-1)].length;
    result[name]=[start,end];
  }
}
process.stdout.write(JSON.stringify(result));
