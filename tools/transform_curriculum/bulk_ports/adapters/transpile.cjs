const fs = require('node:fs');
const ts = require('/compiler/lib/typescript.js');
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const compiled = Object.fromEntries(Object.entries(req).map(([name, text]) => [
    name.replace(/\.ts$/, '.js'),
    ts.transpileModule(text, {compilerOptions: {target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, rewriteRelativeImportExtensions: true}}).outputText,
]));
process.stdout.write(JSON.stringify(compiled));
