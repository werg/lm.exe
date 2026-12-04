import {readFileSync} from 'node:fs';
import {buildCodeImports, buildCodeOutline} from '../src/training/tinker-codebase.js';

// Parse the virtual sources without running their modules.
const {paths, sources} = JSON.parse(readFileSync(0, 'utf8'));
const files = Object.fromEntries(paths.map(path => [path, '']));
const result = {};
for (const [path, source] of Object.entries(sources)) {
  const view = buildCodeImports(files, source, path);
  const outline = buildCodeOutline(source, path);
  result[path] = {imports: view.imports, exports: view.exports, signatures: outline.entries};
}
process.stdout.write(JSON.stringify(result));
