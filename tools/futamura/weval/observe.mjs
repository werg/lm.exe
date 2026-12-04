import { readFile } from 'node:fs/promises';
import { WASI } from 'node:wasi';

const request = JSON.parse(await readFile('/dev/stdin', 'utf8'));
const inputs = request.inputs.map(args => args.map(BigInt));
const rounds = request.rounds ?? 100_000;

async function load(path) {
  const wasi = new WASI({ version: 'preview1', args: [], env: {}, preopens: {} });
  const wasm = await WebAssembly.compile(await readFile(path));
  const imports = WebAssembly.Module.imports(wasm);
  if (imports.some(item => item.module !== 'wasi_snapshot_preview1')) {
    throw new Error('module imports a non-WASI function');
  }
  const instance = await WebAssembly.instantiate(wasm, wasi.getImportObject());
  wasi.initialize(instance);
  if (typeof instance.exports.run !== 'function' || typeof instance.exports.calls !== 'function') {
    throw new Error('missing run or instrumentation export');
  }
  return instance.exports;
}

const modules = await Promise.all(process.argv.slice(2).map(load));
const observations = modules.map(module => {
  const values = inputs.map(([a, b]) => module.run(a, b).toString());
  return { values, specialized_calls: module.calls().toString(), samples: [] };
});
if (modules.length === 2) {
  const expected = observations.map(({ values }) => values.map(BigInt));
  const checkBatch = index => {
    const module = modules[index];
    let actual = 0n;
    let checksum = 0n;
    const start = process.hrtime.bigint();
    for (let i = 0; i < rounds; i++) {
      const [a, b] = inputs[i % inputs.length];
      actual += module.run(a, b);
    }
    const elapsed = process.hrtime.bigint() - start;
    for (let i = 0; i < rounds; i++) checksum += expected[index][i % inputs.length];
    if (actual !== checksum) throw new Error('timed checksum did not match untimed execution');
    return Number(elapsed) / rounds;
  };
  checkBatch(0);
  checkBatch(1);
  for (let sample = 0; sample < 5; sample++) {
    for (const index of [sample % 2, 1 - sample % 2]) {
      observations[index].samples.push(checkBatch(index));
    }
  }
}
process.stdout.write(JSON.stringify(observations));
