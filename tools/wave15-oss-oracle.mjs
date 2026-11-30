#!/usr/bin/env node
/**
 * Real-world OSS execution oracle for Wave 15 Track A (9 brand-new JS/TS multi-file repos).
 *
 * Reads JSON from stdin:
 *   { "repoRoot": "/tmp/wave15-oss/js", "calls": [ { "repoKey": ..., "p1": ..., "p2": ... }, ... ] }
 * Executes the REAL OSS modules directly via TypeScript transpilation / VM / CJS loader
 * and writes JSON results to stdout.
 */
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import vm from 'node:vm';
import ts from 'typescript';

const nodeRequire = createRequire(import.meta.url);

function makeLoader() {
  const cache = new Map();
  function resolveFile(baseDir, spec) {
    const raw = path.resolve(baseDir, spec);
    const cands = [
      raw,
      raw + '.ts',
      raw + '.js',
      raw.replace(/\.js$/, '.ts'),
      path.join(raw, 'index.ts'),
      path.join(raw, 'index.js'),
    ];
    for (const c of cands) {
      if (fs.existsSync(c) && fs.statSync(c).isFile()) return c;
    }
    throw new Error(`Cannot resolve ${spec} from ${baseDir}`);
  }
  return function load(rootDir, entryRel) {
    function inner(absPath) {
      if (cache.has(absPath)) return cache.get(absPath).exports;
      const src = fs.readFileSync(absPath, 'utf8');
      const js = ts.transpileModule(src, {
        fileName: absPath,
        compilerOptions: {
          module: ts.ModuleKind.CommonJS,
          target: ts.ScriptTarget.ES2022,
          esModuleInterop: true,
          allowJs: true,
        },
      }).outputText;
      const mod = { exports: {} };
      cache.set(absPath, mod);
      const dir = path.dirname(absPath);
      const localRequire = (spec) => {
        if (spec.startsWith('.') || spec.startsWith('/')) return inner(resolveFile(dir, spec));
        return nodeRequire(spec);
      };
      const fn = new Function('exports', 'require', 'module', '__filename', '__dirname', js);
      fn(mod.exports, localRequire, mod, absPath, dir);
      return mod.exports;
    }
    return inner(resolveFile(rootDir, entryRel));
  };
}

let cryptoJsCtx = null;
function getCryptoJS(repoRoot) {
  if (cryptoJsCtx) return cryptoJsCtx.CryptoJS;
  const ctx = vm.createContext({
    Math, Object, Array, String, Number, Date, RegExp, Error, Uint8Array, Int32Array, Uint32Array,
  });
  new vm.Script(fs.readFileSync(`${repoRoot}/brix__crypto-js/src/core.js`, 'utf8')).runInContext(ctx);
  new vm.Script(fs.readFileSync(`${repoRoot}/brix__crypto-js/src/sha256.js`, 'utf8')).runInContext(ctx);
  new vm.Script(fs.readFileSync(`${repoRoot}/brix__crypto-js/src/hmac.js`, 'utf8')).runInContext(ctx);
  cryptoJsCtx = ctx;
  return ctx.CryptoJS;
}

function runRepoOracle(load, repoRoot, call) {
  const { repoKey, p1, p2 } = call;
  switch (repoKey) {
    case 'brix__crypto-js': {
      const C = getCryptoJS(repoRoot);
      const h1 = C.SHA256(`${p1.id}:${p1.items.join(',')}:${p1.weight}`).toString();
      const metric1 = parseInt(h1.slice(0, 3), 16) + p1.items.reduce((a, b) => a + b, 0) * p1.weight;
      const h2 = C.HmacSHA256(`${p2.verdict}:${p2.finalScore}:${p2.routeMode}`, 'wave15-key').toString();
      return {
        ossP1Tag: `cryptojs:sha=${h1.slice(0, 10)}`,
        ossP1Metric: metric1,
        ossP2Digest: `hmac:${p2.verdict}:${h2.slice(0, 10)}`,
      };
    }
    case 'hapijs__hoek': {
      const H = load(`${repoRoot}/hapijs__hoek/src`, './index.ts');
      const merged = H.merge({ id: p1.id, cfg: { weight: p1.weight, region: 'base' } }, { cfg: { region: p1.region, count: p1.items.length } });
      const reached = H.reach(merged, 'cfg.weight');
      const common = H.intersect(p1.items, [p1.items[0], p1.items[1], 999]);
      const metric1 = p1.items.reduce((a, b) => a + b * reached, 0) + common.length * 17;
      const merged2 = H.applyToDefaults({ mode: 'standard', score: 0 }, { mode: p2.routeMode, score: p2.finalScore });
      return {
        ossP1Tag: `hoek:reg=${H.reach(merged, 'cfg.region')}:inter=${common.length}`,
        ossP1Metric: metric1,
        ossP2Digest: `hoek2:${p2.verdict}:${merged2.mode}:${merged2.score}`,
      };
    }
    case 'estools__esutils': {
      const U = load(`${repoRoot}/estools__esutils/lib`, './utils.js');
      const kwCount = ['yield', 'await', 'let', p1.region.replace('-', '')].filter((w) => U.keyword.isKeywordES6(w, true)).length;
      const idOk = U.code.isIdentifierStartES6(p1.id.charCodeAt(0)) ? 1 : 0;
      const metric1 = p1.items.reduce((a, b) => a + b * p1.weight, 0) + kwCount * 29 + idOk * 13;
      const isRes = U.keyword.isRestrictedWord(p2.verdict === 'approved' ? 'eval' : 'score');
      return {
        ossP1Tag: `esutils:kw=${kwCount}:idStart=${idOk}`,
        ossP1Metric: metric1,
        ossP2Digest: `esutils2:${p2.verdict}:restricted=${isRes}:${p2.finalScore}`,
      };
    }
    case 'indutny__bn.js': {
      const BN = load(`${repoRoot}/indutny__bn.js/lib`, './bn.js');
      let acc = new BN(0);
      for (const x of p1.items) acc = acc.add(new BN(x).mul(new BN(p1.weight)));
      const modVal = acc.mod(new BN(997)).toNumber();
      const metric1 = acc.toNumber() + modVal;
      const sq = new BN(Math.max(1, p2.finalScore)).pow(new BN(2)).mod(new BN(10007)).toString(16);
      return {
        ossP1Tag: `bn:hex=${acc.toString(16)}:mod=${modVal}`,
        ossP1Metric: metric1,
        ossP2Digest: `bn2:${p2.verdict}:sq=${sq}`,
      };
    }
    case 'd3__d3-chord': {
      const chord = load(`${repoRoot}/d3__d3-chord/src`, './chord.js').default;
      const [a, b, c] = p1.items;
      const mat = [[a, b, c], [b, c, a], [c, a, b]];
      const chords = chord().padAngle(0.05)(mat);
      const grpSum = chords.groups.reduce((s, g) => s + Math.round(g.endAngle * 100), 0);
      const metric1 = grpSum + p1.weight * 31;
      const chords2 = chord()([[Math.max(1, p2.finalScore), Math.max(1, p2.threshold)], [10, Math.max(1, p2.nextSeq)]]);
      return {
        ossP1Tag: `chord:n=${chords.length}:gsum=${grpSum}`,
        ossP1Metric: metric1,
        ossP2Digest: `chord2:${p2.verdict}:cnt=${chords2.length}:a0=${Math.round(chords2.groups[0].endAngle * 100)}`,
      };
    }
    case 'd3__d3-force': {
      const forceX = load(`${repoRoot}/d3__d3-force/src`, './x.js').default;
      const forceY = load(`${repoRoot}/d3__d3-force/src`, './y.js').default;
      const nodes = p1.items.map((v, i) => ({ x: v, y: v + i * 5, vx: 0, vy: 0 }));
      const fx = forceX(p1.weight * 20).strength(0.5);
      const fy = forceY(10).strength(0.25);
      fx.initialize(nodes);
      fy.initialize(nodes);
      fx(1);
      fy(1);
      const vxSum = nodes.reduce((s, n) => s + Math.round(Math.abs(n.vx) * 10), 0);
      const metric1 = vxSum + p1.items.reduce((a, b) => a + b * p1.weight, 0);
      const n2 = [{ x: p2.finalScore, vx: 0 }];
      const fx2 = forceX(p2.threshold).strength(0.5);
      fx2.initialize(n2);
      fx2(1);
      return {
        ossP1Tag: `force:vxSum=${vxSum}:n=${nodes.length}`,
        ossP1Metric: metric1,
        ossP2Digest: `force2:${p2.verdict}:dvx=${Math.round(n2[0].vx * 10)}`,
      };
    }
    case 'mixmark-io__turndown': {
      const U = load(`${repoRoot}/mixmark-io__turndown/src`, './utilities.js');
      const heading = U.repeat('#', Math.min(6, Math.max(1, p1.weight))) + ' ' + U.trimNewlines(`\n\n${p1.id}-${p1.region}\n`);
      const metric1 = heading.length * 11 + p1.items.reduce((a, b) => a + b * p1.weight, 0);
      const badge = U.repeat('*', p2.verdict === 'approved' ? 2 : 1) + `${p2.verdict}:${p2.finalScore}` + U.repeat('*', p2.verdict === 'approved' ? 2 : 1);
      return {
        ossP1Tag: `turndown:hdr=${heading}`,
        ossP1Metric: metric1,
        ossP2Digest: `td2:${badge}`,
      };
    }
    case 'peggyjs__peggy': {
      const P = load(`${repoRoot}/peggyjs__peggy/lib`, './parser.js');
      const grammar = `start = "${p1.region}" / "${p1.id}"\nitem = [0-9]+`;
      const ast = P.parse(grammar);
      const ruleNames = ast.rules.map((r) => r.name).join(',');
      const metric1 = ast.rules.length * 50 + p1.items.reduce((a, b) => a + b * p1.weight, 0);
      const ast2 = P.parse(`verdict = "${p2.verdict}"\nmode = "${p2.routeMode}"`);
      return {
        ossP1Tag: `peggy:rules=${ruleNames}:n=${ast.rules.length}`,
        ossP1Metric: metric1,
        ossP2Digest: `peggy2:${p2.verdict}:rules=${ast2.rules.length}:${p2.finalScore}`,
      };
    }
    case 'isaacs__minimatch': {
      const esc = load(`${repoRoot}/isaacs__minimatch/src`, './escape.ts');
      const unesc = load(`${repoRoot}/isaacs__minimatch/src`, './unescape.ts');
      const rawPat = `pkg/${p1.region}/[${p1.id}]*.ts`;
      const escaped = esc.escape(rawPat);
      const roundtrip = unesc.unescape(escaped);
      const metric1 = escaped.length * 7 + p1.items.reduce((a, b) => a + b * p1.weight, 0);
      const esc2 = esc.escape(`${p2.verdict}?${p2.routeMode}*${p2.finalScore}`);
      return {
        ossP1Tag: `minimatch:escLen=${escaped.length}:rt=${roundtrip === rawPat}`,
        ossP1Metric: metric1,
        ossP2Digest: `mm2:${p2.verdict}:len=${esc2.length}:${p2.finalScore}`,
      };
    }
    default:
      throw new Error(`Unknown repoKey: ${repoKey}`);
  }
}

const rawInput = fs.readFileSync(0, 'utf8');
const req = JSON.parse(rawInput);
const load = makeLoader();
const results = req.calls.map((c) => runRepoOracle(load, req.repoRoot, c));
process.stdout.write(JSON.stringify({ ok: true, results }) + '\n');
