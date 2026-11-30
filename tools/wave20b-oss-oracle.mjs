#!/usr/bin/env node
/**
 * Real-world OSS execution oracle for Wave 20B (12 brand-new disjoint JS/TS multi-file repos).
 *
 * Reads JSON from stdin (1 cloned repo at a time for strict disk hygiene):
 *   { "repoDir": "/tmp/wave20-oss/<slug>", "repoKey": "<owner>__<repo>", "calls": [ { "p1": ..., "p2": ... }, ... ] }
 * Executes the REAL OSS modules directly via TypeScript transpilation / CJS loader
 * and writes JSON results to stdout.
 */
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import ts from 'typescript';

const nodeRequire = createRequire(import.meta.url);
globalThis.__DEV__ = false;

function makeLoader() {
  const cache = new Map();
  function resolveFile(baseDir, spec) {
    const raw = path.resolve(baseDir, spec);
    const noJs = raw.endsWith('.js') ? raw.slice(0, -3) : raw;
    const cands = [
      raw,
      raw + '.ts',
      raw + '.js',
      noJs + '.ts',
      noJs + '.js',
      path.join(raw, 'index.ts'),
      path.join(raw, 'index.js'),
      path.join(noJs, 'index.ts'),
      path.join(noJs, 'index.js'),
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
      }).outputText.replace(/Object\.defineProperty\(exports,/g, 'globalThis.Object.defineProperty(exports,');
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

function runRepoOracle(load, repoDir, repoKey, call) {
  const { p1, p2 } = call;
  const itemsSum = p1.items.reduce((a, b) => a + b * p1.weight, 0);

  switch (repoKey) {
    case 'gcanti__fp-ts': {
      const E = load(path.join(repoDir, 'src'), './Either.ts');
      const O = load(path.join(repoDir, 'src'), './Option.ts');
      const F = load(path.join(repoDir, 'src'), './function.ts');
      const res1 = F.pipe(
        E.right(itemsSum),
        E.map((n) => n + p1.items.length * 17),
        E.chain((n) => (n > 0 ? E.right(n + p1.weight * 9) : E.left('neg'))),
      );
      const opt1 = F.pipe(
        O.fromNullable(p1.region),
        O.map((r) => `${r}:${p1.id}`),
        O.getOrElse(() => 'none'),
      );
      const metric1 = E.isRight(res1) ? res1.right : itemsSum;
      const res2 = F.pipe(
        E.right(p2.finalScore),
        E.map((s) => `${p2.verdict}:${p2.routeMode}:${s}`),
      );
      return {
        ossP1Tag: `fpts:opt=${opt1}:right=${E.isRight(res1)}`,
        ossP1Metric: metric1,
        ossP2Digest: `fpts2:${E.isRight(res2) ? res2.right : 'err'}`,
      };
    }

    case 'uuidjs__uuid': {
      const v5Mod = load(path.join(repoDir, 'src'), './v5.ts');
      const valMod = load(path.join(repoDir, 'src'), './validate.ts');
      const verMod = load(path.join(repoDir, 'src'), './version.ts');
      const parseMod = load(path.join(repoDir, 'src'), './parse.ts');
      const v5 = v5Mod.default || v5Mod;
      const validate = valMod.default || valMod;
      const version = verMod.default || verMod;
      const parse = parseMod.default || parseMod;
      const NS = '6ba7b810-9dad-11d1-80b4-00c04fd430c8';
      const u1 = v5(`${p1.id}:${p1.region}:${p1.items.join(',')}`, NS);
      const bytes1 = parse(u1);
      const ok1 = validate(u1);
      const ver1 = version(u1);
      const metric1 = itemsSum + bytes1[0] + bytes1[1] + ver1 * 11;
      const u2 = v5(`${p2.verdict}:${p2.routeMode}:${p2.finalScore}`, NS);
      return {
        ossP1Tag: `uuid:v${ver1}:ok=${ok1}:${u1.slice(0, 13)}`,
        ossP1Metric: metric1,
        ossP2Digest: `uuid2:${p2.verdict}:${u2.slice(0, 13)}`,
      };
    }

    case 'jakubroztocil__rrule': {
      const rruleMod = load(path.join(repoDir, 'src'), './rrule.ts');
      const RRule = rruleMod.RRule || rruleMod.default;
      const rule = new RRule({
        freq: RRule.DAILY,
        interval: Math.max(1, p1.weight),
        count: 4 + (p1.items[0] % 3),
        dtstart: new Date(Date.UTC(2025, 0, 1 + (p1.items[1] % 10), 9, 0, 0)),
      });
      const dates = rule.all();
      const daySum = dates.reduce((s, d) => s + d.getUTCDate(), 0);
      const metric1 = itemsSum + daySum * 3;
      const rule2 = new RRule({
        freq: RRule.WEEKLY,
        count: p2.verdict === 'approved' ? 3 : 2,
        dtstart: new Date(Date.UTC(2025, 5, 1 + (Math.abs(p2.finalScore) % 15), 12, 0, 0)),
      });
      const d2 = rule2.all();
      return {
        ossP1Tag: `rrule:n=${dates.length}:dsum=${daySum}`,
        ossP1Metric: metric1,
        ossP2Digest: `rrule2:${p2.verdict}:n=${d2.length}:last=${d2[d2.length - 1].toISOString().slice(0, 10)}`,
      };
    }

    case 'dagrejs__graphlib': {
      const gMod = load(path.join(repoDir, 'lib'), './graph.ts');
      const dijkMod = load(path.join(repoDir, 'lib/alg'), './dijkstra.ts');
      const topMod = load(path.join(repoDir, 'lib/alg'), './topsort.ts');
      const Graph = gMod.Graph || gMod.default;
      const dijkstra = dijkMod.dijkstra || dijkMod.default;
      const topsort = topMod.topsort || topMod.default;
      const g = new Graph({ directed: true });
      g.setEdge('src', 'mid', p1.items[0]);
      g.setEdge('mid', 'sink', p1.items[1]);
      g.setEdge('src', 'sink', p1.items[0] + p1.items[1] + p1.items[2]);
      const paths = dijkstra(g, 'src', (e) => g.edge(e));
      const order = topsort(g);
      const distSink = paths.sink.distance;
      const metric1 = itemsSum + distSink;
      const g2 = new Graph({ directed: true });
      g2.setEdge('a', 'b', Math.max(1, p2.finalScore % 97));
      g2.setEdge('b', 'c', Math.max(1, p2.nextSeq));
      const p2d = dijkstra(g2, 'a', (e) => g2.edge(e));
      return {
        ossP1Tag: `graph:order=${order.join('>')}:dist=${distSink}`,
        ossP1Metric: metric1,
        ossP2Digest: `graph2:${p2.verdict}:d=${p2d.c.distance}`,
      };
    }

    case 'mobxjs__mobx': {
      const mobx = load(path.join(repoDir, 'packages/mobx/src'), './mobx.ts');
      const box = mobx.observable({ count: p1.items[0] + p1.items[1], factor: p1.weight, tag: p1.region });
      const derived = mobx.computed(() => box.count * box.factor + p1.items[2]);
      const v1 = derived.get();
      mobx.runInAction(() => { box.count += 4; });
      const v2 = derived.get();
      const metric1 = v1 + v2;
      const b2 = mobx.observable({ score: p2.finalScore, verdict: p2.verdict, mode: p2.routeMode });
      const d2 = mobx.computed(() => `${b2.verdict}:${b2.mode}:${b2.score}`);
      return {
        ossP1Tag: `mobx:v1=${v1}:v2=${v2}:reg=${box.tag}`,
        ossP1Metric: metric1,
        ossP2Digest: `mobx2:${d2.get()}`,
      };
    }

    case 'caolan__async': {
      const mapMod = load(path.join(repoDir, 'lib'), './mapValues.js');
      const onlyOnceMod = load(path.join(repoDir, 'lib/internal'), './onlyOnce.js');
      const mapValues = mapMod.default || mapMod;
      const onlyOnce = onlyOnceMod.default || onlyOnceMod;
      const inputObj = { a: p1.items[0], b: p1.items[1], c: p1.items[2] };
      let mapped = null;
      mapValues(inputObj, (val, key, cb) => cb(null, val * p1.weight + key.charCodeAt(0) % 10), (err, res) => {
        if (err) throw err;
        mapped = res;
      });
      let onceCount = 0;
      const fn = onlyOnce(() => { onceCount += 1; });
      fn();
      const totalMapped = mapped.a + mapped.b + mapped.c;
      const metric1 = totalMapped + onceCount * 17;
      let res2 = null;
      mapValues({ score: p2.finalScore, seq: p2.nextSeq }, (v, _k, cb) => cb(null, v + 1), (err, r) => {
        if (err) throw err;
        res2 = r;
      });
      return {
        ossP1Tag: `async:sum=${totalMapped}:once=${onceCount}`,
        ossP1Metric: metric1,
        ossP2Digest: `async2:${p2.verdict}:s=${res2.score}:q=${res2.seq}`,
      };
    }

    case 'honojs__hono': {
      const urlMod = load(path.join(repoDir, 'src/utils'), './url.ts');
      const cookieMod = load(path.join(repoDir, 'src/utils'), './cookie.ts');
      const parsedPath = urlMod.mergePath('/api/v1', p1.region, p1.id);
      const qs = urlMod.getQueryParam(`https://${p1.region}.svc.test${parsedPath}?w=${p1.weight}&n=${p1.items.length}`, 'w');
      const serialized = cookieMod.serialize('sid', `${p1.id}_${p1.weight}`, { path: '/', httpOnly: true });
      const metric1 = itemsSum + parsedPath.length * 3 + serialized.length;
      const ck2 = cookieMod.serialize('verdict', `${p2.verdict}_${p2.finalScore}`, { path: '/' });
      return {
        ossP1Tag: `hono:path=${parsedPath}:w=${qs}`,
        ossP1Metric: metric1,
        ossP2Digest: `hono2:${p2.verdict}:ckLen=${ck2.length}`,
      };
    }

    case 'pmndrs__jotai': {
      const atomMod = load(path.join(repoDir, 'src/vanilla'), './atom.ts');
      const storeMod = load(path.join(repoDir, 'src/vanilla'), './store.ts');
      const store = storeMod.createStore();
      const baseAtom = atomMod.atom(p1.items[0] + p1.items[1]);
      const multAtom = atomMod.atom((get) => get(baseAtom) * p1.weight + p1.items[2]);
      const v1 = store.get(multAtom);
      store.set(baseAtom, p1.items[0] + p1.items[1] + 5);
      const v1After = store.get(multAtom);
      const metric1 = v1 + v1After;
      const s2 = storeMod.createStore();
      const scoreAtom = atomMod.atom(p2.finalScore);
      const badgeAtom = atomMod.atom((get) => `${p2.verdict}:${get(scoreAtom)}:${p2.routeMode}`);
      return {
        ossP1Tag: `jotai:v1=${v1}:v2=${v1After}`,
        ossP1Metric: metric1,
        ossP2Digest: `jotai2:${s2.get(badgeAtom)}`,
      };
    }

    case 'gvergnaud__ts-pattern': {
      const patMod = load(path.join(repoDir, 'src'), './index.ts');
      const { match, P } = patMod;
      const tier = match({ w: p1.weight, head: p1.items[0], reg: p1.region })
        .with({ w: P.when((w) => w >= 2), reg: 'us-east' }, ({ head }) => `prime:${head * 2}`)
        .with({ reg: 'eu-west' }, ({ head, w }) => `euro:${head + w * 10}`)
        .otherwise(({ head }) => `base:${head}`);
      const metric1 = itemsSum + tier.length * 13;
      const badge = match({ verdict: p2.verdict, mode: p2.routeMode })
        .with({ verdict: 'approved', mode: 'escalated' }, () => `fast-pass:${p2.finalScore}`)
        .with({ verdict: 'approved' }, () => `std-pass:${p2.finalScore}`)
        .otherwise(() => `hold:${p2.finalScore}`);
      return {
        ossP1Tag: `tspat:${tier}`,
        ossP1Metric: metric1,
        ossP2Digest: `tspat2:${badge}`,
      };
    }

    case 'toss__es-toolkit': {
      const chunkMod = load(path.join(repoDir, 'src/array'), './chunk.ts');
      const sumByMod = load(path.join(repoDir, 'src/math'), './sumBy.ts');
      const camelMod = load(path.join(repoDir, 'src/string'), './camelCase.ts');
      const chunks = chunkMod.chunk(p1.items, 2);
      const weighted = sumByMod.sumBy(p1.items, (x) => x * p1.weight);
      const camel = camelMod.camelCase(`${p1.region}_${p1.id}`);
      const metric1 = weighted + chunks.length * 19 + camel.length;
      const tag2 = camelMod.camelCase(`${p2.verdict}_${p2.routeMode}`);
      return {
        ossP1Tag: `estk:chunks=${chunks.length}:camel=${camel}`,
        ossP1Metric: metric1,
        ossP2Digest: `estk2:${tag2}:${p2.finalScore}`,
      };
    }

    case 'unjs__consola': {
      const strMod = load(path.join(repoDir, 'src/utils'), './string.ts');
      const treeMod = load(path.join(repoDir, 'src/utils'), './tree.ts');
      const stripped = strMod.stripAnsi(`\x1b[32m${p1.id}\x1b[0m:${p1.region}:w=${p1.weight}`);
      const tree = treeMod.formatTree([
        { text: p1.id, children: [p1.region, `w=${p1.weight}`, `n=${p1.items.length}`] },
      ]);
      const lines = tree.trim().split('\n').length;
      const metric1 = itemsSum + stripped.length * 4 + lines * 19;
      const tree2 = treeMod.formatTree([{ text: p2.verdict, children: [p2.routeMode, String(p2.finalScore)] }]);
      return {
        ossP1Tag: `consola:s=${stripped}:lines=${lines}`,
        ossP1Metric: metric1,
        ossP2Digest: `cns2:${p2.verdict}:tlen=${tree2.length}:${p2.finalScore}`,
      };
    }

    case 'pelotom__runtypes': {
      const RT = load(path.join(repoDir, 'src'), './index.ts');
      const BatchSchema = RT.Object({
        id: RT.String,
        region: RT.String,
        weight: RT.Number,
        items: RT.Array(RT.Number),
      });
      const checked = BatchSchema.check({
        id: p1.id,
        region: p1.region,
        weight: p1.weight,
        items: p1.items,
      });
      const metric1 = itemsSum + checked.id.length * 5 + checked.items.length * 13;
      const VerdictSchema = RT.Object({
        verdict: RT.Union(RT.Literal('approved'), RT.Literal('queued')),
        mode: RT.String,
        score: RT.Number,
      });
      const c2 = VerdictSchema.check({ verdict: p2.verdict, mode: p2.routeMode, score: p2.finalScore });
      return {
        ossP1Tag: `rt:ok:${checked.region}:n=${checked.items.length}`,
        ossP1Metric: metric1,
        ossP2Digest: `rt2:${c2.verdict}:${c2.mode}:${c2.score}`,
      };
    }

    default:
      throw new Error(`Unknown Wave 20B JS/TS repoKey: ${repoKey}`);
  }
}

const rawInput = fs.readFileSync(0, 'utf8');
const req = JSON.parse(rawInput);
const load = makeLoader();
const results = req.calls.map((c) => runRepoOracle(load, req.repoDir, req.repoKey, c));
process.stdout.write(JSON.stringify({ ok: true, results }) + '\n');
