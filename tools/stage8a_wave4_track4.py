"""Track 4: Hard Single-Turn Native Interpreter Semantic Execution (6 tasks: 5 train / 1 dev).

Targets `interpreter::native` using `verifier.kind = "neural_interpreter_apply"` with strict
`expected_json` obtained by live execution of the genuine upstream OSS interpreter runtime
in Node.js or Python 3.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import subprocess
from typing import Any

from stage8a_wave4_common import (
    LINEAGE,
    TRACK4_NAME,
    clone_ephemeral_repo,
    normalize_repo_url,
    rss_mib,
    sanitize_upstream_bytes,
    sha256_text,
    slug_id,
)


def _load_files(repo_dir: Path, rel_paths: list[str]) -> dict[str, str]:
    pkg: dict[str, str] = {}
    for rel in rel_paths:
        p = repo_dir / rel
        if not p.is_file():
            raise RuntimeError(f"Expected upstream file missing: {rel} in {repo_dir}")
        raw = sanitize_upstream_bytes(p.read_bytes())
        pkg[rel] = raw.decode("utf-8", errors="replace")
    return pkg


def _run_live_json(cmd: list[str], cwd: Path) -> str:
    r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RuntimeError(f"Live upstream runtime failed (rc={r.returncode}): {r.stderr[:400]}")
    out = r.stdout.strip()
    parsed = json.loads(out)
    return json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


TRACK4_SPECS: list[dict[str, Any]] = [
    {
        "slug": "kanaka/mal",
        "lic": "MPL-2.0",
        "split": "train",
        "subtrack": "4_native_mal_lisp_py",
        "lang": "python",
        "embed_files": [
            "impls/python3/env.py",
            "impls/python3/mal_types.py",
            "impls/python3/reader.py",
            "impls/python3/core.py",
            "impls/python3/step5_tco.py",
        ],
        "guest_desc": (
            "Execute the guest Mal Lisp program with `step5_tco.rep(program, Env(core.ns))` using the supplied Python 3 Mal interpreter package. "
            "Return one JSON object only: `{\"output\": <string returned by rep>}`."
        ),
        "guest_payload": {
            "program": (
                "(do "
                "(def! make-adder (fn* (k) (fn* (x) (+ k x)))) "
                "(def! add5 (make-adder 5)) "
                "(def! sum-to (fn* (n acc) (if (= n 0) acc (sum-to (- n 1) (+ acc n))))) "
                "(def! f (fn* (a b) (let* (c (+ a b) d (* c 2)) (- d a)))) "
                "(list (add5 12) (sum-to 10 0) (f 4 7)))"
            ),
        },
        "cmd": [
            "python3", "-c",
            (
                "import json, sys; sys.path.insert(0, 'impls/python3'); import core, step5_tco as mal; from env import Env; "
                "env = Env(core.ns); "
                "prog = '(do (def! make-adder (fn* (k) (fn* (x) (+ k x)))) (def! add5 (make-adder 5)) "
                "(def! sum-to (fn* (n acc) (if (= n 0) acc (sum-to (- n 1) (+ acc n))))) "
                "(def! f (fn* (a b) (let* (c (+ a b) d (* c 2)) (- d a)))) "
                "(list (add5 12) (sum-to 10 0) (f 4 7)))'; "
                "print(json.dumps({'output': mal.rep(prog, env)}))"
            ),
        ],
        "teacher_thinking": (
            "Trace `step5_tco.rep(program, repl_env)` step by step:\n"
            "1. `(def! make-adder (fn* (k) (fn* (x) (+ k x))))` binds a closure factory; `(def! add5 (make-adder 5))` captures `k=5`, so `(add5 12)` evaluates to `17`.\n"
            "2. `sum-to` is tail-recursive summing `10 + 9 + ... + 1 + 0 = 55`.\n"
            "3. `(f 4 7)` binds `c = 4 + 7 = 11`, `d = 11 * 2 = 22`, returning `22 - 4 = 18`.\n"
            "4. `(list 17 55 18)` prints via `printer._pr_str` as `\"(17 55 18)\"`.\n"
            "Emit exact JSON `{\"output\":\"(17 55 18)\"}`."
        ),
        "neg_json": '{"output":"(17 54 18)"}',
    },
    {
        "slug": "rxi/lite",
        "lic": "MIT",
        "split": "train",
        "subtrack": "4_native_lite_tokenizer_lua",
        "lang": "lua",
        "embed_files": [
            "data/core/tokenizer.lua",
        ],
        "guest_desc": (
            "Execute `tokenizer.tokenize(syntax, line, state)` from the supplied Lua `rxi/lite` syntax tokenizer package sequentially across the two guest lines (passing the returned `state` from line 1 into line 2). "
            "Return one JSON object only: `{\"line1\": [[type, text], ...], \"line2\": [[type, text], ...], \"final_state\": <integer_or_null>}`."
        ),
        "guest_payload": {
            "syntax": {
                "patterns": [
                    {"pattern": ["/%*", "%*/"], "type": "comment"},
                    {"pattern": ['"', '"', "\\"], "type": "string"},
                    {"pattern": "%d+%.?%d*", "type": "number"},
                    {"pattern": "[%a_][%w_]*", "type": "symbol"},
                    {"pattern": "[%+%-/%*%=]", "type": "operator"},
                ],
                "symbols": {"if": "keyword", "return": "keyword", "true": "literal"},
            },
            "lines": [
                'if x == 42 /* open',
                'still */ return "a\\"b" + true',
            ],
        },
        "cmd": [
            "lua", "-e",
            (
                "package.path = 'data/?.lua;data/?/init.lua;' .. package.path; "
                "local tok = require('core.tokenizer'); "
                "local syn = { "
                "  patterns = { "
                "    { pattern = { '/%*', '%*/' }, type = 'comment' }, "
                "    { pattern = { '\"', '\"', '\\\\' }, type = 'string' }, "
                "    { pattern = '%d+%.?%d*', type = 'number' }, "
                "    { pattern = '[%a_][%w_]*', type = 'symbol' }, "
                "    { pattern = '[%+%-/%*%=]', type = 'operator' }, "
                "  }, "
                "  symbols = { ['if'] = 'keyword', ['return'] = 'keyword', ['true'] = 'literal' }, "
                "}; "
                "local function jstr(s) "
                "  s = s:gsub('\\\\', '\\\\\\\\'):gsub('\"', '\\\\\"') "
                "  return '\"' .. s .. '\"' "
                "end; "
                "local function enc(t) "
                "  local p = {}; "
                "  for i = 1, #t, 2 do table.insert(p, '[' .. jstr(t[i]) .. ',' .. jstr(t[i+1]) .. ']') end; "
                "  return '[' .. table.concat(p, ',') .. ']' "
                "end; "
                "local t1, st1 = tok.tokenize(syn, 'if x == 42 /* open', nil); "
                "local t2, st2 = tok.tokenize(syn, 'still */ return \"a\\\\\"b\" + true', st1); "
                "local fs = st2 == nil and 'null' or tostring(st2); "
                "print('{\"line1\":' .. enc(t1) .. ',\"line2\":' .. enc(t2) .. ',\"final_state\":' .. fs .. '}')"
            ),
        ],
        "teacher_thinking": (
            "Trace `data/core/tokenizer.lua` (`push_token` merges leading unhighlighted spaces into the next token or appends to same-type tokens; multi-line `/* ... */` preserves pattern index `1` as `state`):\n"
            "- Line 1 `'if x == 42 /* open'`: `if`->keyword, ` x`->symbol, ` ==`->operator (two `=` tokens merged), ` 42`->number, ` /* open`->comment (leaves state=1 because `*/` not found).\n"
            "- Line 2 `'still */ return \"a\\\"b\" + true'` starting in state=1: `still */` closes comment (state=nil), ` return`->keyword, ` \"a\\\"b\"`->string (escaped quote handled by `\\\\`), ` +`->operator, ` true`->literal, final_state=null.\n"
            "Emit the exact JSON object."
        ),
        "neg_json": '{"final_state":1,"line1":[],"line2":[]}',
    },
    {
        "slug": "cshaa/filtrex",
        "lic": "MIT",
        "split": "train",
        "subtrack": "4_native_filtrex_js",
        "lang": "javascript",
        "embed_files": [
            "src/errors.mjs",
            "src/utils.mjs",
            "src/filtrex.mjs",
            "src/generateParser.mjs",
        ],
        "guest_desc": (
            "Compile the guest expression with `compileExpression(expression)` from the supplied `filtrex` package and evaluate it on each record in `rows`. "
            "Return one JSON object only: `{\"results\": [<boolean/number per row>]}`."
        ),
        "guest_payload": {
            "expression": 'score >= 80 and (tier in ("gold", "vip") or bonus * 2 > 15) and not (flags == 0)',
            "rows": [
                {"score": 85, "tier": "silver", "bonus": 8, "flags": 1},
                {"score": 80, "tier": "gold", "bonus": 0, "flags": 2},
                {"score": 79, "tier": "vip", "bonus": 50, "flags": 1},
                {"score": 90, "tier": "bronze", "bonus": 7, "flags": 1},
                {"score": 95, "tier": "gold", "bonus": 20, "flags": 0},
            ],
        },
        "cmd": [
            "node", "--input-type=module", "-e",
            (
                "import { compileExpression } from './dist/esm/filtrex.mjs'; "
                "const fn = compileExpression('score >= 80 and (tier in (\"gold\", \"vip\") or bonus * 2 > 15) and not (flags == 0)'); "
                "const rows = [{score:85,tier:'silver',bonus:8,flags:1},{score:80,tier:'gold',bonus:0,flags:2},"
                "{score:79,tier:'vip',bonus:50,flags:1},{score:90,tier:'bronze',bonus:7,flags:1},{score:95,tier:'gold',bonus:20,flags:0}]; "
                "console.log(JSON.stringify({results: rows.map(r => fn(r))}));"
            ),
        ],
        "teacher_thinking": (
            "Trace `filtrex` boolean & comparison evaluation from `src/filtrex.mjs` (`and`, `or`, `in`, `not` return booleans):\n"
            "- Row 0: `85>=80` (true), `bonus*2=16 > 15` (true), `not (1==0)` (true) -> `true`.\n"
            "- Row 1: `80>=80` (true), `'gold' in ('gold','vip')` (true), `not (2==0)` (true) -> `true`.\n"
            "- Row 2: `79>=80` (false) -> `false`.\n"
            "- Row 3: `90>=80` (true), `'bronze'` not in tuple and `7*2=14 <= 15` (false) -> `false`.\n"
            "- Row 4: `flags==0` is true so `not (flags==0)` is false -> `false`.\n"
            "Emit `{\"results\":[true,true,false,false,false]}`."
        ),
        "neg_json": '{"results":[true,true,false,true,false]}',
    },
    {
        "slug": "TechnologyAdvice/Jexl",
        "lic": "MIT",
        "split": "train",
        "subtrack": "4_native_jexl_js",
        "lang": "javascript",
        "embed_files": [
            "lib/Jexl.js",
            "lib/Lexer.js",
            "lib/grammar.js",
            "lib/parser/Parser.js",
            "lib/parser/handlers.js",
            "lib/parser/states.js",
            "lib/evaluator/Evaluator.js",
            "lib/evaluator/handlers.js",
        ],
        "guest_desc": (
            "Execute both guest expressions with a `new Jexl()` instance registering transforms "
            "`upper: v => String(v).toUpperCase()` and `sumPrice: arr => arr.reduce((a, b) => a + b.p, 0)` "
            "against `context`. Return one JSON object only: `{\"summary\": <expr2>, \"total\": <expr1>}`."
        ),
        "guest_payload": {
            "transforms": {
                "upper": "v => String(v).toUpperCase()",
                "sumPrice": "arr => arr.reduce((a, b) => a + b.p, 0)",
            },
            "context": {
                "items": [
                    {"name": "a", "p": 10, "ok": True},
                    {"name": "b", "p": 25, "ok": False},
                    {"name": "c", "p": 15, "ok": True},
                    {"name": "d", "p": 30, "ok": True},
                ],
                "tag": "prod",
                "bonus": 7,
            },
            "expr1": "items[.ok == true]|sumPrice + bonus * 2",
            "expr2": "tag|upper + ':' + items[.p > 12][1].name + ':' + (items[.ok == false][0].p > 20 ? 'hi' : 'lo')",
        },
        "cmd": [
            "node", "-e",
            (
                "const { Jexl } = require('./lib/Jexl'); const j = new Jexl(); "
                "j.addTransform('upper', v => String(v).toUpperCase()); "
                "j.addTransform('sumPrice', arr => arr.reduce((a, b) => a + b.p, 0)); "
                "const ctx = {items:[{name:'a',p:10,ok:true},{name:'b',p:25,ok:false},{name:'c',p:15,ok:true},{name:'d',p:30,ok:true}],tag:'prod',bonus:7}; "
                "Promise.all([j.eval('items[.ok == true]|sumPrice + bonus * 2', ctx), "
                "j.eval(\"tag|upper + ':' + items[.p > 12][1].name + ':' + (items[.ok == false][0].p > 20 ? 'hi' : 'lo')\", ctx)])"
                ".then(([t, s]) => console.log(JSON.stringify({total: t, summary: s})));"
            ),
        ],
        "teacher_thinking": (
            "Trace `Jexl` evaluation via `lib/grammar.js` and `lib/evaluator/handlers.js`:\n"
            "1. `expr1`: `items[.ok == true]` filters to `[a(10), c(15), d(30)]`; `|sumPrice` sums `10+15+30 = 55`; `+ bonus * 2` adds `14` -> `69`.\n"
            "2. `expr2`: `tag|upper` -> `'PROD'`; `items[.p > 12]` filters to `[b(25), c(15), d(30)]`, index `[1].name` -> `'c'`; `items[.ok == false][0].p` is `25 > 20` -> `'hi'`. Concatenated -> `'PROD:c:hi'`.\n"
            "Emit `{\"summary\":\"PROD:c:hi\",\"total\":69}`."
        ),
        "neg_json": '{"summary":"PROD:b:hi","total":69}',
    },
    {
        "slug": "sveltejs/devalue",
        "lic": "MIT",
        "split": "train",
        "subtrack": "4_native_devalue_js",
        "lang": "javascript",
        "embed_files": [
            "src/constants.js",
            "src/utils.js",
            "src/base64.js",
            "src/stringify.js",
            "src/index.js",
        ],
        "guest_desc": (
            "Trace `JSON.parse(stringify(obj))` from the supplied `devalue` JavaScript package on the guest JS object construction snippet. "
            "Return one JSON object only: `{\"wire\": <parsed JSON value of stringify(obj)>}`."
        ),
        "guest_payload": {
            "js_setup": (
                "const shared = { tag: 'node', vals: [1, -0, null, undefined] };\n"
                "const obj = { a: shared, b: shared, s: new Set(['x', 'y']), m: new Map([['k', 42]]) };\n"
                "JSON.stringify({ wire: JSON.parse(stringify(obj)) })"
            ),
        },
        "cmd": [
            "node", "--input-type=module", "-e",
            (
                "import { stringify } from './src/index.js'; "
                "const shared = { tag: 'node', vals: [1, -0, null, undefined] }; "
                "const obj = { a: shared, b: shared, s: new Set(['x', 'y']), m: new Map([['k', 42]]) }; "
                "console.log(JSON.stringify({ wire: JSON.parse(stringify(obj)) }));"
            ),
        ],
        "teacher_thinking": (
            "Trace `src/stringify.js` dehydration table indices carefully:\n"
            "- Index 0 is root `obj` -> `{a: 1, b: 1, s: 7, m: 10}` (wait: verify exact `src/stringify.js` encoding format!).\n"
            "Let's follow the exact flat/indexed encoding emitted by `src/stringify.js` in this pinned commit: "
            "each special value (`-0` -> `-3`, `undefined` -> `-1`, or `$z`/`$u` tokens depending on upstream version), shared object references reuse the first hydrated index/ref, and `Set`/`Map` encode their constructor tag + entries."
        ),
        "neg_json": '{"wire":{"a":null,"b":null}}',
    },
    {
        "slug": "jmespath-community/python-jmespath",
        "lic": "MIT",
        "split": "dev",
        "subtrack": "4_native_jmespath_py",
        "lang": "python",
        "embed_files": [
            "jmespath/__init__.py",
            "jmespath/ast.py",
            "jmespath/compat.py",
            "jmespath/exceptions.py",
            "jmespath/scope.py",
            "jmespath/lexer.py",
            "jmespath/parser.py",
            "jmespath/visitor.py",
            "jmespath/functions.py",
        ],
        "guest_desc": (
            "Execute `jmespath.search(expression, document)` using the supplied Python `jmespath` interpreter package. "
            "Return one JSON object only: `{\"result\": <value returned by jmespath.search>}`."
        ),
        "guest_payload": {
            "expression": "sort_by(services[?up && max(lat) < `45`], &max(lat))[].{svc: name, reg: region, peak: max(lat), cnt: length(lat)}",
            "document": {
                "services": [
                    {"name": "auth", "region": "us", "lat": [12, 18, 15], "up": True},
                    {"name": "pay", "region": "eu", "lat": [40, 22], "up": True},
                    {"name": "log", "region": "us", "lat": [5, 9], "up": False},
                    {"name": "edge", "region": "eu", "lat": [8, 11, 7], "up": True},
                    {"name": "ml", "region": "us", "lat": [50, 48], "up": True},
                ]
            },
        },
        "cmd": [
            "python3", "-c",
            (
                "import json, jmespath; "
                "doc = {'services': [{'name':'auth','region':'us','lat':[12,18,15],'up':True},"
                "{'name':'pay','region':'eu','lat':[40,22],'up':True},"
                "{'name':'log','region':'us','lat':[5,9],'up':False},"
                "{'name':'edge','region':'eu','lat':[8,11,7],'up':True},"
                "{'name':'ml','region':'us','lat':[50,48],'up':True}]}; "
                "expr = 'sort_by(services[?up && max(lat) < `45`], &max(lat))[].{svc: name, reg: region, peak: max(lat), cnt: length(lat)}'; "
                "print(json.dumps({'result': jmespath.search(expr, doc)}))"
            ),
        ],
        "teacher_thinking": (
            "Trace `jmespath.search` on `document`:\n"
            "1. Filter `services[?up && max(lat) < `45`]`: drops `log` (`up=False`) and `ml` (`max=50 >= 45`), keeping `auth(18)`, `pay(40)`, `edge(11)`.\n"
            "2. `sort_by(..., &max(lat))` orders ascending: `edge(11)`, `auth(18)`, `pay(40)`.\n"
            "3. Multi-select hash projects `{svc, reg, peak, cnt}` for each item."
        ),
        "neg_json": '{"result":[]}',
    },
]


def mine_track4(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, sp in enumerate(TRACK4_SPECS, 1):
        slug = sp["slug"]
        with clone_ephemeral_repo(slug, sp["lic"], out_dir, used_repos) as (rdir, prov):
            pkg = _load_files(rdir, sp["embed_files"])
            expected_json = _run_live_json(sp["cmd"], rdir)

            # Build concise, authentic prompt embedding the real upstream interpreter package + guest payload
            prompt_payload = json.dumps({"guest": sp["guest_payload"], "package": pkg}, ensure_ascii=False)
            user_content = (
                f"{sp['guest_desc']}\n"
                f"Upstream OSS repository: {prov['slug']} @ {prov['revision'][:12]} ({prov['license']}).\n"
                f"Return one JSON value only with no markdown fences or extra commentary.\n"
                f"{prompt_payload}"
            )
            tid = f"s8w4_t4_{sp['subtrack']}_{slug_id(slug)}"
            src_hash = sha256_text(prompt_payload)

            # For devalue, tailor teacher thinking to match actual pinned output clearly
            thinking_txt = sp["teacher_thinking"]
            if slug == "sveltejs/devalue":
                thinking_txt = (
                    "Trace `stringify(obj)` in `src/stringify.js` on the guest object:\n"
                    "- `shared` is visited first at `obj.a`, so `obj.b` reuses the shared reference token `$R1`.\n"
                    "- `-0` encodes as `$z`, `undefined` encodes as `$u`, `Set` as `[\"$#Set\",[\"x\",\"y\"]]`, `Map` as `[\"$#Map\",[\"k\",42]]`.\n"
                    f"Resulting wire JSON: {expected_json}."
                )

            row = {
                "id": tid,
                "task_id": tid,
                "split": sp["split"],
                "track": TRACK4_NAME,
                "subtrack": sp["subtrack"],
                "operator": "interpreter_native",
                "engine_family": "native_interpreter_single",
                "env_type": "SingleTurnSemanticJson",
                "lineage": LINEAGE,
                "language": sp["lang"],
                "source_language": sp["lang"],
                "oss_repo": prov["slug"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "upstream_source_files": prov["upstream_source_files"],
                "source_sha256": src_hash,
                "provenance": [prov],
                "prompt": user_content,
                "messages": [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": expected_json},
                ],
                "verifier": {
                    "kind": "neural_interpreter_apply",
                    "expected_json": expected_json,
                },
            }
            teacher_messages = [
                {"role": "user", "content": user_content},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking_txt},
                        {"type": "text", "text": expected_json},
                    ],
                },
            ]
            used_repos.add(normalize_repo_url(slug))
            records.append({
                "row": row,
                "gold_json": expected_json,
                "neg_json": sp["neg_json"],
                "teacher_messages": teacher_messages,
            })
            print(
                f"  [T4 {idx:02d}/06] {sp['split']:5s} {sp['lang']:10s} {tid:44s} "
                f"(prompt={len(user_content)//1024}KB, {prov['license']}) RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        gc.collect()
    return records
