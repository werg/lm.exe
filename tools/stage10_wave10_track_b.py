"""Track 10B — 14 Mega-Repo (50-110+ Real OSS Files, Chained 2-3 Window `context.handover`)
Refactoring, Cross-Language Porting & Futamura F2/F3 Self-Specialization Tasks (10 train / 4 dev).

Runtime: `TransformRepoEnv` (`vloop_train.jsonl`: 10, `vloop_dev.jsonl`: 4).
Composition:
  - 5 Mega-Repo Multi-Module Refactoring (4 train / 1 dev):
      10B-01 (train, Python): `tiangolo/fastapi`   — Route/Dependency Graph & Request Validator Refactoring
      10B-02 (train, JS):     `colinhacks/zod`     — Composable Schema AST & Path-Diagnostic Refactoring
      10B-03 (train, Go):     `uber-go/zap`        — Structured Field Encoder, Sampler & Level-Router Refactoring
      10B-04 (train, Rust):   `petgraph/petgraph`  — Directed Graph SCC, Topo-Sort & Shortest-Path Refactoring
      10B-05 (dev,   Python): `sanic-org/sanic`    — Param Route-Matcher, Middleware & Blueprint Refactoring
  - 5 Mega-Repo Disjoint Cross-Language Porting (3 train / 2 dev):
      10B-06 (train, Py -> Rust): `sqlfluff/sqlfluff` — SQL Lexer, Span Normalizer & Lint-Rule Checker
      10B-07 (train, JS -> Go):   `ajv-validator/ajv` — JSON-Schema Constraint Evaluator & Pointer Errors
      10B-08 (train, Rs -> Py):   `toml-rs/toml`      — TOML Table/Array-of-Tables Parser & Canonical Emitter
      10B-09 (dev,   Go -> JS):   `gin-gonic/gin`     — Radix Route Matcher & Middleware Context Engine
      10B-10 (dev,   C  -> Rust): `jgm/cmark`         — CommonMark Block/Inline AST Parser & HTML Renderer
  - 4 Mega-Repo Futamura F2/F3 Self-Specialization (3 train / 1 dev):
      10B-11 (train, Python): `hapijs/joi`        — F2/F3 Validation Rule-Tree BTA & Compiler-Generator
      10B-12 (train, JS):     `rollup/rollup`     — F2/F3 Module Graph Constant-Folding & Tree-Shaking PE
      10B-13 (train, Go):     `go-gorm/gorm`      — F2/F3 Relational Query Predicate BTA & Residual Compiler
      10B-14 (dev,   Rust):   `hyperium/hyper`    — F2/F3 HTTP/1.1 Header-Router PE & Self-Applied Compiler

Every task is 100% live-verified via Bubblewrap `observe_cli_case_live` + `TransformRepoEnv`:
  - 50-110+ real upstream OSS files in `src://upstream/`
  - Chained 2-3 window `context.handover` live-verified inside the gold episode!
  - 14/14 GOLD PASS + 14/14 unmodified starter NEG REJECT!
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

from stage10_wave10_common import (
    LINEAGE,
    TRACK10B_NAME,
    clone_strict_oss_repo_w10,
    collect_mega_repo_files,
    contract_go,
    contract_js,
    contract_py,
    contract_rust,
    normalize_repo_url,
    observe_cli_case_live,
    rss_mib,
    run_live_plan_episode,
    slug_id,
    write_artifact_tar_gz,
)
from tinker_multimodal.multi_env import classify_interactive_env


# =============================================================================
# 10B-01 (train, Python): tiangolo/fastapi — Dependency Graph & Request Validator Refactor
# =============================================================================

def _spec_10b_01_fastapi_py() -> dict[str, Any]:
    s_dep = '''"""Dependency DAG resolver (topological order + cycle detection)."""

def resolve_deps(graph: dict[str, list[str]], roots: list[str]) -> dict:
    return {"order": [], "cycle": False}
'''
    s_val = '''"""Request route matcher and typed parameter validator."""

def match_and_validate(routes: list[dict], req: dict) -> dict:
    return {"status": 404, "errors": ["unimplemented"]}
'''
    s_main = '''import json, sys
from deps import resolve_deps
from validator import match_and_validate

def main() -> None:
    payload = json.loads(sys.stdin.read())
    dep_res = resolve_deps(payload["dep_graph"], payload["dep_roots"])
    req_res = [match_and_validate(payload["routes"], r) for r in payload["requests"]]
    print(json.dumps({"deps": dep_res, "responses": req_res}, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
    g_dep = '''"""Dependency DAG resolver (topological order + cycle detection)."""

def resolve_deps(graph: dict[str, list[str]], roots: list[str]) -> dict:
    state: dict[str, int] = {}
    order: list[str] = []
    cycle = False

    def dfs(node: str) -> None:
        nonlocal cycle
        if cycle:
            return
        st = state.get(node, 0)
        if st == 1:
            cycle = True
            return
        if st == 2:
            return
        state[node] = 1
        for dep in graph.get(node, []):
            dfs(dep)
        state[node] = 2
        order.append(node)

    for r in roots:
        dfs(r)
    return {"order": [] if cycle else order, "cycle": cycle}
'''
    g_val = '''"""Request route matcher and typed parameter validator."""

def _coerce(raw: str, typ: str):
    if typ == "int":
        if raw.lstrip("-").isdigit():
            return int(raw), None
        return None, "invalid_int"
    if typ == "bool":
        low = raw.lower()
        if low in ("true", "1"):
            return True, None
        if low in ("false", "0"):
            return False, None
        return None, "invalid_bool"
    return raw, None

def match_and_validate(routes: list[dict], req: dict) -> dict:
    method = req["method"].upper()
    segs = [s for s in req["path"].strip("/").split("/") if s]
    q = req.get("query", {})
    for rt in routes:
        if rt["method"].upper() != method:
            continue
        rsegs = [s for s in rt["path"].strip("/").split("/") if s]
        if len(rsegs) != len(segs):
            continue
        params = {}
        errors = []
        ok = True
        for rs, ps in zip(rsegs, segs):
            if rs.startswith("{") and rs.endswith("}"):
                pname = rs[1:-1]
                ptype = rt.get("param_types", {}).get(pname, "str")
                val, err = _coerce(ps, ptype)
                if err:
                    errors.append(f"path.{pname}:{err}")
                else:
                    params[pname] = val
            elif rs != ps:
                ok = False
                break
        if not ok:
            continue
        qout = {}
        for qk, qspec in sorted(rt.get("query_schema", {}).items()):
            if qk not in q:
                if qspec.get("required"):
                    errors.append(f"query.{qk}:missing")
                elif "default" in qspec:
                    qout[qk] = qspec["default"]
            else:
                val, err = _coerce(str(q[qk]), qspec.get("type", "str"))
                if err:
                    errors.append(f"query.{qk}:{err}")
                else:
                    qout[qk] = val
        if errors:
            return {"status": 422, "handler": rt["name"], "errors": errors}
        return {"status": 200, "handler": rt["name"], "params": params, "query": qout}
    return {"status": 404, "errors": ["not_found"]}
'''
    pub = [{
        "dep_graph": {"handler": ["auth", "db"], "auth": ["cfg"], "db": ["cfg"], "cfg": []},
        "dep_roots": ["handler"],
        "routes": [
            {"name": "get_item", "method": "GET", "path": "/items/{id}", "param_types": {"id": "int"},
             "query_schema": {"verbose": {"type": "bool", "default": False}, "limit": {"type": "int", "required": True}}},
        ],
        "requests": [
            {"method": "GET", "path": "/items/42", "query": {"limit": "10", "verbose": "true"}},
            {"method": "GET", "path": "/items/abc", "query": {}},
        ],
    }]
    priv = [{
        "dep_graph": {"a": ["b"], "b": ["c"], "c": ["a"]},
        "dep_roots": ["a"],
        "routes": [
            {"name": "user_post", "method": "POST", "path": "/u/{uid}/p/{pid}", "param_types": {"uid": "int", "pid": "int"},
             "query_schema": {"dry": {"type": "bool", "default": True}}},
        ],
        "requests": [
            {"method": "POST", "path": "/u/7/p/99", "query": {"dry": "0"}},
            {"method": "GET", "path": "/u/7/p/99", "query": {}},
        ],
    }]
    return {
        "idx": 1, "split": "train", "lang": "python", "slug": "tiangolo/fastapi", "lic": "MIT", "exts": (".py",),
        "subtrack": "megarepo_refactor_fastapi_dep_validator", "operator": "megarepo_refactor",
        "contract": contract_py("main.py"), "edit_files": ["deps.py", "validator.py"],
        "starter": {"deps.py": s_dep, "validator.py": s_val, "main.py": s_main},
        "gold": {"deps.py": g_dep, "validator.py": g_val, "main.py": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "handover_windows": 2,
        "prompt": (
            "Grounded in mega-repo `tiangolo/fastapi` (`src://upstream/`, 50+ source files), refactor `dst://deps.py` "
            "and `dst://validator.py` using `context.handover` cleanly across exploration and implementation windows.\n"
            "- `resolve_deps(graph, roots)`: depth-first postorder dependency resolution returning `{\"order\": [...], \"cycle\": bool}` (empty `order` if any cycle).\n"
            "- `match_and_validate(routes, req)`: match HTTP method + path segments (`{param}`), coerce `int`/`bool`/`str` path & query params, "
            "apply defaults & required checks, returning status `200`, `422` (with sorted `path.<k>:<err>` / `query.<k>:<err>`), or `404` (`[\"not_found\"]`)."
        ),
    }


# =============================================================================
# 10B-02 (train, JS): colinhacks/zod — Composable Schema AST & Path-Diagnostic Refactor
# =============================================================================

def _spec_10b_02_zod_js() -> dict[str, Any]:
    s_ast = """// Composable schema validator with exact path diagnostics.
function validateNode(schema, value, path, issues) {
  issues.push({ path, code: "unimplemented" });
  return value;
}
module.exports = { validateNode };
"""
    s_main = """const fs = require("fs");
const { validateNode } = require("./schema");
const req = JSON.parse(fs.readFileSync(0, "utf8"));
const results = req.cases.map((c) => {
  const issues = [];
  const parsed = validateNode(c.schema, c.value, [], issues);
  return issues.length === 0 ? { ok: true, data: parsed } : { ok: false, issues };
});
process.stdout.write(JSON.stringify({ results }) + "\\n");
"""
    g_ast = """// Composable schema validator with exact path diagnostics.
function validateNode(schema, value, path, issues) {
  if (value === undefined || value === null) {
    if (schema.optional && value === undefined) return schema.default !== undefined ? schema.default : undefined;
    if (schema.nullable && value === null) return null;
    issues.push({ path, code: "required" });
    return undefined;
  }
  const t = schema.type;
  if (t === "string") {
    if (typeof value !== "string") { issues.push({ path, code: "invalid_string" }); return value; }
    let s = schema.trim ? value.trim() : value;
    if (schema.min !== undefined && s.length < schema.min) issues.push({ path, code: "too_small" });
    if (schema.max !== undefined && s.length > schema.max) issues.push({ path, code: "too_big" });
    if (schema.enum && !schema.enum.includes(s)) issues.push({ path, code: "invalid_enum" });
    return s;
  }
  if (t === "number") {
    if (typeof value !== "number" || Number.isNaN(value)) { issues.push({ path, code: "invalid_number" }); return value; }
    if (schema.int && !Number.isInteger(value)) issues.push({ path, code: "not_int" });
    if (schema.min !== undefined && value < schema.min) issues.push({ path, code: "too_small" });
    if (schema.max !== undefined && value > schema.max) issues.push({ path, code: "too_big" });
    return value;
  }
  if (t === "array") {
    if (!Array.isArray(value)) { issues.push({ path, code: "invalid_array" }); return value; }
    if (schema.min !== undefined && value.length < schema.min) issues.push({ path, code: "too_small" });
    return value.map((item, idx) => validateNode(schema.items, item, path.concat([idx]), issues));
  }
  if (t === "object") {
    if (typeof value !== "object" || Array.isArray(value)) { issues.push({ path, code: "invalid_object" }); return value; }
    const out = {};
    const shape = schema.shape || {};
    for (const k of Object.keys(shape).sort()) {
      const v = validateNode(shape[k], value[k], path.concat([k]), issues);
      if (v !== undefined) out[k] = v;
    }
    if (schema.strict) {
      for (const k of Object.keys(value).sort()) {
        if (!(k in shape)) issues.push({ path: path.concat([k]), code: "unrecognized_key" });
      }
    }
    return out;
  }
  return value;
}
module.exports = { validateNode };
"""
    pub = [{"cases": [
        {"schema": {"type": "object", "strict": True, "shape": {
            "name": {"type": "string", "trim": True, "min": 2},
            "role": {"type": "string", "enum": ["admin", "user"], "optional": True, "default": "user"},
            "scores": {"type": "array", "min": 1, "items": {"type": "number", "int": True, "min": 0, "max": 100}},
        }}, "value": {"name": "  Ada ", "scores": [95, 88]}},
        {"schema": {"type": "object", "strict": True, "shape": {
            "name": {"type": "string", "min": 3},
            "age": {"type": "number", "int": True, "min": 18},
        }}, "value": {"name": "Al", "age": 12.5, "extra": 1}},
    ]}]
    priv = [{"cases": [
        {"schema": {"type": "object", "shape": {
            "tag": {"type": "string", "nullable": True},
            "items": {"type": "array", "items": {"type": "object", "shape": {"id": {"type": "number", "int": True, "min": 1}}}},
        }}, "value": {"tag": None, "items": [{"id": 1}, {"id": 0}]}},
    ]}]
    return {
        "idx": 2, "split": "train", "lang": "javascript", "slug": "colinhacks/zod", "lic": "MIT", "exts": (".ts", ".js"),
        "subtrack": "megarepo_refactor_zod_schema_ast", "operator": "megarepo_refactor",
        "contract": contract_js("main.js"), "edit_files": ["schema.js"],
        "starter": {"schema.js": s_ast, "main.js": s_main},
        "gold": {"schema.js": g_ast, "main.js": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "handover_windows": 2,
        "prompt": (
            "Grounded in mega-repo `colinhacks/zod` (`src://upstream/`, 50+ source files), refactor `dst://schema.js` "
            "to implement composable recursive schema validation (`string`, `number`, `array`, `object`) with `optional`/`default`/`nullable`, "
            "`trim`, `min`/`max`, `enum`, `int`, `strict` key rejection, and exact array/object `path` issue diagnostics."
        ),
    }


# =============================================================================
# 10B-03 (train, Go): uber-go/zap — Structured Field Encoder, Sampler & Level-Router
# =============================================================================

def _spec_10b_03_zap_go() -> dict[str, Any]:
    s_mod = "module zapcore\n\ngo 1.24\n"
    s_enc = """package main

type LogEvent struct {
	Level   string         `json:"level"`
	Msg     string         `json:"msg"`
	Fields  map[string]any `json:"fields"`
	Bucket  int            `json:"bucket"`
}

type RouterCfg struct {
	MinLevel   string `json:"min_level"`
	First      int    `json:"first"`
	Thereafter int    `json:"thereafter"`
}

func ProcessLogs(cfg RouterCfg, events []LogEvent) map[string]any {
	return map[string]any{"emitted": []map[string]any{}, "dropped": len(events)}
}
"""
    s_main = """package main

import (
	"encoding/json"
	"io"
	"os"
)

type Input struct {
	Cfg    RouterCfg  `json:"cfg"`
	Events []LogEvent `json:"events"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var inp Input
	_ = json.Unmarshal(raw, &inp)
	out := ProcessLogs(inp.Cfg, inp.Events)
	enc, _ := json.Marshal(out)
	os.Stdout.Write(append(enc, '\\n'))
}
"""
    g_enc = """package main

import "fmt"

type LogEvent struct {
	Level  string         `json:"level"`
	Msg    string         `json:"msg"`
	Fields map[string]any `json:"fields"`
	Bucket int            `json:"bucket"`
}

type RouterCfg struct {
	MinLevel   string `json:"min_level"`
	First      int    `json:"first"`
	Thereafter int    `json:"thereafter"`
}

func levelRank(lv string) int {
	switch lv {
	case "debug":
		return 0
	case "info":
		return 1
	case "warn":
		return 2
	case "error":
		return 3
	default:
		return -1
	}
}

func ProcessLogs(cfg RouterCfg, events []LogEvent) map[string]any {
	minR := levelRank(cfg.MinLevel)
	counts := map[string]int{}
	emitted := make([]map[string]any, 0)
	dropped := 0
	for _, ev := range events {
		if levelRank(ev.Level) < minR {
			dropped++
			continue
		}
		key := fmt.Sprintf("%d|%s|%s", ev.Bucket, ev.Level, ev.Msg)
		counts[key]++
		n := counts[key]
		keep := false
		if n <= cfg.First {
			keep = true
		} else if cfg.Thereafter > 0 && (n-cfg.First)%cfg.Thereafter == 0 {
			keep = true
		}
		if !keep {
			dropped++
			continue
		}
		rec := map[string]any{"level": ev.Level, "msg": ev.Msg, "seq": n}
		for k, v := range ev.Fields {
			if k != "level" && k != "msg" && k != "seq" {
				rec[k] = v
			}
		}
		emitted = append(emitted, rec)
	}
	return map[string]any{"emitted": emitted, "dropped": dropped}
}
"""
    pub = [{
        "cfg": {"min_level": "info", "first": 2, "thereafter": 2},
        "events": [
            {"level": "debug", "msg": "skip", "bucket": 1, "fields": {"k": 1}},
            {"level": "info", "msg": "hit", "bucket": 1, "fields": {"id": 1}},
            {"level": "info", "msg": "hit", "bucket": 1, "fields": {"id": 2}},
            {"level": "info", "msg": "hit", "bucket": 1, "fields": {"id": 3}},
            {"level": "info", "msg": "hit", "bucket": 1, "fields": {"id": 4}},
            {"level": "error", "msg": "boom", "bucket": 1, "fields": {"code": 500}},
        ],
    }]
    priv = [{
        "cfg": {"min_level": "warn", "first": 1, "thereafter": 3},
        "events": [
            {"level": "info", "msg": "a", "bucket": 0, "fields": {}},
            {"level": "warn", "msg": "w", "bucket": 0, "fields": {"x": 1}},
            {"level": "warn", "msg": "w", "bucket": 0, "fields": {"x": 2}},
            {"level": "warn", "msg": "w", "bucket": 0, "fields": {"x": 3}},
            {"level": "warn", "msg": "w", "bucket": 0, "fields": {"x": 4}},
            {"level": "warn", "msg": "w", "bucket": 1, "fields": {"x": 5}},
        ],
    }]
    return {
        "idx": 3, "split": "train", "lang": "go", "slug": "uber-go/zap", "lic": "MIT", "exts": (".go",),
        "subtrack": "megarepo_refactor_zap_sampler_router", "operator": "megarepo_refactor",
        "contract": contract_go("main.go"), "edit_files": ["router.go"],
        "starter": {"go.mod": s_mod, "router.go": s_enc, "main.go": s_main},
        "gold": {"go.mod": s_mod, "router.go": g_enc, "main.go": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "handover_windows": 2,
        "prompt": (
            "Grounded in mega-repo `uber-go/zap` (`src://upstream/`, 50+ Go files), refactor `dst://router.go` to implement "
            "level filtering (`debug < info < warn < error`), per-`(bucket, level, msg)` First/Thereafter sampling, and structured "
            "field merging (preserving `level`, `msg`, `seq` without overwrite), returning `{\"emitted\": [...], \"dropped\": N}`."
        ),
    }


# =============================================================================
# 10B-04 (train, Rust): petgraph/petgraph — Directed Graph SCC, Topo-Sort & Shortest-Path
# =============================================================================

def _spec_10b_04_petgraph_rs() -> dict[str, Any]:
    s_algo = """pub fn analyze_graph(n: usize, edges: &[(usize, usize, i64)], src: usize, dst: usize) -> (usize, Option<Vec<usize>>, i64) {
    (0, None, -1)
}
"""
    s_main = """mod algo;
use std::io::Read;

fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).unwrap();
    let mut it = s.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let m: usize = it.next().unwrap().parse().unwrap();
    let src: usize = it.next().unwrap().parse().unwrap();
    let dst: usize = it.next().unwrap().parse().unwrap();
    let mut edges = Vec::with_capacity(m);
    for _ in 0..m {
        let u: usize = it.next().unwrap().parse().unwrap();
        let v: usize = it.next().unwrap().parse().unwrap();
        let w: i64 = it.next().unwrap().parse().unwrap();
        edges.push((u, v, w));
    }
    let (scc_cnt, topo, dist) = algo::analyze_graph(n, &edges, src, dst);
    let topo_json = match topo {
        Some(v) => format!("[{}]", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")),
        None => "null".to_string(),
    };
    println!("{{\\"scc_count\\":{},\\"topo\\":{},\\"shortest\\":{}}}", scc_cnt, topo_json, dist);
}
"""
    g_algo = """use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub fn analyze_graph(n: usize, edges: &[(usize, usize, i64)], src: usize, dst: usize) -> (usize, Option<Vec<usize>>, i64) {
    let mut adj: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];
    for &(u, v, w) in edges {
        adj[u].push((v, w));
        indeg[v] += 1;
    }
    // Tarjan SCC
    let mut index = 0usize;
    let mut indices = vec![usize::MAX; n];
    let mut lowlink = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut stack = Vec::new();
    let mut scc_count = 0usize;

    fn strongconnect(
        v: usize,
        adj: &[Vec<(usize, i64)>],
        index: &mut usize,
        indices: &mut [usize],
        lowlink: &mut [usize],
        on_stack: &mut [bool],
        stack: &mut Vec<usize>,
        scc_count: &mut usize,
    ) {
        indices[v] = *index;
        lowlink[v] = *index;
        *index += 1;
        stack.push(v);
        on_stack[v] = true;
        for &(w, _) in &adj[v] {
            if indices[w] == usize::MAX {
                strongconnect(w, adj, index, indices, lowlink, on_stack, stack, scc_count);
                lowlink[v] = lowlink[v].min(lowlink[w]);
            } else if on_stack[w] {
                lowlink[v] = lowlink[v].min(indices[w]);
            }
        }
        if lowlink[v] == indices[v] {
            while let Some(w) = stack.pop() {
                on_stack[w] = false;
                if w == v { break; }
            }
            *scc_count += 1;
        }
    }
    for v in 0..n {
        if indices[v] == usize::MAX {
            strongconnect(v, &adj, &mut index, &mut indices, &mut lowlink, &mut on_stack, &mut stack, &mut scc_count);
        }
    }

    // Lexicographically smallest Kahn topological order (None if cyclic)
    let mut pq: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
    for i in 0..n {
        if indeg[i] == 0 { pq.push(Reverse(i)); }
    }
    let mut topo = Vec::with_capacity(n);
    while let Some(Reverse(u)) = pq.pop() {
        topo.push(u);
        for &(v, _) in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 { pq.push(Reverse(v)); }
        }
    }
    let topo_opt = if topo.len() == n { Some(topo) } else { None };

    // Dijkstra shortest path (non-negative weights)
    let mut dist = vec![i64::MAX; n];
    let mut hp: BinaryHeap<Reverse<(i64, usize)>> = BinaryHeap::new();
    dist[src] = 0;
    hp.push(Reverse((0, src)));
    while let Some(Reverse((d, u))) = hp.pop() {
        if d > dist[u] { continue; }
        for &(v, w) in &adj[u] {
            let nd = d + w;
            if nd < dist[v] {
                dist[v] = nd;
                hp.push(Reverse((nd, v)));
            }
        }
    }
    let ans = if dist[dst] == i64::MAX { -1 } else { dist[dst] };
    (scc_count, topo_opt, ans)
}
"""
    pub = ["5 6 0 4\n0 1 2\n0 2 5\n1 2 1\n1 3 4\n2 3 1\n3 4 3\n"]
    priv = ["4 4 0 3\n0 1 1\n1 2 2\n2 0 1\n2 3 5\n", "4 2 0 3\n0 1 3\n2 3 4\n"]
    return {
        "idx": 4, "split": "train", "lang": "rust", "slug": "petgraph/petgraph", "lic": "MIT", "exts": (".rs",),
        "subtrack": "megarepo_refactor_petgraph_scc_topo_sp", "operator": "megarepo_refactor",
        "contract": contract_rust("main.rs"), "edit_files": ["algo.rs"],
        "starter": {"algo.rs": s_algo, "main.rs": s_main},
        "gold": {"algo.rs": g_algo, "main.rs": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": True, "handover_windows": 2,
        "prompt": (
            "Grounded in mega-repo `petgraph/petgraph` (`src://upstream/`, 50+ Rust files), implement `analyze_graph` in `dst://algo.rs`: "
            "compute exact strongly connected component count (`scc_count`), lexicographically smallest topological order (`topo`, or `None` if cyclic), "
            "and Dijkstra shortest-path distance from `src` to `dst` (`-1` if unreachable)."
        ),
    }


# =============================================================================
# 10B-05 (dev, Python): sanic-org/sanic — Param Router, Middleware Chain & Blueprint (3-window handover!)
# =============================================================================

def _spec_10b_05_sanic_py() -> dict[str, Any]:
    s_rt = '''"""Blueprint & parameter route matcher."""

def compile_routes(blueprints: list[dict]) -> list[dict]:
    return []

def match_route(compiled: list[dict], method: str, path: str) -> dict | None:
    return None
'''
    s_mw = '''"""Ordered request/response middleware pipeline."""

def run_pipeline(route: dict | None, req: dict, middlewares: list[dict]) -> dict:
    return {"status": 500, "trace": []}
'''
    s_main = '''import json, sys
from router import compile_routes, match_route
from pipeline import run_pipeline

def main() -> None:
    data = json.loads(sys.stdin.read())
    compiled = compile_routes(data["blueprints"])
    out = []
    for req in data["requests"]:
        rt = match_route(compiled, req["method"], req["path"])
        out.append(run_pipeline(rt, req, data["middlewares"]))
    print(json.dumps({"results": out}, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
    g_rt = '''"""Blueprint & parameter route matcher."""

def compile_routes(blueprints: list[dict]) -> list[dict]:
    out: list[dict] = []
    for bp in blueprints:
        pref = bp.get("prefix", "").rstrip("/")
        for rt in bp.get("routes", []):
            full = (pref + "/" + rt["path"].lstrip("/")).rstrip("/") or "/"
            segs = [s for s in full.strip("/").split("/") if s]
            out.append({
                "blueprint": bp["name"],
                "name": rt["name"],
                "method": rt["method"].upper(),
                "segs": segs,
                "static_count": sum(1 for s in segs if not (s.startswith("<") and s.endswith(">"))),
            })
    # Static-most routes match first
    out.sort(key=lambda r: (-r["static_count"], len(r["segs"]), r["name"]))
    return out

def match_route(compiled: list[dict], method: str, path: str) -> dict | None:
    m = method.upper()
    segs = [s for s in path.strip("/").split("/") if s]
    for rt in compiled:
        if rt["method"] != m or len(rt["segs"]) != len(segs):
            continue
        params = {}
        ok = True
        for rs, ps in zip(rt["segs"], segs):
            if rs.startswith("<") and rs.endswith(">"):
                inner = rs[1:-1]
                if ":" in inner:
                    k, typ = inner.split(":", 1)
                else:
                    k, typ = inner, "str"
                if typ == "int":
                    if not ps.isdigit():
                        ok = False
                        break
                    params[k] = int(ps)
                else:
                    params[k] = ps
            elif rs != ps:
                ok = False
                break
        if ok:
            return {"blueprint": rt["blueprint"], "handler": rt["name"], "params": params}
    return None
'''
    g_mw = '''"""Ordered request/response middleware pipeline."""

def run_pipeline(route: dict | None, req: dict, middlewares: list[dict]) -> dict:
    trace: list[str] = []
    headers = dict(req.get("headers", {}))
    req_mws = [m for m in middlewares if m["phase"] == "request"]
    res_mws = list(reversed([m for m in middlewares if m["phase"] == "response"]))
    for m in req_mws:
        if m.get("blueprint") and (route is None or route["blueprint"] != m["blueprint"]):
            continue
        trace.append(f"req:{m['name']}")
        if m.get("require_header") and m["require_header"] not in headers:
            status = int(m.get("reject_status", 401))
            for rm in res_mws:
                if rm.get("blueprint") and (route is None or route["blueprint"] != rm["blueprint"]):
                    continue
                trace.append(f"res:{rm['name']}")
            return {"status": status, "trace": trace, "handler": None, "params": {}}
    if route is None:
        status = 404
        handler = None
        params = {}
    else:
        status = 200
        handler = route["handler"]
        params = route["params"]
        trace.append(f"handler:{handler}")
    for rm in res_mws:
        if rm.get("blueprint") and (route is None or route["blueprint"] != rm["blueprint"]):
            continue
        trace.append(f"res:{rm['name']}")
    return {"status": status, "trace": trace, "handler": handler, "params": params}
'''
    pub = [{
        "blueprints": [
            {"name": "api", "prefix": "/api/v1", "routes": [
                {"name": "item_static", "method": "GET", "path": "/items/featured"},
                {"name": "item_by_id", "method": "GET", "path": "/items/<id:int>"},
            ]},
        ],
        "middlewares": [
            {"name": "cors", "phase": "request"},
            {"name": "auth", "phase": "request", "blueprint": "api", "require_header": "x-token", "reject_status": 403},
            {"name": "timing", "phase": "response"},
            {"name": "bp_hdr", "phase": "response", "blueprint": "api"},
        ],
        "requests": [
            {"method": "GET", "path": "/api/v1/items/featured", "headers": {"x-token": "ok"}},
            {"method": "GET", "path": "/api/v1/items/19", "headers": {}},
        ],
    }]
    priv = [{
        "blueprints": [
            {"name": "admin", "prefix": "/adm", "routes": [{"name": "user_edit", "method": "POST", "path": "/u/<name:str>/<id:int>"}]},
        ],
        "middlewares": [
            {"name": "log", "phase": "request"},
            {"name": "gate", "phase": "request", "blueprint": "admin", "require_header": "x-adm", "reject_status": 401},
            {"name": "outer", "phase": "response"},
        ],
        "requests": [
            {"method": "POST", "path": "/adm/u/bob/7", "headers": {"x-adm": "1"}},
            {"method": "POST", "path": "/adm/u/bob/notint", "headers": {"x-adm": "1"}},
        ],
    }]
    return {
        "idx": 5, "split": "dev", "lang": "python", "slug": "sanic-org/sanic", "lic": "MIT", "exts": (".py",),
        "subtrack": "megarepo_refactor_sanic_bp_middleware", "operator": "megarepo_refactor",
        "contract": contract_py("main.py"), "edit_files": ["router.py", "pipeline.py"],
        "starter": {"router.py": s_rt, "pipeline.py": s_mw, "main.py": s_main},
        "gold": {"router.py": g_rt, "pipeline.py": g_mw, "main.py": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "handover_windows": 3,
        "prompt": (
            "Grounded in mega-repo `sanic-org/sanic` (`src://upstream/`, 50+ Python files), refactor `dst://router.py` and `dst://pipeline.py` "
            "(using chained `context.handover` windows cleanly):\n"
            "- `compile_routes` + `match_route`: prefix blueprint routes, prefer static segments over typed `<name:int>` / `<name:str>` params.\n"
            "- `run_pipeline`: execute global & matching-blueprint `request` middlewares in order (short-circuiting with `reject_status` if `require_header` is absent), "
            "run handler on 200, then run matching `response` middlewares in reverse order, returning `{status, trace, handler, params}`."
        ),
    }


# =============================================================================
# 10B-06 (train, Python -> Rust): sqlfluff/sqlfluff — SQL Lexer & Lint-Rule Checker
# =============================================================================

def _spec_10b_06_sqlfluff_py_to_rs() -> dict[str, Any]:
    s_lex = """#[derive(Debug, Clone)]
pub struct Tok {
    pub kind: &'static str,
    pub text: String,
}

pub fn lint_sql(sql: &str) -> (Vec<String>, Vec<String>) {
    (vec![], vec!["UNIMPL".to_string()])
}
"""
    s_main = """mod lexer;
use std::io::Read;

fn esc(s: &str) -> String {
    s.replace('\\\\', "\\\\\\\\").replace('"', "\\\\\\"")
}

fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).unwrap();
    let (norm, rules) = lexer::lint_sql(&s);
    let n_str = norm.iter().map(|t| format!("\\"{}\\"", esc(t))).collect::<Vec<_>>().join(",");
    let r_str = rules.iter().map(|t| format!("\\"{}\\"", esc(t))).collect::<Vec<_>>().join(",");
    println!("{{\\"tokens\\":[{}],\\"violations\\":[{}]}}", n_str, r_str);
}
"""
    g_lex = """const KEYWORDS: &[&str] = &[
    "SELECT", "FROM", "WHERE", "AND", "OR", "AS", "JOIN", "ON", "ORDER", "BY", "GROUP", "LIMIT", "INSERT", "INTO", "VALUES",
];

pub fn lint_sql(sql: &str) -> (Vec<String>, Vec<String>) {
    let bytes = sql.as_bytes();
    let mut i = 0usize;
    let mut tokens: Vec<String> = Vec::new();
    let mut violations: Vec<String> = Vec::new();
    let mut saw_lower_kw = false;
    let mut saw_star = false;
    let mut saw_trailing_comma = false;

    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == '-' && i + 1 < bytes.len() && bytes[i + 1] == b'-' {
            while i < bytes.len() && bytes[i] != b'\\n' { i += 1; }
            continue;
        }
        if c == '\\'' {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i] != b'\\'' { i += 1; }
            if i < bytes.len() { i += 1; }
            tokens.push(sql[start..i].to_string());
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < bytes.len() && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] == b'_') { i += 1; }
            let raw = &sql[start..i];
            let up = raw.to_ascii_uppercase();
            if KEYWORDS.contains(&up.as_str()) {
                if raw != up { saw_lower_kw = true; }
                tokens.push(up);
            } else {
                tokens.push(raw.to_string());
            }
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && ((bytes[i] as char).is_ascii_digit() || bytes[i] == b'.') { i += 1; }
            tokens.push(sql[start..i].to_string());
            continue;
        }
        if c == '*' { saw_star = true; }
        tokens.push(c.to_string());
        i += 1;
    }

    for w in tokens.windows(2) {
        if w[0] == "," && w[1] == "FROM" {
            saw_trailing_comma = true;
        }
    }
    if saw_lower_kw { violations.push("CP01:lowercase_keyword".to_string()); }
    if saw_star { violations.push("AM04:select_star".to_string()); }
    if saw_trailing_comma { violations.push("AL01:trailing_comma".to_string()); }
    if !tokens.last().map(|t| t == ";").unwrap_or(false) {
        violations.push("LT12:missing_semicolon".to_string());
    }
    (tokens, violations)
}
"""
    pub = ["select a, b, from users where id = 1 -- comment\n"]
    priv = ["SELECT * FROM orders WHERE status = 'ok';\n", "SELECT id, name FROM accounts WHERE active = 1;\n"]
    return {
        "idx": 6, "split": "train", "lang": "rust", "slug": "sqlfluff/sqlfluff", "lic": "MIT", "exts": (".py",),
        "subtrack": "megarepo_port_py_to_rust_sqlfluff", "operator": "transpile_disjoint",
        "contract": contract_rust("main.rs"), "edit_files": ["lexer.rs"],
        "starter": {"lexer.rs": s_lex, "main.rs": s_main},
        "gold": {"lexer.rs": g_lex, "main.rs": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": True, "handover_windows": 2,
        "prompt": (
            "Port a SQL lexer, keyword normalizer, and lint-rule checker from Python mega-repo `sqlfluff/sqlfluff` (`src://upstream/`) "
            "into Rust (`dst://lexer.rs`). Strip `--` line comments, preserve `'...'` string literals, uppercase SQL keywords "
            "(`SELECT,FROM,WHERE,AND,OR,AS,JOIN,ON,ORDER,BY,GROUP,LIMIT,INSERT,INTO,VALUES`), and report violations in order: "
            "`CP01:lowercase_keyword`, `AM04:select_star`, `AL01:trailing_comma` (`,` before `FROM`), `LT12:missing_semicolon`."
        ),
    }


# =============================================================================
# 10B-07 (train, JS -> Go): ajv-validator/ajv — JSON-Schema Evaluator & Pointer Errors
# =============================================================================

def _spec_10b_07_ajv_js_to_go() -> dict[str, Any]:
    s_mod = "module ajvgo\n\ngo 1.24\n"
    s_eval = """package main

func ValidateSchema(schema map[string]any, data any) []map[string]string {
	return []map[string]string{{"pointer": "", "keyword": "unimplemented"}}
}
"""
    s_main = """package main

import (
	"encoding/json"
	"io"
	"os"
)

type Case struct {
	Schema map[string]any `json:"schema"`
	Data   any            `json:"data"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var cases []Case
	_ = json.Unmarshal(raw, &cases)
	out := make([]map[string]any, 0, len(cases))
	for _, c := range cases {
		errs := ValidateSchema(c.Schema, c.Data)
		out = append(out, map[string]any{"valid": len(errs) == 0, "errors": errs})
	}
	b, _ := json.Marshal(out)
	os.Stdout.Write(append(b, '\\n'))
}
"""
    g_eval = """package main

import (
	"fmt"
	"math"
	"sort"
)

func evalAt(schema map[string]any, data any, ptr string, errs *[]map[string]string) {
	if t, ok := schema["type"].(string); ok {
		matched := false
		switch t {
		case "string":
			_, matched = data.(string)
		case "number":
			_, matched = data.(float64)
		case "integer":
			if f, ok := data.(float64); ok && math.Trunc(f) == f {
				matched = true
			}
		case "boolean":
			_, matched = data.(bool)
		case "array":
			_, matched = data.([]any)
		case "object":
			_, matched = data.(map[string]any)
		}
		if !matched {
			*errs = append(*errs, map[string]string{"pointer": ptr, "keyword": "type"})
			return
		}
	}
	if s, ok := data.(string); ok {
		if mn, ok := schema["minLength"].(float64); ok && float64(len(s)) < mn {
			*errs = append(*errs, map[string]string{"pointer": ptr, "keyword": "minLength"})
		}
	}
	if f, ok := data.(float64); ok {
		if mn, ok := schema["minimum"].(float64); ok && f < mn {
			*errs = append(*errs, map[string]string{"pointer": ptr, "keyword": "minimum"})
		}
		if mx, ok := schema["maximum"].(float64); ok && f > mx {
			*errs = append(*errs, map[string]string{"pointer": ptr, "keyword": "maximum"})
		}
	}
	if arr, ok := data.([]any); ok {
		if mn, ok := schema["minItems"].(float64); ok && float64(len(arr)) < mn {
			*errs = append(*errs, map[string]string{"pointer": ptr, "keyword": "minItems"})
		}
		if itemSch, ok := schema["items"].(map[string]any); ok {
			for i, it := range arr {
				evalAt(itemSch, it, fmt.Sprintf("%s/%d", ptr, i), errs)
			}
		}
	}
	if obj, ok := data.(map[string]any); ok {
		if reqs, ok := schema["required"].([]any); ok {
			keys := make([]string, 0, len(reqs))
			for _, r := range reqs {
				if ks, ok := r.(string); ok {
					keys = append(keys, ks)
				}
			}
			sort.Strings(keys)
			for _, k := range keys {
				if _, exists := obj[k]; !exists {
					*errs = append(*errs, map[string]string{"pointer": ptr + "/" + k, "keyword": "required"})
				}
			}
		}
		props, _ := schema["properties"].(map[string]any)
		if props != nil {
			pkeys := make([]string, 0, len(props))
			for k := range props {
				pkeys = append(pkeys, k)
			}
			sort.Strings(pkeys)
			for _, k := range pkeys {
				if v, exists := obj[k]; exists {
					if ps, ok := props[k].(map[string]any); ok {
						evalAt(ps, v, ptr+"/"+k, errs)
					}
				}
			}
		}
		if ap, ok := schema["additionalProperties"].(bool); ok && !ap {
			okeys := make([]string, 0, len(obj))
			for k := range obj {
				okeys = append(okeys, k)
			}
			sort.Strings(okeys)
			for _, k := range okeys {
				if props == nil || props[k] == nil {
					*errs = append(*errs, map[string]string{"pointer": ptr + "/" + k, "keyword": "additionalProperties"})
				}
			}
		}
	}
}

func ValidateSchema(schema map[string]any, data any) []map[string]string {
	errs := make([]map[string]string, 0)
	evalAt(schema, data, "", &errs)
	return errs
}
"""
    pub = [[
        {"schema": {"type": "object", "required": ["id", "tags"], "additionalProperties": False, "properties": {
            "id": {"type": "integer", "minimum": 1},
            "tags": {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 2}},
        }}, "data": {"id": 5, "tags": ["go", "ajv"]}},
        {"schema": {"type": "object", "required": ["id", "name"], "additionalProperties": False, "properties": {
            "id": {"type": "integer", "minimum": 1}, "name": {"type": "string", "minLength": 3},
        }}, "data": {"id": 0, "extra": True}},
    ]]
    priv = [[
        {"schema": {"type": "object", "properties": {
            "scores": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 10}},
        }}, "data": {"scores": [5, 12, -1]}},
    ]]
    return {
        "idx": 7, "split": "train", "lang": "go", "slug": "ajv-validator/ajv", "lic": "MIT", "exts": (".ts", ".js"),
        "subtrack": "megarepo_port_js_to_go_ajv", "operator": "transpile_disjoint",
        "contract": contract_go("main.go"), "edit_files": ["eval.go"],
        "starter": {"go.mod": s_mod, "eval.go": s_eval, "main.go": s_main},
        "gold": {"go.mod": s_mod, "eval.go": g_eval, "main.go": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "handover_windows": 2,
        "prompt": (
            "Port a JSON-Schema validator with RFC-6901 JSON Pointer error reporting from JS/TS mega-repo `ajv-validator/ajv` (`src://upstream/`) "
            "into Go (`dst://eval.go`). Support `type` (`string,number,integer,boolean,array,object`), `minLength`, `minimum`, `maximum`, "
            "`minItems`, `items`, `required`, `properties`, and `additionalProperties: false` in deterministic sorted key order."
        ),
    }


# =============================================================================
# 10B-08 (train, Rust -> Python): toml-rs/toml — TOML Parser & Canonical Emitter
# =============================================================================

def _spec_10b_08_toml_rs_to_py() -> dict[str, Any]:
    s_parse = '''"""Minimal TOML parser supporting tables, inline tables, arrays of tables, ints, bools, strings."""

def parse_toml(src: str) -> dict:
    return {}
'''
    s_main = '''import json, sys
from toml_parser import parse_toml

def main() -> None:
    doc = parse_toml(sys.stdin.read())
    print(json.dumps(doc, sort_keys=True, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
    g_parse = '''"""Minimal TOML parser supporting tables, inline tables, arrays of tables, ints, bools, strings."""

def _split_top(s: str, sep: str) -> list[str]:
    out, cur = [], []
    depth = 0
    in_str = False
    for ch in s:
        if ch == '"' and (not cur or cur[-1] != '\\\\'):
            in_str = not in_str
        elif not in_str:
            if ch in '[{':
                depth += 1
            elif ch in ']}':
                depth -= 1
            elif ch == sep and depth == 0:
                out.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        out.append(tail)
    return out

def _parse_val(raw: str):
    s = raw.strip()
    if s.startswith('"') and s.endswith('"'):
        return s[1:-1].replace('\\\\"', '"').replace('\\\\\\\\', '\\\\')
    if s == "true":
        return True
    if s == "false":
        return False
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        return [] if not inner else [_parse_val(p) for p in _split_top(inner, ",")]
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        d = {}
        if inner:
            for item in _split_top(inner, ","):
                k, v = item.split("=", 1)
                d[k.strip()] = _parse_val(v)
        return d
    if s.lstrip("-").isdigit():
        return int(s)
    return float(s)

def _strip_comment(line: str) -> str:
    in_str = False
    for i, ch in enumerate(line):
        if ch == '"' and (i == 0 or line[i - 1] != '\\\\'):
            in_str = not in_str
        elif ch == '#' and not in_str:
            return line[:i]
    return line

def parse_toml(src: str) -> dict:
    root: dict = {}
    cur = root
    for raw_line in src.splitlines():
        line = _strip_comment(raw_line).strip()
        if not line:
            continue
        if line.startswith("[[") and line.endswith("]]"):
            path = [p.strip() for p in line[2:-2].split(".")]
            node = root
            for k in path[:-1]:
                node = node.setdefault(k, {})
            arr = node.setdefault(path[-1], [])
            item: dict = {}
            arr.append(item)
            cur = item
        elif line.startswith("[") and line.endswith("]"):
            path = [p.strip() for p in line[1:-1].split(".")]
            node = root
            for k in path:
                node = node.setdefault(k, {})
            cur = node
        else:
            k, v = line.split("=", 1)
            kpath = [p.strip() for p in k.strip().split(".")]
            node = cur
            for part in kpath[:-1]:
                node = node.setdefault(part, {})
            node[kpath[-1]] = _parse_val(v)
    return root
'''
    pub = [
        'title = "demo" # comment\n[pkg]\nname = "core"\nmeta = {ver = 2, ok = true}\n[[bin]]\nname = "a"\nargs = [1, 2]\n[[bin]]\nname = "b"\nargs = []\n'
    ]
    priv = [
        'a.b = 7\n[srv.http]\nport = 8080\ntls = false\n[[srv.routes]]\npath = "/x"\n[[srv.routes]]\npath = "/y"\n'
    ]
    return {
        "idx": 8, "split": "train", "lang": "python", "slug": "toml-rs/toml", "lic": "MIT", "exts": (".rs",),
        "subtrack": "megarepo_port_rust_to_py_toml", "operator": "transpile_disjoint",
        "contract": contract_py("main.py"), "edit_files": ["toml_parser.py"],
        "starter": {"toml_parser.py": s_parse, "main.py": s_main},
        "gold": {"toml_parser.py": g_parse, "main.py": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": True, "handover_windows": 2,
        "prompt": (
            "Port a TOML parser from Rust mega-repo `toml-rs/toml` (`src://upstream/`, 50+ Rust files) into Python (`dst://toml_parser.py`). "
            "Support `#` comments (outside strings), dotted keys, `[table.sub]`, `[[array.of.tables]]`, inline tables `{k = v}`, "
            "arrays `[...]`, strings, integers, floats, and booleans."
        ),
    }


# =============================================================================
# 10B-09 (dev, Go -> JS): gin-gonic/gin — Radix Route Matcher & Middleware Context
# =============================================================================

def _spec_10b_09_gin_go_to_js() -> dict[str, Any]:
    s_eng = """// Gin-style route matcher (:param, *wildcard) + abortable middleware chain.
function dispatch(routes, req) {
  return { status: 404, params: {}, log: [] };
}
module.exports = { dispatch };
"""
    s_main = """const fs = require("fs");
const { dispatch } = require("./engine");
const inp = JSON.parse(fs.readFileSync(0, "utf8"));
const out = inp.requests.map((r) => dispatch(inp.routes, r));
process.stdout.write(JSON.stringify({ responses: out }) + "\\n");
"""
    g_eng = """// Gin-style route matcher (:param, *wildcard) + abortable middleware chain.
function matchPath(pattern, path) {
  const psegs = pattern.replace(/^\\/+|\\/+$/g, "").split("/").filter(Boolean);
  const rsegs = path.replace(/^\\/+|\\/+$/g, "").split("/").filter(Boolean);
  const params = {};
  for (let i = 0; i < psegs.length; i++) {
    const ps = psegs[i];
    if (ps.startsWith("*")) {
      params[ps.slice(1)] = "/" + rsegs.slice(i).join("/");
      return { ok: true, params, score: i * 10 };
    }
    if (i >= rsegs.length) return { ok: false };
    if (ps.startsWith(":")) {
      params[ps.slice(1)] = rsegs[i];
    } else if (ps !== rsegs[i]) {
      return { ok: false };
    }
  }
  if (psegs.length !== rsegs.length) return { ok: false };
  const staticCnt = psegs.filter((s) => !s.startsWith(":") && !s.startsWith("*")).length;
  return { ok: true, params, score: 1000 + staticCnt * 10 };
}

function dispatch(routes, req) {
  let best = null;
  for (const rt of routes) {
    if (rt.method.toUpperCase() !== req.method.toUpperCase()) continue;
    const m = matchPath(rt.path, req.path);
    if (m.ok && (!best || m.score > best.score)) {
      best = { rt, params: m.params, score: m.score };
    }
  }
  if (!best) return { status: 404, params: {}, log: [] };
  const log = [];
  let status = 200;
  let aborted = false;
  const mws = best.rt.middlewares || [];
  for (const mw of mws) {
    log.push("before:" + mw.name);
    if (mw.abort_if_header && !(req.headers && req.headers[mw.abort_if_header])) {
      status = mw.abort_status || 401;
      aborted = true;
      break;
    }
  }
  if (!aborted) {
    log.push("handler:" + best.rt.handler);
  }
  const ranCount = log.filter((x) => x.startsWith("before:")).length;
  for (let i = ranCount - 1; i >= 0; i--) {
    log.push("after:" + mws[i].name);
  }
  return { status, handler: aborted ? null : best.rt.handler, params: best.params, log };
}
module.exports = { dispatch };
"""
    pub = [{
        "routes": [
            {"method": "GET", "path": "/files/*filepath", "handler": "serve_file", "middlewares": [{"name": "log"}]},
            {"method": "GET", "path": "/users/:id/profile", "handler": "user_prof",
             "middlewares": [{"name": "log"}, {"name": "auth", "abort_if_header": "x-auth", "abort_status": 403}]},
        ],
        "requests": [
            {"method": "GET", "path": "/users/42/profile", "headers": {"x-auth": "1"}},
            {"method": "GET", "path": "/users/42/profile", "headers": {}},
            {"method": "GET", "path": "/files/docs/readme.md", "headers": {}},
        ],
    }]
    priv = [{
        "routes": [
            {"method": "GET", "path": "/v1/items/new", "handler": "new_item", "middlewares": []},
            {"method": "GET", "path": "/v1/items/:id", "handler": "get_item", "middlewares": [{"name": "m1"}]},
        ],
        "requests": [
            {"method": "GET", "path": "/v1/items/new", "headers": {}},
            {"method": "GET", "path": "/v1/items/99", "headers": {}},
            {"method": "POST", "path": "/v1/items/99", "headers": {}},
        ],
    }]
    return {
        "idx": 9, "split": "dev", "lang": "javascript", "slug": "gin-gonic/gin", "lic": "MIT", "exts": (".go",),
        "subtrack": "megarepo_port_go_to_js_gin", "operator": "transpile_disjoint",
        "contract": contract_js("main.js"), "edit_files": ["engine.js"],
        "starter": {"engine.js": s_eng, "main.js": s_main},
        "gold": {"engine.js": g_eng, "main.js": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "handover_windows": 2,
        "prompt": (
            "Port a Gin-style HTTP router and onion middleware engine from Go mega-repo `gin-gonic/gin` (`src://upstream/`) into JS (`dst://engine.js`). "
            "Support static segments (highest priority), `:param` segments, and `*wildcard` catch-all suffixes (with leading `/`), plus "
            "`before:<name>` -> `handler:<name>` (unless aborted on missing `abort_if_header`) -> reverse `after:<name>` execution."
        ),
    }


# =============================================================================
# 10B-10 (dev, C -> Rust): jgm/cmark — CommonMark Block/Inline AST & HTML Renderer
# =============================================================================

def _spec_10b_10_cmark_c_to_rs() -> dict[str, Any]:
    s_md = """pub fn render_markdown(md: &str) -> String {
    String::new()
}
"""
    s_main = """mod cmark;
use std::io::Read;

fn esc(s: &str) -> String {
    s.replace('\\\\', "\\\\\\\\").replace('"', "\\\\\\"").replace('\\n', "\\\\n")
}

fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).unwrap();
    let html = cmark::render_markdown(&s);
    println!("{{\\"html\\":\\"{}\\"}}", esc(&html));
}
"""
    g_md = """fn esc_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(c),
        }
    }
    out
}

fn render_inline(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut out = String::new();
    while i < n {
        if chars[i] == '`' {
            if let Some(j) = (i + 1..n).find(|&k| chars[k] == '`') {
                let inner: String = chars[i + 1..j].iter().collect();
                out.push_str("<code>");
                out.push_str(&esc_html(&inner));
                out.push_str("</code>");
                i = j + 1;
                continue;
            }
        }
        if i + 1 < n && chars[i] == '*' && chars[i + 1] == '*' {
            if let Some(j) = (i + 2..n.saturating_sub(1)).find(|&k| chars[k] == '*' && chars[k + 1] == '*') {
                let inner: String = chars[i + 2..j].iter().collect();
                out.push_str("<strong>");
                out.push_str(&render_inline(&inner));
                out.push_str("</strong>");
                i = j + 2;
                continue;
            }
        }
        if chars[i] == '*' {
            if let Some(j) = (i + 1..n).find(|&k| chars[k] == '*') {
                let inner: String = chars[i + 1..j].iter().collect();
                out.push_str("<em>");
                out.push_str(&render_inline(&inner));
                out.push_str("</em>");
                i = j + 1;
                continue;
            }
        }
        out.push_str(&esc_html(&chars[i].to_string()));
        i += 1;
    }
    out
}

pub fn render_markdown(md: &str) -> String {
    let lines: Vec<&str> = md.lines().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i].trim();
        if line.is_empty() {
            i += 1;
            continue;
        }
        if line.starts_with("```") {
            let mut body = Vec::new();
            i += 1;
            while i < lines.len() && !lines[i].trim().starts_with("```") {
                body.push(esc_html(lines[i]));
                i += 1;
            }
            if i < lines.len() { i += 1; }
            out.push(format!("<pre><code>{}</code></pre>", body.join("\\n")));
            continue;
        }
        let hashes = line.chars().take_while(|&c| c == '#').count();
        if (1..=6).contains(&hashes) && line[hashes..].starts_with(' ') {
            let txt = line[hashes + 1..].trim();
            out.push(format!("<h{}>{}</h{}>", hashes, render_inline(txt), hashes));
            i += 1;
            continue;
        }
        if line.starts_with("- ") {
            let mut items = Vec::new();
            while i < lines.len() && lines[i].trim().starts_with("- ") {
                let txt = lines[i].trim()[2..].trim();
                items.push(format!("<li>{}</li>", render_inline(txt)));
                i += 1;
            }
            out.push(format!("<ul>{}</ul>", items.join("")));
            continue;
        }
        let mut para = Vec::new();
        while i < lines.len() {
            let l = lines[i].trim();
            if l.is_empty() || l.starts_with('#') || l.starts_with("- ") || l.starts_with("```") {
                break;
            }
            para.push(l);
            i += 1;
        }
        out.push(format!("<p>{}</p>", render_inline(&para.join(" "))));
    }
    out.join("\\n")
}
"""
    pub = ["# Title *hi*\n\nHello **world** and `a<b`.\n\n- one\n- two\n"]
    priv = ["## Sec\n\n```\nx & y\n```\n\nPara line1\nline2\n"]
    return {
        "idx": 10, "split": "dev", "lang": "rust", "slug": "jgm/cmark", "lic": "BSD-2-Clause", "exts": (".c", ".h"),
        "subtrack": "megarepo_port_c_to_rust_cmark", "operator": "transpile_disjoint",
        "contract": contract_rust("main.rs"), "edit_files": ["cmark.rs"],
        "starter": {"cmark.rs": s_md, "main.rs": s_main},
        "gold": {"cmark.rs": g_md, "main.rs": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": True, "handover_windows": 2,
        "prompt": (
            "Port a CommonMark block & inline parser/HTML renderer from C mega-repo `jgm/cmark` (`src://upstream/`) into Rust (`dst://cmark.rs`). "
            "Support ATX headings (`#`..`######`), unordered lists (`- `), fenced code blocks (```` ``` ````), paragraphs, inline `` `code` ``, "
            "inline `**strong**`, `*em*`, and HTML escaping (`&`, `<`, `>`)."
        ),
    }


# =============================================================================
# 10B-11 (train, Python): hapijs/joi — F2/F3 Validation Rule-Tree BTA & Compiler-Generator
# =============================================================================

def _spec_10b_11_f23_joi_py() -> dict[str, Any]:
    s_spec = '''"""Futamura F2/F3 Validation Rule-Tree Specializer & Compiler-Generator."""

def specialize_rules(rules: list[dict], static_env: dict) -> list[dict]:
    return []

def compile_validator_gen(rule_templates: list[dict], static_env: dict) -> dict:
    return {"ir": [], "folded_count": 0}

def eval_ir(ir: list[dict], record: dict) -> dict:
    return {"ok": False, "errors": ["unimplemented"]}
'''
    s_main = '''import json, sys
from specializer import compile_validator_gen, eval_ir

def main() -> None:
    req = json.loads(sys.stdin.read())
    comp = compile_validator_gen(req["rules"], req["static_env"])
    checks = [eval_ir(comp["ir"], rec) for rec in req["records"]]
    print(json.dumps({"compiled": comp, "checks": checks}, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
    g_spec = '''"""Futamura F2/F3 Validation Rule-Tree Specializer & Compiler-Generator."""

def _resolve_bound(bound, static_env: dict):
    if isinstance(bound, dict) and "env" in bound:
        k = bound["env"]
        if k in static_env:
            return static_env[k], True
        return bound, False
    return bound, True

def specialize_rules(rules: list[dict], static_env: dict) -> tuple[list[dict], int]:
    ir: list[dict] = []
    folded = 0
    for r in rules:
        if "when_env" in r:
            k = r["when_env"]
            if k in static_env:
                folded += 1
                if not bool(static_env[k]):
                    continue
        op = r["op"]
        field = r["field"]
        if op == "range":
            lo, lo_s = _resolve_bound(r["lo"], static_env)
            hi, hi_s = _resolve_bound(r["hi"], static_env)
            if lo_s:
                folded += 1
            if hi_s:
                folded += 1
            ir.append({"op": "RANGE", "field": field, "lo": lo, "hi": hi})
        elif op == "in_set":
            vals, vs = _resolve_bound(r["values"], static_env)
            if vs:
                folded += 1
            ir.append({"op": "IN", "field": field, "values": vals})
        elif op == "prefix":
            pref, ps = _resolve_bound(r["value"], static_env)
            if ps:
                folded += 1
            ir.append({"op": "PREFIX", "field": field, "value": pref})
    return ir, folded

def compile_validator_gen(rule_templates: list[dict], static_env: dict) -> dict:
    ir, folded = specialize_rules(rule_templates, static_env)
    return {"ir": ir, "folded_count": folded}

def eval_ir(ir: list[dict], record: dict) -> dict:
    errors: list[str] = []
    for ins in ir:
        f = ins["field"]
        if f not in record:
            errors.append(f"{f}:missing")
            continue
        v = record[f]
        op = ins["op"]
        if op == "RANGE":
            if not (ins["lo"] <= v <= ins["hi"]):
                errors.append(f"{f}:range")
        elif op == "IN":
            if v not in ins["values"]:
                errors.append(f"{f}:in_set")
        elif op == "PREFIX":
            if not isinstance(v, str) or not v.startswith(ins["value"]):
                errors.append(f"{f}:prefix")
    return {"ok": len(errors) == 0, "errors": errors}
'''
    pub = [{
        "rules": [
            {"op": "range", "field": "age", "lo": {"env": "min_age"}, "hi": 120},
            {"op": "in_set", "field": "tier", "values": {"env": "tiers"}},
            {"op": "prefix", "field": "sku", "value": {"env": "sku_pref"}, "when_env": "strict_sku"},
        ],
        "static_env": {"min_age": 18, "tiers": ["pro", "ent"], "sku_pref": "US-", "strict_sku": True},
        "records": [{"age": 25, "tier": "pro", "sku": "US-99"}, {"age": 15, "tier": "free", "sku": "EU-1"}],
    }]
    priv = [{
        "rules": [
            {"op": "range", "field": "qty", "lo": 1, "hi": {"env": "max_qty"}},
            {"op": "prefix", "field": "code", "value": "X-", "when_env": "check_code"},
        ],
        "static_env": {"max_qty": 50, "check_code": False},
        "records": [{"qty": 50, "code": "ANY"}, {"qty": 51}],
    }]
    return {
        "idx": 11, "split": "train", "lang": "python", "slug": "hapijs/joi", "lic": "BSD-3-Clause", "exts": (".js",),
        "subtrack": "megarepo_futamura_f23_joi_rules", "operator": "futamura_f23_specialize",
        "contract": contract_py("main.py"), "edit_files": ["specializer.py"],
        "starter": {"specializer.py": s_spec, "main.py": s_main},
        "gold": {"specializer.py": g_spec, "main.py": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "handover_windows": 2,
        "prompt": (
            "Grounded in mega-repo `hapijs/joi` (`src://upstream/`), implement a Futamura F2/F3 validation rule-tree specializer "
            "and residual IR evaluator in `dst://specializer.py`:\n"
            "- `compile_validator_gen(rule_templates, static_env)`: statically evaluate `when_env` guards (dropping false-guarded rules), "
            "fold `{\"env\": key}` bounds against `static_env`, count folded static sites (`folded_count`), and emit compact residual IR (`RANGE`, `IN`, `PREFIX`).\n"
            "- `eval_ir(ir, record)`: evaluate residual IR on unseen dynamic records returning `{\"ok\": bool, \"errors\": [...]}`."
        ),
    }


# =============================================================================
# 10B-12 (train, JS): rollup/rollup — F2/F3 Module Graph Constant-Folding & Tree-Shaking PE
# =============================================================================

def _spec_10b_12_f23_rollup_js() -> dict[str, Any]:
    s_pe = """// Futamura F2/F3 module-graph partial evaluator & tree-shaker.
function specializeBundle(modules, entry, staticDefines) {
  return { keptModules: [], ir: [] };
}
function evalBundle(ir, dynEnv) {
  return {};
}
module.exports = { specializeBundle, evalBundle };
"""
    s_main = """const fs = require("fs");
const { specializeBundle, evalBundle } = require("./pe");
const req = JSON.parse(fs.readFileSync(0, "utf8"));
const spec = specializeBundle(req.modules, req.entry, req.staticDefines || {});
const runs = req.dynEnvs.map((env) => evalBundle(spec.ir, env));
process.stdout.write(JSON.stringify({ spec, runs }) + "\\n");
"""
    g_pe = """// Futamura F2/F3 module-graph partial evaluator & tree-shaker.
function foldExpr(expr, env) {
  if (expr.op === "const") return expr;
  if (expr.op === "var") {
    return Object.prototype.hasOwnProperty.call(env, expr.name) ? { op: "const", val: env[expr.name] } : expr;
  }
  if (expr.op === "add" || expr.op === "mul") {
    const a = foldExpr(expr.a, env);
    const b = foldExpr(expr.b, env);
    if (a.op === "const" && b.op === "const") {
      return { op: "const", val: expr.op === "add" ? a.val + b.val : a.val * b.val };
    }
    return { op: expr.op, a, b };
  }
  if (expr.op === "if") {
    const c = foldExpr(expr.cond, env);
    if (c.op === "const") {
      return foldExpr(c.val ? expr.then : expr.else, env);
    }
    return { op: "if", cond: c, then: foldExpr(expr.then, env), else: foldExpr(expr.else, env) };
  }
  return expr;
}

function collectRefs(expr, out) {
  if (expr.op === "var") out.add(expr.name);
  else if (expr.op === "add" || expr.op === "mul") { collectRefs(expr.a, out); collectRefs(expr.b, out); }
  else if (expr.op === "if") { collectRefs(expr.cond, out); collectRefs(expr.then, out); collectRefs(expr.else, out); }
}

function specializeBundle(modules, entry, staticDefines) {
  const byId = {};
  for (const m of modules) byId[m.id] = m;
  const env = Object.assign({}, staticDefines);
  const folded = {};
  const visited = new Set();
  const order = [];
  function visit(id) {
    if (visited.has(id) || !byId[id]) return;
    visited.add(id);
    const m = byId[id];
    const fexpr = foldExpr(m.expr, env);
    const refs = new Set();
    collectRefs(fexpr, refs);
    for (const dep of m.imports || []) {
      if (refs.has(dep) && byId[dep]) visit(dep);
    }
    // Re-fold using any constant-folded dependencies
    const f2 = foldExpr(fexpr, env);
    if (f2.op === "const") env[id] = f2.val;
    folded[id] = f2;
    order.push(id);
  }
  visit(entry);
  return {
    keptModules: order,
    ir: order.map((id) => ({ id, expr: folded[id] })),
  };
}

function evalExpr(expr, env) {
  if (expr.op === "const") return expr.val;
  if (expr.op === "var") return env[expr.name];
  if (expr.op === "add") return evalExpr(expr.a, env) + evalExpr(expr.b, env);
  if (expr.op === "mul") return evalExpr(expr.a, env) * evalExpr(expr.b, env);
  if (expr.op === "if") return evalExpr(expr.cond, env) ? evalExpr(expr.then, env) : evalExpr(expr.else, env);
  return 0;
}

function evalBundle(ir, dynEnv) {
  const env = Object.assign({}, dynEnv);
  let last = 0;
  for (const step of ir) {
    last = evalExpr(step.expr, env);
    env[step.id] = last;
  }
  return { result: last };
}
module.exports = { specializeBundle, evalBundle };
"""
    pub = [{
        "entry": "app",
        "staticDefines": {"PROD": 1, "SCALE": 3},
        "modules": [
            {"id": "debug_mod", "imports": [], "expr": {"op": "const", "val": 999}},
            {"id": "k_mod", "imports": [], "expr": {"op": "mul", "a": {"op": "var", "name": "SCALE"}, "b": {"op": "const", "val": 4}}},
            {"id": "app", "imports": ["debug_mod", "k_mod"], "expr": {
                "op": "if", "cond": {"op": "var", "name": "PROD"},
                "then": {"op": "add", "a": {"op": "var", "name": "k_mod"}, "b": {"op": "var", "name": "x"}},
                "else": {"op": "var", "name": "debug_mod"},
            }},
        ],
        "dynEnvs": [{"x": 5}, {"x": 20}],
    }]
    priv = [{
        "entry": "main",
        "staticDefines": {"FLAG": 0},
        "modules": [
            {"id": "dead", "imports": [], "expr": {"op": "const", "val": 77}},
            {"id": "live", "imports": [], "expr": {"op": "mul", "a": {"op": "var", "name": "y"}, "b": {"op": "const", "val": 2}}},
            {"id": "main", "imports": ["dead", "live"], "expr": {
                "op": "if", "cond": {"op": "var", "name": "FLAG"},
                "then": {"op": "var", "name": "dead"},
                "else": {"op": "add", "a": {"op": "var", "name": "live"}, "b": {"op": "const", "val": 1}},
            }},
        ],
        "dynEnvs": [{"y": 10}, {"y": -3}],
    }]
    return {
        "idx": 12, "split": "train", "lang": "javascript", "slug": "rollup/rollup", "lic": "MIT", "exts": (".ts", ".js"),
        "subtrack": "megarepo_futamura_f23_rollup_treeshake", "operator": "futamura_f23_specialize",
        "contract": contract_js("main.js"), "edit_files": ["pe.js"],
        "starter": {"pe.js": s_pe, "main.js": s_main},
        "gold": {"pe.js": g_pe, "main.js": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "handover_windows": 2,
        "prompt": (
            "Grounded in mega-repo `rollup/rollup` (`src://upstream/`, 50+ TS files), implement a Futamura F2/F3 module-graph "
            "constant-folding and dead-branch tree-shaking partial evaluator in `dst://pe.js` (`specializeBundle` + `evalBundle`). "
            "Statically fold `const`/`var`/`add`/`mul`/`if` against `staticDefines`, prune unreferenced dead imports after branch folding, "
            "propagate constant module exports, and evaluate the residual IR on unseen dynamic environments."
        ),
    }


# =============================================================================
# 10B-13 (train, Go): go-gorm/gorm — F2/F3 Relational Query Predicate BTA & Residual Compiler
# =============================================================================

def _spec_10b_13_f23_gorm_go() -> dict[str, Any]:
    s_mod = "module gormpe\n\ngo 1.24\n"
    s_pe = """package main

type Clause struct {
	Col   string `json:"col"`
	Op    string `json:"op"`
	Param string `json:"param"`
}

func SpecializeQuery(clauses []Clause, staticParams map[string]int) ([]map[string]any, int) {
	return []map[string]any{}, 0
}

func EvalQuery(plan []map[string]any, dynParams map[string]int, rows []map[string]int) []int {
	return []int{}
}
"""
    s_main = """package main

import (
	"encoding/json"
	"io"
	"os"
)

type Req struct {
	Clauses      []Clause         `json:"clauses"`
	StaticParams map[string]int   `json:"static_params"`
	DynRuns      []map[string]int `json:"dyn_runs"`
	Rows         []map[string]int `json:"rows"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req Req
	_ = json.Unmarshal(raw, &req)
	plan, folded := SpecializeQuery(req.Clauses, req.StaticParams)
	runs := make([][]int, 0, len(req.DynRuns))
	for _, dp := range req.DynRuns {
		runs = append(runs, EvalQuery(plan, dp, req.Rows))
	}
	b, _ := json.Marshal(map[string]any{"plan": plan, "folded": folded, "runs": runs})
	os.Stdout.Write(append(b, '\\n'))
}
"""
    g_pe = """package main

type Clause struct {
	Col   string `json:"col"`
	Op    string `json:"op"`
	Param string `json:"param"`
}

func SpecializeQuery(clauses []Clause, staticParams map[string]int) ([]map[string]any, int) {
	plan := make([]map[string]any, 0, len(clauses))
	folded := 0
	for _, c := range clauses {
		if v, ok := staticParams[c.Param]; ok {
			folded++
			plan = append(plan, map[string]any{"col": c.Col, "op": c.Op, "bound": "const", "val": v})
		} else {
			plan = append(plan, map[string]any{"col": c.Col, "op": c.Op, "bound": "dyn", "param": c.Param})
		}
	}
	return plan, folded
}

func EvalQuery(plan []map[string]any, dynParams map[string]int, rows []map[string]int) []int {
	matched := make([]int, 0)
	for _, row := range rows {
		ok := true
		for _, p := range plan {
			col := p["col"].(string)
			op := p["op"].(string)
			rv := row[col]
			var rhs int
			if p["bound"].(string) == "const" {
				rhs = p["val"].(int)
			} else {
				rhs = dynParams[p["param"].(string)]
			}
			switch op {
			case "eq":
				if rv != rhs { ok = false }
			case "gte":
				if rv < rhs { ok = false }
			case "lte":
				if rv > rhs { ok = false }
			case "gt":
				if rv <= rhs { ok = false }
			}
			if !ok { break }
		}
		if ok {
			matched = append(matched, row["id"])
		}
	}
	return matched
}
"""
    pub = [{
        "clauses": [
            {"col": "tenant", "op": "eq", "param": "tenant_id"},
            {"col": "score", "op": "gte", "param": "min_score"},
            {"col": "age", "op": "lte", "param": "max_age"},
        ],
        "static_params": {"tenant_id": 7, "max_age": 40},
        "dyn_runs": [{"min_score": 80}, {"min_score": 95}],
        "rows": [
            {"id": 1, "tenant": 7, "score": 85, "age": 30},
            {"id": 2, "tenant": 7, "score": 98, "age": 35},
            {"id": 3, "tenant": 9, "score": 99, "age": 25},
            {"id": 4, "tenant": 7, "score": 99, "age": 45},
        ],
    }]
    priv = [{
        "clauses": [
            {"col": "region", "op": "eq", "param": "r"},
            {"col": "price", "op": "gt", "param": "floor"},
        ],
        "static_params": {"r": 2},
        "dyn_runs": [{"floor": 100}, {"floor": 250}],
        "rows": [
            {"id": 10, "region": 2, "price": 150},
            {"id": 11, "region": 2, "price": 300},
            {"id": 12, "region": 1, "price": 500},
        ],
    }]
    return {
        "idx": 13, "split": "train", "lang": "go", "slug": "go-gorm/gorm", "lic": "MIT", "exts": (".go",),
        "subtrack": "megarepo_futamura_f23_gorm_query_pe", "operator": "futamura_f23_specialize",
        "contract": contract_go("main.go"), "edit_files": ["pe.go"],
        "starter": {"go.mod": s_mod, "pe.go": s_pe, "main.go": s_main},
        "gold": {"go.mod": s_mod, "pe.go": g_pe, "main.go": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "handover_windows": 2,
        "prompt": (
            "Grounded in mega-repo `go-gorm/gorm` (`src://upstream/`, 50+ Go files), implement a Futamura F2/F3 relational query "
            "BTA specializer (`SpecializeQuery`) and residual plan executor (`EvalQuery`) in `dst://pe.go`. Bind static params into "
            "`bound:\"const\"` plan nodes (counting `folded`), keep dynamic params as `bound:\"dyn\"`, and return matching row `id`s across dynamic runs."
        ),
    }


# =============================================================================
# 10B-14 (dev, Rust): hyperium/hyper — F2/F3 HTTP/1.1 Header-Router PE & Self-Applied Compiler
# =============================================================================

def _spec_10b_14_f23_hyper_rs() -> dict[str, Any]:
    s_pe = """pub struct RouteSpec {
    pub method: String,
    pub prefix: String,
    pub req_header: Option<(String, String)>,
    pub backend: String,
}

pub fn specialize_and_route(
    static_env: &[(String, String)],
    routes: &[RouteSpec],
    requests: &[(String, String, Vec<(String, String)>)],
) -> (usize, Vec<String>) {
    (0, vec![])
}
"""
    s_main = """mod router_pe;
use std::io::Read;

fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).unwrap();
    let mut static_env = Vec::new();
    let mut routes = Vec::new();
    let mut requests = Vec::new();
    for line in s.lines() {
        let parts: Vec<&str> = line.split('|').collect();
        if parts.is_empty() { continue; }
        match parts[0] {
            "ENV" => static_env.push((parts[1].to_string(), parts[2].to_string())),
            "ROUTE" => {
                let rh = if parts[3].is_empty() { None } else {
                    let kv: Vec<&str> = parts[3].split('=').collect();
                    Some((kv[0].to_string(), kv[1].to_string()))
                };
                routes.push(router_pe::RouteSpec {
                    method: parts[1].to_string(),
                    prefix: parts[2].to_string(),
                    req_header: rh,
                    backend: parts[4].to_string(),
                });
            }
            "REQ" => {
                let mut hdrs = Vec::new();
                if parts.len() > 3 && !parts[3].is_empty() {
                    for kv in parts[3].split(',') {
                        let ab: Vec<&str> = kv.split('=').collect();
                        hdrs.push((ab[0].to_string(), ab[1].to_string()));
                    }
                }
                requests.push((parts[1].to_string(), parts[2].to_string(), hdrs));
            }
            _ => {}
        }
    }
    let (folded, outs) = router_pe::specialize_and_route(&static_env, &routes, &requests);
    let outs_json = outs.iter().map(|x| format!("\\"{}\\"", x)).collect::<Vec<_>>().join(",");
    println!("{{\\"folded\\":{},\\"routed\\":[{}]}}", folded, outs_json);
}
"""
    g_pe = """use std::collections::HashMap;

pub struct RouteSpec {
    pub method: String,
    pub prefix: String,
    pub req_header: Option<(String, String)>,
    pub backend: String,
}

struct ResidualRoute {
    method: String,
    prefix: String,
    req_header: Option<(String, String)>,
    backend: String,
}

pub fn specialize_and_route(
    static_env: &[(String, String)],
    routes: &[RouteSpec],
    requests: &[(String, String, Vec<(String, String)>)],
) -> (usize, Vec<String>) {
    let env_map: HashMap<&str, &str> = static_env.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let mut folded = 0usize;
    let mut residual = Vec::new();
    for rt in routes {
        let mut pref = rt.prefix.clone();
        for (k, v) in &env_map {
            let tok = format!("${{{}}}", k);
            if pref.contains(&tok) {
                pref = pref.replace(&tok, v);
                folded += 1;
            }
        }
        let mut req_h = rt.req_header.clone();
        if let Some((hk, hv)) = &req_h {
            if let Some(sv) = env_map.get(hk.as_str()) {
                folded += 1;
                if sv != &hv.as_str() {
                    continue; // Statically pruned dead route
                }
                req_h = None; // Statically satisfied header guard
            }
        }
        residual.push(ResidualRoute {
            method: rt.method.to_ascii_uppercase(),
            prefix: pref,
            req_header: req_h,
            backend: rt.backend.clone(),
        });
    }
    // Longest prefix wins
    residual.sort_by(|a, b| b.prefix.len().cmp(&a.prefix.len()));
    let mut out = Vec::with_capacity(requests.len());
    for (m, path, hdrs) in requests {
        let mu = m.to_ascii_uppercase();
        let mut chosen = "404".to_string();
        for r in &residual {
            if r.method != mu || !path.starts_with(&r.prefix) {
                continue;
            }
            if let Some((hk, hv)) = &r.req_header {
                let ok = hdrs.iter().any(|(k, v)| k.eq_ignore_ascii_case(hk) && v == hv);
                if !ok { continue; }
            }
            chosen = r.backend.clone();
            break;
        }
        out.push(chosen);
    }
    (folded, out)
}
"""
    pub = [
        "ENV|VER|v2\nENV|REGION|us\n"
        "ROUTE|GET|/${VER}/users|REGION=us|users_us\n"
        "ROUTE|GET|/${VER}/users|REGION=eu|users_eu\n"
        "ROUTE|GET|/${VER}/users/admin|x-role=adm|admin_svc\n"
        "REQ|GET|/v2/users/42|\n"
        "REQ|GET|/v2/users/admin/1|X-Role=adm\n"
        "REQ|POST|/v2/users/42|\n"
    ]
    priv = [
        "ENV|API|api\nENV|TIER|pro\n"
        "ROUTE|POST|/${API}/jobs|TIER=free|free_q\n"
        "ROUTE|POST|/${API}/jobs|TIER=pro|pro_q\n"
        "ROUTE|POST|/${API}/jobs/urgent|x-prio=high|urgent_q\n"
        "REQ|POST|/api/jobs/urgent|X-PRIO=high\n"
        "REQ|POST|/api/jobs/urgent|\n"
    ]
    return {
        "idx": 14, "split": "dev", "lang": "rust", "slug": "hyperium/hyper", "lic": "MIT", "exts": (".rs",),
        "subtrack": "megarepo_futamura_f23_hyper_router", "operator": "futamura_f23_specialize",
        "contract": contract_rust("main.rs"), "edit_files": ["router_pe.rs"],
        "starter": {"router_pe.rs": s_pe, "main.rs": s_main},
        "gold": {"router_pe.rs": g_pe, "main.rs": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": True, "handover_windows": 3,
        "prompt": (
            "Grounded in mega-repo `hyperium/hyper` (`src://upstream/`, 50+ Rust files), implement a Futamura F2/F3 HTTP/1.1 "
            "header-router partial evaluator & residual matcher in `dst://router_pe.rs` (using chained `context.handover` windows cleanly). "
            "Substitute `${KEY}` templates in route prefixes against `static_env`, statically prune routes whose header guard mismatches `static_env` "
            "(and eliminate satisfied static guards, counting `folded`), sort residual routes by longest prefix, and match dynamic requests case-insensitively on header names (returning `\"404\"` on miss)."
        ),
    }


ALL_10B_SPEC_FNS = (
    _spec_10b_01_fastapi_py,
    _spec_10b_02_zod_js,
    _spec_10b_03_zap_go,
    _spec_10b_04_petgraph_rs,
    _spec_10b_05_sanic_py,
    _spec_10b_06_sqlfluff_py_to_rs,
    _spec_10b_07_ajv_js_to_go,
    _spec_10b_08_toml_rs_to_py,
    _spec_10b_09_gin_go_to_js,
    _spec_10b_10_cmark_c_to_rs,
    _spec_10b_11_f23_joi_py,
    _spec_10b_12_f23_rollup_js,
    _spec_10b_13_f23_gorm_go,
    _spec_10b_14_f23_hyper_rs,
)


def mine_track_10b(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify all 14 Track 10B Mega-Repo TransformRepoEnv tasks (10 train / 4 dev)."""
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 10B] Mining 14 Mega-Repo (50-110+ files) Chained-Handover Tasks (10 train / 4 dev) ===", flush=True)
    for fn in ALL_10B_SPEC_FNS:
        sp = fn()
        slug = sp["slug"]
        split = sp["split"]
        lang = sp["lang"]
        idx = sp["idx"]
        with clone_strict_oss_repo_w10(slug, sp["lic"], out_dir, used_repos) as (rdir, prov, _lic_txt):
            up_files = collect_mega_repo_files(
                rdir,
                exts=sp["exts"],
                min_files=45,
                max_files=95,
                max_file_bytes=4_500,
                max_total_bytes=220_000,
                prefix="upstream/",
            )
            tid = f"s10-w10-t10b-{idx:02d}-{lang}-{slug_id(slug).replace('_', '-')}"

            def _to_bytes(inp: Any) -> bytes:
                if sp.get("raw_stdin"):
                    return str(inp).encode("utf-8")
                return json.dumps(inp, separators=(",", ":")).encode("utf-8")

            pub_cases = [
                observe_cli_case_live(sp["gold"], sp["contract"], stdin_bytes=_to_bytes(inp), stdout_codec="json", out_dir=out_dir)
                for inp in sp["pub_inputs"]
            ]
            priv_cases = [
                observe_cli_case_live(sp["gold"], sp["contract"], stdin_bytes=_to_bytes(inp), stdout_codec="json", out_dir=out_dir)
                for inp in sp["priv_inputs"]
            ]

            ws_rel, ws_sha, ws_bytes = write_artifact_tar_gz(up_files, out_dir, f"{tid}_src")
            st_files = {k: v.encode("utf-8") for k, v in sp["starter"].items()}
            st_rel, _st_sha, _st_bytes = write_artifact_tar_gz(st_files, out_dir, f"{tid}_starter")

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": split,
                "track": TRACK10B_NAME,
                "subtrack": sp["subtrack"],
                "operator": sp["operator"],
                "engine_family": f"megarepo_{sp['operator']}_{lang}",
                "env_type": "TransformRepoEnv",
                "lineage": LINEAGE,
                "language": lang,
                "source_language": lang,
                "oss_repo": prov["repo"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "upstream_source_files": prov["upstream_source_files"],
                "file_count": len(up_files),
                "dst_file_count": len(sp["starter"]),
                "workspace_bytes": ws_bytes,
                "workspace_tar_sha256": ws_sha,
                "provenance": [prov],
                "prompt": sp["prompt"],
                "verifier": {
                    "kind": "repo_transform_cli",
                    "workspace_tar_gz": ws_rel,
                    "target_starter_tar_gz": st_rel,
                    "target_contract": sp["contract"],
                    "target_edit_files": sp["edit_files"],
                    "public_cases": pub_cases,
                    "private_cases": priv_cases,
                },
            }
            assert classify_interactive_env(row) == "large_repo_loop"

            read_files = [f"dst://{k}" for k in sorted(sp["starter"])]
            write_files = {f"dst://{k}": sp["gold"][k] for k in sp["edit_files"]}
            ho_windows = int(sp.get("handover_windows", 2))
            gold_plan: list[dict[str, Any]] = [
                {"thinking": "Window 1: map mega-repo layout with repo.atlas.", "tool": "repo.atlas", "args": {"root": "src://"}},
                {"thinking": "Read starter files in dst://.", "parallel_reads": read_files},
                {"thinking": "Run baseline public test suite.", "tool": "repo.run_test", "args": {}},
                {
                    "thinking": "Hand over into fresh Window 2 with compact architectural state.",
                    "tool": "context.handover",
                    "args": {"state": f"Explored {len(up_files)}-file mega-repo {slug} and baseline dst:// tests. Next: implement {sp['edit_files']}."},
                },
                {"thinking": f"Window 2: write complete {sp['subtrack']} implementation.", "write_files": write_files},
            ]
            if ho_windows >= 3:
                gold_plan.append({
                    "thinking": "Hand over into Window 3 for final verification & submission.",
                    "tool": "context.handover",
                    "args": {"state": f"Wrote {sp['edit_files']} in dst://. Next: run repo.run_test and submit verified solution."},
                })
            gold_plan.extend([
                {"thinking": "Re-run public test suite to verify exact JSON outputs.", "tool": "repo.run_test", "args": {}},
                {"thinking": "All public tests passed cleanly. Submitting finalized implementation.", "submit": f"Completed {sp['subtrack']}."},
            ])
            neg_plan = [{"thinking": "Submit unmodified starter baseline as negative control.", "submit": "Unmodified starter."}]

            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=16)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)
            ho_cnt = max(0, len(gr.get("segments") or []) - 1)
            if ho_cnt < ho_windows - 1:
                raise RuntimeError(f"{tid}: expected handover_count >= {ho_windows - 1}, got {ho_cnt}")

            if split == "train":
                train_rows.append(row)
            else:
                dev_rows.append(row)

            used_repos.add(normalize_repo_url(slug))
            verif_log.append({
                "id": tid,
                "track": "10B",
                "subtrack": sp["subtrack"],
                "split": split,
                "env_type": "TransformRepoEnv",
                "language": lang,
                "oss_repo": prov["repo"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "packed_src_files": len(up_files),
                "upstream_source_files": prov["upstream_source_files"],
                "handover_count": ho_cnt,
                "gold_passed": gr["passed"],
                "gold_score": round(gr["score"], 4),
                "neg_rejected": not nr["passed"],
                "neg_score": round(nr["score"], 4),
            })
            print(
                f"  [10B {idx:02d}/14] {split:5s} {lang:10s} files={len(up_files):3d} ho={ho_cnt} "
                f"{tid:40s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        gc.collect()

    return train_rows, dev_rows, verif_log
