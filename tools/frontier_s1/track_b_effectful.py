"""Track B: Effectful & Stateful Specialization (7 Train + 2 strictly disjoint Dev).

Specializes real-OSS stateful/effectful programs (HTTP routers, RFC 6902 patchers, CSV ETL
sharders, .env/INI compilers, HTTP proxy-chain gates, SQL DDL firewalls, HMAC session verifiers)
over static policies/configs while preserving exact observable I/O effects (`world_sha256`,
created/mutated files, `stdout`, `stderr`, exact `exit` codes) + residual compactness:
  Train:
    B1. snd/url-pattern (MIT)              — HTTP Router + middleware audit logger (JS -> Go)
    B2. stefankoegl/python-json-patch (BSD-3-Clause) — RFC 6902 config migration pipeline (Py -> Go)
    B3. d3/d3-dsv (ISC)                    — CSV stream ETL & sharding filter (JS -> C)
    B4. motdotla/dotenv (BSD-2-Clause)     — .env loader & secret redactor (JS -> Go)
    B5. npm/ini (ISC)                      — INI merger & policy validator (JS -> Go)
    B6. jshttp/forwarded (MIT)             — HTTP X-Forwarded-For proxy access gate (JS -> C)
    B7. andialbrecht/sqlparse (BSD-3-Clause) — SQL statement splitter & DDL firewall (Py -> Go)
  Dev (strictly disjoint OSS repos):
    B8. bottlepy/bottle (MIT)              — Bottle Router + file-backed KV service (Py -> Go)
    B9. pallets/itsdangerous (BSD-3-Clause) — HMAC token verifier & session audit pipeline (Py -> Go)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from frontier_s1.common import (
    b64_text,
    capture_oracle_cases,
    ensure_oss_repo,
    find_license_file,
)
from frontier_s1.verifiers import build_performance_spec

TRACK_NAME = "effectful_stateful_specialization"


def _c_contract() -> dict[str, Any]:
    return {
        "language": "c",
        "entry": "main.c",
        "build_cmd": ["/usr/bin/cc", "-O2", "-static", "/target/main.c", "-o", "/out/program"],
        "run_interface": {"kind": "cli", "exports": []},
    }


def _go_contract() -> dict[str, Any]:
    return {
        "language": "go",
        "entry": "main.go",
        "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "/target/main.go"],
        "run_interface": {"kind": "cli", "exports": []},
    }


def _py_cmd(entry: str = "run_pipeline.py") -> dict[str, Any]:
    return {"language": "python", "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}


def _js_cmd(entry: str = "run_pipeline.js") -> dict[str, Any]:
    return {"language": "javascript", "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}


def _copy_files(repo_dir: Path, rel_paths: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in rel_paths:
        out[rel] = (repo_dir / rel).read_text(encoding="utf-8")
    _, lic = find_license_file(repo_dir)
    out["LICENSE"] = lic
    return out


def _build_track_b_row(
    *,
    task_id: str,
    split: str,
    engine_family: str,
    source_language: str,
    target_contract: dict[str, Any],
    source_cmd: dict[str, Any],
    provenance: list[dict[str, str]],
    workspace_files: dict[str, str],
    pub_raw: list[dict[str, Any]],
    priv_raw: list[dict[str, Any]],
    prompt: str,
    perf_seed: int,
    optimality: dict[str, Any],
    require_stderr_or_nonzero: bool = True,
) -> dict[str, Any]:
    pub_cases = capture_oracle_cases(
        workspace_files, source_cmd, pub_raw,
        include_public_manifest=True, allow_nonzero=True,
    )
    priv_cases = capture_oracle_cases(
        workspace_files, source_cmd, priv_raw,
        include_public_manifest=False, allow_nonzero=True,
    )
    all_cases = [*pub_cases, *priv_cases]
    # Measure performance on 2 clean cases (or first 2 cases)
    perf_indices = [0, len(pub_cases)] if len(all_cases) >= 2 else [0]
    perf_spec = build_performance_spec(
        workspace_files, source_cmd, perf_indices,
        pairs=6, seed=perf_seed, reward_artifact_size=True,
    )
    primary = provenance[0]
    return {
        "id": task_id,
        "task_id": task_id,
        "split": split,
        "track": TRACK_NAME,
        "operator": "effectful_stateful_specialize",
        "engine_family": engine_family,
        "lineage": "frontier_s1_compositional_futamura",
        "language": target_contract["language"],
        "source_language": source_language,
        "source_entry": source_cmd["entry"],
        "source_cmd": source_cmd,
        "oss_repo": primary["repo"],
        "oss_commit": primary["revision"],
        "oss_license": primary["license"],
        "provenance": provenance,
        "prompt": prompt,
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_contract": target_contract,
            "public_cases": pub_cases,
            "private_cases": priv_cases,
            "expose_public_cli_worlds": True,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "performance": perf_spec,
            "frontier_s1": {
                "mode": "effectful_specialization",
                "require_world_mutation": True,
                "require_stderr_or_nonzero": require_stderr_or_nonzero,
                "optimality": optimality,
            },
        },
    }


# ---------------------------------------------------------------------------
# B1 (Train): snd/url-pattern (MIT) — HTTP Router + Middleware Audit Pipeline
# ---------------------------------------------------------------------------
def _task_b1_urlpattern_router_go() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("url-pattern", "https://github.com/snd/url-pattern.git")
    ws = _copy_files(repo_dir, ["lib/url-pattern.js"])
    static_cfg = {
        "api_token": "tok_prod_99",
        "routes": [
            {"name": "user_item", "pattern": "/api/users/:uid/orders/:oid", "auth": True},
            {"name": "health", "pattern": "/health/:zone", "auth": False},
            {"name": "docs", "pattern": "/docs/*", "auth": False},
        ],
    }
    ws["routes.json"] = json.dumps(static_cfg, indent=2) + "\n"
    ws["run_pipeline.js"] = (
        "const fs = require('fs');\n"
        "const path = require('path');\n"
        "const UrlPattern = require('./lib/url-pattern.js');\n"
        "const cfg = JSON.parse(fs.readFileSync(path.join(__dirname, 'routes.json'), 'utf8'));\n"
        "const compiled = cfg.routes.map(r => ({...r, matcher: new UrlPattern(r.pattern)}));\n"
        "const reqs = fs.readFileSync('requests.jsonl', 'utf8').trim().split('\\n').filter(Boolean).map(JSON.parse);\n"
        "const audit = [];\n"
        "let okCount = 0, unauthCount = 0, notFound = 0;\n"
        "for (const rq of reqs) {\n"
        "  let matched = null, params = null;\n"
        "  for (const r of compiled) {\n"
        "    const m = r.matcher.match(rq.path);\n"
        "    if (m) { matched = r; params = m; break; }\n"
        "  }\n"
        "  if (!matched) {\n"
        "    notFound++;\n"
        "    audit.push(JSON.stringify({id: rq.id, status: 404, route: 'none'}));\n"
        "  } else if (matched.auth && rq.token !== cfg.api_token) {\n"
        "    unauthCount++;\n"
        "    audit.push(JSON.stringify({id: rq.id, status: 401, route: matched.name}));\n"
        "  } else {\n"
        "    okCount++;\n"
        "    audit.push(JSON.stringify({id: rq.id, status: 200, route: matched.name, params}));\n"
        "  }\n"
        "}\n"
        "fs.writeFileSync('audit.jsonl', audit.join('\\n') + (audit.length ? '\\n' : ''), 'utf8');\n"
        "process.stdout.write(JSON.stringify({ok: okCount, unauth: unauthCount, not_found: notFound}) + '\\n');\n"
        "if (unauthCount > 0) {\n"
        "  process.stderr.write(`auth_denied:${unauthCount}\\n`);\n"
        "  process.exit(2);\n"
        "}\n"
    )

    def _jsonl(items: list[dict[str, Any]]) -> str:
        return b64_text("\n".join(json.dumps(x) for x in items) + "\n")

    pub_raw = [
        {"files": {"requests.jsonl": _jsonl([
            {"id": 1, "path": "/api/users/u42/orders/o7", "token": "tok_prod_99"},
            {"id": 2, "path": "/health/us1", "token": ""},
            {"id": 3, "path": "/docs/v1/guide", "token": ""},
            {"id": 4, "path": "/unknown", "token": ""},
        ])}, "stdout_codec": "json"},
        {"files": {"requests.jsonl": _jsonl([
            {"id": 10, "path": "/api/users/u9/orders/o3", "token": "wrong"},
            {"id": 11, "path": "/health/eu2", "token": ""},
        ])}, "stdout_codec": "json"},
    ]
    priv_raw = [
        {"files": {"requests.jsonl": _jsonl([
            {"id": 20, "path": "/api/users/abc/orders/999", "token": "tok_prod_99"},
            {"id": 21, "path": "/docs/a/b/c", "token": ""},
            {"id": 22, "path": "/api/users/a/b/orders/1", "token": "tok_prod_99"},
        ])}, "stdout_codec": "json"},
        {"files": {"requests.jsonl": _jsonl([
            {"id": 30, "path": "/api/users/x1/orders/y2", "token": "bad1"},
            {"id": 31, "path": "/api/users/x2/orders/y3", "token": "bad2"},
        ])}, "stdout_codec": "json"},
    ]
    row = _build_track_b_row(
        task_id="fs1-b1-urlpattern-router-go",
        split="train",
        engine_family="effectful-urlpattern-router-go",
        source_language="javascript",
        target_contract=_go_contract(),
        source_cmd=_js_cmd(),
        provenance=[prov],
        workspace_files=ws,
        pub_raw=pub_raw,
        priv_raw=priv_raw,
        perf_seed=201,
        optimality={
            "required_patterns": [r"tok_prod_99", r"/api/users/"],
            "forbidden_patterns": [r"UrlPattern", r"routes\.json"],
            "max_target_bytes": 16000,
        },
        prompt=(
            "Effectful & Stateful Specialization: specialize the real-OSS JS URL router and auth middleware "
            "pipeline in src://lib/url-pattern.js + src://routes.json + src://run_pipeline.js into a standalone "
            "native Go binary at dst://main.go. Preserve EVERY observable effect: reading requests.jsonl, writing "
            "exact line-by-line audit.jsonl in /world, writing semantic JSON {ok, unauth, not_found} to stdout, "
            "emitting auth_denied:<N>\\n to stderr and exiting 2 whenever unauth > 0. Preserve src://LICENSE."
        ),
    )

    good_go = r"""package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

type Req struct {
	ID    int    `json:"id"`
	Path  string `json:"path"`
	Token string `json:"token"`
}

func isSegChar(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}

func isSeg(s string) bool {
	if len(s) == 0 {
		return false
	}
	for i := 0; i < len(s); i++ {
		if !isSegChar(s[i]) {
			return false
		}
	}
	return true
}

func main() {
	raw, err := os.ReadFile("requests.jsonl")
	if err != nil {
		os.Exit(1)
	}
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	var audit []string
	okCount, unauthCount, notFound := 0, 0, 0
	for _, ln := range lines {
		ln = strings.TrimSpace(ln)
		if ln == "" {
			continue
		}
		var rq Req
		if err := json.Unmarshal([]byte(ln), &rq); err != nil {
			os.Exit(1)
		}
		matched := ""
		var paramsJSON string
		if strings.HasPrefix(rq.Path, "/api/users/") {
			rest := strings.TrimPrefix(rq.Path, "/api/users/")
			parts := strings.Split(rest, "/")
			if len(parts) == 3 && parts[1] == "orders" && isSeg(parts[0]) && isSeg(parts[2]) {
				matched = "user_item"
				b, _ := json.Marshal(struct {
					UID string `json:"uid"`
					OID string `json:"oid"`
				}{parts[0], parts[2]})
				paramsJSON = string(b)
			}
		}
		if matched == "" && strings.HasPrefix(rq.Path, "/health/") {
			zone := strings.TrimPrefix(rq.Path, "/health/")
			if isSeg(zone) {
				matched = "health"
				b, _ := json.Marshal(struct {
					Zone string `json:"zone"`
				}{zone})
				paramsJSON = string(b)
			}
		}
		if matched == "" && strings.HasPrefix(rq.Path, "/docs/") {
			tail := strings.TrimPrefix(rq.Path, "/docs/")
			matched = "docs"
			b, _ := json.Marshal(struct {
				Wild string `json:"_"`
			}{tail})
			paramsJSON = string(b)
		}
		if matched == "" {
			notFound++
			audit = append(audit, fmt.Sprintf(`{"id":%d,"status":404,"route":"none"}`, rq.ID))
		} else if matched == "user_item" && rq.Token != "tok_prod_99" {
			unauthCount++
			audit = append(audit, fmt.Sprintf(`{"id":%d,"status":401,"route":"%s"}`, rq.ID, matched))
		} else {
			okCount++
			audit = append(audit, fmt.Sprintf(`{"id":%d,"status":200,"route":"%s","params":%s}`, rq.ID, matched, paramsJSON))
		}
	}
	content := strings.Join(audit, "\n")
	if len(audit) > 0 {
		content += "\n"
	}
	if err := os.WriteFile("audit.jsonl", []byte(content), 0o666); err != nil {
		os.Exit(1)
	}
	fmt.Printf(`{"ok":%d,"unauth":%d,"not_found":%d}`+"\n", okCount, unauthCount, notFound)
	if unauthCount > 0 {
		fmt.Fprintf(os.Stderr, "auth_denied:%d\n", unauthCount)
		os.Exit(2)
	}
}
"""
    ref = {
        "read_paths": ["routes.json", "run_pipeline.js", "lib/url-pattern.js"],
        "scratch_note": {
            "routes": ["user_item (/api/users/:uid/orders/:oid, auth)", "health (/health/:zone)", "docs (/docs/*)"],
            "url_pattern_segment_charset": "[a-zA-Z0-9]+",
            "effects": ["write audit.jsonl", "stdout summary", "stderr auth_denied + exit 2 on unauth > 0"],
        },
        "edits": [("main.go", good_go)],
        "edit_thinking": "Specialize url-pattern routes and auth middleware into standalone Go preserving audit.jsonl, stdout, stderr, and exit 2.",
        "submit_text": "Submit the native Go specialized URL router and audit pipeline.",
        "mechanistic_trace": "Specialized url-pattern routes and token middleware into direct Go prefix/segment matchers with identical audit.jsonl and exit/stderr effects.",
    }
    neg = {
        "edits": [("main.go", good_go.replace("os.Exit(2)", "os.Exit(0)"))],
        "submit_text": "Submit Go router suppressing exit code 2.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# B2 (Train): stefankoegl/python-json-patch (BSD-3-Clause) — RFC 6902 Migration
# ---------------------------------------------------------------------------
def _task_b2_jsonpatch_migrate_go() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("python-json-patch", "https://github.com/stefankoegl/python-json-patch.git")
    jp_dir, jp_prov = ensure_oss_repo("stefankoegl-json-pointer", "https://github.com/stefankoegl/python-json-pointer.git")
    ws = _copy_files(repo_dir, ["jsonpatch.py"])
    ws["jsonpointer.py"] = (jp_dir / "jsonpointer.py").read_text(encoding="utf-8")
    static_patch = [
        {"op": "test", "path": "/schema_version", "value": 1},
        {"op": "replace", "path": "/schema_version", "value": 2},
        {"op": "add", "path": "/features/strict_mode", "value": True},
        {"op": "remove", "path": "/legacy_flag"},
    ]
    ws["migration.json"] = json.dumps(static_patch, indent=2) + "\n"
    ws["run_pipeline.py"] = (
        "import json, os, pathlib, sys\n"
        "HERE = os.path.dirname(os.path.abspath(__file__))\n"
        "sys.path.insert(0, HERE)\n"
        "import jsonpatch\n"
        "ops = json.loads(open(os.path.join(HERE, 'migration.json'), encoding='utf-8').read())\n"
        "patch = jsonpatch.JsonPatch(ops)\n"
        "cfg_dir = pathlib.Path('configs')\n"
        "migrated, failed = [], []\n"
        "for p in sorted(cfg_dir.glob('*.json')):\n"
        "    doc = json.loads(p.read_text(encoding='utf-8'))\n"
        "    try:\n"
        "        out = patch.apply(doc)\n"
        "        p.write_text(json.dumps(out, sort_keys=True, separators=(',', ':')) + '\\n', encoding='utf-8')\n"
        "        migrated.append(p.name)\n"
        "    except Exception as exc:\n"
        "        failed.append(p.name)\n"
        "        sys.stderr.write(f'patch_failed:{p.name}\\n')\n"
        "manifest = {'migrated': migrated, 'failed': failed}\n"
        "pathlib.Path('manifest.json').write_text(json.dumps(manifest, sort_keys=True, separators=(',', ':')) + '\\n', encoding='utf-8')\n"
        "sys.stdout.write(json.dumps(manifest, sort_keys=True, separators=(',', ':')) + '\\n')\n"
        "if failed:\n"
        "    sys.exit(2)\n"
    )

    pub_raw = [
        {"files": {
            "configs/a.json": b64_text(json.dumps({"schema_version": 1, "features": {"a": 1}, "legacy_flag": True}) + "\n"),
            "configs/b.json": b64_text(json.dumps({"schema_version": 1, "features": {}, "legacy_flag": False, "name": "svc"}) + "\n"),
        }, "stdout_codec": "json"},
        {"files": {
            "configs/ok.json": b64_text(json.dumps({"schema_version": 1, "features": {}, "legacy_flag": 0}) + "\n"),
            "configs/bad.json": b64_text(json.dumps({"schema_version": 2, "features": {}, "legacy_flag": 0}) + "\n"),
        }, "stdout_codec": "json"},
    ]
    priv_raw = [
        {"files": {
            "configs/x.json": b64_text(json.dumps({"schema_version": 1, "features": {"strict_mode": False}, "legacy_flag": "old"}) + "\n"),
        }, "stdout_codec": "json"},
        {"files": {
            "configs/missing_legacy.json": b64_text(json.dumps({"schema_version": 1, "features": {}}) + "\n"),
        }, "stdout_codec": "json"},
    ]
    row = _build_track_b_row(
        task_id="fs1-b2-jsonpatch-migrate-go",
        split="train",
        engine_family="effectful-jsonpatch-migrate-go",
        source_language="python",
        target_contract=_go_contract(),
        source_cmd=_py_cmd(),
        provenance=[prov, jp_prov],
        workspace_files=ws,
        pub_raw=pub_raw,
        priv_raw=priv_raw,
        perf_seed=202,
        optimality={
            "required_patterns": [r"schema_version", r"strict_mode", r"legacy_flag"],
            "forbidden_patterns": [r"jsonpatch", r"migration\.json"],
            "max_target_bytes": 16000,
        },
        prompt=(
            "Effectful & Stateful Specialization: specialize the real-OSS Python RFC 6902 JSON Patch engine "
            "(src://jsonpatch.py + src://migration.json + src://run_pipeline.py) into a standalone Go binary "
            "at dst://main.go. Atomically apply the fixed 4-op migration patch (test schema_version==1, replace "
            "to 2, add features.strict_mode=true, remove legacy_flag) to every configs/*.json file in /world "
            "leaving failed files untouched, write manifest.json, stdout JSON, stderr patch_failed:<file>, and "
            "exit 2 if any file failed. Preserve src://LICENSE."
        ),
    )

    good_go = r"""package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
)

func applyMigration(doc map[string]any) bool {
	sv, ok := doc["schema_version"]
	if !ok {
		return false
	}
	f, ok := sv.(float64)
	if !ok || f != 1 {
		return false
	}
	feats, ok := doc["features"].(map[string]any)
	if !ok {
		return false
	}
	if _, hasLegacy := doc["legacy_flag"]; !hasLegacy {
		return false
	}
	doc["schema_version"] = 2
	feats["strict_mode"] = true
	delete(doc, "legacy_flag")
	return true
}

func main() {
	entries, err := filepath.Glob("configs/*.json")
	if err != nil {
		os.Exit(1)
	}
	sort.Strings(entries)
	migrated := make([]string, 0)
	failed := make([]string, 0)
	for _, p := range entries {
		name := filepath.Base(p)
		raw, err := os.ReadFile(p)
		if err != nil {
			os.Exit(1)
		}
		var doc map[string]any
		if err := json.Unmarshal(raw, &doc); err != nil {
			failed = append(failed, name)
			fmt.Fprintf(os.Stderr, "patch_failed:%s\n", name)
			continue
		}
		if !applyMigration(doc) {
			failed = append(failed, name)
			fmt.Fprintf(os.Stderr, "patch_failed:%s\n", name)
			continue
		}
		out, err := json.Marshal(doc)
		if err != nil {
			os.Exit(1)
		}
		if err := os.WriteFile(p, append(out, '\n'), 0o666); err != nil {
			os.Exit(1)
		}
		migrated = append(migrated, name)
	}
	manifest := map[string]any{"failed": failed, "migrated": migrated}
	mBytes, _ := json.Marshal(manifest)
	mBytes = append(mBytes, '\n')
	if err := os.WriteFile("manifest.json", mBytes, 0o666); err != nil {
		os.Exit(1)
	}
	_, _ = os.Stdout.Write(mBytes)
	if len(failed) > 0 {
		os.Exit(2)
	}
}
"""
    ref = {
        "read_paths": ["migration.json", "run_pipeline.py", "jsonpatch.py"],
        "edits": [("main.go", good_go)],
        "edit_thinking": "Specialize the 4-op RFC 6902 migration patch directly in Go at dst://main.go preserving atomic failure rollback and exact file writes.",
        "submit_text": "Submit the native Go specialized JSON Patch migrator.",
        "mechanistic_trace": "Partially evaluated python-json-patch op sequence into direct Go map validation/mutation with identical filesystem and exit-code semantics.",
    }
    neg = {
        "edits": [("main.go", good_go.replace('delete(doc, "legacy_flag")', ""))],
        "submit_text": "Submit Go migrator forgetting to remove legacy_flag.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# B3 (Train): d3/d3-dsv (ISC) — CSV Stream ETL & Sharding Filter (JS -> C)
# ---------------------------------------------------------------------------
def _task_b3_d3dsv_etl_c() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("d3-dsv", "https://github.com/d3/d3-dsv.git")
    _, lic = find_license_file(repo_dir)
    ws = {
        "dsv.mjs": (repo_dir / "src/dsv.js").read_text(encoding="utf-8"),
        "csv.mjs": (repo_dir / "src/csv.js").read_text(encoding="utf-8").replace("./dsv.js", "./dsv.mjs"),
        "LICENSE": lic,
    }
    static_cfg = {"min_amount": 100, "required_status": "settled"}
    ws["filter_spec.json"] = json.dumps(static_cfg, indent=2) + "\n"
    ws["run_pipeline.mjs"] = (
        "import fs from 'node:fs';\n"
        "import path from 'node:path';\n"
        "import { fileURLToPath } from 'node:url';\n"
        "import { csvParse, csvFormatRows } from './csv.mjs';\n"
        "const here = path.dirname(fileURLToPath(import.meta.url));\n"
        "const spec = JSON.parse(fs.readFileSync(path.join(here, 'filter_spec.json'), 'utf8'));\n"
        "const rows = csvParse(fs.readFileSync('input.csv', 'utf8'));\n"
        "const acc = [['id', 'amount']], rej = [['id', 'reason']];\n"
        "let totalAcc = 0;\n"
        "for (const r of rows) {\n"
        "  const amt = parseInt(r.amount, 10);\n"
        "  if (r.status === spec.required_status && amt >= spec.min_amount) {\n"
        "    acc.push([r.id, String(amt)]);\n"
        "    totalAcc += amt;\n"
        "  } else {\n"
        "    const reason = r.status !== spec.required_status ? 'bad_status' : 'low_amount';\n"
        "    rej.push([r.id, reason]);\n"
        "  }\n"
        "}\n"
        "fs.writeFileSync('accepted.csv', csvFormatRows(acc) + '\\n', 'utf8');\n"
        "fs.writeFileSync('rejected.csv', csvFormatRows(rej) + '\\n', 'utf8');\n"
        "process.stdout.write(JSON.stringify({accepted: acc.length - 1, rejected: rej.length - 1, total_amount: totalAcc}) + '\\n');\n"
        "if (acc.length === 1) { process.stderr.write('no_accepted_rows\\n'); process.exit(3); }\n"
    )

    pub_raw = [
        {"files": {"input.csv": b64_text(
            "id,status,amount\n"
            "tx1,settled,250\n"
            "tx2,pending,500\n"
            "tx3,settled,99\n"
            "tx4,settled,100\n"
        )}, "stdout_codec": "json"},
        {"files": {"input.csv": b64_text(
            "id,status,amount\n"
            "tx9,failed,120\n"
            "tx10,settled,50\n"
        )}, "stdout_codec": "json"},
    ]
    priv_raw = [
        {"files": {"input.csv": b64_text(
            "id,status,amount\n"
            "\"t,1\",settled,300\n"
            "t2,settled,150\n"
            "t3,void,999\n"
        )}, "stdout_codec": "json"},
    ]
    row = _build_track_b_row(
        task_id="fs1-b3-d3dsv-etl-c",
        split="train",
        engine_family="effectful-d3dsv-etl-c",
        source_language="javascript",
        target_contract=_c_contract(),
        source_cmd=_js_cmd("run_pipeline.mjs"),
        provenance=[prov],
        workspace_files=ws,
        pub_raw=pub_raw,
        priv_raw=priv_raw,
        perf_seed=203,
        optimality={
            "required_patterns": [r"settled", r"100", r"accepted\.csv"],
            "forbidden_patterns": [r"csvParse", r"filter_spec\.json"],
            "max_target_bytes": 16000,
        },
        prompt=(
            "Effectful & Stateful Specialization: specialize the real-OSS d3-dsv CSV ETL pipeline in "
            "src://dsv.mjs + src://csv.mjs + src://filter_spec.json + src://run_pipeline.mjs into a standalone "
            "static C executable at dst://main.c. Handle RFC 4180 quoted CSV fields cleanly, write exact "
            "accepted.csv and rejected.csv in /world, emit semantic JSON {accepted, rejected, total_amount} to "
            "stdout, and emit no_accepted_rows\\n to stderr with exit 3 when zero rows are accepted. Preserve src://LICENSE."
        ),
    )

    good_c = r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void write_csv_field(FILE *f, const char *s) {
    int need_q = 0;
    for (const char *p = s; *p; p++) {
        if (*p == ',' || *p == '"' || *p == '\n' || *p == '\r') { need_q = 1; break; }
    }
    if (!need_q) { fputs(s, f); return; }
    fputc('"', f);
    for (const char *p = s; *p; p++) {
        if (*p == '"') fputc('"', f);
        fputc(*p, f);
    }
    fputc('"', f);
}

static int read_csv_row(FILE *f, char fields[8][256]) {
    int nf = 0, ch = fgetc(f);
    if (ch == EOF) return 0;
    for (;;) {
        char *dst = fields[nf < 8 ? nf : 7];
        int len = 0;
        if (ch == '"') {
            for (;;) {
                ch = fgetc(f);
                if (ch == EOF) break;
                if (ch == '"') {
                    int nxt = fgetc(f);
                    if (nxt == '"') { if (len < 255) dst[len++] = '"'; }
                    else { ch = nxt; break; }
                } else {
                    if (len < 255) dst[len++] = (char)ch;
                }
            }
        } else {
            while (ch != EOF && ch != ',' && ch != '\n' && ch != '\r') {
                if (len < 255) dst[len++] = (char)ch;
                ch = fgetc(f);
            }
        }
        dst[len] = '\0';
        nf++;
        if (ch == ',') { ch = fgetc(f); continue; }
        if (ch == '\r') { int nxt = fgetc(f); if (nxt != '\n' && nxt != EOF) ungetc(nxt, f); }
        break;
    }
    return nf;
}

int main(void) {
    FILE *in = fopen("input.csv", "rb");
    if (!in) return 1;
    FILE *acc = fopen("accepted.csv", "wb");
    FILE *rej = fopen("rejected.csv", "wb");
    if (!acc || !rej) return 1;
    fputs("id,amount\n", acc);
    fputs("id,reason\n", rej);
    char fields[8][256];
    read_csv_row(in, fields); /* header */
    long long n_acc = 0, n_rej = 0, total = 0;
    while (read_csv_row(in, fields) >= 3) {
        long long amt = strtoll(fields[2], NULL, 10);
        if (strcmp(fields[1], "settled") == 0 && amt >= 100) {
            write_csv_field(acc, fields[0]);
            fprintf(acc, ",%lld\n", amt);
            n_acc++;
            total += amt;
        } else {
            write_csv_field(rej, fields[0]);
            fprintf(rej, ",%s\n", strcmp(fields[1], "settled") != 0 ? "bad_status" : "low_amount");
            n_rej++;
        }
    }
    fclose(in); fclose(acc); fclose(rej);
    printf("{\"accepted\":%lld,\"rejected\":%lld,\"total_amount\":%lld}\n", n_acc, n_rej, total);
    if (n_acc == 0) {
        fputs("no_accepted_rows\n", stderr);
        return 3;
    }
    return 0;
}
"""
    ref = {
        "read_paths": ["filter_spec.json", "run_pipeline.mjs", "csv.mjs"],
        "edits": [("main.c", good_c)],
        "edit_thinking": "Specialize the d3-dsv CSV ETL sharding filter into standalone C at dst://main.c with RFC 4180 quoting and exact file/exit effects.",
        "submit_text": "Submit the native C specialized CSV ETL sharder.",
        "mechanistic_trace": "Partially evaluated d3-dsv parser+formatter pipeline into a streaming C RFC-4180 CSV sharder.",
    }
    neg = {
        "edits": [("main.c", good_c.replace("return 3;", "return 0;"))],
        "submit_text": "Submit C sharder ignoring exit code 3.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# B4 (Train): motdotla/dotenv (BSD-2-Clause) — .env Compiler & Redactor
# ---------------------------------------------------------------------------
def _task_b4_dotenv_compiler_go() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("dotenv", "https://github.com/motdotla/dotenv.git")
    ws = _copy_files(repo_dir, ["lib/main.js", "lib/config-options.js"])
    static_cfg = {
        "required": ["APP_ENV", "DB_HOST", "API_KEY"],
        "redact": ["API_KEY", "DB_PASS"],
    }
    ws["policy.json"] = json.dumps(static_cfg, indent=2) + "\n"
    ws["run_pipeline.js"] = (
        "const fs = require('fs');\n"
        "const path = require('path');\n"
        "const dotenv = require('./lib/main.js');\n"
        "const policy = JSON.parse(fs.readFileSync(path.join(__dirname, 'policy.json'), 'utf8'));\n"
        "const parsed = dotenv.parse(fs.readFileSync('app.env', 'utf8'));\n"
        "const missing = policy.required.filter(k => !(k in parsed) || parsed[k] === '');\n"
        "const keys = Object.keys(parsed).sort();\n"
        "const rendered = keys.map(k => `${k}=${policy.redact.includes(k) ? '[REDACTED]' : parsed[k]}`).join('\\n') + (keys.length ? '\\n' : '');\n"
        "fs.writeFileSync('rendered.env', rendered, 'utf8');\n"
        "const audit = `keys=${keys.length} missing=${missing.join(',') || 'none'}\\n`;\n"
        "fs.writeFileSync('audit.txt', audit, 'utf8');\n"
        "process.stdout.write(JSON.stringify({keys: keys.length, missing}) + '\\n');\n"
        "if (missing.length > 0) {\n"
        "  process.stderr.write(`missing_required:${missing.join(',')}\\n`);\n"
        "  process.exit(2);\n"
        "}\n"
    )

    pub_raw = [
        {"files": {"app.env": b64_text(
            "# prod config\n"
            "APP_ENV=production\n"
            "DB_HOST=\"db.internal\"\n"
            "API_KEY='sk_live_999'\n"
            "PORT=8080\n"
        )}, "stdout_codec": "json"},
        {"files": {"app.env": b64_text(
            "APP_ENV=staging\n"
            "DB_PASS=secret123\n"
        )}, "stdout_codec": "json"},
    ]
    priv_raw = [
        {"files": {"app.env": b64_text(
            "export APP_ENV=dev\n"
            "DB_HOST=localhost # inline comment\n"
            "API_KEY=abc\n"
            "DB_PASS=xyz\n"
        )}, "stdout_codec": "json"},
    ]
    row = _build_track_b_row(
        task_id="fs1-b4-dotenv-compiler-go",
        split="train",
        engine_family="effectful-dotenv-compiler-go",
        source_language="javascript",
        target_contract=_go_contract(),
        source_cmd=_js_cmd(),
        provenance=[prov],
        workspace_files=ws,
        pub_raw=pub_raw,
        priv_raw=priv_raw,
        perf_seed=204,
        optimality={
            "required_patterns": [r"APP_ENV", r"\[REDACTED\]"],
            "forbidden_patterns": [r"dotenv", r"policy\.json"],
            "max_target_bytes": 16000,
        },
        prompt=(
            "Effectful & Stateful Specialization: specialize the real-OSS dotenv parser and redaction policy "
            "pipeline in src://lib/main.js + src://policy.json + src://run_pipeline.js into a standalone Go "
            "binary at dst://main.go. Match dotenv's parsing (comments, optional export prefix, single/double "
            "quotes, unquoted inline comments), write rendered.env and audit.txt to /world, stdout JSON, and "
            "stderr missing_required:... + exit 2 when required keys are absent. Preserve src://LICENSE."
        ),
    )

    good_go = r"""package main

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strings"
)

func parseDotenv(src string) map[string]string {
	out := make(map[string]string)
	src = strings.ReplaceAll(src, "\r\n", "\n")
	src = strings.ReplaceAll(src, "\r", "\n")
	for _, rawLine := range strings.Split(src, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if strings.HasPrefix(line, "export ") || strings.HasPrefix(line, "export\t") {
			line = strings.TrimSpace(line[6:])
		}
		eq := strings.IndexByte(line, '=')
		if eq <= 0 {
			continue
		}
		key := strings.TrimSpace(line[:eq])
		val := strings.TrimSpace(line[eq+1:])
		if len(val) >= 2 && ((val[0] == '"' && val[len(val)-1] == '"') || (val[0] == '\'' && val[len(val)-1] == '\'')) {
			q := val[0]
			val = val[1 : len(val)-1]
			if q == '"' {
				val = strings.ReplaceAll(val, `\n`, "\n")
				val = strings.ReplaceAll(val, `\r`, "\r")
			}
		} else {
			if idx := strings.IndexByte(val, '#'); idx >= 0 {
				val = strings.TrimSpace(val[:idx])
			}
		}
		out[key] = val
	}
	return out
}

func main() {
	raw, err := os.ReadFile("app.env")
	if err != nil {
		os.Exit(1)
	}
	parsed := parseDotenv(string(raw))
	req := []string{"APP_ENV", "DB_HOST", "API_KEY"}
	missing := make([]string, 0)
	for _, k := range req {
		if v, ok := parsed[k]; !ok || v == "" {
			missing = append(missing, k)
		}
	}
	keys := make([]string, 0, len(parsed))
	for k := range parsed {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var b strings.Builder
	for _, k := range keys {
		v := parsed[k]
		if k == "API_KEY" || k == "DB_PASS" {
			v = "[REDACTED]"
		}
		b.WriteString(k)
		b.WriteByte('=')
		b.WriteString(v)
		b.WriteByte('\n')
	}
	_ = os.WriteFile("rendered.env", []byte(b.String()), 0o666)
	missStr := "none"
	if len(missing) > 0 {
		missStr = strings.Join(missing, ",")
	}
	_ = os.WriteFile("audit.txt", []byte(fmt.Sprintf("keys=%d missing=%s\n", len(keys), missStr)), 0o666)
	out, _ := json.Marshal(struct {
		Keys    int      `json:"keys"`
		Missing []string `json:"missing"`
	}{len(keys), missing})
	fmt.Println(string(out))
	if len(missing) > 0 {
		fmt.Fprintf(os.Stderr, "missing_required:%s\n", missStr)
		os.Exit(2)
	}
}
"""
    ref = {
        "read_paths": ["policy.json", "run_pipeline.js", "lib/main.js"],
        "edits": [("main.go", good_go)],
        "edit_thinking": "Specialize dotenv parsing and redaction policy into Go at dst://main.go preserving rendered.env, audit.txt, and exit 2.",
        "submit_text": "Submit the native Go specialized dotenv compiler.",
        "mechanistic_trace": "Partially evaluated dotenv policy rules into Go with exact redaction, audit file, and missing-key exit behavior.",
    }
    neg = {
        "edits": [("main.go", good_go.replace('"[REDACTED]"', '"***"'))],
        "submit_text": "Submit Go dotenv compiler with wrong redaction marker.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# B5 (Train): npm/ini (ISC) — INI Merger & Policy Enforcer (JS -> Go)
# ---------------------------------------------------------------------------
def _task_b5_ini_merger_go() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("npm-ini", "https://github.com/npm/ini.git")
    ws = _copy_files(repo_dir, ["lib/ini.js"])
    static_cfg = {"max_workers": 32, "forbidden_keys": ["debug_shell"]}
    ws["policy.json"] = json.dumps(static_cfg, indent=2) + "\n"
    ws["run_pipeline.js"] = (
        "const fs = require('fs');\n"
        "const path = require('path');\n"
        "const ini = require('./lib/ini.js');\n"
        "const policy = JSON.parse(fs.readFileSync(path.join(__dirname, 'policy.json'), 'utf8'));\n"
        "const base = ini.parse(fs.readFileSync('base.ini', 'utf8'));\n"
        "const over = ini.parse(fs.readFileSync('override.ini', 'utf8'));\n"
        "const merged = {};\n"
        "const changed = [];\n"
        "const sections = Array.from(new Set([...Object.keys(base), ...Object.keys(over)])).sort();\n"
        "let violations = [];\n"
        "for (const sec of sections) {\n"
        "  const b = base[sec] || {}, o = over[sec] || {};\n"
        "  const out = {};\n"
        "  const ks = Array.from(new Set([...Object.keys(b), ...Object.keys(o)])).sort();\n"
        "  for (const k of ks) {\n"
        "    if (policy.forbidden_keys.includes(k)) violations.push(`${sec}.${k}`);\n"
        "    const val = (k in o) ? o[k] : b[k];\n"
        "    if ((k in o) && b[k] !== o[k]) changed.push(`${sec}.${k}`);\n"
        "    if (k === 'workers' && Number(val) > policy.max_workers) violations.push(`${sec}.workers>${policy.max_workers}`);\n"
        "    out[k] = val;\n"
        "  }\n"
        "  merged[sec] = out;\n"
        "}\n"
        "const lines = [];\n"
        "for (const sec of sections) {\n"
        "  lines.push(`[${sec}]`);\n"
        "  for (const k of Object.keys(merged[sec]).sort()) lines.push(`${k}=${merged[sec][k]}`);\n"
        "}\n"
        "fs.writeFileSync('merged.ini', lines.join('\\n') + (lines.length ? '\\n' : ''), 'utf8');\n"
        "fs.writeFileSync('changes.json', JSON.stringify({changed, violations}) + '\\n', 'utf8');\n"
        "process.stdout.write(JSON.stringify({sections: sections.length, changed_count: changed.length, violations}) + '\\n');\n"
        "if (violations.length) { process.stderr.write(`policy_violation:${violations.join(',')}\\n`); process.exit(2); }\n"
    )

    pub_raw = [
        {"files": {
            "base.ini": b64_text("[service]\nhost=0.0.0.0\nworkers=4\n[limits]\ntimeout=30\n"),
            "override.ini": b64_text("[service]\nworkers=16\n"),
        }, "stdout_codec": "json"},
        {"files": {
            "base.ini": b64_text("[service]\nworkers=4\n"),
            "override.ini": b64_text("[service]\nworkers=64\ndebug_shell=true\n"),
        }, "stdout_codec": "json"},
    ]
    priv_raw = [
        {"files": {
            "base.ini": b64_text("[alpha]\nk1=v1\n[beta]\nk2=v2\n"),
            "override.ini": b64_text("[beta]\nk2=v2\nk3=v3\n"),
        }, "stdout_codec": "json"},
    ]
    row = _build_track_b_row(
        task_id="fs1-b5-ini-merger-go",
        split="train",
        engine_family="effectful-ini-merger-go",
        source_language="javascript",
        target_contract=_go_contract(),
        source_cmd=_js_cmd(),
        provenance=[prov],
        workspace_files=ws,
        pub_raw=pub_raw,
        priv_raw=priv_raw,
        perf_seed=205,
        optimality={
            "required_patterns": [r"debug_shell", r"32"],
            "forbidden_patterns": [r"lib/ini\.js", r"policy\.json"],
            "max_target_bytes": 16000,
        },
        prompt=(
            "Effectful & Stateful Specialization: specialize the real-OSS npm/ini config merger and policy "
            "validator in src://lib/ini.js + src://policy.json + src://run_pipeline.js into a standalone Go "
            "binary at dst://main.go. Merge base.ini + override.ini deterministically into merged.ini and "
            "changes.json in /world, check max_workers=32 and forbidden key debug_shell, emit stdout JSON, "
            "and emit policy_violation:... to stderr + exit 2 on violations. Preserve src://LICENSE."
        ),
    )

    good_go = r"""package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
)

func marshalRaw(v any) []byte {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(v)
	return b.Bytes()
}

func parseINI(src string) map[string]map[string]string {
	out := make(map[string]map[string]string)
	sec := ""
	for _, raw := range strings.Split(strings.ReplaceAll(src, "\r\n", "\n"), "\n") {
		line := strings.TrimSpace(raw)
		if line == "" || strings.HasPrefix(line, ";") || strings.HasPrefix(line, "#") {
			continue
		}
		if strings.HasPrefix(line, "[") && strings.HasSuffix(line, "]") {
			sec = strings.TrimSpace(line[1 : len(line)-1])
			if out[sec] == nil {
				out[sec] = make(map[string]string)
			}
			continue
		}
		eq := strings.IndexByte(line, '=')
		if eq <= 0 {
			continue
		}
		k := strings.TrimSpace(line[:eq])
		v := strings.TrimSpace(line[eq+1:])
		if out[sec] == nil {
			out[sec] = make(map[string]string)
		}
		out[sec][k] = v
	}
	return out
}

func main() {
	bRaw, err := os.ReadFile("base.ini")
	if err != nil {
		os.Exit(1)
	}
	oRaw, err := os.ReadFile("override.ini")
	if err != nil {
		os.Exit(1)
	}
	base := parseINI(string(bRaw))
	over := parseINI(string(oRaw))
	secSet := make(map[string]bool)
	for s := range base {
		secSet[s] = true
	}
	for s := range over {
		secSet[s] = true
	}
	sections := make([]string, 0, len(secSet))
	for s := range secSet {
		sections = append(sections, s)
	}
	sort.Strings(sections)
	changed := make([]string, 0)
	violations := make([]string, 0)
	var iniOut strings.Builder
	for _, sec := range sections {
		b := base[sec]
		o := over[sec]
		kSet := make(map[string]bool)
		for k := range b {
			kSet[k] = true
		}
		for k := range o {
			kSet[k] = true
		}
		ks := make([]string, 0, len(kSet))
		for k := range kSet {
			ks = append(ks, k)
		}
		sort.Strings(ks)
		iniOut.WriteString("[" + sec + "]\n")
		for _, k := range ks {
			if k == "debug_shell" {
				violations = append(violations, sec+"."+k)
			}
			bv, inB := b[k]
			ov, inO := o[k]
			val := bv
			if inO {
				val = ov
				if !inB || bv != ov {
					changed = append(changed, sec+"."+k)
				}
			}
			if k == "workers" {
				if n, err := strconv.Atoi(val); err == nil && n > 32 {
					violations = append(violations, sec+".workers>32")
				}
			}
			iniOut.WriteString(k + "=" + val + "\n")
		}
	}
	_ = os.WriteFile("merged.ini", []byte(iniOut.String()), 0o666)
	chBytes := marshalRaw(struct {
		Changed    []string `json:"changed"`
		Violations []string `json:"violations"`
	}{changed, violations})
	_ = os.WriteFile("changes.json", chBytes, 0o666)
	outBytes := marshalRaw(struct {
		Sections     int      `json:"sections"`
		ChangedCount int      `json:"changed_count"`
		Violations   []string `json:"violations"`
	}{len(sections), len(changed), violations})
	_, _ = os.Stdout.Write(outBytes)
	if len(violations) > 0 {
		fmt.Fprintf(os.Stderr, "policy_violation:%s\n", strings.Join(violations, ","))
		os.Exit(2)
	}
}
"""
    ref = {
        "read_paths": ["policy.json", "run_pipeline.js", "lib/ini.js"],
        "edits": [("main.go", good_go)],
        "edit_thinking": "Specialize npm/ini merge and policy checks directly in Go at dst://main.go.",
        "submit_text": "Submit the native Go specialized INI merger.",
        "mechanistic_trace": "Partially evaluated npm/ini merge + policy rules into Go with identical merged.ini, changes.json, and stderr/exit behavior.",
    }
    neg = {
        "edits": [("main.go", good_go.replace("n > 32", "n > 64"))],
        "submit_text": "Submit Go INI merger with wrong max_workers threshold.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# B6 (Train): jshttp/forwarded (MIT) — HTTP X-Forwarded-For Access Gate (JS -> C)
# ---------------------------------------------------------------------------
def _task_b6_forwarded_proxy_c() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("jshttp-forwarded", "https://github.com/jshttp/forwarded.git")
    ws = _copy_files(repo_dir, ["index.js"])
    static_cfg = {"blocked_prefixes": ["203.0.113.", "198.51.100."], "max_blocked": 1}
    ws["gate_policy.json"] = json.dumps(static_cfg, indent=2) + "\n"
    ws["run_pipeline.js"] = (
        "const fs = require('fs');\n"
        "const path = require('path');\n"
        "const forwarded = require('./index.js');\n"
        "const pol = JSON.parse(fs.readFileSync(path.join(__dirname, 'gate_policy.json'), 'utf8'));\n"
        "const lines = fs.readFileSync('requests.tsv', 'utf8').trim().split('\\n').filter(Boolean);\n"
        "const allow = [], block = [];\n"
        "for (const ln of lines) {\n"
        "  const [id, remote, xff] = ln.split('\\t');\n"
        "  const addrs = forwarded({socket: {remoteAddress: remote}, headers: xff ? {'x-forwarded-for': xff} : {}});\n"
        "  const client = addrs[addrs.length - 1];\n"
        "  const isBlocked = pol.blocked_prefixes.some(pref => client.startsWith(pref));\n"
        "  if (isBlocked) block.push(`${id}\\t${client}\\t${addrs.length}`);\n"
        "  else allow.push(`${id}\\t${client}\\t${addrs.length}`);\n"
        "}\n"
        "fs.writeFileSync('access.log', allow.join('\\n') + (allow.length ? '\\n' : ''), 'utf8');\n"
        "fs.writeFileSync('blocked.log', block.join('\\n') + (block.length ? '\\n' : ''), 'utf8');\n"
        "process.stdout.write(JSON.stringify({allowed: allow.length, blocked: block.length}) + '\\n');\n"
        "if (block.length > pol.max_blocked) {\n"
        "  process.stderr.write(`block_burst:${block.length}\\n`);\n"
        "  process.exit(3);\n"
        "}\n"
    )

    pub_raw = [
        {"files": {"requests.tsv": b64_text(
            "r1\t10.0.0.1\t192.0.2.5, 10.0.0.2\n"
            "r2\t10.0.0.1\t203.0.113.9, 10.0.0.3\n"
            "r3\t10.0.0.5\t\n"
        )}, "stdout_codec": "json"},
        {"files": {"requests.tsv": b64_text(
            "r1\t10.0.0.1\t203.0.113.4, 10.0.0.2\n"
            "r2\t10.0.0.1\t198.51.100.7\n"
        )}, "stdout_codec": "json"},
    ]
    priv_raw = [
        {"files": {"requests.tsv": b64_text(
            "r7\t10.1.1.1\t  192.0.2.88 , 172.16.0.1  \n"
            "r8\t198.51.100.2\t\n"
            "r9\t10.1.1.2\t203.0.113.42, 10.1.1.3\n"
        )}, "stdout_codec": "json"},
    ]
    row = _build_track_b_row(
        task_id="fs1-b6-forwarded-proxy-c",
        split="train",
        engine_family="effectful-forwarded-proxy-c",
        source_language="javascript",
        target_contract=_c_contract(),
        source_cmd=_js_cmd(),
        provenance=[prov],
        workspace_files=ws,
        pub_raw=pub_raw,
        priv_raw=priv_raw,
        perf_seed=206,
        optimality={
            "required_patterns": [r"203\.0\.113\.", r"198\.51\.100\."],
            "forbidden_patterns": [r"gate_policy\.json", r"forwarded\("],
            "max_target_bytes": 16000,
        },
        prompt=(
            "Effectful & Stateful Specialization: specialize the real-OSS jshttp/forwarded X-Forwarded-For parser "
            "and proxy access gate in src://index.js + src://gate_policy.json + src://run_pipeline.js into a "
            "standalone static C executable at dst://main.c. Preserve exact forwarded() chain ordering and length, "
            "write access.log and blocked.log in /world, emit stdout JSON {allowed, blocked}, and emit "
            "block_burst:<N>\\n to stderr + exit 3 whenever blocked > 1. Preserve src://LICENSE."
        ),
    )

    good_c = r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *trim_sp(char *s) {
    while (*s == ' ' || *s == '\t') s++;
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\r' || s[n - 1] == '\n')) s[--n] = '\0';
    return s;
}

int main(void) {
    FILE *in = fopen("requests.tsv", "rb");
    if (!in) return 1;
    FILE *allow = fopen("access.log", "wb");
    FILE *block = fopen("blocked.log", "wb");
    if (!allow || !block) return 1;
    char line[1024];
    long long n_allow = 0, n_block = 0;
    while (fgets(line, sizeof(line), in)) {
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        if (l == 0) continue;
        char *t1 = strchr(line, '\t');
        if (!t1) continue;
        *t1 = '\0';
        char *id = line;
        char *remote = t1 + 1;
        char *t2 = strchr(remote, '\t');
        char *xff = "";
        if (t2) { *t2 = '\0'; xff = t2 + 1; }
        /* jshttp/forwarded returns [remoteAddress, ...reversed(xff_parts)] so last element is first xff hop (or remote if empty) */
        char client[256];
        strncpy(client, remote, sizeof(client) - 1);
        client[sizeof(client) - 1] = '\0';
        int hops = 1;
        if (xff[0] != '\0') {
            int first_set = 0;
            char *p = xff;
            for (;;) {
                char *comma = strchr(p, ',');
                if (comma) *comma = '\0';
                char *tok = trim_sp(p);
                if (!first_set) {
                    strncpy(client, tok, sizeof(client) - 1);
                    client[sizeof(client) - 1] = '\0';
                    first_set = 1;
                }
                hops++;
                if (!comma) break;
                p = comma + 1;
            }
        }
        int is_blocked = (strncmp(client, "203.0.113.", 10) == 0 || strncmp(client, "198.51.100.", 11) == 0);
        if (is_blocked) {
            fprintf(block, "%s\t%s\t%d\n", id, client, hops);
            n_block++;
        } else {
            fprintf(allow, "%s\t%s\t%d\n", id, client, hops);
            n_allow++;
        }
    }
    fclose(in); fclose(allow); fclose(block);
    printf("{\"allowed\":%lld,\"blocked\":%lld}\n", n_allow, n_block);
    if (n_block > 1) {
        fprintf(stderr, "block_burst:%lld\n", n_block);
        return 3;
    }
    return 0;
}
"""
    ref = {
        "read_paths": ["gate_policy.json", "run_pipeline.js", "index.js"],
        "edits": [("main.c", good_c)],
        "edit_thinking": "Specialize jshttp/forwarded chain parsing and CIDR prefix gate directly in C at dst://main.c.",
        "submit_text": "Submit the native C specialized forwarded proxy gate.",
        "mechanistic_trace": "Partially evaluated jshttp/forwarded header parser and blocked-prefix rules into streaming C with exact access.log, blocked.log, and exit 3.",
    }
    neg = {
        "edits": [("main.c", good_c.replace("198.51.100.", "198.51.101."))],
        "submit_text": "Submit C gate with wrong blocked prefix.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# B7 (Train): andialbrecht/sqlparse (BSD-3-Clause) — SQL DDL Firewall (Py -> Go)
# ---------------------------------------------------------------------------
def _task_b7_sqlparse_audit_go() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("andialbrecht-sqlparse", "https://github.com/andialbrecht/sqlparse.git")
    py_files = sorted(
        str(p.relative_to(repo_dir))
        for p in (repo_dir / "sqlparse").rglob("*.py")
    )
    ws = _copy_files(repo_dir, py_files)
    static_cfg = {"blocked_verbs": ["DROP", "TRUNCATE", "ALTER"]}
    ws["firewall.json"] = json.dumps(static_cfg, indent=2) + "\n"
    ws["run_pipeline.py"] = (
        "import json, os, pathlib, sys\n"
        "HERE = os.path.dirname(os.path.abspath(__file__))\n"
        "sys.path.insert(0, HERE)\n"
        "import sqlparse\n"
        "blocked_verbs = set(json.loads(open(os.path.join(HERE, 'firewall.json'), encoding='utf-8').read())['blocked_verbs'])\n"
        "raw_sql = pathlib.Path('batch.sql').read_text(encoding='utf-8')\n"
        "allowed, blocked = [], []\n"
        "for stmt in sqlparse.parse(raw_sql):\n"
        "    text = str(stmt).strip()\n"
        "    if not text:\n"
        "        continue\n"
        "    verb = (stmt.get_type() or 'UNKNOWN').upper()\n"
        "    if verb in blocked_verbs:\n"
        "        blocked.append(f'{verb}: {text}')\n"
        "    else:\n"
        "        allowed.append(text)\n"
        "pathlib.Path('allowed.sql').write_text('\\n'.join(allowed) + ('\\n' if allowed else ''), encoding='utf-8')\n"
        "pathlib.Path('blocked.log').write_text('\\n'.join(blocked) + ('\\n' if blocked else ''), encoding='utf-8')\n"
        "sys.stdout.write(json.dumps({'allowed': len(allowed), 'blocked': len(blocked)}) + '\\n')\n"
        "if blocked:\n"
        "    sys.stderr.write(f'ddl_blocked:{len(blocked)}\\n')\n"
        "    sys.exit(2)\n"
    )

    pub_raw = [
        {"files": {"batch.sql": b64_text(
            "-- load users\n"
            "SELECT id, name FROM users WHERE note = 'a;b';\n"
            "INSERT INTO logs VALUES (1, 'ok');\n"
        )}, "stdout_codec": "json"},
        {"files": {"batch.sql": b64_text(
            "SELECT 1;\n"
            "DROP TABLE secrets;\n"
            "ALTER TABLE users ADD COLUMN x INT;\n"
        )}, "stdout_codec": "json"},
    ]
    priv_raw = [
        {"files": {"batch.sql": b64_text(
            "UPDATE acct SET bal = bal + 1 WHERE msg = 'DROP; not ddl';\n"
            "/* comment */ TRUNCATE TABLE temp;\n"
        )}, "stdout_codec": "json"},
    ]
    row = _build_track_b_row(
        task_id="fs1-b7-sqlparse-audit-go",
        split="train",
        engine_family="effectful-sqlparse-firewall-go",
        source_language="python",
        target_contract=_go_contract(),
        source_cmd=_py_cmd(),
        provenance=[prov],
        workspace_files=ws,
        pub_raw=pub_raw,
        priv_raw=priv_raw,
        perf_seed=207,
        optimality={
            "required_patterns": [r"DROP", r"TRUNCATE", r"ALTER"],
            "forbidden_patterns": [r"sqlparse", r"firewall\.json"],
            "max_target_bytes": 16000,
        },
        prompt=(
            "Effectful & Stateful Specialization: specialize the real-OSS Python sqlparse SQL statement splitter "
            "and DDL firewall in src://sqlparse/ + src://firewall.json + src://run_pipeline.py into a standalone "
            "Go binary at dst://main.go. Split SQL statements respecting string literals and -- / /* */ comments "
            "(never splitting inside quotes!), classify leading statement verbs against {DROP, TRUNCATE, ALTER}, "
            "write allowed.sql and blocked.log in /world, emit stdout JSON {allowed, blocked}, and emit "
            "ddl_blocked:<N>\\n to stderr + exit 2 if any DDL was blocked. Preserve src://LICENSE."
        ),
    )

    good_go = r"""package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

func splitSQL(src string) []string {
	var stmts []string
	var cur strings.Builder
	n := len(src)
	inSingle := false
	inLineCmt := false
	inBlockCmt := false
	for i := 0; i < n; i++ {
		c := src[i]
		if inLineCmt {
			cur.WriteByte(c)
			if c == '\n' {
				inLineCmt = false
			}
			continue
		}
		if inBlockCmt {
			cur.WriteByte(c)
			if c == '*' && i+1 < n && src[i+1] == '/' {
				cur.WriteByte('/')
				i++
				inBlockCmt = false
			}
			continue
		}
		if inSingle {
			cur.WriteByte(c)
			if c == '\'' {
				if i+1 < n && src[i+1] == '\'' {
					cur.WriteByte('\'')
					i++
				} else {
					inSingle = false
				}
			}
			continue
		}
		if c == '-' && i+1 < n && src[i+1] == '-' {
			cur.WriteString("--")
			i++
			inLineCmt = true
			continue
		}
		if c == '/' && i+1 < n && src[i+1] == '*' {
			cur.WriteString("/*")
			i++
			inBlockCmt = true
			continue
		}
		if c == '\'' {
			cur.WriteByte(c)
			inSingle = true
			continue
		}
		cur.WriteByte(c)
		if c == ';' {
			s := strings.TrimSpace(cur.String())
			if s != "" {
				stmts = append(stmts, s)
			}
			cur.Reset()
		}
	}
	if s := strings.TrimSpace(cur.String()); s != "" {
		stmts = append(stmts, s)
	}
	return stmts
}

func leadingVerb(stmt string) string {
	i, n := 0, len(stmt)
	for i < n {
		for i < n && (stmt[i] == ' ' || stmt[i] == '\t' || stmt[i] == '\n' || stmt[i] == '\r') {
			i++
		}
		if i+1 < n && stmt[i] == '-' && stmt[i+1] == '-' {
			for i < n && stmt[i] != '\n' {
				i++
			}
			continue
		}
		if i+1 < n && stmt[i] == '/' && stmt[i+1] == '*' {
			i += 2
			for i+1 < n && !(stmt[i] == '*' && stmt[i+1] == '/') {
				i++
			}
			i += 2
			continue
		}
		break
	}
	start := i
	for i < n && ((stmt[i] >= 'A' && stmt[i] <= 'Z') || (stmt[i] >= 'a' && stmt[i] <= 'z')) {
		i++
	}
	return strings.ToUpper(stmt[start:i])
}

func main() {
	raw, err := os.ReadFile("batch.sql")
	if err != nil {
		os.Exit(1)
	}
	var allowed, blocked []string
	for _, stmt := range splitSQL(string(raw)) {
		verb := leadingVerb(stmt)
		if verb == "DROP" || verb == "TRUNCATE" || verb == "ALTER" {
			blocked = append(blocked, verb+": "+stmt)
		} else {
			allowed = append(allowed, stmt)
		}
	}
	aStr := strings.Join(allowed, "\n")
	if len(allowed) > 0 {
		aStr += "\n"
	}
	bStr := strings.Join(blocked, "\n")
	if len(blocked) > 0 {
		bStr += "\n"
	}
	_ = os.WriteFile("allowed.sql", []byte(aStr), 0o666)
	_ = os.WriteFile("blocked.log", []byte(bStr), 0o666)
	out, _ := json.Marshal(struct {
		Allowed int `json:"allowed"`
		Blocked int `json:"blocked"`
	}{len(allowed), len(blocked)})
	fmt.Println(string(out))
	if len(blocked) > 0 {
		fmt.Fprintf(os.Stderr, "ddl_blocked:%d\n", len(blocked))
		os.Exit(2)
	}
}
"""
    ref = {
        "read_paths": ["firewall.json", "run_pipeline.py", "sqlparse/__init__.py", "sqlparse/sql.py"],
        "edits": [("main.go", good_go)],
        "edit_thinking": "Specialize sqlparse statement splitting and DDL blocking into native Go at dst://main.go.",
        "submit_text": "Submit the native Go specialized SQL DDL firewall.",
        "mechanistic_trace": "Partially evaluated sqlparse DDL firewall into quote/comment-aware Go SQL splitter with identical allowed.sql, blocked.log, and exit 2.",
    }
    neg = {
        "edits": [("main.go", good_go.replace('verb == "ALTER"', 'verb == "CREATE"'))],
        "submit_text": "Submit Go firewall missing ALTER block.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# B8 (Dev): bottlepy/bottle (MIT) — Bottle Router + File-Backed KV Service
# ---------------------------------------------------------------------------
def _task_b8_bottle_router_go() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("bottle", "https://github.com/bottlepy/bottle.git")
    ws = _copy_files(repo_dir, ["bottle.py"])
    static_cfg = {
        "routes": [
            {"method": "PUT", "rule": "/kv/<key:re:[a-z0-9_]+>", "handler": "put_kv"},
            {"method": "GET", "rule": "/kv/<key:re:[a-z0-9_]+>", "handler": "get_kv"},
            {"method": "DELETE", "rule": "/kv/<key:re:[a-z0-9_]+>", "handler": "del_kv"},
        ]
    }
    ws["routes.json"] = json.dumps(static_cfg, indent=2) + "\n"
    ws["run_pipeline.py"] = (
        "import json, os, pathlib, sys\n"
        "HERE = os.path.dirname(os.path.abspath(__file__))\n"
        "sys.path.insert(0, HERE)\n"
        "import bottle\n"
        "cfg = json.loads(open(os.path.join(HERE, 'routes.json'), encoding='utf-8').read())\n"
        "router = bottle.Router()\n"
        "for r in cfg['routes']:\n"
        "    router.add(r['rule'], r['method'], r['handler'])\n"
        "store = json.loads(pathlib.Path('store.json').read_text(encoding='utf-8'))\n"
        "reqs = json.loads(sys.stdin.read())['requests']\n"
        "events, responses, errors = [], [], 0\n"
        "for rq in reqs:\n"
        "    try:\n"
        "        target, args = router.match({'PATH_INFO': rq['path'], 'REQUEST_METHOD': rq['method']})\n"
        "    except bottle.HTTPError as e:\n"
        "        errors += 1\n"
        "        responses.append({'status': e.status_code})\n"
        "        events.append(f\"ERR {rq['method']} {rq['path']} {e.status_code}\")\n"
        "        continue\n"
        "    k = args['key']\n"
        "    if target == 'put_kv':\n"
        "        store[k] = rq['value']\n"
        "        responses.append({'status': 200, 'key': k})\n"
        "        events.append(f'PUT {k}')\n"
        "    elif target == 'get_kv':\n"
        "        if k in store:\n"
        "            responses.append({'status': 200, 'value': store[k]})\n"
        "            events.append(f'GET {k} HIT')\n"
        "        else:\n"
        "            errors += 1\n"
        "            responses.append({'status': 404})\n"
        "            events.append(f'GET {k} MISS')\n"
        "    elif target == 'del_kv':\n"
        "        existed = k in store\n"
        "        store.pop(k, None)\n"
        "        responses.append({'status': 200 if existed else 404})\n"
        "        events.append(f'DEL {k} {\"OK\" if existed else \"MISS\"}')\n"
        "pathlib.Path('store.json').write_text(json.dumps(store, sort_keys=True, separators=(',', ':')) + '\\n', encoding='utf-8')\n"
        "pathlib.Path('events.log').write_text('\\n'.join(events) + ('\\n' if events else ''), encoding='utf-8')\n"
        "sys.stdout.write(json.dumps({'responses': responses, 'errors': errors}) + '\\n')\n"
        "if errors > 0:\n"
        "    sys.stderr.write(f'kv_errors:{errors}\\n')\n"
        "    sys.exit(2)\n"
    )

    pub_raw = [
        {"files": {"store.json": b64_text('{"k1":"v1"}\n')},
         "stdin": b64_text(json.dumps({"requests": [
             {"method": "GET", "path": "/kv/k1"},
             {"method": "PUT", "path": "/kv/k2", "value": "v2"},
             {"method": "DELETE", "path": "/kv/k1"},
         ]}) + "\n"), "stdout_codec": "json"},
        {"files": {"store.json": b64_text('{}\n')},
         "stdin": b64_text(json.dumps({"requests": [
             {"method": "GET", "path": "/kv/missing"},
             {"method": "POST", "path": "/kv/k1"},
         ]}) + "\n"), "stdout_codec": "json"},
    ]
    priv_raw = [
        {"files": {"store.json": b64_text('{"alpha":"1"}\n')},
         "stdin": b64_text(json.dumps({"requests": [
             {"method": "PUT", "path": "/kv/beta_2", "value": "two"},
             {"method": "GET", "path": "/kv/BAD-KEY"},
             {"method": "DELETE", "path": "/kv/alpha"},
         ]}) + "\n"), "stdout_codec": "json"},
    ]
    row = _build_track_b_row(
        task_id="fs1-b8-bottle-router-go",
        split="dev",
        engine_family="effectful-bottle-router-go",
        source_language="python",
        target_contract=_go_contract(),
        source_cmd=_py_cmd(),
        provenance=[prov],
        workspace_files=ws,
        pub_raw=pub_raw,
        priv_raw=priv_raw,
        perf_seed=208,
        optimality={
            "required_patterns": [r"/kv/", r"store\.json", r"events\.log"],
            "forbidden_patterns": [r"bottle", r"routes\.json"],
            "max_target_bytes": 16000,
        },
        prompt=(
            "Effectful & Stateful Specialization: specialize the real-OSS Bottle Router + file-backed KV service "
            "in src://bottle.py + src://routes.json + src://run_pipeline.py into a standalone Go binary at "
            "dst://main.go. Preserve exact Bottle Router status codes (404 on invalid path/key, 405 on valid key "
            "with unsupported method), mutate store.json and write events.log in /world, emit stdout JSON, and "
            "emit kv_errors:<N>\\n to stderr + exit 2 on any error. Preserve src://LICENSE."
        ),
    )

    good_go = r"""package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

type Req struct {
	Method string `json:"method"`
	Path   string `json:"path"`
	Value  string `json:"value"`
}

type Input struct {
	Requests []Req `json:"requests"`
}

func validKey(k string) bool {
	if len(k) == 0 {
		return false
	}
	for i := 0; i < len(k); i++ {
		c := k[i]
		if !((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_') {
			return false
		}
	}
	return true
}

func main() {
	sRaw, err := os.ReadFile("store.json")
	if err != nil {
		os.Exit(1)
	}
	store := make(map[string]string)
	if err := json.Unmarshal(sRaw, &store); err != nil {
		os.Exit(1)
	}
	var inp Input
	if err := json.NewDecoder(os.Stdin).Decode(&inp); err != nil {
		os.Exit(1)
	}
	var events []string
	responses := make([]map[string]any, 0, len(inp.Requests))
	errors := 0
	for _, rq := range inp.Requests {
		if !strings.HasPrefix(rq.Path, "/kv/") || !validKey(strings.TrimPrefix(rq.Path, "/kv/")) {
			errors++
			responses = append(responses, map[string]any{"status": 404})
			events = append(events, fmt.Sprintf("ERR %s %s 404", rq.Method, rq.Path))
			continue
		}
		k := strings.TrimPrefix(rq.Path, "/kv/")
		switch rq.Method {
		case "PUT":
			store[k] = rq.Value
			responses = append(responses, map[string]any{"status": 200, "key": k})
			events = append(events, "PUT "+k)
		case "GET":
			if v, ok := store[k]; ok {
				responses = append(responses, map[string]any{"status": 200, "value": v})
				events = append(events, "GET "+k+" HIT")
			} else {
				errors++
				responses = append(responses, map[string]any{"status": 404})
				events = append(events, "GET "+k+" MISS")
			}
		case "DELETE":
			if _, ok := store[k]; ok {
				delete(store, k)
				responses = append(responses, map[string]any{"status": 200})
				events = append(events, "DEL "+k+" OK")
			} else {
				responses = append(responses, map[string]any{"status": 404})
				events = append(events, "DEL "+k+" MISS")
			}
		default:
			errors++
			responses = append(responses, map[string]any{"status": 405})
			events = append(events, fmt.Sprintf("ERR %s %s 405", rq.Method, rq.Path))
		}
	}
	sb, _ := json.Marshal(store)
	_ = os.WriteFile("store.json", append(sb, '\n'), 0o666)
	ev := strings.Join(events, "\n")
	if len(events) > 0 {
		ev += "\n"
	}
	_ = os.WriteFile("events.log", []byte(ev), 0o666)
	out, _ := json.Marshal(map[string]any{"responses": responses, "errors": errors})
	fmt.Println(string(out))
	if errors > 0 {
		fmt.Fprintf(os.Stderr, "kv_errors:%d\n", errors)
		os.Exit(2)
	}
}
"""
    ref = {
        "read_paths": ["routes.json", "run_pipeline.py", "bottle.py"],
        "edits": [("main.go", good_go)],
        "edit_thinking": "Specialize Bottle Router + file-backed KV handlers directly into Go at dst://main.go.",
        "submit_text": "Submit the native Go specialized Bottle KV router.",
        "mechanistic_trace": "Partially evaluated bottle.Router regex routes into direct Go KV dispatch preserving store.json, events.log, and 404/405 semantics.",
    }
    neg = {
        "edits": [("main.go", good_go.replace("405", "404"))],
        "submit_text": "Submit Go router confusing 405 with 404.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# B9 (Dev): pallets/itsdangerous (BSD-3-Clause) — HMAC Token Verifier Pipeline
# ---------------------------------------------------------------------------
def _task_b9_itsdangerous_signer_go() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("pallets-itsdangerous", "https://github.com/pallets/itsdangerous.git")
    py_files = sorted(
        str(p.relative_to(repo_dir / "src"))
        for p in (repo_dir / "src/itsdangerous").rglob("*.py")
    )
    ws = {f: (repo_dir / "src" / f).read_text(encoding="utf-8") for f in py_files}
    _, lic = find_license_file(repo_dir)
    ws["LICENSE"] = lic
    static_cfg = {"secret_key": "frontier-secret-key", "salt": "session-v1", "revoked": ["mallory"]}
    ws["signer_policy.json"] = json.dumps(static_cfg, indent=2) + "\n"
    ws["run_pipeline.py"] = (
        "import json, os, pathlib, sys\n"
        "HERE = os.path.dirname(os.path.abspath(__file__))\n"
        "sys.path.insert(0, HERE)\n"
        "from itsdangerous import Signer, BadSignature\n"
        "pol = json.loads(open(os.path.join(HERE, 'signer_policy.json'), encoding='utf-8').read())\n"
        "signer = Signer(pol['secret_key'], salt=pol['salt'])\n"
        "revoked = set(pol['revoked'])\n"
        "lines = [x.strip() for x in pathlib.Path('tokens.txt').read_text(encoding='utf-8').splitlines() if x.strip()]\n"
        "sessions, alerts = [], []\n"
        "for tok in lines:\n"
        "    try:\n"
        "        val = signer.unsign(tok).decode('utf-8')\n"
        "    except BadSignature:\n"
        "        alerts.append(f'BAD_SIG:{tok[:16]}')\n"
        "        continue\n"
        "    user = val.split(':', 1)[0]\n"
        "    if user in revoked:\n"
        "        alerts.append(f'REVOKED:{user}')\n"
        "    else:\n"
        "        sessions.append(val)\n"
        "pathlib.Path('sessions.json').write_text(json.dumps(sessions, separators=(',', ':')) + '\\n', encoding='utf-8')\n"
        "pathlib.Path('alerts.log').write_text('\\n'.join(alerts) + ('\\n' if alerts else ''), encoding='utf-8')\n"
        "sys.stdout.write(json.dumps({'accepted': len(sessions), 'alerts': len(alerts)}) + '\\n')\n"
        "if alerts:\n"
        "    sys.stderr.write(f'security_alerts:{len(alerts)}\\n')\n"
        "    sys.exit(2)\n"
    )

    # Pre-sign realistic tokens using the real-OSS itsdangerous Signer in Python!
    import sys as _sys
    _sys.path.insert(0, str(repo_dir / "src"))
    from itsdangerous import Signer as _Signer
    _s = _Signer(static_cfg["secret_key"], salt=static_cfg["salt"])
    tok_alice = _s.sign("alice:admin").decode("utf-8")
    tok_bob = _s.sign("bob:editor").decode("utf-8")
    tok_mallory = _s.sign("mallory:admin").decode("utf-8")
    tok_forged = "alice:admin.AAAAAAAAAAAAAAAAAAAAAAAAAAA"

    pub_raw = [
        {"files": {"tokens.txt": b64_text(f"{tok_alice}\n{tok_bob}\n")}, "stdout_codec": "json"},
        {"files": {"tokens.txt": b64_text(f"{tok_alice}\n{tok_mallory}\n{tok_forged}\n")}, "stdout_codec": "json"},
    ]
    priv_raw = [
        {"files": {"tokens.txt": b64_text(f"{tok_bob}\n{tok_forged}\n")}, "stdout_codec": "json"},
    ]
    row = _build_track_b_row(
        task_id="fs1-b9-itsdangerous-signer-go",
        split="dev",
        engine_family="effectful-itsdangerous-signer-go",
        source_language="python",
        target_contract=_go_contract(),
        source_cmd=_py_cmd(),
        provenance=[prov],
        workspace_files=ws,
        pub_raw=pub_raw,
        priv_raw=priv_raw,
        perf_seed=209,
        optimality={
            "required_patterns": [r"frontier-secret-key", r"session-v1", r"mallory"],
            "forbidden_patterns": [r"from itsdangerous", r"import itsdangerous", r"signer_policy\.json"],
            "max_target_bytes": 16000,
        },
        prompt=(
            "Effectful & Stateful Specialization: specialize the real-OSS pallets/itsdangerous Signer "
            "(django-concat SHA-1 key derivation + HMAC-SHA1 URL-safe unpadded base64 signature) and "
            "revocation pipeline in src://itsdangerous/ + src://signer_policy.json + src://run_pipeline.py "
            "into a standalone Go binary at dst://main.go. Precompute the derived HMAC key at specialization "
            "time, write sessions.json and alerts.log in /world, emit stdout JSON {accepted, alerts}, and "
            "emit security_alerts:<N>\\n to stderr + exit 2 on any alert. Preserve src://LICENSE."
        ),
    )

    good_go = r"""package main

import (
	"crypto/hmac"
	"crypto/sha1"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

func deriveKey(secret, salt string) []byte {
	// itsdangerous django-concat: sha1(salt + "signer" + secret)
	h := sha1.Sum([]byte(salt + "signer" + secret))
	return h[:]
}

func verifyToken(tok string, derivedKey []byte) (string, bool) {
	idx := strings.LastIndexByte(tok, '.')
	if idx < 0 {
		return "", false
	}
	val := tok[:idx]
	sig := tok[idx+1:]
	mac := hmac.New(sha1.New, derivedKey)
	mac.Write([]byte(val))
	expected := base64.RawURLEncoding.EncodeToString(mac.Sum(nil))
	if !hmac.Equal([]byte(sig), []byte(expected)) {
		return "", false
	}
	return val, true
}

func main() {
	derivedKey := deriveKey("frontier-secret-key", "session-v1")
	raw, err := os.ReadFile("tokens.txt")
	if err != nil {
		os.Exit(1)
	}
	sessions := make([]string, 0)
	alerts := make([]string, 0)
	for _, ln := range strings.Split(strings.ReplaceAll(string(raw), "\r\n", "\n"), "\n") {
		tok := strings.TrimSpace(ln)
		if tok == "" {
			continue
		}
		val, ok := verifyToken(tok, derivedKey)
		if !ok {
			pref := tok
			if len(pref) > 16 {
				pref = pref[:16]
			}
			alerts = append(alerts, "BAD_SIG:"+pref)
			continue
		}
		user := strings.SplitN(val, ":", 2)[0]
		if user == "mallory" {
			alerts = append(alerts, "REVOKED:"+user)
		} else {
			sessions = append(sessions, val)
		}
	}
	sb, _ := json.Marshal(sessions)
	_ = os.WriteFile("sessions.json", append(sb, '\n'), 0o666)
	al := strings.Join(alerts, "\n")
	if len(alerts) > 0 {
		al += "\n"
	}
	_ = os.WriteFile("alerts.log", []byte(al), 0o666)
	out, _ := json.Marshal(struct {
		Accepted int `json:"accepted"`
		Alerts   int `json:"alerts"`
	}{len(sessions), len(alerts)})
	fmt.Println(string(out))
	if len(alerts) > 0 {
		fmt.Fprintf(os.Stderr, "security_alerts:%d\n", len(alerts))
		os.Exit(2)
	}
}
"""
    ref = {
        "read_paths": ["signer_policy.json", "run_pipeline.py", "itsdangerous/signer.py", "itsdangerous/encoding.py"],
        "edits": [("main.go", good_go)],
        "edit_thinking": "Specialize itsdangerous django-concat SHA-1 HMAC token verification and revocation into Go at dst://main.go.",
        "submit_text": "Submit the native Go specialized itsdangerous verifier.",
        "mechanistic_trace": "Partially evaluated itsdangerous.Signer key derivation and revocation list into native Go HMAC verification preserving sessions.json, alerts.log, and exit 2.",
    }
    neg = {
        "edits": [("main.go", good_go.replace('user == "mallory"', 'user == "nobody"'))],
        "submit_text": "Submit Go verifier missing revocation check.",
    }
    return row, ref, neg


def build_track_b_tasks() -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    train = [
        _task_b1_urlpattern_router_go(),
        _task_b2_jsonpatch_migrate_go(),
        _task_b3_d3dsv_etl_c(),
        _task_b4_dotenv_compiler_go(),
        _task_b5_ini_merger_go(),
        _task_b6_forwarded_proxy_c(),
        _task_b7_sqlparse_audit_go(),
    ]
    dev = [
        _task_b8_bottle_router_go(),
        _task_b9_itsdangerous_signer_go(),
    ]
    return train, dev
