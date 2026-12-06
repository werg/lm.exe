"""Track A: Compositional `Interpret -> Specialize -> Native Compile` with Real Speedup Gates.

7 Train + 2 strictly disjoint Dev interactive TransformRepoEnv tasks from 9 brand-new
permissive real-OSS repositories:
  Train:
    A1. jmespath/jmespath.py (MIT)          — Python JMESPath query engine -> Native C
    A2. danthedeckie/simpleeval (MIT)       — Python AST expression engine -> Native C
    A3. noahmorrison/chevron (MIT)          — Python Mustache template engine -> Native Go
    A4. jwadhams/json-logic-js (MIT)        — JS JsonLogic policy engine -> Native C
    A5. lukeed/templite (MIT)               — JS template interpolator -> Native C
    A6. pyeve/cerberus (ISC)                — Python schema validator -> Native Go
    A7. jakesgordon/javascript-state-machine (MIT) — JS FSM interpreter -> Native C
  Dev (strictly disjoint OSS repos):
    A8. janl/mustache.js (MIT)              — JS Mustache template engine -> Native Go
    A9. jmespath/jmespath.js (Apache-2.0)   — JS JMESPath filter+projection engine -> Native C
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

TRACK_NAME = "compositional_interpret_specialize_native"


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


def _py_source_cmd(entry: str = "run_interp.py") -> dict[str, Any]:
    return {"language": "python", "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}


def _js_source_cmd(entry: str = "run_interp.js") -> dict[str, Any]:
    return {"language": "javascript", "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}


def _build_track_a_row(
    *,
    task_id: str,
    split: str,
    engine_family: str,
    source_language: str,
    target_contract: dict[str, Any],
    source_cmd: dict[str, Any],
    prov: dict[str, str],
    workspace_files: dict[str, str],
    pub_raw: list[dict[str, Any]],
    priv_raw: list[dict[str, Any]],
    prompt: str,
    perf_seed: int,
    optimality: dict[str, Any],
    min_speedup: float = 2.0,
) -> dict[str, Any]:
    pub_cases = capture_oracle_cases(workspace_files, source_cmd, pub_raw)
    priv_cases = capture_oracle_cases(workspace_files, source_cmd, priv_raw)
    all_cases = [*pub_cases, *priv_cases]
    perf_indices = [0, len(pub_cases)] if len(all_cases) >= 2 else [0]
    perf_spec = build_performance_spec(
        workspace_files, source_cmd, perf_indices,
        pairs=6, seed=perf_seed, reward_artifact_size=True,
    )
    return {
        "id": task_id,
        "task_id": task_id,
        "split": split,
        "track": TRACK_NAME,
        "operator": "compositional_specialize_compile",
        "engine_family": engine_family,
        "lineage": "frontier_s1_compositional_futamura",
        "language": target_contract["language"],
        "source_language": source_language,
        "source_entry": source_cmd["entry"],
        "source_cmd": source_cmd,
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt,
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_contract": target_contract,
            "public_cases": pub_cases,
            "private_cases": priv_cases,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "performance": perf_spec,
            "frontier_s1": {
                "mode": "compositional_speedup",
                "min_speedup": min_speedup,
                "min_seconds_saved": 0.005,
                "optimality": optimality,
            },
        },
    }


def _copy_repo_files(repo_dir: Path, rel_paths: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in rel_paths:
        out[rel] = (repo_dir / rel).read_text(encoding="utf-8")
    _, lic = find_license_file(repo_dir)
    out["LICENSE"] = lic
    return out


# ---------------------------------------------------------------------------
# A1 (Train): jmespath/jmespath.py (MIT) — Python JMESPath -> Native C
# ---------------------------------------------------------------------------
def _task_a1_jmespath_py_to_c() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("jmespath-py", "https://github.com/jmespath/jmespath.py.git")
    ws = _copy_repo_files(repo_dir, [
        "jmespath/__init__.py", "jmespath/ast.py", "jmespath/compat.py",
        "jmespath/exceptions.py", "jmespath/functions.py", "jmespath/lexer.py",
        "jmespath/parser.py", "jmespath/visitor.py",
    ])
    static_spec = {
        "query": "records[?active && score >= `75` && tier != 'bronze'].{id: id, metric: score}",
        "aggregate": "sum_and_count",
    }
    ws["static_spec.json"] = json.dumps(static_spec, indent=2) + "\n"
    ws["run_interp.py"] = (
        "import json, os, sys\n"
        "HERE = os.path.dirname(os.path.abspath(__file__))\n"
        "sys.path.insert(0, HERE)\n"
        "import jmespath\n"
        "spec = json.loads(open(os.path.join(HERE, 'static_spec.json'), encoding='utf-8').read())\n"
        "data = json.loads(sys.stdin.read())\n"
        "matches = jmespath.search(spec['query'], data) or []\n"
        "total = sum(m['metric'] for m in matches)\n"
        "top_id = max((m['id'] for m in matches), default=-1)\n"
        "sys.stdout.write(json.dumps({'count': len(matches), 'sum': total, 'max_id': top_id}) + '\\n')\n"
    )

    def make_batch(n: int, seed: int) -> dict[str, Any]:
        tiers = ("bronze", "silver", "gold", "platinum")
        recs = []
        v = seed
        for i in range(n):
            v = (v * 1103515245 + 12345) & 0x7FFFFFFF
            recs.append({
                "id": i + 1,
                "active": bool((v >> 3) & 1),
                "score": 40 + (v % 61),
                "tier": tiers[(v >> 7) & 3],
            })
        return {"records": recs}

    pub_raw = [
        {"stdin": b64_text(json.dumps(make_batch(1400, 11)) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps(make_batch(300, 99)) + "\n"), "stdout_codec": "json"},
    ]
    priv_raw = [
        {"stdin": b64_text(json.dumps(make_batch(1600, 42)) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps({"records": []}) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps({"records": [
            {"id": 9, "active": True, "score": 75, "tier": "silver"},
            {"id": 10, "active": True, "score": 74, "tier": "gold"},
            {"id": 11, "active": True, "score": 95, "tier": "bronze"},
            {"id": 12, "active": False, "score": 99, "tier": "platinum"},
        ]}) + "\n"), "stdout_codec": "json"},
    ]

    row = _build_track_a_row(
        task_id="fs1-a1-jmespath-py-to-c",
        split="train",
        engine_family="compositional-jmespath-py-to-c",
        source_language="python",
        target_contract=_c_contract(),
        source_cmd=_py_source_cmd(),
        prov=prov,
        workspace_files=ws,
        pub_raw=pub_raw,
        priv_raw=priv_raw,
        perf_seed=101,
        min_speedup=2.5,
        optimality={
            "required_patterns": [r"75", r"bronze"],
            "forbidden_patterns": [r"jmespath", r"static_spec\.json"],
            "max_target_bytes": 16000,
        },
        prompt=(
            "Compositional Futamura Specialization + Native Lowering: specialize the real-OSS Python JMESPath "
            "query interpreter in src://jmespath/ against src://static_spec.json and src://run_interp.py, and "
            "lower the residual directly to a standalone static C executable at dst://main.c. "
            "Eliminate all runtime JMESPath lexing/parsing/AST interpretation: inline the exact filter predicate "
            "(active == true && score >= 75 && tier != \"bronze\") and projection/aggregation directly in C so "
            "dst://main.c produces identical semantic JSON stdout ({count, sum, max_id}) while beating the Python "
            "interpreter substantially in Bubblewrap wall-clock execution time. Preserve src://LICENSE at dst://LICENSE."
        ),
    )

    good_c = r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

static char *read_all(size_t *out_len) {
    size_t cap = 65536, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) exit(1);
    for (;;) {
        if (len + 4096 >= cap) {
            cap *= 2;
            buf = (char *)realloc(buf, cap);
            if (!buf) exit(1);
        }
        size_t n = fread(buf + len, 1, 4096, stdin);
        len += n;
        if (n < 4096) break;
    }
    buf[len] = '\0';
    *out_len = len;
    return buf;
}

static const char *skip_ws(const char *p) {
    while (*p && isspace((unsigned char)*p)) p++;
    return p;
}

static const char *parse_str(const char *p, char *dst, size_t max_len) {
    if (*p != '"') return p;
    p++;
    size_t i = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) p++;
        if (i + 1 < max_len) dst[i++] = *p;
        p++;
    }
    dst[i] = '\0';
    if (*p == '"') p++;
    return p;
}

static const char *skip_val(const char *p) {
    p = skip_ws(p);
    if (*p == '"') {
        char tmp[16];
        return parse_str(p, tmp, sizeof(tmp));
    }
    if (*p == '{' || *p == '[') {
        char open = *p++, close = (open == '{') ? '}' : ']';
        int depth = 1;
        while (*p && depth > 0) {
            if (*p == '"') { char tmp[8]; p = parse_str(p, tmp, sizeof(tmp)); continue; }
            if (*p == open) depth++;
            else if (*p == close) depth--;
            p++;
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return p;
}

int main(void) {
    size_t n = 0;
    char *buf = read_all(&n);
    const char *p = strstr(buf, "\"records\"");
    long long count = 0, sum = 0, max_id = -1;
    if (p) {
        p = strchr(p, '[');
        if (p) {
            p++;
            for (;;) {
                p = skip_ws(p);
                if (!*p || *p == ']') break;
                if (*p == ',') { p++; continue; }
                if (*p != '{') { p = skip_val(p); continue; }
                p++;
                long long id = 0, score = 0;
                int active = 0;
                char tier[64] = "";
                for (;;) {
                    p = skip_ws(p);
                    if (!*p || *p == '}') { if (*p == '}') p++; break; }
                    if (*p == ',') { p++; continue; }
                    char key[64] = "";
                    p = parse_str(p, key, sizeof(key));
                    p = skip_ws(p);
                    if (*p == ':') p++;
                    p = skip_ws(p);
                    if (strcmp(key, "id") == 0) {
                        id = strtoll(p, (char **)&p, 10);
                    } else if (strcmp(key, "score") == 0) {
                        score = strtoll(p, (char **)&p, 10);
                    } else if (strcmp(key, "active") == 0) {
                        if (strncmp(p, "true", 4) == 0) { active = 1; p += 4; }
                        else if (strncmp(p, "false", 5) == 0) { active = 0; p += 5; }
                        else p = skip_val(p);
                    } else if (strcmp(key, "tier") == 0) {
                        p = parse_str(p, tier, sizeof(tier));
                    } else {
                        p = skip_val(p);
                    }
                }
                if (active && score >= 75 && strcmp(tier, "bronze") != 0) {
                    count++;
                    sum += score;
                    if (id > max_id) max_id = id;
                }
            }
        }
    }
    printf("{\"count\":%lld,\"sum\":%lld,\"max_id\":%lld}\n", count, sum, max_id);
    free(buf);
    return 0;
}
"""
    ref = {
        "read_paths": ["static_spec.json", "run_interp.py", "jmespath/__init__.py", "jmespath/visitor.py"],
        "scratch_note": {
            "query": static_spec["query"],
            "specialized_predicate": "active == true && score >= 75 && tier != 'bronze'",
            "target_outputs": ["count", "sum", "max_id"],
            "empty_max_id": -1,
        },
        "edits": [("main.c", good_c)],
        "edit_thinking": "Compile the specialized JMESPath query predicate directly to zero-overhead native C in dst://main.c and copy LICENSE.",
        "submit_text": "Submit the native C specialized JMESPath query binary.",
        "mechanistic_trace": "Specialized jmespath.py filter+projection query into a direct streaming C parser with constant-folded predicate (active && score >= 75 && tier != 'bronze').",
    }
    neg = {
        "edits": [("main.c", good_c.replace("score >= 75", "score > 75"))],
        "submit_text": "Submit buggy off-by-one C binary.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# A2 (Train): danthedeckie/simpleeval (MIT) — Python AST evaluator -> Native C
# ---------------------------------------------------------------------------
def _task_a2_simpleeval_py_to_c() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("simpleeval", "https://github.com/danthedeckie/simpleeval.git")
    ws = _copy_repo_files(repo_dir, ["simpleeval.py"])
    static_spec = {
        "formulas": {
            "risk": "(base * 3 + weight * 5 - discount * 2) if flag else (base * 2 + weight * 4)",
            "capped": "risk if risk < 500 else 500",
        }
    }
    ws["static_spec.json"] = json.dumps(static_spec, indent=2) + "\n"
    ws["run_interp.py"] = (
        "import json, os, sys\n"
        "HERE = os.path.dirname(os.path.abspath(__file__))\n"
        "sys.path.insert(0, HERE)\n"
        "from simpleeval import simple_eval\n"
        "spec = json.loads(open(os.path.join(HERE, 'static_spec.json'), encoding='utf-8').read())\n"
        "items = json.loads(sys.stdin.read())['items']\n"
        "total = 0\n"
        "capped_hits = 0\n"
        "xor_hash = 0\n"
        "for it in items:\n"
        "    r = simple_eval(spec['formulas']['risk'], names=it)\n"
        "    c = simple_eval(spec['formulas']['capped'], names={'risk': r})\n"
        "    total += c\n"
        "    if c == 500:\n"
        "        capped_hits += 1\n"
        "    xor_hash ^= (c * 131 + it['base'])\n"
        "sys.stdout.write(json.dumps({'total': total, 'capped_hits': capped_hits, 'xor_hash': xor_hash}) + '\\n')\n"
    )

    def make_batch(n: int, seed: int) -> dict[str, Any]:
        items = []
        v = seed
        for _ in range(n):
            v = (v * 1664525 + 1013904223) & 0x7FFFFFFF
            items.append({
                "base": 10 + (v % 180),
                "weight": (v >> 4) % 90,
                "discount": (v >> 10) % 40,
                "flag": bool((v >> 16) & 1),
            })
        return {"items": items}

    pub_raw = [
        {"stdin": b64_text(json.dumps(make_batch(900, 7)) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps(make_batch(200, 19)) + "\n"), "stdout_codec": "json"},
    ]
    priv_raw = [
        {"stdin": b64_text(json.dumps(make_batch(1000, 31)) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps({"items": []}) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps({"items": [
            {"base": 100, "weight": 40, "discount": 0, "flag": True},
            {"base": 100, "weight": 40, "discount": 5, "flag": False},
        ]}) + "\n"), "stdout_codec": "json"},
    ]
    row = _build_track_a_row(
        task_id="fs1-a2-simpleeval-py-to-c",
        split="train",
        engine_family="compositional-simpleeval-py-to-c",
        source_language="python",
        target_contract=_c_contract(),
        source_cmd=_py_source_cmd(),
        prov=prov,
        workspace_files=ws,
        pub_raw=pub_raw,
        priv_raw=priv_raw,
        perf_seed=102,
        min_speedup=3.0,
        optimality={
            "required_patterns": [r"500", r"131"],
            "forbidden_patterns": [r"simpleeval", r"static_spec\.json"],
            "max_target_bytes": 16000,
        },
        prompt=(
            "Compositional Futamura Specialization + Native Lowering: specialize the real-OSS Python AST "
            "expression interpreter in src://simpleeval.py over the fixed risk/cap formulas in src://static_spec.json "
            "and src://run_interp.py, and compile directly to a standalone static C executable at dst://main.c. "
            "Eliminate all Python AST parsing/eval loops and preserve exact semantic JSON output "
            "({total, capped_hits, xor_hash}) while achieving major wall-clock speedup. Preserve src://LICENSE at dst://LICENSE."
        ),
    )

    good_c = r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

static char *read_all(void) {
    size_t cap = 65536, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) exit(1);
    for (;;) {
        if (len + 4096 >= cap) { cap *= 2; buf = (char *)realloc(buf, cap); if (!buf) exit(1); }
        size_t n = fread(buf + len, 1, 4096, stdin);
        len += n;
        if (n < 4096) break;
    }
    buf[len] = '\0';
    return buf;
}

static const char *skip_ws(const char *p) { while (*p && isspace((unsigned char)*p)) p++; return p; }

static const char *parse_str(const char *p, char *dst, size_t mx) {
    if (*p != '"') return p;
    p++;
    size_t i = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) p++;
        if (i + 1 < mx) dst[i++] = *p;
        p++;
    }
    dst[i] = '\0';
    if (*p == '"') p++;
    return p;
}

int main(void) {
    char *buf = read_all();
    const char *p = strstr(buf, "\"items\"");
    long long total = 0, capped_hits = 0, xor_hash = 0;
    if (p && (p = strchr(p, '[')) != NULL) {
        p++;
        for (;;) {
            p = skip_ws(p);
            if (!*p || *p == ']') break;
            if (*p == ',') { p++; continue; }
            if (*p != '{') { p++; continue; }
            p++;
            long long base = 0, weight = 0, discount = 0;
            int flag = 0;
            for (;;) {
                p = skip_ws(p);
                if (!*p || *p == '}') { if (*p == '}') p++; break; }
                if (*p == ',') { p++; continue; }
                char key[32] = "";
                p = parse_str(p, key, sizeof(key));
                p = skip_ws(p);
                if (*p == ':') p++;
                p = skip_ws(p);
                if (strcmp(key, "base") == 0) base = strtoll(p, (char **)&p, 10);
                else if (strcmp(key, "weight") == 0) weight = strtoll(p, (char **)&p, 10);
                else if (strcmp(key, "discount") == 0) discount = strtoll(p, (char **)&p, 10);
                else if (strcmp(key, "flag") == 0) {
                    if (strncmp(p, "true", 4) == 0) { flag = 1; p += 4; }
                    else { flag = 0; p += 5; }
                } else {
                    while (*p && *p != ',' && *p != '}') p++;
                }
            }
            long long r = flag ? (base * 3 + weight * 5 - discount * 2) : (base * 2 + weight * 4);
            long long c = (r < 500) ? r : 500;
            total += c;
            if (c == 500) capped_hits++;
            xor_hash ^= (c * 131 + base);
        }
    }
    printf("{\"total\":%lld,\"capped_hits\":%lld,\"xor_hash\":%lld}\n", total, capped_hits, xor_hash);
    free(buf);
    return 0;
}
"""
    ref = {
        "read_paths": ["static_spec.json", "run_interp.py", "simpleeval.py"],
        "edits": [("main.c", good_c)],
        "edit_thinking": "Inline the constant-folded simpleeval risk/cap arithmetic directly into native C at dst://main.c.",
        "submit_text": "Submit the native C specialized simpleeval residual.",
        "mechanistic_trace": "Specialized simpleeval.py AST expressions into native C integer arithmetic with zero runtime AST interpretation.",
    }
    neg = {
        "edits": [("main.c", good_c.replace("weight * 5", "weight * 6"))],
        "submit_text": "Submit wrong coefficient C residual.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# A3 (Train): noahmorrison/chevron (MIT) — Python Mustache -> Native Go
# ---------------------------------------------------------------------------
def _task_a3_chevron_py_to_go() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("chevron", "https://github.com/noahmorrison/chevron.git")
    ws = _copy_repo_files(repo_dir, [
        "chevron/__init__.py", "chevron/main.py", "chevron/metadata.py", "chevron/renderer.py", "chevron/tokenizer.py",
    ])
    static_spec = {
        "template": (
            "[{{code}}] {{customer}}:"
            "{{#vip}}*VIP*{{/vip}}{{^vip}}STD{{/vip}}|"
            "{{#items}}{{sku}}={{qty}};{{/items}}"
        )
    }
    ws["static_spec.json"] = json.dumps(static_spec, indent=2) + "\n"
    ws["run_interp.py"] = (
        "import hashlib, json, os, sys\n"
        "HERE = os.path.dirname(os.path.abspath(__file__))\n"
        "sys.path.insert(0, HERE)\n"
        "import chevron\n"
        "tpl = json.loads(open(os.path.join(HERE, 'static_spec.json'), encoding='utf-8').read())['template']\n"
        "orders = json.loads(sys.stdin.read())['orders']\n"
        "rendered = [chevron.render(tpl, o) for o in orders]\n"
        "joined = '\\n'.join(rendered)\n"
        "digest = hashlib.sha256(joined.encode('utf-8')).hexdigest()\n"
        "sys.stdout.write(json.dumps({'count': len(rendered), 'sha256': digest, 'sample': rendered[:2]}) + '\\n')\n"
    )

    def make_batch(n: int, seed: int) -> dict[str, Any]:
        names = ("Ada & Co", "Lin <Lab>", "O'Neil", "Turing \"HQ\"")
        orders = []
        v = seed
        for i in range(n):
            v = (v * 1103515245 + 12345) & 0x7FFFFFFF
            items = [{"sku": f"S{(v + k) % 9}", "qty": 1 + ((v >> k) % 4)} for k in range(1 + (v % 3))]
            orders.append({
                "code": f"ORD-{i}",
                "customer": names[v % len(names)],
                "vip": bool((v >> 5) & 1),
                "items": items if (v % 7 != 0) else [],
            })
        return {"orders": orders}

    pub_raw = [
        {"stdin": b64_text(json.dumps(make_batch(1000, 5)) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps(make_batch(150, 17)) + "\n"), "stdout_codec": "json"},
    ]
    priv_raw = [
        {"stdin": b64_text(json.dumps(make_batch(1100, 73)) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps({"orders": []}) + "\n"), "stdout_codec": "json"},
    ]
    row = _build_track_a_row(
        task_id="fs1-a3-chevron-py-to-go",
        split="train",
        engine_family="compositional-chevron-py-to-go",
        source_language="python",
        target_contract=_go_contract(),
        source_cmd=_py_source_cmd(),
        prov=prov,
        workspace_files=ws,
        pub_raw=pub_raw,
        priv_raw=priv_raw,
        perf_seed=103,
        min_speedup=2.0,
        optimality={
            "required_patterns": [r"\*VIP\*", r"STD"],
            "forbidden_patterns": [r"chevron", r"static_spec\.json"],
            "max_target_bytes": 16000,
        },
        prompt=(
            "Compositional Futamura Specialization + Native Lowering: specialize the real-OSS Python Mustache "
            "template interpreter in src://chevron/ over the fixed template in src://static_spec.json and "
            "src://run_interp.py, and lower directly to a standalone Go binary at dst://main.go. "
            "Match Chevron's exact HTML escaping rules (&, <, >, \", ') and Mustache section/inverted-section "
            "semantics with zero runtime template parsing, beating Python substantially in Bubblewrap wall-clock time. "
            "Preserve src://LICENSE at dst://LICENSE."
        ),
    )

    good_go = r"""package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"strconv"
	"strings"
)

type Item struct {
	SKU string `json:"sku"`
	Qty int    `json:"qty"`
}

type Order struct {
	Code     string `json:"code"`
	Customer string `json:"customer"`
	VIP      bool   `json:"vip"`
	Items    []Item `json:"items"`
}

type Req struct {
	Orders []Order `json:"orders"`
}

func escapeChevron(s string) string {
	var b strings.Builder
	b.Grow(len(s) + 8)
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '&':
			b.WriteString("&amp;")
		case '"':
			b.WriteString("&quot;")
		case '<':
			b.WriteString("&lt;")
		case '>':
			b.WriteString("&gt;")
		default:
			b.WriteByte(s[i])
		}
	}
	return b.String()
}

func main() {
	var req Req
	if err := json.NewDecoder(os.Stdin).Decode(&req); err != nil {
		os.Exit(1)
	}
	var all strings.Builder
	sample := make([]string, 0, 2)
	for i, o := range req.Orders {
		var line strings.Builder
		line.WriteByte('[')
		line.WriteString(escapeChevron(o.Code))
		line.WriteString("] ")
		line.WriteString(escapeChevron(o.Customer))
		line.WriteByte(':')
		if o.VIP {
			line.WriteString("*VIP*")
		} else {
			line.WriteString("STD")
		}
		line.WriteByte('|')
		for _, it := range o.Items {
			line.WriteString(escapeChevron(it.SKU))
			line.WriteByte('=')
			line.WriteString(strconv.Itoa(it.Qty))
			line.WriteByte(';')
		}
		s := line.String()
		if i > 0 {
			all.WriteByte('\n')
		}
		all.WriteString(s)
		if len(sample) < 2 {
			sample = append(sample, s)
		}
	}
	sum := sha256.Sum256([]byte(all.String()))
	out := struct {
		Count  int      `json:"count"`
		SHA256 string   `json:"sha256"`
		Sample []string `json:"sample"`
	}{
		Count:  len(req.Orders),
		SHA256: hex.EncodeToString(sum[:]),
		Sample: sample,
	}
	_ = json.NewEncoder(os.Stdout).Encode(out)
}
"""
    ref = {
        "read_paths": ["static_spec.json", "run_interp.py", "chevron/renderer.py"],
        "edits": [("main.go", good_go)],
        "edit_thinking": "Compile the Chevron Mustache template and exact HTML escaper into standalone native Go at dst://main.go.",
        "submit_text": "Submit the native Go specialized Chevron template renderer.",
        "mechanistic_trace": "Specialized chevron/renderer.py template AST and HTML escaper into direct Go strings.Builder emission.",
    }
    neg = {
        "edits": [("main.go", good_go.replace('"&quot;"', '"&amp;"'))],
        "submit_text": "Submit Go renderer with wrong quote escape.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# A4 (Train): jwadhams/json-logic-js (MIT) — JS JsonLogic -> Native C
# ---------------------------------------------------------------------------
def _task_a4_jsonlogic_js_to_c() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("json-logic-js", "https://github.com/jwadhams/json-logic-js.git")
    ws = _copy_repo_files(repo_dir, ["logic.js"])
    static_spec = {
        "rule": {
            "if": [
                {"and": [{">=": [{"var": "credit"}, 700]}, {"<": [{"var": "dti"}, 35]}]},
                "approve",
                {"or": [{">=": [{"var": "collateral"}, 50000]}, {"==": [{"var": "vip"}, True]}]},
                "review",
                "deny",
            ]
        }
    }
    ws["static_spec.json"] = json.dumps(static_spec, indent=2) + "\n"
    ws["run_interp.js"] = (
        "const fs = require('fs');\n"
        "const path = require('path');\n"
        "const jsonLogic = require('./logic.js');\n"
        "const spec = JSON.parse(fs.readFileSync(path.join(__dirname, 'static_spec.json'), 'utf8'));\n"
        "const apps = JSON.parse(fs.readFileSync(0, 'utf8')).applications;\n"
        "const counts = {approve: 0, review: 0, deny: 0};\n"
        "for (const a of apps) {\n"
        "  const d = jsonLogic.apply(spec.rule, a);\n"
        "  counts[d] += 1;\n"
        "}\n"
        "process.stdout.write(JSON.stringify(counts) + '\\n');\n"
    )

    def make_batch(n: int, seed: int) -> dict[str, Any]:
        apps = []
        v = seed
        for _ in range(n):
            v = (v * 1103515245 + 12345) & 0x7FFFFFFF
            apps.append({
                "credit": 550 + (v % 300),
                "dti": (v >> 4) % 60,
                "collateral": ((v >> 9) % 80) * 1000,
                "vip": bool((v >> 17) & 1),
            })
        return {"applications": apps}

    pub_raw = [
        {"stdin": b64_text(json.dumps(make_batch(6000, 13)) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps(make_batch(800, 29)) + "\n"), "stdout_codec": "json"},
    ]
    priv_raw = [
        {"stdin": b64_text(json.dumps(make_batch(6500, 53)) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps({"applications": [
            {"credit": 700, "dti": 34, "collateral": 0, "vip": False},
            {"credit": 700, "dti": 35, "collateral": 50000, "vip": False},
            {"credit": 600, "dti": 40, "collateral": 49999, "vip": True},
            {"credit": 600, "dti": 40, "collateral": 49999, "vip": False},
        ]}) + "\n"), "stdout_codec": "json"},
    ]
    row = _build_track_a_row(
        task_id="fs1-a4-jsonlogic-js-to-c",
        split="train",
        engine_family="compositional-jsonlogic-js-to-c",
        source_language="javascript",
        target_contract=_c_contract(),
        source_cmd=_js_source_cmd(),
        prov=prov,
        workspace_files=ws,
        pub_raw=pub_raw,
        priv_raw=priv_raw,
        perf_seed=104,
        min_speedup=2.5,
        optimality={
            "required_patterns": [r"700", r"50000"],
            "forbidden_patterns": [r"jsonLogic", r"static_spec\.json"],
            "max_target_bytes": 16000,
        },
        prompt=(
            "Compositional Futamura Specialization + Native Lowering: specialize the real-OSS JS JsonLogic "
            "policy interpreter in src://logic.js against src://static_spec.json and src://run_interp.js, and "
            "compile directly to a standalone static C executable at dst://main.c. "
            "Eliminate all runtime JSON-tree policy dispatch and inline the exact approve/review/deny decision tree "
            "directly in C, matching {approve, review, deny} counts while significantly beating Node wall-clock time. "
            "Preserve src://LICENSE at dst://LICENSE."
        ),
    )

    good_c = r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

static char *read_all(void) {
    size_t cap = 65536, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) exit(1);
    for (;;) {
        if (len + 4096 >= cap) { cap *= 2; buf = (char *)realloc(buf, cap); if (!buf) exit(1); }
        size_t n = fread(buf + len, 1, 4096, stdin);
        len += n;
        if (n < 4096) break;
    }
    buf[len] = '\0';
    return buf;
}

static const char *skip_ws(const char *p) { while (*p && isspace((unsigned char)*p)) p++; return p; }
static const char *parse_str(const char *p, char *dst, size_t mx) {
    if (*p != '"') return p;
    p++;
    size_t i = 0;
    while (*p && *p != '"') { if (*p == '\\' && p[1]) p++; if (i + 1 < mx) dst[i++] = *p; p++; }
    dst[i] = '\0';
    if (*p == '"') p++;
    return p;
}

int main(void) {
    char *buf = read_all();
    const char *p = strstr(buf, "\"applications\"");
    long long approve = 0, review = 0, deny = 0;
    if (p && (p = strchr(p, '[')) != NULL) {
        p++;
        for (;;) {
            p = skip_ws(p);
            if (!*p || *p == ']') break;
            if (*p == ',') { p++; continue; }
            if (*p != '{') { p++; continue; }
            p++;
            long long credit = 0, dti = 0, collateral = 0;
            int vip = 0;
            for (;;) {
                p = skip_ws(p);
                if (!*p || *p == '}') { if (*p == '}') p++; break; }
                if (*p == ',') { p++; continue; }
                char key[32] = "";
                p = parse_str(p, key, sizeof(key));
                p = skip_ws(p);
                if (*p == ':') p++;
                p = skip_ws(p);
                if (strcmp(key, "credit") == 0) credit = strtoll(p, (char **)&p, 10);
                else if (strcmp(key, "dti") == 0) dti = strtoll(p, (char **)&p, 10);
                else if (strcmp(key, "collateral") == 0) collateral = strtoll(p, (char **)&p, 10);
                else if (strcmp(key, "vip") == 0) {
                    if (strncmp(p, "true", 4) == 0) { vip = 1; p += 4; }
                    else { vip = 0; p += 5; }
                } else {
                    while (*p && *p != ',' && *p != '}') p++;
                }
            }
            if (credit >= 700 && dti < 35) approve++;
            else if (collateral >= 50000 || vip) review++;
            else deny++;
        }
    }
    printf("{\"approve\":%lld,\"review\":%lld,\"deny\":%lld}\n", approve, review, deny);
    free(buf);
    return 0;
}
"""
    ref = {
        "read_paths": ["static_spec.json", "run_interp.js", "logic.js"],
        "edits": [("main.c", good_c)],
        "edit_thinking": "Specialize the JsonLogic decision rule tree directly to native C conditionals in dst://main.c.",
        "submit_text": "Submit the native C specialized JsonLogic policy evaluator.",
        "mechanistic_trace": "Partially evaluated json-logic-js rule AST into direct C branch logic over parsed application records.",
    }
    neg = {
        "edits": [("main.c", good_c.replace("dti < 35", "dti <= 35"))],
        "submit_text": "Submit C evaluator with boundary bug.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# A5 (Train): lukeed/templite (MIT) — JS template engine -> Native C
# ---------------------------------------------------------------------------
def _task_a5_templite_js_to_c() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("templite", "https://github.com/lukeed/templite.git")
    _, lic = find_license_file(repo_dir)
    ws = {
        "templite.mjs": (repo_dir / "src/index.js").read_text(encoding="utf-8"),
        "LICENSE": lic,
    }
    static_spec = {"template": "svc={{svc}} host={{host}} port={{port}} region={{region}}"}
    ws["static_spec.json"] = json.dumps(static_spec, indent=2) + "\n"
    ws["run_interp.mjs"] = (
        "import fs from 'node:fs';\n"
        "import path from 'node:path';\n"
        "import { fileURLToPath } from 'node:url';\n"
        "import templite from './templite.mjs';\n"
        "const here = path.dirname(fileURLToPath(import.meta.url));\n"
        "const tpl = JSON.parse(fs.readFileSync(path.join(here, 'static_spec.json'), 'utf8')).template;\n"
        "const rows = JSON.parse(fs.readFileSync(0, 'utf8')).rows;\n"
        "let totalBytes = 0, fnv = 2166136261 >>> 0;\n"
        "const sample = [];\n"
        "for (let i = 0; i < rows.length; i++) {\n"
        "  const s = templite(tpl, rows[i]);\n"
        "  totalBytes += Buffer.byteLength(s, 'utf8');\n"
        "  for (let j = 0; j < s.length; j++) {\n"
        "    fnv ^= s.charCodeAt(j);\n"
        "    fnv = Math.imul(fnv, 16777619) >>> 0;\n"
        "  }\n"
        "  if (i < 2) sample.push(s);\n"
        "}\n"
        "process.stdout.write(JSON.stringify({count: rows.length, total_bytes: totalBytes, fnv32: fnv, sample}) + '\\n');\n"
    )

    def make_batch(n: int, seed: int) -> dict[str, Any]:
        svcs = ("auth", "billing", "edge", "search")
        regs = ("us-east", "eu-west", "ap-south")
        rows = []
        v = seed
        for i in range(n):
            v = (v * 1103515245 + 12345) & 0x7FFFFFFF
            rows.append({
                "svc": svcs[v % len(svcs)],
                "host": f"n{i % 64}.internal",
                "port": 8000 + (v % 1000),
                "region": regs[(v >> 5) % len(regs)],
            })
        return {"rows": rows}

    pub_raw = [
        {"stdin": b64_text(json.dumps(make_batch(6000, 17)) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps(make_batch(400, 23)) + "\n"), "stdout_codec": "json"},
    ]
    priv_raw = [
        {"stdin": b64_text(json.dumps(make_batch(6500, 89)) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps({"rows": [{"svc": "api", "host": "h1", "port": 443, "region": "us"}]}) + "\n"), "stdout_codec": "json"},
    ]
    row = _build_track_a_row(
        task_id="fs1-a5-templite-js-to-c",
        split="train",
        engine_family="compositional-templite-js-to-c",
        source_language="javascript",
        target_contract=_c_contract(),
        source_cmd=_js_source_cmd("run_interp.mjs"),
        prov=prov,
        workspace_files=ws,
        pub_raw=pub_raw,
        priv_raw=priv_raw,
        perf_seed=105,
        min_speedup=2.5,
        optimality={
            "required_patterns": [r"svc=", r"region="],
            "forbidden_patterns": [r"templite", r"static_spec\.json"],
            "max_target_bytes": 16000,
        },
        prompt=(
            "Compositional Futamura Specialization + Native Lowering: specialize the real-OSS JS template "
            "interpolator in src://templite.mjs against src://static_spec.json and src://run_interp.mjs, and "
            "compile directly to a standalone static C executable at dst://main.c. "
            "Eliminate all regex-based template placeholder scanning and emit the exact specialized string format "
            "with identical {count, total_bytes, fnv32, sample} JSON output while beating Node wall-clock time. "
            "Preserve src://LICENSE at dst://LICENSE."
        ),
    )

    good_c = r"""#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>

static char *read_all(void) {
    size_t cap = 65536, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) exit(1);
    for (;;) {
        if (len + 4096 >= cap) { cap *= 2; buf = (char *)realloc(buf, cap); if (!buf) exit(1); }
        size_t n = fread(buf + len, 1, 4096, stdin);
        len += n;
        if (n < 4096) break;
    }
    buf[len] = '\0';
    return buf;
}

static const char *skip_ws(const char *p) { while (*p && isspace((unsigned char)*p)) p++; return p; }
static const char *parse_str(const char *p, char *dst, size_t mx) {
    if (*p != '"') return p;
    p++;
    size_t i = 0;
    while (*p && *p != '"') { if (*p == '\\' && p[1]) p++; if (i + 1 < mx) dst[i++] = *p; p++; }
    dst[i] = '\0';
    if (*p == '"') p++;
    return p;
}

int main(void) {
    char *buf = read_all();
    const char *p = strstr(buf, "\"rows\"");
    long long count = 0, total_bytes = 0;
    uint32_t fnv = 2166136261u;
    char sample[2][256];
    int sc = 0;
    if (p && (p = strchr(p, '[')) != NULL) {
        p++;
        for (;;) {
            p = skip_ws(p);
            if (!*p || *p == ']') break;
            if (*p == ',') { p++; continue; }
            if (*p != '{') { p++; continue; }
            p++;
            char svc[64] = "", host[64] = "", region[64] = "";
            long long port = 0;
            for (;;) {
                p = skip_ws(p);
                if (!*p || *p == '}') { if (*p == '}') p++; break; }
                if (*p == ',') { p++; continue; }
                char key[32] = "";
                p = parse_str(p, key, sizeof(key));
                p = skip_ws(p);
                if (*p == ':') p++;
                p = skip_ws(p);
                if (strcmp(key, "svc") == 0) p = parse_str(p, svc, sizeof(svc));
                else if (strcmp(key, "host") == 0) p = parse_str(p, host, sizeof(host));
                else if (strcmp(key, "region") == 0) p = parse_str(p, region, sizeof(region));
                else if (strcmp(key, "port") == 0) port = strtoll(p, (char **)&p, 10);
                else { while (*p && *p != ',' && *p != '}') p++; }
            }
            char line[256];
            int n = snprintf(line, sizeof(line), "svc=%s host=%s port=%lld region=%s", svc, host, port, region);
            total_bytes += n;
            for (int j = 0; j < n; j++) {
                fnv ^= (unsigned char)line[j];
                fnv *= 16777619u;
            }
            if (sc < 2) { strcpy(sample[sc++], line); }
            count++;
        }
    }
    printf("{\"count\":%lld,\"total_bytes\":%lld,\"fnv32\":%u,\"sample\":[", count, total_bytes, fnv);
    for (int i = 0; i < sc; i++) {
        if (i) putchar(',');
        printf("\"%s\"", sample[i]);
    }
    printf("]}\n");
    free(buf);
    return 0;
}
"""
    ref = {
        "read_paths": ["static_spec.json", "run_interp.mjs", "templite.mjs"],
        "edits": [("main.c", good_c)],
        "edit_thinking": "Compile the templite format string into direct snprintf formatting and FNV-1a accumulation in dst://main.c.",
        "submit_text": "Submit the native C specialized templite renderer.",
        "mechanistic_trace": "Partially evaluated templite.mjs placeholder regex against static template into direct C snprintf emission.",
    }
    neg = {
        "edits": [("main.c", good_c.replace("region=%s", "reg=%s"))],
        "submit_text": "Submit C renderer with corrupted static literal.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# A6 (Train): pyeve/cerberus (ISC) — Python schema validator -> Native Go
# ---------------------------------------------------------------------------
def _task_a6_cerberus_py_to_go() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("nicolaiarocci-cerberus", "https://github.com/pyeve/cerberus.git")
    ws = _copy_repo_files(repo_dir, [
        "cerberus/__init__.py", "cerberus/errors.py", "cerberus/platform.py",
        "cerberus/schema.py", "cerberus/utils.py", "cerberus/validator.py",
    ])
    static_spec = {
        "schema": {
            "username": {"type": "string", "minlength": 3, "maxlength": 16, "required": True},
            "age": {"type": "integer", "min": 18, "max": 120, "required": True},
            "role": {"type": "string", "allowed": ["admin", "editor", "viewer"], "required": True},
            "quota": {"type": "integer", "min": 0, "required": False},
        }
    }
    ws["static_spec.json"] = json.dumps(static_spec, indent=2) + "\n"
    ws["run_interp.py"] = (
        "import json, os, sys\n"
        "HERE = os.path.dirname(os.path.abspath(__file__))\n"
        "sys.path.insert(0, HERE)\n"
        "from cerberus import Validator\n"
        "schema = json.loads(open(os.path.join(HERE, 'static_spec.json'), encoding='utf-8').read())['schema']\n"
        "v = Validator(schema, allow_unknown=False)\n"
        "docs = json.loads(sys.stdin.read())['docs']\n"
        "valid = 0\n"
        "invalid_ids = []\n"
        "for idx, d in enumerate(docs):\n"
        "    if v.validate(d):\n"
        "        valid += 1\n"
        "    elif len(invalid_ids) < 12:\n"
        "        invalid_ids.append(idx)\n"
        "sys.stdout.write(json.dumps({'valid': valid, 'invalid': len(docs) - valid, 'first_invalid': invalid_ids}) + '\\n')\n"
    )

    def make_batch(n: int, seed: int) -> dict[str, Any]:
        roles = ("admin", "editor", "viewer", "guest")
        docs = []
        v = seed
        for i in range(n):
            v = (v * 1103515245 + 12345) & 0x7FFFFFFF
            d: dict[str, Any] = {
                "username": "ab" if (i % 19 == 0) else f"user{i % 97}",
                "age": 15 + (v % 112),
                "role": roles[v % 4],
            }
            if v % 3 == 0:
                d["quota"] = -1 if (i % 23 == 0) else (v % 100)
            if i % 41 == 0:
                d["extra"] = 1
            docs.append(d)
        return {"docs": docs}

    pub_raw = [
        {"stdin": b64_text(json.dumps(make_batch(1000, 11)) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps(make_batch(120, 41)) + "\n"), "stdout_codec": "json"},
    ]
    priv_raw = [
        {"stdin": b64_text(json.dumps(make_batch(1100, 67)) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps({"docs": [
            {"username": "ada", "age": 18, "role": "admin"},
            {"username": "ada", "age": True, "role": "admin"},  # bool is NOT valid integer in Cerberus (isinstance bool check)!
            {"username": "ada", "age": 120, "role": "viewer", "quota": 0},
            {"username": "too_long_username_17", "age": 30, "role": "editor"},
        ]}) + "\n"), "stdout_codec": "json"},
    ]
    row = _build_track_a_row(
        task_id="fs1-a6-cerberus-py-to-go",
        split="train",
        engine_family="compositional-cerberus-py-to-go",
        source_language="python",
        target_contract=_go_contract(),
        source_cmd=_py_source_cmd(),
        prov=prov,
        workspace_files=ws,
        pub_raw=pub_raw,
        priv_raw=priv_raw,
        perf_seed=106,
        min_speedup=2.5,
        optimality={
            "required_patterns": [r"\"admin\"", r"120"],
            "forbidden_patterns": [r"cerberus", r"static_spec\.json"],
            "max_target_bytes": 16000,
        },
        prompt=(
            "Compositional Futamura Specialization + Native Lowering: specialize the real-OSS Python Cerberus "
            "schema validator in src://cerberus/ against the fixed schema in src://static_spec.json and "
            "src://run_interp.py (with allow_unknown=False), and compile directly to a standalone Go binary at dst://main.go. "
            "Inline every required-field, type (rejecting booleans/floats for integer fields), bounds, allowed-value, "
            "and unknown-field check directly in Go, matching {valid, invalid, first_invalid} while beating Python in "
            "Bubblewrap wall-clock time. Preserve src://LICENSE at dst://LICENSE."
        ),
    )

    good_go = r"""package main

import (
	"encoding/json"
	"math"
	"os"
)

type Req struct {
	Docs []map[string]any `json:"docs"`
}

func isInt(v any) (int64, bool) {
	f, ok := v.(float64)
	if !ok || math.Trunc(f) != f {
		return 0, false
	}
	return int64(f), true
}

func validate(d map[string]any) bool {
	if d == nil {
		return false
	}
	for k := range d {
		if k != "username" && k != "age" && k != "role" && k != "quota" {
			return false
		}
	}
	uv, ok := d["username"]
	if !ok {
		return false
	}
	u, ok := uv.(string)
	if !ok || len([]rune(u)) < 3 || len([]rune(u)) > 16 {
		return false
	}
	av, ok := d["age"]
	if !ok {
		return false
	}
	age, ok := isInt(av)
	if !ok || age < 18 || age > 120 {
		return false
	}
	rv, ok := d["role"]
	if !ok {
		return false
	}
	role, ok := rv.(string)
	if !ok || (role != "admin" && role != "editor" && role != "viewer") {
		return false
	}
	if qv, exists := d["quota"]; exists {
		q, ok := isInt(qv)
		if !ok || q < 0 {
			return false
		}
	}
	return true
}

func main() {
	var req Req
	if err := json.NewDecoder(os.Stdin).Decode(&req); err != nil {
		os.Exit(1)
	}
	valid := 0
	firstInvalid := make([]int, 0, 12)
	for i, d := range req.Docs {
		if validate(d) {
			valid++
		} else if len(firstInvalid) < 12 {
			firstInvalid = append(firstInvalid, i)
		}
	}
	out := struct {
		Valid        int   `json:"valid"`
		Invalid      int   `json:"invalid"`
		FirstInvalid []int `json:"first_invalid"`
	}{
		Valid:        valid,
		Invalid:      len(req.Docs) - valid,
		FirstInvalid: firstInvalid,
	}
	_ = json.NewEncoder(os.Stdout).Encode(out)
}
"""
    ref = {
        "read_paths": ["static_spec.json", "run_interp.py", "cerberus/validator.py"],
        "edits": [("main.go", good_go)],
        "edit_thinking": "Specialize the Cerberus schema rules directly into native Go validation code in dst://main.go.",
        "submit_text": "Submit the native Go specialized Cerberus validator.",
        "mechanistic_trace": "Partially evaluated cerberus Validator schema into direct Go structless field/type/range checks.",
    }
    neg = {
        "edits": [("main.go", good_go.replace("age > 120", "age >= 120"))],
        "submit_text": "Submit Go validator with upper-bound bug.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# A7 (Train): jakesgordon/javascript-state-machine (MIT) — JS FSM -> Native C
# ---------------------------------------------------------------------------
def _task_a7_statemachine_js_to_c() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("js-state-machine", "https://github.com/jakesgordon/javascript-state-machine.git")
    ws = _copy_repo_files(repo_dir, ["dist/state-machine.js"])
    static_spec = {
        "init": "draft",
        "transitions": [
            {"name": "submit", "from": "draft", "to": "pending"},
            {"name": "approve", "from": "pending", "to": "approved"},
            {"name": "reject", "from": "pending", "to": "rejected"},
            {"name": "revise", "from": "rejected", "to": "draft"},
            {"name": "ship", "from": "approved", "to": "shipped"},
            {"name": "cancel", "from": ["draft", "pending", "approved"], "to": "cancelled"},
        ],
    }
    ws["static_spec.json"] = json.dumps(static_spec, indent=2) + "\n"
    ws["run_interp.js"] = (
        "const fs = require('fs');\n"
        "const path = require('path');\n"
        "const StateMachine = require('./dist/state-machine.js');\n"
        "const spec = JSON.parse(fs.readFileSync(path.join(__dirname, 'static_spec.json'), 'utf8'));\n"
        "const traces = JSON.parse(fs.readFileSync(0, 'utf8')).traces;\n"
        "const finals = {};\n"
        "let okSteps = 0, rejectedSteps = 0;\n"
        "for (const evs of traces) {\n"
        "  const fsm = new StateMachine({init: spec.init, transitions: spec.transitions});\n"
        "  for (const e of evs) {\n"
        "    if (fsm.can(e)) { fsm[e](); okSteps++; } else { rejectedSteps++; }\n"
        "  }\n"
        "  finals[fsm.state] = (finals[fsm.state] || 0) + 1;\n"
        "}\n"
        "process.stdout.write(JSON.stringify({ok_steps: okSteps, rejected_steps: rejectedSteps, finals}) + '\\n');\n"
    )

    def make_batch(n: int, seed: int) -> dict[str, Any]:
        evs = ("submit", "approve", "reject", "revise", "ship", "cancel")
        traces = []
        v = seed
        for _ in range(n):
            v = (v * 1103515245 + 12345) & 0x7FFFFFFF
            k = 3 + (v % 6)
            tr = []
            for _ in range(k):
                v = (v * 1103515245 + 12345) & 0x7FFFFFFF
                tr.append(evs[(v >> 4) % len(evs)])
            traces.append(tr)
        return {"traces": traces}

    pub_raw = [
        {"stdin": b64_text(json.dumps(make_batch(1200, 19)) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps(make_batch(200, 37)) + "\n"), "stdout_codec": "json"},
    ]
    priv_raw = [
        {"stdin": b64_text(json.dumps(make_batch(1400, 61)) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps({"traces": [
            ["submit", "reject", "revise", "submit", "approve", "ship", "cancel"],
            ["ship", "submit", "cancel", "submit"],
        ]}) + "\n"), "stdout_codec": "json"},
    ]
    row = _build_track_a_row(
        task_id="fs1-a7-statemachine-js-to-c",
        split="train",
        engine_family="compositional-fsm-js-to-c",
        source_language="javascript",
        target_contract=_c_contract(),
        source_cmd=_js_source_cmd(),
        prov=prov,
        workspace_files=ws,
        pub_raw=pub_raw,
        priv_raw=priv_raw,
        perf_seed=107,
        min_speedup=2.5,
        optimality={
            "required_patterns": [r"ST_DRAFT|DRAFT", r"ST_SHIPPED|SHIPPED"],
            "forbidden_patterns": [r"StateMachine", r"static_spec\.json"],
            "max_target_bytes": 16000,
        },
        prompt=(
            "Compositional Futamura Specialization + Native Lowering: specialize the real-OSS JS finite state "
            "machine runtime in src://dist/state-machine.js against the fixed transition table in "
            "src://static_spec.json and src://run_interp.js, and compile directly to a standalone static C "
            "executable at dst://main.c. Eliminate all dynamic JS FSM object construction and lower the "
            "transition table into a direct C enum/switch table matching {ok_steps, rejected_steps, finals} while "
            "substantially beating Node wall-clock time. Preserve src://LICENSE at dst://LICENSE."
        ),
    )

    good_c = r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

enum { ST_DRAFT = 0, ST_PENDING, ST_APPROVED, ST_REJECTED, ST_SHIPPED, ST_CANCELLED, ST_COUNT };
static const char *ST_NAMES[ST_COUNT] = {"draft", "pending", "approved", "rejected", "shipped", "cancelled"};

static char *read_all(void) {
    size_t cap = 65536, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) exit(1);
    for (;;) {
        if (len + 4096 >= cap) { cap *= 2; buf = (char *)realloc(buf, cap); if (!buf) exit(1); }
        size_t n = fread(buf + len, 1, 4096, stdin);
        len += n;
        if (n < 4096) break;
    }
    buf[len] = '\0';
    return buf;
}

static const char *skip_ws(const char *p) { while (*p && isspace((unsigned char)*p)) p++; return p; }
static const char *parse_str(const char *p, char *dst, size_t mx) {
    if (*p != '"') return p;
    p++;
    size_t i = 0;
    while (*p && *p != '"') { if (*p == '\\' && p[1]) p++; if (i + 1 < mx) dst[i++] = *p; p++; }
    dst[i] = '\0';
    if (*p == '"') p++;
    return p;
}

int main(void) {
    char *buf = read_all();
    const char *p = strstr(buf, "\"traces\"");
    long long ok_steps = 0, rejected_steps = 0;
    long long finals[ST_COUNT] = {0};
    if (p && (p = strchr(p, '[')) != NULL) {
        p++;
        for (;;) {
            p = skip_ws(p);
            if (!*p || *p == ']') break;
            if (*p == ',') { p++; continue; }
            if (*p != '[') { p++; continue; }
            p++;
            int st = ST_DRAFT;
            for (;;) {
                p = skip_ws(p);
                if (!*p || *p == ']') { if (*p == ']') p++; break; }
                if (*p == ',') { p++; continue; }
                char ev[32] = "";
                p = parse_str(p, ev, sizeof(ev));
                int next = -1;
                if (strcmp(ev, "submit") == 0 && st == ST_DRAFT) next = ST_PENDING;
                else if (strcmp(ev, "approve") == 0 && st == ST_PENDING) next = ST_APPROVED;
                else if (strcmp(ev, "reject") == 0 && st == ST_PENDING) next = ST_REJECTED;
                else if (strcmp(ev, "revise") == 0 && st == ST_REJECTED) next = ST_DRAFT;
                else if (strcmp(ev, "ship") == 0 && st == ST_APPROVED) next = ST_SHIPPED;
                else if (strcmp(ev, "cancel") == 0 && (st == ST_DRAFT || st == ST_PENDING || st == ST_APPROVED)) next = ST_CANCELLED;
                if (next >= 0) { st = next; ok_steps++; }
                else rejected_steps++;
            }
            finals[st]++;
        }
    }
    printf("{\"ok_steps\":%lld,\"rejected_steps\":%lld,\"finals\":{", ok_steps, rejected_steps);
    int first = 1;
    for (int i = 0; i < ST_COUNT; i++) {
        if (finals[i] > 0) {
            if (!first) putchar(',');
            first = 0;
            printf("\"%s\":%lld", ST_NAMES[i], finals[i]);
        }
    }
    printf("}}\n");
    free(buf);
    return 0;
}
"""
    ref = {
        "read_paths": ["static_spec.json", "run_interp.js", "dist/state-machine.js"],
        "edits": [("main.c", good_c)],
        "edit_thinking": "Lower the javascript-state-machine transition table directly to an enum-driven C dispatcher in dst://main.c.",
        "submit_text": "Submit the native C specialized FSM binary.",
        "mechanistic_trace": "Specialized javascript-state-machine transition graph into a flat C enum switch with zero runtime allocation.",
    }
    neg = {
        "edits": [("main.c", good_c.replace("|| st == ST_APPROVED", ""))],
        "submit_text": "Submit C FSM missing approved->cancelled transition.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# A8 (Dev): janl/mustache.js (MIT) — JS Mustache -> Native Go
# ---------------------------------------------------------------------------
def _task_a8_mustache_js_to_go() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("mustache-js", "https://github.com/janl/mustache.js.git")
    _, lic = find_license_file(repo_dir)
    ws = {
        "mustache.mjs": (repo_dir / "mustache.js").read_text(encoding="utf-8"),
        "LICENSE": lic,
    }
    static_spec = {
        "template": "<h1>{{title}}</h1>{{#featured}}[F]{{/featured}}{{^featured}}[N]{{/featured}}({{#tags}}{{name}},{{/tags}})"
    }
    ws["static_spec.json"] = json.dumps(static_spec, indent=2) + "\n"
    ws["run_interp.mjs"] = (
        "import crypto from 'node:crypto';\n"
        "import fs from 'node:fs';\n"
        "import path from 'node:path';\n"
        "import { fileURLToPath } from 'node:url';\n"
        "import Mustache from './mustache.mjs';\n"
        "const here = path.dirname(fileURLToPath(import.meta.url));\n"
        "const tpl = JSON.parse(fs.readFileSync(path.join(here, 'static_spec.json'), 'utf8')).template;\n"
        "const cards = JSON.parse(fs.readFileSync(0, 'utf8')).cards;\n"
        "const out = cards.map(c => Mustache.render(tpl, c));\n"
        "const sha = crypto.createHash('sha256').update(out.join('\\n')).digest('hex');\n"
        "process.stdout.write(JSON.stringify({count: out.length, sha256: sha, sample: out.slice(0, 2)}) + '\\n');\n"
    )

    def make_batch(n: int, seed: int) -> dict[str, Any]:
        titles = ("A/B Test", "C++ <20>", "Q&A `live`", "Item '1' \"pro\"")
        cards = []
        v = seed
        for i in range(n):
            v = (v * 1103515245 + 12345) & 0x7FFFFFFF
            tags = [{"name": f"t{(v + k) % 7}"} for k in range(v % 4)]
            cards.append({"title": titles[v % len(titles)], "featured": bool((v >> 3) & 1), "tags": tags})
        return {"cards": cards}

    pub_raw = [
        {"stdin": b64_text(json.dumps(make_batch(2500, 3)) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps(make_batch(300, 15)) + "\n"), "stdout_codec": "json"},
    ]
    priv_raw = [
        {"stdin": b64_text(json.dumps(make_batch(2800, 47)) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps({"cards": [{"title": "a=b/c`d", "featured": False, "tags": []}]}) + "\n"), "stdout_codec": "json"},
    ]
    row = _build_track_a_row(
        task_id="fs1-a8-mustache-js-to-go",
        split="dev",
        engine_family="compositional-mustache-js-to-go",
        source_language="javascript",
        target_contract=_go_contract(),
        source_cmd=_js_source_cmd("run_interp.mjs"),
        prov=prov,
        workspace_files=ws,
        pub_raw=pub_raw,
        priv_raw=priv_raw,
        perf_seed=108,
        min_speedup=2.0,
        optimality={
            "required_patterns": [r"<h1>", r"&#x2F;"],
            "forbidden_patterns": [r"Mustache\.render", r"static_spec\.json"],
            "max_target_bytes": 16000,
        },
        prompt=(
            "Compositional Futamura Specialization + Native Lowering: specialize the real-OSS mustache.js "
            "template interpreter in src://mustache.mjs against src://static_spec.json and src://run_interp.mjs, "
            "and lower directly to a standalone Go binary at dst://main.go. "
            "Preserve mustache.js's exact entityMap HTML escaping (&, <, >, \", ', /, `, =) and section rendering "
            "with zero runtime template parsing, matching {count, sha256, sample} while beating Node wall-clock time. "
            "Preserve src://LICENSE at dst://LICENSE."
        ),
    )

    good_go = r"""package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"strings"
)

type Tag struct {
	Name string `json:"name"`
}

type Card struct {
	Title    string `json:"title"`
	Featured bool   `json:"featured"`
	Tags     []Tag  `json:"tags"`
}

type Req struct {
	Cards []Card `json:"cards"`
}

func escapeMustache(s string) string {
	var b strings.Builder
	b.Grow(len(s) + 8)
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '&':
			b.WriteString("&amp;")
		case '<':
			b.WriteString("&lt;")
		case '>':
			b.WriteString("&gt;")
		case '"':
			b.WriteString("&quot;")
		case '\'':
			b.WriteString("&#39;")
		case '/':
			b.WriteString("&#x2F;")
		case '`':
			b.WriteString("&#x60;")
		case '=':
			b.WriteString("&#x3D;")
		default:
			b.WriteByte(s[i])
		}
	}
	return b.String()
}

func main() {
	var req Req
	if err := json.NewDecoder(os.Stdin).Decode(&req); err != nil {
		os.Exit(1)
	}
	var all strings.Builder
	sample := make([]string, 0, 2)
	for i, c := range req.Cards {
		var line strings.Builder
		line.WriteString("<h1>")
		line.WriteString(escapeMustache(c.Title))
		line.WriteString("</h1>")
		if c.Featured {
			line.WriteString("[F]")
		} else {
			line.WriteString("[N]")
		}
		line.WriteByte('(')
		for _, t := range c.Tags {
			line.WriteString(escapeMustache(t.Name))
			line.WriteByte(',')
		}
		line.WriteByte(')')
		s := line.String()
		if i > 0 {
			all.WriteByte('\n')
		}
		all.WriteString(s)
		if len(sample) < 2 {
			sample = append(sample, s)
		}
	}
	sum := sha256.Sum256([]byte(all.String()))
	out := struct {
		Count  int      `json:"count"`
		SHA256 string   `json:"sha256"`
		Sample []string `json:"sample"`
	}{
		Count:  len(req.Cards),
		SHA256: hex.EncodeToString(sum[:]),
		Sample: sample,
	}
	_ = json.NewEncoder(os.Stdout).Encode(out)
}
"""
    ref = {
        "read_paths": ["static_spec.json", "run_interp.mjs", "mustache.mjs"],
        "edits": [("main.go", good_go)],
        "edit_thinking": "Specialize mustache.js template and exact entityMap escaping into standalone Go at dst://main.go.",
        "submit_text": "Submit the native Go specialized mustache.js renderer.",
        "mechanistic_trace": "Partially evaluated mustache.js template tokens and 8-character entityMap into direct Go emission.",
    }
    neg = {
        "edits": [("main.go", good_go.replace("&#x2F;", "/"))],
        "submit_text": "Submit Go renderer missing slash escape.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# A9 (Dev): jmespath/jmespath.js (Apache-2.0) — JS JMESPath -> Native C
# ---------------------------------------------------------------------------
def _task_a9_jmespath_js_to_c() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("jmespath-js", "https://github.com/jmespath/jmespath.js.git")
    ws = _copy_repo_files(repo_dir, ["jmespath.js"])
    static_spec = {
        "query": "events[?status == `200` && latency_ms <= `120` && region == 'eu'].latency_ms"
    }
    ws["static_spec.json"] = json.dumps(static_spec, indent=2) + "\n"
    ws["run_interp.js"] = (
        "const fs = require('fs');\n"
        "const path = require('path');\n"
        "const jmespath = require('./jmespath.js');\n"
        "const spec = JSON.parse(fs.readFileSync(path.join(__dirname, 'static_spec.json'), 'utf8'));\n"
        "const data = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "const vals = jmespath.search(data, spec.query) || [];\n"
        "let sum = 0, mx = 0;\n"
        "for (const x of vals) { sum += x; if (x > mx) mx = x; }\n"
        "process.stdout.write(JSON.stringify({matched: vals.length, sum_ms: sum, max_ms: mx}) + '\\n');\n"
    )

    def make_batch(n: int, seed: int) -> dict[str, Any]:
        regs = ("us", "eu", "ap")
        codes = (200, 200, 404, 500)
        events = []
        v = seed
        for _ in range(n):
            v = (v * 1103515245 + 12345) & 0x7FFFFFFF
            events.append({
                "status": codes[(v >> 2) & 3],
                "latency_ms": 10 + (v % 220),
                "region": regs[(v >> 6) % 3],
            })
        return {"events": events}

    pub_raw = [
        {"stdin": b64_text(json.dumps(make_batch(5000, 7)) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps(make_batch(600, 21)) + "\n"), "stdout_codec": "json"},
    ]
    priv_raw = [
        {"stdin": b64_text(json.dumps(make_batch(5500, 91)) + "\n"), "stdout_codec": "json"},
        {"stdin": b64_text(json.dumps({"events": [
            {"status": 200, "latency_ms": 120, "region": "eu"},
            {"status": 200, "latency_ms": 121, "region": "eu"},
            {"status": 200, "latency_ms": 50, "region": "us"},
        ]}) + "\n"), "stdout_codec": "json"},
    ]
    row = _build_track_a_row(
        task_id="fs1-a9-jmespath-js-to-c",
        split="dev",
        engine_family="compositional-jmespath-js-to-c",
        source_language="javascript",
        target_contract=_c_contract(),
        source_cmd=_js_source_cmd(),
        prov=prov,
        workspace_files=ws,
        pub_raw=pub_raw,
        priv_raw=priv_raw,
        perf_seed=109,
        min_speedup=2.5,
        optimality={
            "required_patterns": [r"200", r"120", r"\"eu\""],
            "forbidden_patterns": [r"jmespath", r"static_spec\.json"],
            "max_target_bytes": 16000,
        },
        prompt=(
            "Compositional Futamura Specialization + Native Lowering: specialize the real-OSS jmespath.js "
            "query interpreter in src://jmespath.js against src://static_spec.json and src://run_interp.js, and "
            "compile directly to a standalone static C executable at dst://main.c. "
            "Inline the filter predicate (status == 200 && latency_ms <= 120 && region == \"eu\") directly in C "
            "with zero JMESPath parsing overhead, matching {matched, sum_ms, max_ms} while beating Node wall-clock time. "
            "Preserve src://LICENSE at dst://LICENSE."
        ),
    )

    good_c = r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

static char *read_all(void) {
    size_t cap = 65536, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) exit(1);
    for (;;) {
        if (len + 4096 >= cap) { cap *= 2; buf = (char *)realloc(buf, cap); if (!buf) exit(1); }
        size_t n = fread(buf + len, 1, 4096, stdin);
        len += n;
        if (n < 4096) break;
    }
    buf[len] = '\0';
    return buf;
}

static const char *skip_ws(const char *p) { while (*p && isspace((unsigned char)*p)) p++; return p; }
static const char *parse_str(const char *p, char *dst, size_t mx) {
    if (*p != '"') return p;
    p++;
    size_t i = 0;
    while (*p && *p != '"') { if (*p == '\\' && p[1]) p++; if (i + 1 < mx) dst[i++] = *p; p++; }
    dst[i] = '\0';
    if (*p == '"') p++;
    return p;
}

int main(void) {
    char *buf = read_all();
    const char *p = strstr(buf, "\"events\"");
    long long matched = 0, sum_ms = 0, max_ms = 0;
    if (p && (p = strchr(p, '[')) != NULL) {
        p++;
        for (;;) {
            p = skip_ws(p);
            if (!*p || *p == ']') break;
            if (*p == ',') { p++; continue; }
            if (*p != '{') { p++; continue; }
            p++;
            long long status = 0, lat = 0;
            char region[32] = "";
            for (;;) {
                p = skip_ws(p);
                if (!*p || *p == '}') { if (*p == '}') p++; break; }
                if (*p == ',') { p++; continue; }
                char key[32] = "";
                p = parse_str(p, key, sizeof(key));
                p = skip_ws(p);
                if (*p == ':') p++;
                p = skip_ws(p);
                if (strcmp(key, "status") == 0) status = strtoll(p, (char **)&p, 10);
                else if (strcmp(key, "latency_ms") == 0) lat = strtoll(p, (char **)&p, 10);
                else if (strcmp(key, "region") == 0) p = parse_str(p, region, sizeof(region));
                else { while (*p && *p != ',' && *p != '}') p++; }
            }
            if (status == 200 && lat <= 120 && strcmp(region, "eu") == 0) {
                matched++;
                sum_ms += lat;
                if (lat > max_ms) max_ms = lat;
            }
        }
    }
    printf("{\"matched\":%lld,\"sum_ms\":%lld,\"max_ms\":%lld}\n", matched, sum_ms, max_ms);
    free(buf);
    return 0;
}
"""
    ref = {
        "read_paths": ["static_spec.json", "run_interp.js", "jmespath.js"],
        "edits": [("main.c", good_c)],
        "edit_thinking": "Specialize the jmespath.js filter query directly into native C at dst://main.c.",
        "submit_text": "Submit the native C specialized jmespath.js residual.",
        "mechanistic_trace": "Partially evaluated jmespath.js event filter query into a zero-allocation C scanner.",
    }
    neg = {
        "edits": [("main.c", good_c.replace("lat <= 120", "lat < 120"))],
        "submit_text": "Submit C filter with off-by-one latency threshold.",
    }
    return row, ref, neg


def build_track_a_tasks() -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    train = [
        _task_a1_jmespath_py_to_c(),
        _task_a2_simpleeval_py_to_c(),
        _task_a3_chevron_py_to_go(),
        _task_a4_jsonlogic_js_to_c(),
        _task_a5_templite_js_to_c(),
        _task_a6_cerberus_py_to_go(),
        _task_a7_statemachine_js_to_c(),
    ]
    dev = [
        _task_a8_mustache_js_to_go(),
        _task_a9_jmespath_js_to_c(),
    ]
    return train, dev
