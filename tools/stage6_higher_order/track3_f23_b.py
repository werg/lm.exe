"""Track 3 (Part B): frontier_f23_dsl_compilers — Train tasks 7–10 & Dev tasks 1–3.

Train:
  7. alexei/sprintf.js (JS -> Python F2 printf format-string compiler)
  8. mafintosh/is-my-json-valid (JS -> Python multi-file F2 JSON Schema validator compiler)
  9. lukeed/regexparam (JS -> Python F2 URL route DSL compiler)
 10. crcn/sift.js (TS/JS spec -> multi-file JS F2 MongoDB query predicate compiler)

Dev (wholly held-out real-OSS repositories!):
  1. qntm/greenery (Python -> statically compiled multi-file Go F2 Regex-to-DFA compiler)
  2. codemix/gitignore-parser + fitzgen/glob-to-regexp (JS -> Python multi-file F2 .gitignore compiler)
  3. mde/ejs (JS -> Python F2 EJS template compiler)
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .common import ensure_oss_repo, find_license_file, make_json_cli_case


# ---------------------------------------------------------------------------
# Train 7: alexei/sprintf.js (JS -> Python F2 printf format-string compiler)
# ---------------------------------------------------------------------------

def _task_sprintf_format_f2_compiler() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("sprintf-js", "https://github.com/alexei/sprintf.js.git")
    _, lic_text = find_license_file(repo_dir)
    workspace_files = {
        "src/sprintf.js": (repo_dir / "src/sprintf.js").read_text(encoding="utf-8"),
        "LICENSE": lic_text,
    }

    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        script = f"""
const fs = require('node:fs');
const {{ vsprintf }} = require({str(repo_dir / 'src/sprintf.js')!r});
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.compilations.map(c => c.arg_lists.map(args => vsprintf(c.format, args)));
process.stdout.write(JSON.stringify({{ results }}) + '\\n');
"""
        outs = []
        for p in payloads:
            r = subprocess.run(["node", "-e", script], input=json.dumps(p), text=True, capture_output=True, check=True)
            outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"compilations": [
            {"format": "%04d %-6s %.2f%%", "arg_lists": [[7, "ok", 3.14159], [12345, "hi", 99.5]]},
            {"format": "%(user)s: 0x%(code)04X (oct=%(code)o)", "arg_lists": [[{"user": "ada", "code": 255}], [{"user": "bob", "code": 16}]]},
        ]},
    ]
    priv_payloads = [
        {"compilations": [
            {"format": "[%8s|%-8s|%05d|%x]", "arg_lists": [["abc", "xyz", 42, 48879], ["", "longstring", -7, 0]]},
            {"format": "%(k)s=%(v).3f (%(n)d items)", "arg_lists": [[{"k": "rate", "v": 1.2, "n": 0}], [{"k": "temp", "v": -12.3456, "n": 19}]]},
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    driver_py = r'''import json, sys
from compiler import compile_sprintf

req = json.loads(sys.stdin.read())
results = []
for comp in req["compilations"]:
    src = compile_sprintf(comp["format"])
    if not isinstance(src, str) or "def fmt(" not in src or "compiler" in src or "re." in src:
        raise ValueError("Must emit standalone def fmt(args) Python source code without regex parsing at runtime")
    ns = {"__builtins__": {"str": str, "int": int, "float": float, "len": len, "abs": abs, "format": format}}
    exec(src, ns)
    fn = ns["fmt"]
    results.append([fn(args) for args in comp["arg_lists"]])
sys.stdout.write(json.dumps({"results": results}) + "\n")
'''
    compiler_py = r'''import re

SPEC_RE = re.compile(r"%(%|(?:\(([^)]+)\))?([-0]*)(\d*)(?:\.(\d+))?([sdfixXo]))")

def compile_sprintf(fmt_str):
    lines = [
        "def _pad(s, width, left, zero):",
        "    if not width or len(s) >= width: return s",
        "    pad = '0' if (zero and not left) else ' '",
        "    if pad == '0' and s.startswith('-'):",
        "        return '-' + ('0' * (width - len(s))) + s[1:]",
        "    return (s + pad * (width - len(s))) if left else (pad * (width - len(s)) + s)",
        "def fmt(args):",
        "    parts = []",
    ]
    pos = 0
    arg_idx = 0
    for m in SPEC_RE.finditer(fmt_str):
        lit = fmt_str[pos:m.start()]
        if lit:
            lines.append(f"    parts.append({lit!r})")
        if m.group(1) == "%":
            lines.append("    parts.append('%')")
        else:
            key = m.group(2)
            flags = m.group(3) or ""
            width = int(m.group(4)) if m.group(4) else 0
            prec = int(m.group(5)) if m.group(5) is not None else None
            conv = m.group(6)
            left = "-" in flags
            zero = "0" in flags
            if key is not None:
                val_expr = f"args[0][{key!r}]"
            else:
                val_expr = f"args[{arg_idx}]"
                arg_idx += 1
            if conv == "s":
                expr = f"str({val_expr})" if prec is None else f"str({val_expr})[:{prec}]"
            elif conv in ("d", "i"):
                expr = f"str(int({val_expr}))"
            elif conv == "x":
                expr = f"format(int({val_expr}), 'x')"
            elif conv == "X":
                expr = f"format(int({val_expr}), 'X')"
            elif conv == "o":
                expr = f"format(int({val_expr}), 'o')"
            elif conv == "f":
                p = 6 if prec is None else prec
                expr = f"format(float({val_expr}), '.{p}f')"
            else:
                raise ValueError(f"Unsupported conv {conv}")
            lines.append(f"    parts.append(_pad({expr}, {width}, {left!r}, {zero!r}))")
        pos = m.end()
    tail = fmt_str[pos:]
    if tail:
        lines.append(f"    parts.append({tail!r})")
    lines.append("    return ''.join(parts)")
    return "\n".join(lines) + "\n"
'''

    task_id = "stage6/f23-dsl/sprintf-format-f2-compiler"
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "frontier_f23_dsl_compilers",
        "operator": "specialize",
        "projection": "F2",
        "stage": "dsl_compiler_generation",
        "engine_family": "f2-format-compiler-py",
        "lineage": "alexei-sprintf",
        "source_language": "javascript",
        "language": "python",
        "source_entry": "src/sprintf.js",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Implement an F2 `sprintf` format-string compiler in `dst://compiler.py` modeled on "
            "`alexei/sprintf.js` (`src://src/sprintf.js`).\n"
            "`compile_sprintf(fmt_str)` must parse the static printf format string at compile time and "
            "emit standalone Python source code defining `def fmt(args):` (with ZERO runtime regex or "
            "format-string parsing!), supporting `%s`, `%d`/`%i`, `%f`, `%x`, `%X`, `%o`, `%%`, width, "
            "precision, `-` left-align, `0` zero-padding, and named `%(key)s` placeholders.\n"
            "The supplied `dst://driver.py` runs each emitted residual in an isolated namespace and verifies "
            "exact output against native `alexei/sprintf.js`. Copy `src://LICENSE` verbatim to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_starter_files": {"driver.py": driver_py},
            "target_edit_files": ["LICENSE", "compiler.py"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "python",
                "entry": "driver.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("compiler.py", compiler_py)],
        "edit_thinking": "Implement F2 sprintf format compiler specializing static printf strings into standalone Python def fmt(args) residuals without runtime format parsing, and copy src://LICENSE.",
        "submit_text": "Submit the verified Python F2 sprintf format-string compiler.",
        "mechanistic_trace": "Built F2 sprintf format compiler verified against native alexei/sprintf.js oracle.",
    }
    neg_spec = {
        "edits": [("compiler.py", "def compile_sprintf(f): return 'def fmt(args): return \"\"\\n'\n")],
        "submit_text": "Submit negative control (empty formatter residual).",
    }
    return row, ref_spec, neg_spec


# ---------------------------------------------------------------------------
# Train 8: mafintosh/is-my-json-valid (JS -> Python multi-file F2 JSON Schema Compiler)
# ---------------------------------------------------------------------------

def _task_json_schema_f2_compiler() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("is-my-json-valid", "https://github.com/mafintosh/is-my-json-valid.git")
    gf_dir, gf_prov = ensure_oss_repo("generate-function", "https://github.com/mafintosh/generate-function.git")
    gop_dir, gop_prov = ensure_oss_repo("generate-object-property", "https://github.com/mafintosh/generate-object-property.git")
    ipr_dir, ipr_prov = ensure_oss_repo("is-property", "https://github.com/mikolalysenko/is-property.git")
    jp_dir, jp_prov = ensure_oss_repo("jsonpointer-js", "https://github.com/janl/node-jsonpointer.git")
    xt_dir, xt_prov = ensure_oss_repo("xtend", "https://github.com/Raynos/xtend.git")
    _, lic_text = find_license_file(repo_dir)
    workspace_files = {
        "index.js": (repo_dir / "index.js").read_text(encoding="utf-8"),
        "formats.js": (repo_dir / "formats.js").read_text(encoding="utf-8"),
        "LICENSE": lic_text,
    }

    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        script = f"""
const fs = require('node:fs');
const Module = require('node:module');
const orig = Module._resolveFilename;
const map = {{
  'generate-function': {str(gf_dir / 'index.js')!r},
  'generate-object-property': {str(gop_dir / 'index.js')!r},
  'is-property': {str(ipr_dir / 'is-property.js')!r},
  'jsonpointer': {str(jp_dir / 'jsonpointer.js')!r},
  'xtend': {str(xt_dir / 'immutable.js')!r},
}};
Module._resolveFilename = function(req, parent, isMain, opts) {{
  if (req === 'is-my-ip-valid') return '__stub_ip__';
  if (Object.prototype.hasOwnProperty.call(map, req)) return map[req];
  return orig.call(this, req, parent, isMain, opts);
}};
require.cache['__stub_ip__'] = {{ id: '__stub_ip__', filename: '__stub_ip__', loaded: true, exports: () => () => true }};
const validator = require({str(repo_dir / 'index.js')!r});
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.compilations.map(c => {{
  const v = validator(c.schema);
  return c.inputs.map(inp => Boolean(v(inp)));
}});
process.stdout.write(JSON.stringify({{ results }}) + '\\n');
"""
        outs = []
        for p in payloads:
            r = subprocess.run(["node", "-e", script], input=json.dumps(p), text=True, capture_output=True, check=True)
            outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"compilations": [
            {
                "schema": {
                    "type": "object",
                    "required": ["id", "name"],
                    "additionalProperties": False,
                    "properties": {
                        "id": {"type": "integer", "minimum": 1, "maximum": 1000},
                        "name": {"type": "string", "minLength": 2, "maxLength": 20},
                        "role": {"enum": ["admin", "user", "guest"]},
                    },
                },
                "inputs": [
                    {"id": 42, "name": "Alice", "role": "admin"},
                    {"id": 0, "name": "Alice"},
                    {"id": 5, "name": "A"},
                    {"id": 5, "name": "Alice", "extra": True},
                    {"id": 5, "name": "Alice", "role": "root"},
                ],
            },
        ]},
    ]
    priv_payloads = [
        {"compilations": [
            {
                "schema": {
                    "type": "object",
                    "required": ["items"],
                    "properties": {
                        "items": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 3,
                            "items": {
                                "type": "object",
                                "required": ["sku", "qty"],
                                "properties": {
                                    "sku": {"type": "string", "minLength": 3},
                                    "qty": {"type": "integer", "minimum": 1},
                                },
                            },
                        },
                    },
                },
                "inputs": [
                    {"items": [{"sku": "ABC", "qty": 2}]},
                    {"items": []},
                    {"items": [{"sku": "AB", "qty": 2}]},
                    {"items": [{"sku": "ABC", "qty": 0}]},
                    {"items": [{"sku": "A11", "qty": 1}, {"sku": "B22", "qty": 2}, {"sku": "C33", "qty": 3}, {"sku": "D44", "qty": 4}]},
                ],
            },
            {
                "schema": {
                    "anyOf": [
                        {"type": "string", "minLength": 4},
                        {"type": "integer", "minimum": 10},
                    ],
                },
                "inputs": ["hello", "hi", 15, 3, True, None],
            },
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    driver_py = r'''import json, sys
from codegen import compile_schema

req = json.loads(sys.stdin.read())
results = []
for comp in req["compilations"]:
    src = compile_schema(comp["schema"])
    if not isinstance(src, str) or "def validate(" not in src or "codegen" in src or "schema_ir" in src:
        raise ValueError("Must emit standalone def validate(data) Python source code")
    ns = {"__builtins__": {"isinstance": isinstance, "dict": dict, "list": list, "str": str, "int": int, "float": float, "bool": bool, "len": len, "all": all, "any": any, "set": set, "type": type}}
    exec(src, ns)
    fn = ns["validate"]
    results.append([bool(fn(inp)) for inp in comp["inputs"]])
sys.stdout.write(json.dumps({"results": results}) + "\n")
'''
    schema_ir_py = r'''def normalize_schema(schema):
    """Extract normalized constraint dict from a JSON Schema node."""
    node = {}
    for k in ("type", "required", "properties", "additionalProperties", "items",
              "minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems",
              "enum", "allOf", "anyOf", "oneOf"):
        if k in schema:
            if k == "properties":
                node[k] = {pk: normalize_schema(pv) for pk, pv in schema[k].items()}
            elif k == "items" and isinstance(schema[k], dict):
                node[k] = normalize_schema(schema[k])
            elif k in ("allOf", "anyOf", "oneOf"):
                node[k] = [normalize_schema(sub) for sub in schema[k]]
            else:
                node[k] = schema[k]
    return node
'''
    codegen_py = r'''from schema_ir import normalize_schema

class CodeBuilder:
    def __init__(self):
        self.lines = []
        self.counter = 0

    def fresh(self, prefix="v"):
        self.counter += 1
        return f"_{prefix}{self.counter}"

    def emit_fn(self, schema, fn_name):
        body = []
        self._emit_checks(schema, "v", body, indent=1)
        body.append("    return True")
        self.lines.append(f"def {fn_name}(v):")
        self.lines.extend(body)

    def _emit_checks(self, s, var, out, indent):
        pad = "    " * indent
        t = s.get("type")
        if t == "object":
            out.append(f"{pad}if not isinstance({var}, dict): return False")
        elif t == "array":
            out.append(f"{pad}if not isinstance({var}, list): return False")
        elif t == "string":
            out.append(f"{pad}if not isinstance({var}, str): return False")
        elif t == "integer":
            out.append(f"{pad}if isinstance({var}, bool) or not (isinstance({var}, int) or (isinstance({var}, float) and {var}.is_integer())): return False")
        elif t == "number":
            out.append(f"{pad}if isinstance({var}, bool) or not isinstance({var}, (int, float)): return False")
        elif t == "boolean":
            out.append(f"{pad}if not isinstance({var}, bool): return False")
        elif t == "null":
            out.append(f"{pad}if {var} is not None: return False")

        if "enum" in s:
            out.append(f"{pad}if not any(type({var}) is type(_e) and {var} == _e for _e in {s['enum']!r}): return False")
        if "minimum" in s:
            out.append(f"{pad}if isinstance({var}, (int, float)) and not isinstance({var}, bool) and {var} < {s['minimum']!r}: return False")
        if "maximum" in s:
            out.append(f"{pad}if isinstance({var}, (int, float)) and not isinstance({var}, bool) and {var} > {s['maximum']!r}: return False")
        if "minLength" in s:
            out.append(f"{pad}if isinstance({var}, str) and len({var}) < {s['minLength']!r}: return False")
        if "maxLength" in s:
            out.append(f"{pad}if isinstance({var}, str) and len({var}) > {s['maxLength']!r}: return False")
        if "minItems" in s:
            out.append(f"{pad}if isinstance({var}, list) and len({var}) < {s['minItems']!r}: return False")
        if "maxItems" in s:
            out.append(f"{pad}if isinstance({var}, list) and len({var}) > {s['maxItems']!r}: return False")
        if "required" in s:
            out.append(f"{pad}if isinstance({var}, dict):")
            for req_k in s["required"]:
                out.append(f"{pad}    if {req_k!r} not in {var}: return False")
        if "properties" in s:
            allowed = set(s["properties"].keys())
            out.append(f"{pad}if isinstance({var}, dict):")
            if s.get("additionalProperties") is False:
                out.append(f"{pad}    for _k in {var}:")
                out.append(f"{pad}        if _k not in {sorted(allowed)!r}: return False")
            for pk, pschema in s["properties"].items():
                sub_fn = self.fresh("prop")
                self.emit_fn(pschema, sub_fn)
                out.append(f"{pad}    if {pk!r} in {var} and not {sub_fn}({var}[{pk!r}]): return False")
        if "items" in s and isinstance(s["items"], dict):
            item_fn = self.fresh("item")
            self.emit_fn(s["items"], item_fn)
            out.append(f"{pad}if isinstance({var}, list):")
            out.append(f"{pad}    for _it in {var}:")
            out.append(f"{pad}        if not {item_fn}(_it): return False")
        if "allOf" in s:
            for sub in s["allOf"]:
                sf = self.fresh("all")
                self.emit_fn(sub, sf)
                out.append(f"{pad}if not {sf}({var}): return False")
        if "anyOf" in s:
            sfs = []
            for sub in s["anyOf"]:
                sf = self.fresh("any")
                self.emit_fn(sub, sf)
                sfs.append(sf)
            cond = " or ".join(f"{sf}({var})" for sf in sfs)
            out.append(f"{pad}if not ({cond}): return False")
        if "oneOf" in s:
            sfs = []
            for sub in s["oneOf"]:
                sf = self.fresh("one")
                self.emit_fn(sub, sf)
                sfs.append(sf)
            cond = " + ".join(f"(1 if {sf}({var}) else 0)" for sf in sfs)
            out.append(f"{pad}if ({cond}) != 1: return False")

def compile_schema(schema):
    norm = normalize_schema(schema)
    cb = CodeBuilder()
    cb.emit_fn(norm, "validate")
    return "\n".join(cb.lines) + "\n"
'''

    task_id = "stage6/f23-dsl/json-schema-f2-compiler"
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "frontier_f23_dsl_compilers",
        "operator": "specialize",
        "projection": "F2",
        "stage": "dsl_compiler_generation",
        "engine_family": "f2-schema-compiler-py",
        "lineage": "is-my-json-valid",
        "source_language": "javascript",
        "language": "python",
        "source_entry": "index.js",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov, gf_prov, gop_prov, ipr_prov, jp_prov, xt_prov],
        "prompt": (
            "Implement a 2-file Python F2 JSON Schema validator compiler (`dst://schema_ir.py`, "
            "`dst://codegen.py`) modeled on `mafintosh/is-my-json-valid` (`src://index.js`, `src://formats.js`).\n"
            "`compile_schema(schema)` must compile a static JSON Schema (`type`, `required`, `properties`, "
            "`additionalProperties`, `items`, `minimum`/`maximum`, `minLength`/`maxLength`, `minItems`/`maxItems`, "
            "`enum`, `allOf`/`anyOf`/`oneOf`) into standalone Python source code defining `def validate(data):` "
            "(with zero runtime schema walker!). `dst://driver.py` runs each residual in an isolated namespace "
            "and verifies exact match against native `is-my-json-valid`. Copy `src://LICENSE` to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_starter_files": {"driver.py": driver_py},
            "target_edit_files": ["LICENSE", "codegen.py", "schema_ir.py"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "python",
                "entry": "driver.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("schema_ir.py", schema_ir_py), ("codegen.py", codegen_py)],
        "edit_thinking": "Implement 2-file Python F2 JSON Schema compiler (schema_ir.py, codegen.py) generating standalone def validate(data) residual code and copy src://LICENSE.",
        "submit_text": "Submit the verified 2-file Python F2 JSON Schema compiler.",
        "mechanistic_trace": "Built F2 JSON Schema compiler modeled on mafintosh/is-my-json-valid verified against native Node oracle.",
    }
    neg_spec = {
        "edits": [("schema_ir.py", schema_ir_py), ("codegen.py", "def compile_schema(s): return 'def validate(v): return True\\n'\n")],
        "submit_text": "Submit negative control (always-true validator).",
    }
    return row, ref_spec, neg_spec


# ---------------------------------------------------------------------------
# Train 9: lukeed/regexparam (JS -> Python F2 URL Route Compiler)
# ---------------------------------------------------------------------------

def _task_regexparam_route_f2_compiler() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("regexparam", "https://github.com/lukeed/regexparam.git")
    _, lic_text = find_license_file(repo_dir)
    workspace_files = {
        "src/index.js": (repo_dir / "src/index.js").read_text(encoding="utf-8"),
        "LICENSE": lic_text,
    }

    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        script = f"""
import fs from 'node:fs';
import {{ parse }} from {str(repo_dir / 'src/index.js')!r};
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.compilations.map(c => {{
  const {{ keys, pattern }} = parse(c.route, Boolean(c.loose));
  return c.paths.map(p => {{
    const m = pattern.exec(p);
    if (!m) return {{ matched: false, params: null }};
    const params = {{}};
    for (let i = 0; i < keys.length; i++) params[keys[i]] = m[i + 1] ?? null;
    return {{ matched: true, params }};
  }});
}});
process.stdout.write(JSON.stringify({{ results }}) + '\\n');
"""
        outs = []
        for p in payloads:
            r = subprocess.run(["node", "--input-type=module", "-e", script], input=json.dumps(p), text=True, capture_output=True, check=True)
            outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"compilations": [
            {"route": "/users/:id/posts/:slug?", "loose": False, "paths": [
                "/users/42/posts/hello-world",
                "/users/42/posts",
                "/users/42/comments",
            ]},
            {"route": "/files/*", "loose": False, "paths": [
                "/files/a/b/c.txt",
                "/files",
                "/other/a.txt",
            ]},
        ]},
    ]
    priv_payloads = [
        {"compilations": [
            {"route": "/api/:ver/items/:id.json", "loose": False, "paths": [
                "/api/v2/items/99.json",
                "/api/v2/items/99",
                "/api/v2/other/99.json",
            ]},
            {"route": "/docs/:section", "loose": True, "paths": [
                "/docs/intro",
                "/docs/intro/sub/page",
                "/blog/intro",
            ]},
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    driver_py = r'''import json, re, sys
from compiler import compile_route

req = json.loads(sys.stdin.read())
results = []
for comp in req["compilations"]:
    src = compile_route(comp["route"], bool(comp.get("loose", False)))
    if not isinstance(src, str) or "def match_route(" not in src or "compiler" in src:
        raise ValueError("Must emit standalone def match_route(path) Python source code")
    ns = {"__builtins__": {"dict": dict, "bool": bool, "None": None}, "re": re}
    exec(src, ns)
    fn = ns["match_route"]
    results.append([fn(p) for p in comp["paths"]])
sys.stdout.write(json.dumps({"results": results}) + "\n")
'''
    compiler_py = r'''import re

def compile_route(route, loose=False):
    arr = route.split("/")
    if arr and not arr[0]:
        arr.pop(0)
    keys = []
    pattern = ""
    for seg in arr:
        if not seg:
            continue
        c = seg[0]
        if c == "*":
            keys.append(c)
            pattern += "(?:/(.*))?" if (len(seg) > 1 and seg[1] == "?") else "/(.*)"
        elif c == ":":
            o = seg.find("?", 1)
            ext = seg.find(".", 1)
            end = o if o != -1 else (ext if ext != -1 else len(seg))
            keys.append(seg[1:end])
            pattern += "(?:/([^/]+?))?" if (o != -1 and ext == -1) else "/([^/]+?)"
            if ext != -1:
                pattern += ("?" if o != -1 else "") + "\\" + seg[ext:]
        else:
            pattern += "/" + seg
    full_re = "^" + pattern + ("(?=$|/)" if loose else "/?$")
    lines = [
        f"_PAT = re.compile({full_re!r}, re.IGNORECASE)",
        "def match_route(path):",
        "    m = _PAT.match(path)",
        "    if not m:",
        "        return {'matched': False, 'params': None}",
        "    params = {}",
    ]
    for idx, k in enumerate(keys, 1):
        lines.append(f"    params[{k!r}] = m.group({idx})")
    lines.append("    return {'matched': True, 'params': params}")
    return "\n".join(lines) + "\n"
'''

    task_id = "stage6/f23-dsl/regexparam-route-f2-compiler"
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "frontier_f23_dsl_compilers",
        "operator": "specialize",
        "projection": "F2",
        "stage": "dsl_compiler_generation",
        "engine_family": "f2-route-compiler-py",
        "lineage": "lukeed-regexparam",
        "source_language": "javascript",
        "language": "python",
        "source_entry": "src/index.js",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Implement an F2 URL route DSL compiler in `dst://compiler.py` modeled on `lukeed/regexparam` "
            "(`src://src/index.js`).\n"
            "`compile_route(route, loose=False)` must compile static route patterns (named params `:id`, "
            "optional params `:slug?`, extension params `:id.:fmt?`, wildcard `*`, loose prefix mode) "
            "into standalone Python source code defining `def match_route(path):` returning "
            "`{\"matched\": bool, \"params\": dict|None}` with zero route parsing at match time. "
            "Copy `src://LICENSE` verbatim to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_starter_files": {"driver.py": driver_py},
            "target_edit_files": ["LICENSE", "compiler.py"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "python",
                "entry": "driver.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("compiler.py", compiler_py)],
        "edit_thinking": "Implement F2 URL route DSL compiler emitting standalone def match_route(path) Python code and copy src://LICENSE.",
        "submit_text": "Submit the verified Python F2 regexparam route compiler.",
        "mechanistic_trace": "Built F2 route DSL compiler modeled on lukeed/regexparam verified against native Node oracle.",
    }
    neg_spec = {
        "edits": [("compiler.py", "def compile_route(r, loose=False): return \"def match_route(p): return {'matched': False, 'params': None}\\n\"\n")],
        "submit_text": "Submit negative control (always-false route matcher).",
    }
    return row, ref_spec, neg_spec


# ---------------------------------------------------------------------------
# Train 10: crcn/sift.js (TS/JS query interpreter spec -> multi-file JS F2 query compiler)
# ---------------------------------------------------------------------------

def _task_sift_query_f2_compiler() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("sift", "https://github.com/crcn/sift.js.git")
    _, lic_text = find_license_file(repo_dir)
    workspace_files = {
        "src/core.ts": (repo_dir / "src/core.ts").read_text(encoding="utf-8"),
        "src/operations.ts": (repo_dir / "src/operations.ts").read_text(encoding="utf-8"),
        "LICENSE": lic_text,
    }

    # Evaluate exact MongoDB/sift query semantics in Python as ground truth for public & private fixtures
    def eval_sift_ref(query: Any, doc: Any) -> bool:
        def get_path(obj: Any, dotted: str) -> tuple[bool, Any]:
            cur = obj
            for seg in dotted.split("."):
                if isinstance(cur, dict) and seg in cur:
                    cur = cur[seg]
                else:
                    return False, None
            return True, cur

        def check_val(exists: bool, val: Any, cond: Any) -> bool:
            if isinstance(cond, dict) and any(k.startswith("$") for k in cond):
                for op, arg in cond.items():
                    if op == "$eq":
                        if not (exists and val == arg and type(val) is type(arg)): return False
                    elif op == "$ne":
                        if exists and val == arg and type(val) is type(arg): return False
                    elif op == "$gt":
                        if not (exists and isinstance(val, (int, float)) and not isinstance(val, bool) and val > arg): return False
                    elif op == "$gte":
                        if not (exists and isinstance(val, (int, float)) and not isinstance(val, bool) and val >= arg): return False
                    elif op == "$lt":
                        if not (exists and isinstance(val, (int, float)) and not isinstance(val, bool) and val < arg): return False
                    elif op == "$lte":
                        if not (exists and isinstance(val, (int, float)) and not isinstance(val, bool) and val <= arg): return False
                    elif op == "$in":
                        if not exists: return False
                        if isinstance(val, list):
                            if not any(x in arg for x in val): return False
                        elif val not in arg:
                            return False
                    elif op == "$nin":
                        if exists:
                            if isinstance(val, list):
                                if any(x in arg for x in val): return False
                            elif val in arg:
                                return False
                    elif op == "$exists":
                        if exists != bool(arg): return False
                    elif op == "$not":
                        if check_val(exists, val, arg): return False
                return True
            if not exists:
                return False
            if isinstance(val, list) and not isinstance(cond, list):
                return cond in val
            return val == cond and type(val) is type(cond)

        for k, v in query.items():
            if k == "$and":
                if not all(eval_sift_ref(sub, doc) for sub in v): return False
            elif k == "$or":
                if not any(eval_sift_ref(sub, doc) for sub in v): return False
            elif k == "$nor":
                if any(eval_sift_ref(sub, doc) for sub in v): return False
            else:
                ex, fv = get_path(doc, k)
                if not check_val(ex, fv, v): return False
        return True

    pub_payloads = [
        {"compilations": [
            {
                "query": {"age": {"$gte": 18, "$lt": 65}, "role": {"$in": ["admin", "dev"]}},
                "docs": [
                    {"age": 25, "role": "dev"},
                    {"age": 16, "role": "dev"},
                    {"age": 30, "role": "guest"},
                    {"age": 65, "role": "admin"},
                ],
            },
            {
                "query": {"$or": [{"meta.active": True}, {"score": {"$gt": 90}}]},
                "docs": [
                    {"meta": {"active": True}, "score": 10},
                    {"meta": {"active": False}, "score": 95},
                    {"meta": {"active": False}, "score": 50},
                ],
            },
        ]},
    ]
    priv_payloads = [
        {"compilations": [
            {
                "query": {"$and": [{"tags": {"$in": ["ml", "ir"]}}, {"archived": {"$exists": False}}, {"priority": {"$not": {"$lt": 3}}}]},
                "docs": [
                    {"tags": ["ml", "ops"], "priority": 4},
                    {"tags": ["ml"], "archived": True, "priority": 5},
                    {"tags": ["web"], "priority": 5},
                    {"tags": ["ir"], "priority": 2},
                ],
            },
            {
                "query": {"user.tier": {"$nin": ["banned", "suspended"]}, "balance": {"$ne": 0}},
                "docs": [
                    {"user": {"tier": "pro"}, "balance": 100},
                    {"user": {"tier": "banned"}, "balance": 100},
                    {"user": {"tier": "pro"}, "balance": 0},
                    {"user": {"tier": "free"}, "balance": -5},
                ],
            },
        ]},
    ]
    pub_exp = [{"results": [[eval_sift_ref(c["query"], d) for d in c["docs"]] for c in p["compilations"]]} for p in pub_payloads]
    priv_exp = [{"results": [[eval_sift_ref(c["query"], d) for d in c["docs"]] for c in p["compilations"]]} for p in priv_payloads]

    driver_mjs = """import fs from 'node:fs';
import vm from 'node:vm';
import { compileQueryToJS } from './codegen.mjs';

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = [];
for (const comp of req.compilations) {
  const code = compileQueryToJS(comp.query);
  if (typeof code !== 'string' || code.includes('compileQuery') || code.includes('import ')) {
    throw new Error('Must emit standalone JS predicate body without runtime query interpreter');
  }
  const fn = vm.runInNewContext('(function(doc){' + code + '})', Object.create(null));
  results.push(comp.docs.map((d) => Boolean(fn(d))));
}
process.stdout.write(JSON.stringify({ results }) + '\\n');
"""
    ast_mjs = """export function normalizeQuery(query) {
  const clauses = [];
  for (const [k, v] of Object.entries(query)) {
    if (k === '$and' || k === '$or' || k === '$nor') {
      clauses.push({ kind: k, subs: v.map(normalizeQuery) });
    } else {
      clauses.push({ kind: 'field', path: k.split('.'), cond: v });
    }
  }
  return clauses;
}
"""
    codegen_mjs = """import { normalizeQuery } from './ast.mjs';

function emitPath(pathParts) {
  let expr = 'doc';
  const guards = [];
  for (let i = 0; i < pathParts.length; i++) {
    const key = JSON.stringify(pathParts[i]);
    guards.push(`(${expr} !== null && typeof ${expr} === 'object' && Object.prototype.hasOwnProperty.call(${expr}, ${key}))`);
    expr = `${expr}[${key}]`;
  }
  return { existsExpr: guards.join(' && '), valExpr: expr };
}

function emitCond(existsExpr, valExpr, cond) {
  if (cond !== null && typeof cond === 'object' && !Array.isArray(cond) && Object.keys(cond).some((k) => k.startsWith('$'))) {
    const parts = [];
    for (const [op, arg] of Object.entries(cond)) {
      if (op === '$eq') parts.push(`(${existsExpr} && ${valExpr} === ${JSON.stringify(arg)})`);
      else if (op === '$ne') parts.push(`(!(${existsExpr}) || ${valExpr} !== ${JSON.stringify(arg)})`);
      else if (op === '$gt') parts.push(`(${existsExpr} && typeof ${valExpr} === 'number' && ${valExpr} > ${JSON.stringify(arg)})`);
      else if (op === '$gte') parts.push(`(${existsExpr} && typeof ${valExpr} === 'number' && ${valExpr} >= ${JSON.stringify(arg)})`);
      else if (op === '$lt') parts.push(`(${existsExpr} && typeof ${valExpr} === 'number' && ${valExpr} < ${JSON.stringify(arg)})`);
      else if (op === '$lte') parts.push(`(${existsExpr} && typeof ${valExpr} === 'number' && ${valExpr} <= ${JSON.stringify(arg)})`);
      else if (op === '$in') {
        const arr = JSON.stringify(arg);
        parts.push(`(${existsExpr} && (Array.isArray(${valExpr}) ? ${valExpr}.some(x => ${arr}.includes(x)) : ${arr}.includes(${valExpr})))`);
      } else if (op === '$nin') {
        const arr = JSON.stringify(arg);
        parts.push(`(!(${existsExpr}) || (Array.isArray(${valExpr}) ? !${valExpr}.some(x => ${arr}.includes(x)) : !${arr}.includes(${valExpr})))`);
      } else if (op === '$exists') {
        parts.push(arg ? `(${existsExpr})` : `(!(${existsExpr}))`);
      } else if (op === '$not') {
        parts.push(`(!(${emitCond(existsExpr, valExpr, arg)}))`);
      }
    }
    return parts.length ? parts.join(' && ') : 'true';
  }
  const lit = JSON.stringify(cond);
  return `(${existsExpr} && (Array.isArray(${valExpr}) ? ${valExpr}.includes(${lit}) : ${valExpr} === ${lit}))`;
}

function emitClauses(clauses) {
  if (clauses.length === 0) return 'true';
  return clauses.map((cl) => {
    if (cl.kind === '$and') return '(' + cl.subs.map((s) => '(' + emitClauses(s) + ')').join(' && ') + ')';
    if (cl.kind === '$or') return '(' + cl.subs.map((s) => '(' + emitClauses(s) + ')').join(' || ') + ')';
    if (cl.kind === '$nor') return '!(' + cl.subs.map((s) => '(' + emitClauses(s) + ')').join(' || ') + ')';
    const { existsExpr, valExpr } = emitPath(cl.path);
    return '(' + emitCond(existsExpr, valExpr, cl.cond) + ')';
  }).join(' && ');
}

export function compileQueryToJS(query) {
  const ast = normalizeQuery(query);
  return 'return Boolean(' + emitClauses(ast) + ');';
}
"""

    task_id = "stage6/f23-dsl/sift-query-f2-compiler"
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "frontier_f23_dsl_compilers",
        "operator": "specialize",
        "projection": "F2",
        "stage": "dsl_compiler_generation",
        "engine_family": "f2-query-compiler-js",
        "lineage": "crcn-sift",
        "source_language": "typescript",
        "language": "javascript",
        "source_entry": "src/operations.ts",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Implement a 2-file JavaScript F2 MongoDB-style query predicate compiler (`dst://ast.mjs`, "
            "`dst://codegen.mjs`) based on `crcn/sift.js`'s query semantics (`src://src/core.ts`, "
            "`src://src/operations.ts`).\n"
            "`compileQueryToJS(query)` must compile static query documents (`$eq`, `$ne`, `$gt`, `$gte`, "
            "`$lt`, `$lte`, `$in`, `$nin`, `$and`, `$or`, `$nor`, `$not`, `$exists`, nested dot-paths) "
            "into standalone JavaScript function body code over `doc`, evaluated by `dst://driver.mjs` in "
            "an isolated `vm.runInNewContext` sandbox with zero query interpreter at runtime. "
            "Copy `src://LICENSE` verbatim to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_starter_files": {"driver.mjs": driver_mjs},
            "target_edit_files": ["LICENSE", "ast.mjs", "codegen.mjs"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "javascript",
                "entry": "driver.mjs",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("ast.mjs", ast_mjs), ("codegen.mjs", codegen_mjs)],
        "edit_thinking": "Implement 2-file JS F2 query predicate compiler (ast.mjs, codegen.mjs) emitting isolated zero-interpreter JS boolean predicates, and copy src://LICENSE.",
        "submit_text": "Submit the verified 2-file JS F2 query predicate compiler.",
        "mechanistic_trace": "Built F2 MongoDB query compiler modeled on crcn/sift.js emitting isolated JS residuals verified in Bubblewrap.",
    }
    neg_spec = {
        "edits": [("ast.mjs", ast_mjs), ("codegen.mjs", "export function compileQueryToJS(q) { return 'return false;'; }\n")],
        "submit_text": "Submit negative control (constant false predicate).",
    }
    return row, ref_spec, neg_spec


# ---------------------------------------------------------------------------
# Dev 1 (wholly held-out!): qntm/greenery (Python -> multi-file Go F2 Regex-to-DFA compiler)
# ---------------------------------------------------------------------------

def _task_greenery_regex_to_dfa_go() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("regex-dfa-py", "https://github.com/qntm/greenery.git")
    _, lic_text = find_license_file(repo_dir)
    gdir = repo_dir / "greenery"
    workspace_files = {
        f"greenery/{f}": (gdir / f).read_text(encoding="utf-8")
        for f in ("__init__.py", "bound.py", "charclass.py", "multiplier.py", "parse.py", "fsm.py")
    }
    workspace_files["LICENSE"] = lic_text

    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        script = f"""
import json, sys
sys.path.insert(0, {str(repo_dir)!r})
import greenery
req = json.loads(sys.stdin.read())
out = []
for comp in req["compilations"]:
    fsm = greenery.parse(comp["pattern"]).to_fsm().reduce()
    out.append([bool(fsm.accepts(s)) for s in comp["inputs"]])
print(json.dumps({{"results": out}}))
"""
        outs = []
        for p in payloads:
            r = subprocess.run(["python3", "-BS", "-c", script], input=json.dumps(p), text=True, capture_output=True, check=True)
            outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"compilations": [
            {"pattern": "[a-z]+[0-9]*", "inputs": ["abc", "x42", "99", "", "Abc"]},
            {"pattern": "(cat|dog)s?", "inputs": ["cat", "cats", "dog", "dogs", "bird", "catss"]},
        ]},
    ]
    priv_payloads = [
        {"compilations": [
            {"pattern": "[0-9]+(\\.[0-9]+)?", "inputs": ["0", "123", "3.14", ".5", "1.", "a.b"]},
            {"pattern": "[A-F0-9]+", "inputs": ["DEADBEEF", "0A9", "deadbeef", ""]},
            {"pattern": "a(bc|de)+f", "inputs": ["abcf", "adef", "abcdedef", "af", "abdf"]},
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    go_mod = "module greenerydfa\n\ngo 1.22\n"
    parser_go = r'''package main

import "fmt"

type RNode struct {
	Kind  string
	Chars []byte
	Left  *RNode
	Right *RNode
}

type RParser struct {
	pat string
	pos int
}

func (p *RParser) peek() byte {
	if p.pos < len(p.pat) {
		return p.pat[p.pos]
	}
	return 0
}

func parseRegex(pat string) (*RNode, error) {
	if pat == "" {
		return &RNode{Kind: "eps"}, nil
	}
	p := &RParser{pat: pat}
	n, err := p.parseAlt()
	if err != nil {
		return nil, err
	}
	if p.pos < len(p.pat) {
		return nil, fmt.Errorf("unexpected trailing char %c", p.pat[p.pos])
	}
	return n, nil
}

func (p *RParser) parseAlt() (*RNode, error) {
	left, err := p.parseConcat()
	if err != nil {
		return nil, err
	}
	for p.peek() == '|' {
		p.pos++
		right, err := p.parseConcat()
		if err != nil {
			return nil, err
		}
		left = &RNode{Kind: "alt", Left: left, Right: right}
	}
	return left, nil
}

func (p *RParser) parseConcat() (*RNode, error) {
	var items []*RNode
	for p.pos < len(p.pat) && p.peek() != ')' && p.peek() != '|' {
		it, err := p.parseQuant()
		if err != nil {
			return nil, err
		}
		items = append(items, it)
	}
	if len(items) == 0 {
		return &RNode{Kind: "eps"}, nil
	}
	cur := items[0]
	for _, nxt := range items[1:] {
		cur = &RNode{Kind: "concat", Left: cur, Right: nxt}
	}
	return cur, nil
}

func (p *RParser) parseQuant() (*RNode, error) {
	node, err := p.parseAtom()
	if err != nil {
		return nil, err
	}
	for p.peek() == '*' || p.peek() == '+' || p.peek() == '?' {
		q := p.peek()
		p.pos++
		switch q {
		case '*':
			node = &RNode{Kind: "star", Left: node}
		case '+':
			node = &RNode{Kind: "plus", Left: node}
		case '?':
			node = &RNode{Kind: "qmark", Left: node}
		}
	}
	return node, nil
}

func (p *RParser) parseAtom() (*RNode, error) {
	c := p.peek()
	if c == '(' {
		p.pos++
		n, err := p.parseAlt()
		if err != nil {
			return nil, err
		}
		if p.peek() != ')' {
			return nil, fmt.Errorf("expected )")
		}
		p.pos++
		return n, nil
	}
	if c == '[' {
		p.pos++
		var chars []byte
		for p.pos < len(p.pat) && p.peek() != ']' {
			ch := p.pat[p.pos]
			p.pos++
			if p.pos+1 < len(p.pat) && p.pat[p.pos] == '-' && p.pat[p.pos+1] != ']' {
				end := p.pat[p.pos+1]
				p.pos += 2
				for b := ch; b <= end; b++ {
					chars = append(chars, b)
				}
			} else {
				chars = append(chars, ch)
			}
		}
		if p.peek() != ']' {
			return nil, fmt.Errorf("expected ]")
		}
		p.pos++
		return &RNode{Kind: "cset", Chars: chars}, nil
	}
	if c == '\\' && p.pos+1 < len(p.pat) {
		p.pos++
		ch := p.pat[p.pos]
		p.pos++
		return &RNode{Kind: "cset", Chars: []byte{ch}}, nil
	}
	p.pos++
	return &RNode{Kind: "cset", Chars: []byte{c}}, nil
}
'''
    nfa_go = r'''package main

type NFAEdge struct {
	Eps bool
	Ch  byte
	To  int
}

type NFA struct {
	Adj [][]NFAEdge
}

func (n *NFA) newState() int {
	id := len(n.Adj)
	n.Adj = append(n.Adj, nil)
	return id
}

func (n *NFA) addEps(u, v int) { n.Adj[u] = append(n.Adj[u], NFAEdge{Eps: true, To: v}) }
func (n *NFA) addCh(u int, ch byte, v int) { n.Adj[u] = append(n.Adj[u], NFAEdge{Ch: ch, To: v}) }

func (n *NFA) build(node *RNode) (int, int) {
	switch node.Kind {
	case "eps":
		s, e := n.newState(), n.newState()
		n.addEps(s, e)
		return s, e
	case "cset":
		s, e := n.newState(), n.newState()
		for _, ch := range node.Chars {
			n.addCh(s, ch, e)
		}
		return s, e
	case "concat":
		s1, e1 := n.build(node.Left)
		s2, e2 := n.build(node.Right)
		n.addEps(e1, s2)
		return s1, e2
	case "alt":
		s, e := n.newState(), n.newState()
		s1, e1 := n.build(node.Left)
		s2, e2 := n.build(node.Right)
		n.addEps(s, s1); n.addEps(s, s2); n.addEps(e1, e); n.addEps(e2, e)
		return s, e
	case "star":
		s, e := n.newState(), n.newState()
		s1, e1 := n.build(node.Left)
		n.addEps(s, s1); n.addEps(s, e); n.addEps(e1, s1); n.addEps(e1, e)
		return s, e
	case "plus":
		s, e := n.newState(), n.newState()
		s1, e1 := n.build(node.Left)
		n.addEps(s, s1); n.addEps(e1, s1); n.addEps(e1, e)
		return s, e
	case "qmark":
		s, e := n.newState(), n.newState()
		s1, e1 := n.build(node.Left)
		n.addEps(s, s1); n.addEps(s, e); n.addEps(e1, e)
		return s, e
	}
	return 0, 0
}
'''
    dfa_go = r'''package main

import (
	"sort"
	"strconv"
	"strings"
)

type DFA struct {
	Start  int
	Accept map[int]bool
	Trans  []map[byte]int
}

func setKey(s []int) string {
	var b strings.Builder
	for i, v := range s {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.Itoa(v))
	}
	return b.String()
}

func epsClosure(nfa *NFA, seeds []int) []int {
	seen := map[int]bool{}
	stack := append([]int(nil), seeds...)
	for _, s := range seeds {
		seen[s] = true
	}
	for len(stack) > 0 {
		u := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		for _, e := range nfa.Adj[u] {
			if e.Eps && !seen[e.To] {
				seen[e.To] = true
				stack = append(stack, e.To)
			}
		}
	}
	out := make([]int, 0, len(seen))
	for s := range seen {
		out = append(out, s)
	}
	sort.Ints(out)
	return out
}

func compileToDFA(pattern string) (*DFA, error) {
	tree, err := parseRegex(pattern)
	if err != nil {
		return nil, err
	}
	nfa := &NFA{}
	startN, acceptN := nfa.build(tree)

	startSet := epsClosure(nfa, []int{startN})
	ids := map[string]int{setKey(startSet): 0}
	queue := [][]int{startSet}
	dfa := &DFA{Start: 0, Accept: map[int]bool{}}

	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		cid := ids[setKey(cur)]
		for len(dfa.Trans) <= cid {
			dfa.Trans = append(dfa.Trans, map[byte]int{})
		}
		for _, u := range cur {
			if u == acceptN {
				dfa.Accept[cid] = true
			}
		}
		byChar := map[byte][]int{}
		for _, u := range cur {
			for _, e := range nfa.Adj[u] {
				if !e.Eps {
					byChar[e.Ch] = append(byChar[e.Ch], e.To)
				}
			}
		}
		for ch, targets := range byChar {
			nxt := epsClosure(nfa, targets)
			nk := setKey(nxt)
			nid, ok := ids[nk]
			if !ok {
				nid = len(ids)
				ids[nk] = nid
				queue = append(queue, nxt)
			}
			dfa.Trans[cid][ch] = nid
		}
	}
	return dfa, nil
}

func (d *DFA) Accepts(s string) bool {
	st := d.Start
	for i := 0; i < len(s); i++ {
		nxt, ok := d.Trans[st][s[i]]
		if !ok {
			return false
		}
		st = nxt
	}
	return d.Accept[st]
}
'''
    main_go = r'''package main

import (
	"encoding/json"
	"io"
	"os"
)

type Comp struct {
	Pattern string   `json:"pattern"`
	Inputs  []string `json:"inputs"`
}
type Req struct {
	Compilations []Comp `json:"compilations"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req Req
	if err := json.Unmarshal(raw, &req); err != nil {
		os.Exit(1)
	}
	out := make([][]bool, 0, len(req.Compilations))
	for _, c := range req.Compilations {
		dfa, err := compileToDFA(c.Pattern)
		if err != nil {
			os.Exit(2)
		}
		row := make([]bool, len(c.Inputs))
		for i, s := range c.Inputs {
			row[i] = dfa.Accepts(s)
		}
		out = append(out, row)
	}
	enc := json.NewEncoder(os.Stdout)
	_ = enc.Encode(map[string]any{"results": out})
}
'''

    task_id = "stage6/f23-dsl/greenery-regex-to-dfa-go"
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "dev",
        "track": "frontier_f23_dsl_compilers",
        "operator": "specialize",
        "projection": "F2",
        "stage": "dsl_compiler_generation",
        "engine_family": "f2-regex-to-dfa-go",
        "lineage": "qntm-greenery",
        "source_language": "python",
        "language": "go",
        "source_entry": "greenery/fsm.py",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Implement a statically compiled 4-file Go F2 Regex-to-DFA compiler (`dst://go.mod`, "
            "`dst://parser.go`, `dst://nfa.go`, `dst://dfa.go`, `dst://main.go`) modeled on `qntm/greenery` "
            "(`src://greenery/*.py`) WITHOUT importing Go's `regexp` stdlib.\n"
            "Compile each static regex (supporting character classes `[a-z]`, `[0-9]`, escapes `\\.`, "
            "alternation `|`, grouping `(...)`, and quantifiers `*`, `+`, `?`) into a deterministic finite "
            "automaton transition table and evaluate each input string via the DFA.\n"
            "CLI contract: read JSON `{\"compilations\":[{\"pattern\":\"...\",\"inputs\":[...]},...]}` "
            "from stdin and emit JSON `{\"results\":[[bool,...],...]}` on stdout. Copy `src://LICENSE` to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_edit_files": ["LICENSE", "dfa.go", "go.mod", "main.go", "nfa.go", "parser.go"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "go",
                "entry": "main.go",
                "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("go.mod", go_mod), ("parser.go", parser_go), ("nfa.go", nfa_go), ("dfa.go", dfa_go), ("main.go", main_go)],
        "edit_thinking": "Implement 4-file Go F2 Regex-to-DFA compiler (parser, Thompson NFA, subset-construction DFA, CLI) matching qntm/greenery without Go regexp, and copy src://LICENSE.",
        "submit_text": "Submit the verified multi-file Go F2 Regex-to-DFA compiler.",
        "mechanistic_trace": "Built held-out Go F2 Regex-to-DFA compiler modeled on qntm/greenery verified against native Python greenery oracle.",
    }
    neg_spec = {
        "edits": [("go.mod", go_mod), ("parser.go", parser_go), ("nfa.go", nfa_go), ("dfa.go", "package main\ntype DFA struct{}\nfunc compileToDFA(p string) (*DFA, error) { return &DFA{}, nil }\nfunc (d *DFA) Accepts(s string) bool { return false }\n"), ("main.go", main_go)],
        "submit_text": "Submit negative control (broken Go DFA).",
    }
    return row, ref_spec, neg_spec


# ---------------------------------------------------------------------------
# Dev 2 (wholly held-out!): codemix/gitignore-parser + fitzgen/glob-to-regexp (F2 compiler)
# ---------------------------------------------------------------------------

def _task_gitignore_glob_f2_compiler() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    gi_dir, gi_prov = ensure_oss_repo("gitignore-parser", "https://github.com/codemix/gitignore-parser.git")
    gt_dir, gt_prov = ensure_oss_repo("glob-to-regexp", "https://github.com/fitzgen/glob-to-regexp.git")
    _, lic_text = find_license_file(gi_dir)
    workspace_files = {
        "gitignore-parser/lib/index.js": (gi_dir / "lib/index.js").read_text(encoding="utf-8"),
        "glob-to-regexp/index.js": (gt_dir / "index.js").read_text(encoding="utf-8"),
        "LICENSE": lic_text,
    }

    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        script = f"""
const fs = require('node:fs');
const gi = require({str(gi_dir / 'lib/index.js')!r});
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.compilations.map(c => {{
  const compiled = gi.compile(c.rules);
  return c.paths.map(p => ({{ accepts: compiled.accepts(p), denies: compiled.denies(p) }}));
}});
process.stdout.write(JSON.stringify({{ results }}) + '\\n');
"""
        outs = []
        for p in payloads:
            r = subprocess.run(["node", "-e", script], input=json.dumps(p), text=True, capture_output=True, check=True)
            outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"compilations": [
            {
                "rules": "# build artifacts\n*.log\n!important.log\nbuild/\n",
                "paths": ["app.log", "src/debug.log", "important.log", "build/out.o", "src/main.c"],
            },
        ]},
    ]
    priv_payloads = [
        {"compilations": [
            {
                "rules": "/root.tmp\n*.pyc\ndist/\n!dist/keep.txt\ndocs/*.html\n",
                "paths": ["root.tmp", "sub/root.tmp", "a/b/mod.pyc", "dist/bundle.js", "dist/keep.txt", "docs/index.html", "docs/sub/index.html"],
            },
            {
                "rules": "temp?\n*.o\n!core.o\n",
                "paths": ["temp1", "temp12", "foo.o", "core.o", "readme.md"],
            },
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    driver_py = r'''import json, re, sys
from compiler import compile_gitignore

req = json.loads(sys.stdin.read())
results = []
for comp in req["compilations"]:
    src = compile_gitignore(comp["rules"])
    if not isinstance(src, str) or "def check_path(" not in src or "compiler" in src:
        raise ValueError("Must emit standalone def check_path(path) Python source code")
    ns = {"__builtins__": {"bool": bool, "dict": dict}, "re": re}
    exec(src, ns)
    fn = ns["check_path"]
    results.append([fn(p) for p in comp["paths"]])
sys.stdout.write(json.dumps({"results": results}) + "\n")
'''
    glob_compile_py = r'''import re

_ESC_RE = re.compile(r"[\-\[\]\/\{\}\(\)\+\?\.\\\^\$\|]")

def prepare_regex_pattern(pattern):
    """Exact codemix/gitignore-parser prepareRegexPattern semantics."""
    escaped = _ESC_RE.sub(lambda m: "\\" + m.group(0), pattern)
    return escaped.replace("**", "(.+)", 1).replace("*", "([^\\/]+)", 1)
'''
    compiler_py = r'''from glob_compile import prepare_regex_pattern

def compile_gitignore(rules_text):
    neg_pats = []
    pos_pats = []
    for raw_line in rules_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        is_neg = line.startswith("!")
        if is_neg:
            line = line[1:]
        if line.startswith("/"):
            line = line[1:]
        if is_neg:
            neg_pats.append(line)
        else:
            pos_pats.append(line)

    pos_prep = [prepare_regex_pattern(p) for p in sorted(pos_pats)]
    neg_prep = [prepare_regex_pattern(p) for p in sorted(neg_pats)]
    pos_re = "^((" + ")|(".join(pos_prep) + "))" if pos_prep else "$^"
    neg_re = "^((" + ")|(".join(neg_prep) + "))" if neg_prep else "$^"

    lines = [
        f"_POS = re.compile({pos_re!r})",
        f"_NEG = re.compile({neg_re!r})",
        "def check_path(path):",
        "    if path.startswith('/'): path = path[1:]",
        "    accepts = bool(_NEG.search(path)) or (not bool(_POS.search(path)))",
        "    return {'accepts': accepts, 'denies': not accepts}",
    ]
    return "\n".join(lines) + "\n"
'''

    task_id = "stage6/f23-dsl/gitignore-glob-f2-compiler"
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "dev",
        "track": "frontier_f23_dsl_compilers",
        "operator": "specialize",
        "projection": "F2",
        "stage": "dsl_compiler_generation",
        "engine_family": "f2-gitignore-compiler-py",
        "lineage": "codemix-gitignore-parser",
        "source_language": "javascript",
        "language": "python",
        "source_entry": "gitignore-parser/lib/index.js",
        "source_files": sorted(workspace_files),
        "oss_repo": gi_prov["repo"],
        "oss_commit": gi_prov["revision"],
        "oss_license": gi_prov["license"],
        "provenance": [gi_prov, gt_prov],
        "prompt": (
            "Implement a 2-file Python F2 `.gitignore` policy compiler (`dst://glob_compile.py`, "
            "`dst://compiler.py`) modeled on `codemix/gitignore-parser` (`src://gitignore-parser/lib/index.js`) "
            "and `fitzgen/glob-to-regexp` (`src://glob-to-regexp/index.js`).\n"
            "`compile_gitignore(rules_text)` must compile static `.gitignore` rulesets (comments `#`, "
            "negations `!`, anchored `/foo`, directory suffixes `dir/`, wildcards `*`, `**`, `?`) into "
            "standalone Python source code defining `def check_path(path):` returning "
            "`{\"accepts\": bool, \"denies\": bool}` with zero ruleset parsing at match time. "
            "Copy `src://LICENSE` verbatim to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_starter_files": {"driver.py": driver_py},
            "target_edit_files": ["LICENSE", "compiler.py", "glob_compile.py"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "python",
                "entry": "driver.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("glob_compile.py", glob_compile_py), ("compiler.py", compiler_py)],
        "edit_thinking": "Implement 2-file Python F2 .gitignore compiler emitting standalone def check_path(path) policy matchers and copy src://LICENSE.",
        "submit_text": "Submit the verified 2-file Python F2 gitignore policy compiler.",
        "mechanistic_trace": "Built held-out F2 .gitignore compiler modeled on codemix/gitignore-parser verified against native Node oracle.",
    }
    neg_spec = {
        "edits": [("glob_compile.py", glob_compile_py), ("compiler.py", "def compile_gitignore(r): return \"def check_path(p): return {'accepts': True, 'denies': False}\\n\"\n")],
        "submit_text": "Submit negative control (always-accept matcher).",
    }
    return row, ref_spec, neg_spec


# ---------------------------------------------------------------------------
# Dev 3 (wholly held-out!): mde/ejs (JS -> Python F2 EJS Template Compiler)
# ---------------------------------------------------------------------------

def _task_ejs_template_f2_compiler() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("ejs", "https://github.com/mde/ejs.git")
    _, lic_text = find_license_file(repo_dir)
    workspace_files = {
        "lib/esm/ejs.js": (repo_dir / "lib/esm/ejs.js").read_text(encoding="utf-8"),
        "lib/esm/utils.js": (repo_dir / "lib/esm/utils.js").read_text(encoding="utf-8"),
        "LICENSE": lic_text,
    }

    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        script = f"""
import fs from 'node:fs';
import ejs from {str(repo_dir / 'lib/esm/ejs.js')!r};
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.compilations.map(c => {{
  const fn = ejs.compile(c.template);
  return c.inputs.map(inp => fn(inp));
}});
process.stdout.write(JSON.stringify({{ results }}) + '\\n');
"""
        outs = []
        for p in payloads:
            r = subprocess.run(["node", "--input-type=module", "-e", script], input=json.dumps(p), text=True, capture_output=True, check=True)
            outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"compilations": [
            {"template": "Hello <%= name %>! Raw: <%- html %>", "inputs": [
                {"name": "<Ada & Bob>", "html": "<em>hi</em>"},
            ]},
            {"template": "<% if (ok) { %>OK:<%= score %><% } else { %>NO<% } %>", "inputs": [
                {"ok": True, "score": 99}, {"ok": False, "score": 0},
            ]},
        ]},
    ]
    priv_payloads = [
        {"compilations": [
            {"template": "<% for (let i = 0; i < items.length; i++) { %>[<%= i %>:<%= items[i] %>]<% } %>", "inputs": [
                {"items": ["a", '"b"', "c"]}, {"items": []},
            ]},
            {"template": "<% if (count > 2) { %>MANY<% } else if (count == 2) { %>TWO<% } else { %>ONE<% } %>", "inputs": [
                {"count": 5}, {"count": 2}, {"count": 1},
            ]},
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    driver_py = r'''import json, sys
from compiler import compile_ejs

req = json.loads(sys.stdin.read())
results = []
for comp in req["compilations"]:
    src = compile_ejs(comp["template"])
    if not isinstance(src, str) or "def render(" not in src or "compiler" in src:
        raise ValueError("Must emit standalone def render(data) Python source code")
    ns = {"__builtins__": {"str": str, "len": len, "range": range, "bool": bool, "int": int}}
    exec(src, ns)
    fn = ns["render"]
    results.append([fn(inp) for inp in comp["inputs"]])
sys.stdout.write(json.dumps({"results": results}) + "\n")
'''
    compiler_py = r'''import re

def _rewrite_expr(expr, locals_set):
    expr = expr.strip()
    def _rep(m):
        w = m.group(0)
        if w in locals_set or w in ("True", "False", "None", "and", "or", "not", "in", "len", "range"):
            return w
        return f"data[{w!r}]"
    return re.sub(r"\b[a-zA-Z_]\w*\b", _rep, expr)

def compile_ejs(template):
    lines = [
        "def _esc(v):",
        "    s = '' if v is None else str(v)",
        "    return (s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('\"', '&#34;').replace(\"'\", '&#39;'))",
        "def render(data):",
        "    out = []",
    ]
    indent = 1
    locals_set = set()
    tok_re = re.compile(r"<%(=|-)?(.*?)%>", re.DOTALL)
    pos = 0
    for m in tok_re.finditer(template):
        lit = template[pos:m.start()]
        if lit:
            lines.append("    " * indent + f"out.append({lit!r})")
        kind, body = m.group(1), m.group(2).strip()
        if kind == "=":
            lines.append("    " * indent + f"out.append(_esc({_rewrite_expr(body, locals_set)}))")
        elif kind == "-":
            lines.append("    " * indent + f"_v = {_rewrite_expr(body, locals_set)}")
            lines.append("    " * indent + "out.append('' if _v is None else str(_v))")
        else:
            if m_if := re.match(r"^if\s*\((.+)\)\s*\{$", body):
                lines.append("    " * indent + f"if {_rewrite_expr(m_if.group(1), locals_set)}:")
                indent += 1
            elif m_elif := re.match(r"^\}\s*else\s+if\s*\((.+)\)\s*\{$", body):
                indent -= 1
                lines.append("    " * indent + f"elif {_rewrite_expr(m_elif.group(1), locals_set)}:")
                indent += 1
            elif re.match(r"^\}\s*else\s*\{$", body):
                indent -= 1
                lines.append("    " * indent + "else:")
                indent += 1
            elif m_for := re.match(r"^for\s*\(\s*(?:let|var)\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(\w+)\.length\s*;\s*\1\+\+\s*\)\s*\{$", body):
                var, arr = m_for.group(1), m_for.group(2)
                locals_set.add(var)
                lines.append("    " * indent + f"for {var} in range(len(data[{arr!r}])):")
                indent += 1
            elif body == "}":
                indent -= 1
            else:
                raise ValueError(f"Unsupported EJS block: {body}")
        pos = m.end()
    tail = template[pos:]
    if tail:
        lines.append("    " * indent + f"out.append({tail!r})")
    lines.append("    return ''.join(out)")
    return "\n".join(lines) + "\n"
'''

    task_id = "stage6/f23-dsl/ejs-template-f2-compiler"
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "dev",
        "track": "frontier_f23_dsl_compilers",
        "operator": "specialize",
        "projection": "F2",
        "stage": "dsl_compiler_generation",
        "engine_family": "f2-template-compiler-py",
        "lineage": "mde-ejs",
        "source_language": "javascript",
        "language": "python",
        "source_entry": "lib/esm/ejs.js",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Implement an F2 EJS template compiler in `dst://compiler.py` modeled on `mde/ejs` "
            "(`src://lib/esm/ejs.js`, `src://lib/esm/utils.js`).\n"
            "`compile_ejs(template)` must emit standalone Python source code defining `def render(data):` "
            "supporting escaped `<%= expr %>` (`&amp;`, `&lt;`, `&gt;`, `&#34;`, `&#39;`), raw `<%- expr %>`, "
            "`<% if (...) { %>...<% } else if (...) { %>...<% } else { %>...<% } %>`, and "
            "`<% for (let i = 0; i < arr.length; i++) { %>...<% } %>`.\n"
            "The supplied `dst://driver.py` executes each emitted residual in an isolated namespace without "
            "compiler access. Copy `src://LICENSE` verbatim to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_starter_files": {"driver.py": driver_py},
            "target_edit_files": ["LICENSE", "compiler.py"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "python",
                "entry": "driver.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("compiler.py", compiler_py)],
        "edit_thinking": "Implement F2 EJS template compiler emitting standalone Python def render(data) source code and copy src://LICENSE.",
        "submit_text": "Submit the verified Python F2 EJS template compiler.",
        "mechanistic_trace": "Built held-out F2 EJS template compiler modeled on mde/ejs verified against native Node mde/ejs.",
    }
    neg_spec = {
        "edits": [("compiler.py", "def compile_ejs(t): return 'def render(data): return \"\"\\n'\n")],
        "submit_text": "Submit negative control (empty EJS render residual).",
    }
    return row, ref_spec, neg_spec


def build_track3_part_b() -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    train = [
        _task_sprintf_format_f2_compiler(),
        _task_json_schema_f2_compiler(),
        _task_regexparam_route_f2_compiler(),
        _task_sift_query_f2_compiler(),
    ]
    dev = [
        _task_greenery_regex_to_dfa_go(),
        _task_gitignore_glob_f2_compiler(),
        _task_ejs_template_f2_compiler(),
    ]
    return train, dev
