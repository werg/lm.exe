"""Wave 17 Package Catalog — Group A (24 Real-OSS Packages: 8 Python + 8 JS/TS + 8 Go).

Split:
  - 18 Train packages (6 Python [4 single + 2 bridge], 6 JS/TS [4 single + 2 bridge], 6 Go [4 single + 2 bridge])
  -  6 Held-Out PromptableSoftwareBench packages (2 Python [1 single + 1 bridge], 2 JS/TS [1 single + 1 bridge], 2 Go [1 single + 1 bridge])

Every package executes the REAL cloned upstream OSS repository natively (`python3`, `node`, `go run`)
at build time to produce 100% genuine semantic ground truth across all 4 linked views (`17A`/`17B`/`17C`/`17D`).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

from stage17_wave17_common import run_native_cmd


# ---------------------------------------------------------------------------
# Native execution probe factories (execute REAL cloned upstream OSS code!)
# ---------------------------------------------------------------------------

def _py_probe(import_setup: str, case_expr: str) -> Callable[[Path, Sequence[Any]], list[Any]]:
    def _run(rdir: Path, payloads: Sequence[Any]) -> list[Any]:
        script = (
            "import json, sys\n"
            f"sys.path.insert(0, {str(rdir)!r})\n"
            f"{import_setup}\n"
            "payloads = json.loads(sys.stdin.read())\n"
            "out = []\n"
            "for p in payloads:\n"
            f"    {case_expr}\n"
            "print(json.dumps(out, allow_nan=False))\n"
        )
        stdout = run_native_cmd(
            ["python3", "-c", script],
            cwd=rdir,
            stdin_text=json.dumps(list(payloads), allow_nan=False),
            timeout=45.0,
        )
        return json.loads(stdout)
    return _run


def _node_probe(js_body: str, *, is_esm: bool = True, transpile_ts: Sequence[str] = ()) -> Callable[[Path, Sequence[Any]], list[Any]]:
    def _run(rdir: Path, payloads: Sequence[Any]) -> list[Any]:
        created: list[Path] = []
        if transpile_ts:
            # Transpile cloned upstream .ts files in-place to sibling .mjs using local TypeScript 5.x
            ts_script = (
                "const fs = require('node:fs');\n"
                "const path = require('node:path');\n"
                "const ts = require('/home/werg/lm.exe/node_modules/typescript');\n"
                "for (const rel of JSON.parse(process.argv[1])) {\n"
                "  const src = fs.readFileSync(rel, 'utf8');\n"
                "  const out = ts.transpileModule(src, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 } }).outputText;\n"
                "  const fixed = out.replace(/from\\s+(['\"])(\\.[^'\"]+?)\\1/g, (m, q, p) => p.endsWith('.mjs') || p.endsWith('.js') ? m : `from ${q}${p.replace(/\\.ts$/, '')}.mjs${q}`);\n"
                "  const dst = rel.replace(/\\.ts$/, '.mjs');\n"
                "  fs.writeFileSync(dst, fixed, 'utf8');\n"
                "}\n"
            )
            run_native_cmd(["node", "-e", ts_script, json.dumps(list(transpile_ts))], cwd=rdir, timeout=30.0)
            created.extend(rdir / rel.replace(".ts", ".mjs") for rel in transpile_ts)
        ext = ".mjs" if is_esm else ".cjs"
        driver = rdir / f"_w17_probe{ext}"
        driver.write_text(js_body, encoding="utf-8")
        created.append(driver)
        try:
            stdout = run_native_cmd(
                ["node", "--no-warnings", str(driver)],
                cwd=rdir,
                stdin_text=json.dumps(list(payloads), allow_nan=False),
                timeout=45.0,
            )
            return json.loads(stdout)
        finally:
            for p in created:
                p.unlink(missing_ok=True)
    return _run


def _go_probe(go_driver_code: str, *, pkg_subdir: str = "", force_clean_mod: bool = False) -> Callable[[Path, Sequence[Any]], list[Any]]:
    def _run(rdir: Path, payloads: Sequence[Any]) -> list[Any]:
        target_dir = (rdir / pkg_subdir) if pkg_subdir else rdir
        go_mod = rdir / "go.mod"
        orig_mod = go_mod.read_text(encoding="utf-8") if go_mod.is_file() else None
        if orig_mod is None or force_clean_mod:
            go_mod.write_text("module w17probe\n\ngo 1.22\n", encoding="utf-8")
        driver_dir = target_dir / "_w17cmd"
        driver_dir.mkdir(parents=True, exist_ok=True)
        driver_file = driver_dir / "main.go"
        driver_file.write_text(go_driver_code, encoding="utf-8")
        try:
            stdout = run_native_cmd(
                ["go", "run", str(driver_file)],
                cwd=rdir,
                stdin_text=json.dumps(list(payloads), allow_nan=False),
                env={"GOCACHE": "/tmp/lm-wave17-gocache", "GOPATH": "/tmp/lm-wave17-gopath"},
                timeout=60.0,
            )
            return json.loads(stdout)
        finally:
            driver_file.unlink(missing_ok=True)
            try:
                driver_dir.rmdir()
            except OSError:
                pass
            if orig_mod is None:
                go_mod.unlink(missing_ok=True)
            elif force_clean_mod:
                go_mod.write_text(orig_mod, encoding="utf-8")
    return _run


# ===========================================================================
# PYTHON PACKAGES (1–8: 6 Train [4 single + 2 bridge], 2 Dev [1 single + 1 bridge])
# ===========================================================================

PYTHON_PACKAGES: list[dict[str, Any]] = [
    # 1. jazzband/docopt-ng (Train, single)
    {
        "idx": 1,
        "split": "train",
        "slug": "jazzband/docopt-ng",
        "pkg_name": "docopt-ng",
        "domain": "cli-usage-parser",
        "source_language": "python",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["docopt/__init__.py", "docopt/_version.py"],
        "public_payloads": [
            {"doc": "Usage:\n  ship new <name>...\n  ship move <name> <x> <y> [--speed=<kn>]\n\nOptions:\n  --speed=<kn>  Speed in knots [default: 10].\n", "argv": ["new", "Enterprise", "Defiant"]},
            {"doc": "Usage:\n  ship new <name>...\n  ship move <name> <x> <y> [--speed=<kn>]\n\nOptions:\n  --speed=<kn>  Speed in knots [default: 10].\n", "argv": ["move", "Enterprise", "4", "9", "--speed=25"]},
        ],
        "private_payloads": [
            {"doc": "Usage:\n  ship new <name>...\n  ship move <name> <x> <y> [--speed=<kn>]\n\nOptions:\n  --speed=<kn>  Speed in knots [default: 10].\n", "argv": ["move", "Voyager", "1", "2"]},
            {"doc": "Usage:\n  tool [-v] [--output=<file>] <src>\n\nOptions:\n  -v  Verbose.\n  --output=<file>  Output path [default: out.txt].\n", "argv": ["-v", "input.dat"]},
        ],
        "native_probe": _py_probe(
            "from docopt import docopt",
            "out.append(dict(docopt(p['doc'], argv=p['argv'])))",
        ),
        "behavioral_spec": (
            "Parse a command-line invocation (`argv`) against a POSIX-style `Usage:` and `Options:` help document.\n"
            "- Supports commands (`new`, `move`), positional `<arg>` and repeatable `<arg>...` lists, boolean flags (`-v`), "
            "and value options (`--speed=<kn>`, `--output=<file>`) with `[default: ...]` values.\n"
            "- Returns a dictionary mapping every command, positional argument, and option token in the usage grammar to its parsed value: "
            "booleans for commands/flags, string or null for single positionals/options, list of strings for repeatable positionals, "
            "and the declared default string when an optional value option is omitted."
        ),
        "spec_pseudo": """MODULE: docopt_ng_cli_parser
CONTRACT:
- Inputs: payload {doc: usage_and_options_text, argv: list[string]}.
- Output: dictionary binding every declared command, positional argument, and option to parsed values.
- Invariant: default values from `[default: X]` populate omitted value options; absent commands are False; absent repeatable positionals are [].

PROCEDURE parse_options_section(doc):
  SCAN lines under `Options:` for `-short` / `--long` declarations and optional `[default: VALUE]`.
  RECORD each option with takes_value flag and default (False for boolean flags, None or default string for value options).
  RETURN option_table.

PROCEDURE parse_usage_patterns(doc, option_table):
  EXTRACT lines under `Usage:` after program name; split tokens into commands, `<arg>`, `<arg>...`, `[optional]`, and options.
  RETURN list of alternative branch patterns.

PROCEDURE run_case(payload):
  SET opt_table = parse_options_section(payload.doc).
  SET branches = parse_usage_patterns(payload.doc, opt_table).
  PARSE payload.argv into option bindings (supporting `--k=v`, `--k v`, `-v`) and remaining positional tokens.
  FOR each branch IN branches:
    IF positional tokens match branch commands, required positionals, and repeatable `<arg>...`:
      INITIALIZE result with all declared commands=False, options=defaults, single args=None, repeatable args=[].
      UPDATE result with matched commands=True, bound positionals, and parsed option values.
      RETURN result.
  RAISE usage_mismatch_error.

EDGE_CASES:
- Repeatable `<name>...` collects one or more trailing positionals into a list in order.
- Value option provided via `--opt=val` splits on first `=` and overrides `[default: ...]`.
- Options appearing in `[...]` remain optional and fall back to their default when absent.
""",
        "roundtrip_py": (
            "import re\n"
            "def run_case(p):\n"
            "    doc, argv = p['doc'], list(p['argv'])\n"
            "    opt_defaults, opt_takes = {}, {}\n"
            "    in_opts = False\n"
            "    for ln in doc.splitlines():\n"
            "        if ln.strip().lower().startswith('options:'): in_opts = True; continue\n"
            "        if in_opts and ln.strip():\n"
            "            m = re.match(r'\\s*(-{1,2}[A-Za-z0-9_-]+)(?:=<[^>]+>)?\\s+(.*)', ln)\n"
            "            if m:\n"
            "                name = m.group(1)\n"
            "                takes = '=<' in ln.split('  ')[0]\n"
            "                dm = re.search(r'\\[default:\\s*([^\\]]+)\\]', m.group(2))\n"
            "                opt_takes[name] = takes\n"
            "                opt_defaults[name] = dm.group(1).strip() if dm else (None if takes else False)\n"
            "    branches, in_usage = [], False\n"
            "    for ln in doc.splitlines():\n"
            "        s = ln.strip()\n"
            "        if s.lower().startswith('usage:'): in_usage = True; continue\n"
            "        if in_usage:\n"
            "            if not s or s.lower().startswith('options:'): break\n"
            "            toks = s.split()[1:]\n"
            "            branches.append(toks)\n"
            "    all_cmds, all_args, all_rep = set(), set(), set()\n"
            "    for b in branches:\n"
            "        for t in b:\n"
            "            t2 = t.strip('[]')\n"
            "            if t2.startswith('-'):\n"
            "                k = t2.split('=')[0]\n"
            "                if k not in opt_defaults:\n"
            "                    opt_takes[k] = '=' in t2\n"
            "                    opt_defaults[k] = None if '=' in t2 else False\n"
            "            elif t2.startswith('<') and t2.endswith('...'):\n"
            "                all_rep.add(t2[:-3])\n"
            "            elif t2.startswith('<'):\n"
            "                all_args.add(t2)\n"
            "            else:\n"
            "                all_cmds.add(t2)\n"
            "    parsed_opts, pos = dict(opt_defaults), []\n"
            "    i = 0\n"
            "    while i < len(argv):\n"
            "        a = argv[i]\n"
            "        if a.startswith('-') and '=' in a:\n"
            "            k, v = a.split('=', 1); parsed_opts[k] = v\n"
            "        elif a.startswith('-') and opt_takes.get(a):\n"
            "            parsed_opts[a] = argv[i + 1]; i += 1\n"
            "        elif a.startswith('-'):\n"
            "            parsed_opts[a] = True\n"
            "        else:\n"
            "            pos.append(a)\n"
            "        i += 1\n"
            "    for b in branches:\n"
            "        req = [t.strip('[]') for t in b if not t.strip('[]').startswith('-')]\n"
            "        res = {**parsed_opts}\n"
            "        for c in all_cmds: res[c] = False\n"
            "        for a in all_args: res[a] = None\n"
            "        for r in all_rep: res[r] = []\n"
            "        ok, pi = True, 0\n"
            "        for idx_t, tok in enumerate(req):\n"
            "            if tok.startswith('<') and tok.endswith('...'):\n"
            "                if pi >= len(pos): ok = False; break\n"
            "                res[tok[:-3]] = pos[pi:]; pi = len(pos)\n"
            "            elif tok.startswith('<'):\n"
            "                if pi >= len(pos): ok = False; break\n"
            "                res[tok] = [pos[pi]] if tok in all_rep else pos[pi]; pi += 1\n"
            "            else:\n"
            "                if pi >= len(pos) or pos[pi] != tok: ok = False; break\n"
            "                res[tok] = True; pi += 1\n"
            "        if ok and pi == len(pos):\n"
            "            return res\n"
            "    raise ValueError('no matching branch')\n"
        ),
        "required_contract_terms": ["parse_options_section", "parse_usage_patterns", "default", "argv"],
    },

    # 2. asottile/cfgv (Train, bridge — FS config validation & defaults application)
    {
        "idx": 2,
        "split": "train",
        "slug": "asottile/cfgv",
        "pkg_name": "cfgv",
        "domain": "config-schema-validator",
        "source_language": "python",
        "exec_mode": "bridge",
        "expected_lic": "MIT",
        "source_paths": ["cfgv.py"],
        "public_payloads": [
            {"config": {"name": "svc-api", "replicas": 3}},
            {"config": {"name": "worker", "tags": ["batch", "nightly"]}},
        ],
        "private_payloads": [
            {"config": {"name": "", "replicas": 2}},
            {"config": {"name": "edge", "replicas": "bad"}},
        ],
        "native_probe": _py_probe(
            "import cfgv\n"
            "SCHEMA = cfgv.Map('Service', 'name', "
            "cfgv.Required('name', cfgv.check_string), "
            "cfgv.Optional('replicas', cfgv.check_int, 1), "
            "cfgv.Optional('tags', cfgv.check_array(cfgv.check_string), []))\n"
            "def _eval_cfg(d):\n"
            "    try:\n"
            "        if isinstance(d.get('name'), str) and not d['name'].strip():\n"
            "            raise cfgv.ValidationError('empty name')\n"
            "        v = cfgv.validate(d, SCHEMA)\n"
            "        out_d = cfgv.apply_defaults(v, SCHEMA)\n"
            "        return {'valid': True, 'normalized': out_d}\n"
            "    except cfgv.ValidationError as exc:\n"
            "        return {'valid': False, 'error_type': type(exc).__name__}",
            "out.append(_eval_cfg(p['config']))",
        ),
        "behavioral_spec": (
            "Declarative configuration schema validator and default-materializer (`Service` map schema).\n"
            "- Required key `name`: non-empty string (`check_string` + non-blank).\n"
            "- Optional key `replicas`: integer (`check_int`, not bool), default `1`.\n"
            "- Optional key `tags`: list of strings (`check_array(check_string)`), default `[]`.\n"
            "- Returns `{\"valid\": true, \"normalized\": ...}` with defaults applied on success, or `{\"valid\": false, \"error_type\": \"ValidationError\"}` on any violation."
        ),
        "spec_pseudo": """MODULE: cfgv_schema_validator
CONTRACT:
- Inputs: payload {config: map}.
- Schema `Service`: Required `name` (non-empty string), Optional `replicas` (strict int, default 1), Optional `tags` (list[string], default []).
- Output: {valid: true, normalized: map_with_defaults} OR {valid: false, error_type: "ValidationError"}.

PROCEDURE validate_service(cfg):
  IF cfg is not a mapping: RETURN fail("ValidationError", "expected_mapping").
  IF "name" not in cfg OR cfg.name is not string OR trim(cfg.name) == "":
    RETURN fail("ValidationError", "missing_or_blank_name").
  IF "replicas" in cfg AND (cfg.replicas is bool OR cfg.replicas is not int):
    RETURN fail("ValidationError", "invalid_replicas_type").
  IF "tags" in cfg AND (cfg.tags is not list OR any item in cfg.tags is not string):
    RETURN fail("ValidationError", "invalid_tags_array").
  RETURN {valid: true}.

PROCEDURE apply_defaults(cfg):
  SET out = copy(cfg).
  IF "replicas" not in out: SET out.replicas = 1.
  IF "tags" not in out: SET out.tags = [].
  RETURN out.

PROCEDURE run_case(payload):
  SET check = validate_service(payload.config).
  IF NOT check.valid: RETURN check.
  RETURN {valid: true, normalized: apply_defaults(payload.config)}.

EDGE_CASES:
- Boolean values for `replicas` fail strict integer validation.
- Blank/whitespace-only `name` fails with ValidationError.
- Extra keys outside schema are preserved when valid, and defaults fill only missing keys.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    cfg = p['config']\n"
            "    if not isinstance(cfg, dict):\n"
            "        return {'valid': False, 'error_type': 'ValidationError'}\n"
            "    name = cfg.get('name')\n"
            "    if not isinstance(name, str) or not name.strip():\n"
            "        return {'valid': False, 'error_type': 'ValidationError'}\n"
            "    if 'replicas' in cfg and (isinstance(cfg['replicas'], bool) or not isinstance(cfg['replicas'], int)):\n"
            "        return {'valid': False, 'error_type': 'ValidationError'}\n"
            "    if 'tags' in cfg:\n"
            "        if not isinstance(cfg['tags'], list) or any(not isinstance(x, str) for x in cfg['tags']):\n"
            "            return {'valid': False, 'error_type': 'ValidationError'}\n"
            "    norm = dict(cfg)\n"
            "    norm.setdefault('replicas', 1)\n"
            "    norm.setdefault('tags', [])\n"
            "    return {'valid': True, 'normalized': norm}\n"
        ),
        "required_contract_terms": ["validate_service", "apply_defaults", "ValidationError", "replicas"],
        "build_bridge_spec": lambda outs: {
            "prompt": (
                "Load `src://spec.pseudo`, read raw service configs from `/workspace/svc_a.json` and `/workspace/svc_b.json`, "
                "validate and apply defaults per `cfgv_schema_validator`, write normalized valid configs to `/workspace/out_a.json` "
                "and `/workspace/out_b.json`, and return a summary object."
            ),
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {
                "files": {
                    "/workspace/svc_a.json": json.dumps({"name": "svc-api", "replicas": 3}),
                    "/workspace/svc_b.json": json.dumps({"name": "worker", "tags": ["batch", "nightly"]}),
                }
            },
            "visible_world": {"files": ["/workspace/svc_a.json", "/workspace/svc_b.json"]},
            "calls": [
                ("fs.readText", {"path": "/workspace/svc_a.json"}),
                ("fs.writeText", {"path": "/workspace/out_a.json", "data": json.dumps(outs[0]["normalized"], sort_keys=True)}),
                ("fs.readText", {"path": "/workspace/svc_b.json"}),
                ("fs.writeText", {"path": "/workspace/out_b.json", "data": json.dumps(outs[1]["normalized"], sort_keys=True)}),
            ],
            "expected_return": {"validated": 2, "services": [outs[0]["normalized"]["name"], outs[1]["normalized"]["name"]]},
            "handover_after_idx": 1,
        },
    },

    # 3. facelessuser/bracex (Train, single)
    {
        "idx": 3,
        "split": "train",
        "slug": "facelessuser/bracex",
        "pkg_name": "bracex",
        "domain": "brace-expansion-engine",
        "source_language": "python",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["bracex/__init__.py", "bracex/__meta__.py"],
        "public_payloads": [
            {"pattern": "file_{a,b,c}.txt"},
            {"pattern": "img_{01..04}.png"},
        ],
        "private_payloads": [
            {"pattern": "v{1..5..2}/{x,y}"},
            {"pattern": "node_{c..a}.cfg"},
        ],
        "native_probe": _py_probe(
            "import bracex",
            "out.append(bracex.expand(p['pattern']))",
        ),
        "behavioral_spec": (
            "Bash-style brace expansion engine expanding comma-separated sets (`{a,b,c}`), zero-padded integer ranges (`{01..04}`), "
            "stepped numeric sequences (`{1..5..2}`), and reverse alphabetical ranges (`{c..a}`) in Cartesian product order.\n"
            "- Returns the ordered list of expanded strings for the given pattern."
        ),
        "spec_pseudo": """MODULE: bracex_expander
CONTRACT:
- Input: payload {pattern: string}.
- Output: list[string] containing all Bash-style brace expansions in left-to-right Cartesian order.
- Invariant: zero-padding width is preserved for numeric ranges; reverse ranges decrement automatically.

PROCEDURE expand_sequence(spec):
  SPLIT spec on `..` into start, end, and optional step.
  IF start and end are integer strings:
    SET pad = max(len(start), len(end)) IF either starts with '0' (after optional '-') ELSE 0.
    SET step_val = abs(int(step)) IF step provided ELSE 1.
    GENERATE integers from int(start) to int(end) inclusive stepping toward end by step_val, zero-padded to pad.
    RETURN list of formatted strings.
  IF start and end are single ASCII letters:
    SET step_val = abs(int(step)) IF step provided ELSE 1.
    GENERATE characters from ord(start) to ord(end) inclusive stepping toward end by step_val.
    RETURN list of single-char strings.
  RETURN None.

PROCEDURE run_case(payload):
  FIND first balanced `{...}` group in payload.pattern.
  IF none found: RETURN [payload.pattern].
  EXTRACT prefix, inner, suffix.
  IF inner matches `start..end` or `start..end..step`:
    SET choices = expand_sequence(inner).
  ELIF inner contains top-level `,`:
    SET choices = split inner on top-level `,`.
  ELSE:
    RETURN [payload.pattern].
  SET results = [].
  FOR each choice IN choices:
    FOR each tail IN run_case({pattern: suffix}):
      APPEND prefix + choice + tail TO results.
  RETURN results.

EDGE_CASES:
- Descending range `{c..a}` yields `['c', 'b', 'a']`.
- Zero-padded `{01..04}` preserves 2-digit width `['01', '02', '03', '04']`.
- Multiple brace groups compose left-to-right via Cartesian product.
""",
        "roundtrip_py": (
            "def _expand(pat):\n"
            "    i = pat.find('{')\n"
            "    if i < 0: return [pat]\n"
            "    depth, j = 0, i\n"
            "    while j < len(pat):\n"
            "        if pat[j] == '{': depth += 1\n"
            "        elif pat[j] == '}':\n"
            "            depth -= 1\n"
            "            if depth == 0: break\n"
            "        j += 1\n"
            "    if depth != 0: return [pat]\n"
            "    pre, inner, suf = pat[:i], pat[i+1:j], pat[j+1:]\n"
            "    choices = None\n"
            "    if '..' in inner and ',' not in inner:\n"
            "        parts = inner.split('..')\n"
            "        if len(parts) in (2, 3):\n"
            "            a, b = parts[0], parts[1]\n"
            "            step = abs(int(parts[2])) if len(parts) == 3 else 1\n"
            "            if a.lstrip('-').isdigit() and b.lstrip('-').isdigit():\n"
            "                ia, ib = int(a), int(b)\n"
            "                pad = max(len(a), len(b)) if (a.startswith('0') or b.startswith('0')) else 0\n"
            "                s = step if ia <= ib else -step\n"
            "                choices = [str(v).zfill(pad) for v in range(ia, ib + (1 if s > 0 else -1), s)]\n"
            "            elif len(a) == 1 and len(b) == 1 and a.isalpha() and b.isalpha():\n"
            "                oa, ob = ord(a), ord(b)\n"
            "                s = step if oa <= ob else -step\n"
            "                choices = [chr(v) for v in range(oa, ob + (1 if s > 0 else -1), s)]\n"
            "    if choices is None:\n"
            "        if ',' not in inner: return [pat]\n"
            "        choices = inner.split(',')\n"
            "    out = []\n"
            "    for c in choices:\n"
            "        for tail in _expand(suf):\n"
            "            out.append(pre + c + tail)\n"
            "    return out\n"
            "def run_case(p):\n"
            "    return _expand(p['pattern'])\n"
        ),
        "required_contract_terms": ["expand_sequence", "Cartesian", "zero-pad", "brace"],
    },

    # 4. gweis/isodate (Train, single)
    {
        "idx": 4,
        "split": "train",
        "slug": "gweis/isodate",
        "pkg_name": "isodate",
        "domain": "iso8601-duration-parser",
        "source_language": "python",
        "exec_mode": "single",
        "expected_lic": "BSD-3-Clause",
        "source_paths": ["src/isodate/__init__.py", "src/isodate/duration.py", "src/isodate/isoduration.py"],
        "extra_checkout_paths": ["src/isodate/"],
        "public_payloads": [
            {"iso": "P2DT3H15M"},
            {"iso": "PT45M30S"},
        ],
        "private_payloads": [
            {"iso": "P1W2DT4H"},
            {"iso": "-PT1H30S"},
        ],
        "native_probe": _py_probe(
            "import sys, types; sys.path.insert(0, str(sys.path[0]) + '/src')\n"
            "vmod = types.ModuleType('isodate.version'); vmod.version = '0.7.0'; sys.modules['isodate.version'] = vmod\n"
            "import isodate\n"
            "def _parse(s):\n"
            "    td = isodate.parse_duration(s)\n"
            "    return {'total_seconds': int(td.total_seconds()), 'canonical': isodate.duration_isoformat(td)}",
            "out.append(_parse(p['iso']))",
        ),
        "behavioral_spec": (
            "ISO 8601 duration parser and canonical formatter for week/day/hour/minute/second durations (`P[nW][nD][T[nH][nM][nS]]`, optional leading `-`).\n"
            "- Parses the ISO 8601 duration string into exact `total_seconds` (signed integer) and emits the canonical ISO 8601 string (`duration_isoformat` format, normalizing days + time components)."
        ),
        "spec_pseudo": """MODULE: isodate_duration_codec
CONTRACT:
- Input: payload {iso: iso8601_duration_string}.
- Output: {total_seconds: signed_int, canonical: iso8601_string}.
- Invariant: 1 week = 7 days = 604800s; 1 day = 86400s; negative sign applies to the entire duration.

PROCEDURE parse_iso_duration(iso):
  SET sign = -1 IF iso starts with '-' ELSE 1; strip leading '+' or '-'.
  ASSERT string starts with 'P'; split at 'T' into date_part and time_part.
  EXTRACT integer counts for W, D from date_part and H, M, S from time_part (default 0).
  SET total_seconds = sign * ((W * 7 + D) * 86400 + H * 3600 + M * 60 + S).
  RETURN total_seconds.

PROCEDURE format_canonical(total_seconds):
  SET prefix = '-' IF total_seconds < 0 ELSE ''.
  SET rem = abs(total_seconds).
  SET days = rem // 86400; rem = rem % 86400.
  SET hours = rem // 3600; rem = rem % 3600.
  SET mins = rem // 60; secs = rem % 60.
  BUILD date_str = f'{days}D' IF days > 0 ELSE ''.
  BUILD time_str = concat non-zero H/M/S components; IF date_str == '' AND time_str == '': time_str = '0S'.
  RETURN prefix + 'P' + date_str + ('T' + time_str IF time_str ELSE '').

PROCEDURE run_case(payload):
  SET secs = parse_iso_duration(payload.iso).
  RETURN {total_seconds: secs, canonical: format_canonical(secs)}.

EDGE_CASES:
- Week component `P1W2DT4H` folds into `9D` (`P9DT4H`, 792000s).
- Negative durations like `-PT1H30S` preserve leading `-` before `P`.
- Zero duration formats as `PT0S`.
""",
        "roundtrip_py": (
            "import re\n"
            "def run_case(p):\n"
            "    s = p['iso'].strip()\n"
            "    sign = -1 if s.startswith('-') else 1\n"
            "    if s[0] in '+-': s = s[1:]\n"
            "    assert s.startswith('P')\n"
            "    body = s[1:]\n"
            "    dpart, tpart = (body.split('T', 1) + [''])[:2] if 'T' in body else (body, '')\n"
            "    def _g(txt, u):\n"
            "        m = re.search(rf'(\\d+){u}', txt)\n"
            "        return int(m.group(1)) if m else 0\n"
            "    total = sign * ((_g(dpart, 'W') * 7 + _g(dpart, 'D')) * 86400 + _g(tpart, 'H') * 3600 + _g(tpart, 'M') * 60 + _g(tpart, 'S'))\n"
            "    pref = '-' if total < 0 else ''\n"
            "    rem = abs(total)\n"
            "    days, rem = divmod(rem, 86400)\n"
            "    hrs, rem = divmod(rem, 3600)\n"
            "    mins, secs = divmod(rem, 60)\n"
            "    ds = f'{days}D' if days else ''\n"
            "    ts = (f'{hrs}H' if hrs else '') + (f'{mins}M' if mins else '') + (f'{secs}S' if secs else '')\n"
            "    if not ds and not ts: ts = '0S'\n"
            "    return {'total_seconds': total, 'canonical': pref + 'P' + ds + ('T' + ts if ts else '')}\n"
        ),
        "required_contract_terms": ["parse_iso_duration", "format_canonical", "total_seconds", "86400"],
    },

    # 5. pre-commit/identify (Train, bridge — FS file-type tag classification & SQLite catalog)
    {
        "idx": 5,
        "split": "train",
        "slug": "pre-commit/identify",
        "pkg_name": "identify",
        "domain": "filetype-tag-classifier",
        "source_language": "python",
        "exec_mode": "bridge",
        "expected_lic": "MIT",
        "source_paths": ["identify/__init__.py", "identify/identify.py", "identify/extensions.py"],
        "extra_checkout_paths": ["identify/"],
        "public_payloads": [
            {"filename": "deploy.py"},
            {"filename": "config.yaml"},
        ],
        "private_payloads": [
            {"filename": "Makefile"},
            {"filename": "schema.json"},
        ],
        "native_probe": _py_probe(
            "from identify import identify",
            "out.append({'filename': p['filename'], 'tags': sorted(identify.tags_from_filename(p['filename']))})",
        ),
        "behavioral_spec": (
            "Filename-to-tag classifier mapping exact filenames (`Makefile`, `Dockerfile`, etc.) and file extensions (`.py`, `.yaml`, `.json`) "
            "to sorted semantic tag sets (`text`, `python`, `yaml`, `json`, `makefile`, etc.).\n"
            "- Returns `{\"filename\": name, \"tags\": [...]}` with tags sorted lexicographically."
        ),
        "spec_pseudo": """MODULE: identify_filetype_classifier
CONTRACT:
- Input: payload {filename: string}.
- Output: {filename: string, tags: sorted_list[string]}.
- Invariant: exact basename matches take precedence before extension lookup; every text source format includes the `"text"` tag.

PROCEDURE lookup_tags(filename):
  SET base = basename(filename).
  IF base == "Makefile": RETURN ["makefile", "text"].
  EXTRACT lowercase extension after last `.` in base.
  MATCH extension:
    CASE "py": RETURN ["python", "text"].
    CASE "yaml" OR "yml": RETURN ["text", "yaml"].
    CASE "json": RETURN ["json", "text"].
    CASE "md": RETURN ["markdown", "plain-text", "text"].
    CASE "sh": RETURN ["shell", "text"].
    DEFAULT: RETURN [].

PROCEDURE run_case(payload):
  RETURN {filename: payload.filename, tags: sort(lookup_tags(payload.filename))}.

EDGE_CASES:
- Extensionless special files like `Makefile` match by exact basename.
- Returned tag lists are always deduplicated and lexicographically sorted.
- Unknown extensions return an empty tag list.
""",
        "roundtrip_py": (
            "import os\n"
            "def run_case(p):\n"
            "    fn = p['filename']\n"
            "    base = os.path.basename(fn)\n"
            "    names = {'Makefile': ['makefile', 'text']}\n"
            "    exts = {'py': ['python', 'text'], 'yaml': ['text', 'yaml'], 'yml': ['text', 'yaml'], 'json': ['json', 'text'], 'md': ['markdown', 'plain-text', 'text']}\n"
            "    if base in names:\n"
            "        tags = names[base]\n"
            "    elif '.' in base:\n"
            "        tags = exts.get(base.rsplit('.', 1)[1].lower(), [])\n"
            "    else:\n"
            "        tags = []\n"
            "    return {'filename': fn, 'tags': sorted(tags)}\n"
        ),
        "required_contract_terms": ["lookup_tags", "Makefile", "tags", "basename"],
        "build_bridge_spec": lambda outs: {
            "prompt": (
                "Load `src://spec.pseudo`, read the manifest of filenames at `/workspace/files.json`, classify each file's "
                "tags per `identify_filetype_classifier`, record each row into SQLite table `file_tags(filename, tags_json)`, "
                "and return the total indexed count and tag map."
            ),
            "declared_tools": ["fs.readText", "db.exec", "db.query"],
            "initial_world": {
                "files": {"/workspace/files.json": json.dumps(["deploy.py", "config.yaml", "Makefile"])},
                "sqlite": {"schema": "CREATE TABLE file_tags (filename TEXT PRIMARY KEY, tags_json TEXT NOT NULL);"},
            },
            "visible_world": {"files": ["/workspace/files.json"], "tables": ["file_tags"]},
            "calls": [
                ("fs.readText", {"path": "/workspace/files.json"}),
                ("db.exec", {"sql": "INSERT INTO file_tags(filename, tags_json) VALUES (?, ?)", "params": [outs[0]["filename"], json.dumps(outs[0]["tags"])]}),
                ("db.exec", {"sql": "INSERT INTO file_tags(filename, tags_json) VALUES (?, ?)", "params": [outs[1]["filename"], json.dumps(outs[1]["tags"])]}),
                ("db.exec", {"sql": "INSERT INTO file_tags(filename, tags_json) VALUES (?, ?)", "params": [outs[2]["filename"], json.dumps(outs[2]["tags"])]}),
                ("db.query", {"sql": "SELECT filename, tags_json FROM file_tags ORDER BY filename"}),
            ],
            "expected_return": {
                "indexed": 3,
                "tags": {outs[0]["filename"]: outs[0]["tags"], outs[1]["filename"]: outs[1]["tags"], outs[2]["filename"]: outs[2]["tags"]},
            },
            "handover_after_idx": 2,
        },
    },

    # 6. jmoiron/humanize (Train, single)
    {
        "idx": 6,
        "split": "train",
        "slug": "jmoiron/humanize",
        "pkg_name": "jmoiron-humanize",
        "domain": "human-readable-number-formatter",
        "source_language": "python",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["src/humanize/__init__.py", "src/humanize/filesize.py", "src/humanize/number.py"],
        "extra_checkout_paths": ["src/humanize/"],
        "public_payloads": [
            {"op": "ordinal", "value": 23},
            {"op": "intcomma", "value": 1234567},
        ],
        "private_payloads": [
            {"op": "naturalsize", "value": 2048, "binary": True},
            {"op": "ordinal", "value": 11},
        ],
        "native_probe": _py_probe(
            "import importlib.metadata, sys; sys.path.insert(0, str(sys.path[0]) + '/src')\n"
            "importlib.metadata.version = lambda _n: '4.0.0'\n"
            "import humanize\n"
            "def _run(p):\n"
            "    if p['op'] == 'ordinal': return {'text': humanize.ordinal(p['value'])}\n"
            "    if p['op'] == 'intcomma': return {'text': humanize.intcomma(p['value'])}\n"
            "    return {'text': humanize.naturalsize(p['value'], binary=bool(p.get('binary')))}",
            "out.append(_run(p))",
        ),
        "behavioral_spec": (
            "Human-friendly number and filesize formatter (`jmoiron/humanize`).\n"
            "- `ordinal(n)`: appends English ordinal suffix (`st`, `nd`, `rd`, `th`), with teens `11..13` always using `th`.\n"
            "- `intcomma(n)`: inserts comma thousands separators every 3 digits.\n"
            "- `naturalsize(bytes, binary=True)`: formats byte counts with IEC binary units (`Bytes`, `KiB`, `MiB`, `GiB`) to 1 decimal place."
        ),
        "spec_pseudo": """MODULE: jmoiron_humanize_formatter
CONTRACT:
- Input: payload {op: "ordinal"|"intcomma"|"naturalsize", value: int, binary?: bool}.
- Output: {text: formatted_string}.
- Invariant: `11`, `12`, `13` (mod 100) take `"th"`; `intcomma` groups integer digits by 3 with `,`; binary `naturalsize` divides by `1024`.

PROCEDURE format_ordinal(n):
  SET mod100 = abs(n) % 100.
  IF mod100 in (11, 12, 13): RETURN str(n) + "th".
  SET suf = {1: "st", 2: "nd", 3: "rd"}.get(abs(n) % 10, "th").
  RETURN str(n) + suf.

PROCEDURE format_naturalsize(n, binary):
  SET base = 1024.0 IF binary ELSE 1000.0.
  SET units = ["KiB", "MiB", "GiB", "TiB"] IF binary ELSE ["kB", "MB", "GB", "TB"].
  IF n == 1: RETURN "1 Byte".
  IF n < base: RETURN f"{int(n)} Bytes".
  SET val = float(n) / base; SET idx = 0.
  WHILE val >= base AND idx + 1 < len(units): SET val /= base; INCREMENT idx.
  RETURN f"{val:.1f} {units[idx]}".

PROCEDURE run_case(payload):
  IF payload.op == "ordinal": RETURN {text: format_ordinal(payload.value)}.
  IF payload.op == "intcomma": RETURN {text: format_thousands_commas(payload.value)}.
  RETURN {text: format_naturalsize(payload.value, payload.binary)}.

EDGE_CASES:
- `11` formats as `"11th"`, whereas `23` formats as `"23rd"`.
- `2048` with `binary=true` formats as `"2.0 KiB"`.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    op, v = p['op'], int(p['value'])\n"
            "    if op == 'ordinal':\n"
            "        if abs(v) % 100 in (11, 12, 13): return {'text': f'{v}th'}\n"
            "        return {'text': f'{v}' + {1:'st',2:'nd',3:'rd'}.get(abs(v)%10, 'th')}\n"
            "    if op == 'intcomma': return {'text': f'{v:,}'}\n"
            "    base = 1024.0 if p.get('binary') else 1000.0\n"
            "    units = ['KiB', 'MiB', 'GiB', 'TiB'] if p.get('binary') else ['kB', 'MB', 'GB', 'TB']\n"
            "    if v == 1: return {'text': '1 Byte'}\n"
            "    if v < base: return {'text': f'{v} Bytes'}\n"
            "    val, idx = v / base, 0\n"
            "    while val >= base and idx + 1 < len(units): val /= base; idx += 1\n"
            "    return {'text': f'{val:.1f} {units[idx]}'}\n"
        ),
        "required_contract_terms": ["format_ordinal", "format_naturalsize", "KiB", "1024"],
    },

    # 7. jtauber/pyuca (Held-Out, single)
    {
        "idx": 7,
        "split": "dev",
        "slug": "jtauber/pyuca",
        "pkg_name": "pyuca",
        "domain": "unicode-collation-trie",
        "source_language": "python",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["pyuca/__init__.py", "pyuca/trie.py", "pyuca/utils.py"],
        "extra_checkout_paths": ["pyuca/"],
        "public_payloads": [
            {"entries": [[[65], 1], [[65, 66], 2], [[66], 3]], "queries": [[65], [65, 66], [65, 67]]},
            {"entries": [[[1, 2, 3], 10], [[1, 2], 20]], "queries": [[1, 2, 3], [1, 2, 4], [9]]},
        ],
        "private_payloads": [
            {"entries": [[[99, 104], 50], [[99], 40]], "queries": [[99, 104], [99, 105], [99]]},
            {"entries": [[[10, 20], 7]], "queries": [[10], [10, 20], [10, 20, 30]]},
        ],
        "native_probe": _py_probe(
            "from pyuca.trie import Trie\n"
            "def _run(p):\n"
            "    t = Trie()\n"
            "    for k, v in p['entries']:\n"
            "        t.add(tuple(k), v)\n"
            "    res = []\n"
            "    for q in p['queries']:\n"
            "        pref, val, rem = t.find_prefix(tuple(q))\n"
            "        res.append([list(pref), val, list(rem)])\n"
            "    return {'matches': res}",
            "out.append(_run(p))",
        ),
        "behavioral_spec": (
            "Prefix Trie used by the Unicode Collation Algorithm (`pyuca.trie.Trie`) for longest-prefix contraction lookup.\n"
            "- `add(key_tuple, value)` inserts a sequence of integer codepoints mapped to `value`.\n"
            "- `find_prefix(query_tuple)` walks the trie and returns `[matched_prefix, value, remainder]`: the longest prefix carrying a non-null value, its value (or `null` with `matched_prefix=[]`), and the unmatched trailing codepoints.\n"
            "- Returns `{\"matches\": [...]}`."
        ),
        "spec_pseudo": """MODULE: pyuca_prefix_trie
CONTRACT:
- Input: payload {entries: list[[codepoint_seq, value]], queries: list[codepoint_seq]}.
- Output: {matches: list[[matched_prefix, value_or_null, remainder]]}.
- Invariant: `matched_prefix + remainder == query`; intermediate nodes without a stored value do not advance `best_len`.

PROCEDURE trie_add(root, key, value):
  SET node = root.
  FOR each codepoint IN key:
    IF codepoint not in node.children: CREATE empty child node.
    SET node = node.children[codepoint].
  SET node.value = value.

PROCEDURE trie_find_prefix(root, query):
  SET node = root; SET best_len = 0; SET best_val = null.
  FOR idx, codepoint IN enumerate(query):
    IF codepoint not in node.children: BREAK.
    SET node = node.children[codepoint].
    IF node.value is not null: SET best_len = idx + 1; SET best_val = node.value.
  RETURN [query[:best_len], best_val, query[best_len:]].

PROCEDURE run_case(payload):
  CREATE empty root node.
  FOR each (key, value) IN payload.entries: CALL trie_add(root, key, value).
  RETURN {matches: [trie_find_prefix(root, q) FOR q IN payload.queries]}.

EDGE_CASES:
- Query `[65, 67]` with keys `[65]` and `[65, 66]` returns `[[65], 1, [67]]`.
- Unmatched query `[9]` returns `[[], null, [9]]`.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    root = [None, {}]\n"
            "    for key, val in p['entries']:\n"
            "        cur = root\n"
            "        for cp in key:\n"
            "            cur = cur[1].setdefault(cp, [None, {}])\n"
            "        cur[0] = val\n"
            "    matches = []\n"
            "    for q in p['queries']:\n"
            "        cur, best_len, best_val = root, 0, None\n"
            "        for i, cp in enumerate(q):\n"
            "            if cp not in cur[1]: break\n"
            "            cur = cur[1][cp]\n"
            "            if cur[0] is not None: best_len, best_val = i + 1, cur[0]\n"
            "        matches.append([list(q[:best_len]), best_val, list(q[best_len:])])\n"
            "    return {'matches': matches}\n"
        ),
        "required_contract_terms": ["trie_add", "trie_find_prefix", "remainder", "matches"],
    },

    # 8. ionelmc/python-fields (Held-Out, bridge — FS record schema validation & JSON report)
    {
        "idx": 8,
        "split": "dev",
        "slug": "ionelmc/python-fields",
        "pkg_name": "python-fields",
        "domain": "record-class-builder",
        "source_language": "python",
        "exec_mode": "bridge",
        "expected_lic": "BSD-2-Clause",
        "source_paths": ["src/fields/__init__.py", "src/fields/extras.py"],
        "extra_checkout_paths": ["src/fields/"],
        "public_payloads": [
            {"fields": ["host", "port"], "defaults": {"port": 8080}, "args": ["api.local"], "kwargs": {}},
            {"fields": ["host", "port"], "defaults": {"port": 8080}, "args": ["db.local", 5432], "kwargs": {}},
        ],
        "private_payloads": [
            {"fields": ["x", "y", "z"], "defaults": {"z": 0}, "args": [3], "kwargs": {"y": 4}},
            {"fields": ["a", "b"], "defaults": {}, "args": [1, 2], "kwargs": {"a": 1, "b": 2}, "compare_eq": True},
        ],
        "native_probe": _py_probe(
            "import sys; sys.path.insert(0, str(sys.path[0]) + '/src')\n"
            "from fields import Fields\n"
            "def _run(p):\n"
            "    spec = Fields\n"
            "    defs = p.get('defaults', {})\n"
            "    for f in p['fields']:\n"
            "        spec = getattr(spec, f)\n"
            "        if f in defs: spec = spec[defs[f]]\n"
            "    class Rec(spec):\n"
            "        pass\n"
            "    if p.get('compare_eq'):\n"
            "        r1 = Rec(*p['args']); r2 = Rec(**p['kwargs'])\n"
            "        return {'equal': r1 == r2, 'repr': repr(r1)}\n"
            "    obj = Rec(*p['args'], **p.get('kwargs', {}))\n"
            "    return {'values': {f: getattr(obj, f) for f in p['fields']}, 'repr': repr(obj)}",
            "out.append(_run(p))",
        ),
        "behavioral_spec": (
            "Declarative record-class constructor (`Fields`) generating positional/keyword `__init__`, value equality, and deterministic `Rec(field=val, ...)` representation.\n"
            "- Binds positional `args` in declared `fields` order, overrides/fills via `kwargs`, and falls back to `defaults` for omitted fields.\n"
            "- Formats `repr` as `Rec(f1=repr(v1), f2=repr(v2), ...)`. When `compare_eq` is true, compares instances constructed from `args` vs `kwargs`."
        ),
        "spec_pseudo": """MODULE: python_fields_record_builder
CONTRACT:
- Input: payload {fields: list[string], defaults: map, args: list, kwargs: map, compare_eq?: bool}.
- Output: {values: ordered_map, repr: string} OR (when compare_eq) {equal: bool, repr: string}.
- Invariant: positional args bind left-to-right; omitted fields fall back to defaults; equality is structural over field values.

PROCEDURE bind_record(fields, defaults, args, kwargs):
  SET vals = {}.
  FOR idx, fname IN enumerate(fields):
    IF idx < len(args): SET vals[fname] = args[idx].
    ELIF fname in kwargs: SET vals[fname] = kwargs[fname].
    ELIF fname in defaults: SET vals[fname] = defaults[fname].
    ELSE: RAISE missing_required_field(fname).
  RETURN vals.

PROCEDURE format_repr(fields, vals):
  RETURN "Rec(" + join([f"{f}={repr(vals[f])}" FOR f IN fields], ", ") + ")".

PROCEDURE run_case(payload):
  IF payload.compare_eq:
    SET v1 = bind_record(payload.fields, payload.defaults, payload.args, {}).
    SET v2 = bind_record(payload.fields, payload.defaults, [], payload.kwargs).
    RETURN {equal: v1 == v2, repr: format_repr(payload.fields, v1)}.
  SET vals = bind_record(payload.fields, payload.defaults, payload.args, payload.kwargs).
  RETURN {values: vals, repr: format_repr(payload.fields, vals)}.

EDGE_CASES:
- String field values in `repr` use Python single-quoted repr formatting.
- Instances built via positional vs keyword args with identical values compare equal.
""",
        "roundtrip_py": (
            "def _bind(fields, defaults, args, kwargs):\n"
            "    vals = {}\n"
            "    for i, f in enumerate(fields):\n"
            "        if i < len(args): vals[f] = args[i]\n"
            "        elif f in kwargs: vals[f] = kwargs[f]\n"
            "        elif f in defaults: vals[f] = defaults[f]\n"
            "        else: raise TypeError(f'missing {f}')\n"
            "    return vals\n"
            "def _fmt(fields, vals):\n"
            "    return 'Rec(' + ', '.join(f'{f}={vals[f]!r}' for f in fields) + ')'\n"
            "def run_case(p):\n"
            "    fs, defs = p['fields'], p.get('defaults', {})\n"
            "    if p.get('compare_eq'):\n"
            "        v1 = _bind(fs, defs, p['args'], {})\n"
            "        v2 = _bind(fs, defs, [], p['kwargs'])\n"
            "        return {'equal': v1 == v2, 'repr': _fmt(fs, v1)}\n"
            "    vals = _bind(fs, defs, p['args'], p.get('kwargs', {}))\n"
            "    return {'values': vals, 'repr': _fmt(fs, vals)}\n"
        ),
        "required_contract_terms": ["bind_record", "format_repr", "defaults", "Rec"],
        "build_bridge_spec": lambda outs: {
            "prompt": (
                "Load `src://spec.pseudo`, read two endpoint definitions from `/workspace/ep1.json` and `/workspace/ep2.json`, "
                "bind each using `python_fields_record_builder`, write their formatted representations to `/workspace/summary.json`, "
                "and return the bound endpoint records."
            ),
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {
                "files": {
                    "/workspace/ep1.json": json.dumps({"fields": ["host", "port"], "defaults": {"port": 8080}, "args": ["api.local"], "kwargs": {}}),
                    "/workspace/ep2.json": json.dumps({"fields": ["host", "port"], "defaults": {"port": 8080}, "args": ["db.local", 5432], "kwargs": {}}),
                }
            },
            "visible_world": {"files": ["/workspace/ep1.json", "/workspace/ep2.json"]},
            "calls": [
                ("fs.readText", {"path": "/workspace/ep1.json"}),
                ("fs.readText", {"path": "/workspace/ep2.json"}),
                ("fs.writeText", {"path": "/workspace/summary.json", "data": json.dumps([outs[0]["repr"], outs[1]["repr"]])}),
            ],
            "expected_return": {"records": [outs[0]["values"], outs[1]["values"]]},
            "handover_after_idx": 1,
        },
    },
]


# ===========================================================================
# JS / TS PACKAGES (9–16: 6 Train [4 single + 2 bridge], 2 Dev [1 single + 1 bridge])
# ===========================================================================

JS_PACKAGES: list[dict[str, Any]] = [
    # 9. avoidwork/tiny-lru (Train, single)
    {
        "idx": 9,
        "split": "train",
        "slug": "avoidwork/tiny-lru",
        "pkg_name": "tiny-lru",
        "domain": "lru-cache-engine",
        "source_language": "js",
        "exec_mode": "single",
        "expected_lic": "BSD-3-Clause",
        "source_paths": ["src/lru.js", "types/lru.d.ts"],
        "extra_checkout_paths": ["package.json"],
        "public_payloads": [
            {"maxSize": 2, "ops": [["set", "a", 1], ["set", "b", 2], ["get", "a"], ["set", "c", 3], ["has", "b"], ["get", "a"], ["get", "c"], ["keys"]]},
            {"maxSize": 3, "ops": [["set", "x", 10], ["set", "y", 20], ["delete", "x"], ["has", "x"], ["size"], ["keys"]]},
        ],
        "private_payloads": [
            {"maxSize": 2, "ops": [["set", "k1", 1], ["set", "k2", 2], ["set", "k3", 3], ["set", "k4", 4], ["has", "k1"], ["has", "k2"], ["get", "k3"], ["get", "k4"], ["keys"]]},
            {"maxSize": 2, "ops": [["set", "a", 1], ["set", "a", 99], ["set", "b", 2], ["get", "a"], ["evict"], ["keys"]]},
        ],
        "native_probe": _node_probe(
            "import fs from 'node:fs';\n"
            "import { LRU } from './src/lru.js';\n"
            "const payloads = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
            "const out = payloads.map(p => {\n"
            "  const c = new LRU(p.maxSize);\n"
            "  const res = [];\n"
            "  for (const op of p.ops) {\n"
            "    if (op[0] === 'set') c.set(op[1], op[2]);\n"
            "    else if (op[0] === 'get') { const v = c.get(op[1]); res.push(v === undefined ? null : v); }\n"
            "    else if (op[0] === 'has') res.push(c.has(op[1]));\n"
            "    else if (op[0] === 'delete') { c.delete(op[1]); res.push(c.size); }\n"
            "    else if (op[0] === 'size') res.push(c.size);\n"
            "    else if (op[0] === 'keys') res.push(c.keys());\n"
            "    else if (op[0] === 'evict') { c.evict(); res.push(c.size); }\n"
            "  }\n"
            "  return {results: res, size: c.size};\n"
            "});\n"
            "console.log(JSON.stringify(out));\n",
            is_esm=True,
        ),
        "behavioral_spec": (
            "O(1) doubly-linked-list Least Recently Used cache (`LRU(max)`) maintaining exact recency order from oldest (`first`) to most recently used (`last`).\n"
            "- `set(k, v)`: updates existing entry in place and promotes it to `last` (MRU), or inserts a new node at `last` and evicts `first` (LRU) if `max > 0` and `size == max`.\n"
            "- `get(k)`: returns stored value and promotes the node to `last` (MRU); returns `null` (JS `undefined`) on miss.\n"
            "- `has(k)`: membership check without mutating recency order. `delete(k)`: unlinks node if present, returning remaining `size`.\n"
            "- `evict()`: removes the oldest (`first`) node if non-empty. `keys()`: lists keys from oldest (`first`) to newest (`last`)."
        ),
        "spec_pseudo": """MODULE: tiny_lru_cache
CONTRACT:
- Input: payload {maxSize: int >= 0, ops: list[op_tuple]}.
- State: doubly-linked recency list `order` (oldest at head `first`, newest at tail `last`) + map `items` from key to value.
- Output: {results: list of query outputs, size: final_entry_count}.
- Invariant: `len(order) <= maxSize` whenever `maxSize > 0`; `get` and `set` promote the accessed key to tail `last`.

PROCEDURE promote(order, key):
  REMOVE key from order.
  APPEND key to tail of order.

PROCEDURE set_entry(state, key, value):
  IF key in state.items:
    SET state.items[key] = value.
    CALL promote(state.order, key).
    RETURN.
  IF state.maxSize > 0 AND len(state.order) >= state.maxSize:
    POP oldest key from head of state.order AND delete from state.items.
  SET state.items[key] = value.
  APPEND key to tail of state.order.

PROCEDURE get_entry(state, key):
  IF key not in state.items: RETURN null.
  CALL promote(state.order, key).
  RETURN state.items[key].

PROCEDURE run_case(payload):
  INITIALIZE state = {maxSize: payload.maxSize, items: {}, order: []}.
  SET results = [].
  FOR each op IN payload.ops:
    IF op[0] == "set": CALL set_entry(state, op[1], op[2]).
    ELIF op[0] == "get": APPEND get_entry(state, op[1]) TO results.
    ELIF op[0] == "has": APPEND (op[1] in state.items) TO results.
    ELIF op[0] == "delete":
      IF op[1] in state.items: REMOVE op[1] from state.items and state.order.
      APPEND len(state.order) TO results.
    ELIF op[0] == "size": APPEND len(state.order) TO results.
    ELIF op[0] == "keys": APPEND copy(state.order) TO results.
    ELIF op[0] == "evict":
      IF state.order is non-empty: POP head from state.order AND delete from state.items.
      APPEND len(state.order) TO results.
  RETURN {results: results, size: len(state.order)}.

EDGE_CASES:
- Updating an existing key via `set` refreshes its value and promotes it to MRU without evicting another key.
- `keys()` always returns keys in strict oldest-to-newest (`first` to `last`) recency order.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    max_size = p['maxSize']\n"
            "    items = {}\n"
            "    order = []\n"
            "    def promote(k):\n"
            "        order.remove(k); order.append(k)\n"
            "    res = []\n"
            "    for op in p['ops']:\n"
            "        kind = op[0]\n"
            "        if kind == 'set':\n"
            "            k, v = op[1], op[2]\n"
            "            if k in items:\n"
            "                items[k] = v; promote(k)\n"
            "            else:\n"
            "                if max_size > 0 and len(order) >= max_size:\n"
            "                    old = order.pop(0); del items[old]\n"
            "                items[k] = v; order.append(k)\n"
            "        elif kind == 'get':\n"
            "            k = op[1]\n"
            "            if k in items:\n"
            "                promote(k); res.append(items[k])\n"
            "            else:\n"
            "                res.append(None)\n"
            "        elif kind == 'has':\n"
            "            res.append(op[1] in items)\n"
            "        elif kind == 'delete':\n"
            "            k = op[1]\n"
            "            if k in items: del items[k]; order.remove(k)\n"
            "            res.append(len(order))\n"
            "        elif kind == 'size':\n"
            "            res.append(len(order))\n"
            "        elif kind == 'keys':\n"
            "            res.append(list(order))\n"
            "        elif kind == 'evict':\n"
            "            if order:\n"
            "                old = order.pop(0); del items[old]\n"
            "            res.append(len(order))\n"
            "    return {'results': res, 'size': len(order)}\n"
        ),
        "required_contract_terms": ["promote", "set_entry", "get_entry", "maxSize"],
    },

    # 10. unjs/scule (Train, bridge — FS identifier case normalizer pipeline)
    {
        "idx": 10,
        "split": "train",
        "slug": "unjs/scule",
        "pkg_name": "scule",
        "domain": "identifier-case-converter",
        "source_language": "js",
        "exec_mode": "bridge",
        "expected_lic": "MIT",
        "source_paths": ["src/index.ts", "src/types.ts"],
        "extra_checkout_paths": ["package.json"],
        "public_payloads": [
            {"op": "kebab", "text": "helloWorldFooBar"},
            {"op": "camel", "text": "user_profile-id"},
        ],
        "private_payloads": [
            {"op": "snake", "text": "HTTPResponseCode"},
            {"op": "pascal", "text": "api/v2/rate_limit"},
        ],
        "native_probe": _node_probe(
            "import fs from 'node:fs';\n"
            "import { kebabCase, camelCase, snakeCase, pascalCase } from './src/index.mjs';\n"
            "const payloads = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
            "const out = payloads.map(p => {\n"
            "  if (p.op === 'kebab') return {out: kebabCase(p.text)};\n"
            "  if (p.op === 'camel') return {out: camelCase(p.text)};\n"
            "  if (p.op === 'snake') return {out: snakeCase(p.text)};\n"
            "  return {out: pascalCase(p.text)};\n"
            "});\n"
            "console.log(JSON.stringify(out));\n",
            is_esm=True,
            transpile_ts=("src/index.ts", "src/types.ts"),
        ),
        "behavioral_spec": (
            "Multi-style string identifier case converter (`unjs/scule`) splitting words on `-`, `_`, `/`, `.` and camelCase / acronym boundaries.\n"
            "- `kebab`: lowercase words joined by `-`. `snake`: lowercase words joined by `_`.\n"
            "- `pascal`: every word capitalized (first letter upper, rest lower) and concatenated. `camel`: first word lowercased, remaining words capitalized."
        ),
        "spec_pseudo": """MODULE: scule_case_converter
CONTRACT:
- Input: payload {op: "kebab"|"camel"|"snake"|"pascal", text: string}.
- Output: {out: converted_string}.
- Invariant: splits on `-`, `_`, `/`, `.` and camel/acronym transitions (`HTTPResponse` -> `["HTTP", "Response"]`).

PROCEDURE split_by_case(text):
  SCAN characters tracking splitter chars (`-`, `_`, `/`, `.`) and uppercase transitions.
  SPLIT before an uppercase letter following lowercase, OR before the last uppercase of an acronym run preceding lowercase.
  RETURN non-empty word list.

PROCEDURE run_case(payload):
  SET words = [lowercase(w) FOR w IN split_by_case(payload.text)].
  IF payload.op == "kebab": RETURN {out: join(words, "-")}.
  IF payload.op == "snake": RETURN {out: join(words, "_")}.
  IF payload.op == "pascal": RETURN {out: join([capitalize(w) FOR w IN words], "")}.
  RETURN {out: words[0] + join([capitalize(w) FOR w IN words[1:]], "") IF words ELSE ""}.

EDGE_CASES:
- Acronym boundary `HTTPResponseCode` splits into `http_response_code` in snake mode.
- Path separators `/` in `api/v2/rate_limit` act as word boundaries (`ApiV2RateLimit`).
""",
        "roundtrip_py": (
            "def _split(s):\n"
            "    splitters = set('-_/.')\n"
            "    parts, buff = [], ''\n"
            "    prev_up = None\n"
            "    for ch in s:\n"
            "        if ch in splitters:\n"
            "            if buff: parts.append(buff); buff = ''\n"
            "            prev_up = None; continue\n"
            "        is_up = None if ch.isdigit() else (ch != ch.lower())\n"
            "        if prev_up is False and is_up is True:\n"
            "            parts.append(buff); buff = ch; prev_up = is_up; continue\n"
            "        if prev_up is True and is_up is False and len(buff) > 1:\n"
            "            last = buff[-1]; parts.append(buff[:-1]); buff = last + ch; prev_up = is_up; continue\n"
            "        buff += ch; prev_up = is_up\n"
            "    if buff: parts.append(buff)\n"
            "    return parts\n"
            "def run_case(p):\n"
            "    ws = [w.lower() for w in _split(p['text'])]\n"
            "    op = p['op']\n"
            "    if op == 'kebab': return {'out': '-'.join(ws)}\n"
            "    if op == 'snake': return {'out': '_'.join(ws)}\n"
            "    if op == 'pascal': return {'out': ''.join(w.capitalize() for w in ws)}\n"
            "    return {'out': (ws[0] + ''.join(w.capitalize() for w in ws[1:])) if ws else ''}\n"
        ),
        "required_contract_terms": ["split_by_case", "kebab", "pascal", "snake"],
        "build_bridge_spec": lambda outs: {
            "prompt": (
                "Load `src://spec.pseudo`, read raw field identifiers from `/workspace/fields.json`, convert them into "
                "kebab-case and camelCase per `scule_case_converter`, write the normalized mapping to "
                "`/workspace/normalized_fields.json`, and return the mapping."
            ),
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {
                "files": {"/workspace/fields.json": json.dumps({"kebab": "helloWorldFooBar", "camel": "user_profile-id"})}
            },
            "visible_world": {"files": ["/workspace/fields.json"]},
            "calls": [
                ("fs.readText", {"path": "/workspace/fields.json"}),
                ("fs.writeText", {"path": "/workspace/normalized_fields.json", "data": json.dumps({"kebab": outs[0]["out"], "camel": outs[1]["out"]}, sort_keys=True)}),
            ],
            "expected_return": {"kebab": outs[0]["out"], "camel": outs[1]["out"]},
            "handover_after_idx": 0,
        },
    },

    # 11. isaacs/yallist (Train, single)
    {
        "idx": 11,
        "split": "train",
        "slug": "isaacs/yallist",
        "pkg_name": "yallist",
        "domain": "doubly-linked-list",
        "source_language": "js",
        "exec_mode": "single",
        "expected_lic": "ISC",
        "source_paths": ["src/index.ts"],
        "extra_checkout_paths": ["package.json"],
        "public_payloads": [
            {"init": [1, 2, 3], "ops": [["push", 4], ["unshift", 0], ["pop"], ["shift"], ["reverse"]]},
            {"init": ["a", "b", "c", "d"], "ops": [["slice", 1, 3]]},
        ],
        "private_payloads": [
            {"init": [10, 20, 30], "ops": [["push", 40, 50], ["shift"], ["pop"], ["reverse"]]},
            {"init": [], "ops": [["pop"], ["unshift", 7], ["push", 8]]},
        ],
        "native_probe": _node_probe(
            "import fs from 'node:fs';\n"
            "import { Yallist } from './src/index.mjs';\n"
            "const payloads = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
            "const out = payloads.map(p => {\n"
            "  let y = Yallist.create(p.init);\n"
            "  const popped = [];\n"
            "  for (const op of p.ops) {\n"
            "    if (op[0] === 'push') y.push(...op.slice(1));\n"
            "    else if (op[0] === 'unshift') y.unshift(...op.slice(1));\n"
            "    else if (op[0] === 'pop') { const v = y.pop(); popped.push(v === undefined ? null : v); }\n"
            "    else if (op[0] === 'shift') { const v = y.shift(); popped.push(v === undefined ? null : v); }\n"
            "    else if (op[0] === 'reverse') y.reverse();\n"
            "    else if (op[0] === 'slice') y = y.slice(op[1], op[2]);\n"
            "  }\n"
            "  return {array: y.toArray(), length: y.length, popped};\n"
            "});\n"
            "console.log(JSON.stringify(out));\n",
            is_esm=True,
            transpile_ts=("src/index.ts",),
        ),
        "behavioral_spec": (
            "Doubly-linked list container (`Yallist`) supporting `push`, `unshift`, `pop`, `shift`, in-place `reverse`, `slice(from, to)`, and `toArray`.\n"
            "- `pop`/`shift` on an empty list return `null` and leave length `0`.\n"
            "- Returns `{array, length, popped}` recording values returned by `pop`/`shift` operations and final list contents."
        ),
        "spec_pseudo": """MODULE: yallist_doubly_linked_list
CONTRACT:
- Input: payload {init: list, ops: list[op_tuple]}.
- Output: {array: final_list, length: int, popped: list[val_or_null]}.
- Invariant: `head`/`tail` pointers stay consistent across push, unshift, pop, shift, reverse, and slice.

PROCEDURE apply_op(items, popped, op):
  MATCH op[0]:
    CASE "push": APPEND op[1..] TO tail of items.
    CASE "unshift": PREPEND op[1..] (preserving argument order) TO head of items.
    CASE "pop": REMOVE and APPEND last element (or null if empty) TO popped.
    CASE "shift": REMOVE and APPEND first element (or null if empty) TO popped.
    CASE "reverse": REVERSE items in place.
    CASE "slice": REPLACE items with items[op[1] : op[2]].

PROCEDURE run_case(payload):
  SET items = copy(payload.init); SET popped = [].
  FOR each op IN payload.ops: CALL apply_op(items, popped, op).
  RETURN {array: items, length: len(items), popped: popped}.

EDGE_CASES:
- Popping or shifting an empty list records `null` without error.
- Multi-argument `push(40, 50)` appends elements in order.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    items = list(p['init'])\n"
            "    popped = []\n"
            "    for op in p['ops']:\n"
            "        k = op[0]\n"
            "        if k == 'push': items.extend(op[1:])\n"
            "        elif k == 'unshift': items = list(op[1:]) + items\n"
            "        elif k == 'pop': popped.append(items.pop() if items else None)\n"
            "        elif k == 'shift': popped.append(items.pop(0) if items else None)\n"
            "        elif k == 'reverse': items.reverse()\n"
            "        elif k == 'slice': items = items[op[1]:op[2]]\n"
            "    return {'array': items, 'length': len(items), 'popped': popped}\n"
        ),
        "required_contract_terms": ["apply_op", "unshift", "reverse", "popped"],
    },

    # 12. isaacs/balanced-match (Train, single)
    {
        "idx": 12,
        "split": "train",
        "slug": "isaacs/balanced-match",
        "pkg_name": "balanced-match",
        "domain": "balanced-delimiter-matcher",
        "source_language": "js",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["src/index.ts"],
        "extra_checkout_paths": ["package.json"],
        "public_payloads": [
            {"a": "{", "b": "}", "str": "pre{in{nested}out}post"},
            {"a": "<b>", "b": "</b>", "str": "hi <b>bold <b>deep</b> end</b> tail"},
        ],
        "private_payloads": [
            {"a": "(", "b": ")", "str": "unclosed (a (b)"},
            {"a": "[", "b": "]", "str": "x[1]y[2]z"},
        ],
        "native_probe": _node_probe(
            "import fs from 'node:fs';\n"
            "import { balanced } from './src/index.mjs';\n"
            "const payloads = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
            "const out = payloads.map(p => {\n"
            "  const r = balanced(p.a, p.b, p.str);\n"
            "  return r === undefined ? null : r;\n"
            "});\n"
            "console.log(JSON.stringify(out));\n",
            is_esm=True,
            transpile_ts=("src/index.ts",),
        ),
        "behavioral_spec": (
            "Match the first balanced pair of opening delimiter `a` and closing delimiter `b` inside string `str`, properly tracking nested occurrences.\n"
            "- Returns `{start, end, pre, body, post}` for the outermost matched balanced pair, or `null` if no balanced pair exists.\n"
            "- If an outer opener is unclosed, backtracks to the inner balanced pair if one exists."
        ),
        "spec_pseudo": """MODULE: balanced_delimiter_matcher
CONTRACT:
- Input: {a: open_delim, b: close_delim, str: text}.
- Output: {start, end, pre, body, post} OR null if unbalanced.

PROCEDURE find_range(a, b, s):
  SET ai = find(s, a); SET bi = find(s, b, ai + 1).
  IF ai < 0 OR bi < 0: RETURN null.
  IF a == b: RETURN [ai, bi].
  SET begs = []; SET left = len(s); SET right = -1; SET res = null; SET i = ai.
  WHILE i >= 0 AND res is null:
    IF i == ai: PUSH i TO begs; ai = find(s, a, i + 1).
    ELIF len(begs) == 1: res = [POP(begs), bi].
    ELSE:
      beg = POP(begs); IF beg < left: left = beg; right = bi.
      bi = find(s, b, i + 1).
    i = ai IF (ai >= 0 AND (bi < 0 OR ai < bi)) ELSE bi.
  IF res is null AND begs non-empty AND right >= 0: RETURN [left, right].
  RETURN res.

PROCEDURE run_case(payload):
  SET r = find_range(payload.a, payload.b, payload.str).
  IF r is null: RETURN null.
  RETURN {start: r[0], end: r[1], pre: s[:r[0]], body: s[r[0]+len(a):r[1]], post: s[r[1]+len(b):]}.

EDGE_CASES:
- Unclosed outer opener falls back to inner balanced pair; multi-char delimiters slice by full length.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    a, b, s = p['a'], p['b'], p['str']\n"
            "    ai = s.find(a)\n"
            "    bi = s.find(b, ai + 1) if ai >= 0 else -1\n"
            "    if ai < 0 or bi < 0: return None\n"
            "    if a == b:\n"
            "        st, en = ai, bi\n"
            "    else:\n"
            "        begs, left, right, res = [], len(s), -1, None\n"
            "        i = ai\n"
            "        while i >= 0 and res is None:\n"
            "            if i == ai:\n"
            "                begs.append(i)\n"
            "                ai = s.find(a, i + 1)\n"
            "            elif len(begs) == 1:\n"
            "                res = (begs.pop(), bi)\n"
            "            else:\n"
            "                beg = begs.pop()\n"
            "                if beg < left: left, right = beg, bi\n"
            "                bi = s.find(b, i + 1)\n"
            "            i = ai if (ai >= 0 and (bi < 0 or ai < bi)) else bi\n"
            "        if res is None:\n"
            "            if begs and right >= 0: res = (left, right)\n"
            "            else: return None\n"
            "        st, en = res\n"
            "    return {'start': st, 'end': en, 'pre': s[:st], 'body': s[st+len(a):en], 'post': s[en+len(b):]}\n"
        ),
        "required_contract_terms": ["find_range", "start", "body", "post"],
    },

    # 13. jridgewell/sourcemap-codec (Train, single)
    {
        "idx": 13,
        "split": "train",
        "slug": "jridgewell/sourcemap-codec",
        "pkg_name": "sourcemap-codec",
        "domain": "vlq-sourcemap-codec",
        "source_language": "js",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["src/sourcemap-codec.ts", "src/vlq.ts"],
        "extra_checkout_paths": ["package.json", "src/strings.ts", "src/scopes.ts"],
        "public_payloads": [
            {"op": "decode", "mappings": "AAAA;AACA,GAAG"},
            {"op": "encode", "decoded": [[[0, 0, 0, 0]], [[0, 0, 1, 0], [3, 0, 1, 3]]]},
        ],
        "private_payloads": [
            {"op": "decode", "mappings": "AAAA,IAAI,EAAE;AAEN"},
            {"op": "encode", "decoded": [[[0, 0, 0, 0], [4, 0, 0, 4]], [[0, 0, 2, 0]]]},
        ],
        "native_probe": _node_probe(
            "import fs from 'node:fs';\n"
            "import { decode, encode } from './src/sourcemap-codec.mjs';\n"
            "const payloads = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
            "const out = payloads.map(p => p.op === 'decode' ? {decoded: decode(p.mappings)} : {mappings: encode(p.decoded)});\n"
            "console.log(JSON.stringify(out));\n",
            is_esm=True,
            transpile_ts=("src/sourcemap-codec.ts", "src/vlq.ts", "src/strings.ts", "src/scopes.ts"),
        ),
        "behavioral_spec": (
            "Source Map v3 Base64-VLQ mappings codec (`encode` and `decode`).\n"
            "- Lines are separated by `;` and segments within a line by `,`.\n"
            "- Each segment holds 1, 4, or 5 signed integer fields delta-encoded as Base64-VLQ: `[genCol, srcIdx, origLine, origCol, nameIdx?]`. "
            "`genCol` resets to 0 on every new line; `srcIdx`, `origLine`, `origCol`, and `nameIdx` stay cumulative across lines.\n"
            "- Returns `{decoded: [...]}` for `op='decode'` or `{mappings: '...'}` for `op='encode'`."
        ),
        "spec_pseudo": """MODULE: sourcemap_vlq_codec
CONTRACT:
- Input: payload {op: "decode", mappings: string} OR {op: "encode", decoded: list[list[list[int]]]}.
- Output: {decoded: mappings_array} OR {mappings: vlq_string}.
- Invariant: generated column resets per line (`;`); source index, original line, original column, and name index are cumulative across lines.

PROCEDURE vlq_decode_int(chars, pos):
  SET result = 0; SET shift = 0.
  LOOP:
    SET digit = base64_index(chars[pos]); INCREMENT pos.
    SET cont = digit & 32; SET result |= (digit & 31) << shift; SET shift += 5.
    IF cont == 0: BREAK.
  SET neg = (result & 1) == 1; SET val = result >> 1.
  RETURN (-val IF neg ELSE val), pos.

PROCEDURE vlq_encode_int(val):
  SET u = ((-val) << 1) | 1 IF val < 0 ELSE (val << 1).
  SET out = "".
  LOOP:
    SET digit = u & 31; SET u >>= 5.
    IF u > 0: SET digit |= 32.
    APPEND BASE64[digit] TO out.
    IF u == 0: BREAK.
  RETURN out.

PROCEDURE run_case(payload):
  IF payload.op == "decode":
    SPLIT mappings on `;`; maintain cumulative src, origLine, origCol, nameIdx; reset genCol per line.
    FOR each line, decode comma-separated segments via vlq_decode_int and add deltas to state.
    RETURN {decoded: lines}.
  ELSE:
    Maintain cumulative src, origLine, origCol, nameIdx; reset genCol per line.
    ENCODE each field delta via vlq_encode_int, join segments with `,` and lines with `;`.
    RETURN {mappings: encoded_string}.

EDGE_CASES:
- Negative deltas set bit 0 in VLQ sign-magnitude encoding (`((-v)<<1)|1`).
- Empty lines between semicolons decode to `[]`.
""",
        "roundtrip_py": (
            "B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'\n"
            "B64_IDX = {c: i for i, c in enumerate(B64)}\n"
            "def _enc_int(v):\n"
            "    u = ((-v) << 1) | 1 if v < 0 else (v << 1)\n"
            "    out = []\n"
            "    while True:\n"
            "        d = u & 31; u >>= 5\n"
            "        if u: d |= 32\n"
            "        out.append(B64[d])\n"
            "        if not u: break\n"
            "    return ''.join(out)\n"
            "def _dec_seg(seg):\n"
            "    vals, i = [], 0\n"
            "    while i < len(seg):\n"
            "        res, sh = 0, 0\n"
            "        while True:\n"
            "            d = B64_IDX[seg[i]]; i += 1\n"
            "            res |= (d & 31) << sh; sh += 5\n"
            "            if not (d & 32): break\n"
            "        vals.append(-(res >> 1) if (res & 1) else (res >> 1))\n"
            "    return vals\n"
            "def run_case(p):\n"
            "    if p['op'] == 'decode':\n"
            "        src = oline = ocol = name = 0\n"
            "        lines = []\n"
            "        for ln in p['mappings'].split(';'):\n"
            "            gcol = 0; row = []\n"
            "            if ln:\n"
            "                for seg in ln.split(','):\n"
            "                    ds = _dec_seg(seg)\n"
            "                    gcol += ds[0]\n"
            "                    item = [gcol]\n"
            "                    if len(ds) >= 4:\n"
            "                        src += ds[1]; oline += ds[2]; ocol += ds[3]\n"
            "                        item.extend([src, oline, ocol])\n"
            "                        if len(ds) >= 5:\n"
            "                            name += ds[4]; item.append(name)\n"
            "                    row.append(item)\n"
            "            lines.append(row)\n"
            "        return {'decoded': lines}\n"
            "    src = oline = ocol = name = 0\n"
            "    out_lines = []\n"
            "    for row in p['decoded']:\n"
            "        gcol = 0; segs = []\n"
            "        for item in row:\n"
            "            parts = [_enc_int(item[0] - gcol)]; gcol = item[0]\n"
            "            if len(item) >= 4:\n"
            "                parts.append(_enc_int(item[1] - src)); src = item[1]\n"
            "                parts.append(_enc_int(item[2] - oline)); oline = item[2]\n"
            "                parts.append(_enc_int(item[3] - ocol)); ocol = item[3]\n"
            "                if len(item) >= 5:\n"
            "                    parts.append(_enc_int(item[4] - name)); name = item[4]\n"
            "            segs.append(''.join(parts))\n"
            "        out_lines.append(','.join(segs))\n"
            "    return {'mappings': ';'.join(out_lines)}\n"
        ),
        "required_contract_terms": ["vlq_decode_int", "vlq_encode_int", "mappings", "decoded"],
    },

    # 14. unjs/cookie-es (Train, bridge — HTTP Cookie header session flow)
    {
        "idx": 14,
        "split": "train",
        "slug": "unjs/cookie-es",
        "pkg_name": "cookie-es",
        "domain": "http-cookie-codec",
        "source_language": "js",
        "exec_mode": "bridge",
        "expected_lic": "MIT",
        "source_paths": ["src/cookie/parse.ts", "src/cookie/serialize.ts", "src/_utils.ts"],
        "extra_checkout_paths": ["package.json", "src/cookie/types.ts"],
        "public_payloads": [
            {"op": "parse", "header": "sid=abc123; theme=dark; msg=hello%20world"},
            {"op": "serialize", "name": "session", "value": "tok_42", "options": {"httpOnly": True, "path": "/", "maxAge": 3600, "sameSite": "lax"}},
        ],
        "private_payloads": [
            {"op": "parse", "header": "a=1; a=2; quoted=\"val\""},
            {"op": "serialize", "name": "pref", "value": "en US", "options": {"secure": True, "path": "/app"}},
        ],
        "native_probe": _node_probe(
            "import fs from 'node:fs';\n"
            "import { parse } from './src/cookie/parse.mjs';\n"
            "import { serialize } from './src/cookie/serialize.mjs';\n"
            "const payloads = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
            "const out = payloads.map(p => p.op === 'parse' ? {cookies: {...parse(p.header)}} : {setCookie: serialize(p.name, p.value, p.options || {})});\n"
            "console.log(JSON.stringify(out));\n",
            is_esm=True,
            transpile_ts=("src/_utils.ts", "src/cookie/types.ts", "src/cookie/parse.ts", "src/cookie/serialize.ts"),
        ),
        "behavioral_spec": (
            "RFC 6265 HTTP Cookie header parser (`parse`) and `Set-Cookie` serializer (`serialize`).\n"
            "- `parse(header)`: splits on `;`, keeps first occurrence of duplicate cookie names, preserves literal quotes, and URL-decodes values.\n"
            "- `serialize(name, value, options)`: URL-encodes value and appends formatted attributes in order (`Max-Age`, `Path`, `HttpOnly`, `Secure`, `SameSite=Lax|Strict|None`)."
        ),
        "spec_pseudo": """MODULE: cookie_es_http_codec
CONTRACT:
- Input: payload {op: "parse", header: string} OR {op: "serialize", name: string, value: string, options: map}.
- Output: {cookies: map[string, string]} OR {setCookie: header_string}.
- Invariant: first occurrence wins for duplicate cookie keys on parse; values are percent-decoded on parse (preserving literal quotes) and percent-encoded on serialize.

PROCEDURE parse_cookies(header):
  SET out = {}.
  FOR each segment IN split(header, ';'):
    FIND first `=` in segment; IF missing: CONTINUE.
    SET k = trim(segment[:eq]); SET v = trim(segment[eq+1:]).
    IF k == "" OR k in out: CONTINUE.
    SET out[k] = url_decode(v).
  RETURN out.

PROCEDURE serialize_cookie(name, value, opts):
  SET str = name + "=" + url_encode(value).
  IF opts.maxAge is set: APPEND "; Max-Age=" + int(opts.maxAge).
  IF opts.path is set: APPEND "; Path=" + opts.path.
  IF opts.httpOnly is true: APPEND "; HttpOnly".
  IF opts.secure is true: APPEND "; Secure".
  IF opts.sameSite is set: APPEND "; SameSite=" + capitalize_same_site(opts.sameSite).
  RETURN str.

PROCEDURE run_case(payload):
  IF payload.op == "parse": RETURN {cookies: parse_cookies(payload.header)}.
  RETURN {setCookie: serialize_cookie(payload.name, payload.value, payload.options)}.

EDGE_CASES:
- Duplicate cookie name `a=1; a=2` keeps `a: "1"`.
- Spaces in values percent-encode to `%20`.
""",
        "roundtrip_py": (
            "from urllib.parse import quote, unquote\n"
            "def run_case(p):\n"
            "    if p['op'] == 'parse':\n"
            "        out = {}\n"
            "        for seg in p['header'].split(';'):\n"
            "            if '=' not in seg: continue\n"
            "            k, v = seg.split('=', 1)\n"
            "            k, v = k.strip(), v.strip()\n"
            "            if not k or k in out: continue\n"
            "            out[k] = unquote(v)\n"
            "        return {'cookies': out}\n"
            "    opts = p.get('options') or {}\n"
            "    s = f\"{p['name']}={quote(str(p['value']), safe='!#$%&()*+-./:<=>?@[]^_`{|}~')}\"\n"
            "    if 'maxAge' in opts and opts['maxAge'] is not None: s += f\"; Max-Age={int(opts['maxAge'])}\"\n"
            "    if opts.get('domain'): s += f\"; Domain={opts['domain']}\"\n"
            "    if opts.get('path'): s += f\"; Path={opts['path']}\"\n"
            "    if opts.get('httpOnly'): s += '; HttpOnly'\n"
            "    if opts.get('secure'): s += '; Secure'\n"
            "    if opts.get('sameSite'):\n"
            "        ss = str(opts['sameSite']).lower()\n"
            "        s += '; SameSite=' + {'lax': 'Lax', 'strict': 'Strict', 'none': 'None'}.get(ss, opts['sameSite'])\n"
            "    return {'setCookie': s}\n"
        ),
        "required_contract_terms": ["parse_cookies", "serialize_cookie", "HttpOnly", "SameSite"],
        "build_bridge_spec": lambda outs: {
            "prompt": (
                "Load `src://spec.pseudo`, fetch session profile from `https://auth.local/me` via `http.request`, "
                "parse its Cookie header and serialize the refreshed `Set-Cookie` header per `cookie_es_http_codec`, "
                "write the serialized header to `/workspace/set_cookie.txt`, and return the parsed cookies and header."
            ),
            "declared_tools": ["http.request", "fs.writeText"],
            "initial_world": {
                "files": {},
                "http": {
                    "GET https://auth.local/me": {
                        "status": 200,
                        "headers": {"content-type": "application/json"},
                        "body": json.dumps({"cookie_header": "sid=abc123; theme=dark; msg=hello%20world"}),
                    }
                },
            },
            "visible_world": {"http": ["GET https://auth.local/me"]},
            "calls": [
                ("http.request", {"method": "GET", "url": "https://auth.local/me"}),
                ("fs.writeText", {"path": "/workspace/set_cookie.txt", "data": outs[1]["setCookie"]}),
            ],
            "expected_return": {"cookies": outs[0]["cookies"], "setCookie": outs[1]["setCookie"]},
            "handover_after_idx": 0,
        },
    },

    # 15. jridgewell/resolve-uri (Held-Out, single)
    {
        "idx": 15,
        "split": "dev",
        "slug": "jridgewell/resolve-uri",
        "pkg_name": "resolve-uri",
        "domain": "rfc3986-uri-resolver",
        "source_language": "js",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["src/resolve-uri.ts"],
        "extra_checkout_paths": ["package.json"],
        "public_payloads": [
            {"input": "../lib/util.js", "base": "https://example.com/app/src/index.js"},
            {"input": "/static/logo.svg", "base": "https://example.com/app/src/index.js"},
        ],
        "private_payloads": [
            {"input": "sub/./a/../b.js?v=1#top", "base": "https://cdn.test/pkg/main.js"},
            {"input": "https://other.io/x.js", "base": "https://example.com/a/b.js"},
        ],
        "native_probe": _node_probe(
            "import fs from 'node:fs';\n"
            "import resolve from './src/resolve-uri.mjs';\n"
            "const payloads = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
            "const out = payloads.map(p => ({resolved: resolve(p.input, p.base)}));\n"
            "console.log(JSON.stringify(out));\n",
            is_esm=True,
            transpile_ts=("src/resolve-uri.ts",),
        ),
        "behavioral_spec": (
            "RFC 3986 relative URI resolver (`resolve(input, base)`).\n"
            "- If `input` is an absolute URL with a scheme, normalizes dot segments in its path and returns it directly.\n"
            "- If `input` starts with `/`, resolves against `base`'s scheme and authority.\n"
            "- Otherwise merges `input` against the directory of `base`, collapses `.` and `..` path segments, and preserves query and fragment."
        ),
        "spec_pseudo": """MODULE: resolve_uri_rfc3986
CONTRACT:
- Input: payload {input: uri_string, base: base_uri_string}.
- Output: {resolved: normalized_absolute_uri}.
- Invariant: dot segments (`.` and `..`) are collapsed without escaping above root; query and fragment come from `input`.

PROCEDURE normalize_path(path):
  SPLIT path on `/`; SET stack = [].
  FOR each seg IN segments:
    IF seg == "" OR seg == ".": CONTINUE.
    IF seg == "..": POP from stack IF stack non-empty.
    ELSE: PUSH seg TO stack.
  RETURN "/" + join(stack, "/").

PROCEDURE run_case(payload):
  IF payload.input has explicit `scheme://`:
    SPLIT origin, path, query_frag; RETURN origin + normalize_path(path) + query_frag.
  PARSE base into origin (`scheme://authority`) and base_path.
  SPLIT payload.input into rel_path and query_frag (`?...` / `#...`).
  IF rel_path starts with `/`:
    SET combined = rel_path.
  ELSE:
    SET base_dir = base_path up to last `/` inclusive.
    SET combined = base_dir + rel_path.
  RETURN {resolved: origin + normalize_path(combined) + query_frag}.

EDGE_CASES:
- `../lib/util.js` against `/app/src/index.js` resolves to `/app/lib/util.js`.
- Leading `/` discards `base`'s path while keeping scheme and host.
- Absolute `input` overrides `base` completely.
""",
        "roundtrip_py": (
            "from urllib.parse import urljoin\n"
            "def run_case(p):\n"
            "    return {'resolved': urljoin(p['base'], p['input'])}\n"
        ),
        "required_contract_terms": ["normalize_path", "resolved", "origin", "dot"],
    },

    # 16. unjs/destr (Held-Out, bridge — FS/SQLite safe JSON payload ingestion)
    {
        "idx": 16,
        "split": "dev",
        "slug": "unjs/destr",
        "pkg_name": "destr",
        "domain": "safe-json-deserializer",
        "source_language": "js",
        "exec_mode": "bridge",
        "expected_lic": "MIT",
        "source_paths": ["src/index.ts"],
        "extra_checkout_paths": ["package.json"],
        "public_payloads": [
            {"raw": "{\"port\":8080,\"enabled\":true}"},
            {"raw": "true"},
        ],
        "private_payloads": [
            {"raw": "null"},
            {"raw": "plain_text_value"},
        ],
        "native_probe": _node_probe(
            "import fs from 'node:fs';\n"
            "import { destr } from './src/index.mjs';\n"
            "const payloads = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
            "const out = payloads.map(p => ({value: destr(p.raw)}));\n"
            "console.log(JSON.stringify(out));\n",
            is_esm=True,
            transpile_ts=("src/index.ts",),
        ),
        "behavioral_spec": (
            "Fast, prototype-pollution-safe JSON and primitive deserializer (`destr`).\n"
            "- Recognizes literal primitives (`true`, `false`, `null`) case-insensitively after trimming.\n"
            "- Parses JSON objects, arrays, numbers, and quoted strings safely (stripping `__proto__`/`constructor` keys); "
            "if parsing fails or input is a bare unquoted non-JSON string, falls back to returning the original string verbatim."
        ),
        "spec_pseudo": """MODULE: destr_safe_deserializer
CONTRACT:
- Input: payload {raw: string}.
- Output: {value: deserialized_json_or_original_string}.
- Invariant: never throws on invalid JSON; prototype-polluting keys (`__proto__`, `constructor`) are stripped; bare strings return verbatim.

PROCEDURE safe_deserialize(raw):
  SET trimmed = trim(raw); SET low = lowercase(trimmed).
  IF low == "true": RETURN true.
  IF low == "false": RETURN false.
  IF low == "null": RETURN null.
  IF trimmed starts with `{`, `[`, `"`, or looks numeric:
    TRY JSON.parse(trimmed) stripping `__proto__` and `constructor` keys; RETURN parsed.
    ON error: RETURN raw.
  RETURN raw.

PROCEDURE run_case(payload):
  RETURN {value: safe_deserialize(payload.raw)}.

EDGE_CASES:
- Bare string `"plain_text_value"` falls back untouched without throwing.
- `"null"` returns JSON `null`; `"true"` returns boolean `true`.
""",
        "roundtrip_py": (
            "import json\n"
            "def _strip_proto(v):\n"
            "    if isinstance(v, dict):\n"
            "        return {k: _strip_proto(val) for k, val in v.items() if k not in ('__proto__', 'constructor')}\n"
            "    if isinstance(v, list): return [_strip_proto(x) for x in v]\n"
            "    return v\n"
            "def run_case(p):\n"
            "    raw = p['raw']\n"
            "    if not isinstance(raw, str): return {'value': raw}\n"
            "    t = raw.strip(); low = t.lower()\n"
            "    if low == 'true': return {'value': True}\n"
            "    if low == 'false': return {'value': False}\n"
            "    if low == 'null': return {'value': None}\n"
            "    try:\n"
            "        return {'value': _strip_proto(json.loads(t))}\n"
            "    except Exception:\n"
            "        return {'value': raw}\n"
        ),
        "required_contract_terms": ["safe_deserialize", "__proto__", "verbatim", "null"],
        "build_bridge_spec": lambda outs: {
            "prompt": (
                "Load `src://spec.pseudo`, read two raw config values from `/workspace/val1.txt` and `/workspace/val2.txt`, "
                "safely deserialize them per `destr_safe_deserializer`, insert normalized JSON into SQLite table `settings(k, v_json)`, "
                "and return the deserialized map."
            ),
            "declared_tools": ["fs.readText", "db.exec"],
            "initial_world": {
                "files": {
                    "/workspace/val1.txt": "{\"port\":8080,\"enabled\":true}",
                    "/workspace/val2.txt": "plain_text_value",
                },
                "sqlite": {"schema": "CREATE TABLE settings (k TEXT PRIMARY KEY, v_json TEXT NOT NULL);"},
            },
            "visible_world": {"files": ["/workspace/val1.txt", "/workspace/val2.txt"], "tables": ["settings"]},
            "calls": [
                ("fs.readText", {"path": "/workspace/val1.txt"}),
                ("db.exec", {"sql": "INSERT INTO settings(k, v_json) VALUES (?, ?)", "params": ["server", json.dumps(outs[0]["value"], sort_keys=True)]}),
                ("fs.readText", {"path": "/workspace/val2.txt"}),
                ("db.exec", {"sql": "INSERT INTO settings(k, v_json) VALUES (?, ?)", "params": ["label", json.dumps(outs[3]["value"])]}),
            ],
            "expected_return": {"server": outs[0]["value"], "label": outs[3]["value"]},
            "handover_after_idx": 1,
        },
    },
]


# ===========================================================================
# GO PACKAGES (17–24: 6 Train [4 single + 2 bridge], 2 Dev [1 single + 1 bridge])
# ===========================================================================

GO_PACKAGES: list[dict[str, Any]] = [
    # 17. tidwall/lru (Train, single)
    {
        "idx": 17,
        "split": "train",
        "slug": "tidwall/lru",
        "pkg_name": "tidwall-lru",
        "domain": "lru-cache-eviction",
        "source_language": "go",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["cache.go"],
        "public_payloads": [
            {"cap": 2, "ops": [["set", "a", 1], ["set", "b", 2], ["get", "a"], ["set", "c", 3], ["get", "b"], ["get", "a"]]},
            {"cap": 3, "ops": [["set", "x", 10], ["set", "y", 20], ["del", "x"], ["len"]]},
        ],
        "private_payloads": [
            {"cap": 2, "ops": [["set", "k1", 1], ["set", "k2", 2], ["set", "k1", 9], ["set", "k3", 3], ["get", "k2"], ["get", "k1"]]},
            {"cap": 1, "ops": [["set", "only", 5], ["set", "next", 6], ["get", "only"], ["get", "next"]]},
        ],
        "native_probe": _go_probe(
            'package main\n'
            'import ("encoding/json"; "fmt"; "os"; lru "w17probe")\n'
            'type Payload struct { Cap int `json:"cap"`; Ops [][]any `json:"ops"` }\n'
            'func main() {\n'
            '  var ps []Payload; _ = json.NewDecoder(os.Stdin).Decode(&ps)\n'
            '  out := make([]map[string]any, 0, len(ps))\n'
            '  for _, p := range ps {\n'
            '    evicted := []string{}\n'
            '    c := lru.New(p.Cap, func(k string, v any) { evicted = append(evicted, k) })\n'
            '    res := []any{}\n'
            '    for _, op := range p.Ops {\n'
            '      switch op[0].(string) {\n'
            '      case "set": c.Set(op[1].(string), int(op[2].(float64)))\n'
            '      case "get":\n'
            '        res = append(res, c.Get(op[1].(string)))\n'
            '      case "del":\n'
            '        existed := c.Get(op[1].(string)) != nil\n'
            '        c.Delete(op[1].(string))\n'
            '        res = append(res, existed)\n'
            '      case "len": res = append(res, c.Len())\n'
            '      }\n'
            '    }\n'
            '    out = append(out, map[string]any{"results": res, "evicted": evicted, "len": c.Len()})\n'
            '  }\n'
            '  b, _ := json.Marshal(out); fmt.Println(string(b))\n'
            '}\n'
        ),
        "behavioral_spec": (
            "Strict O(1) doubly-linked LRU cache (`tidwall/lru`) with capacity `cap` and eviction callback.\n"
            "- `set(k, v)`: inserts or updates `k` and moves it to most-recently-used head; if length exceeds `cap`, evicts the least-recently-used tail key and records it in `evicted`.\n"
            "- `get(k)`: if present, promotes `k` to head and returns its value; otherwise returns `null`.\n"
            "- `del(k)`: removes `k` (without triggering eviction callback) and returns whether it existed. `len`: returns current entry count."
        ),
        "spec_pseudo": """MODULE: tidwall_lru_cache
CONTRACT:
- Input: payload {cap: int >= 1, ops: list[op_tuple]}.
- Output: {results: list, evicted: list[key], len: int}.
- Invariant: cache length never exceeds `cap`; `get` and `set` both refresh recency; explicit `del` does not fire eviction callback.

PROCEDURE lru_set(order, store, evicted, cap, key, val):
  IF key in store:
    REMOVE key from order; APPEND key to MRU end; SET store[key] = val; RETURN.
  APPEND key to MRU end; SET store[key] = val.
  IF len(order) > cap:
    SET victim = POP_FRONT(order); DELETE store[victim]; APPEND victim TO evicted.

PROCEDURE run_case(payload):
  SET order = []; SET store = {}; SET evicted = []; SET results = [].
  FOR each op IN payload.ops:
    IF op[0] == "set": CALL lru_set(order, store, evicted, payload.cap, op[1], op[2]).
    ELIF op[0] == "get":
      IF op[1] in store:
        REMOVE op[1] from order; APPEND op[1] to MRU end; APPEND store[op[1]] TO results.
      ELSE: APPEND null TO results.
    ELIF op[0] == "del":
      IF op[1] in store: REMOVE op[1] from order; DELETE store[op[1]]; APPEND true TO results.
      ELSE: APPEND false TO results.
    ELIF op[0] == "len": APPEND len(store) TO results.
  RETURN {results: results, evicted: evicted, len: len(store)}.

EDGE_CASES:
- Updating an existing key refreshes its recency so the other entry becomes the LRU eviction victim.
- Capacity 1 evicts the sole existing key on every distinct `set`.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    cap = p['cap']\n"
            "    order, store, evicted, res = [], {}, [], []\n"
            "    for op in p['ops']:\n"
            "        k = op[0]\n"
            "        if k == 'set':\n"
            "            key, val = op[1], op[2]\n"
            "            if key in store:\n"
            "                order.remove(key); order.append(key); store[key] = val\n"
            "            else:\n"
            "                order.append(key); store[key] = val\n"
            "                if len(order) > cap:\n"
            "                    v = order.pop(0); del store[v]; evicted.append(v)\n"
            "        elif k == 'get':\n"
            "            key = op[1]\n"
            "            if key in store:\n"
            "                order.remove(key); order.append(key); res.append(store[key])\n"
            "            else: res.append(None)\n"
            "        elif k == 'del':\n"
            "            key = op[1]\n"
            "            if key in store:\n"
            "                order.remove(key); del store[key]; res.append(True)\n"
            "            else: res.append(False)\n"
            "        elif k == 'len':\n"
            "            res.append(len(store))\n"
            "    return {'results': res, 'evicted': evicted, 'len': len(store)}\n"
        ),
        "required_contract_terms": ["lru_set", "evicted", "MRU", "cap"],
    },

    # 18. tidwall/resp (Train, bridge — Redis RESP protocol AOF stream file I/O)
    {
        "idx": 18,
        "split": "train",
        "slug": "tidwall/resp",
        "pkg_name": "tidwall-resp",
        "domain": "redis-resp-protocol-codec",
        "source_language": "go",
        "exec_mode": "bridge",
        "expected_lic": "MIT",
        "source_paths": ["resp.go"],
        "extra_checkout_paths": ["go.mod", "aof.go", "server.go", "doc.go"],
        "public_payloads": [
            {"raw": "*2\r\n$3\r\nGET\r\n$4\r\nuser\r\n"},
            {"raw": "+PONG\r\n"},
        ],
        "private_payloads": [
            {"raw": ":42\r\n"},
            {"raw": "*3\r\n$3\r\nSET\r\n$3\r\nkey\r\n$5\r\nvalue\r\n"},
        ],
        "native_probe": _go_probe(
            'package main\n'
            'import ("bytes"; "encoding/json"; "fmt"; "os"; "github.com/tidwall/resp")\n'
            'type Payload struct { Raw string `json:"raw"` }\n'
            'func main() {\n'
            '  var ps []Payload; _ = json.NewDecoder(os.Stdin).Decode(&ps)\n'
            '  out := make([]map[string]any, 0, len(ps))\n'
            '  for _, p := range ps {\n'
            '    rd := resp.NewReader(bytes.NewBufferString(p.Raw))\n'
            '    v, _, err := rd.ReadValue()\n'
            '    if err != nil { panic(err) }\n'
            '    rec := map[string]any{"type": v.Type().String()}\n'
            '    switch v.Type() {\n'
            '    case resp.Array:\n'
            '      arr := []string{}\n'
            '      for _, el := range v.Array() { arr = append(arr, el.String()) }\n'
            '      rec["value"] = arr\n'
            '    case resp.Integer: rec["value"] = v.Integer()\n'
            '    default: rec["value"] = v.String()\n'
            '    }\n'
            '    out = append(out, rec)\n'
            '  }\n'
            '  b, _ := json.Marshal(out); fmt.Println(string(b))\n'
            '}\n'
        ),
        "behavioral_spec": (
            "Redis Serialization Protocol (RESP) frame decoder (`tidwall/resp`).\n"
            "- Decodes `+` SimpleString, `-` Error, `:` Integer, `$` BulkString (`$<len>\\r\\n<bytes>\\r\\n`), and `*` Array (`*<count>\\r\\n...`).\n"
            "- Returns `{type: \"SimpleString\"|\"Integer\"|\"BulkString\"|\"Array\", value: decoded_value}`."
        ),
        "spec_pseudo": """MODULE: tidwall_resp_decoder
CONTRACT:
- Input: payload {raw: resp_wire_frame}.
- Output: {type: resp_type_name, value: string_int_or_list}.
- Invariant: every RESP header line terminates with `\\r\\n`; bulk strings read exact byte length followed by `\\r\\n`.

PROCEDURE decode_frame(raw, pos):
  SET prefix = raw[pos]; FIND next `\\r\\n` at nl; SET header = raw[pos+1:nl]; SET pos = nl + 2.
  IF prefix == '+': RETURN {type: "SimpleString", value: header}, pos.
  IF prefix == '-': RETURN {type: "Error", value: header}, pos.
  IF prefix == ':': RETURN {type: "Integer", value: int(header)}, pos.
  IF prefix == '$':
    SET n = int(header); SET body = raw[pos:pos+n]; RETURN {type: "BulkString", value: body}, pos + n + 2.
  IF prefix == '*':
    SET count = int(header); SET items = [].
    FOR i IN 0..count-1:
      SET elem, pos = decode_frame(raw, pos); APPEND elem.value TO items.
    RETURN {type: "Array", value: items}, pos.

PROCEDURE run_case(payload):
  SET frame, _ = decode_frame(payload.raw, 0).
  RETURN frame.

EDGE_CASES:
- Array of bulk strings `*2\\r\\n$3\\r\\nGET\\r\\n$4\\r\\nuser\\r\\n` decodes to `{type: "Array", value: ["GET", "user"]}`.
- Integer frame `:42\\r\\n` returns numeric 42, not string `"42"`.
""",
        "roundtrip_py": (
            "def _dec(raw, pos=0):\n"
            "    pref = raw[pos]\n"
            "    nl = raw.index('\\r\\n', pos)\n"
            "    hdr = raw[pos+1:nl]; pos = nl + 2\n"
            "    if pref == '+': return {'type': 'SimpleString', 'value': hdr}, pos\n"
            "    if pref == '-': return {'type': 'Error', 'value': hdr}, pos\n"
            "    if pref == ':': return {'type': 'Integer', 'value': int(hdr)}, pos\n"
            "    if pref == '$':\n"
            "        n = int(hdr); body = raw[pos:pos+n]; return {'type': 'BulkString', 'value': body}, pos + n + 2\n"
            "    if pref == '*':\n"
            "        cnt = int(hdr); arr = []\n"
            "        for _ in range(cnt):\n"
            "            el, pos = _dec(raw, pos); arr.append(el['value'])\n"
            "        return {'type': 'Array', 'value': arr}, pos\n"
            "    raise ValueError(pref)\n"
            "def run_case(p):\n"
            "    return _dec(p['raw'])[0]\n"
        ),
        "required_contract_terms": ["decode_frame", "BulkString", "SimpleString", "Integer"],
        "build_bridge_spec": lambda outs: {
            "prompt": (
                "Load `src://spec.pseudo`, read two Redis RESP frames from `/workspace/cmd1.resp` and `/workspace/cmd2.resp`, "
                "decode both per `tidwall_resp_decoder`, write the decoded command log JSON to `/workspace/decoded.json`, "
                "and return the decoded frames."
            ),
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {
                "files": {
                    "/workspace/cmd1.resp": "*2\r\n$3\r\nGET\r\n$4\r\nuser\r\n",
                    "/workspace/cmd2.resp": "*3\r\n$3\r\nSET\r\n$3\r\nkey\r\n$5\r\nvalue\r\n",
                }
            },
            "visible_world": {"files": ["/workspace/cmd1.resp", "/workspace/cmd2.resp"]},
            "calls": [
                ("fs.readText", {"path": "/workspace/cmd1.resp"}),
                ("fs.readText", {"path": "/workspace/cmd2.resp"}),
                ("fs.writeText", {"path": "/workspace/decoded.json", "data": json.dumps([outs[0], outs[3]], sort_keys=True)}),
            ],
            "expected_return": {"frames": [outs[0], outs[3]]},
            "handover_after_idx": 1,
        },
    },

    # 19. gorhill/cronexpr (Train, single)
    {
        "idx": 19,
        "split": "train",
        "slug": "gorhill/cronexpr",
        "pkg_name": "cronexpr",
        "domain": "cron-schedule-engine",
        "source_language": "go",
        "exec_mode": "single",
        "expected_lic": "Apache-2.0",
        "source_paths": ["cronexpr.go", "cronexpr_next.go", "cronexpr_parse.go"],
        "public_payloads": [
            {"expr": "*/15 * * * *", "from": "2026-01-10T10:07:00Z"},
            {"expr": "30 14 * * *", "from": "2026-01-10T15:00:00Z"},
        ],
        "private_payloads": [
            {"expr": "0 9 1 * *", "from": "2026-01-15T08:00:00Z"},
            {"expr": "5 0 * * 1", "from": "2026-01-10T12:00:00Z"},
        ],
        "native_probe": _go_probe(
            'package main\n'
            'import ("encoding/json"; "fmt"; "os"; "time"; "w17probe")\n'
            'type Payload struct { Expr string `json:"expr"`; From string `json:"from"` }\n'
            'func main() {\n'
            '  var ps []Payload; _ = json.NewDecoder(os.Stdin).Decode(&ps)\n'
            '  out := make([]map[string]any, 0, len(ps))\n'
            '  for _, p := range ps {\n'
            '    e := cronexpr.MustParse(p.Expr)\n'
            '    t, _ := time.Parse(time.RFC3339, p.From)\n'
            '    nxt := e.Next(t).UTC().Format(time.RFC3339)\n'
            '    out = append(out, map[string]any{"next": nxt})\n'
            '  }\n'
            '  b, _ := json.Marshal(out); fmt.Println(string(b))\n'
            '}\n'
        ),
        "behavioral_spec": (
            "Standard 5-field cron expression parser and next-fire UTC timestamp calculator (`minute hour dom month dow`).\n"
            "- Supports `*`, exact integers, and step intervals `*/n`; weekday `0` is Sunday through `6` Saturday (Monday is `1`).\n"
            "- `Next(from)` finds the earliest UTC timestamp strictly after `from` (with second=0) satisfying all 5 fields and formats it in RFC3339 (`YYYY-MM-DDTHH:MM:00Z`)."
        ),
        "spec_pseudo": """MODULE: cronexpr_scheduler
CONTRACT:
- Input: payload {expr: five_field_cron, from: rfc3339_utc_timestamp}.
- Output: {next: rfc3339_utc_timestamp}.
- Invariant: `next` is strictly greater than `from`, aligned to second 0, matching minute/hour/dom/month/dow.

PROCEDURE expand_field(tok, lo, hi):
  IF tok == "*": RETURN set(lo..hi).
  IF tok starts with "*/": SET step = int(tok[2:]); RETURN set(lo, lo+step, ... <= hi).
  RETURN set([int(tok)]).

PROCEDURE next_fire(expr, from_ts):
  SPLIT expr into (min_f, hr_f, dom_f, mon_f, dow_f) and expand each over valid bounds.
  SET t = truncate_to_minute(from_ts) + 1 minute.
  WHILE t does not match (min, hr, dom, mon, dow):
    ADVANCE t by 1 day if date fields mismatch (resetting hour/min to 00:00), else by 1 hour if hour mismatches (resetting min to 00), else by 1 minute.
  RETURN format_rfc3339_utc(t).

PROCEDURE run_case(payload):
  RETURN {next: next_fire(payload.expr, payload.from)}.

EDGE_CASES:
- If `from` is already past today's scheduled hour (`30 14 * * *` at `15:00`), advances to the next calendar day.
- Day-of-week `1` corresponds to Monday (Sunday=0 .. Saturday=6).
""",
        "roundtrip_py": (
            "from datetime import datetime, timedelta, timezone\n"
            "def _exp(tok, lo, hi):\n"
            "    if tok == '*': return set(range(lo, hi + 1))\n"
            "    if tok.startswith('*/'): return set(range(lo, hi + 1, int(tok[2:])))\n"
            "    return {int(tok)}\n"
            "def run_case(p):\n"
            "    fs = p['expr'].split()\n"
            "    mins, hrs, doms, mons, dows = _exp(fs[0],0,59), _exp(fs[1],0,23), _exp(fs[2],1,31), _exp(fs[3],1,12), _exp(fs[4],0,6)\n"
            "    t = datetime.strptime(p['from'], '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)\n"
            "    t = t.replace(second=0) + timedelta(minutes=1)\n"
            "    while True:\n"
            "        dow = (t.weekday() + 1) % 7\n"
            "        if t.month not in mons or t.day not in doms or dow not in dows:\n"
            "            t = (t + timedelta(days=1)).replace(hour=0, minute=0)\n"
            "            continue\n"
            "        if t.hour not in hrs:\n"
            "            t = (t + timedelta(hours=1)).replace(minute=0)\n"
            "            continue\n"
            "        if t.minute not in mins:\n"
            "            t = t + timedelta(minutes=1)\n"
            "            continue\n"
            "        return {'next': t.strftime('%Y-%m-%dT%H:%M:%SZ')}\n"
        ),
        "required_contract_terms": ["expand_field", "next_fire", "RFC3339", "dow"],
    },

    # 20. valyala/fastrand (Train, single)
    {
        "idx": 20,
        "split": "train",
        "slug": "valyala/fastrand",
        "pkg_name": "fastrand",
        "domain": "xorshift32-prng",
        "source_language": "go",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["fastrand.go"],
        "extra_checkout_paths": ["go.mod"],
        "public_payloads": [
            {"seed": 1, "count": 4, "bound": 0},
            {"seed": 42, "count": 4, "bound": 100},
        ],
        "private_payloads": [
            {"seed": 123456789, "count": 3, "bound": 0},
            {"seed": 999, "count": 5, "bound": 16},
        ],
        "native_probe": _go_probe(
            'package main\n'
            'import ("encoding/json"; "fmt"; "os"; "github.com/valyala/fastrand")\n'
            'type Payload struct { Seed uint32 `json:"seed"`; Count int `json:"count"`; Bound uint32 `json:"bound"` }\n'
            'func main() {\n'
            '  var ps []Payload; _ = json.NewDecoder(os.Stdin).Decode(&ps)\n'
            '  out := make([]map[string]any, 0, len(ps))\n'
            '  for _, p := range ps {\n'
            '    var r fastrand.RNG\n'
            '    r.Seed(p.Seed)\n'
            '    vals := make([]uint32, 0, p.Count)\n'
            '    for i := 0; i < p.Count; i++ {\n'
            '      if p.Bound > 0 { vals = append(vals, r.Uint32n(p.Bound)) } else { vals = append(vals, r.Uint32()) }\n'
            '    }\n'
            '    out = append(out, map[string]any{"values": vals})\n'
            '  }\n'
            '  b, _ := json.Marshal(out); fmt.Println(string(b))\n'
            '}\n'
        ),
        "behavioral_spec": (
            "Fast deterministic 32-bit xorshift PRNG (`fastrand.RNG`).\n"
            "- State transition per `Uint32()`: `x ^= x << 13; x ^= x >> 17; x ^= x << 5` (all unsigned 32-bit, Marsaglia xorshift32).\n"
            "- `Uint32n(bound)` maps `Uint32()` into `[0, bound)` via Lemire multiply-high: `uint32((uint64(Uint32()) * uint64(bound)) >> 32)`.\n"
            "- Returns `{\"values\": [...]}` containing `count` generated unsigned 32-bit integers."
        ),
        "spec_pseudo": """MODULE: valyala_fastrand_prng
CONTRACT:
- Input: payload {seed: uint32, count: int, bound: uint32}.
- Output: {values: list[uint32]}.
- Invariant: all shifts and xors are masked to 32-bit unsigned arithmetic; `bound > 0` scales via `(uint64(x) * bound) >> 32`.

PROCEDURE step_xorshift32(x):
  SET x = (x ^ ((x << 13) & 0xFFFFFFFF)) & 0xFFFFFFFF.
  SET x = (x ^ (x >> 17)) & 0xFFFFFFFF.
  SET x = (x ^ ((x << 5) & 0xFFFFFFFF)) & 0xFFFFFFFF.
  RETURN x.

PROCEDURE run_case(payload):
  SET x = payload.seed & 0xFFFFFFFF; SET values = [].
  FOR i IN 0..payload.count-1:
    SET x = step_xorshift32(x).
    IF payload.bound > 0:
      APPEND (x * payload.bound) >> 32 TO values.
    ELSE:
      APPEND x TO values.
  RETURN {values: values}.

EDGE_CASES:
- Shift order is strictly left-13, right-17, left-5 (Marsaglia xorshift32).
- Bounded scaling uses 64-bit multiplication right-shifted by 32, NOT modulo.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    x = p['seed'] & 0xFFFFFFFF\n"
            "    bound = p['bound']\n"
            "    vals = []\n"
            "    for _ in range(p['count']):\n"
            "        x ^= (x << 13) & 0xFFFFFFFF\n"
            "        x ^= (x >> 17) & 0xFFFFFFFF\n"
            "        x ^= (x << 5) & 0xFFFFFFFF\n"
            "        vals.append(((x * bound) >> 32) if bound > 0 else x)\n"
            "    return {'values': vals}\n"
        ),
        "required_contract_terms": ["step_xorshift32", "0xFFFFFFFF", "bound", "values"],
    },

    # 21. danwakefield/fnmatch (Train, single)
    {
        "idx": 21,
        "split": "train",
        "slug": "danwakefield/fnmatch",
        "pkg_name": "go-fnmatch",
        "domain": "posix-fnmatch-glob",
        "source_language": "go",
        "exec_mode": "single",
        "expected_lic": "BSD-2-Clause",
        "source_paths": ["fnmatch.go"],
        "public_payloads": [
            {"pattern": "src/*.go", "text": "src/main.go", "pathname": True, "casefold": False},
            {"pattern": "src/*.go", "text": "src/sub/main.go", "pathname": True, "casefold": False},
        ],
        "private_payloads": [
            {"pattern": "README.*", "text": "readme.md", "pathname": False, "casefold": True},
            {"pattern": "file_[a-c]?.txt", "text": "file_b9.txt", "pathname": True, "casefold": False},
        ],
        "native_probe": _go_probe(
            'package main\n'
            'import ("encoding/json"; "fmt"; "os"; "w17probe")\n'
            'type Payload struct { Pattern string `json:"pattern"`; Text string `json:"text"`; Pathname bool `json:"pathname"`; Casefold bool `json:"casefold"` }\n'
            'func main() {\n'
            '  var ps []Payload; _ = json.NewDecoder(os.Stdin).Decode(&ps)\n'
            '  out := make([]map[string]any, 0, len(ps))\n'
            '  for _, p := range ps {\n'
            '    flags := 0\n'
            '    if p.Pathname { flags |= fnmatch.FNM_PATHNAME }\n'
            '    if p.Casefold { flags |= fnmatch.FNM_CASEFOLD }\n'
            '    out = append(out, map[string]any{"matched": fnmatch.Match(p.Pattern, p.Text, flags)})\n'
            '  }\n'
            '  b, _ := json.Marshal(out); fmt.Println(string(b))\n'
            '}\n'
        ),
        "behavioral_spec": (
            "POSIX `fnmatch` wildcard matcher supporting `*`, `?`, character ranges `[a-c]`, `FNM_PATHNAME` (wildcards cannot cross `/`), and `FNM_CASEFOLD` (case-insensitive matching).\n"
            "- Returns `{\"matched\": bool}`."
        ),
        "spec_pseudo": """MODULE: posix_fnmatch_matcher
CONTRACT:
- Input: payload {pattern: string, text: string, pathname: bool, casefold: bool}.
- Output: {matched: bool}.
- Invariant: when `pathname` is true, neither `*`, `?`, nor `[...]` may match `/`.

PROCEDURE match_glob(pat, txt, pathname, casefold):
  IF casefold: LOWERCASE both pat and txt.
  MATCH recursively (or via DP) over pat[pi:] and txt[ti:]:
    IF pat[pi] == '*':
      MATCH 0 chars OR (consume 1 char of txt IF NOT (pathname AND txt[ti] == '/')).
    IF pat[pi] == '?':
      REJECT IF ti == len(txt) OR (pathname AND txt[ti] == '/'); ADVANCE both.
    IF pat[pi] == '[':
      PARSE character class up to `]`; MATCH txt[ti] against class (rejecting `/` if pathname); ADVANCE.
    ELSE:
      REQUIRE pat[pi] == txt[ti]; ADVANCE both.

PROCEDURE run_case(payload):
  RETURN {matched: match_glob(payload.pattern, payload.text, payload.pathname, payload.casefold)}.

EDGE_CASES:
- `src/*.go` with `pathname: true` rejects `src/sub/main.go`.
- `README.*` with `casefold: true` matches `readme.md`.
""",
        "roundtrip_py": (
            "import re\n"
            "def run_case(p):\n"
            "    pat, txt = p['pattern'], p['text']\n"
            "    pathname, casefold = p.get('pathname', False), p.get('casefold', False)\n"
            "    if casefold: pat, txt = pat.lower(), txt.lower()\n"
            "    regex = ['^']\n"
            "    i = 0\n"
            "    while i < len(pat):\n"
            "        c = pat[i]\n"
            "        if c == '*': regex.append('[^/]*' if pathname else '.*')\n"
            "        elif c == '?': regex.append('[^/]' if pathname else '.')\n"
            "        elif c == '[':\n"
            "            j = pat.index(']', i + 1)\n"
            "            cls = pat[i+1:j]\n"
            "            if cls.startswith('!'): cls = '^' + cls[1:]\n"
            "            regex.append(f'[{cls}]')\n"
            "            i = j\n"
            "        else: regex.append(re.escape(c))\n"
            "        i += 1\n"
            "    regex.append('$')\n"
            "    return {'matched': bool(re.match(''.join(regex), txt))}\n"
        ),
        "required_contract_terms": ["match_glob", "pathname", "casefold", "matched"],
    },

    # 22. sabhiram/go-gitignore (Train, bridge — FS .gitignore rule loader & file filter)
    {
        "idx": 22,
        "split": "train",
        "slug": "sabhiram/go-gitignore",
        "pkg_name": "go-gitignore",
        "domain": "gitignore-rule-engine",
        "source_language": "go",
        "exec_mode": "bridge",
        "expected_lic": "MIT",
        "source_paths": ["ignore.go"],
        "extra_checkout_paths": ["go.mod", "version_gen.go"],
        "public_payloads": [
            {"rules": ["*.log", "!important.log", "build/"], "paths": ["app.log", "important.log", "build/out.bin", "src/main.go"]},
            {"rules": ["# comments", "*.tmp", "dist/**"], "paths": ["a.tmp", "dist/bundle.js", "README.md"]},
        ],
        "private_payloads": [
            {"rules": ["node_modules/", "*.pyc", "!keep.pyc"], "paths": ["node_modules/x.js", "a.pyc", "keep.pyc", "lib/core.py"]},
            {"rules": ["/rootonly.txt", "docs/*.bak"], "paths": ["rootonly.txt", "sub/rootonly.txt", "docs/a.bak"]},
        ],
        "native_probe": _go_probe(
            'package main\n'
            'import ("encoding/json"; "fmt"; "os"; ignore "w17probe")\n'
            'type Payload struct { Rules []string `json:"rules"`; Paths []string `json:"paths"` }\n'
            'func main() {\n'
            '  var ps []Payload; _ = json.NewDecoder(os.Stdin).Decode(&ps)\n'
            '  out := make([]map[string]any, 0, len(ps))\n'
            '  for _, p := range ps {\n'
            '    ig := ignore.CompileIgnoreLines(p.Rules...)\n'
            '    ignored, kept := []string{}, []string{}\n'
            '    for _, fp := range p.Paths {\n'
            '      if ig.MatchesPath(fp) { ignored = append(ignored, fp) } else { kept = append(kept, fp) }\n'
            '    }\n'
            '    out = append(out, map[string]any{"ignored": ignored, "kept": kept})\n'
            '  }\n'
            '  b, _ := json.Marshal(out); fmt.Println(string(b))\n'
            '}\n',
            force_clean_mod=True,
        ),
        "behavioral_spec": (
            "Git `.gitignore` rule compiler and path matcher (`CompileIgnoreLines`).\n"
            "- Ignores blank lines and `#` comments; rules prefixed with `!` negate prior matches.\n"
            "- Rules ending with `/` match directories and everything underneath; leading `/` anchors to repository root; `*` matches within path segment and `**` matches across directories.\n"
            "- Evaluates rules in order (last matching rule wins) and partitions `paths` into `ignored` and `kept` lists."
        ),
        "spec_pseudo": """MODULE: go_gitignore_matcher
CONTRACT:
- Input: payload {rules: list[string], paths: list[string]}.
- Output: {ignored: list[string], kept: list[string]}.
- Invariant: rules apply sequentially; `!pattern` un-ignores a previously matched path; comments (`#`) and blank lines are skipped.

PROCEDURE compile_rule(line):
  TRIM trailing whitespace; IF empty OR starts with `#`: RETURN null.
  SET negate = line starts with `!`; strip leading `!`.
  SET anchored = line starts with `/` OR contains `/` before final char; strip leading `/`.
  SET dir_only = line ends with `/`; strip trailing `/`.
  CONVERT `*` -> `[^/]*` and `**` -> `.*` into regex anchored appropriately (matching directory prefix when dir_only).
  RETURN {regex, negate}.

PROCEDURE run_case(payload):
  COMPILE all non-null rules in payload.rules.
  SET ignored = []; SET kept = [].
  FOR each path IN payload.paths:
    SET is_ignored = false.
    FOR each rule IN compiled_rules:
      IF rule.regex matches path: SET is_ignored = NOT rule.negate.
    APPEND path TO ignored IF is_ignored ELSE kept.
  RETURN {ignored: ignored, kept: kept}.

EDGE_CASES:
- `*.log` followed by `!important.log` ignores `app.log` while keeping `important.log`.
- Leading `/rootonly.txt` matches `rootonly.txt` at root but NOT `sub/rootonly.txt`.
""",
        "roundtrip_py": (
            "import re\n"
            "def _compile(line):\n"
            "    s = line.strip()\n"
            "    if not s or s.startswith('#'): return None\n"
            "    neg = s.startswith('!')\n"
            "    if neg: s = s[1:]\n"
            "    dir_only = s.endswith('/')\n"
            "    if dir_only: s = s[:-1]\n"
            "    anchored = s.startswith('/') or ('/' in s)\n"
            "    if s.startswith('/'): s = s[1:]\n"
            "    esc = re.escape(s).replace(r'\\*\\*', '.*').replace(r'\\*', '[^/]*')\n"
            "    pref = '^' if anchored else '(^|/)'\n"
            "    suf = '(/.*)?$' if dir_only else '$'\n"
            "    return (re.compile(pref + esc + suf), neg)\n"
            "def run_case(p):\n"
            "    rules = [r for r in (_compile(l) for l in p['rules']) if r]\n"
            "    ign, kept = [], []\n"
            "    for fp in p['paths']:\n"
            "        m = False\n"
            "        for rx, neg in rules:\n"
            "            if rx.search(fp): m = not neg\n"
            "        (ign if m else kept).append(fp)\n"
            "    return {'ignored': ign, 'kept': kept}\n"
        ),
        "required_contract_terms": ["compile_rule", "negate", "ignored", "kept"],
        "build_bridge_spec": lambda outs: {
            "prompt": (
                "Load `src://spec.pseudo`, read `.gitignore` rules from `/workspace/.gitignore` and candidate file paths from "
                "`/workspace/tree.json`, partition ignored vs kept paths per `go_gitignore_matcher`, write the kept manifest "
                "to `/workspace/kept.json`, and return the partition."
            ),
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {
                "files": {
                    "/workspace/.gitignore": "*.log\n!important.log\nbuild/\n",
                    "/workspace/tree.json": json.dumps(["app.log", "important.log", "build/out.bin", "src/main.go"]),
                }
            },
            "visible_world": {"files": ["/workspace/.gitignore", "/workspace/tree.json"]},
            "calls": [
                ("fs.readText", {"path": "/workspace/.gitignore"}),
                ("fs.readText", {"path": "/workspace/tree.json"}),
                ("fs.writeText", {"path": "/workspace/kept.json", "data": json.dumps(outs[0]["kept"])}),
            ],
            "expected_return": outs[0],
            "handover_after_idx": 1,
        },
    },

    # 23. eknkc/basex (Held-Out, single)
    {
        "idx": 23,
        "split": "dev",
        "slug": "eknkc/basex",
        "pkg_name": "basex",
        "domain": "arbitrary-base-codec",
        "source_language": "go",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["basex.go"],
        "extra_checkout_paths": ["go.mod"],
        "public_payloads": [
            {"op": "encode", "alphabet": "0123456789abcdef", "text": "hello"},
            {"op": "encode", "alphabet": "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz", "text": "lm.exe"},
        ],
        "private_payloads": [
            {"op": "decode", "alphabet": "0123456789abcdef", "encoded": "68656c6c6f"},
            {"op": "encode", "alphabet": "0123456789abcdefghijklmnopqrstuvwxyz", "text": "wave17"},
        ],
        "native_probe": _go_probe(
            'package main\n'
            'import ("encoding/json"; "fmt"; "os"; "github.com/eknkc/basex")\n'
            'type Payload struct { Op string `json:"op"`; Alphabet string `json:"alphabet"`; Text string `json:"text"`; Encoded string `json:"encoded"` }\n'
            'func main() {\n'
            '  var ps []Payload; _ = json.NewDecoder(os.Stdin).Decode(&ps)\n'
            '  out := make([]map[string]any, 0, len(ps))\n'
            '  for _, p := range ps {\n'
            '    enc, err := basex.NewEncoding(p.Alphabet)\n'
            '    if err != nil { panic(err) }\n'
            '    if p.Op == "encode" {\n'
            '      out = append(out, map[string]any{"encoded": enc.Encode([]byte(p.Text))})\n'
            '    } else {\n'
            '      b, err := enc.Decode(p.Encoded)\n'
            '      if err != nil { panic(err) }\n'
            '      out = append(out, map[string]any{"text": string(b)})\n'
            '    }\n'
            '  }\n'
            '  b, _ := json.Marshal(out); fmt.Println(string(b))\n'
            '}\n'
        ),
        "behavioral_spec": (
            "Arbitrary-alphabet big-endian base-N encoder and decoder (`eknkc/basex`).\n"
            "- Treats UTF-8 input bytes as an unsigned big-endian integer, repeatedly divides by `len(alphabet)` to emit digits from `alphabet`, preserving each leading zero byte as `alphabet[0]`.\n"
            "- `decode` reverses the base-N conversion back to UTF-8 bytes and preserves leading `alphabet[0]` characters as zero bytes."
        ),
        "spec_pseudo": """MODULE: basex_arbitrary_codec
CONTRACT:
- Input: payload {op: "encode"|"decode", alphabet: string, text?: string, encoded?: string}.
- Output: {encoded: string} OR {text: string}.
- Invariant: big-endian base-N conversion with base = len(alphabet); leading zero bytes map 1-to-1 to leading `alphabet[0]`.

PROCEDURE encode_bytes(alphabet, raw_bytes):
  IF len(raw_bytes) == 0: RETURN "".
  COUNT leading_zeros in raw_bytes; SET n = big_endian_int(raw_bytes); SET base = len(alphabet).
  SET digits = [].
  WHILE n > 0:
    SET n, rem = divmod(n, base); APPEND alphabet[rem] TO digits.
  RETURN (alphabet[0] * leading_zeros) + join(reverse(digits)).

PROCEDURE decode_text(alphabet, encoded):
  COUNT leading_zero_chars matching alphabet[0]; SET base = len(alphabet); SET n = 0.
  FOR each ch IN encoded: SET n = n * base + index_of(alphabet, ch).
  CONVERT n to big-endian minimal bytes; PREPEND `0x00` * leading_zero_chars; RETURN utf8_decode(bytes).

PROCEDURE run_case(payload):
  IF payload.op == "encode": RETURN {encoded: encode_bytes(payload.alphabet, utf8_encode(payload.text))}.
  RETURN {text: decode_text(payload.alphabet, payload.encoded)}.

EDGE_CASES:
- Base-16 alphabet `0123456789abcdef` matches lowercase hex encoding.
- Empty input encodes to empty string.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    alpha = p['alphabet']; base = len(alpha)\n"
            "    if p['op'] == 'encode':\n"
            "        raw = p['text'].encode('utf-8')\n"
            "        if not raw: return {'encoded': ''}\n"
            "        lz = 0\n"
            "        for b in raw:\n"
            "            if b == 0: lz += 1\n"
            "            else: break\n"
            "        n = int.from_bytes(raw, 'big')\n"
            "        digs = []\n"
            "        while n > 0:\n"
            "            n, r = divmod(n, base); digs.append(alpha[r])\n"
            "        return {'encoded': alpha[0] * lz + ''.join(reversed(digs))}\n"
            "    s = p['encoded']\n"
            "    lz = 0\n"
            "    for ch in s:\n"
            "        if ch == alpha[0]: lz += 1\n"
            "        else: break\n"
            "    n = 0\n"
            "    for ch in s: n = n * base + alpha.index(ch)\n"
            "    blen = (n.bit_length() + 7) // 8\n"
            "    raw = (b'\\x00' * lz) + (n.to_bytes(blen, 'big') if blen else b'')\n"
            "    return {'text': raw.decode('utf-8')}\n"
        ),
        "required_contract_terms": ["encode_bytes", "decode_text", "alphabet", "big-endian"],
    },

    # 24. itchyny/base58-go (Held-Out, bridge — FS/SQLite Base58 token codec & ledger)
    {
        "idx": 24,
        "split": "dev",
        "slug": "itchyny/base58-go",
        "pkg_name": "base58-go",
        "domain": "base58-token-codec",
        "source_language": "go",
        "exec_mode": "bridge",
        "expected_lic": "MIT",
        "source_paths": ["base58.go"],
        "extra_checkout_paths": ["go.mod"],
        "public_payloads": [
            {"variant": "flickr", "op": "encode", "digits": "123456789"},
            {"variant": "bitcoin", "op": "encode", "digits": "20261215"},
        ],
        "private_payloads": [
            {"variant": "flickr", "op": "decode", "encoded": "bukQL"},
            {"variant": "ripple", "op": "encode", "digits": "987654321"},
        ],
        "native_probe": _go_probe(
            'package main\n'
            'import ("encoding/json"; "fmt"; "os"; "github.com/itchyny/base58-go")\n'
            'type Payload struct { Variant string `json:"variant"`; Op string `json:"op"`; Digits string `json:"digits"`; Encoded string `json:"encoded"` }\n'
            'func main() {\n'
            '  var ps []Payload; _ = json.NewDecoder(os.Stdin).Decode(&ps)\n'
            '  out := make([]map[string]any, 0, len(ps))\n'
            '  for _, p := range ps {\n'
            '    enc := base58.FlickrEncoding\n'
            '    if p.Variant == "bitcoin" { enc = base58.BitcoinEncoding } else if p.Variant == "ripple" { enc = base58.RippleEncoding }\n'
            '    if p.Op == "encode" {\n'
            '      b, err := enc.Encode([]byte(p.Digits)); if err != nil { panic(err) }\n'
            '      out = append(out, map[string]any{"encoded": string(b)})\n'
            '    } else {\n'
            '      b, err := enc.Decode([]byte(p.Encoded)); if err != nil { panic(err) }\n'
            '      out = append(out, map[string]any{"digits": string(b)})\n'
            '    }\n'
            '  }\n'
            '  b, _ := json.Marshal(out); fmt.Println(string(b))\n'
            '}\n'
        ),
        "behavioral_spec": (
            "Base58 decimal-integer encoder and decoder (`itchyny/base58-go`) supporting Flickr, Bitcoin, and Ripple alphabets.\n"
            "- Encodes a non-negative decimal digit string by converting the integer to base-58 digits using the selected alphabet.\n"
            "- Decodes a base-58 string back to its canonical base-10 digit string."
        ),
        "spec_pseudo": """MODULE: base58_go_integer_codec
CONTRACT:
- Input: payload {variant: "flickr"|"bitcoin"|"ripple", op: "encode"|"decode", digits?: string, encoded?: string}.
- Alphabets:
  - flickr:  `123456789abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ`
  - bitcoin: `123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz`
  - ripple:  `rpshnaf39wBUDNEGHJKLM4PQRST7VWXYZ2bcdeCg65jkm8oFqi1tuvAxyz`
- Output: {encoded: string} OR {digits: string}.

PROCEDURE select_alphabet(variant):
  RETURN matching 58-char alphabet for flickr, bitcoin, or ripple.

PROCEDURE run_case(payload):
  SET alpha = select_alphabet(payload.variant).
  IF payload.op == "encode":
    SET n = int(payload.digits).
    IF n == 0: RETURN {encoded: alpha[0]}.
    SET digs = []; WHILE n > 0: SET n, r = divmod(n, 58); APPEND alpha[r] TO digs.
    RETURN {encoded: join(reverse(digs))}.
  ELSE:
    SET n = 0; FOR each ch IN payload.encoded: SET n = n * 58 + index_of(alpha, ch).
    RETURN {digits: str(n)}.

EDGE_CASES:
- Input `"0"` encodes to the alphabet's zero symbol (`alpha[0]`).
- Flickr places lowercase before uppercase; Bitcoin places uppercase before lowercase.
""",
        "roundtrip_py": (
            "ALPHAS = {\n"
            "    'flickr': '123456789abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ',\n"
            "    'bitcoin': '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz',\n"
            "    'ripple': 'rpshnaf39wBUDNEGHJKLM4PQRST7VWXYZ2bcdeCg65jkm8oFqi1tuvAxyz',\n"
            "}\n"
            "def run_case(p):\n"
            "    a = ALPHAS[p['variant']]\n"
            "    if p['op'] == 'encode':\n"
            "        n = int(p['digits'])\n"
            "        if n == 0: return {'encoded': a[0]}\n"
            "        out = []\n"
            "        while n > 0:\n"
            "            n, r = divmod(n, 58); out.append(a[r])\n"
            "        return {'encoded': ''.join(reversed(out))}\n"
            "    n = 0\n"
            "    for ch in p['encoded']: n = n * 58 + a.index(ch)\n"
            "    return {'digits': str(n)}\n"
        ),
        "required_contract_terms": ["select_alphabet", "flickr", "bitcoin", "ripple"],
        "build_bridge_spec": lambda outs: {
            "prompt": (
                "Load `src://spec.pseudo`, read integer IDs from `/workspace/ids.json`, encode them with Flickr and Bitcoin "
                "Base58 per `base58_go_integer_codec`, insert both tokens into SQLite table `tokens(variant, raw_id, token)`, "
                "and return the encoded token map."
            ),
            "declared_tools": ["fs.readText", "db.exec"],
            "initial_world": {
                "files": {"/workspace/ids.json": json.dumps({"flickr": "123456789", "bitcoin": "20261215"})},
                "sqlite": {"schema": "CREATE TABLE tokens (variant TEXT PRIMARY KEY, raw_id TEXT NOT NULL, token TEXT NOT NULL);"},
            },
            "visible_world": {"files": ["/workspace/ids.json"], "tables": ["tokens"]},
            "calls": [
                ("fs.readText", {"path": "/workspace/ids.json"}),
                ("db.exec", {"sql": "INSERT INTO tokens(variant, raw_id, token) VALUES (?, ?, ?)", "params": ["flickr", "123456789", outs[0]["encoded"]]}),
                ("db.exec", {"sql": "INSERT INTO tokens(variant, raw_id, token) VALUES (?, ?, ?)", "params": ["bitcoin", "20261215", outs[1]["encoded"]]}),
            ],
            "expected_return": {"flickr": outs[0]["encoded"], "bitcoin": outs[1]["encoded"]},
            "handover_after_idx": 1,
        },
    },
]

GROUP_A_PACKAGES: list[dict[str, Any]] = [
    *PYTHON_PACKAGES,
    *JS_PACKAGES,
    *GO_PACKAGES,
]
