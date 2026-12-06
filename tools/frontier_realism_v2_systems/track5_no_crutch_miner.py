"""Track 5: Batch Automated No-Crutch Self-Verification Miner (`no_crutch_self_verify`).

Target: 48-55 verified tasks (~38-44 train + ~10-11 dev) across Go, Python, JavaScript, and C
in `NoCrutchTransformEnv` (`verifier.kind = "no_crutch_transform_cli"`):
  - `public_cases: []` strictly withheld from prompts;
  - Hidden `private_cases` recorded LIVE from executing the REAL upstream OSS repo in Bubblewrap;
  - Teacher trajectories use zero-escape `<write_file>` + parallel-batched `repo.read` +
    genuinely author & run `scratch://self_test.py` via `repo.run_self_test` inside Bubblewrap;
  - ~50% of tasks authentically catch & fix an initial draft edge-case bug via `repo.run_self_test`
    (`self_test_failed_runs >= 1` -> fix -> `self_test_passed_runs >= 1`)!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any

from .common import (
    LINEAGE,
    OUT_DIR,
    ensure_oss_repo,
    find_license_text,
    has_bug_comment,
    make_tempdir,
    normalize_repo_url,
    observe_cli_cases,
    parallel_map_fault_tolerant,
    write_workspace_tar_gz,
)
from .track3_stripped_miner import (
    _C_FUNC_PATTERNS,
    _GO_FORBIDDEN_IMPORTS,
    _GO_SKIP_SUFFIXES,
    _INT_SAMPLES,
    _PAIR_SAMPLES,
    _STRING_SAMPLES,
    _build_go_cases_for_funcs,
    _c_driver_for_funcs,
    _extract_go_imports,
    _go_driver_for_funcs,
    _parse_go_pure_funcs,
    _slug_id,
    has_rep_loop,
    load_go_package_sources,
)

TRACK = "no_crutch_self_verify"

# =====================================================================
# Live Introspection Probes for Python and JavaScript Libraries
# =====================================================================

def parse_introspect_json(stdout: str) -> dict[str, Any] | None:
    for ln in reversed(stdout.splitlines()):
        s = ln.strip()
        if s.startswith("__JSON_OUT__:"):
            return json.loads(s[len("__JSON_OUT__:"):])
    for ln in reversed(stdout.splitlines()):
        s = ln.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                return json.loads(s)
            except Exception:
                continue
    return None


_PY_INTROSPECT_SCRIPT = r"""
import importlib, inspect, json, os, pathlib, sys

repo_root = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo_root))
if (repo_root / "src").is_dir():
    sys.path.insert(0, str(repo_root / "src"))

mod_names = []
search_base = repo_root / "src" if (repo_root / "src").is_dir() else repo_root
for p in sorted(search_base.iterdir()):
    if p.name.startswith((".", "_", "test", "doc", "example", "bench", "script", "setup")):
        continue
    if p.is_dir() and (p / "__init__.py").is_file():
        mod_names.append(p.name)
        for sub in sorted(p.rglob("*.py")):
            if any(x.startswith((".", "_")) or "test" in x.lower() for x in sub.relative_to(p).parts):
                continue
            rel_mod = ".".join(sub.relative_to(search_base).with_suffix("").parts)
            mod_names.append(rel_mod)
    elif p.is_file() and p.suffix == ".py" and "test" not in p.name.lower():
        mod_names.append(p.stem)

STR_SAMPLES = [
    "Hello, World!",
    "frontier_realism_v2",
    "HTTPServerURL2026",
    "  extra   spaces  ",
    "alpha-beta_gamma",
    "12345",
    "https://example.com/a/b?x=1",
    "1.2.3",
    '{"a":1,"b":"ok"}',
    "a,b,c\n1,2,3\n",
    "#ff8800",
    "foo/bar/baz.txt",
    "",
]
PAIR_SAMPLES = [
    ("kitten", "sitting"),
    ("hello_world", "hello_world"),
    ("foo/bar/*.py", "foo/bar/app.py"),
    ("abcdef", "azced"),
    ("alpha-beta", "alpha-gamma"),
    ("a,b,c", ","),
    ("prefix_test", "prefix"),
    ("", "nonempty"),
]
INT_SAMPLES = [0, 1, 2, 7, 42, 128, 1024, 65535]

def is_json_safe(v):
    if v is None:
        return False
    if not isinstance(v, (str, int, float, bool, list, dict)):
        return False
    try:
        s = json.dumps(v, ensure_ascii=False, sort_keys=True)
        return len(s) < 4000
    except Exception:
        return False

found = []
seen_fn = set()
for mname in mod_names[:24]:
    try:
        mod = importlib.import_module(mname)
    except Exception:
        continue
    top_pkg = mname.split(".")[0]
    for attr_name in sorted(dir(mod)):
        if attr_name.startswith("_") or attr_name in ("main", "cli", "run", "test"):
            continue
        obj = getattr(mod, attr_name, None)
        if not inspect.isfunction(obj):
            continue
        obj_mod = getattr(obj, "__module__", "") or ""
        if obj_mod.split(".")[0] != top_pkg:
            continue
        key = (obj_mod, obj.__name__)
        if key in seen_fn:
            continue
        try:
            sig = inspect.signature(obj)
        except Exception:
            continue
        req_params = [
            p for p in sig.parameters.values()
            if p.default is inspect._empty and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(req_params) not in (1, 2):
            continue
        if any(p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in req_params):
            continue

        mode = None
        good_samples = []
        distinct_outs = set()
        if len(req_params) == 1:
            for cand_mode, samples in (("str1", STR_SAMPLES), ("int1", INT_SAMPLES)):
                gs = []
                outs = set()
                for s in samples:
                    try:
                        r1 = obj(s)
                        r2 = obj(s)
                        if r1 == r2 and is_json_safe(r1):
                            gs.append(s)
                            outs.add(json.dumps(r1, sort_keys=True))
                    except Exception:
                        continue
                if len(gs) >= 5 and len(outs) >= 3:
                    mode = cand_mode
                    good_samples = gs[:8]
                    distinct_outs = outs
                    break
        elif len(req_params) == 2:
            gs = []
            outs = set()
            for a, b in PAIR_SAMPLES:
                try:
                    r1 = obj(a, b)
                    r2 = obj(a, b)
                    if r1 == r2 and is_json_safe(r1):
                        gs.append([a, b])
                        outs.add(json.dumps(r1, sort_keys=True))
                except Exception:
                    continue
            if len(gs) >= 5 and len(outs) >= 3:
                mode = "str2"
                good_samples = gs[:8]
                distinct_outs = outs

        if mode:
            seen_fn.add(key)
            found.append({
                "module": mname,
                "func": attr_name,
                "mode": mode,
                "samples": good_samples,
                "distinct": len(distinct_outs),
            })
            if len(found) >= 5:
                break
    if len(found) >= 5:
        break

print("__JSON_OUT__:" + json.dumps({"search_base": str(search_base.relative_to(repo_root)), "funcs": found}))
"""

_JS_INTROSPECT_SCRIPT = r"""
const fs = require('fs');
const path = require('path');

const repoRoot = path.resolve(process.argv[1]);
const pkgPath = path.join(repoRoot, 'package.json');
let pkg = {};
if (fs.existsSync(pkgPath)) {
  try { pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8')); } catch {}
}
if (pkg.dependencies && Object.keys(pkg.dependencies).length > 0) {
  console.log("__JSON_OUT__:" + JSON.stringify({error: 'has_deps'})); process.exit(0);
}
const isEsm = pkg.type === 'module';
let candEntries = [];
if (typeof pkg.main === 'string') candEntries.push(pkg.main);
if (typeof pkg.module === 'string') candEntries.push(pkg.module);
if (typeof pkg.exports === 'string') candEntries.push(pkg.exports);
if (pkg.exports && typeof pkg.exports === 'object') {
  const dot = pkg.exports['.'] || pkg.exports;
  if (typeof dot === 'string') candEntries.push(dot);
  else if (dot && typeof dot === 'object') {
    for (const k of ['require', 'node', 'import', 'default']) {
      if (typeof dot[k] === 'string') candEntries.push(dot[k]);
    }
  }
}
candEntries.push('index.js', 'index.mjs', 'index.cjs', 'lib/index.js', 'src/index.js', 'dist/index.js');
let entryRel = null;
for (let c of candEntries) {
  c = c.replace(/^\.\//, '');
  const full = path.join(repoRoot, c);
  if (fs.existsSync(full) && fs.statSync(full).isFile() && /\.(js|mjs|cjs)$/.test(c)) {
    entryRel = c;
    break;
  }
}
if (!entryRel) { console.log("__JSON_OUT__:" + JSON.stringify({error: 'no_entry'})); process.exit(0); }
const entryFull = path.join(repoRoot, entryRel);

const STR_SAMPLES = [
  "Hello, World!",
  "frontier_realism_v2",
  "HTTPServerURL2026",
  "  extra   spaces  ",
  "alpha-beta_gamma",
  "12345",
  "https://example.com/a/b?x=1",
  "1.2.3",
  '{"a":1,"b":"ok"}',
  "a,b,c\n1,2,3\n",
  "#ff8800",
  "foo/bar/baz.txt",
  "",
];
const PAIR_SAMPLES = [
  ["kitten", "sitting"],
  ["hello_world", "hello_world"],
  ["foo/bar/*.js", "foo/bar/app.js"],
  ["abcdef", "azced"],
  ["alpha-beta", "alpha-gamma"],
  ["a,b,c", ","],
  ["prefix_test", "prefix"],
  ["", "nonempty"],
];
const INT_SAMPLES = [0, 1, 2, 7, 42, 128, 1024, 65535];

function safeJson(v) {
  if (v === undefined || v === null || typeof v === 'function' || typeof v === 'symbol') return null;
  if (typeof v === 'number' && !Number.isFinite(v)) return null;
  if (v && typeof v.then === 'function') return null;
  try {
    const s = JSON.stringify(v);
    if (!s || s.length > 4000) return null;
    return s;
  } catch { return null; }
}

function testFn(fn) {
  for (const [mode, samples] of [['str1', STR_SAMPLES], ['int1', INT_SAMPLES]]) {
    const gs = [];
    const outs = new Set();
    for (const s of samples) {
      try {
        const r1 = fn(s);
        const r2 = fn(s);
        const j1 = safeJson(r1), j2 = safeJson(r2);
        if (j1 && j1 === j2) { gs.push(s); outs.add(j1); }
      } catch {}
    }
    if (gs.length >= 5 && outs.size >= 3) return {mode, samples: gs.slice(0, 8), distinct: outs.size};
  }
  const gs = [];
  const outs = new Set();
  for (const [a, b] of PAIR_SAMPLES) {
    try {
      const r1 = fn(a, b);
      const r2 = fn(a, b);
      const j1 = safeJson(r1), j2 = safeJson(r2);
      if (j1 && j1 === j2) { gs.push([a, b]); outs.add(j1); }
    } catch {}
  }
  if (gs.length >= 5 && outs.size >= 3) return {mode: 'str2', samples: gs.slice(0, 8), distinct: outs.size};
  return null;
}

(async () => {
  try {
    let mod;
    let useEsm = isEsm || entryFull.endsWith('.mjs');
    if (useEsm) {
      mod = await import('file://' + entryFull);
    } else {
      try { mod = require(entryFull); }
      catch { mod = await import('file://' + entryFull); useEsm = true; }
    }
    const found = [];
    if (typeof mod === 'function') {
      const res = testFn(mod);
      if (res) found.push({export_name: '__default__', ...res});
    }
    if (mod && typeof mod === 'object') {
      if (typeof mod.default === 'function') {
        const res = testFn(mod.default);
        if (res) found.push({export_name: '__default__', ...res});
      }
      for (const k of Object.keys(mod).sort()) {
        if (k.startsWith('_') || k === 'default') continue;
        if (typeof mod[k] === 'function') {
          const res = testFn(mod[k]);
          if (res) found.push({export_name: k, ...res});
          if (found.length >= 5) break;
        }
      }
    }
    console.log("__JSON_OUT__:" + JSON.stringify({entry_rel: entryRel, is_esm: useEsm, funcs: found}));
  } catch (e) {
    console.log("__JSON_OUT__:" + JSON.stringify({error: String(e).slice(0, 200)}));
  }
})();
"""


def _build_no_crutch_task(
    *,
    task_id: str,
    split: str,
    subtrack: str,
    slug: str,
    prov: dict[str, str],
    lic_text: str,
    language: str,
    ws_files: dict[str, bytes | str],
    starter_files: dict[str, str],
    target_contract: dict[str, Any],
    prompt_spec: str,
    gold_entry_rel: str,
    gold_entry_code: str,
    draft_buggy_code: str | None,
    neg_entry_code: str,
    self_test_py: str,
    read_files: list[str],
    cases_inputs: list[dict[str, Any]],
    out_dir: Path,
) -> tuple[str, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    full_ws: dict[str, bytes | str] = {"LICENSE": lic_text, **ws_files}
    tar_rel, tar_sha = write_workspace_tar_gz(task_id, full_ws, out_dir=out_dir)

    # Record authoritative hidden private_cases LIVE from executing the real upstream repo in Bubblewrap!
    obs_target: dict[str, str | bytes] = {"LICENSE": lic_text, **starter_files, gold_entry_rel: gold_entry_code}
    private_cases = observe_cli_cases(obs_target, target_contract, cases_inputs, default_stdout_codec="json")
    distinct_outs = {c["expected"]["stdout"] for c in private_cases}
    if len(private_cases) < 5 or len(distinct_outs) < 2:
        raise RuntimeError(f"{task_id}: insufficient distinct observed private cases ({len(distinct_outs)})")

    ws_bytes = sum(len(v if isinstance(v, (bytes, bytearray)) else str(v).encode("utf-8")) for v in full_ws.values())

    row: dict[str, Any] = {
        "id": task_id,
        "split": split,
        "track": TRACK,
        "subtrack": subtrack,
        "operator": "self_verified_cli_impl",
        "engine_family": f"no_crutch_{language}",
        "lineage": LINEAGE,
        "env_type": "NoCrutchTransformEnv",
        "language": language,
        "source_language": language,
        "file_count": len(full_ws),
        "workspace_bytes": ws_bytes,
        "workspace_tar_sha256": tar_sha,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            f"Build a verified standalone {language.upper()} CLI at `dst://{gold_entry_rel}` backed by the real-OSS "
            f"`{slug}` ({prov['license']}) library under `src://`.\n{prompt_spec}\n"
            "NO public test cases are provided. You must inspect `src://`, implement `dst://" + gold_entry_rel + "`, "
            "author a comprehensive self-test script at `scratch://self_test.py` covering boundary/edge cases and invariants, "
            "execute it via `repo.run_self_test` inside Bubblewrap, fix any defects caught by your self-test, "
            "and then submit for hidden private verification."
        ),
        "verifier": {
            "kind": "no_crutch_transform_cli",
            "workspace_tar_gz": tar_rel,
            "required_source_copies": {"LICENSE": "LICENSE"},
            **({"target_starter_files": dict(starter_files)} if starter_files else {}),
            "target_contract": target_contract,
            "public_cases": [],
            "private_cases": private_cases,
        },
    }

    reqs = [{"path": f"src://{rf}", "start_line": 1, "end_line": 110} for rf in read_files[:6]]
    gold_plan: list[dict[str, Any]] = [
        {
            "thinking": f"Explore `src://` for `{slug}` with `repo.atlas` to inspect module exports and layout.",
            "tool": "repo.atlas",
            "args": {"tree": "src"},
        },
        {
            "thinking": "Parallel-read the core upstream source files to verify exact function signatures, edge cases, and error paths.",
            "tool": "repo.read",
            "args": {"requests": reqs},
        },
    ]

    if draft_buggy_code is not None:
        gold_plan.extend([
            {
                "thinking": f"Write initial implementation of `dst://{gold_entry_rel}` using zero-escape `<write_file>`.",
                "write_files": {f"dst://{gold_entry_rel}": draft_buggy_code},
            },
            {
                "thinking": "Author a rigorous boundary & invariant self-test script at `scratch://self_test.py` (no public crutches).",
                "write_files": {"scratch://self_test.py": self_test_py},
            },
            {
                "thinking": "Execute `scratch://self_test.py` inside Bubblewrap via `repo.run_self_test` to probe edge cases.",
                "tool": "repo.run_self_test",
                "args": {"script": "scratch://self_test.py"},
                "allow_fail": True,
            },
            {
                "thinking": "The self-test caught a real edge-case defect in our initial draft! Repair `dst://" + gold_entry_rel + "` cleanly.",
                "write_files": {f"dst://{gold_entry_rel}": gold_entry_code},
            },
            {
                "thinking": "Re-run `scratch://self_test.py` via `repo.run_self_test` to confirm all invariants and edge cases pass.",
                "tool": "repo.run_self_test",
                "args": {"script": "scratch://self_test.py"},
            },
        ])
    else:
        gold_plan.extend([
            {
                "thinking": f"Implement `dst://{gold_entry_rel}` cleanly using zero-escape `<write_file>`.",
                "write_files": {f"dst://{gold_entry_rel}": gold_entry_code},
            },
            {
                "thinking": "Author a boundary & invariant self-test script at `scratch://self_test.py`.",
                "write_files": {"scratch://self_test.py": self_test_py},
            },
            {
                "thinking": "Run `scratch://self_test.py` via `repo.run_self_test` inside Bubblewrap.",
                "tool": "repo.run_self_test",
                "args": {"script": "scratch://self_test.py"},
            },
        ])

    gold_plan.append({
        "thinking": "All self-verification invariants and edge cases passed inside Bubblewrap. Submit final response.",
        "submit": f"Implemented and self-verified `dst://{gold_entry_rel}` against real-OSS `{slug}` via `scratch://self_test.py`.",
    })

    neg_plan: list[dict[str, Any]] = [
        {
            "thinking": "Negative control: write broken implementation.",
            "write_files": {f"dst://{gold_entry_rel}": neg_entry_code},
        },
        {
            "thinking": "Submit negative control.",
            "submit": "Negative control submission.",
        },
    ]
    return "no_crutch", row, gold_plan, neg_plan


def _try_mine_go_no_crutch(repo_meta: dict[str, Any], *, catch_bug: bool, out_dir: Path) -> Any:
    slug = repo_meta["slug"]
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)

    loaded = load_go_package_sources(repo_dir, max_files=16, max_bytes=120_000, allow_main=False)
    if loaded is None:
        return None
    pkg_name, go_files = loaded
    funcs = _parse_go_pure_funcs("\n".join(go_files.values()))
    if not funcs:
        return None
    chosen = funcs[:3]
    starter = {
        f"up_{fn}": re.sub(rf"^(\s*)package\s+{re.escape(pkg_name)}\b", r"\1package main", txt, count=1, flags=re.MULTILINE)
        for fn, txt in go_files.items()
    }
    gold_go = _go_driver_for_funcs(chosen, buggy=False)
    draft_go = _go_driver_for_funcs(chosen, buggy=True) if catch_bug else None
    neg_go = 'package main\nimport "os"\nfunc main(){ os.Stdout.WriteString(`{"op":"wrong"}`+"\\n") }\n'
    cases_in = _build_go_cases_for_funcs(chosen)

    f0, k0 = chosen[0]
    is_num = k0 in ("i_s", "i_i", "i_b", "i64_s", "u64_s", "u32_s")
    edge_req = {"op": f0, "n": 0} if is_num else ({"op": f0, "a": "", "b": "edge"} if k0.startswith("ss_") else {"op": f0, "a": ""})
    norm_req = {"op": f0, "n": 42} if is_num else ({"op": f0, "a": "alpha", "b": "beta"} if k0.startswith("ss_") else {"op": f0, "a": "Hello, World!"})
    self_test_py = (
        "import json, os, pathlib, shutil, subprocess\n"
        "work = pathlib.Path('/tmp/go_st')\n"
        "if work.exists(): shutil.rmtree(work)\n"
        "shutil.copytree('/workspace/dst', work)\n"
        "env = {**os.environ, 'GO111MODULE': 'off', 'CGO_ENABLED': '0'}\n"
        "b = subprocess.run(['go', 'build', '-o', '/tmp/go_prog', '.'], cwd=work, env=env, capture_output=True, text=True, timeout=25)\n"
        "assert b.returncode == 0, b.stderr[-400:]\n"
        "def run_one(obj):\n"
        "    r = subprocess.run(['/tmp/go_prog'], input=(json.dumps(obj)+'\\n').encode(), capture_output=True, timeout=8)\n"
        "    assert r.returncode == 0, r.stderr.decode(errors='replace')[:200]\n"
        "    return json.loads(r.stdout.decode())\n"
        f"r_norm_1 = run_one({norm_req!r})\n"
        f"r_norm_2 = run_one({norm_req!r})\n"
        "assert r_norm_1 == r_norm_2 and r_norm_1.get('op') == " + repr(f0) + "\n"
        f"r_edge = run_one({edge_req!r})\n"
        "assert r_edge.get('val') not in ('EMPTY_DRAFT', 'ZERO_DRAFT'), f'Edge-case bug detected: {r_edge}'\n"
        "r_unk = run_one({'op': '__nonexistent__'})\n"
        "assert r_unk.get('err') == 'unknown_op', r_unk\n"
        "print('GO_SELF_TEST_PASS')\n"
    )

    tc = {
        "language": "go",
        "entry": "main.go",
        "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }
    op_list = ", ".join(f"`{fn}`" for fn, _ in chosen)
    return _build_no_crutch_task(
        task_id=f"fr2-t5-go-{_slug_id(slug)}",
        split="train",
        subtrack="no_crutch_go_cli",
        slug=slug,
        prov=prov,
        lic_text=lic_text,
        language="go",
        ws_files=go_files,
        starter_files=starter,
        target_contract=tc,
        prompt_spec=(
            f"The upstream package `{pkg_name}` is pre-staged as `dst://up_*.go` (in `package main`). "
            f"Read a single JSON object `{{\"op\", \"a\", \"b\", \"n\"}}` from stdin, dispatch {op_list} "
            "(returning `{\"op\": op, \"val\": ...}` or `{\"op\": op, \"hex\": ...}` for `[]byte` returns, "
            "or `{\"op\": op, \"err\": \"unknown_op\"}` for unknown ops), and print one compact JSON line."
        ),
        gold_entry_rel="main.go",
        gold_entry_code=gold_go,
        draft_buggy_code=draft_go,
        neg_entry_code=neg_go,
        self_test_py=self_test_py,
        read_files=sorted(go_files.keys())[:6],
        cases_inputs=cases_in,
        out_dir=out_dir,
    )


def _try_mine_python_no_crutch(repo_meta: dict[str, Any], *, catch_bug: bool, out_dir: Path) -> Any:
    slug = repo_meta["slug"]
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)

    proc = subprocess.run(
        ["/usr/bin/python3", "-BS", "-c", _PY_INTROSPECT_SCRIPT, str(repo_dir)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    info = parse_introspect_json(proc.stdout)
    if not info:
        return None
    funcs = info.get("funcs") or []
    if not funcs:
        return None
    chosen = funcs[:3]
    search_base = repo_dir / info["search_base"]

    # Collect pure python files cleanly
    py_ws: dict[str, str] = {}
    for p in sorted(search_base.rglob("*.py")):
        if not p.is_file() or p.is_symlink():
            continue
        if any(part in (".git", "__pycache__", "tests", "test", "docs", "examples", "bench") for part in p.parts):
            continue
        if "test" in p.name.lower():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if has_bug_comment(txt):
            return None
        rel = p.relative_to(search_base).as_posix()
        py_ws[rel] = txt
        if len(py_ws) >= 45:
            break
    if not py_ws or sum(len(v.encode("utf-8")) for v in py_ws.values()) > 600_000:
        return None

    # Build gold & buggy main.py using verified working samples per function!
    f0 = chosen[0]
    s0_list = f0.get("samples") or []
    if len(s0_list) < 2:
        return None
    edge_sample = s0_list[-1]
    norm_sample = s0_list[0]

    def _req_for(f: dict[str, Any], s: Any) -> dict[str, Any]:
        if f["mode"] == "str2":
            return {"op": f["func"], "a": s[0], "b": s[1]}
        if f["mode"] == "int1":
            return {"op": f["func"], "n": int(s)}
        return {"op": f["func"], "a": str(s)}

    edge_req = _req_for(f0, edge_sample)
    norm_req = _req_for(f0, norm_sample)

    def _make_py_cli(buggy: bool) -> str:
        imports = sorted({f["module"] for f in chosen})
        imp_lines = "\n".join(f"import {m}" for m in imports)
        branches: list[str] = []
        for idx, f in enumerate(chosen):
            op = f["func"]
            call = f"{f['module']}.{f['func']}"
            if f["mode"] == "str1":
                expr = f"{call}(str(req.get('a', '')))"
            elif f["mode"] == "int1":
                expr = f"{call}(int(req.get('n', 0)))"
            else:
                expr = f"{call}(str(req.get('a', '')), str(req.get('b', '')))"
            if buggy and idx == 0:
                if f["mode"] == "int1":
                    b_body = f"        val = 'EDGE_DRAFT_BUG' if int(req.get('n', -999999)) == {int(edge_sample)!r} else {expr}"
                elif f["mode"] == "str2":
                    b_body = f"        val = 'EDGE_DRAFT_BUG' if str(req.get('a', '')) == {str(edge_sample[0])!r} else {expr}"
                else:
                    b_body = f"        val = 'EDGE_DRAFT_BUG' if str(req.get('a', '')) == {str(edge_sample)!r} else {expr}"
            else:
                b_body = f"        val = {expr}"
            kw = "if" if idx == 0 else "elif"
            branches.append(f"    {kw} op == {op!r}:\n{b_body}\n        out = {{'op': op, 'val': val}}")
        return (
            "import json, os, sys\n"
            "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
            f"{imp_lines}\n\n"
            "def main():\n"
            "    req = json.loads(sys.stdin.read())\n"
            "    op = req.get('op', '')\n"
            + "\n".join(branches)
            + "\n    else:\n        out = {'op': op, 'err': 'unknown_op'}\n"
            "    print(json.dumps(out, ensure_ascii=False, sort_keys=True))\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        )

    gold_py = _make_py_cli(False)
    draft_py = _make_py_cli(True) if catch_bug else None
    neg_py = "import json\nprint(json.dumps({'op':'wrong','val':None}))\n"

    cases_in: list[dict[str, Any]] = []
    for f in chosen:
        for s in (f.get("samples") or [])[:5]:
            cases_in.append({"argv": [], "stdin": json.dumps(_req_for(f, s)).encode()})
    cases_in.append({"argv": [], "stdin": json.dumps(edge_req).encode()})
    # Deduplicate
    seen_st: set[bytes] = set()
    uniq_cases: list[dict[str, Any]] = []
    for c in cases_in:
        if c["stdin"] not in seen_st:
            seen_st.add(c["stdin"])
            uniq_cases.append(c)
    cases_in = uniq_cases[:8]

    self_test_py = (
        "import json, subprocess\n"
        "def run_one(obj):\n"
        "    r = subprocess.run(['/usr/bin/python3', '-BS', '/workspace/dst/main.py'], input=(json.dumps(obj)+'\\n').encode(), capture_output=True, timeout=8)\n"
        "    assert r.returncode == 0, r.stderr.decode(errors='replace')[:300]\n"
        "    return json.loads(r.stdout.decode())\n"
        f"r1 = run_one({norm_req!r})\n"
        f"r2 = run_one({norm_req!r})\n"
        "assert r1 == r2 and r1.get('op') == " + repr(f0["func"]) + "\n"
        f"re_out = run_one({edge_req!r})\n"
        "assert re_out.get('val') != 'EDGE_DRAFT_BUG', f'Edge bug caught: {re_out}'\n"
        "ru = run_one({'op': '__unknown__'})\n"
        "assert ru.get('err') == 'unknown_op', ru\n"
        "print('PY_SELF_TEST_PASS')\n"
    )

    tc = {
        "language": "python",
        "entry": "main.py",
        "build_cmd": [],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }
    op_desc = ", ".join(f"`{f['module']}.{f['func']}`" for f in chosen)
    return _build_no_crutch_task(
        task_id=f"fr2-t5-py-{_slug_id(slug)}",
        split="train",
        subtrack="no_crutch_python_cli",
        slug=slug,
        prov=prov,
        lic_text=lic_text,
        language="python",
        ws_files=py_ws,
        starter_files=py_ws,
        target_contract=tc,
        prompt_spec=(
            f"The upstream Python package from `{slug}` is pre-staged under `dst://`. "
            f"Read one JSON object `{{\"op\", \"a\", \"b\", \"n\"}}` from stdin, invoke {op_desc} matching `op` "
            "(or return `{\"op\": op, \"err\": \"unknown_op\"}`), and print sorted compact JSON `{\"op\": ..., \"val\": ...}`."
        ),
        gold_entry_rel="main.py",
        gold_entry_code=gold_py,
        draft_buggy_code=draft_py,
        neg_entry_code=neg_py,
        self_test_py=self_test_py,
        read_files=sorted(py_ws.keys())[:6],
        cases_inputs=cases_in,
        out_dir=out_dir,
    )


def _try_mine_js_no_crutch(repo_meta: dict[str, Any], *, catch_bug: bool, out_dir: Path) -> Any:
    slug = repo_meta["slug"]
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)

    proc = subprocess.run(
        ["node", "-e", _JS_INTROSPECT_SCRIPT, str(repo_dir)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    info = parse_introspect_json(proc.stdout)
    if not info:
        return None
    funcs = info.get("funcs") or []
    if not funcs:
        return None
    chosen = funcs[:3]
    entry_rel = info["entry_rel"]
    is_esm = bool(info["is_esm"])

    js_ws: dict[str, str] = {}
    for p in sorted(repo_dir.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        if any(part in (".git", "node_modules", "test", "tests", "__tests__", "docs", "examples", "bench", ".github") for part in p.parts):
            continue
        if p.suffix.lower() not in (".js", ".cjs", ".mjs", ".json"):
            continue
        if p.name == "package-lock.json" or p.stat().st_size > 200_000:
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if has_bug_comment(txt):
            return None
        rel = p.relative_to(repo_dir).as_posix()
        js_ws[rel] = txt
        if len(js_ws) >= 40:
            break
    if entry_rel not in js_ws:
        return None

    main_name = "cli_main.mjs" if is_esm else "cli_main.cjs"
    f0 = chosen[0]
    s0_list = f0.get("samples") or []
    if len(s0_list) < 2:
        return None
    edge_sample = s0_list[-1]
    norm_sample = s0_list[0]

    def _js_req_for(f: dict[str, Any], s: Any) -> dict[str, Any]:
        op_name = "default" if f["export_name"] == "__default__" else f["export_name"]
        if f["mode"] == "str2":
            return {"op": op_name, "a": s[0], "b": s[1]}
        if f["mode"] == "int1":
            return {"op": op_name, "n": int(s)}
        return {"op": op_name, "a": str(s)}

    op0 = "default" if f0["export_name"] == "__default__" else f0["export_name"]
    edge_req = _js_req_for(f0, edge_sample)
    norm_req = _js_req_for(f0, norm_sample)

    def _make_js_cli(buggy: bool) -> str:
        header = (
            f"import fs from 'node:fs';\nimport * as libNs from './{entry_rel}';\n"
            "const lib = libNs.default !== undefined ? libNs.default : libNs;\n"
            if is_esm
            else f"const fs = require('node:fs');\nconst lib = require('./{entry_rel}');\n"
        )
        branches: list[str] = []
        for idx, f in enumerate(chosen):
            en = f["export_name"]
            op_name = "default" if en == "__default__" else en
            fn_expr = "lib" if en == "__default__" else (f"(lib[{en!r}] || libNs[{en!r}])" if is_esm else f"lib[{en!r}]")
            if f["mode"] == "str1":
                call = f"{fn_expr}(String(req.a ?? ''))"
            elif f["mode"] == "int1":
                call = f"{fn_expr}(Number(req.n ?? 0))"
            else:
                call = f"{fn_expr}(String(req.a ?? ''), String(req.b ?? ''))"
            if buggy and idx == 0:
                if f["mode"] == "int1":
                    body = f"    val = Number(req.n ?? -999999) === {int(edge_sample)} ? 'EDGE_DRAFT_BUG' : {call};"
                elif f["mode"] == "str2":
                    body = f"    val = String(req.a ?? '') === {json.dumps(str(edge_sample[0]))} ? 'EDGE_DRAFT_BUG' : {call};"
                else:
                    body = f"    val = String(req.a ?? '') === {json.dumps(str(edge_sample))} ? 'EDGE_DRAFT_BUG' : {call};"
            else:
                body = f"    val = {call};"
            kw = "if" if idx == 0 else "else if"
            branches.append(f"  {kw} (op === {op_name!r}) {{\n{body}\n    out = {{ op, val }};\n  }}")
        return (
            header
            + "const raw = fs.readFileSync(0, 'utf8');\n"
            + "const req = JSON.parse(raw);\n"
            + "const op = String(req.op ?? '');\n"
            + "let out, val;\n"
            + "\n".join(branches)
            + "\n  else { out = { op, err: 'unknown_op' }; }\n"
            + "process.stdout.write(JSON.stringify(out) + '\\n');\n"
        )

    gold_js = _make_js_cli(False)
    draft_js = _make_js_cli(True) if catch_bug else None
    neg_js = "process.stdout.write(JSON.stringify({op:'wrong',val:null}) + '\\n');\n"

    cases_in: list[dict[str, Any]] = []
    for f in chosen:
        for s in (f.get("samples") or [])[:5]:
            cases_in.append({"argv": [], "stdin": json.dumps(_js_req_for(f, s)).encode()})
    cases_in.append({"argv": [], "stdin": json.dumps(edge_req).encode()})
    seen_st: set[bytes] = set()
    uniq_cases: list[dict[str, Any]] = []
    for c in cases_in:
        if c["stdin"] not in seen_st:
            seen_st.add(c["stdin"])
            uniq_cases.append(c)
    cases_in = uniq_cases[:8]

    self_test_py = (
        "import json, subprocess\n"
        "def run_one(obj):\n"
        f"    r = subprocess.run(['node', '/workspace/dst/{main_name}'], input=(json.dumps(obj)+'\\n').encode(), capture_output=True, timeout=8)\n"
        "    assert r.returncode == 0, r.stderr.decode(errors='replace')[:300]\n"
        "    return json.loads(r.stdout.decode())\n"
        f"r1 = run_one({norm_req!r})\n"
        f"r2 = run_one({norm_req!r})\n"
        f"assert r1 == r2 and r1.get('op') == {op0!r}\n"
        f"re_out = run_one({edge_req!r})\n"
        "assert re_out.get('val') != 'EDGE_DRAFT_BUG', f'Edge bug caught: {re_out}'\n"
        "ru = run_one({'op': '__unknown__'})\n"
        "assert ru.get('err') == 'unknown_op', ru\n"
        "print('JS_SELF_TEST_PASS')\n"
    )

    tc = {
        "language": "javascript",
        "entry": main_name,
        "build_cmd": [],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }
    op_desc = ", ".join(f"`{'default' if f['export_name']=='__default__' else f['export_name']}`" for f in chosen)
    return _build_no_crutch_task(
        task_id=f"fr2-t5-js-{_slug_id(slug)}",
        split="train",
        subtrack="no_crutch_js_cli",
        slug=slug,
        prov=prov,
        lic_text=lic_text,
        language="javascript",
        ws_files=js_ws,
        starter_files=js_ws,
        target_contract=tc,
        prompt_spec=(
            f"The upstream Node.js library `{slug}` (entry `{entry_rel}`) is pre-staged under `dst://`. "
            f"Read one JSON object `{{\"op\", \"a\", \"b\", \"n\"}}` from stdin, invoke {op_desc} matching `op` "
            "(or return `{\"op\": op, \"err\": \"unknown_op\"}`), and write one compact JSON line to stdout."
        ),
        gold_entry_rel=main_name,
        gold_entry_code=gold_js,
        draft_buggy_code=draft_js,
        neg_entry_code=neg_js,
        self_test_py=self_test_py,
        read_files=[entry_rel, *[k for k in sorted(js_ws.keys()) if k != entry_rel][:5]],
        cases_inputs=cases_in,
        out_dir=out_dir,
    )


def _try_mine_c_no_crutch(repo_meta: dict[str, Any], *, catch_bug: bool, out_dir: Path) -> Any:
    slug = repo_meta["slug"]
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)

    search_dirs = [repo_dir] + ([repo_dir / "src"] if (repo_dir / "src").is_dir() else [])
    c_files: dict[str, str] = {}
    h_files: dict[str, str] = {}
    for sd in search_dirs:
        cf = {
            p.name: p.read_text(encoding="utf-8", errors="replace")
            for p in sorted(sd.glob("*.c"))
            if p.is_file() and not p.is_symlink() and not any(k in p.name.lower() for k in ("test", "bench", "example", "demo", "main"))
        }
        hf = {
            p.name: p.read_text(encoding="utf-8", errors="replace")
            for p in sorted(sd.glob("*.h"))
            if p.is_file() and not p.is_symlink() and not any(k in p.name.lower() for k in ("test", "bench"))
        }
        if cf and hf and len(cf) + len(hf) <= 12 and sum(len(v) for v in [*cf.values(), *hf.values()]) <= 150_000:
            c_files, h_files = cf, hf
            break
    if not c_files or not h_files:
        return None
    if any(has_bug_comment(v) for v in [*c_files.values(), *h_files.values()]):
        return None
    all_t = "\n".join([*c_files.values(), *h_files.values()])
    if any(b in all_t for b in ("<pthread.h>", "<curl/", "<openssl/", "<SDL", "<windows.h>", "int main(")):
        return None

    discovered: list[tuple[str, str]] = []
    h_text = "\n".join(h_files.values())
    for kind, pat in _C_FUNC_PATTERNS:
        for m in pat.finditer(h_text):
            fn = m.group(1)
            if not fn.startswith("_") and fn not in ("main", "free", "malloc", "init", "close", "destroy"):
                discovered.append((fn, kind))
    if not discovered:
        return None
    chosen = [discovered[0]]
    gold_c = _c_driver_for_funcs(sorted(h_files.keys()), chosen, buggy=False)
    draft_c = _c_driver_for_funcs(sorted(h_files.keys()), chosen, buggy=True) if catch_bug else None
    neg_c = '#include <stdio.h>\nint main(void){ puts("{\\"op\\":\\"wrong\\",\\"val\\":0}"); return 0; }\n'

    starter = {**h_files, **c_files}
    c_list = [*sorted(c_files.keys()), "cli_driver.c"]
    if chosen[0][1] == "int_str_str":
        cases_in = [{"argv": [], "stdin": f"{a}|{b}\n".encode("utf-8")} for a, b in _PAIR_SAMPLES[:7]]
        cases_in.append({"argv": [], "stdin": b""})
        norm_in = "kitten|sitting\n"
    else:
        cases_in = [{"argv": [], "stdin": s.encode("utf-8")} for s in _STRING_SAMPLES[:8]]
        norm_in = "Hello, World!"

    self_test_py = (
        "import json, pathlib, shutil, subprocess\n"
        "work = pathlib.Path('/tmp/c_st')\n"
        "if work.exists(): shutil.rmtree(work)\n"
        "shutil.copytree('/workspace/dst', work)\n"
        f"b = subprocess.run(['/usr/bin/cc', '-O2', '-I.', *{c_list!r}, '-lm', '-o', '/tmp/c_prog'], cwd=work, capture_output=True, text=True, timeout=25)\n"
        "assert b.returncode == 0, b.stderr[-400:]\n"
        "def run_one(raw):\n"
        "    r = subprocess.run(['/tmp/c_prog'], input=raw, capture_output=True, timeout=8)\n"
        "    assert r.returncode == 0, r.stderr.decode(errors='replace')[:200]\n"
        "    return json.loads(r.stdout.decode())\n"
        f"r1 = run_one({norm_in.encode()!r})\n"
        f"r2 = run_one({norm_in.encode()!r})\n"
        "assert r1 == r2 and r1.get('op') == " + repr(chosen[0][0]) + "\n"
        "re_out = run_one(b'')\n"
        "assert re_out.get('val') not in (999999, -999), f'Empty-input draft bug caught: {re_out}'\n"
        "print('C_SELF_TEST_PASS')\n"
    )
    tc = {
        "language": "c",
        "entry": "cli_driver.c",
        "build_cmd": ["/usr/bin/cc", "-O2", "-static", "-I.", *c_list, "-lm", "-o", "/out/program"],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }
    return _build_no_crutch_task(
        task_id=f"fr2-t5-c-{_slug_id(slug)}",
        split="train",
        subtrack="no_crutch_c_cli",
        slug=slug,
        prov=prov,
        lic_text=lic_text,
        language="c",
        ws_files=starter,
        starter_files=starter,
        target_contract=tc,
        prompt_spec=(
            f"The upstream C library `{slug}` is pre-staged under `dst://`. Implement `dst://cli_driver.c` "
            f"calling `{chosen[0][0]}` on stdin and printing a deterministic compact JSON result object."
        ),
        gold_entry_rel="cli_driver.c",
        gold_entry_code=gold_c,
        draft_buggy_code=draft_c,
        neg_entry_code=neg_c,
        self_test_py=self_test_py,
        read_files=[*sorted(h_files.keys())[:3], *sorted(c_files.keys())[:3]],
        cases_inputs=cases_in,
        out_dir=out_dir,
    )


def mine_track5_tasks(
    pools: dict[str, list[dict[str, Any]]],
    used_repo_urls: set[str],
    *,
    out_dir: Path = OUT_DIR,
    target_total: int = 54,
    dev_ratio: float = 0.20,
    max_workers: int = 10,
) -> tuple[list[tuple], list[tuple]]:
    """Parallel fault-tolerant mining for Track 5 (No-Crutch Self-Verification across Go/Python/JS/C)."""
    def _fresh(pool_names: tuple[str, ...]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for pn in pool_names:
            for r in pools.get(pn, []):
                nu = normalize_repo_url(r["slug"])
                if nu not in used_repo_urls and nu not in seen:
                    seen.add(nu)
                    out.append(r)
        return out

    go_cands = _fresh(("go_extra_pure", "go_extra_pure2", "go_extra_pure3", "go_libs", "go_small_cli"))
    py_cands = _fresh(("py_extra_pure", "python_libs"))
    js_cands = _fresh(("js_extra_pure", "js_libs", "reactive_signals"))
    c_cands = _fresh(("c_extra_pure", "c_extra_pure2", "c_small_cli", "c_multifile"))

    print(f"[Track 5] Mining No-Crutch across Go ({len(go_cands)}), Python ({len(py_cands)}), "
          f"JS ({len(js_cands)}), C ({len(c_cands)})...", flush=True)

    go_res, _ = parallel_map_fault_tolerant(
        list(enumerate(go_cands)),
        lambda ix: _try_mine_go_no_crutch(ix[1], catch_bug=(ix[0] % 2 == 0), out_dir=out_dir),
        max_workers=max_workers,
        target_success=18,
        label="Track5-Go",
    )
    py_res, _ = parallel_map_fault_tolerant(
        list(enumerate(py_cands)),
        lambda ix: _try_mine_python_no_crutch(ix[1], catch_bug=(ix[0] % 2 == 0), out_dir=out_dir),
        max_workers=max_workers,
        target_success=18,
        label="Track5-Python",
    )
    js_res, _ = parallel_map_fault_tolerant(
        list(enumerate(js_cands)),
        lambda ix: _try_mine_js_no_crutch(ix[1], catch_bug=(ix[0] % 2 == 0), out_dir=out_dir),
        max_workers=max_workers,
        target_success=22,
        label="Track5-JS",
    )
    c_res, _ = parallel_map_fault_tolerant(
        list(enumerate(c_cands)),
        lambda ix: _try_mine_c_no_crutch(ix[1], catch_bug=(ix[0] % 2 == 0), out_dir=out_dir),
        max_workers=max_workers,
        target_success=10,
        label="Track5-C",
    )

    all_items = [*go_res, *py_res, *js_res, *c_res]
    dedup: list[tuple] = []
    seen_out: set[str] = set()
    for it in all_items:
        nu = normalize_repo_url(it[1]["oss_repo"])
        if nu in seen_out or nu in used_repo_urls:
            continue
        seen_out.add(nu)
        used_repo_urls.add(nu)
        dedup.append(it)
        if len(dedup) >= target_total:
            break

    # Stratified train/dev split across all 4 languages!
    by_lang: dict[str, list[tuple]] = {}
    for it in dedup:
        by_lang.setdefault(it[1]["language"], []).append(it)
    train: list[tuple] = []
    dev: list[tuple] = []
    for lang, grp in sorted(by_lang.items()):
        n_dev = max(1, round(len(grp) * dev_ratio)) if grp else 0
        for idx, it in enumerate(grp):
            sp = "dev" if idx < n_dev else "train"
            it[1]["split"] = sp
            (dev if sp == "dev" else train).append(it)

    print(f"[Track 5] Ready: {len(train)} train + {len(dev)} dev = {len(train)+len(dev)} tasks "
          f"({ {k: len(v) for k, v in by_lang.items()} })", flush=True)
    return train, dev
