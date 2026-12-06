"""Track D: Differential Counterexample Synthesis & Cross-Implementation Disagreement
(7 Train + 2 strictly disjoint Dev — 17 brand-new permissive real-OSS repositories!).

5 Differential Counterexample Discovery tasks (4 Train + 1 Dev) where the agent reads BOTH
untouched real-OSS implementations in `src://impl_a/` and `src://impl_b/`, analyzes subtle
semantic divergences, and writes minimal counterexamples to `dst://counterexamples.json`
via `json_content` — verified LIVE by executing BOTH real-OSS implementations in Bubblewrap
(both inside `TransformRepoEnv` AND independently in `FrontierS1Verifier:grade_differential_counterexample`!).

4 Differential Divergence Repair tasks (3 Train + 1 Dev) where the agent reads BOTH real-OSS
implementations (`src://reference/` and `src://divergent/`) and repairs the divergent
implementation in `dst://` to match the reference oracle across differential edge cases
(while the unpatched real-OSS library serves as the authentic failing negative control!).

  Train:
    D1 [Discover]. python-semver/python-semver (BSD-3-Clause) vs rbarrois/python-semanticversion (BSD-2-Clause)
    D2 [Discover]. hukkin/tomli (MIT) vs uiri/toml (MIT)
    D3 [Discover]. minimistjs/minimist (MIT) vs lukeed/mri (MIT)
    D4 [Discover]. lepture/mistune (BSD-3-Clause) vs Python-Markdown/markdown (BSD-3-Clause)
    D5 [Repair].   sindresorhus/dot-prop (MIT) vs mariocasciaro/object-path (MIT)
    D6 [Repair].   ljharb/qs (BSD-3-Clause) + pillarjs/parseurl (MIT) vs node:querystring
    D7 [Repair].   mholt/PapaParse (MIT) vs RFC 4180 Python csv
  Dev (strictly disjoint OSS repos):
    D8 [Discover]. micromatch/picomatch (MIT) vs sindresorhus/matcher (MIT)
    D9 [Repair].   joho/godotenv (MIT, Go) vs theskumar/python-dotenv (BSD-3-Clause, Py)
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from frontier_s1.common import (
    b64_text,
    capture_oracle_cases,
    ensure_oss_repo,
    find_license_file,
    make_json_cli_case,
)
from frontier_s1.verifiers import (
    grade_differential_counterexample,
    materialize_files,
)

TRACK_NAME = "differential_counterexample_synthesis"


def _py_contract(entry: str = "verify_diff.py") -> dict[str, Any]:
    return {"language": "python", "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}


def _js_contract(entry: str = "verify_diff.mjs") -> dict[str, Any]:
    return {"language": "javascript", "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}


def _go_contract(entry: str = "cli.go", extra_files: list[str] | None = None) -> dict[str, Any]:
    srcs = [f"/target/{f}" for f in (extra_files or [])] + [f"/target/{entry}"]
    return {
        "language": "go",
        "entry": entry,
        "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", *srcs],
        "run_interface": {"kind": "cli", "exports": []},
    }


def _load_tree(repo_dir: Path, rel_paths: list[str], prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in rel_paths:
        out[prefix + rel] = (repo_dir / rel).read_text(encoding="utf-8", errors="replace")
    return out


def _build_discovery_task(
    *,
    task_id: str,
    split: str,
    engine_family: str,
    language: str,
    prov_a: dict[str, str],
    prov_b: dict[str, str],
    lic_a: str,
    lic_b: str,
    impl_a_files: dict[str, str],
    impl_b_files: dict[str, str],
    impl_a_contract: dict[str, Any],
    impl_b_contract: dict[str, Any],
    verify_driver_name: str,
    verify_driver_code: str,
    diff_spec: dict[str, Any],
    gold_counterexamples: list[dict[str, Any]],
    neg_counterexamples: list[dict[str, Any]],
    prompt: str,
    read_paths: list[str],
    mechanistic_trace: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    # Build src:// containing BOTH untouched real-OSS implementations + licenses + diff_spec.json
    workspace_files: dict[str, str] = {
        "LICENSE_A": lic_a,
        "LICENSE_B": lic_b,
        "diff_spec.json": json.dumps(diff_spec, indent=2) + "\n",
    }
    for k, v in impl_a_files.items():
        workspace_files[f"impl_a/{k}"] = v
    for k, v in impl_b_files.items():
        workspace_files[f"impl_b/{k}"] = v

    # Verify gold counterexamples live right now via grade_differential_counterexample in two separate Bubblewrap sandboxes!
    with tempfile.TemporaryDirectory(prefix="fs1_diff_seed_") as td:
        da = materialize_files(Path(td) / "a", impl_a_files)
        db = materialize_files(Path(td) / "b", impl_b_files)
        check_gold = grade_differential_counterexample(
            (da, impl_a_contract),
            (db, impl_b_contract),
            gold_counterexamples,
            max_input_bytes=diff_spec["max_input_bytes"],
            min_distinct=diff_spec["min_distinct"],
            required_categories=diff_spec["required_categories"],
            require_clean_exit=True,
        )
        if not check_gold["passed"]:
            raise RuntimeError(f"{task_id}: gold counterexamples failed live Bubblewrap differential check: {check_gold}")
        check_neg = grade_differential_counterexample(
            (da, impl_a_contract),
            (db, impl_b_contract),
            neg_counterexamples,
            max_input_bytes=diff_spec["max_input_bytes"],
            min_distinct=diff_spec["min_distinct"],
            required_categories=diff_spec["required_categories"],
            require_clean_exit=True,
        )
        if check_neg["passed"]:
            raise RuntimeError(f"{task_id}: negative counterexamples unexpectedly passed differential check!")

    # Target starter includes frozen impl_a + impl_b + trusted verify_diff driver; agent ONLY edits counterexamples.json!
    starter_files: dict[str, str] = {
        verify_driver_name: verify_driver_code,
        "diff_spec.json": workspace_files["diff_spec.json"],
    }
    for k, v in impl_a_files.items():
        starter_files[f"impl_a/{k}"] = v
    for k, v in impl_b_files.items():
        starter_files[f"impl_b/{k}"] = v

    target_contract = (
        _py_contract(verify_driver_name)
        if language == "python"
        else _js_contract(verify_driver_name)
    )

    cats = diff_spec["required_categories"]
    pub_cases = [
        make_json_cli_case(
            {"mode": "check_subset", "categories": cats[:1]},
            {"ok": True, "checked_categories": cats[:1]},
        ),
    ]
    priv_cases = [
        make_json_cli_case(
            {"mode": "check_all", "categories": cats, "min_distinct": diff_spec["min_distinct"], "max_input_bytes": diff_spec["max_input_bytes"]},
            {"ok": True, "checked_categories": cats},
        ),
    ]

    row = {
        "id": task_id,
        "task_id": task_id,
        "split": split,
        "track": TRACK_NAME,
        "operator": "differential_counterexample_discover",
        "engine_family": engine_family,
        "lineage": "frontier_s1_compositional_futamura",
        "language": language,
        "source_language": language,
        "source_entry": "diff_spec.json",
        "oss_repo": prov_a["repo"],
        "oss_commit": prov_a["revision"],
        "oss_license": prov_a["license"],
        "provenance": [prov_a, prov_b],
        "prompt": prompt,
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_starter_files": starter_files,
            "target_edit_files": ["counterexamples.json", "LICENSE_A", "LICENSE_B"],
            "target_contract": target_contract,
            "public_cases": pub_cases,
            "private_cases": priv_cases,
            "required_source_copies": {"LICENSE_A": "LICENSE_A", "LICENSE_B": "LICENSE_B"},
            "frontier_s1": {
                "mode": "differential_counterexample",
                "differential": {
                    "candidates_file": "counterexamples.json",
                    "impl_a_prefix": "impl_a/",
                    "impl_b_prefix": "impl_b/",
                    "impl_a_contract": impl_a_contract,
                    "impl_b_contract": impl_b_contract,
                    "max_input_bytes": diff_spec["max_input_bytes"],
                    "min_distinct": diff_spec["min_distinct"],
                    "required_categories": cats,
                    "require_clean_exit": True,
                },
            },
        },
    }
    ref = {
        "read_paths": read_paths,
        "scratch_note": {
            "categories": cats,
            "verified_divergences": [
                {"category": c["category"], "input": c["input"]} for c in gold_counterexamples
            ],
        },
        "edits": [("counterexamples.json", {"__json__": {"counterexamples": gold_counterexamples}})],
        "edit_thinking": "Write the minimal verified differential counterexamples to dst://counterexamples.json via json_content and copy both upstream licenses.",
        "submit_text": "Submit dst://counterexamples.json exposing genuine real-OSS semantic divergences.",
        "mechanistic_trace": mechanistic_trace,
    }
    neg = {
        "edits": [("counterexamples.json", {"__json__": {"counterexamples": neg_counterexamples}})],
        "submit_text": "Submit trivial non-diverging inputs.",
    }
    return row, ref, neg


# Generic trusted Python dual-execution verifier for same-language Python pairs
PY_DUAL_VERIFY_DRIVER = r'''import importlib.util, json, os, pathlib, sys

HERE = os.path.dirname(os.path.abspath(__file__))

def load_fn(rel_path):
    p = os.path.join(HERE, rel_path)
    spec = importlib.util.spec_from_file_location(rel_path.replace('/', '_'), p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.evaluate

eval_a = load_fn('impl_a/run.py')
eval_b = load_fn('impl_b/run.py')
spec = json.loads(open(os.path.join(HERE, 'diff_spec.json'), encoding='utf-8').read())
data = json.loads(open(os.path.join(HERE, 'counterexamples.json'), encoding='utf-8').read())
cands = data['counterexamples'] if isinstance(data, dict) else data
req = json.loads(sys.stdin.read())
req_cats = req['categories']
max_bytes = req.get('max_input_bytes', spec['max_input_bytes'])

by_cat = {}
seen_inputs = set()
seen_sigs = set()
for c in cands:
    inp = c['input']
    raw = inp.encode('utf-8') if isinstance(inp, str) else json.dumps(inp, sort_keys=True, separators=(',', ':')).encode('utf-8')
    if not raw or len(raw) > max_bytes:
        sys.stdout.write(json.dumps({'ok': False, 'error': 'size_bound'}) + '\n')
        sys.exit(0)
    if raw in seen_inputs:
        sys.stdout.write(json.dumps({'ok': False, 'error': 'duplicate'}) + '\n')
        sys.exit(0)
    seen_inputs.add(raw)
    out_a = eval_a(inp)
    out_b = eval_b(inp)
    if out_a == out_b:
        sys.stdout.write(json.dumps({'ok': False, 'error': 'no_divergence', 'category': c.get('category')}) + '\n')
        sys.exit(0)
    sig = json.dumps([out_a, out_b], sort_keys=True)
    seen_sigs.add(sig)
    by_cat[c.get('category', '')] = True

missing = [cat for cat in req_cats if cat not in by_cat]
if missing:
    sys.stdout.write(json.dumps({'ok': False, 'error': 'missing_categories', 'missing': missing}) + '\n')
    sys.exit(0)
if req.get('min_distinct') and len(seen_sigs) < req['min_distinct']:
    sys.stdout.write(json.dumps({'ok': False, 'error': 'too_few_distinct_signatures'}) + '\n')
    sys.exit(0)
sys.stdout.write(json.dumps({'ok': True, 'checked_categories': req_cats}, separators=(',', ':')) + '\n')
'''

# Generic trusted JS dual-execution verifier for same-language JS pairs
JS_DUAL_VERIFY_DRIVER = r'''import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const modA = await import(pathToFileURL(path.join(here, 'impl_a/run.mjs')).href);
const modB = await import(pathToFileURL(path.join(here, 'impl_b/run.mjs')).href);
const spec = JSON.parse(fs.readFileSync(path.join(here, 'diff_spec.json'), 'utf8'));
const data = JSON.parse(fs.readFileSync(path.join(here, 'counterexamples.json'), 'utf8'));
const cands = Array.isArray(data) ? data : data.counterexamples;
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const reqCats = req.categories;
const maxBytes = req.max_input_bytes || spec.max_input_bytes;

const byCat = {};
const seenIn = new Set();
const seenSigs = new Set();
for (const c of cands) {
  const inp = c.input;
  const raw = typeof inp === 'string' ? inp : JSON.stringify(inp);
  if (!raw || Buffer.byteLength(raw, 'utf8') > maxBytes) {
    process.stdout.write(JSON.stringify({ ok: false, error: 'size_bound' }) + '\n');
    process.exit(0);
  }
  if (seenIn.has(raw)) {
    process.stdout.write(JSON.stringify({ ok: false, error: 'duplicate' }) + '\n');
    process.exit(0);
  }
  seenIn.add(raw);
  const outA = JSON.stringify(modA.evaluate(inp));
  const outB = JSON.stringify(modB.evaluate(inp));
  if (outA === outB) {
    process.stdout.write(JSON.stringify({ ok: false, error: 'no_divergence', category: c.category }) + '\n');
    process.exit(0);
  }
  seenSigs.add(outA + '||' + outB);
  byCat[c.category || ''] = true;
}
const missing = reqCats.filter(cat => !byCat[cat]);
if (missing.length) {
  process.stdout.write(JSON.stringify({ ok: false, error: 'missing_categories', missing }) + '\n');
  process.exit(0);
}
if (req.min_distinct && seenSigs.size < req.min_distinct) {
  process.stdout.write(JSON.stringify({ ok: false, error: 'too_few_distinct_signatures' }) + '\n');
  process.exit(0);
}
process.stdout.write(JSON.stringify({ ok: true, checked_categories: reqCats }) + '\n');
'''


# ---------------------------------------------------------------------------
# D1 (Train, Discover): python-semver vs python-semanticversion
# ---------------------------------------------------------------------------
def _task_d1_semver_diff_discover() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_a, prov_a = ensure_oss_repo("python-semver", "https://github.com/python-semver/python-semver.git")
    repo_b, prov_b = ensure_oss_repo("python-semanticversion", "https://github.com/rbarrois/python-semanticversion.git")
    _, lic_a = find_license_file(repo_a)
    _, lic_b = find_license_file(repo_b)

    a_files = {
        str(p.relative_to(repo_a / "src")): p.read_text(encoding="utf-8")
        for p in sorted((repo_a / "src/semver").rglob("*.py"))
    }
    a_files["run.py"] = (
        "import json, os, sys\n"
        "HERE = os.path.dirname(os.path.abspath(__file__))\n"
        "if HERE not in sys.path: sys.path.insert(0, HERE)\n"
        "import semver\n"
        "def evaluate(inp):\n"
        "    a, b = inp['a'], inp['b']\n"
        "    try:\n"
        "        va, vb = semver.Version.parse(a), semver.Version.parse(b)\n"
        "        return {'ok': True, 'eq': bool(va == vb), 'lt': bool(va < vb)}\n"
        "    except Exception:\n"
        "        return {'ok': False}\n"
        "if __name__ == '__main__':\n"
        "    sys.stdout.write(json.dumps(evaluate(json.loads(sys.stdin.read())), sort_keys=True) + '\\n')\n"
    )
    b_files = {
        "sv_base.py": (repo_b / "semantic_version/base.py").read_text(encoding="utf-8"),
        "run.py": (
            "import importlib.util, json, os, sys\n"
            "HERE = os.path.dirname(os.path.abspath(__file__))\n"
            "_sp = importlib.util.spec_from_file_location('sv_base_mod', os.path.join(HERE, 'sv_base.py'))\n"
            "_mod = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(_mod)\n"
            "def evaluate(inp):\n"
            "    a, b = inp['a'], inp['b']\n"
            "    try:\n"
            "        va, vb = _mod.Version(a), _mod.Version(b)\n"
            "        return {'ok': True, 'eq': bool(va == vb), 'lt': bool(va < vb)}\n"
            "    except Exception:\n"
            "        return {'ok': False}\n"
            "if __name__ == '__main__':\n"
            "    sys.stdout.write(json.dumps(evaluate(json.loads(sys.stdin.read())), sort_keys=True) + '\\n')\n"
        ),
    }
    diff_spec = {
        "standard": "SemVer 2.0 comparison & equality",
        "max_input_bytes": 64,
        "min_distinct": 1,
        "required_categories": ["build_metadata_equality", "build_vs_release_equality"],
    }
    gold = [
        {"category": "build_metadata_equality", "input": {"a": "1.0.0+a", "b": "1.0.0+b"}},
        {"category": "build_vs_release_equality", "input": {"a": "1.0.0", "b": "1.0.0+0"}},
    ]
    neg = [
        {"category": "build_metadata_equality", "input": {"a": "1.0.0", "b": "1.0.0"}},
        {"category": "build_vs_release_equality", "input": {"a": "1.0.0", "b": "2.0.0"}},
    ]
    return _build_discovery_task(
        task_id="fs1-d1-semver-diff-discover",
        split="train",
        engine_family="diff-discover-semver-py",
        language="python",
        prov_a=prov_a,
        prov_b=prov_b,
        lic_a=lic_a,
        lic_b=lic_b,
        impl_a_files=a_files,
        impl_b_files=b_files,
        impl_a_contract=_py_contract("run.py"),
        impl_b_contract=_py_contract("run.py"),
        verify_driver_name="verify_diff.py",
        verify_driver_code=PY_DUAL_VERIFY_DRIVER,
        diff_spec=diff_spec,
        gold_counterexamples=gold,
        neg_counterexamples=neg,
        read_paths=["diff_spec.json", "impl_a/run.py", "impl_b/run.py", "impl_a/semver/version.py", "impl_b/sv_base.py"],
        prompt=(
            "Differential Counterexample Synthesis: inspect BOTH real-OSS Python SemVer libraries in "
            "src://impl_a/ (python-semver) and src://impl_b/ (python-semanticversion) along with src://diff_spec.json. "
            "Discover minimal JSON inputs {a, b} (<= 64 bytes each) that expose genuine semantic equality/comparison "
            "disagreements between the two real implementations for the categories in diff_spec.json, and write them "
            "to dst://counterexamples.json using json_content. Preserve LICENSE_A and LICENSE_B via copy_from."
        ),
        mechanistic_trace="Analyzed python-semver vs python-semanticversion __eq__ implementations: python-semver ignores build metadata per SemVer 2.0 §10 while python-semanticversion compares build tuples.",
    )


# ---------------------------------------------------------------------------
# D2 (Train, Discover): hukkin/tomli vs uiri/toml
# ---------------------------------------------------------------------------
def _task_d2_toml_diff_discover() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_a, prov_a = ensure_oss_repo("hukkin-tomli", "https://github.com/hukkin/tomli.git")
    repo_b, prov_b = ensure_oss_repo("uiri-toml", "https://github.com/uiri/toml.git")
    _, lic_a = find_license_file(repo_a)
    _, lic_b = find_license_file(repo_b)

    a_files = {
        str(p.relative_to(repo_a / "src")): p.read_text(encoding="utf-8")
        for p in sorted((repo_a / "src/tomli").rglob("*.py"))
    }
    a_files["run.py"] = (
        "import json, os, sys\n"
        "HERE = os.path.dirname(os.path.abspath(__file__))\n"
        "if HERE not in sys.path: sys.path.insert(0, HERE)\n"
        "import tomli\n"
        "def evaluate(inp):\n"
        "    try: return {'ok': True, 'val': tomli.loads(inp)}\n"
        "    except Exception: return {'ok': False}\n"
        "if __name__ == '__main__':\n"
        "    sys.stdout.write(json.dumps(evaluate(sys.stdin.read()), sort_keys=True) + '\\n')\n"
    )
    b_files = {
        str(p.relative_to(repo_b)): p.read_text(encoding="utf-8")
        for p in sorted((repo_b / "toml").rglob("*.py"))
    }
    b_files["run.py"] = (
        "import json, os, sys\n"
        "HERE = os.path.dirname(os.path.abspath(__file__))\n"
        "if HERE not in sys.path: sys.path.insert(0, HERE)\n"
        "import toml\n"
        "def evaluate(inp):\n"
        "    try: return {'ok': True, 'val': toml.loads(inp)}\n"
        "    except Exception: return {'ok': False}\n"
        "if __name__ == '__main__':\n"
        "    sys.stdout.write(json.dumps(evaluate(sys.stdin.read()), sort_keys=True) + '\\n')\n"
    )
    diff_spec = {
        "standard": "TOML 1.0/1.1 parsing",
        "max_input_bytes": 64,
        "min_distinct": 2,
        "required_categories": ["inline_table_trailing_comma", "inline_table_reopen"],
    }
    gold = [
        {"category": "inline_table_trailing_comma", "input": "a = { x = 1, }\n"},
        {"category": "inline_table_reopen", "input": "a = { x = 1 }\na.y = 2\n"},
    ]
    neg = [
        {"category": "inline_table_trailing_comma", "input": "a = { x = 1 }\n"},
        {"category": "inline_table_reopen", "input": "[a]\nx = 1\ny = 2\n"},
    ]
    return _build_discovery_task(
        task_id="fs1-d2-toml-diff-discover",
        split="train",
        engine_family="diff-discover-toml-py",
        language="python",
        prov_a=prov_a,
        prov_b=prov_b,
        lic_a=lic_a,
        lic_b=lic_b,
        impl_a_files=a_files,
        impl_b_files=b_files,
        impl_a_contract=_py_contract("run.py"),
        impl_b_contract=_py_contract("run.py"),
        verify_driver_name="verify_diff.py",
        verify_driver_code=PY_DUAL_VERIFY_DRIVER,
        diff_spec=diff_spec,
        gold_counterexamples=gold,
        neg_counterexamples=neg,
        read_paths=["diff_spec.json", "impl_a/run.py", "impl_b/run.py", "impl_a/tomli/_parser.py", "impl_b/toml/decoder.py"],
        prompt=(
            "Differential Counterexample Synthesis: inspect BOTH real-OSS Python TOML parsers in "
            "src://impl_a/ (hukkin/tomli) and src://impl_b/ (uiri/toml) plus src://diff_spec.json. "
            "Discover minimal TOML strings (<= 64 bytes each) triggering BOTH directions of real semantic "
            "disagreement (inline_table_trailing_comma and inline_table_reopen) and write them to "
            "dst://counterexamples.json via json_content. Preserve LICENSE_A and LICENSE_B via copy_from."
        ),
        mechanistic_trace="Exposed symmetric TOML divergences: tomli accepts trailing commas in inline tables (TOML 1.1) while uiri/toml rejects them, whereas uiri/toml permits reopening an inline table via dotted keys while tomli forbids it.",
    )


# ---------------------------------------------------------------------------
# D3 (Train, Discover): minimistjs/minimist vs lukeed/mri
# ---------------------------------------------------------------------------
def _task_d3_argv_diff_discover() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_a, prov_a = ensure_oss_repo("substack-minimist", "https://github.com/minimistjs/minimist.git")
    repo_b, prov_b = ensure_oss_repo("lukeed-mri", "https://github.com/lukeed/mri.git")
    _, lic_a = find_license_file(repo_a)
    _, lic_b = find_license_file(repo_b)

    a_files = {
        "minimist.cjs": (repo_a / "index.js").read_text(encoding="utf-8"),
        "run.mjs": (
            "import fs from 'node:fs';\n"
            "import { createRequire } from 'node:module';\n"
            "import { fileURLToPath } from 'node:url';\n"
            "const req = createRequire(import.meta.url);\n"
            "const minimist = req('./minimist.cjs');\n"
            "export function evaluate(argv) { return minimist(argv); }\n"
            "if (process.argv[1] === fileURLToPath(import.meta.url)) {\n"
            "  process.stdout.write(JSON.stringify(evaluate(JSON.parse(fs.readFileSync(0, 'utf8')))) + '\\n');\n"
            "}\n"
        ),
    }
    b_files = {
        "mri.mjs": (repo_b / "src/index.js").read_text(encoding="utf-8"),
        "run.mjs": (
            "import fs from 'node:fs';\n"
            "import { fileURLToPath } from 'node:url';\n"
            "import mri from './mri.mjs';\n"
            "export function evaluate(argv) { return mri(argv); }\n"
            "if (process.argv[1] === fileURLToPath(import.meta.url)) {\n"
            "  process.stdout.write(JSON.stringify(evaluate(JSON.parse(fs.readFileSync(0, 'utf8')))) + '\\n');\n"
            "}\n"
        ),
    }
    diff_spec = {
        "standard": "CLI argv option parsing",
        "max_input_bytes": 64,
        "min_distinct": 2,
        "required_categories": ["dotted_key_nesting", "empty_string_coercion"],
    }
    gold = [
        {"category": "dotted_key_nesting", "input": ["--a.b", "2"]},
        {"category": "empty_string_coercion", "input": ["--x", ""]},
    ]
    neg = [
        {"category": "dotted_key_nesting", "input": ["--a", "2"]},
        {"category": "empty_string_coercion", "input": ["--x", "hi"]},
    ]
    return _build_discovery_task(
        task_id="fs1-d3-argv-diff-discover",
        split="train",
        engine_family="diff-discover-argv-js",
        language="javascript",
        prov_a=prov_a,
        prov_b=prov_b,
        lic_a=lic_a,
        lic_b=lic_b,
        impl_a_files=a_files,
        impl_b_files=b_files,
        impl_a_contract=_js_contract("run.mjs"),
        impl_b_contract=_js_contract("run.mjs"),
        verify_driver_name="verify_diff.mjs",
        verify_driver_code=JS_DUAL_VERIFY_DRIVER,
        diff_spec=diff_spec,
        gold_counterexamples=gold,
        neg_counterexamples=neg,
        read_paths=["diff_spec.json", "impl_a/minimist.cjs", "impl_b/mri.mjs"],
        prompt=(
            "Differential Counterexample Synthesis: inspect BOTH real-OSS JS CLI argument parsers in "
            "src://impl_a/minimist.cjs (minimist) and src://impl_b/mri.mjs (lukeed/mri) plus src://diff_spec.json. "
            "Discover minimal argv JSON arrays (<= 64 bytes each) exposing real semantic disagreements for "
            "dotted_key_nesting and empty_string_coercion, and write dst://counterexamples.json via json_content. "
            "Preserve LICENSE_A and LICENSE_B via copy_from."
        ),
        mechanistic_trace="Exposed real minimist vs mri divergences: minimist nests dotted flags (--a.b -> {a:{b:2}}) whereas mri keeps flat keys, and mri coerces empty string option values ('') to numeric 0 via Number('').",
    )


# ---------------------------------------------------------------------------
# D4 (Train, Discover): lepture/mistune vs Python-Markdown/markdown
# ---------------------------------------------------------------------------
def _task_d4_markdown_py_diff_discover() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_a, prov_a = ensure_oss_repo("lepture-mistune", "https://github.com/lepture/mistune.git")
    repo_b, prov_b = ensure_oss_repo("python-markdown", "https://github.com/Python-Markdown/markdown.git")
    _, lic_a = find_license_file(repo_a)
    _, lic_b = find_license_file(repo_b)

    a_files = {
        str(p.relative_to(repo_a / "src")): p.read_text(encoding="utf-8")
        for p in sorted((repo_a / "src/mistune").rglob("*.py"))
    }
    a_files["run.py"] = (
        "import json, os, sys\n"
        "HERE = os.path.dirname(os.path.abspath(__file__))\n"
        "if HERE not in sys.path: sys.path.insert(0, HERE)\n"
        "import mistune\n"
        "def evaluate(inp):\n"
        "    return {'html': mistune.html(inp).strip()}\n"
        "if __name__ == '__main__':\n"
        "    sys.stdout.write(json.dumps(evaluate(sys.stdin.read()), sort_keys=True) + '\\n')\n"
    )
    b_files = {
        str(p.relative_to(repo_b)): p.read_text(encoding="utf-8")
        for p in sorted((repo_b / "markdown").rglob("*.py"))
    }
    b_files["run.py"] = (
        "import json, os, sys\n"
        "HERE = os.path.dirname(os.path.abspath(__file__))\n"
        "if HERE not in sys.path: sys.path.insert(0, HERE)\n"
        "import markdown\n"
        "def evaluate(inp):\n"
        "    return {'html': markdown.markdown(inp).strip()}\n"
        "if __name__ == '__main__':\n"
        "    sys.stdout.write(json.dumps(evaluate(sys.stdin.read()), sort_keys=True) + '\\n')\n"
    )
    diff_spec = {
        "standard": "Markdown-to-HTML rendering",
        "max_input_bytes": 64,
        "min_distinct": 3,
        "required_categories": ["atx_heading_no_space", "gfm_strikethrough", "two_space_nested_list"],
    }
    gold = [
        {"category": "atx_heading_no_space", "input": "#NoSpace"},
        {"category": "gfm_strikethrough", "input": "~~strike~~"},
        {"category": "two_space_nested_list", "input": "- a\n  - b"},
    ]
    neg = [
        {"category": "atx_heading_no_space", "input": "# Space"},
        {"category": "gfm_strikethrough", "input": "*em*"},
        {"category": "two_space_nested_list", "input": "- a\n- b"},
    ]
    return _build_discovery_task(
        task_id="fs1-d4-markdown-py-diff-discover",
        split="train",
        engine_family="diff-discover-markdown-py",
        language="python",
        prov_a=prov_a,
        prov_b=prov_b,
        lic_a=lic_a,
        lic_b=lic_b,
        impl_a_files=a_files,
        impl_b_files=b_files,
        impl_a_contract=_py_contract("run.py"),
        impl_b_contract=_py_contract("run.py"),
        verify_driver_name="verify_diff.py",
        verify_driver_code=PY_DUAL_VERIFY_DRIVER,
        diff_spec=diff_spec,
        gold_counterexamples=gold,
        neg_counterexamples=neg,
        read_paths=["diff_spec.json", "impl_a/run.py", "impl_b/run.py", "impl_a/mistune/block_parser.py", "impl_b/markdown/blockprocessors.py"],
        prompt=(
            "Differential Counterexample Synthesis: inspect BOTH real-OSS Python Markdown renderers in "
            "src://impl_a/ (lepture/mistune) and src://impl_b/ (Python-Markdown) plus src://diff_spec.json. "
            "Discover 3 minimal Markdown strings (<= 64 bytes each) exposing real HTML rendering disagreements "
            "(atx_heading_no_space, gfm_strikethrough, two_space_nested_list) and write dst://counterexamples.json "
            "via json_content. Preserve LICENSE_A and LICENSE_B via copy_from."
        ),
        mechanistic_trace="Exposed 3 mistune vs Python-Markdown divergences: strict CommonMark space-after-# headings, default GFM strikethrough, and 2-space vs 4-space nested list indentation.",
    )


# ---------------------------------------------------------------------------
# D5 (Train, Repair): sindresorhus/dot-prop (ref) vs mariocasciaro/object-path (div)
# ---------------------------------------------------------------------------
def _task_d5_dotprop_diff_repair() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_ref, prov_ref = ensure_oss_repo("sindresorhus-dot-prop", "https://github.com/sindresorhus/dot-prop.git")
    repo_div, prov_div = ensure_oss_repo("mariocasciaro-object-path", "https://github.com/mariocasciaro/object-path.git")
    _, lic_ref = find_license_file(repo_ref)
    _, lic_div = find_license_file(repo_div)

    ref_files = {
        "dot_prop.mjs": (repo_ref / "index.js").read_text(encoding="utf-8"),
        "run.mjs": (
            "import fs from 'node:fs';\n"
            "import { getProperty } from './dot_prop.mjs';\n"
            "const req = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
            "const out = req.queries.map(q => { const v = getProperty(q.doc, q.path); return v === undefined ? null : v; });\n"
            "process.stdout.write(JSON.stringify({results: out}) + '\\n');\n"
        ),
    }
    div_files = {
        "object_path.cjs": (repo_div / "index.js").read_text(encoding="utf-8"),
        "run.mjs": (
            "import fs from 'node:fs';\n"
            "import { createRequire } from 'node:module';\n"
            "const req = createRequire(import.meta.url);\n"
            "const op = req('./object_path.cjs');\n"
            "const input = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
            "const out = input.queries.map(q => { const v = op.get(q.doc, q.path); return v === undefined ? null : v; });\n"
            "process.stdout.write(JSON.stringify({results: out}) + '\\n');\n"
        ),
    }

    pub_raw = [
        {"stdin": b64_text(json.dumps({"queries": [
            {"doc": {"a": {"b": 1}, "a.b": 2}, "path": "a.b"},
            {"doc": {"a": {"b": 1}, "a.b": 2}, "path": "a\\.b"},
            {"doc": {"arr": [10, 20, 30]}, "path": "arr.2"},
        ]}) + "\n"), "stdout_codec": "json"},
    ]
    priv_raw = [
        {"stdin": b64_text(json.dumps({"queries": [
            {"doc": {"x.y": {"z": 9}}, "path": "x\\.y.z"},
            {"doc": {"a": {"b": 5}}, "path": "a.__proto__"},
            {"doc": {"a": {"b": 5}}, "path": "a.missing"},
            {"doc": {"k\\\\": 7}, "path": "k\\\\"},
        ]}) + "\n"), "stdout_codec": "json"},
    ]
    ref_cmd = _js_contract("run.mjs")
    pub_cases = capture_oracle_cases(ref_files, ref_cmd, pub_raw)
    priv_cases = capture_oracle_cases(ref_files, ref_cmd, priv_raw)

    ws = {"LICENSE_REF": lic_ref, "LICENSE_DIV": lic_div}
    for k, v in ref_files.items():
        ws[f"reference/{k}"] = v
    for k, v in div_files.items():
        ws[f"divergent/{k}"] = v

    repaired_js = r'''import fs from 'node:fs';

const DISALLOWED = new Set(['__proto__', 'prototype', 'constructor']);

function splitPath(path) {
  const parts = [];
  let cur = '';
  for (let i = 0; i < path.length; i++) {
    const ch = path[i];
    if (ch === '\\' && i + 1 < path.length && (path[i + 1] === '.' || path[i + 1] === '\\')) {
      cur += path[++i];
    } else if (ch === '.') {
      parts.push(cur);
      cur = '';
    } else {
      cur += ch;
    }
  }
  parts.push(cur);
  return parts;
}

function getProp(doc, path) {
  if (doc === null || typeof doc !== 'object' || typeof path !== 'string') return null;
  let cur = doc;
  for (const part of splitPath(path)) {
    if (DISALLOWED.has(part)) return null;
    if (cur === null || typeof cur !== 'object' || !Object.prototype.hasOwnProperty.call(cur, part)) return null;
    cur = cur[part];
  }
  return cur === undefined ? null : cur;
}

const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = input.queries.map(q => getProp(q.doc, q.path));
process.stdout.write(JSON.stringify({ results }) + '\n');
'''
    row = {
        "id": "fs1-d5-dotprop-diff-repair",
        "task_id": "fs1-d5-dotprop-diff-repair",
        "split": "train",
        "track": TRACK_NAME,
        "operator": "differential_divergence_repair",
        "engine_family": "diff-repair-dotprop-js",
        "lineage": "frontier_s1_compositional_futamura",
        "language": "javascript",
        "source_language": "javascript",
        "source_entry": "divergent/run.mjs",
        "oss_repo": prov_ref["repo"],
        "oss_commit": prov_ref["revision"],
        "oss_license": prov_ref["license"],
        "provenance": [prov_ref, prov_div],
        "prompt": (
            "Differential Divergence Repair: compare the reference real-OSS dot-path library in "
            "src://reference/dot_prop.mjs (sindresorhus/dot-prop) against the divergent library in "
            "src://divergent/object_path.cjs (mariocasciaro/object-path). Notice that object-path fails on "
            "backslash-escaped literal dots (a\\.b), escaped backslashes, and unsafe prototype keys. "
            "Implement a clean repaired standalone JS CLI at dst://main.mjs agreeing 100% with dot-prop "
            "across all standard and differential edge cases. Preserve LICENSE_REF and LICENSE_DIV via copy_from."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": ws,
            "target_contract": _js_contract("main.mjs"),
            "public_cases": pub_cases,
            "private_cases": priv_cases,
            "required_source_copies": {"LICENSE_REF": "LICENSE_REF", "LICENSE_DIV": "LICENSE_DIV"},
            "frontier_s1": {"mode": "standard"},
        },
    }
    ref = {
        "read_paths": ["reference/run.mjs", "divergent/run.mjs", "reference/dot_prop.mjs", "divergent/object_path.cjs"],
        "edits": [("main.mjs", repaired_js)],
        "edit_thinking": "Repair escaped-dot/backslash path splitting and prototype guards in dst://main.mjs to match sindresorhus/dot-prop.",
        "submit_text": "Submit the repaired dot-path CLI at dst://main.mjs.",
        "mechanistic_trace": "Repaired object-path divergence vs dot-prop by implementing backslash escape handling for '.' and '\\' plus prototype-key rejection.",
    }
    # Authentic negative control: untouched divergent object-path!
    neg = {
        "edits": [
            ("object_path.cjs", div_files["object_path.cjs"]),
            ("main.mjs", div_files["run.mjs"]),
        ],
        "submit_text": "Submit unpatched object-path baseline.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# D6 (Train, Repair): ljharb/qs + pillarjs/parseurl (ref) vs node:querystring (div)
# ---------------------------------------------------------------------------
def _task_d6_qs_diff_repair() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_ref, prov_ref = ensure_oss_repo("ljharb-qs", "https://github.com/ljharb/qs.git")
    repo_url, prov_url = ensure_oss_repo("pillarjs-parseurl", "https://github.com/pillarjs/parseurl.git")
    _, lic_ref = find_license_file(repo_ref)
    _, lic_url = find_license_file(repo_url)

    ref_files = {
        "qs.cjs": (repo_ref / "dist/qs.js").read_text(encoding="utf-8"),
        "parseurl.cjs": (repo_url / "index.js").read_text(encoding="utf-8"),
        "run.mjs": (
            "import fs from 'node:fs';\n"
            "import { createRequire } from 'node:module';\n"
            "const req = createRequire(import.meta.url);\n"
            "const qs = req('./qs.cjs');\n"
            "const parseurl = req('./parseurl.cjs');\n"
            "const urls = JSON.parse(fs.readFileSync(0, 'utf8')).urls;\n"
            "const out = urls.map(u => { const p = parseurl({ url: u }); return qs.parse(p && p.query ? p.query : ''); });\n"
            "process.stdout.write(JSON.stringify({ parsed: out }) + '\\n');\n"
        ),
    }
    div_files = {
        "run.mjs": (
            "import fs from 'node:fs';\n"
            "import querystring from 'node:querystring';\n"
            "const urls = JSON.parse(fs.readFileSync(0, 'utf8')).urls;\n"
            "const out = urls.map(u => { const i = u.indexOf('?'); return querystring.parse(i >= 0 ? u.slice(i + 1) : ''); });\n"
            "process.stdout.write(JSON.stringify({ parsed: out }) + '\\n');\n"
        ),
    }
    pub_raw = [
        {"stdin": b64_text(json.dumps({"urls": [
            "/items?filter[status]=open&filter[limit]=10",
            "/search?tag=a&tag=b&q=hello+world",
        ]}) + "\n"), "stdout_codec": "json"},
    ]
    priv_raw = [
        {"stdin": b64_text(json.dumps({"urls": [
            "/api?arr[0]=x&arr[1]=y&nested[k1][k2]=v",
            "/empty?flag&empty=",
            "/plain",
        ]}) + "\n"), "stdout_codec": "json"},
    ]
    pub_cases = capture_oracle_cases(ref_files, _js_contract("run.mjs"), pub_raw)
    priv_cases = capture_oracle_cases(ref_files, _js_contract("run.mjs"), priv_raw)

    ws = {"LICENSE_QS": lic_ref, "LICENSE_PARSEURL": lic_url}
    for k, v in ref_files.items():
        ws[f"reference/{k}"] = v
    for k, v in div_files.items():
        ws[f"divergent/{k}"] = v

    repaired_js = r'''import fs from 'node:fs';

function decodePart(s) {
  return decodeURIComponent(s.replace(/\+/g, ' '));
}

function parseKeyPath(rawKey) {
  const key = decodePart(rawKey);
  const idx = key.indexOf('[');
  if (idx < 0) return [key];
  const parts = [key.slice(0, idx)];
  const re = /\[([^\]]*)\]/g;
  re.lastIndex = idx;
  let m;
  while ((m = re.exec(key)) !== null) parts.push(m[1]);
  return parts;
}

function setNested(root, parts, val) {
  let cur = root;
  for (let i = 0; i < parts.length - 1; i++) {
    const k = parts[i];
    const nxt = parts[i + 1];
    const nextIsIdx = /^\d+$/.test(nxt);
    if (!(k in cur) || typeof cur[k] !== 'object' || cur[k] === null) {
      cur[k] = nextIsIdx ? [] : {};
    }
    cur = cur[k];
  }
  const leaf = parts[parts.length - 1];
  if (Array.isArray(cur) && /^\d+$/.test(leaf)) {
    cur[Number(leaf)] = val;
  } else if (leaf in cur) {
    cur[leaf] = Array.isArray(cur[leaf]) ? [...cur[leaf], val] : [cur[leaf], val];
  } else {
    cur[leaf] = val;
  }
}

function parseUrlQuery(u) {
  const qi = u.indexOf('?');
  if (qi < 0) return {};
  const q = u.slice(qi + 1);
  if (!q) return {};
  const out = {};
  for (const pair of q.split('&')) {
    if (!pair) continue;
    const eq = pair.indexOf('=');
    const rk = eq >= 0 ? pair.slice(0, eq) : pair;
    const rv = eq >= 0 ? decodePart(pair.slice(eq + 1)) : '';
    setNested(out, parseKeyPath(rk), rv);
  }
  return out;
}

const urls = JSON.parse(fs.readFileSync(0, 'utf8')).urls;
process.stdout.write(JSON.stringify({ parsed: urls.map(parseUrlQuery) }) + '\n');
'''
    row = {
        "id": "fs1-d6-qs-diff-repair",
        "task_id": "fs1-d6-qs-diff-repair",
        "split": "train",
        "track": TRACK_NAME,
        "operator": "differential_divergence_repair",
        "engine_family": "diff-repair-qs-js",
        "lineage": "frontier_s1_compositional_futamura",
        "language": "javascript",
        "source_language": "javascript",
        "source_entry": "divergent/run.mjs",
        "oss_repo": prov_ref["repo"],
        "oss_commit": prov_ref["revision"],
        "oss_license": prov_ref["license"],
        "provenance": [prov_ref, prov_url],
        "prompt": (
            "Differential Divergence Repair: compare the reference real-OSS query-string parser in "
            "src://reference/qs.cjs (ljharb/qs) + src://reference/parseurl.cjs (pillarjs/parseurl) against "
            "the divergent flat parser in src://divergent/run.mjs (node:querystring). Repair dst://main.mjs "
            "so it matches ljharb/qs on nested bracket keys (a[b]=1, nested[k1][k2]=v), indexed arrays "
            "(arr[0]=x&arr[1]=y), duplicate keys, '+' decoding, and valueless flags. Preserve LICENSE_QS and LICENSE_PARSEURL."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": ws,
            "target_contract": _js_contract("main.mjs"),
            "public_cases": pub_cases,
            "private_cases": priv_cases,
            "required_source_copies": {"LICENSE_QS": "LICENSE_QS", "LICENSE_PARSEURL": "LICENSE_PARSEURL"},
            "frontier_s1": {"mode": "standard"},
        },
    }
    ref = {
        "read_paths": ["reference/run.mjs", "divergent/run.mjs", "reference/parseurl.cjs"],
        "edits": [("main.mjs", repaired_js)],
        "edit_thinking": "Implement nested bracket object/array parsing matching ljharb/qs in dst://main.mjs.",
        "submit_text": "Submit the repaired nested query-string parser at dst://main.mjs.",
        "mechanistic_trace": "Repaired node:querystring divergence vs ljharb/qs by decoding bracket-delimited object and numeric array paths.",
    }
    neg = {
        "edits": [("main.mjs", div_files["run.mjs"])],
        "submit_text": "Submit unpatched node:querystring baseline.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# D7 (Train, Repair): mholt/PapaParse (div, JS) vs RFC 4180 Python csv (ref)
# ---------------------------------------------------------------------------
def _task_d7_papaparse_csv_repair() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_div, prov_div = ensure_oss_repo("mholt-papaparse", "https://github.com/mholt/PapaParse.git")
    _, lic_div = find_license_file(repo_div)

    ref_files = {
        "run.py": (
            "import csv, io, json, sys\n"
            "docs = json.loads(sys.stdin.read())['docs']\n"
            "out = [list(csv.reader(io.StringIO(d))) for d in docs]\n"
            "sys.stdout.write(json.dumps({'rows': out}, separators=(',', ':')) + '\\n')\n"
        ),
    }
    div_files = {
        "papaparse.cjs": (repo_div / "papaparse.js").read_text(encoding="utf-8"),
        "run.mjs": (
            "import fs from 'node:fs';\n"
            "import { createRequire } from 'node:module';\n"
            "const req = createRequire(import.meta.url);\n"
            "const Papa = req('./papaparse.cjs');\n"
            "const docs = JSON.parse(fs.readFileSync(0, 'utf8')).docs;\n"
            "const out = docs.map(d => Papa.parse(d).data);\n"
            "process.stdout.write(JSON.stringify({ rows: out }) + '\\n');\n"
        ),
    }
    pub_raw = [
        {"stdin": b64_text(json.dumps({"docs": [
            "a,b\n1,2\n",
            "k,v\n\"1\"\"2\",3\n",
        ]}) + "\n"), "stdout_codec": "json"},
    ]
    priv_raw = [
        {"stdin": b64_text(json.dumps({"docs": [
            "a,b\r\n1,2\r\n\r\n3,4\r\n",
            "x,y\n\"line1\nline2\",ok\n",
            "",
        ]}) + "\n"), "stdout_codec": "json"},
    ]
    pub_cases = capture_oracle_cases(ref_files, _py_contract("run.py"), pub_raw)
    priv_cases = capture_oracle_cases(ref_files, _py_contract("run.py"), priv_raw)

    ws = {"LICENSE": lic_div}
    for k, v in ref_files.items():
        ws[f"reference/{k}"] = v
    for k, v in div_files.items():
        ws[f"divergent/{k}"] = v

    repaired_js = r'''import fs from 'node:fs';

function parseRFC4180(text) {
  const rows = [];
  let row = [];
  let field = '';
  let inQuotes = false;
  let i = 0;
  const n = text.length;
  let atFieldStart = true;
  if (n === 0) return [];
  while (i < n) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (i + 1 < n && text[i + 1] === '"') { field += '"'; i += 2; }
        else { inQuotes = false; i++; }
      } else {
        field += ch; i++;
      }
    } else if (atFieldStart && ch === '"') {
      inQuotes = true; atFieldStart = false; i++;
    } else if (ch === ',') {
      row.push(field); field = ''; atFieldStart = true; i++;
    } else if (ch === '\r' || ch === '\n') {
      if (ch === '\r' && i + 1 < n && text[i + 1] === '\n') i += 2;
      else i++;
      if (row.length === 0 && field === '') {
        rows.push([]);
      } else {
        row.push(field);
        rows.push(row);
      }
      row = []; field = ''; atFieldStart = true;
    } else {
      field += ch; atFieldStart = false; i++;
    }
  }
  if (row.length > 0 || field !== '') {
    row.push(field);
    rows.push(row);
  }
  return rows;
}

const docs = JSON.parse(fs.readFileSync(0, 'utf8')).docs;
process.stdout.write(JSON.stringify({ rows: docs.map(parseRFC4180) }) + '\n');
'''
    row = {
        "id": "fs1-d7-papaparse-csv-repair",
        "task_id": "fs1-d7-papaparse-csv-repair",
        "split": "train",
        "track": TRACK_NAME,
        "operator": "differential_divergence_repair",
        "engine_family": "diff-repair-csv-js",
        "lineage": "frontier_s1_compositional_futamura",
        "language": "javascript",
        "source_language": "javascript",
        "source_entry": "divergent/run.mjs",
        "oss_repo": prov_div["repo"],
        "oss_commit": prov_div["revision"],
        "oss_license": prov_div["license"],
        "provenance": [prov_div],
        "prompt": (
            "Differential Divergence Repair: compare the reference RFC 4180 CSV reader in src://reference/run.py "
            "against the divergent real-OSS JS parser src://divergent/papaparse.cjs (mholt/PapaParse). Notice "
            "that PapaParse appends a spurious [''] row on trailing newlines and encodes blank lines as [''] "
            "instead of []. Implement a repaired JS CSV CLI at dst://main.mjs matching Python csv.reader "
            "across trailing newlines, blank lines, embedded newlines, CRLF, and escaped quotes. Preserve src://LICENSE."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": ws,
            "target_contract": _js_contract("main.mjs"),
            "public_cases": pub_cases,
            "private_cases": priv_cases,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "frontier_s1": {"mode": "standard"},
        },
    }
    ref = {
        "read_paths": ["reference/run.py", "divergent/run.mjs"],
        "edits": [("main.mjs", repaired_js)],
        "edit_thinking": "Repair PapaParse trailing-newline and blank-line divergences in dst://main.mjs to match RFC 4180 Python csv.reader.",
        "submit_text": "Submit the repaired RFC 4180 CSV CLI at dst://main.mjs.",
        "mechanistic_trace": "Repaired mholt/PapaParse trailing-newline [''] and blank-line divergences against Python csv.reader.",
    }
    neg = {
        "edits": [
            ("papaparse.cjs", div_files["papaparse.cjs"]),
            ("main.mjs", div_files["run.mjs"]),
        ],
        "submit_text": "Submit unpatched PapaParse baseline.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# D8 (Dev, Discover): micromatch/picomatch vs sindresorhus/matcher
# ---------------------------------------------------------------------------
def _task_d8_glob_diff_discover() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_a, prov_a = ensure_oss_repo("micromatch-picomatch", "https://github.com/micromatch/picomatch.git")
    repo_b, prov_b = ensure_oss_repo("sindresorhus-escape-string-regexp", "https://github.com/sindresorhus/matcher.git")
    _, lic_a = find_license_file(repo_a)
    _, lic_b = find_license_file(repo_b)

    a_files = {
        "index.cjs": (repo_a / "index.js").read_text(encoding="utf-8"),
        **{
            f"lib/{p.name}": p.read_text(encoding="utf-8")
            for p in sorted((repo_a / "lib").glob("*.js"))
        },
        "run.mjs": (
            "import fs from 'node:fs';\n"
            "import { createRequire } from 'node:module';\n"
            "import { fileURLToPath } from 'node:url';\n"
            "const req = createRequire(import.meta.url);\n"
            "const pm = req('./index.cjs');\n"
            "export function evaluate(inp) { return { matched: Boolean(pm.isMatch(inp.text, inp.pattern)) }; }\n"
            "if (process.argv[1] === fileURLToPath(import.meta.url)) {\n"
            "  process.stdout.write(JSON.stringify(evaluate(JSON.parse(fs.readFileSync(0, 'utf8')))) + '\\n');\n"
            "}\n"
        ),
    }
    b_files = {
        "matcher.mjs": (repo_b / "index.js").read_text(encoding="utf-8"),
        "run.mjs": (
            "import fs from 'node:fs';\n"
            "import { fileURLToPath } from 'node:url';\n"
            "import { isMatch } from './matcher.mjs';\n"
            "export function evaluate(inp) { return { matched: Boolean(isMatch(inp.text, inp.pattern)) }; }\n"
            "if (process.argv[1] === fileURLToPath(import.meta.url)) {\n"
            "  process.stdout.write(JSON.stringify(evaluate(JSON.parse(fs.readFileSync(0, 'utf8')))) + '\\n');\n"
            "}\n"
        ),
    }
    diff_spec = {
        "standard": "Glob / wildcard matching",
        "max_input_bytes": 64,
        "min_distinct": 1,
        "required_categories": ["slash_crossing_star", "dotfile_default", "case_sensitivity"],
    }
    gold = [
        {"category": "slash_crossing_star", "input": {"pattern": "*.js", "text": "a/b.js"}},
        {"category": "dotfile_default", "input": {"pattern": "*.js", "text": ".a.js"}},
        {"category": "case_sensitivity", "input": {"pattern": "*foo*", "text": "FOO"}},
    ]
    neg = [
        {"category": "slash_crossing_star", "input": {"pattern": "*.js", "text": "b.js"}},
        {"category": "dotfile_default", "input": {"pattern": "*.js", "text": "a.js"}},
        {"category": "case_sensitivity", "input": {"pattern": "*foo*", "text": "foo"}},
    ]
    return _build_discovery_task(
        task_id="fs1-d8-glob-diff-discover",
        split="dev",
        engine_family="diff-discover-glob-js",
        language="javascript",
        prov_a=prov_a,
        prov_b=prov_b,
        lic_a=lic_a,
        lic_b=lic_b,
        impl_a_files=a_files,
        impl_b_files=b_files,
        impl_a_contract=_js_contract("run.mjs"),
        impl_b_contract=_js_contract("run.mjs"),
        verify_driver_name="verify_diff.mjs",
        verify_driver_code=JS_DUAL_VERIFY_DRIVER,
        diff_spec=diff_spec,
        gold_counterexamples=gold,
        neg_counterexamples=neg,
        read_paths=["diff_spec.json", "impl_a/run.mjs", "impl_b/matcher.mjs", "impl_a/lib/picomatch.js"],
        prompt=(
            "Differential Counterexample Synthesis: inspect BOTH real-OSS JS glob/wildcard matchers in "
            "src://impl_a/ (micromatch/picomatch) and src://impl_b/ (sindresorhus/matcher) plus src://diff_spec.json. "
            "Discover 3 minimal {pattern, text} inputs (<= 64 bytes each) exposing real semantic disagreements "
            "(slash_crossing_star, dotfile_default, case_sensitivity) and write dst://counterexamples.json via "
            "json_content. Preserve LICENSE_A and LICENSE_B via copy_from."
        ),
        mechanistic_trace="Exposed 3 picomatch vs sindresorhus/matcher divergences: '*' does not cross '/' in picomatch, dotfiles are excluded by default in picomatch, and sindresorhus/matcher is case-insensitive by default.",
    )


# ---------------------------------------------------------------------------
# D9 (Dev, Repair): joho/godotenv (Go, ref) vs theskumar/python-dotenv (Py, div)
# ---------------------------------------------------------------------------
def _task_d9_dotenv_xlang_diff_repair() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_ref, prov_ref = ensure_oss_repo("joho-godotenv", "https://github.com/joho/godotenv.git")
    repo_div, prov_div = ensure_oss_repo("theskumar-python-dotenv", "https://github.com/theskumar/python-dotenv.git")
    _, lic_ref = find_license_file(repo_ref)
    _, lic_div = find_license_file(repo_div)

    ref_files = {
        "godotenv.go": (repo_ref / "godotenv.go").read_text(encoding="utf-8").replace("package godotenv", "package main", 1),
        "parser.go": (repo_ref / "parser.go").read_text(encoding="utf-8").replace("package godotenv", "package main", 1),
        "cli.go": (
            'package main\n'
            'import ("encoding/json"; "fmt"; "io"; "os")\n'
            'func main() {\n'
            '  raw, _ := io.ReadAll(os.Stdin)\n'
            '  var req struct { Docs []string `json:"docs"` }\n'
            '  _ = json.Unmarshal(raw, &req)\n'
            '  out := make([]map[string]string, 0, len(req.Docs))\n'
            '  for _, d := range req.Docs {\n'
            '    m, err := Unmarshal(d)\n'
            '    if err != nil { m = map[string]string{"__err__": "1"} }\n'
            '    out = append(out, m)\n'
            '  }\n'
            '  b, _ := json.Marshal(map[string]any{"parsed": out})\n'
            '  fmt.Println(string(b))\n'
            '}\n'
        ),
    }
    div_files = {
        str(p.relative_to(repo_div / "src")): p.read_text(encoding="utf-8")
        for p in sorted((repo_div / "src/dotenv").rglob("*.py"))
    }
    div_files["run.py"] = (
        "import io, json, os, sys\n"
        "HERE = os.path.dirname(os.path.abspath(__file__))\n"
        "if HERE not in sys.path: sys.path.insert(0, HERE)\n"
        "from dotenv import dotenv_values\n"
        "docs = json.loads(sys.stdin.read())['docs']\n"
        "out = [dict(dotenv_values(stream=io.StringIO(d))) for d in docs]\n"
        "sys.stdout.write(json.dumps({'parsed': out}, sort_keys=True, separators=(',', ':')) + '\\n')\n"
    )

    pub_raw = [
        {"stdin": b64_text(json.dumps({"docs": [
            "A=1\nB=$A\nC=${A}_ok\n",
            "HOST: localhost\nPORT: 8080\n",
        ]}) + "\n"), "stdout_codec": "json"},
    ]
    priv_raw = [
        {"stdin": b64_text(json.dumps({"docs": [
            "export BASE=api\nURL=\"https://$BASE.local\"\nRAW='literal $BASE'\n",
            "A=10 # trailing comment\nB: 20 # yaml comment\n",
        ]}) + "\n"), "stdout_codec": "json"},
    ]
    ref_cmd = _go_contract("cli.go", ["godotenv.go", "parser.go"])
    pub_cases = capture_oracle_cases(ref_files, ref_cmd, pub_raw)
    priv_cases = capture_oracle_cases(ref_files, ref_cmd, priv_raw)

    ws = {"LICENSE_GO": lic_ref, "LICENSE_PY": lic_div}
    for k, v in ref_files.items():
        ws[f"reference/{k}"] = v
    for k, v in div_files.items():
        ws[f"divergent/{k}"] = v

    repaired_py = r'''import json, re, sys

VAR_RE = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)')

def parse_godotenv(doc):
    env = {}
    for raw in doc.replace('\r\n', '\n').split('\n'):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('export ') or line.startswith('export\t'):
            line = line[6:].strip()
        # Support both KEY=VAL and YAML-style KEY: VAL
        sep_idx = -1
        for i, ch in enumerate(line):
            if ch in ('=', ':'):
                sep_idx = i
                break
        if sep_idx <= 0:
            continue
        key = line[:sep_idx].strip()
        val = line[sep_idx + 1:].strip()
        if len(val) >= 2 and val[0] == "'" and val[-1] == "'":
            val = val[1:-1]
        elif len(val) >= 2 and val[0] == '"' and val[-1] == '"':
            inner = val[1:-1]
            inner = inner.replace('\\n', '\n').replace('\\r', '\r').replace('\\"', '"')
            val = VAR_RE.sub(lambda m: env.get(m.group(1) or m.group(2), ''), inner)
        else:
            if '#' in val:
                val = val.split('#', 1)[0].strip()
            val = VAR_RE.sub(lambda m: env.get(m.group(1) or m.group(2), ''), val)
        env[key] = val
    return env

docs = json.loads(sys.stdin.read())['docs']
out = [parse_godotenv(d) for d in docs]
sys.stdout.write(json.dumps({'parsed': out}, sort_keys=True, separators=(',', ':')) + '\n')
'''
    row = {
        "id": "fs1-d9-dotenv-xlang-diff-repair",
        "task_id": "fs1-d9-dotenv-xlang-diff-repair",
        "split": "dev",
        "track": TRACK_NAME,
        "operator": "differential_divergence_repair",
        "engine_family": "diff-repair-dotenv-go-py",
        "lineage": "frontier_s1_compositional_futamura",
        "language": "python",
        "source_language": "go",
        "source_entry": "reference/parser.go",
        "oss_repo": prov_ref["repo"],
        "oss_commit": prov_ref["revision"],
        "oss_license": prov_ref["license"],
        "provenance": [prov_ref, prov_div],
        "prompt": (
            "Cross-Language Differential Divergence Repair: compare the reference real-OSS Go parser in "
            "src://reference/parser.go (joho/godotenv) against the divergent Python parser in "
            "src://divergent/dotenv/parser.py (theskumar/python-dotenv). Notice that python-dotenv diverges "
            "on bare $VAR expansion (requiring braces ${VAR}) and ignores YAML-style KEY: VALUE syntax. "
            "Implement a repaired standalone Python CLI at dst://main.py matching joho/godotenv across "
            "bare $VAR, ${VAR}, single-quoted no-expand literals, KEY: VALUE lines, export prefixes, and "
            "inline comments. Preserve LICENSE_GO and LICENSE_PY via copy_from."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": ws,
            "target_contract": _py_contract("main.py"),
            "public_cases": pub_cases,
            "private_cases": priv_cases,
            "required_source_copies": {"LICENSE_GO": "LICENSE_GO", "LICENSE_PY": "LICENSE_PY"},
            "frontier_s1": {"mode": "standard"},
        },
    }
    ref = {
        "read_paths": ["reference/parser.go", "divergent/run.py", "divergent/dotenv/parser.py"],
        "edits": [("main.py", repaired_py)],
        "edit_thinking": "Repair bare $VAR expansion and YAML-style KEY: VALUE parsing in dst://main.py to match joho/godotenv.",
        "submit_text": "Submit the repaired cross-language dotenv parser at dst://main.py.",
        "mechanistic_trace": "Repaired theskumar/python-dotenv divergences vs joho/godotenv by adding bare $VAR interpolation and YAML colon key-value parsing.",
    }
    neg = {
        "edits": [(k if k != "run.py" else "main.py", v) for k, v in div_files.items()],
        "submit_text": "Submit unpatched python-dotenv baseline.",
    }
    return row, ref, neg


def build_track_d_tasks() -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    train = [
        _task_d1_semver_diff_discover(),
        _task_d2_toml_diff_discover(),
        _task_d3_argv_diff_discover(),
        _task_d4_markdown_py_diff_discover(),
        _task_d5_dotprop_diff_repair(),
        _task_d6_qs_diff_repair(),
        _task_d7_papaparse_csv_repair(),
    ]
    dev = [
        _task_d8_glob_diff_discover(),
        _task_d9_dotenv_xlang_diff_repair(),
    ]
    return train, dev
