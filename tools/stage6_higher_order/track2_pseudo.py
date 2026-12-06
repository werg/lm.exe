"""Track 2: hard_multimodule_pseudo_roundtrip (10 train, 3 wholly held-out dev).

Real-OSS multi-module packages with cross-file require(), closures, mutable state,
and real parsers/codecs/negotiators:
  - Forward (6 train + 2 dev): Multi-file CommonJS -> positional lm.pseudo/1 IR
    verified natively via Bubblewrap pseudo_apply (commonjs) against untouched native Node oracle.
  - Reverse (4 train + 1 dev): Multi-file positional lm.pseudo/1 IR -> lowered multi-file JS or Go
    verified natively via Bubblewrap CLI (stdout_codec=json).
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from .common import (
    REPO_ROOT,
    compile_js_to_pseudo,
    ensure_oss_repo,
    find_license_file,
    make_json_cli_case,
    pseudo_execute,
    restore_module,
)


def _load_local_or_clone(local_rel: str, slug: str, url: str) -> tuple[Path, dict[str, str]]:
    local = REPO_ROOT / local_rel
    if (local / ".git").exists():
        rev = subprocess.check_output(["git", "-C", str(local), "rev-parse", "HEAD"], text=True).strip()
        clean = url[:-4] if url.endswith(".git") else url
        from wave54_common import detect_permissive_license
        lic = detect_permissive_license(local)
        return local, {"repo": clean, "revision": rev, "license": lic}
    return ensure_oss_repo(slug, url)


def _build_forward_pseudo_task(
    *,
    task_id: str,
    split: str,
    lineage: str,
    provenance: list[dict[str, str]],
    license_text: str,
    entry: str,
    js_files: dict[str, str],
    public_fixtures: list[dict[str, Any]],
    private_fixtures: list[dict[str, Any]],
    prompt_desc: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    ir_docs = compile_js_to_pseudo(js_files)
    restored = {k: restore_module(v) for k, v in ir_docs.items()}

    def _observe_fixtures(fixtures: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cases = []
        for fix in fixtures:
            nat, _ = pseudo_execute("native", js_files, entry, fix)
            pse, _ = pseudo_execute("pseudo", restored, entry, fix)
            if nat != pse:
                raise RuntimeError(
                    f"{task_id}: native vs lm.pseudo/1 mismatch!\n  nat={nat}\n  pse={pse}"
                )
            cases.append({"fixture": fix, "observable": nat})
        return cases

    public_cases = _observe_fixtures(public_fixtures)
    private_cases = _observe_fixtures(private_fixtures)

    workspace_files = {**js_files, "LICENSE": license_text}
    ir_entry = f"{entry}.ir.json"
    target_edit_files = sorted([f"{k}.ir.json" for k in js_files] + ["LICENSE"])

    row = {
        "id": task_id,
        "task_id": task_id,
        "split": split,
        "track": "hard_multimodule_pseudo_roundtrip",
        "operator": "pseudo",
        "engine_family": "pseudo-multimodule-forward",
        "lineage": lineage,
        "source_language": "javascript",
        "language": "lm.pseudo/1",
        "source_entry": entry,
        "source_files": sorted(workspace_files),
        "oss_repo": provenance[0]["repo"],
        "oss_commit": provenance[0]["revision"],
        "oss_license": provenance[0]["license"],
        "provenance": provenance,
        "prompt": (
            f"{prompt_desc}\n"
            f"Compile every CommonJS module in src:// into compact positional lm.pseudo/1 IR files "
            f"(`*.ir.json`) in dst://, preserving all cross-module `require()` paths, closures, "
            f"error semantics, and return values. Write each `.ir.json` file using `repo.edit` with "
            f"`json_content`, and copy `src://LICENSE` verbatim to `dst://LICENSE` using `copy_from`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_edit_files": target_edit_files,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "lm.pseudo/1",
                "entry": ir_entry,
                "build_cmd": [],
                "run_interface": {"kind": "pseudo_apply", "exports": ["commonjs"]},
            },
            "public_cases": public_cases,
            "private_cases": private_cases,
        },
    }

    ref_edits = [(f"{k}.ir.json", {"__json__": ir_docs[k]}) for k in sorted(js_files)]
    ref_spec = {
        "edits": ref_edits,
        "edit_thinking": (
            f"Lower all {len(js_files)} real-OSS CommonJS modules into positional lm.pseudo/1 IR "
            f"via json_content and preserve src://LICENSE via copy_from."
        ),
        "submit_text": f"Submit the verified {len(js_files)}-module lm.pseudo/1 IR compilation for {lineage}.",
        "mechanistic_trace": (
            f"Compiled {len(js_files)} real-OSS CommonJS modules ({sum(len(v) for v in js_files.values())} B) "
            f"into positional lm.pseudo/1 IR verified against native Node across "
            f"{len(public_cases)} public + {len(private_cases)} private Bubblewrap scenarios."
        ),
    }

    # Negative control: corrupt the entry module body to return empty exports
    corrupted_entry = {"format": "lm.pseudo/1", "notation": "positional", "body": []}
    neg_edits = [
        (f"{k}.ir.json", {"__json__": corrupted_entry if k == entry else ir_docs[k]})
        for k in sorted(js_files)
    ]
    neg_spec = {
        "edits": neg_edits,
        "submit_text": "Submit negative control (corrupted entry IR).",
    }
    return row, ref_spec, neg_spec


def _run_node_oracle(files: dict[str, str], driver_code: str, payloads: list[Any]) -> list[Any]:
    import tempfile
    out: list[Any] = []
    with tempfile.TemporaryDirectory(prefix="s6_t2_node_") as td:
        root = Path(td)
        for name, content in files.items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        driver_p = root / "driver.cjs"
        driver_p.write_text(driver_code, encoding="utf-8")
        for payload in payloads:
            proc = subprocess.run(
                ["node", str(driver_p)],
                input=json.dumps(payload, ensure_ascii=False) + "\n",
                text=True,
                capture_output=True,
                check=True,
                timeout=15,
            )
            out.append(json.loads(proc.stdout))
    return out


def _build_reverse_ir_to_js_task(
    *,
    task_id: str,
    split: str,
    lineage: str,
    provenance: list[dict[str, str]],
    license_text: str,
    entry: str,
    js_files: dict[str, str],
    driver_cjs: str,
    public_payloads: list[Any],
    private_payloads: list[Any],
    prompt_desc: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    ir_docs = compile_js_to_pseudo(js_files)
    workspace_files: dict[str, str] = {
        f"{k}.ir.json": json.dumps(ir_docs[k], separators=(",", ":"), ensure_ascii=False) + "\n"
        for k in sorted(js_files)
    }
    workspace_files["LICENSE"] = license_text

    pub_expected = _run_node_oracle(js_files, driver_cjs, public_payloads)
    priv_expected = _run_node_oracle(js_files, driver_cjs, private_payloads)
    public_cases = [make_json_cli_case(p, e) for p, e in zip(public_payloads, pub_expected)]
    private_cases = [make_json_cli_case(p, e) for p, e in zip(private_payloads, priv_expected)]

    target_edit_files = sorted(list(js_files.keys()) + ["LICENSE"])

    row = {
        "id": task_id,
        "task_id": task_id,
        "split": split,
        "track": "hard_multimodule_pseudo_roundtrip",
        "operator": "pseudo",
        "engine_family": "pseudo-multimodule-ir-to-js",
        "lineage": lineage,
        "source_language": "lm.pseudo/1",
        "language": "javascript",
        "source_entry": f"{entry}.ir.json",
        "source_files": sorted(workspace_files),
        "oss_repo": provenance[0]["repo"],
        "oss_commit": provenance[0]["revision"],
        "oss_license": provenance[0]["license"],
        "provenance": provenance,
        "prompt": (
            f"{prompt_desc}\n"
            f"src:// contains {len(js_files)} compiled positional lm.pseudo/1 IR modules (`*.ir.json`). "
            f"Lower every IR module back into working CommonJS JavaScript modules in dst:// matching "
            f"the exact module paths expected by the supplied `dst://driver.cjs` harness. "
            f"Also copy `src://LICENSE` verbatim to `dst://LICENSE` using `copy_from`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_starter_files": {"driver.cjs": driver_cjs},
            "target_edit_files": target_edit_files,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "javascript",
                "entry": "driver.cjs",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": public_cases,
            "private_cases": private_cases,
        },
    }

    ref_spec = {
        "edits": [(k, js_files[k]) for k in sorted(js_files)],
        "edit_thinking": (
            f"Lower all {len(js_files)} positional lm.pseudo/1 IR modules into clean CommonJS "
            f"modules in dst:// matching dst://driver.cjs and preserve src://LICENSE via copy_from."
        ),
        "submit_text": f"Submit the verified multi-module lm.pseudo/1 -> JavaScript lowering for {lineage}.",
        "mechanistic_trace": (
            f"Lowered {len(js_files)} positional lm.pseudo/1 IR modules to CommonJS JS verified in "
            f"Bubblewrap across {len(public_cases)} public + {len(private_cases)} private CLI suites."
        ),
    }

    # Negative control: stub out entry module
    neg_edits = [
        (k, "module.exports = function() { return null; };\n" if k == entry else js_files[k])
        for k in sorted(js_files)
    ]
    neg_spec = {
        "edits": neg_edits,
        "submit_text": "Submit negative control (stubbed entry module).",
    }
    return row, ref_spec, neg_spec


def _build_jsonpointer_xtend_ir_to_go_task() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Train #10: Multi-module lm.pseudo/1 IR (janl/node-jsonpointer + Raynos/xtend) -> statically compiled Go CLI."""
    jp_dir, jp_prov = ensure_oss_repo("jsonpointer-js", "https://github.com/janl/node-jsonpointer.git")
    xt_dir, xt_prov = ensure_oss_repo("xtend", "https://github.com/Raynos/xtend.git")
    _, lic_text = find_license_file(jp_dir)

    js_files = {
        "jsonpointer/jsonpointer.js": (jp_dir / "jsonpointer.js").read_text(encoding="utf-8"),
        "xtend/immutable.js": (xt_dir / "immutable.js").read_text(encoding="utf-8"),
    }
    ir_docs = compile_js_to_pseudo(js_files)
    workspace_files = {
        f"{k}.ir.json": json.dumps(ir_docs[k], separators=(",", ":"), ensure_ascii=False) + "\n"
        for k in sorted(js_files)
    }
    workspace_files["LICENSE"] = lic_text

    # Generate ground truth from native Node running the exact real-OSS JS modules!
    oracle_driver = """const fs = require('node:fs');
const jp = require('./jsonpointer/jsonpointer.js');
const xtend = require('./xtend/immutable.js');
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.ops.map(op => {
  if (op.kind === 'get') {
    const v = jp.get(op.doc, op.ptr);
    return {found: v !== undefined, value: v === undefined ? null : v};
  }
  if (op.kind === 'set') {
    const doc = JSON.parse(JSON.stringify(op.doc));
    jp.set(doc, op.ptr, op.value);
    return {doc};
  }
  if (op.kind === 'merge') {
    return {merged: xtend(...op.objects)};
  }
  throw new Error('unknown op');
});
process.stdout.write(JSON.stringify({results}) + '\\n');
"""
    pub_payloads = [
        {"ops": [
            {"kind": "get", "doc": {"a": {"b": [10, 20, {"c/d": "ok", "e~f": 99}]}}, "ptr": "/a/b/2/c~1d"},
            {"kind": "get", "doc": {"a": {"b": [10, 20, {"c/d": "ok", "e~f": 99}]}}, "ptr": "/a/b/2/e~0f"},
            {"kind": "get", "doc": {"a": 1}, "ptr": "/missing/path"},
            {"kind": "set", "doc": {"x": {}}, "ptr": "/x/y/z", "value": 42},
            {"kind": "merge", "objects": [{"a": 1, "b": 2}, {"b": 20, "c": 30}, {"d": True}]},
        ]},
        {"ops": [
            {"kind": "get", "doc": {"": "empty-key", "arr": ["zero", "one"]}, "ptr": "/"},
            {"kind": "get", "doc": {"arr": ["zero", "one"]}, "ptr": "/arr/1"},
            {"kind": "set", "doc": {"items": ["a", "b"]}, "ptr": "/items/-", "value": "c"},
            {"kind": "merge", "objects": [{"k": "v1"}, {"k": "v2", "n": [1, 2]}]},
        ]},
    ]
    priv_payloads = [
        {"ops": [
            {"kind": "get", "doc": {"~0": {"/": {"a~1b": "tricky"}}}, "ptr": "/~00/~1/a~01b"},
            {"kind": "get", "doc": {"root": {"nested": None}}, "ptr": "/root/nested"},
            {"kind": "get", "doc": {"root": [1, 2]}, "ptr": ""},
            {"kind": "set", "doc": {"a": {"b": 1}}, "ptr": "/a/b", "value": "updated"},
            {"kind": "set", "doc": {}, "ptr": "/deep/0/name", "value": "alice"},
            {"kind": "merge", "objects": [{"x": 1}, {"y": 2}, {"x": 9, "z": {"nested": True}}]},
        ]},
        {"ops": [
            {"kind": "set", "doc": {"tags": ["x"]}, "ptr": "/tags/-", "value": "y"},
            {"kind": "get", "doc": {"a": {"b": False}}, "ptr": "/a/b"},
            {"kind": "get", "doc": {"a": [10, 20]}, "ptr": "/a/5"},
            {"kind": "merge", "objects": [{}, {"only": 7}, {}]},
        ]},
    ]
    pub_exp = _run_node_oracle(js_files, oracle_driver, pub_payloads)
    priv_exp = _run_node_oracle(js_files, oracle_driver, priv_payloads)

    go_mod = "module jsonpointerxtend\n\ngo 1.22\n"
    pointer_go = r'''package main

import (
	"strconv"
	"strings"
)

func unescapeToken(tok string) string {
	s := strings.ReplaceAll(tok, "~1", "/")
	return strings.ReplaceAll(s, "~0", "~")
}

func compilePointer(ptr string) ([]string, bool) {
	if ptr == "" {
		return []string{}, true
	}
	if !strings.HasPrefix(ptr, "/") {
		return nil, false
	}
	parts := strings.Split(ptr[1:], "/")
	out := make([]string, len(parts))
	for i, p := range parts {
		out[i] = unescapeToken(p)
	}
	return out, true
}

func jpGet(doc any, ptr string) (any, bool) {
	tokens, ok := compilePointer(ptr)
	if !ok {
		return nil, false
	}
	cur := doc
	for _, tok := range tokens {
		switch node := cur.(type) {
		case map[string]any:
			v, exists := node[tok]
			if !exists {
				return nil, false
			}
			cur = v
		case []any:
			idx, err := strconv.Atoi(tok)
			if err != nil || idx < 0 || idx >= len(node) {
				return nil, false
			}
			cur = node[idx]
		default:
			return nil, false
		}
	}
	return cur, true
}

func isArrayIndex(tok string) bool {
	if tok == "-" {
		return true
	}
	if tok == "" {
		return false
	}
	for i := 0; i < len(tok); i++ {
		if tok[i] < '0' || tok[i] > '9' {
			return false
		}
	}
	return true
}

func jpSet(doc any, ptr string, val any) any {
	tokens, ok := compilePointer(ptr)
	if !ok || len(tokens) == 0 {
		return val
	}
	return setAt(doc, tokens, val)
}

func setAt(cur any, tokens []string, val any) any {
	tok := tokens[0]
	last := len(tokens) == 1
	switch node := cur.(type) {
	case []any:
		if tok == "-" {
			if last {
				return append(node, val)
			}
			var child any = map[string]any{}
			if isArrayIndex(tokens[1]) {
				child = []any{}
			}
			return append(node, setAt(child, tokens[1:], val))
		}
		idx, err := strconv.Atoi(tok)
		if err != nil || idx < 0 {
			return node
		}
		for len(node) <= idx {
			node = append(node, nil)
		}
		if last {
			node[idx] = val
		} else {
			child := node[idx]
			if child == nil {
				if isArrayIndex(tokens[1]) {
					child = []any{}
				} else {
					child = map[string]any{}
				}
			}
			node[idx] = setAt(child, tokens[1:], val)
		}
		return node
	case map[string]any:
		if last {
			node[tok] = val
			return node
		}
		child, exists := node[tok]
		if !exists || child == nil {
			if isArrayIndex(tokens[1]) {
				child = []any{}
			} else {
				child = map[string]any{}
			}
		}
		node[tok] = setAt(child, tokens[1:], val)
		return node
	default:
		if isArrayIndex(tok) {
			return setAt([]any{}, tokens, val)
		}
		return setAt(map[string]any{}, tokens, val)
	}
}
'''
    merge_go = r'''package main

func xtendMerge(objects []map[string]any) map[string]any {
	target := map[string]any{}
	for _, obj := range objects {
		for k, v := range obj {
			target[k] = v
		}
	}
	return target
}
'''
    main_go = r'''package main

import (
	"encoding/json"
	"io"
	"os"
)

type Op struct {
	Kind    string           `json:"kind"`
	Doc     any              `json:"doc"`
	Ptr     string           `json:"ptr"`
	Value   any              `json:"value"`
	Objects []map[string]any `json:"objects"`
}

type Req struct {
	Ops []Op `json:"ops"`
}

func main() {
	raw, err := io.ReadAll(os.Stdin)
	if err != nil {
		os.Exit(1)
	}
	var req Req
	if err := json.Unmarshal(raw, &req); err != nil {
		os.Exit(1)
	}
	results := make([]any, 0, len(req.Ops))
	for _, op := range req.Ops {
		switch op.Kind {
		case "get":
			v, found := jpGet(op.Doc, op.Ptr)
			if !found {
				results = append(results, map[string]any{"found": false, "value": nil})
			} else {
				results = append(results, map[string]any{"found": true, "value": v})
			}
		case "set":
			updated := jpSet(op.Doc, op.Ptr, op.Value)
			results = append(results, map[string]any{"doc": updated})
		case "merge":
			results = append(results, map[string]any{"merged": xtendMerge(op.Objects)})
		default:
			os.Exit(2)
		}
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(map[string]any{"results": results})
}
'''

    task_id = "stage6/pseudo-roundtrip/jsonpointer-xtend-ir-to-go"
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "hard_multimodule_pseudo_roundtrip",
        "operator": "pseudo",
        "engine_family": "pseudo-multimodule-ir-to-go",
        "lineage": "jsonpointer-xtend",
        "source_language": "lm.pseudo/1",
        "language": "go",
        "source_entry": "jsonpointer/jsonpointer.js.ir.json",
        "source_files": sorted(workspace_files),
        "oss_repo": jp_prov["repo"],
        "oss_commit": jp_prov["revision"],
        "oss_license": jp_prov["license"],
        "provenance": [jp_prov, xt_prov],
        "prompt": (
            "Lower the two real-OSS positional lm.pseudo/1 IR modules in src:// "
            "(RFC 6901 `jsonpointer/jsonpointer.js.ir.json` and shallow immutable merge "
            "`xtend/immutable.js.ir.json`) into a statically compiled multi-file Go CLI in dst:// "
            "(`go.mod`, `pointer.go`, `merge.go`, `main.go`).\n"
            "CLI protocol: read JSON `{\"ops\":[...]}` from stdin where each op is:\n"
            "- `{\"kind\":\"get\",\"doc\":...,\"ptr\":\"/...\"}` -> `{\"found\":bool,\"value\":val_or_null}`\n"
            "- `{\"kind\":\"set\",\"doc\":...,\"ptr\":\"/...\",\"value\":...}` -> `{\"doc\":updated_doc}` (supporting `~0`/`~1` escapes, nested container creation, and array append `/-`)\n"
            "- `{\"kind\":\"merge\",\"objects\":[{...},...]}` -> `{\"merged\":shallow_merged_object}`\n"
            "Emit JSON `{\"results\":[...]}` on stdout. Copy `src://LICENSE` verbatim to `dst://LICENSE` using `copy_from`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_edit_files": ["LICENSE", "go.mod", "main.go", "merge.go", "pointer.go"],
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
        "edits": [
            ("go.mod", go_mod),
            ("pointer.go", pointer_go),
            ("merge.go", merge_go),
            ("main.go", main_go),
        ],
        "edit_thinking": (
            "Lower both positional lm.pseudo/1 modules (jsonpointer RFC 6901 get/set and xtend shallow merge) "
            "into clean multi-file Go (go.mod, pointer.go, merge.go, main.go) and copy src://LICENSE."
        ),
        "submit_text": "Submit the verified multi-file lm.pseudo/1 -> Go lowering for jsonpointer+xtend.",
        "mechanistic_trace": "Lowered multi-module lm.pseudo/1 IR (jsonpointer + xtend) to statically compiled Go binary verified in Bubblewrap.",
    }
    neg_spec = {
        "edits": [
            ("go.mod", go_mod),
            ("pointer.go", "package main\nfunc jpGet(doc any, ptr string) (any, bool) { return nil, false }\nfunc jpSet(doc any, ptr string, val any) any { return doc }\n"),
            ("merge.go", merge_go),
            ("main.go", main_go),
        ],
        "submit_text": "Submit negative control (broken Go lowering).",
    }
    return row, ref_spec, neg_spec


def build_track2_tasks() -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    train: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    dev: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []

    # =========================================================================
    # TRAIN (10 tasks: 6 forward JS->lm.pseudo/1, 4 reverse lm.pseudo/1->JS/Go)
    # =========================================================================

    # 1. postcss-value-parser (5 modules, JS -> lm.pseudo/1)
    pvp_dir, pvp_prov = ensure_oss_repo("postcss-value-parser", "https://github.com/TrySound/postcss-value-parser.git")
    _, pvp_lic = find_license_file(pvp_dir)
    train.append(_build_forward_pseudo_task(
        task_id="stage6/pseudo-roundtrip/postcss-value-parser-to-ir",
        split="train",
        lineage="postcss-value-parser",
        provenance=[pvp_prov],
        license_text=pvp_lic,
        entry="postcss-value-parser/lib/index.js",
        js_files={
            f"postcss-value-parser/lib/{f}": (pvp_dir / "lib" / f).read_text(encoding="utf-8")
            for f in ("index.js", "parse.js", "stringify.js", "unit.js", "walk.js")
        },
        public_fixtures=[
            {"calls": [
                {"method": None, "args": ["rgba( 34 , 45 , 54 , .5 )"]},
                {"method": "unit", "args": ["-12.5rem"]},
            ]},
            {"calls": [
                {"method": None, "args": ["url(foo.png) no-repeat 10px 20%"], "saveAs": "ast"},
                {"receiver": "ast", "method": "toString", "args": []},
            ]},
        ],
        private_fixtures=[
            {"calls": [
                {"method": None, "args": ["/* keep */ calc(100% - 20px) , 'hello (world)'"]},
                {"method": "unit", "args": ["+3.25e2px"]},
                {"method": "unit", "args": ["not-a-number"]},
            ]},
            {"calls": [
                {"method": None, "args": ["linear-gradient(to right, #fff 0%, rgba(0,0,0,0.5) 100%)"], "saveAs": "g"},
                {"receiver": "g", "method": "toString", "args": []},
            ]},
        ],
        prompt_desc="Compile the 5-module real-OSS `postcss-value-parser` CSS value AST parser, walker, unit extractor, and serializer to lm.pseudo/1.",
    ))

    # 2. json-merge-patch + fast-deep-equal (6 modules, JS -> lm.pseudo/1)
    jmp_dir, jmp_prov = ensure_oss_repo("json-merge-patch", "https://github.com/pierreinglebert/json-merge-patch.git")
    fde_dir, fde_prov = ensure_oss_repo("deep-equal-lite", "https://github.com/epoberezkin/fast-deep-equal.git")
    dot_dir, _ = ensure_oss_repo("doT", "https://github.com/olado/doT.git")
    _, jmp_lic = find_license_file(jmp_dir)
    fde_src = subprocess.check_output(
        [
            "node", "-e",
            f"const doT = require('{dot_dir}'); const fs = require('fs'); "
            f"doT.templateSettings.strip = false; "
            f"const tmpl = doT.compile(fs.readFileSync('{fde_dir}/src/index.jst', 'utf8')); "
            f"process.stdout.write(tmpl({{es6: false}}));",
        ],
        text=True,
    )
    train.append(_build_forward_pseudo_task(
        task_id="stage6/pseudo-roundtrip/json-merge-patch-to-ir",
        split="train",
        lineage="json-merge-patch",
        provenance=[jmp_prov, fde_prov],
        license_text=jmp_lic,
        entry="json-merge-patch/index.js",
        js_files={
            "json-merge-patch/index.js": (jmp_dir / "index.js").read_text(encoding="utf-8"),
            "json-merge-patch/lib/apply.js": (jmp_dir / "lib/apply.js").read_text(encoding="utf-8"),
            "json-merge-patch/lib/generate.js": (jmp_dir / "lib/generate.js").read_text(encoding="utf-8"),
            "json-merge-patch/lib/merge.js": (jmp_dir / "lib/merge.js").read_text(encoding="utf-8"),
            "json-merge-patch/lib/utils.js": (jmp_dir / "lib/utils.js").read_text(encoding="utf-8"),
            "fast-deep-equal/index.js": fde_src,
        },
        public_fixtures=[
            {"calls": [
                {"method": "apply", "args": [{"a": "b", "c": {"d": "e", "f": "g"}}, {"a": "z", "c": {"f": None}}]},
                {"method": "generate", "args": [{"a": 1, "b": 2}, {"a": 1, "b": 3, "c": 4}]},
            ]},
            {"calls": [
                {"method": "merge", "args": [{"a": {"x": 1, "y": 2}}, {"a": {"y": None, "z": 3}}]},
            ]},
        ],
        private_fixtures=[
            {"calls": [
                {"method": "apply", "args": [{"title": "Goodbye!", "author": {"givenName": "John", "familyName": "Doe"}, "tags": ["example", "sample"]}, {"title": "Hello!", "author": {"familyName": None}, "tags": ["example"]}]},
                {"method": "generate", "args": [{"x": [1, 2], "y": {"a": True, "b": 2}}, {"x": [1, 3], "y": {"a": True}}]},
                {"method": "generate", "args": [{"same": [1, 2, "ok"], "nested": {"k": "v"}}, {"same": [1, 2, "ok"], "nested": {"k": "v"}}]},
                {"method": "merge", "args": [{"p": {"q": 1}}, {"p": [1, 2, 3]}]},
            ]},
        ],
        prompt_desc="Compile the 6-module real-OSS RFC 7396 `json-merge-patch` + `fast-deep-equal` package graph to lm.pseudo/1.",
    ))

    # 3. varint (4 modules, JS -> lm.pseudo/1)
    vi_dir, vi_prov = ensure_oss_repo("varint", "https://github.com/chrisdickinson/varint.git")
    _, vi_lic = find_license_file(vi_dir)
    train.append(_build_forward_pseudo_task(
        task_id="stage6/pseudo-roundtrip/varint-to-ir",
        split="train",
        lineage="varint",
        provenance=[vi_prov],
        license_text=vi_lic,
        entry="varint/index.js",
        js_files={
            f"varint/{f}": (vi_dir / f).read_text(encoding="utf-8")
            for f in ("index.js", "encode.js", "decode.js", "length.js")
        },
        public_fixtures=[
            {"calls": [
                {"method": "encode", "args": [0]},
                {"method": "encode", "args": [300]},
                {"method": "decode", "args": [[172, 2]]},
                {"method": "encodingLength", "args": [16384]},
            ]},
        ],
        private_fixtures=[
            {"calls": [
                {"method": "encode", "args": [127]},
                {"method": "encode", "args": [128]},
                {"method": "encode", "args": [2147483647]},
                {"method": "encode", "args": [900719925474099]},
                {"method": "decode", "args": [[255, 255, 255, 255, 7]]},
                {"method": "encodingLength", "args": [2097151]},
                {"method": "encodingLength", "args": [2097152]},
            ]},
        ],
        prompt_desc="Compile the 4-module real-OSS `varint` Protobuf variable-length integer encoder/decoder/length library to lm.pseudo/1.",
    ))

    # 4. mozilla/source-map VLQ + BinarySearch (3 modules, JS -> lm.pseudo/1)
    sm_dir, sm_prov = ensure_oss_repo("source-map-vlq", "https://github.com/mozilla/source-map.git")
    _, sm_lic = find_license_file(sm_dir)
    train.append(_build_forward_pseudo_task(
        task_id="stage6/pseudo-roundtrip/source-map-vlq-to-ir",
        split="train",
        lineage="mozilla-source-map-vlq",
        provenance=[sm_prov],
        license_text=sm_lic,
        entry="source-map/lib/base64-vlq.js",
        js_files={
            "source-map/lib/base64.js": (sm_dir / "lib/base64.js").read_text(encoding="utf-8"),
            "source-map/lib/base64-vlq.js": (sm_dir / "lib/base64-vlq.js").read_text(encoding="utf-8"),
            "source-map/lib/binary-search.js": (sm_dir / "lib/binary-search.js").read_text(encoding="utf-8"),
        },
        public_fixtures=[
            {"calls": [
                {"method": "encode", "args": [0]},
                {"method": "encode", "args": [-1]},
                {"method": "encode", "args": [12345]},
            ]},
        ],
        private_fixtures=[
            {"calls": [
                {"method": "encode", "args": [1]},
                {"method": "encode", "args": [-42]},
                {"method": "encode", "args": [123456789]},
                {"method": "encode", "args": [-98765432]},
            ]},
        ],
        prompt_desc="Compile Mozilla `source-map`'s 3-module Base64, Base64-VLQ, and BinarySearch library to lm.pseudo/1.",
    ))

    # 5. generate-object-property + is-property (2 real OSS packages, JS -> lm.pseudo/1)
    gop_dir, gop_prov = ensure_oss_repo("generate-object-property", "https://github.com/mafintosh/generate-object-property.git")
    ipr_dir, ipr_prov = ensure_oss_repo("is-property", "https://github.com/mikolalysenko/is-property.git")
    _, gop_lic = find_license_file(gop_dir)
    train.append(_build_forward_pseudo_task(
        task_id="stage6/pseudo-roundtrip/gen-obj-prop-to-ir",
        split="train",
        lineage="generate-object-property",
        provenance=[gop_prov, ipr_prov],
        license_text=gop_lic,
        entry="generate-object-property/index.js",
        js_files={
            "generate-object-property/index.js": (gop_dir / "index.js").read_text(encoding="utf-8"),
            "is-property/is-property.js": (ipr_dir / "is-property.js").read_text(encoding="utf-8"),
            "is-property/index.js": "module.exports = require('./is-property.js');\n",
        },
        public_fixtures=[
            {"calls": [
                {"method": None, "args": ["obj", "validName"]},
                {"method": None, "args": ["obj", "foo-bar"]},
                {"method": None, "args": ["obj", "123"]},
            ]},
        ],
        private_fixtures=[
            {"calls": [
                {"method": None, "args": ["d", "$special_1"]},
                {"method": None, "args": ["d", "has space"]},
                {"method": None, "args": ["d", "quote\"here"]},
                {"method": None, "args": ["d", ""]},
                {"method": None, "args": ["root", "αβγ"]},
            ]},
        ],
        prompt_desc="Compile the multi-package real-OSS `generate-object-property` + `is-property` JavaScript property-access codegen helper to lm.pseudo/1.",
    ))

    # 6. pieroxy/lz-string (2 modules, JS -> lm.pseudo/1)
    lz_dir, lz_prov = _load_local_or_clone("tmp/reference-oss-ports/lz-js", "lz-string", "https://github.com/pieroxy/lz-string.git")
    _, lz_lic = find_license_file(lz_dir)
    train.append(_build_forward_pseudo_task(
        task_id="stage6/pseudo-roundtrip/lz-string-to-ir",
        split="train",
        lineage="lz-string",
        provenance=[lz_prov],
        license_text=lz_lic,
        entry="lz-string/libs/lz-string.js",
        js_files={
            "lz-string/libs/lz-string.js": (lz_dir / "libs/lz-string.js").read_text(encoding="utf-8"),
            "lz-string/libs/base64-string.js": (lz_dir / "libs/base64-string.js").read_text(encoding="utf-8"),
        },
        public_fixtures=[
            {"calls": [
                {"method": "compressToBase64", "args": ["The quick brown fox jumps over the lazy dog 12345!"]},
                {"method": "compressToEncodedURIComponent", "args": ["hello hello hello world!"]},
            ]},
        ],
        private_fixtures=[
            {"calls": [
                {"method": "compressToBase64", "args": ["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaabbbbbbbbbbbbbbbbbbbb"]},
                {"method": "decompressFromBase64", "args": ["N4IgzgxgFgpgziAXAbVAFwJZQPYCcCGADmgHYBGCAhgL4gDOaAxgC4IggAOAFgCYA2AIQA2eAAYA3gBoQIAJQIAvsgC+IABYBLAGYAbAPoRGIaQEYA5q258BwsQFcC6AOYB7WQF9AA"]},
                {"method": "compressToEncodedURIComponent", "args": [""]},
                {"method": "compressToUTF16", "args": ["JSON: {\"k\": [1, 2, 3, 1, 2, 3]}"]},
            ]},
        ],
        prompt_desc="Compile the 2-module real-OSS `lz-string` LZ77-based string compression/decompression library to lm.pseudo/1.",
    ))

    # 7. snappyjs (3 modules, lm.pseudo/1 -> JS)
    sn_dir, sn_prov = ensure_oss_repo("snappyjs", "https://github.com/zhipeng-jia/snappyjs.git")
    _, sn_lic = find_license_file(sn_dir)
    snappy_driver = """const fs = require('node:fs');
const snappy = require('./snappyjs/index.js');
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.inputs.map(text => {
  const raw = Buffer.from(text, 'utf8');
  const comp = snappy.compress(raw);
  const decomp = snappy.uncompress(comp);
  return {
    compressed_hex: Buffer.from(comp).toString('hex'),
    roundtrip_ok: Buffer.from(decomp).toString('utf8') === text,
    roundtrip_text: Buffer.from(decomp).toString('utf8'),
  };
});
process.stdout.write(JSON.stringify({results}) + '\\n');
"""
    train.append(_build_reverse_ir_to_js_task(
        task_id="stage6/pseudo-roundtrip/snappyjs-ir-to-js",
        split="train",
        lineage="snappyjs",
        provenance=[sn_prov],
        license_text=sn_lic,
        entry="snappyjs/index.js",
        js_files={
            "snappyjs/index.js": (sn_dir / "index.js").read_text(encoding="utf-8"),
            "snappyjs/snappy_compressor.js": (sn_dir / "snappy_compressor.js").read_text(encoding="utf-8"),
            "snappyjs/snappy_decompressor.js": (sn_dir / "snappy_decompressor.js").read_text(encoding="utf-8"),
        },
        driver_cjs=snappy_driver,
        public_payloads=[
            {"inputs": ["", "hello world", "abcabcabcabcabcabcabcabcabcabc"]},
        ],
        private_payloads=[
            {"inputs": [
                "The quick brown fox jumps over the lazy dog. " * 12,
                "0123456789" * 40 + "XYZ" + "0123456789" * 30,
                "single-byte-a",
                "JSON payload: " + json.dumps({"items": list(range(50))}),
            ]},
        ],
        prompt_desc="Lower the 3-module real-OSS `snappyjs` Snappy compressor & decompressor from positional lm.pseudo/1 IR back to CommonJS JavaScript.",
    ))

    # 8. url-parse + querystringify + requires-port (3 real OSS packages, lm.pseudo/1 -> JS)
    up_dir, up_prov = ensure_oss_repo("url-parse", "https://github.com/unshiftio/url-parse.git")
    qs_dir, qs_prov = ensure_oss_repo("querystringify", "https://github.com/unshiftio/querystringify.git")
    rp_dir, rp_prov = ensure_oss_repo("requires-port", "https://github.com/unshiftio/requires-port.git")
    _, up_lic = find_license_file(up_dir)
    # Place sibling packages in node_modules/ so untouched Node require('querystringify') resolves natively!
    url_driver = """const fs = require('node:fs');
const URLParse = require('./url-parse/index.js');
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.cases.map(c => {
  const u = new URLParse(c.url, c.base || {}, Boolean(c.parseQuery));
  return {
    protocol: u.protocol, auth: u.auth, username: u.username, password: u.password,
    host: u.host, hostname: u.hostname, port: u.port, pathname: u.pathname,
    query: u.query, hash: u.hash, href: u.href, origin: u.origin,
  };
});
process.stdout.write(JSON.stringify({results}) + '\\n');
"""
    train.append(_build_reverse_ir_to_js_task(
        task_id="stage6/pseudo-roundtrip/url-parse-bundle-ir-to-js",
        split="train",
        lineage="url-parse-bundle",
        provenance=[up_prov, qs_prov, rp_prov],
        license_text=up_lic,
        entry="url-parse/index.js",
        js_files={
            "url-parse/index.js": (up_dir / "index.js").read_text(encoding="utf-8"),
            "node_modules/querystringify/index.js": (qs_dir / "index.js").read_text(encoding="utf-8"),
            "node_modules/requires-port/index.js": (rp_dir / "index.js").read_text(encoding="utf-8"),
        },
        driver_cjs=url_driver,
        public_payloads=[
            {"cases": [
                {"url": "https://user:pass@example.com:8443/p/a?x=1&y=two#frag", "parseQuery": True},
                {"url": "http://example.com:80/index.html", "parseQuery": False},
            ]},
        ],
        private_payloads=[
            {"cases": [
                {"url": "/rel/path?k=v&empty=", "base": "https://api.host.io:443/v1/old", "parseQuery": True},
                {"url": "ws://localhost:9000/sock?token=abc%20def#top", "parseQuery": True},
                {"url": "ftp://anon@files.example.org:21/pub/readme.txt", "parseQuery": False},
                {"url": "//cdn.example.com/a/b.js?v=3", "base": "https://site.org/page", "parseQuery": True},
            ]},
        ],
        prompt_desc="Lower the 3-package real-OSS `url-parse` + `querystringify` + `requires-port` URL parser graph from positional lm.pseudo/1 IR to CommonJS JavaScript.",
    ))

    # 9. spdx-expression-parse (3 modules + SPDX license/exception tables, lm.pseudo/1 -> JS)
    spdx_dir, spdx_prov = ensure_oss_repo("spdx-expression-parse", "https://github.com/jslicense/spdx-expression-parse.js.git")
    spdx_ids_dir, spdx_ids_prov = ensure_oss_repo("spdx-license-ids", "https://github.com/jslicense/spdx-license-ids.git")
    _, spdx_lic = find_license_file(spdx_dir)
    lic_list = json.loads((spdx_ids_dir / "index.json").read_text(encoding="utf-8"))
    # Keep a curated 60-item slice of real upstream SPDX IDs to stay well within token budget
    curated_ids = sorted(set(lic_list[:45] + ["MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Unlicense", "0BSD", "GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only", "MPL-2.0", "CC0-1.0"]))
    spdx_driver = """const fs = require('node:fs');
const parse = require('./spdx-expression-parse/index.js');
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.expressions.map(expr => {
  try {
    return {ok: true, ast: parse(expr)};
  } catch (e) {
    return {ok: false, error: e.message};
  }
});
process.stdout.write(JSON.stringify({results}) + '\\n');
"""
    train.append(_build_reverse_ir_to_js_task(
        task_id="stage6/pseudo-roundtrip/spdx-expr-ir-to-js",
        split="train",
        lineage="spdx-expression-parse",
        provenance=[spdx_prov, spdx_ids_prov],
        license_text=spdx_lic,
        entry="spdx-expression-parse/index.js",
        js_files={
            "spdx-expression-parse/index.js": (spdx_dir / "index.js").read_text(encoding="utf-8"),
            "spdx-expression-parse/parse.js": (spdx_dir / "parse.js").read_text(encoding="utf-8"),
            "spdx-expression-parse/scan.js": (spdx_dir / "scan.js").read_text(encoding="utf-8"),
            "node_modules/spdx-license-ids/index.js": "module.exports = " + json.dumps(curated_ids) + ";\n",
            "node_modules/spdx-license-ids/deprecated.js": "module.exports = [];\n",
            "node_modules/spdx-exceptions/index.js": 'module.exports = ["Classpath-exception-2.0", "GCC-exception-3.1", "LLVM-exception"];\n',
        },
        driver_cjs=spdx_driver,
        public_payloads=[
            {"expressions": ["MIT", "(MIT OR Apache-2.0)", "Apache-2.0 WITH LLVM-exception", "MIT AND BSD-3-Clause"]},
        ],
        private_payloads=[
            {"expressions": [
                "(MIT OR Apache-2.0 WITH LLVM-exception) AND (BSD-2-Clause OR ISC)",
                "GPL-2.0-only+ OR MIT",
                "LicenseRef-Custom-1.0 AND DocumentRef-spdx-tool-1.2:LicenseRef-MIT-Style-2",
                "INVALID-LICENSE-XYZ",
                "(MIT AND)",
            ]},
        ],
        prompt_desc="Lower the multi-module real-OSS `spdx-expression-parse` SPDX license expression lexer and recursive-descent parser from positional lm.pseudo/1 IR to CommonJS JavaScript.",
    ))

    # 10. jsonpointer + xtend (2 packages, lm.pseudo/1 -> Go statically compiled binary!)
    train.append(_build_jsonpointer_xtend_ir_to_go_task())

    # =========================================================================
    # DEV (3 wholly held-out OSS projects NEVER used in any train task!)
    # =========================================================================

    # Dev 1: jshttp/negotiator (5 modules, JS -> lm.pseudo/1)
    neg_dir, neg_prov = _load_local_or_clone(
        "tmp/reference-oss-ports/negotiator", "negotiator-v06", "https://github.com/jshttp/negotiator.git"
    )
    _, neg_lic = find_license_file(neg_dir)
    dev.append(_build_forward_pseudo_task(
        task_id="stage6/pseudo-roundtrip/negotiator-to-ir",
        split="dev",
        lineage="jshttp-negotiator",
        provenance=[neg_prov],
        license_text=neg_lic,
        entry="negotiator/index.js",
        js_files={
            "negotiator/index.js": (neg_dir / "index.js").read_text(encoding="utf-8"),
            "negotiator/lib/charset.js": (neg_dir / "lib/charset.js").read_text(encoding="utf-8"),
            "negotiator/lib/encoding.js": (neg_dir / "lib/encoding.js").read_text(encoding="utf-8"),
            "negotiator/lib/language.js": (neg_dir / "lib/language.js").read_text(encoding="utf-8"),
            "negotiator/lib/mediaType.js": (neg_dir / "lib/mediaType.js").read_text(encoding="utf-8"),
        },
        public_fixtures=[
            {"calls": [
                {"method": None, "args": [{"headers": {"accept-language": "en;q=0.8, es, pt", "accept-encoding": "gzip, compress;q=0.2, identity;q=0.5"}}], "saveAs": "n"},
                {"receiver": "n", "method": "languages", "args": [["en", "es", "fr"]]},
                {"receiver": "n", "method": "encodings", "args": [["identity", "gzip"]]},
            ]},
        ],
        private_fixtures=[
            {"calls": [
                {"method": None, "args": [{"headers": {"accept": "text/html, application/*;q=0.2, image/jpeg;q=0.8", "accept-charset": "utf-8, iso-8859-1;q=0.8, utf-7;q=0.2"}}], "saveAs": "n2"},
                {"receiver": "n2", "method": "mediaTypes", "args": [["text/html", "text/plain", "application/json", "image/jpeg"]]},
                {"receiver": "n2", "method": "charsets", "args": [["utf-7", "iso-8859-1", "utf-8"]]},
                {"receiver": "n2", "method": "mediaType", "args": [["application/json", "image/jpeg"]]},
            ]},
        ],
        prompt_desc="Compile the 5-module real-OSS `jshttp/negotiator` RFC 7231 HTTP content-negotiation library to lm.pseudo/1.",
    ))

    # Dev 2: estools/esutils (3 modules: lib/ast.js, lib/keyword.js, lib/code.js, JS -> lm.pseudo/1)
    esu_dir, esu_prov = ensure_oss_repo("esutils", "https://github.com/estools/esutils.git")
    _, esu_lic = find_license_file(esu_dir)
    dev.append(_build_forward_pseudo_task(
        task_id="stage6/pseudo-roundtrip/esutils-to-ir",
        split="dev",
        lineage="estools-esutils",
        provenance=[esu_prov],
        license_text=esu_lic,
        entry="esutils/lib/keyword.js",
        js_files={
            "esutils/lib/keyword.js": (esu_dir / "lib/keyword.js").read_text(encoding="utf-8"),
            "esutils/lib/code.js": (esu_dir / "lib/code.js").read_text(encoding="utf-8"),
            "esutils/lib/ast.js": (esu_dir / "lib/ast.js").read_text(encoding="utf-8"),
        },
        public_fixtures=[
            {"calls": [
                {"method": "isKeywordES6", "args": ["yield", True]},
                {"method": "isKeywordES6", "args": ["let", False]},
                {"method": "isIdentifierNameES6", "args": ["_foo$1"]},
                {"method": "isIdentifierES6", "args": ["class", True]},
            ]},
        ],
        private_fixtures=[
            {"calls": [
                {"method": "isReservedWordES5", "args": ["implements", True]},
                {"method": "isReservedWordES5", "args": ["implements", False]},
                {"method": "isStrictModeReservedWordES6", "args": ["package"]},
                {"method": "isRestrictedWord", "args": ["arguments"]},
                {"method": "isIdentifierNameES5", "args": ["9invalid"]},
                {"method": "isIdentifierES6", "args": ["validIdent_42", True]},
            ]},
        ],
        prompt_desc="Compile the multi-module real-OSS `estools/esutils` ECMAScript Unicode identifier, keyword, and AST analyzer to lm.pseudo/1.",
    ))

    # Dev 3: css-selector-tokenizer + fastparse + cssesc (8 modules, lm.pseudo/1 -> JS)
    cst_dir, cst_prov = ensure_oss_repo("css-selector-tokenizer", "https://github.com/css-modules/css-selector-tokenizer.git")
    fp_dir, fp_prov = ensure_oss_repo("fastparse", "https://github.com/webpack/fastparse.git")
    ce_dir, ce_prov = ensure_oss_repo("cssesc", "https://github.com/mathiasbynens/cssesc.git")
    _, cst_lic = find_license_file(cst_dir)
    cst_driver = """const fs = require('node:fs');
const tok = require('./css-selector-tokenizer/lib/index.js');
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.cases.map(c => {
  if (c.kind === 'selector') {
    const ast = tok.parse(c.input);
    return {ast, stringified: tok.stringify(ast)};
  }
  const ast = tok.parseValues(c.input);
  return {ast, stringified: tok.stringifyValues(ast)};
});
process.stdout.write(JSON.stringify({results}) + '\\n');
"""
    dev.append(_build_reverse_ir_to_js_task(
        task_id="stage6/pseudo-roundtrip/css-selector-tokenizer-ir-to-js",
        split="dev",
        lineage="css-selector-tokenizer",
        provenance=[cst_prov, fp_prov, ce_prov],
        license_text=cst_lic,
        entry="css-selector-tokenizer/lib/index.js",
        js_files={
            "css-selector-tokenizer/lib/index.js": (cst_dir / "lib/index.js").read_text(encoding="utf-8"),
            "css-selector-tokenizer/lib/parse.js": (cst_dir / "lib/parse.js").read_text(encoding="utf-8"),
            "css-selector-tokenizer/lib/parseValues.js": (cst_dir / "lib/parseValues.js").read_text(encoding="utf-8"),
            "css-selector-tokenizer/lib/stringify.js": (cst_dir / "lib/stringify.js").read_text(encoding="utf-8"),
            "css-selector-tokenizer/lib/stringifyValues.js": (cst_dir / "lib/stringifyValues.js").read_text(encoding="utf-8"),
            "css-selector-tokenizer/lib/uni-regexp.js": (cst_dir / "lib/uni-regexp.js").read_text(encoding="utf-8"),
            "node_modules/fastparse/index.js": (fp_dir / "lib/Parser.js").read_text(encoding="utf-8"),
            "node_modules/cssesc/index.js": (ce_dir / "cssesc.js").read_text(encoding="utf-8"),
        },
        driver_cjs=cst_driver,
        public_payloads=[
            {"cases": [
                {"kind": "selector", "input": "div.foo > a#bar:hover"},
                {"kind": "values", "input": "10px solid rgb(1, 2, 3)"},
            ]},
        ],
        private_payloads=[
            {"cases": [
                {"kind": "selector", "input": "ul li:nth-child(2n+1)::before, [data-x=\"a b\"] + span.active"},
                {"kind": "selector", "input": ":not(.hidden) > input[type=text]:focus"},
                {"kind": "values", "input": "url(\"a/b.png\") no-repeat, linear-gradient(45deg, red, blue)"},
            ]},
        ],
        prompt_desc="Lower the 8-module real-OSS `css-selector-tokenizer` + `fastparse` + `cssesc` CSS selector & value AST parser/serializer graph from positional lm.pseudo/1 IR to CommonJS JavaScript.",
    ))

    return train, dev
