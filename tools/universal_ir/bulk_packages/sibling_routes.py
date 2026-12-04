#!/usr/bin/env python3
"""Verify paired Apply and whole-package edits around a single OSS export binding."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re

from collect import ROOT, digest, key, save
from tinker_js.likelihood_opsd_rl import build_privileged_hint_text
from tinker_multimodal.downstream_package import verify_downstream
from tinker_multimodal.encoder_downstream import ExecutorReply, package_inputs, validate_encoder_row
from tinker_multimodal.free_pseudo import PagedPackageExecutor, package_text
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.pseudo_notation import module_document
from tinker_multimodal.pseudo_package import execute
from tinker_multimodal.pseudo_runner import run
from tinker_multimodal.pseudo_text import reference, render
from tinker_multimodal.round1_mastery import wire


@dataclass(frozen=True)
class Route:
    folder: str
    task: str
    file: str
    method: str
    sibling: str
    original: str
    replacement: str


NPM = "ir-npm-example-expansion/frozen-final"
DEEP = "ir-npm-example-expansion/deep-frozen-final"
CONTROL = "ir-bulk-packages/control-syntax-qualified"
DISTRIBUTION = "ir-bulk-packages/debian/merged"
ROUTES = [
    Route(NPM, "bulk-package/js-convert-case", "js-convert-case/lib/index.js", target, sibling,
          f"exports.{target} = {owner}.default;", f'exports.{target} = require("./modules/{leaf}").default;')
    for target, sibling, owner, leaf in (
        ("toCamelCase", "toSnakeCase", "js_camelcase_1", "js-snakecase"),
        ("toSnakeCase", "toHeaderCase", "js_snakecase_1", "js-headercase"),
        ("toDotCase", "toPathCase", "js_dotcase_1", "js-pathcase"),
    )
] + [
    Route(DEEP, "bulk-package/simplify-path", "simplify-path/index.js", "radialDistance", "douglasPeucker",
          "module.exports.radialDistance = simplifyRadialDist;", "module.exports.radialDistance = simplifyDouglasPeucker;"),
    Route(CONTROL, "bulk-package/querystring", "querystring/index.js", "stringify", "parse",
          "exports.encode = exports.stringify = require('./encode');",
          "exports.encode = require('./encode');\nexports.stringify = require('./decode');"),
    Route(DISTRIBUTION, "bulk-package/is-absolute", "is-absolute/index.js", "win32", "posix",
          "  return !isRelative(fp);\n};", "  return !isRelative(fp);\n};\n\nisAbsolute.win32 = isAbsolute.posix;"),
    Route("universal-ir-package-routes-v2", "package-to-ir-jsonfile", "jsonfile/index.js", "writeFileSync", "readFileSync",
          "  writeFileSync\n}", "  writeFileSync: readFileSync\n}"),
]
HELD = {"akiran/string-convert", "jonschlinkert/pretty-time", "sindresorhus/camelcase"}


def grade(expected, received):
    return verify_downstream({"verifier": {"expected_json": wire(expected)}}, wire(received))["passed"]


def registry(out, report):
    base = out.resolve().relative_to(ROOT / "runs")
    task, apply = (str(base / name) for name in ("train.jsonl", "apply.jsonl"))
    ident = "native-oss-sibling-routing"
    return {
        "inventory": [{
            "id": ident, "operator": "pseudo", "evidence": "native_reference",
            "path": str(base / "report.json"), "rows": [task, apply],
            "row_sha256": {path: ["exports", Path(path).name] for path in (task, apply)},
            "select": ["exports", "projects", "apply_pairs", "apply_rows", "transform_rows", "qualified", "omitted"],
            "source_language": "javascript", "workload": "sibling_export_conditional_apply",
            "effect": "ordered_calls_and_final_filesystem", "supporting_notices": report["supporting_notices"],
        }],
        "auxiliary_sources": [
            {"path": task, "inventory": ident, "pool": "visual_loop_sources"},
            {"path": apply, "inventory": ident, "pool": "likelihood_rl_sources", "privileged_trace": True},
        ],
    }


def load_parent(root, route):
    folder = root / route.folder
    raw = (folder / "train.jsonl").read_bytes()
    fingerprint = digest(raw)
    row, = [row for row in map(json.loads, raw.splitlines()) if row["id"] == route.task]
    receipt = folder / "report.json"
    if receipt.is_file():
        if json.loads(receipt.read_bytes())["exports"]["train.jsonl"] != fingerprint:
            raise ValueError(f"{folder}: verified training partition changed")
    elif row != json.loads((folder / "rows" / f"{route.task}.json").read_bytes()):
        raise ValueError(f"{folder}: archived package task changed")
    pins = row["provenance"]
    repositories = {pin["repository"].lower().removeprefix("https://github.com/").removesuffix(".git")
                    for pin in pins.values()}
    if (row["split"] != "train" or repositories & HELD or
            any(name.endswith("/string-convert") for name in repositories)):
        raise ValueError("routing sources must be pinned training projects")
    if (row["oss_repo"] not in {pin["repository"] for pin in pins.values()}
            or any(not re.fullmatch(r"[a-f0-9]{40}", pin["revision"]) for pin in pins.values())):
        raise ValueError("parent repository lacks a runtime pin")
    return row, fingerprint


def apply_row(parent, ident, ir, fixture, expected, other, trace, variant, source):
    prompts = []

    def teacher(prompt):
        prompts.append(prompt)
        return ExecutorReply(wire(expected))

    entry = parent["source_entry"]
    package = package_text({name: render(module) for name, module in ir.items()}, entry)
    executor = PagedPackageExecutor({"teacher": ("native-reference", teacher)})
    response, _ = executor.apply("teacher", package, package_inputs(fixture), "lm.pseudo/1",
                                 guide=reference(compact_data=True), max_turns=1)
    if len(prompts) != 1 or response.status != "ok" or not grade(expected, json.loads(response.text)):
        raise ValueError("ordinary Apply path rejected its own native observation")
    if grade(other, json.loads(response.text)):
        raise ValueError("cross-play accepted the sibling arm's observation")
    hint = ["Shared IR counters after each ordered package call (cumulative)."]
    for index, step in enumerate(trace, 1):
        invoked = ", ".join(step["calledModules"])
        hint.append(f"Call {index} invoked {invoked or 'no package function'} after loading {len(step['modules'])} modules. "
                    f"Calls={step['calls']}, branches taken={step['taken']}, skipped={step['skipped']}, "
                    f"caught exceptions={step['caught']}.")
    hint.append(f"The final native filesystem contained {len(expected['world'])} entries.")
    row = {**{k: parent[k] for k in ("oss_repo", "oss_commit", "oss_license", "provenance", "split", "language")},
            "id": f"{ident}/{variant}", "pair_id": ident, "track": "executor_sft_opsd", "passed": True,
            "parent_task_id": parent["id"], "variant": variant, "native_output_sha256": key(expected),
            "artifact_sha256": key(ir), "upstream_fixture": source,
            "mechanistic_trace": "\n".join(hint),
            "messages": [{"role": "user", "content": prompts[0]},
                         {"role": "assistant", "content": response.text, "train": True}],
            "verifier": {"kind": "neural_package_apply", "expected_json": response.text}}
    if "<mechanistic_trace>" not in build_privileged_hint_text(row["messages"], turn_msg_index=1, row=row):
        raise ValueError("the normal OPSD path rejected the observed VM trace")
    return row


def workspace_notices(parent, out):
    files = parent["verifier"]["workspace_files"]
    notices = {}
    support = []
    for name, pin in parent["provenance"].items():
        member = f"{name}/LICENSE"
        text = files[member]
        sha = digest(text.encode())
        if pin.get("notice_sha256", sha) != sha:
            raise ValueError(f"{name}: verified license bytes changed")
        path = out / "notices" / sha
        save(path, text)
        notices[member] = text
        support.append({"repo": pin["repository"].removeprefix("https://github.com/"), "revision": pin["revision"],
                        "license": pin["license"], "path": pin.get("license_path", "LICENSE"),
                        "runs_copy": str(path.resolve().relative_to(ROOT / "runs")), "sha256": sha})
    return notices, support


def submission(row, ir, notices, store, *, expected):
    edits = [{"file": "dst://" + path, "content": content} for path, content in sorted(notices.items())]
    edits.extend({"file": "dst://" + path + ".ir.json", "content": wire(module_document(module))}
                 for path, module in sorted(ir.items()))
    with create_interactive_env(row, repo_store=store, obs_role="tool") as env:
        result = env.step(wire({"edits": edits}))
        if result.passed != expected:
            raise ValueError("ordinary source transformation disagrees with native routing evidence")
        return result.metrics.get("artifact")


def collect(route, out):
    row, source_pin = load_parent(ROOT / "runs", route)
    verifier = row["verifier"]
    sources = {path: verifier["workspace_files"][path] for path in row["source_files"]}
    original = sources[route.file]
    if original.count(route.original) != 1:
        raise ValueError("source binding does not match the pinned parent")
    changed = {**sources, route.file: original.replace(route.original, route.replacement)}
    compile_source = lambda text: run("compile", source=text, compactData=True)
    original_ir = {path: compile_source(text) for path, text in sources.items()}
    changed_ir = {**original_ir, route.file: compile_source(changed[route.file])}
    if changed_ir[route.file] == original_ir[route.file] or len(original_ir) < 2:
        raise ValueError("expected one changed binding in a complete multi-file package")
    entry = row["source_entry"]
    changed_cases, unchanged_cases = [], []
    original_cases = verifier["public_cases"] + verifier["private_cases"]
    routed, unaffected = [], []
    for case in original_cases:
        selected = routed if any(step["method"] == route.method for step in case["fixture"]["calls"]) else unaffected
        selected.append(case)
    for case in [*routed[:5], *unaffected[:2]]:
        fixture = case["fixture"]
        expected = case["observable"]
        original_trace, changed_trace = [], []
        native, _ = execute("native", sources, entry, fixture)
        first_ir, _ = execute("pseudo", original_ir, entry, fixture, trace=original_trace)
        modified, _ = execute("native", changed, entry, fixture)
        repeat, _ = execute("native", changed, entry, fixture)
        modified_ir, _ = execute("pseudo", changed_ir, entry, fixture, trace=changed_trace)
        if not grade(expected, native) or not grade(expected, first_ir):
            raise ValueError("upstream source/IR no longer matches pinned fixture")
        if not grade(modified, repeat) or not grade(modified, modified_ir):
            raise ValueError("changed native/IR behavior disagrees")
        if not grade(expected, modified):
            if grade(modified, first_ir) or grade(expected, modified_ir):
                raise ValueError("an opposite implementation passed the cross-play oracle")
            if not any(step["method"] == route.method for step in fixture["calls"]):
                raise ValueError("the export change affected a distinct interface")
            changed_cases.append((case, native, modified, original_trace, changed_trace))
        else:
            unchanged_cases.append(case)
    if not changed_cases or not unchanged_cases:
        raise ValueError("expected both a discriminating and a preserved upstream fixture")
    notices, support = workspace_notices(row, out)
    ident = f"sibling-route/{route.task.rsplit('/', 1)[-1]}/{route.method}-to-{route.sibling}"
    def modified_case(item):
        case, _, modified, _, _ = item
        return {**case, "observable": modified}

    public = changed_cases[0]
    reserved_changed = changed_cases[1:]
    apply_cases = [public, *changed_cases[2:3]]
    apply_inputs = {key(package_inputs(item[0]["fixture"])) for item in apply_cases}
    private_changed = [item for item in reserved_changed if key(package_inputs(item[0]["fixture"])) not in apply_inputs]
    public_case = modified_case(public)
    private = [*(modified_case(case) for case in private_changed), *unchanged_cases]
    transform = {**row, "id": ident, "parent_task_id": row["id"],
                 "prompt": f"Translate the whole CommonJS package to executable lm.pseudo/1. In {route.file}, route "
                           f"the named {route.method} export to the existing {route.sibling} implementation. Preserve "
                           "the supplied module paths, all other exports, and notices. Write each module with .ir.json "
                           "appended to its source name.",
                 "verifier": {**verifier, "public_cases": [public_case], "private_cases": private}}
    validate_encoder_row(transform)
    artifact = submission(transform, changed_ir, notices, out / "artifacts", expected=True)
    submission(transform, original_ir, notices, out / "artifacts", expected=False)
    if not artifact:
        raise ValueError("ordinary transformation did not publish an artifact")
    rows = []
    observations = []
    # Keep changed verifier inputs separate from both Apply arms.
    for case, native, modified, original_trace, changed_trace in apply_cases:
        fixture = case["fixture"]
        pair = ident + "/" + key(package_inputs(fixture))[:16]
        origin = case.get("upstream_fixture", case.get("upstream_fixtures", {}))
        rows.extend((
            apply_row(row, pair, original_ir, fixture, native, modified, original_trace, "published", origin),
            apply_row(row, pair, changed_ir, fixture, modified, native, changed_trace, "rerouted", origin),
        ))
        observations.append({"pair_id": pair, "input_sha256": key(package_inputs(fixture)), "published": key(native),
                             "rerouted": key(modified), "world_changed": native["world"] != modified["world"]})
    return rows, transform, support, {"artifact": artifact, "modules": len(sources), "changed_file": route.file,
                                     "source_manifest_sha256": source_pin, "observations": observations,
                                     "changed_fixtures": len(changed_cases), "preserved_fixtures": len(unchanged_cases),
                                     "private_changed_fixtures": len(private_changed),
                                     "cross_play_rejected_both_directions": True,
                                     "ordinary_transform_rejected_original": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/ir-sibling-routing")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    views, transforms, notices, qualified, omissions = [], [], {}, {}, {}

    def attempt(route):
        try:
            return route, collect(route, args.out), None
        except Exception as exc:
            return route, None, str(exc)[:350]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for route, result, error in pool.map(attempt, ROUTES):
            if error is not None:
                omissions[f"{route.task}/{route.method}"] = error
                print(f"{route.task}/{route.method}: {error}", flush=True)
                continue
            rows, transform, support, receipt = result
            views.extend(rows)
            transforms.append(transform)
            qualified[transform["id"]] = receipt
            for record in support:
                notices[key(record)] = record
            print(f"{transform['id']}: {len(rows) // 2} paired inputs verified", flush=True)
    if len({r["oss_repo"] for r in transforms}) < 2 or not any(r["modules"] == 18 for r in qualified.values()):
        raise ValueError(f"expected independent roots and the 18-module package: {omissions}")
    if not any(obs["world_changed"] for result in qualified.values() for obs in result["observations"]):
        raise ValueError("the accepted task set lost its filesystem routing control")
    exports = {}
    for filename, rows in (("apply.jsonl", views), ("train.jsonl", transforms)):
        raw = "".join(wire(row) + "\n" for row in rows)
        save(args.out / filename, raw)
        exports[filename] = digest(raw.encode())
    report = {"exports": exports, "projects": sorted({r["oss_repo"] for r in transforms}),
              "apply_pairs": len(views) // 2, "apply_rows": len(views), "transform_rows": len(transforms),
              "qualified": qualified, "omitted": omissions, "supporting_notices": sorted(
                  notices.values(), key=lambda notice: (notice["repo"], notice["revision"], notice["path"]))}
    save(args.out / "report.json", json.dumps(report, indent=2, sort_keys=True) + "\n")
    save(args.out / "registry-entries.json", json.dumps(registry(args.out, report), indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("exports", "projects", "apply_pairs", "transform_rows", "omitted")}))


if __name__ == "__main__":
    main()
