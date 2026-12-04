"""Generate verified Hogan static-input specialization episodes and reference traces."""
import json
from pathlib import Path
import sys
import tempfile

import codegen
from suite import HERE, OUT, ROOT, blob, contract, dump, encode, files, ref, samples, save, sha
from tinker_multimodal import transform_script
from tinker_multimodal.repo_artifact import publish
from tinker_multimodal.transform_cli import fingerprint_source, invoke, observe, verify

sys.path.insert(0, str(HERE.parent / "shell_teacher"))
from project import checked_call
from record import episode

DEST = OUT / "f1"
RESIDUAL = "residual.cjs"
SOURCE = """
import fs from 'node:fs';
import path from 'node:path';
import Hogan from './lib/hogan.js';

const staticInput = JSON.parse(fs.readFileSync(new URL('./static.json', import.meta.url), 'utf8'));
const template = Hogan.compile(staticInput.template);
const partials = Object.fromEntries(Object.entries(staticInput.partials).map(([name, text]) =>
  [name, Hogan.compile(text)]));
"""
TARGET = """
import fs from 'node:fs';
import path from 'node:path';
import residual from './residual.cjs';

const {template, partials} = residual;
"""
ADAPTER = """
const {context, output} = JSON.parse(fs.readFileSync(0, 'utf8'));
const view = JSON.parse(fs.readFileSync(context, 'utf8'));
fs.mkdirSync(path.dirname(output), {recursive: true});
fs.writeFileSync(output, template.render(view, partials));
"""
COMPILE = r"""
const fs = require('node:fs');
const Hogan = require('./lib/hogan.js');
const {template, partials} = JSON.parse(fs.readFileSync('static.json', 'utf8'));
const precompile = (text) => 'new Template(' + Hogan.compile(text, {asString: true}) + ')';
const parts = Object.entries(partials).map(([name, text]) =>
  '[' + JSON.stringify(name) + ', ' + precompile(text) + ']');
process.stdout.write("const {Template} = require('./lib/template.js');\n" +
  'module.exports = {template: ' + precompile(template) + ', partials: Object.fromEntries([' +
  parts.join(',\n') + '])};\n');
"""


def materialize(root, content):
    for name, body in content.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")


def inspect_native(program, data):
    command = {"context": "context.json", "output": "generated/result"}
    context = dump(data)
    case = {"stdin": encode(dump(command)), "files": {"context.json": encode(context)}}
    manifest = []
    expected, _ = observe(case, program, manifest_out=manifest)
    if expected["exit"] != 0:
        raise ValueError(f"source oracle failed: {expected}")
    files = {path: digest for path, _, kind, digest in manifest if kind == "file"}
    if files.keys() != {"context.json", command["output"]} or files["context.json"] != sha(context):
        raise ValueError("source oracle wrote unexpected files")
    return files[command["output"]], dict(case, public_world_manifest=manifest, expected=expected)


def native_task(root, static, views, upstream):
    source = dict(upstream, **{"main.mjs": SOURCE + ADAPTER, "static.json": dump(static).decode()})
    materialize(root, source)
    program = transform_script.prepare(root, contract("hogan.js"))
    status, compiled, stderr, _ = invoke(
        [*program.mounts, "--dev", "/dev", "--tmpfs", "/tmp"],
        [*program.argv[:-1], "-e", COMPILE], cwd="/target", memory_mb=1792)
    if status != 0 or stderr:
        raise ValueError(f"native static precompiler failed: {stderr.decode(errors='replace')}")
    residual = compiled.decode()
    accepted = []
    observed = set()
    for example in views:
        try:
            output, case = inspect_native(program, example["data"])
        except ValueError:
            continue
        if example.get("expected") is not None and output != sha(example["expected"].encode()):
            return None
        if output in observed or (accepted and not any(
                key in example["data"] and example["data"][key] != views[0]["data"][key]
                for key in views[0]["data"]) and views[0]["data"]):
            continue
        case.update(id=f"world/{len(accepted)}", authored_queries=[example["id"]])
        observed.add(output)
        accepted.append(case)
        if len(accepted) == 3:
            break
    if len(accepted) < 2:
        return None
    return source, residual, accepted


def candidates():
    fixtures = samples()
    for project in ("spec", "mustache.js"):
        group = [example for example in fixtures if example["project"] == project]
        categories = {}
        for example in group:
            categories.setdefault(example["group"], []).append(example)
        used = set()
        priority = ("partials", "sections", "inverted", "interpolation", "delimiters")
        for category in sorted(categories, key=lambda group: (group not in priority,
                                                              priority.index(group) if group in priority else group)):
            examples = categories[category]
            ordered = sorted(examples, key=lambda x: (not x["partials"], -len(x["template"]), x["id"]))
            for example in ordered:
                if not example["data"] or "{{" not in example["template"]:
                    continue
                static = {"template": example["template"], "partials": example["partials"]}
                key = sha(dump(static))
                if key in used:
                    continue
                used.add(key)
                alternatives = sorted(
                    (item for item in group if item["id"] != example["id"] and
                     item["data"] != example["data"] and
                     set(item["data"]) & set(example["data"])),
                    key=lambda x: (x["group"] != category,
                                   -len(set(x["data"]) & set(example["data"])), x["id"]))
                if alternatives:
                    crossed = [{key: value for key, value in item.items() if key != "expected"}
                               for item in alternatives[:8]]
                    yield project, category, static, [example, *crossed]


def application():
    jar = codegen.CACHE / "generator.jar"
    codegen.verify_pin(jar, codegen.GENERATOR_SHA)
    contexts = []
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        for name, digest in codegen.SCHEMAS.items():
            schema = codegen.CACHE / name
            codegen.verify_pin(schema, digest)
            generated, ctx = codegen.generate(jar, schema, Path(tmp) / name, debug=True)
            contexts.append({"id": "open-meteo/openapi/" + name, "data": ctx,
                             "expected": generated["models/index.ts"].decode()})
    from zipfile import ZipFile
    with ZipFile(jar) as archive:
        template = archive.read(f"{codegen.TARGET}/models.index.mustache").decode()
        parts = {name: archive.read(f"{codegen.TARGET}/{name}.mustache").decode()
                 for name in ("modelEnumInterfaces", "modelOneOfInterfaces", "modelGenericInterfaces")}
    yield "openapi-generator", "typescript-model-index", {"template": template, "partials": parts}, contexts


def task_row(project, category, cases, source, starter, recipe, views):
    split = "train" if project == "spec" else "dev"
    provenance = [ref("hogan.js")]
    if project == "openapi-generator":
        provenance += [
            {"repo": "https://github.com/OpenAPITools/openapi-generator", "revision": "v" + codegen.GENERATOR_VERSION,
             "license": "Apache-2.0", "sha256": codegen.GENERATOR_SHA},
            {"repo": "https://github.com/open-meteo/open-meteo", "revision": codegen.SCHEMA_REVISION,
             "license": "AGPL-3.0-or-later"},
        ]
    else:
        provenance.append(ref(project))
    ident = f"mustache/f1/{project}/{category}/{sha(dump(views[0]['id']))[:12]}"
    return {
        "id": ident, "task_id": ident, "domain": "mustache", "track": "specialization",
        "operator": "F1", "split": split, "language": "javascript", "source_language": "javascript",
        "source_cmd": recipe, "source_entry": "main.mjs", "source_files": sorted(source),
        "oss_repo": provenance[-1]["repo"], "oss_commit": provenance[-1]["revision"],
        "oss_license": provenance[-1]["license"], "provenance": provenance,
        "prompt": (
            "Specialize Hogan rendering to the fixed main template and named partials in src://static.json. "
            "Write dst://residual.cjs. It must export {template, partials}, where template and each present "
            "named partial are instances of Template from ./lib/template.js. Precompile each static template "
            "with the supplied Hogan compiler's asString option. The deployed program has the Hogan runtime "
            "and adapter plus your residual. It receives JSON data only at execution time. Preserve byte-exact "
            "rendering and the adapter's filesystem behavior for all inputs. Read src://static.json and the "
            "existing target adapter to inspect the contract."
        ),
        "verifier": {
            "kind": "repo_transform_cli", "workspace_files": source, "target_contract": recipe,
            "target_starter_files": starter, "target_edit_files": [RESIDUAL],
            "public_cases": cases[:1], "private_cases": cases[1:],
        },
    }


def verify_episode(row, residual, work):
    with episode(row, work) as env:
        checked_call(env, "repo.read", {"path": "src://static.json", "mode": "file"})
        checked_call(env, "repo.read", {"path": "dst://main.mjs", "mode": "file"})
        checked_call(env, "repo.edit", {"edits": [{"file": "dst://" + RESIDUAL, "content": residual}]})
        if not checked_call(env, "repo.run_test", {})["passed"]:
            raise ValueError(f"{row['id']}: public case failed")
        result = env.step("Submit the compiled template and named partials.")
        if not result.passed or not result.metrics.get("submitted_final"):
            raise ValueError(f"{row['id']}: concealed verification failed")
        handle = result.metrics["artifact"]
        teacher = {key: row[key] for key in ("split", "language", "oss_repo", "oss_commit", "oss_license",
                                            "source_language", "provenance", "task_id")}
        teacher.update(id=row["id"] + "/native-precompile", view="incremental", passed=True,
                       source="native_hogan_static_precompiler", artifact=handle, artifact_id=handle["artifact_id"],
                       messages=env.messages)
        return teacher, result.metrics.get("performance")


def compiler_trace(row, observed):
    static = json.loads(row["verifier"]["workspace_files"]["static.json"])
    partial_names = json.dumps(sorted(static["partials"]), ensure_ascii=False)
    return (
        f"Native Hogan revision {ref('hogan.js')['revision']} read only "
        f"static.json (SHA-256 {sha(dump(static))}) before the dynamic worlds existed. "
        f"It called compile(text, {{asString: true}}) for the main template and each named partial {partial_names}. "
        "The generated module constructs Template instances from those compiled objects using the supplied "
        "lib/template.js and exports the instance and partial map to the supplied runtime adapter. "
        "The adapter reads the dynamic context JSON at invocation and writes the generated result into its world. "
        f"The verified residual was {observed['residual_bytes']} bytes "
        f"(SHA-256 {observed['residual_sha256']}); the fresh-world verifier checked "
        f"{len(observed['worlds'])} distinct authored inputs."
    )


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    source = files("hogan.js")
    recipe = contract("hogan.js")
    starter = {"main.mjs": TARGET + ADAPTER, "lib/template.js": source["lib/template.js"],
               "LICENSE": source["LICENSE"]}
    qualified = []
    skipped = {}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        upstream = work / "upstream"
        counts = {}
        categories = {}
        from itertools import chain
        for project, category, static, views in chain(candidates(), application()):
            limit = {"spec": 8, "mustache.js": 4, "openapi-generator": 1}[project]
            category_limit = 2 if project == "spec" else limit
            if counts.get(project, 0) >= limit or categories.get((project, category), 0) >= category_limit:
                continue
            built = native_task(upstream, static, views, source)
            if built is None:
                continue
            source_files, residual, cases = built
            row = task_row(project, category, cases, source_files, starter, recipe, views)
            if project == "spec" and counts.get(project, 0) < 2:
                identity, _, _ = fingerprint_source(upstream, recipe)
                row["verifier"]["performance"] = {
                    "source": identity, "case_indices": [0, 1], "seed": 24163,
                    "pairs": 6, "reward_artifact_size": True,
                }
            try:
                teacher, performance = verify_episode(row, residual, work)
            except (OSError, ValueError, RuntimeError) as exc:
                skipped[row["id"]] = str(exc)[:300]
                continue
            if "performance" in row["verifier"] and (performance or {}).get("status") != "measured":
                raise ValueError(f"{row['id']}: performance measurement unavailable: {performance}")
            qualified.append((row, residual, teacher, performance))
            counts[project] = counts.get(project, 0) + 1
            categories[(project, category)] = categories.get((project, category), 0) + 1
            print(f"{row['id']} verified", flush=True)
        if len(qualified) < 8 or counts.get("mustache.js", 0) < 2 or counts.get("openapi-generator", 0) != 1:
            raise ValueError(f"insufficient independent verified tasks: {counts}")
        observed = {}
        for row, residual, teacher, performance in qualified:
            cases = row["verifier"]["private_cases"]
            alternate = work / "alternate"
            wrong = None
            for other, other_residual, _, _ in qualified:
                if row["split"] != other["split"] or row["id"] == other["id"] or residual == other_residual:
                    continue
                materialize(alternate, {**starter, RESIDUAL: other_residual})
                handle = publish(alternate, work / "artifacts", **recipe)
                verdict = verify(work / "artifacts", handle, cases)
                if verdict.get("mismatch") == ["world_sha256"] and not verdict["passed"]:
                    wrong = {"task": other["id"], "artifact_id": handle["artifact_id"], "mismatch": verdict["mismatch"]}
                    break
            if wrong is None:
                raise ValueError(f"{row['id']}: no independently compiled semantic contrast")
            observed[row["id"]] = {
                "residual_bytes": len(residual.encode()), "residual_sha256": sha(residual.encode()),
                "static_input_bytes": len(row["verifier"]["workspace_files"]["static.json"].encode()),
                "deployed_bytes": len(residual.encode()) + sum(len(text.encode()) for text in starter.values()),
                "artifact_id": teacher["artifact_id"], "wrong_residual": wrong, "performance": performance,
                "worlds": [case["expected"]["world_sha256"] for case in row["verifier"]["public_cases"] + cases],
            }

    values = {
        "train": [row for row, _, _, _ in qualified if row["split"] == "train"],
        "dev": [row for row, _, _, _ in qualified if row["split"] == "dev"],
        "teacher": [
            dict(teacher, mechanistic_trace=compiler_trace(row, observed[row["id"]]))
            for row, _, teacher, _ in qualified if row["split"] == "train"
        ],
    }
    exports = {}
    for key, rows in values.items():
        data = b"".join(dump(row) + b"\n" for row in rows)
        save(DEST / (key + ".jsonl"), data)
        exports[key] = sha(data)
    report = {"projects": counts, "training": {k: len(values[k]) for k in ("train", "teacher")},
              "exports": exports, "observed": observed, "skipped": skipped}
    save(DEST / "report.json", dump(report) + b"\n")
    save(HERE / "f1-observed.json", (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    notices = []
    for project in ("hogan.js", "spec"):
        notice = blob(project, "LICENSE")
        path = DEST / "notices" / sha(notice)
        save(path, notice)
        notices.append({**ref(project), "path": "LICENSE", "sha256": sha(notice),
                        "runs_copy": path.relative_to(ROOT / "runs").as_posix()})
    base = "mustache-course/f1/"
    inventory = "native-hogan-runtime-only-specialization"
    row_paths = {base + key + ".jsonl": ["exports", key] for key in ("train", "teacher")}
    registry = {
        "inventory_entry": {"id": inventory, "operator": "transpile", "evidence": "native_reference",
                            "path": base + "report.json", "select": ["training", "exports"], "row_sha256": row_paths,
                            "rows": list(row_paths), "supporting_notices": notices},
        "sources": [{"path": base + "train.jsonl", "inventory": inventory, "pool": "visual_loop_sources"},
                    {"path": base + "teacher.jsonl", "inventory": inventory, "pool": "likelihood_rl_sources",
                     "privileged_trace": True}],
    }
    save(DEST / "registry.json", dump(registry) + b"\n")


if __name__ == "__main__":
    main()
