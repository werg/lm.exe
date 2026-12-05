"""Export native property-path projection targets through the Stage17 repository route."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "tools/universal_ir")]
from build import lines, save, submit
from tinker_multimodal.pseudo_notation import module_document

TARGET = {"language": "lm.pseudo/1", "entry": "index.ir.json", "build_cmd": [],
          "run_interface": {"kind": "pseudo_apply", "exports": ["apply(filter,inputs)"]}}


def digest(raw):
    return sha256(raw).hexdigest()


def module(out, report, key):
    raw = (out / (key + ".ir.json")).read_bytes().rstrip(b"\n")
    if digest(raw) != report["stages"][key]["sha256"]:
        raise ValueError(f"Native artifact digest changed for {key}")
    obj = json.loads(raw)
    return json.dumps(module_document({k: obj[k] for k in ("format", "body")}), separators=(",", ":"))


def main():
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/futamura-property-projections")
    out = parser.parse_args().out.resolve()
    report_raw = (out / "report.json").read_bytes()
    report = json.loads(report_raw)
    if report["failures"] or set(report["panel"]) != {"expr", "dlv"} or set(report["controls"]) != set(report["panel"]):
        raise ValueError("Incomplete native projection panel")
    model = json.loads((ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json").read_bytes())["model"]
    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)
    shards = {"train": [], "dev": [], "teacher": []}
    rendered = {}
    training_projects = set()
    for lineage, result in report["panel"].items():
        source = module(out, report, lineage + "-interpreter")
        for guest, data in result["subjects"].items():
            split = "train" if result["split"] == data["split"] == "train" else "dev"
            public = [case for case in data["cases"] if case["split"] == "public"]
            private = [case for case in data["cases"] if case["split"] == "held"]
            pin = report["projects"][lineage]
            workspace = {"lookup.ir.json": source, "parts.json": json.dumps(data["parts"])}
            identifier = f"property-projections/{lineage}/{guest}"

            def fixture(case):
                return {"arguments": [case["document"]], "expected_json": json.dumps(case["expected"])}

            project_keys = [lineage, *(case["project"] for case in data["cases"])]
            project_sources = [report["projects"][key] for key in dict.fromkeys(project_keys)]
            row = {"id": identifier, "task_id": identifier, "split": split, "operator": "F1",
                   "language": "lm.pseudo/1", "source_language": "lm.pseudo/1", "lineage": lineage,
                   "source_entry": "lookup.ir.json", "source_files": sorted(workspace),
                   "oss_repo": pin["repo"], "oss_commit": pin["revision"], "oss_license": pin["license"],
                   "provenance": project_sources,
                   "prompt": "Specialize lookup.ir.json to the fixed path parts in parts.json. Save an executable "
                             "index.ir.json CommonJS module with one dynamic JSON argument. Return an object with "
                             "the value key when the path resolves. A missing path returns an empty object.",
                   "verifier": {"kind": "repo_transform_cli", "workspace_files": workspace,
                                "target_contract": TARGET, "target_edit_files": ["index.ir.json"],
                                "public_cases": [fixture(c) for c in public],
                                "private_cases": [fixture(c) for c in private]}}
            solution = module(out, report, f"{lineage}-{guest}-f1")
            artifact, messages = submit(row, solution, out / "artifacts", read_workspace=True)
            shards[split].append(row)
            if split == "train":
                training_projects.update(project_keys)
                teacher = {**{k: row[k] for k in ("task_id", "split", "language", "oss_repo", "oss_commit",
                                                  "oss_license", "provenance")},
                           "id": identifier + "/native-reference", "view": "incremental", "passed": True,
                           "source": "native_property_futamura_projection", "artifact": artifact,
                           "artifact_id": artifact["artifact_id"], "messages": messages,
                           "mechanistic_trace": "The fixed path determines the property read sequence. The "
                                                "manifest remains dynamic. All three native projection routes "
                                                "emitted this residual, with expected results from the pinned "
                                                "upstream property-path implementation."}
                datums, length = build_multimodal_sft_datums(renderer, renderers.TrainOnWhat.CUSTOMIZED,
                                                            teacher, max_ctx=24576)
                if not datums or any(not any(weight > 0 for weight in d.loss_fn_inputs["weights"].data) for d in datums):
                    raise ValueError(f"No supervised actions for {identifier}")
                rendered[identifier] = length
                shards["teacher"].append(teacher)

    identifier = "native-property-path-projections"
    base = out.relative_to(ROOT / "runs").as_posix()
    exports = {}
    for bucket, rows in shards.items():
        contents = lines(rows)
        save(out / (bucket + ".jsonl"), contents)
        exports[bucket] = {"rows": len(rows), "sha256": digest(contents.encode())}
    summary = {"exports": exports, "stage17_context_tokens": rendered, "controls": report["controls"],
               "native_report_sha256": digest(report_raw), "generator_sha256": report["generator"],
               "stages": report["stages"],
               "native_routes": {key: {guest: data["scores"] for guest, data in value["subjects"].items()}
                                 for key, value in report["panel"].items()}}
    save(out / "course.json", json.dumps(summary, indent=2) + "\n")
    notices = []
    for key in sorted(training_projects):
        project = report["projects"][key]
        filename = key + "-notice.txt"
        native_digest = digest((out / filename).read_bytes())
        if native_digest != project["files"][project["notice"]]:
            raise ValueError(f"License notice digest changed for {key}")
        notices.append({**{k: project[k] for k in ("repo", "revision", "license")},
                        "path": project["notice"], "runs_copy": f"{base}/{filename}", "sha256": native_digest})
    row_paths = {f"{base}/{bucket}.jsonl": ["exports", bucket, "sha256"] for bucket in shards}
    registry = {
        "inventory_entry": {"id": identifier, "operator": "specialize", "evidence": "native_reference",
                            "path": f"{base}/course.json", "select": list(summary), "row_sha256": row_paths,
                            "rows": list(row_paths), "supporting_notices": notices},
        "sources": [{"path": f"{base}/train.jsonl", "inventory": identifier, "pool": "visual_loop_sources"},
                    {"path": f"{base}/teacher.jsonl", "inventory": identifier, "pool": "likelihood_rl_sources",
                     "privileged_trace": True}],
    }
    save(out / "registry.json", json.dumps(registry, indent=2) + "\n")
    print(json.dumps({"exports": exports, "renderer": rendered}, indent=2))


if __name__ == "__main__":
    main()
