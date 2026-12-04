"""Publish small specialization exercises backed by the isolated Jed replay."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "tools/universal_ir")]
from build import IR, lines, save, submit
from tinker_multimodal.pseudo_notation import module_document


def compact(ir):
    return json.dumps(module_document({key: ir[key] for key in ("format", "body")}),
                      separators=(",", ":"), ensure_ascii=False)


def main():
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs/lm-mix-gettext"
    report_bytes = (directory / "report.json").read_bytes()
    report = json.loads(report_bytes)
    if report["failures"] or not report["compilers_byte_identical"]:
        raise ValueError("projection receipt has failed stages or divergent compilers")
    original = compact(json.loads((directory / "jed-lifted.ir.json").read_bytes()))
    contrasted = {item["requested"]: item for item in report["controls"]}
    model = json.loads((ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json").read_bytes())["model"]
    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)
    training, held, teachers, rejected = [], [], [], {}
    rendered = {}
    for catalog, data in report["cases"].items():
        if not data["targets_byte_identical"]:
            rejected[catalog] = "projection residual bytes diverged"
            continue
        if catalog not in contrasted:
            rejected[catalog] = "no independently compiled wrong-specialization contrast"
            continue
        if len(set(data["decisions"][3:])) < 2:
            rejected[catalog] = "native private probes have a constant plural decision"
            continue
        target = directory / (data["key"] + "-f3.ir.json")
        raw = target.read_bytes().strip()
        stage = report["stages"][data["key"] + "-f3"]
        if hashlib.sha256(raw).hexdigest() != stage["sha256"]:
            raise ValueError(f"{catalog}: residual digest mismatch")
        solution = compact(json.loads(raw))
        if max(len(original.encode()), len(solution.encode())) > 12_000:
            rejected[catalog] = "exceeds train-sized compact module budget"
            continue
        fixtures = [{"counts": data["counts"][s], "indices": data["decisions"][s]}
                    for s in (slice(0, 3), slice(3, None))]
        pin = data["provenance"]
        title = "gettext/jed/f1/" + data["key"]
        workspace = {"jed.ir.json": original, "Plural-Forms.txt": (
            f"nplurals={data['nplurals']}; plural={data['expression']};\n")}
        row = {"id": title, "task_id": title, "split": data["split"], "operator": "F1",
               "language": "lm.pseudo/1", "source_language": "lm.pseudo/1",
               "source_files": sorted(workspace), "source_entry": "jed.ir.json", "lineage": catalog,
               "oss_repo": pin["repo"], "oss_commit": pin["revision"], "oss_license": pin["license"],
               "provenance": [report["source"], pin],
               "prompt": "Specialize the supplied Jed plural decision interpreter to the fixed Plural-Forms.txt. "
                         "The resulting module must accept one nonnegative integer count and return the exact "
                         "numeric plural index. Write index.ir.json in executable lm.pseudo/1.",
               "verifier": {"kind": "repo_transform_cli", "workspace_files": workspace,
                            "target_contract": IR, "target_edit_files": ["index.ir.json"],
                            "public_cases": fixtures[:1], "private_cases": fixtures[1:]}}
        try:
            artifact, messages = submit(row, solution, directory / "artifacts", read_workspace=True)
        except (OSError, RuntimeError, ValueError) as error:
            rejected[catalog] = str(error)[:300]
            continue
        if data["split"] == "train":
            teacher = {**{key: row[key] for key in ("task_id", "split", "language", "oss_repo",
                                                          "oss_commit", "oss_license", "provenance")},
                             "id": title + "/native-reference", "view": "incremental", "passed": True,
                             "source": "native_jed_futamura_projection", "artifact": artifact,
                             "artifact_id": artifact["artifact_id"], "messages": messages,
                             "mechanistic_trace": (
                                 "The pinned Jed parser turns the fixed plural header into its real AST. "
                                 "The shared IR mixer binds that AST and keeps the count parameter dynamic. "
                                 "Direct specialization, the direct compiler, and the compiler generated by "
                                 "the frozen compiler generator each emitted this same residual. "
                                 f"Residual SHA-256 {stage['sha256']}. Concealed expected indices came from "
                                 f"libintl dngettext on the pinned catalog {pin['path']}.")}
            datums, length = build_multimodal_sft_datums(
                renderer, renderers.TrainOnWhat.CUSTOMIZED, teacher, max_ctx=24576,
            )
            if not datums or any(not any(weight > 0 for weight in datum.loss_fn_inputs["weights"].data)
                                 for datum in datums):
                raise ValueError(f"{title}: missing supervised action")
            rendered[title] = length
            training.append(row)
            teachers.append(teacher)
        else:
            held.append(row)
    if not training or not held or {row["oss_repo"] for row in training} & {row["oss_repo"] for row in held}:
        raise ValueError(f"no independently held course after specialization: {rejected}")
    exports = {}
    for category, rows in (("train", training), ("dev", held), ("teacher", teachers)):
        raw = lines(rows)
        save(directory / (category + ".jsonl"), raw)
        exports[category] = {"rows": len(rows), "sha256": hashlib.sha256(raw.encode()).hexdigest()}
    notices = {}
    base = "lm-mix-gettext/"

    def retain(pin, notice):
        source = notices.setdefault(pin["repo"], {
            "repo": pin["repo"], "revision": pin["revision"], "license": pin["license"], "checkout_copies": [],
        })
        if hashlib.sha256((directory / notice["file"]).read_bytes()).hexdigest() != notice["sha256"]:
            raise ValueError(f"notice digest mismatch: {notice['path']}")
        copy = {"path": notice["path"], "runs_copy": base + notice["file"], "sha256": notice["sha256"]}
        if copy not in source["checkout_copies"]:
            source["checkout_copies"].append(copy)

    retain(report["source"], {**report["notice"], "path": "jed.js"})
    for data in report["cases"].values():
        if data["split"] == "train":
            for notice in data["notices"]:
                retain(data["provenance"], notice)
    django = next(data["provenance"] for data in report["cases"].values() if data["split"] == "train")
    digest = "765e2b1e339fef8d3e9f12892e7e072a8be309996a0be43ffc5796398ec4e7d4"
    python_notice = directory / "notices" / digest
    if not python_notice.exists():
        checkout = ROOT / "runs/interpreter-encoder/upstream-cache/sources" / ("django-" + django["revision"])
        python_notice.write_bytes((checkout / "LICENSE.python").read_bytes())
    retain(django, {"path": "LICENSE.python", "file": "notices/" + digest, "sha256": digest})
    summary = {"exports": exports, "rejected": rejected, "stage17_context_tokens": rendered,
               "native_receipt_sha256": hashlib.sha256(report_bytes).hexdigest(),
               "native_catalogs": len(report["cases"]), "wrong_residual_controls": len(contrasted)}
    save(directory / "course.json", json.dumps(summary, indent=2) + "\n")
    inventory = "native-jed-gettext-specialization"
    row_paths = {base + kind + ".jsonl": ["exports", kind, "sha256"] for kind in ("train", "teacher", "dev")}
    registry = {
        "inventory_entry": {"id": inventory, "operator": "specialize", "evidence": "native_reference",
                            "path": base + "course.json",
                            "select": [key for key in summary if key != "rejected"], "row_sha256": row_paths,
                            "rows": list(row_paths), "supporting_notices": list(notices.values())},
        "sources": [{"path": base + "train.jsonl", "inventory": inventory, "pool": "visual_loop_sources"},
                    {"path": base + "teacher.jsonl", "inventory": inventory, "pool": "likelihood_rl_sources",
                     "privileged_trace": True}],
    }
    save(directory / "registry.json", json.dumps(registry, indent=2) + "\n")


if __name__ == "__main__":
    main()
