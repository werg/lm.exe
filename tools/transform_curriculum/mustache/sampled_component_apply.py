"""Export paired Apply observations for pinned Hogan and the unchanged sampled Python."""
import argparse
import gzip
import json
from pathlib import Path

from sampled_component import DEST, MODULE_SHA, NODE, PYTHON, SESSION, execute, fixtures_for
from suite import ROOT, blob, dump, ref, samples, save, sha


ARCHIVE = Path(__file__).with_name("sampled_component.hogan.py.gz")
AUDIT = Path(__file__).with_name("sampled_component.observed.json")
GROUPS = ("comments", "delimiters", "interpolation", "inverted", "partials", "sections")
BASE = "mustache-course/sampled-component/"
INVENTORY = "native-sampled-hogan-artifact-apply"


def select_panels(fixtures, outputs):
    """Take one support and one switching query per spec group in fixed hash order."""
    held_text = {row["text"] for row in fixtures if row["project"] == "mustache.js"}
    groups = {name: [] for name in GROUPS}
    for index, row in enumerate(fixtures):
        if row["project"] == "spec" and row["kind"] == "template" and row["text"] not in held_text:
            group = Path(row["id"].split("/", 2)[1]).stem
            groups[group].append(index)
    for indices in groups.values():
        indices.sort(key=lambda i: sha(dump(fixtures[i])))
    used = set()
    support = {}
    queries = {}
    for group, indices in groups.items():
        support[group] = next(i for i in indices if fixtures[i]["text"] not in used)
        used.add(fixtures[support[group]]["text"])
    support_labels = {dump(rows[i]) for rows in outputs.values() for i in support.values()}
    for group, indices in groups.items():
        queries[group] = next(
            i for i in indices
            if fixtures[i]["text"] not in used
            and all(dump(rows[i]) not in support_labels for rows in outputs.values())
            and dump(outputs["javascript"][i]) != dump(outputs["python"][i])
        )
        used.add(fixtures[queries[group]]["text"])
    return support, queries


def row_for(language, code, sample, example, query, expected, group):
    task = f"mustache/artifact-apply/{group}/{language}"
    boundary = ("Call the CommonJS exports scan and parse." if language == "javascript"
                else "Import the Python module and call its top-level scan and parse functions.")
    source = code.decode()
    if language == "javascript":
        artifact = {**ref("hogan.js"), "path": "lib/compiler.js", "sha256": sha(code)}
    else:
        artifact = {"path": sample["path"], "sha256": sha(code),
                    "campaign_session": sample["session"], "checkpoint": sample["checkpoint"]}
    answer = dump(expected).decode()
    prompt = (
        "Execute the supplied module on the query template. " + boundary
        + " Record scan(text) and parse(scan(text), text, {}) using a fresh scan for the parse call. "
        + "Return one JSON object with scan and parse keys. Each key has a JSON object with value "
        + "for a return or error for the exact exception message (JavaScript message or Python str(exception)). "
        + "Preserve the fields, types and offsets produced by the supplied code.\n\n"
        + f"Module source:\n```{language}\n{source}```\n\n"
        + "Independent example:\n" + dump(example).decode() + "\n\nQuery template:\n" + dump(query["text"]).decode()
    )
    return {
        "id": task, "task_id": task, "split": "train", "passed": True, "language": language,
        "track": "sampled_artifact_apply", "task_mode": "neural_interpreter_apply", "source_language": "mustache",
        "oss_repo": ref("hogan.js")["repo"], "oss_commit": ref("hogan.js")["revision"],
        "oss_license": ref("hogan.js")["license"], "provenance": [ref("hogan.js"), ref("spec")],
        "artifact": artifact, "fixture_path": query["id"], "guest_program_sha256": sha(query["text"].encode()),
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
        "verifier": {"kind": "neural_interpreter_apply", "expected_json": answer},
    }


def export(directory, origin):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums, dispatch_unified_verifier

    local_audit = directory / "observed.json"
    audit = json.loads((local_audit if local_audit.exists() else AUDIT).read_bytes())
    original = blob("hogan.js", "lib/compiler.js")
    sampled = gzip.decompress(origin.read_bytes()) if origin.suffix == ".gz" else origin.read_bytes()
    if sha(sampled) != MODULE_SHA or sha(original) != audit["source"]["sha256"]:
        raise ValueError("the implementation digest changed")
    fixtures = fixtures_for(samples())
    if sha(dump(fixtures)) != audit["fixture_sha256"]:
        raise ValueError("the complete audited fixture suite changed")
    code = {"javascript": original, "python": sampled}
    outputs = {"javascript": execute(original, NODE, fixtures, "reference")["rows"],
               "python": execute(sampled, PYTHON, fixtures, "sampled")["rows"]}
    supports, queries = select_panels(fixtures, outputs)
    model = json.loads((ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json").read_bytes())["model"]
    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)
    records, checks = [], {}
    for group, query in queries.items():
        support = supports[group]
        for language, other in (("javascript", "python"), ("python", "javascript")):
            answers = outputs[language]
            row = row_for(language, code[language], audit["sample"],
                          {"template": fixtures[support]["text"], "observation": answers[support]},
                          fixtures[query], answers[query], group)
            right = dispatch_unified_verifier(row, dump(answers[query]).decode())
            wrong = dispatch_unified_verifier(row, dump(outputs[other][query]).decode())
            if not right["passed"] or wrong["passed"]:
                raise ValueError(f"{row['id']}: implementation-switch control failed")
            datums, length = build_multimodal_sft_datums(
                renderer, renderers.TrainOnWhat.CUSTOMIZED, row, max_ctx=24576,
            )
            if not datums or any(not any(weight > 0 for weight in datum.loss_fn_inputs["weights"].data)
                                 for datum in datums):
                raise ValueError(f"{row['id']}: missing supervised answer")
            checks[row["id"]] = {
                "context_tokens": length, "support": fixtures[support]["id"], "query": fixtures[query]["id"],
                "answer_sha256": sha(dump(answers[query])), "switch_rejected": True,
            }
            records.append(row)
    shard = b"".join(dump(row) + b"\n" for row in records)
    save(directory / "apply-train.jsonl", shard)
    receipt = {
        "rows": len(records), "paired_queries": len(queries), "train_sha256": sha(shard),
        "full_suite": audit["observed"], "selected_fixture_project": ref("spec"),
        "fixture_suite_sha256": audit["fixture_sha256"], "sampled_artifact_sha256": sha(sampled),
        "native_artifact_sha256": sha(original), "component_passed": audit["component_passed"],
        "checks": checks,
    }
    save(directory / "apply-report.json", (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode())
    target = BASE + "apply-train.jsonl"
    registry = {
        "inventory_entry": {
            "id": INVENTORY, "operator": "interpreter", "evidence": "native_reference",
            "path": BASE + "apply-report.json", "rows": [target], "row_sha256": {target: ["train_sha256"]},
            "select": list(receipt), "workload": "mustache_scanner_and_parser", "effect": "exact_semantic_returns",
        },
        "sources": [{"path": target, "inventory": INVENTORY, "pool": "single_turn_sources"}],
    }
    save(directory / "apply-registry.json", dump(registry) + b"\n")
    print(json.dumps({"rows": len(records), "max_context": max(x["context_tokens"] for x in checks.values())}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--origin", type=Path, default=ARCHIVE if ARCHIVE.exists() else SESSION / "work/modules/hogan.py")
    args = parser.parse_args()
    export(args.out, args.origin)
