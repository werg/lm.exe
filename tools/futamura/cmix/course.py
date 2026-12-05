"""Export original C-Mix F1 targets through production repository verification."""
import argparse
import base64
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from replay import HERE, ROOT, URL, digest

sys.path.insert(0, str(ROOT / "tools/universal_ir"))
from build import lines, save, submit
from tinker_multimodal.repo_snapshot import snapshot

REPO = "https://www.ibiblio.org/pub/linux/devel/lang/c/"
RELEASE = "2.0.12"
LICENSE = "LicenseRef-CMix"
TARGET = {"language": "c", "entry": "residual.c", "run_interface": {"kind": "cli", "exports": ["program"]},
          "build_cmd": ["/usr/bin/cc", "-std=gnu89", "-fcommon", "-O2", "-static", "-DRESIDUAL",
                        "-ffunction-sections", "-Wl,--gc-sections", "driver.c", "construct.c", "residual.c",
                        "-o", "/out/program"]}


def encoded(raw):
    return base64.b64encode(raw.encode()).decode()


def main():
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/futamura-cmix")
    out = parser.parse_args().out.resolve()
    base = out.relative_to(ROOT / "runs").as_posix()
    raw_report = (out / "report.json").read_bytes()
    native = json.loads(raw_report)
    if native["failures"] or native["wrong_guest_mismatches"] <= 0 or native["projection"] != "F1":
        raise ValueError("Missing native F1 qualification")
    archive = native["archives"]["doc"]
    revision = "sha256:" + archive["sha256"]

    def verified(file, pin):
        contents = (out / file).read_bytes()
        if digest(contents) != pin:
            raise ValueError(f"Native source or artifact changed for {file}")
        return contents.decode("latin-1")

    notice = verified("COPYING.cmix", native["license_sha256"])
    common = {name: verified(name, pin) for name, pin in native["source_files"].items()}
    common["COPYING.cmix"] = notice
    with TemporaryDirectory() as empty_world:
        world = snapshot(Path(empty_world))
    config = json.loads((ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json").read_bytes())
    tok = tokenizer_utils.get_tokenizer(config["model"])
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(config["model"]), tok)
    shards = {"train": [], "dev": [], "teacher": []}
    grades = {}
    for guest, data in native["observations"].items():
        split = "train" if guest == "power" else "dev"
        source = guest + ".c"
        files = {**common, source: verified(source, data["guest_sha256"])}
        target = verified(guest + "-residual.c", data["residual_sha256"])
        public, *private = [
            {"stdin": encoded(f"{a} {b}\n"), "initial_world_sha256": world,
             "expected": {"exit": 0, "stdout": encoded(str(result) + "\n"), "stderr": "", "world_sha256": world}}
            for (a, b), result in zip(data["inputs"], data["returns"], strict=True)
        ]
        identifier = f"cmix-native/{guest}/f1"
        row = {"id": identifier, "task_id": identifier, "split": split, "language": "c", "operator": "F1",
               "source_entry": source, "source_files": sorted(files), "lineage": "cmix-2.0.12-cint",
               "oss_repo": REPO, "revision": revision, "oss_license": LICENSE, "passed": True,
               "provenance": {"release": RELEASE, "source_archive": URL.format("doc"), "source_sha256": archive["sha256"],
                              "guest_path": "examples/cint/" + source, "guest_sha256": data["guest_sha256"],
                              "public_case_path": "examples/cint/Makefile.in",
                              "private_cases": "additional integer pairs checked against the pinned interpreter"},
               "prompt": "Specialize answr2.c to the fixed upstream guest in " + source + ". Write residual.c with "
                         "evalProg_res taking an Actual argument list. Keep the two integer values dynamic. "
                         "Use the supplied C-Mix scalar runtime and omit the original interpreter and parser.",
               "verifier": {"kind": "repo_transform_cli", "workspace_files": files,
                            "target_starter_files": {"driver.c": (HERE / "driver.c").read_text(),
                                                     "cint.h": common["cint.h"], "construct.c": common["construct.c"]},
                            "target_contract": TARGET, "target_edit_files": ["residual.c"],
                            "public_cases": [public], "private_cases": private}}
        artifact, messages = submit(row, target, out / "artifacts", read_workspace=True)
        shards[split].append(row)
        grades[identifier] = {"public": 1, "private": len(private), "artifact": artifact}
        if split == "train":
            teacher = {**{key: row[key] for key in ("task_id", "split", "language", "oss_repo", "revision",
                                                    "oss_license", "provenance")},
                       "id": identifier + "/native-reference", "view": "incremental", "passed": True,
                       "source": "native_cmix_futamura_projection", "artifact": artifact,
                       "artifact_id": artifact["artifact_id"], "messages": messages,
                       "mechanistic_trace": "C-Mix binds the parsed guest and its variable names during code "
                                            "generation. The two integers remain dynamic in the residual. "
                                            "Native replay checks the complete result and final filesystem."}
            datums, length = build_multimodal_sft_datums(renderer, renderers.TrainOnWhat.CUSTOMIZED,
                                                        teacher, max_ctx=24576)
            if not datums or any(not any(weight > 0 for weight in d.loss_fn_inputs["weights"].data) for d in datums):
                raise ValueError("Renderer did not retain the C-Mix teacher action")
            grades[identifier]["stage17_context_tokens"] = length
            shards["teacher"].append(teacher)
    exports = {}
    for split, rows in shards.items():
        blob = lines(rows)
        save(out / (split + ".jsonl"), blob)
        exports[split] = {"rows": len(rows), "sha256": digest(blob.encode())}
    receipt = {"exports": exports, "native": native, "native_sha256": digest(raw_report), "verified": grades}
    save(out / "course.json", json.dumps(receipt, indent=2) + "\n")
    identifier = "native-cmix-c-interpreter-f1"
    row_hashes = {f"{base}/{split}.jsonl": ["exports", split, "sha256"] for split in shards}
    registry = {
        "inventory_entry": {"id": identifier, "operator": "specialize", "evidence": "native_reference",
                            "path": f"{base}/course.json", "select": list(receipt), "rows": list(row_hashes),
                            "row_sha256": row_hashes, "supporting_notices": [
                                {"repo": REPO, "revision": revision, "license": LICENSE, "path": "COPYING.cmix",
                                 "runs_copy": f"{base}/COPYING.cmix", "sha256": native["license_sha256"]}]},
        "sources": [{"path": f"{base}/train.jsonl", "inventory": identifier, "pool": "visual_loop_sources"},
                    {"path": f"{base}/teacher.jsonl", "inventory": identifier, "pool": "likelihood_rl_sources",
                     "privileged_trace": True}],
    }
    save(out / "registry.json", json.dumps(registry, indent=2) + "\n")
    print(json.dumps({"exports": exports, "verified": grades}, indent=2))


if __name__ == "__main__":
    main()
