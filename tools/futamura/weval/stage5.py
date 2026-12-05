"""Export newly qualified Lua shift guests and their native F1 receipt."""
import argparse
import io
import json
from pathlib import Path
import shutil
import tarfile

from apply import SELECTED, read_reference, run_guest, training_row
from replay import HELD_GUESTS, HERE, REVISIONS, ROOT, digest, observe_wasm, oracle, panel


def main():
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT / "runs/weval-lua-held-shifts")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    base = bundle.relative_to(ROOT / "runs").as_posix()
    native_path = bundle / "report.json"
    native = read_reference(native_path)
    if list(native["subjects"]) != list(HELD_GUESTS) or not native["negative_control"]["rejected"]:
        raise ValueError("Missing native shift qualification or runnable negative control")
    config = json.loads((ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json").read_bytes())
    tok = tokenizer_utils.get_tokenizer(config["model"])
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(config["model"]), tok)
    shards = {"train": [], "dev": []}
    lengths = {}
    with tarfile.open(bundle / "targets.tar.xz", "w:xz") as archive:
        for name, metadata in native["subjects"].items():
            target = bundle / name / "target.wasm"
            source = (bundle / name / "guest.lua").read_bytes()
            if metadata["status"] != "verified" or digest(source) != metadata["guest_sha256"]:
                raise ValueError(f"Native qualification changed for {name}")
            cases = panel()
            arguments = [list(map(str, cases[index])) for index in SELECTED]
            results = run_guest(target, name, arguments, native)
            if results != [oracle(name, *cases[index]) for index in SELECTED]:
                raise ValueError(f"{name} output differs from arithmetic oracle")
            generic = bundle / name / "generic.wasm"
            if digest(generic.read_bytes()) != metadata["artifacts"]["generic"]["wasm_sha256"]:
                raise ValueError(f"Generic artifact changed for {name}")
            [generic_observed] = observe_wasm([generic], json.dumps({"inputs": arguments}).encode())
            if int(generic_observed["specialized_calls"]) or list(map(int, generic_observed["values"])) != results:
                raise ValueError(f"Wrong-stage generic control did not behave as expected for {name}")
            split = "train" if name == "lshift" else "dev"
            for index, inputs, value in zip(SELECTED, arguments, results, strict=True):
                row = training_row(name, index, source, inputs, value, metadata, native)
                row["split"] = split
                if split == "train":
                    messages = [{**message, "trainable": i == 1} for i, message in enumerate(row["messages"])]
                    examples = renderer.build_supervised_examples(messages, train_on_what=renderers.TrainOnWhat.CUSTOMIZED)
                    lengths[row["id"]] = max(int(example.length) for example, _ in examples)
                    if lengths[row["id"]] > config["max_ctx"] or not any(any(weights) for _, weights in examples):
                        raise ValueError("Stage17 did not retain the verified answer")
                else:
                    row["messages"] = row["messages"][:1]
                shards[split].append(row)
            raw = target.read_bytes()
            entry = tarfile.TarInfo(name + ".wasm")
            entry.size = len(raw)
            archive.addfile(entry, io.BytesIO(raw))
    exports = {}
    for key, rows in shards.items():
        blob = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows).encode()
        (bundle / (key + ".jsonl")).write_bytes(blob)
        exports[key] = {"rows": len(rows), "sha256": digest(blob)}
    notices = []
    for short, key, path, license_ in (
        ("LUA-LICENSE", "lua/lua", "lua.h", "MIT"),
        ("WEVAL-LICENSE", "bytecodealliance/weval", "LICENSE", "Apache-2.0 WITH LLVM-exception"),
    ):
        destination = bundle / short
        shutil.copyfile(HERE / short, destination)
        notices.append({"repo": "https://github.com/" + key, "revision": REVISIONS[key],
                        "path": path, "license": license_, "runs_copy": f"{base}/{short}",
                        "sha256": digest(destination.read_bytes())})
    report = {"exports": exports, "stage17_context_tokens": lengths, "native": native,
              "native_sha256": digest(native_path.read_bytes()), "qualified_projections": ["F1"],
              "generic_wrong_stage_calls": {name: 0 for name in native["subjects"]},
              "targets_archive_sha256": digest((bundle / "targets.tar.xz").read_bytes())}
    (bundle / "course.json").write_text(json.dumps(report, indent=2) + "\n")
    identifier = "native-weval-lua-shift-projections"
    registry = {
        "inventory_entry": {"id": identifier, "operator": "apply", "evidence": "native_reference",
                            "path": f"{base}/course.json", "select": list(report),
                            "rows": [f"{base}/train.jsonl"], "supporting_notices": notices,
                            "row_sha256": {f"{base}/train.jsonl": ["exports", "train", "sha256"]}},
        "sources": [{"path": f"{base}/train.jsonl", "inventory": identifier, "pool": "likelihood_rl_sources"}],
    }
    (bundle / "registry.json").write_text(json.dumps(registry, indent=2) + "\n")
    print(json.dumps({"exported": exports, "stage17_context_tokens": lengths}))


if __name__ == "__main__":
    main()
