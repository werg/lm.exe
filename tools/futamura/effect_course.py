"""Export Stage17 specialization rows and re-score archived residual substitutions."""

import argparse
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
SC_SOURCES = HERE / "scaffold" / "evidence"
MIX_SOURCES = HERE / "lm_mix" / "effect" / "evidence"
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def dump(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True)


def atomic_write(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(data)
    pending.replace(path)


def render_row(key, split, prompt, completion, metadata, renderer):
    from tinker_cookbook.renderers import TrainOnWhat

    messages = [{"role": "user", "content": prompt}]
    full_messages = [*messages, {"role": "assistant", "content": completion}]
    samples = renderer.build_supervised_examples(
        [{**message, "trainable": message["role"] == "assistant"} for message in full_messages],
        train_on_what=TrainOnWhat.CUSTOMIZED,
        effort=0.0,
    )
    tokens = max(int(model_input.length) for model_input, _ in samples)
    assert tokens <= 65536
    return {
        "id": key, "split": split, "track": "futamura", "language": "javascript",
        "passed": True, "messages": full_messages if split == "train" else messages,
        "metadata": {
            **metadata, "context_tokens": tokens, "tokenizer_model": MODEL,
            "prompt_tokens": int(renderer.build_generation_prompt(messages, effort=0.0).length),
            "supervised_tokens": sum(sum(bool(weight) for weight in weights) for _, weights in samples),
        },
    }


def restore(archive, directory):
    directory.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:xz") as bundle:
        bundle.extractall(directory, filter="data")


def scaffold(directory):
    release = read(SC_SOURCES / "release.json")
    archive = SC_SOURCES / "bundle.tar.xz"
    assert digest(archive) == release["bundle_sha256"]
    restore(archive, directory / "native")
    native = directory / "native"
    exporter = HERE / "scaffold" / "grade.py"
    substitution = {}
    held = ["pipeline", "tooling", "documentation"]
    for group in held:
        scope = native / "data-science" / group
        reference = subprocess.run(
            [sys.executable, exporter, scope / "receipt.json", scope / "residual.py"],
            check=True, capture_output=True, timeout=60,
        )
        substitution[group] = {"reference": json.loads(reference.stdout)}
        if group == "pipeline":
            wrong_path = native / "data-science" / "tooling" / "residual.py"
            wrong = subprocess.run(
                [sys.executable, exporter, scope / "receipt.json", wrong_path],
                capture_output=True, timeout=60,
            )
            assert wrong.returncode == 1
            wrong_score = json.loads(wrong.stdout)
            assert all(row["return_matches"] and row["world_differences"] for row in wrong_score["cases"])
            substitution[group]["wrong_slice"] = {**wrong_score, "artifact_sha256": digest(wrong_path)}
    for split in ("train", "dev"):
        rows = [json.loads(line) for line in (native / f"{split}.jsonl").read_text().splitlines()]
        for row in rows:
            metadata = row["metadata"]
            repo = row["id"].split("/")[1]
            notice = "licenses/" + repo
            assert digest(native / metadata["native_receipt"]) == metadata["native_receipt_sha256"]
            metadata["native_receipt"] = "native/" + metadata["native_receipt"]
            metadata["notice_path"] = "native/" + notice
            metadata["notice_sha256"] = digest(native / notice)
        rows.sort(key=lambda row: row["metadata"]["task"] != "apply")
        atomic_write(directory / f"{split}.jsonl", "".join(dump(row) + "\n" for row in rows))
    return substitution, archive


def mix(directory, renderer):
    archive = MIX_SOURCES / "artifacts.tar.xz"
    native = directory / "native"
    restore(archive, native)
    receipt_file = MIX_SOURCES / "observed.json"
    receipt = read(receipt_file)
    atomic_write(native / "observed.json", receipt_file.read_text())
    scores = subprocess.run(
        ["node", HERE / "lm_mix/effect/grade.mjs", native],
        check=True, capture_output=True, timeout=60,
    )
    substitutions = json.loads(scores.stdout)
    rows = {"train": [], "dev": []}
    for guest, subject in receipt["subjects"].items():
        split = "train" if subject["repo"] == "emctague" else "dev"
        artifact = f"{guest}-f3.json"
        raw = (native / artifact).read_text().rstrip("\n")
        meta = receipt["modules"][f"{guest}-f3"]
        assert sha256(raw.encode()).hexdigest() == meta["sha256"]
        executable = receipt["upstream"]["emctague"]
        guest_source = receipt["upstream"][subject["repo"]]
        source_pin = {
            "oss_url": guest_source["url"], "oss_commit": guest_source["commit"], "oss_license": "MIT",
            "oss_files": [subject["guest"]], "source_sha256": subject["source_sha256"],
            "notice_path": f"native/{subject['repo']}-LICENSE",
            "notice_sha256": digest(native / (subject["repo"] + "-LICENSE")),
        }
        provenance = {
            **source_pin,
            "interpreter": {"url": executable["url"], "commit": executable["commit"],
                            "license": "MIT", "path": receipt["interpreter"]["path"],
                            "source_sha256": receipt["interpreter"]["sha256"],
                            "notice_path": "native/emctague-LICENSE",
                            "notice_sha256": digest(native / "emctague-LICENSE")},
            "task": "apply", "projection": "F3",
            "native_receipt": "native/observed.json", "native_receipt_sha256": digest(receipt_file),
            "residual_path": "native/" + artifact, "residual_sha256": meta["sha256"],
            "residual_file_sha256": digest(native / artifact),
        }
        bindings_path = native / f"{guest}-bindings.json"
        bindings = read(bindings_path)
        bindings_raw = bindings_path.read_bytes().rstrip(b"\n")
        assert sha256(bindings_raw).hexdigest() == subject["bindings"]["sha256"]
        assert sha256(bindings["input"].encode()).hexdigest() == subject["source_sha256"]
        interpreter = (native / "interpreter.json").read_text().rstrip("\n")
        compile_prompt = (
            "Specialize this first-order lm.pseudo/1 interpreter to the supplied static bindings. "
            "Return one complete executable lm.pseudo/1 JSON module, with a recorded entry field "
            "and CommonJS export, and a single dynamic parameter named tape. Keep the tape's "
            "observable identity. Perform the original read of stdin.txt and write of stdout.txt "
            "at runtime via effects.read and effects.write. Preserve the interpreter's result, "
            "including tape mutations and effect order, for unseen tapes and input files. "
            "The original interpreter module and a specializer are unavailable when the result runs. "
            "The output may retain dynamic instruction dispatch. Return JSON only.\n\n"
            f"Interpreter IR:\n{interpreter}\nStatic bindings:\n{bindings_raw.decode()}"
        )
        rows[split].append(render_row(
            f"lm-mix-effect/{guest}/compile", split, compile_prompt, raw,
            {**provenance, "task": "compile", "bindings_sha256": subject["bindings"]["sha256"],
             "hidden_runtime_cases": len(subject["inputs"]) - subject["teaching_cases"]},
            renderer,
        ))
        teaching = subject["teaching_cases"]
        examples = zip(subject["inputs"][:teaching], subject["expected"][:teaching], strict=True)
        for index, ((stdin, tape), expected) in enumerate(examples):
            output = b64decode(expected["files"]["stdout.txt"]).decode()
            assert output == expected["result"]
            target = {
                "return": expected["result"], "tape": expected["tape"],
                "stdout": output, "effects": [["read", "stdin.txt"], ["write", "stdout.txt"]],
            }
            prompt = (
                "Execute the supplied specialized lm.pseudo/1 module with the given tape as its only argument. "
                "The effects capability exposes read(name) and write(name, text) on a filesystem. "
                "Initially stdin.txt contains the supplied UTF-8 input and stdout.txt is absent. "
                "Return JSON only with return (the returned string), tape (every own property of the final "
                "caller-owned tape), stdout (the final stdout.txt text), and effects (ordered [operation, filename] "
                "pairs).\n\nResidual IR:\n" + raw + "\nRuntime input:\n" + dump({"stdin": stdin, "tape": tape})
            )
            rows[split].append(render_row(f"lm-mix-effect/{guest}/apply-{index}", split, prompt, dump(target),
                                           {**provenance, "native_case": index}, renderer))
    for split, contents in rows.items():
        contents.sort(key=lambda row: row["metadata"]["task"] != "apply")
        atomic_write(directory / f"{split}.jsonl", "".join(dump(row) + "\n" for row in contents))
    return substitutions, archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/futamura-effect-course"))
    args = parser.parse_args()
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    renderer = get_renderer(model_info.get_recommended_renderer_name(MODEL), get_tokenizer(MODEL))
    report = {}
    for name in ("scaffold", "lm-mix"):
        directory = args.out / name
        substitutions, archive = scaffold(directory) if name == "scaffold" else mix(directory, renderer)
        report[name] = {
            "rows": {split: len((directory / f"{split}.jsonl").read_text().splitlines()) for split in ("train", "dev")},
            "row_sha256": {split: digest(directory / f"{split}.jsonl") for split in ("train", "dev")},
            "source_archive_sha256": digest(archive),
            "notice_sha256": {},
            "native_receipt_sha256": {},
            "substitution": substitutions,
        }
        for split in ("train", "dev"):
            for line in (directory / f"{split}.jsonl").read_text().splitlines():
                metadata = json.loads(line)["metadata"]
                for owner in (metadata, metadata.get("interpreter", {})):
                    for field in ("native_receipt", "notice"):
                        location = owner.get("notice_path" if field == "notice" else field)
                        if location:
                            expected = owner[field + "_sha256"]
                            assert digest(directory / location) == expected
                            report[name][field + "_sha256"][location] = expected
        if name == "scaffold":
            reference = substitutions["pipeline"]["reference"]["cases"]
            control = substitutions["pipeline"]["wrong_slice"]["cases"]
        else:
            reference = [case for guest in substitutions.values() for case in guest["reference"]["cases"]]
            control = [case for guest in substitutions.values() for case in guest["omitted_write"]["cases"]]
        assert len(reference) == len(control) > 0
        report[name]["substitution_effect_loss"] = {
            "paired_cases": len(reference),
            "reference_world_passes": sum(case["pass"] for case in reference),
            "substituted_world_passes": sum(case["pass"] for case in control),
            "substituted_return_passes": sum(case["return_matches"] for case in control),
        }
        if name == "lm-mix":
            report[name]["compile_hidden_controls"] = {
                guest: {
                    condition: values[condition]["passed"]
                    for condition in ("hidden_reference", "hidden_wrong_binding", "hidden_omitted_write")
                }
                for guest, values in substitutions.items()
            }
        atomic_write(directory / "report.json", json.dumps(report[name], indent=2) + "\n")
    atomic_write(args.out / "report.json", json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
