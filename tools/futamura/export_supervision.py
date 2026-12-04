"""Export complete Similix artifacts as stage17 text supervision and held-out prompts."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from run import COMMIT, LICENSE, SUBJECTS, TARGET_ADTS, UPSTREAM

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
EVAL_SUBJECT = "mp"
STAGE = {"F1": "direct-target", "F2": "direct-compiler", "F3": "generate-cogen"}
OUTPUT = {"F1": "f1-target.sim", "F2": "f2-compiler.sim", "F3": "cogen-derived.sim"}
PREAMBLE = (
    "Work in the Similix 5.0 subset of Scheme as hosted by Racket R5RS. "
    "Return a complete Scheme source file as plain text, with no prose or Markdown."
)
INSTRUCTIONS = {
    "F1": (
        "Specialize the supplied interpreter to the supplied source program. "
        "Emit a one-argument procedure named compiled-entry accepting only the dynamic input. "
        "Keep dynamic side effects at runtime. The target can load the supplied runtime primitive "
        "declarations with loadt. It must run with the interpreter and generic specializer absent."
    ),
    "F2": (
        "Self-apply the Similix specializer with the interpreter fixed as its annotated program. "
        "Produce generated-compiler (arg-pattern residual-goal), a Scheme procedure that "
        "returns the residual Scheme definitions. The arg-pattern list contains the source "
        "program and the symbol *** for the dynamic argument. For the lazy combinator interpreter "
        "it also includes the static entry symbol after the source. "
        "Use the supplied Similix runtime interface without calling the generic specializer."
    ),
    "F3": (
        "Preprocess the supplied specializer with binding times (s d s d) and specialize it "
        "with its own annotated form fixed. Produce generated-cogen (arg-pattern compiler-goal) "
        "which returns the generated compiler as Scheme definitions. "
        "The arg-pattern list contains the interpreter entry symbol, ***, the preprocessed "
        "interpreter, and ***. Use the supplied Similix runtime interface without calling the "
        "generic specializer or bundled compiler generator."
    ),
}


def verified_artifact(bundle, metadata):
    path = bundle / metadata["path"]
    raw = path.read_bytes()
    if len(raw) != metadata["bytes"] or hashlib.sha256(raw).hexdigest() != metadata["sha256"]:
        raise ValueError(f"Evidence digest mismatch for {path}")
    return raw.decode("utf-8")


def compose_prompt(bundle, projection, subject):
    files = []
    if subject:
        names = SUBJECTS[subject]
        if projection == "F2":
            names = (names[0], *TARGET_ADTS[subject])
        files.extend(f"examples/{name}" for name in names)
    if projection != "F1":
        files.extend(f"system/{name}" for name in ("spec.sim", "spec.adt", "scheme.adt"))
    sources = [
        f"--- {name} ---\n{(bundle / 'upstream' / name).read_text(encoding='latin-1')}"
        for name in files
    ]
    return "\n\n".join((PREAMBLE, INSTRUCTIONS[projection], *sources)), files


def example(bundle, manifest, renderer, projection, subject):
    split = "train" if subject and subject != EVAL_SUBJECT else "eval"
    if subject:
        verified = manifest["subjects"][subject]
        if verified["status"] != "passed":
            raise ValueError(f"Unverified projection chain for {subject}")
        artifact = verified["stages"][STAGE[projection]]
    else:
        artifact = manifest["generator"]
    completion = verified_artifact(bundle, artifact)
    prompt, source_paths = compose_prompt(bundle, projection, subject)
    messages = [{"role": "user", "content": prompt}]
    reference_message = {"role": "assistant", "content": completion}
    full_messages = [*messages, reference_message]
    from tinker_cookbook.renderers import TrainOnWhat

    rendered_examples = renderer.build_supervised_examples(
        [{**message, "trainable": message["role"] == "assistant"} for message in full_messages],
        train_on_what=TrainOnWhat.CUSTOMIZED,
        effort=0.0,
    )
    if not rendered_examples:
        raise ValueError(f"Renderer did not produce supervision for {projection}/{subject}")
    rendered = max(int(model_input.length) for model_input, _ in rendered_examples)
    trainable = sum(sum(bool(weight) for weight in weights) for _, weights in rendered_examples)
    prompt_tokens = int(renderer.build_generation_prompt(messages, effort=0.0).length)
    return {
        "id": f"similix-{projection.lower()}-{subject or 'specializer'}",
        "split": split,
        "language": "racket",
        "track": "futamura",
        "passed": True,
        "messages": full_messages if split == "train" else messages,
        "metadata": {
            "oss_url": UPSTREAM,
            "oss_commit": COMMIT,
            "oss_license": LICENSE,
            "oss_files": source_paths,
            "projection": projection,
            "subject": subject,
            "artifact": artifact,
            "expected_filename": OUTPUT[projection],
            "tokenizer_model": MODEL,
            "prompt_tokens": prompt_tokens,
            "context_tokens": rendered,
            "supervised_tokens": trainable,
            "completion_bytes": len(completion.encode()),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-context", type=int, default=65536)
    args = parser.parse_args()
    manifest = json.loads((args.bundle / "manifest.json").read_text())
    if (manifest["upstream"], manifest["commit"], manifest["license"]) != (UPSTREAM, COMMIT, LICENSE):
        raise ValueError("Bundle has unexpected provenance")
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    renderer = get_renderer(model_info.get_recommended_renderer_name(MODEL), get_tokenizer(MODEL))
    rows = [
        example(args.bundle, manifest, renderer, projection, subject)
        for subject in SUBJECTS
        for projection in ("F1", "F2")
    ]
    rows.append(example(args.bundle, manifest, renderer, "F3", None))
    sizes = {row["id"]: row["metadata"]["context_tokens"] for row in rows}
    if max(sizes.values()) > args.max_context:
        raise ValueError(f"Complete artifacts exceed the context budget: {sizes}")
    args.output.mkdir(parents=True)
    for split in ("train", "eval"):
        with (args.output / f"{split}.jsonl").open("w") as stream:
            for row in rows:
                if row["split"] == split:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.output / "lengths.json").write_text(json.dumps(sizes, indent=2) + "\n")
    print(json.dumps(sizes, indent=2), file=sys.stdout)


if __name__ == "__main__":
    main()
