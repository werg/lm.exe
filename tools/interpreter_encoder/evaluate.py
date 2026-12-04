#!/usr/bin/env python3
"""Verify Apply controls and optionally sample a blinded interpreter encoder."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import subprocess

from corpus import ROOT, apply_prompt, encode_prompt, load_jsonl, write_jsonl

ARTIFACTS = {"host-js": "host.js", "lm.pseudo/1": "pseudocode.js"}
SYSTEM = "Follow the task contract. Place the requested executable source or JSON in your final answer."


def request(program):
    return {key: program[key] for key in ("expression", "counts", "nplurals")}


def apply(format, source, programs):
    data = {"format": format, "source": source, "programs": [request(p) for p in programs]}
    worker = subprocess.run(["node", str(ROOT / "apply.mjs")], input=json.dumps(data),
                            capture_output=True, text=True, timeout=12)
    if worker.returncode != 0:
        error = worker.stderr.splitlines()
        return [None] * len(programs), None, next((line[:500] for line in error if line.startswith(("Error:", "SyntaxError:"))), "Apply failed")
    out = json.loads(worker.stdout)
    return [result.get("indices") for result in out["results"]], out["artifact_digest"], None


def grade(program, prediction):
    # JSON True == 1 in Python, so exact scalar types are part of the ABI.
    expected = program["expected"]
    values = prediction if isinstance(prediction, list) else []
    matches = [
        type(value) is int and value == index
        and program["forms"][value] == translated
        for value, index, translated in zip(values, expected, program["expected_translations"])
    ]
    return {
        "program_id": program["id"], "passed": len(values) == len(expected) and all(matches),
        "matching_counts": sum(matches), "total_counts": len(expected),
        "output_count": len(values),
    }


def scores(programs, predictions):
    results = [grade(program, value) for program, value in zip(programs, predictions, strict=True)]
    return {
        "passed_programs": sum(r["passed"] for r in results), "programs": len(results),
        "matched_counts": sum(r["matching_counts"] for r in results),
        "counts": sum(r["total_counts"] for r in results), "results": results,
    }


def strip_fence(text):
    text = text.strip()
    match = re.fullmatch(r"```[^\n]*\n(.*?)\n```", text, re.DOTALL)
    return match[1] if match else text


def training_rows(public):
    for format, source_file in ARTIFACTS.items():
        solution = (ROOT / source_file).read_text()
        predictions, digest, error = apply(format, solution, public)
        assert not error and scores(public, predictions)["passed_programs"] == len(public), error
        task = f"gettext-encode/{format}"
        yield {
            "id": task, "task_id": task, "split": "train", "lang": "gettext-plural",
            "source": "interpreter-encoder-gettext", "task_mode": "interpreter_encode",
            "provenance": [row["provenance"] for row in public],
            "artifact_digest": digest,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": encode_prompt(format, public)},
                {"role": "assistant", "content": solution},
            ],
        }
        for program, prediction in zip(public, predictions, strict=True):
            task = f"gettext-apply/{format}/{program['id']}"
            yield {
                "id": task, "task_id": task, "split": "train", "lang": "gettext-plural",
                "source": "interpreter-encoder-gettext", "task_mode": "interpreter_apply",
                "provenance": [program["provenance"]],
                "artifact_digest": digest,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": apply_prompt(program, (format, solution))},
                    {"role": "assistant", "content": json.dumps(prediction)},
                ],
            }


def sample_jobs(gate, jobs, out, effort, *, visible_channel=False):
    import tinker
    from tinker import types
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text

    from tinker_js.visible_channel import visible_prefix
    model = gate["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model),
                                      tokenizer_utils.get_tokenizer(model))
    prefix = visible_prefix(renderer, effort) if visible_channel else []
    client = tinker.ServiceClient()
    sampler = (client.create_sampling_client(model_path=gate["checkpoint"]) if gate["checkpoint"] else
               client.create_sampling_client(base_model=model)).result(timeout=60)

    def sample(job, prompt, max_tokens):
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        model_input = renderer.build_generation_prompt(messages, effort=effort)
        if prefix:
            model_input = tinker.ModelInput.from_ints(model_input.to_ints() + prefix)
        record = {"job": job, "visible_prefix":prefix, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                  "max_tokens": max_tokens, "prompt_tokens": model_input.length}
        try:
            response = sampler.sample(
                prompt=model_input, num_samples=1, sampling_params=types.SamplingParams(
                    max_tokens=max_tokens, temperature=0.0, stop=renderer.get_stop_sequences(),
                ),
            ).result(timeout=180)
            sequence = response.sequences[0]
            message, _ = renderer.parse_response(prefix + list(sequence.tokens))
            _, visible = extract_tml_thinking_and_text(message)
            record.update(text=strip_fence(visible), tokens=len(sequence.tokens),
                          stop_reason=str(sequence.stop_reason))
        except Exception as exc:
            record["error"] = type(exc).__name__
        return record

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(sample, *item) for item in jobs}
        results = {}
        for future in as_completed(futures):
            record = future.result()
            results[record["job"]] = record
            write_jsonl(out, [results[key] for key in sorted(results)])
            print(f"sample {record['job']}: {record.get('tokens', record.get('error'))}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--dev-export", action="store_true", help="export captured Encode samples that pass public verification to dev only")
    parser.add_argument("--replay", action="store_true", help="grade the recorded samples without model calls")
    parser.add_argument("--compact", action="store_true", help="use compact generation instructions and report artifact-conditioned direct Apply")
    parser.add_argument("--effort", type=float, default=0.25)
    parser.add_argument("--encode-max-tokens", type=int, default=8192)
    args = parser.parse_args()
    public = load_jsonl(args.data / "public.jsonl")
    blind = load_jsonl(args.data / "blind.jsonl")
    write_jsonl(args.data / "train.jsonl", training_rows(public))
    matrix = {}
    for format, path in ARTIFACTS.items():
        result, digest, error = apply(format, (ROOT / path).read_text(), blind)
        matrix[f"reference/{format}"] = {"artifact_digest": digest, "error": error, **scores(blind, result)}
    wrong_source = "module.exports = function (expression, counts, nplurals) { return counts.map(function (n) { return +(n !== 1 && nplurals > 1); }); };"
    for format in ARTIFACTS:
        wrong, digest, error = apply(format, wrong_source, blind)
        matrix[f"wrong-semantics/{format}"] = {"artifact_digest": digest, "error": error, **scores(blind, wrong)}
    matrix["constant-zero"] = scores(blind, [[0] * len(p["counts"]) for p in blind])

    gate_metadata = {}
    if args.gate:
        gate = json.loads(args.gate.read_text())
        if gate.get("passed") is not True:
            raise ValueError("expected a passing checkpoint gate")
        gate_metadata = {key: gate[key] for key in ("model", "checkpoint")}
        encoder_prompts = {fmt: encode_prompt(fmt, public) for fmt in ARTIFACTS}
        if args.compact:
            hint = (
                "\n\nKeep reasoning brief and return compact source. Use anchored string-match "
                "tokenization, recursive precedence levels and closures so only the selected branch is evaluated."
            )
            encoder_prompts = {fmt: prompt + hint for fmt, prompt in encoder_prompts.items()}
        jobs = [(f"encode/{fmt}", prompt, args.encode_max_tokens) for fmt, prompt in encoder_prompts.items()]
        jobs += [(f"direct/{p['id']}", apply_prompt(p), 4096) for p in blind]
        if args.compact:
            for fmt, path in ARTIFACTS.items():
                reference = (ROOT / path).read_text()
                jobs += [(f"conditioned/{fmt}/{p['id']}", apply_prompt(p, (fmt, reference)), 4096) for p in blind]
        samples = args.data / "samples.private.jsonl"
        if args.replay:
            results = {record["job"]: record for record in load_jsonl(samples)}
            for name, prompt, max_tokens in jobs:
                record = results[name]
                if (record["prompt_sha256"] != hashlib.sha256(prompt.encode()).hexdigest()
                        or record["max_tokens"] != max_tokens):
                    raise ValueError(f"recorded sample protocol mismatch for {name}")
        else:
            results = sample_jobs(gate, jobs, samples, args.effort)
        dev_rows = []
        for format in ARTIFACTS:
            sample = results[f"encode/{format}"]
            source = sample.get("text", "")
            if source:
                if args.dev_export:
                    public_predictions, public_digest, public_error = apply(format, source, public)
                    if not public_error and scores(public, public_predictions)["passed_programs"] == len(public):
                        task = f"gettext-encode/dev/{format}"
                        dev_rows.append({
                            "id": task, "task_id": task, "split": "dev", "lang": "gettext-plural",
                            "task_mode": "interpreter_encode", "sampler": gate_metadata,
                            "public_verification": {"programs": len(public), "artifact_digest": public_digest},
                            "provenance": [row["provenance"] for row in public],
                            "messages": [
                                {"role": "system", "content": SYSTEM},
                                {"role": "user", "content": encoder_prompts[format]},
                                {"role": "assistant", "content": source},
                            ],
                        })
                prediction, digest, error = apply(format, source, blind)
            else:
                prediction, digest, error = [None] * len(blind), None, "no visible artifact"
            matrix[f"model/{format}"] = {
                "artifact_digest": digest, "error": sample.get("error", error),
                "tokens": sample.get("tokens"), "stop_reason": sample.get("stop_reason"),
                **scores(blind, prediction),
            }
        if args.dev_export:
            write_jsonl(args.data / "public-dev.jsonl", dev_rows)
        for mode in ["direct", *([f"conditioned/{fmt}" for fmt in ARTIFACTS] if args.compact else [])]:
            predictions = []
            for program in blind:
                try:
                    predictions.append(json.loads(results[f"{mode}/{program['id']}"].get("text", "")))
                except ValueError:
                    predictions.append(None)
            matrix[f"model/{mode}"] = scores(blind, predictions)

    report = {
        "sampler": gate_metadata,
        "protocol": {"effort": args.effort, "compact": args.compact, "encode_max_tokens": args.encode_max_tokens},
        "public_programs": len(public), "blind_programs": len(blind), "matrix": matrix,
    }
    (args.data / ("model-report.json" if args.gate else "controls.json")).write_text(json.dumps(report, indent=2) + "\n")
    for mode, cell in matrix.items():
        print(f"{mode}: {cell['passed_programs']}/{cell['programs']} complete programs, "
              f"{cell['matched_counts']}/{cell['counts']} counts", flush=True)
    if any(v["passed_programs"] != len(blind) for k, v in matrix.items() if k.startswith("reference/")):
        raise SystemExit("a reference interpreter failed blind Apply")
    if any(v["passed_programs"] == len(blind) for k, v in matrix.items() if k.startswith("wrong-semantics/")):
        raise SystemExit("wrong-semantics control escaped detection")


if __name__ == "__main__":
    main()
