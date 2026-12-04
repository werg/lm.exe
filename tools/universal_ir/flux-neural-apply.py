"""Compare four neural executions on the same held-out Flux progress values."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from os.path import commonprefix
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))

ARMS = ("generic_ir", "retimed_ir", "interpreter_conditioned", "concise_no_ir")
CURVES = ("quadinout", "elasticinout")
MAX_TOKENS = 4096
MAX_CONTEXT = 24576
EFFORT = 0.0
SEED = 17
IR_RULES = (
    "This executable JSON IR exports a unary numeric function. Read its single returned expression. "
    "get names the function argument; literal is a number; unary and binary use JavaScript numeric "
    "operators; conditional evaluates its test and one selected arm; call invokes its named Math method. "
)


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def write(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(encode(value) + "\n")
    pending.replace(path)


def prompt_text(arm, curve, points, data, source, edit):
    head = (
        f"Evaluate the retimed Flux {curve} easing function at the supplied normalized progress values. "
        f"Return only a JSON array of {len(points)} numeric results in input order. "
        "Use double-precision numeric values with sufficient significant digits. "
        f"Progress inputs: {encode(points)}\n\n"
    )
    start, end = edit["start"], edit["end"]
    affine = f"Convert each progress q to p = {start} + ({end} - {start}) * q before evaluating. "
    if arm == "generic_ir":
        generic = (data / f"{curve}.pseudo.json").read_text()
        return head + IR_RULES + affine + f"Generic shared IR:\n{generic}"
    if arm == "retimed_ir":
        residual = (data / f"{curve}-retimed.pseudo.json").read_text()
        return head + IR_RULES + "Pass normalized progress directly to this edited shared IR.\n" + residual
    if arm == "interpreter_conditioned":
        return head + affine + (
            f"Interpret the complete Lua module below and call its flux.easing[{curve!r}] function on p. "
            "In Lua, execute the local arithmetic and generated easing function using its actual conditional, "
            "assignment, floating-point, exponentiation, and math library semantics.\n\n" + source
        )
    if arm != "concise_no_ir":
        raise ValueError(f"Unknown arm {arm}")
    base = {
        "quadinout": "The base curve is the square of its input.",
        "elasticinout": (
            "For a base input u, multiply 2 raised to the power 10(u−1) by the sine of "
            "(u−1.075) times 2π divided by 0.3, then negate that product. Sine uses radians."
        ),
    }[curve]
    return head + affine + base + (
        " For p below one half, evaluate the base curve at twice p and halve that result. "
        "Otherwise evaluate the base curve at two minus twice p, subtract that result from one, "
        "halve, and add one half."
    )


def visible_prefix(renderer, messages):
    base = renderer.build_generation_prompt(messages, effort=EFFORT).to_ints()
    suffixes = []
    for sentinel in ("alpha", "beta"):
        sample, _ = renderer.build_supervised_example(messages + [{"role": "assistant", "content": sentinel}], effort=EFFORT)
        tokens = sample.to_ints()
        if tokens[:len(base)] != base:
            raise ValueError("Renderer generation and supervised prefixes differ")
        suffixes.append(tokens[len(base):])
    prefix = commonprefix(suffixes)
    if renderer.tokenizer.decode(prefix) != "<|message_model|><|content_text|>":
        raise ValueError("Renderer visible channel mismatch")
    return prefix


def compute_request(sampler, renderer, job):
    import tinker
    from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text

    prompt, prefix, signature = job
    started = time.monotonic()
    failures = []
    for _ in range(3):
        try:
            seq = sampler.sample(
                prompt=prompt, num_samples=1, sampling_params=tinker.SamplingParams(
                    max_tokens=MAX_TOKENS, temperature=0.0, seed=SEED, stop=renderer.get_stop_sequences(),
                ),
            ).result(timeout=180).sequences[0]
            tokens = list(seq.tokens)
            parsed, valid = renderer.parse_response(prefix + tokens)
            _, text = extract_tml_thinking_and_text(parsed)
            return {"protocol": signature, "text": text, "stop": str(seq.stop_reason), "completion_tokens": len(tokens),
                    "parsed": bool(valid), "failed_attempts": failures, "elapsed_seconds": round(time.monotonic() - started, 3)}
        except Exception as error:
            failures.append(type(error).__name__)
    return {"protocol": signature, "failed_attempts": failures}


def grade(text, expected, tolerance):
    try:
        actual = json.loads(text)
    except (ValueError, TypeError):
        return {"correct_indices": [], "passed": False, "reason": "invalid_json"}
    if not isinstance(actual, list) or len(actual) != len(expected):
        return {"correct_indices": [], "passed": False, "reason": "wrong_array_shape"}
    correct = []
    errors = []
    for i, (predicted, native) in enumerate(zip(actual, expected)):
        if type(predicted) in (int, float):
            try:
                if not math.isfinite(predicted):
                    continue
                difference = abs(predicted - native)
                if math.isfinite(difference):
                    errors.append(difference)
                match = math.isclose(predicted, native, rel_tol=tolerance["relative"], abs_tol=tolerance["absolute"])
            except OverflowError:
                continue
            if match:
                correct.append(i)
    diagnostics = {"mean_absolute_error": sum(error / len(errors) for error in errors),
                   "max_absolute_error": max(errors)} if len(errors) == len(expected) else {}
    return {"correct_indices": correct, "passed": len(correct) == len(expected), **diagnostics,
            "reason": "matched" if len(correct) == len(expected) else "numeric_mismatch"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "runs/grand-flux-composition")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/flux-neural-apply")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    from tinker_js.spec_to_exec import _read_tinker_api_key
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    api_key = _read_tinker_api_key()
    if not api_key:
        raise RuntimeError("Missing Tinker authentication")
    os.environ["TINKER_API_KEY"] = api_key
    gate = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_text())
    if not gate["passed"]:
        raise ValueError("Expected the passing Tier3C baseline")
    model = gate["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))

    with TemporaryDirectory(prefix="flux-neural-native-") as directory:
        subprocess.run(
            [sys.executable, ROOT / "tools/universal_ir/flux-compose.py", "--output", directory],
            check=True, timeout=120, stdout=subprocess.DEVNULL,
        )
        archived = json.loads((args.data / "report.json").read_text())
        native = json.loads((Path(directory) / "report.json").read_text())
        for key in ("public_progress", "hidden_progress", "edit", "comparison_tolerances"):
            if archived[key] != native[key]:
                raise ValueError(f"Archived Flux observation changed: {key}")
        for curve in CURVES:
            for field in ("native_original", "native_retimed", "original_ir_sha256", "edited_ir_sha256"):
                if archived["lineages"][curve][field] != native["lineages"][curve][field]:
                    raise ValueError(f"Archived Flux lineage changed: {curve}/{field}")
            for suffix in ("", "-retimed"):
                filename = f"{curve}{suffix}.pseudo.json"
                if (args.data / filename).read_bytes() != (Path(directory) / filename).read_bytes():
                    raise ValueError(f"Archived Flux IR differs: {filename}")

    points = native["hidden_progress"]
    refs = {curve: native["lineages"][curve]["native_retimed"][len(native["public_progress"]):] for curve in CURVES}
    tolerance = native["comparison_tolerances"]
    source_path = ROOT / "tools/universal_ir/fixtures/flux/flux.lua"
    source = source_path.read_text()
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != native["upstream"]["sha256"]:
        raise ValueError("Pinned interpreter-conditioned source changed")
    jobs = {}
    for arm in ARMS:
        for curve in CURVES:
            messages = [{"role": "user", "content": prompt_text(arm, curve, points, args.data, source, native["edit"])}]
            prefix = visible_prefix(renderer, messages)
            tokens = renderer.build_generation_prompt(messages, effort=EFFORT).to_ints() + prefix
            if len(tokens) + MAX_TOKENS > MAX_CONTEXT:
                raise ValueError(f"Flux neural prompt exceeds the run context: {arm}/{curve}")
            signature = {"checkpoint": gate["checkpoint"], "prompt_tokens": len(tokens), "prompt_sha256": sha(encode(messages)),
                         "effort": EFFORT, "completion_cap": MAX_TOKENS, "temperature": 0.0, "seed": SEED,
                         "visible_prefix": True}
            jobs[f"{arm}/{curve}"] = (tinker.ModelInput.from_ints(tokens), prefix, signature)

    protocol = {
        "checkpoint": gate["checkpoint"], "model": model, "hidden_progress": points,
        "edit": native["edit"], "comparison_tolerances": tolerance,
        "jobs": {key: value[2] for key, value in jobs.items()},
    }
    marker = args.output / "protocol.json"
    if marker.is_file() and json.loads(marker.read_text()) != protocol:
        raise ValueError("Existing report directory uses a different evaluation protocol")
    write(marker, protocol)
    records_file = args.output / "samples.private.json"
    records = json.loads(records_file.read_text()) if records_file.exists() else {}
    pending = {key: job for key, job in jobs.items()
               if key not in records or records[key]["protocol"] != job[2] or "text" not in records[key]}
    if pending:
        sampler = tinker.ServiceClient().create_sampling_client(model_path=gate["checkpoint"]).result(timeout=90)
        with ThreadPoolExecutor(max_workers=4) as agents:
            futures = {agents.submit(compute_request, sampler, renderer, job): key for key, job in pending.items()}
            for future in as_completed(futures):
                key = futures[future]
                records[key] = future.result()
                write(records_file, records)
                print(key, records[key].get("completion_tokens", records[key]["failed_attempts"]), flush=True)

    report = {"checkpoint": gate["checkpoint"], "native_queries_per_arm": len(points) * len(CURVES), "arms": {}}
    for arm in ARMS:
        observed = report["arms"][arm] = {"prompt_tokens": 0, "completion_tokens": 0, "matched_values": 0, "passed_jobs": 0, "curves": {}}
        for curve in CURVES:
            record = records[f"{arm}/{curve}"]
            complete = "text" in record
            score = grade(record.get("text"), refs[curve], tolerance) if complete else {"passed": False, "correct_indices": [], "reason": "sampling_failed"}
            observed["prompt_tokens"] += record["protocol"]["prompt_tokens"]
            observed["completion_tokens"] += record.get("completion_tokens", 0)
            observed["matched_values"] += len(score["correct_indices"])
            observed["passed_jobs"] += int(score["passed"])
            observed["curves"][curve] = {**score, "stop_reason": record.get("stop"), "failed_attempts": record["failed_attempts"],
                                          "prompt_tokens": record["protocol"]["prompt_tokens"],
                                          "completion_tokens": record.get("completion_tokens"),
                                          "prediction_sha256": sha(record["text"]) if complete else None}
    write(args.output / "report.json", report)
    print(encode(report), flush=True)


if __name__ == "__main__":
    main()
