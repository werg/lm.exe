#!/usr/bin/env python3
"""Train and compare isolated, execution-verified Tier3C operator adapters."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "tools/interpreter_encoder"))


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(path)


def verified_training_bytes(source, verified_rows):
    raw = source.read_bytes()
    if [json.loads(line) for line in raw.splitlines() if line.strip()] != verified_rows:
        raise ValueError("Training source changed during verification")
    return raw


def encoder_data(data):
    from corpus import apply_prompt, encode_prompt
    from evaluate import ARTIFACTS, SYSTEM, apply, scores, training_rows

    train = rows(data / "train.jsonl")
    public = rows(data / "public.jsonl")
    blind = rows(data / "blind.jsonl")
    if not public or not blind or (
        {row["provenance"]["repo"] for row in public}
        & {row["provenance"]["repo"] for row in blind}
    ):
        raise ValueError("Encoder requires disjoint public and blind repositories")
    if train != list(training_rows(public)):
        raise ValueError("Encoder training rows differ from freshly verified public rows")
    def messages(prompt):
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]

    jobs = {f"encode/{fmt}": messages(encode_prompt(fmt, public)) for fmt in ARTIFACTS}
    for fmt, filename in ARTIFACTS.items():
        artifact = (ROOT / "tools/interpreter_encoder" / filename).read_text()
        values, _, error = apply(fmt, artifact, blind)
        if error or scores(blind, values)["passed_programs"] != len(blind):
            raise ValueError(f"Exact encoder reference failed for {fmt}")
        jobs.update({f"apply/{fmt}/{row['id']}": messages(apply_prompt(row, (fmt, artifact))) for row in blind})

    def grade(outputs, _out):
        matrix = {}
        for fmt in ARTIFACTS:
            source = outputs[f"encode/{fmt}"]["text"]
            values, digest, error = [None] * len(blind), None, "no visible artifact"
            if source:
                try:
                    values, digest, error = apply(fmt, source, blind)
                except subprocess.TimeoutExpired:
                    error = "execution timeout"
            matrix[f"encode/{fmt}"] = {"artifact_digest": digest, "error": error, **scores(blind, values)}
            predicted = []
            for row in blind:
                try:
                    predicted.append(json.loads(outputs[f"apply/{fmt}/{row['id']}"]["text"]))
                except ValueError:
                    predicted.append(None)
            matrix[f"apply/{fmt}"] = scores(blind, predicted)
        return matrix

    return train, jobs, grade


def projection_data(data, bundle, renderer):
    sys.path.insert(0, str(ROOT / "tools/futamura"))
    from export_supervision import example
    from grade_mp import execute
    from run import COMMIT, LICENSE, UPSTREAM

    manifest = read(bundle / "manifest.json")
    if (manifest["upstream"], manifest["commit"], manifest["license"]) != (UPSTREAM, COMMIT, LICENSE):
        raise ValueError("Unexpected Similix provenance")
    train = rows(data / "train.jsonl")
    if train != [
        example(bundle, manifest, renderer, projection, subject)
        for subject in ("mixwell", "combinators")
        for projection in ("F1", "F2")
    ]:
        raise ValueError("Projection training rows differ from verified Similix artifacts")
    expected = example(bundle, manifest, renderer, "F1", "mp")
    heldout, = [row for row in rows(data / "eval.jsonl") if row["id"] == expected["id"]]
    if heldout != expected or any(message["role"] != "user" for message in heldout["messages"]):
        raise ValueError("Projection pilot requires the sealed MP F1 prompt")
    racket_path = shutil.which("racket")
    if racket_path is None:
        raise ValueError("Racket must be on PATH")
    racket = Path(racket_path).resolve()
    addon = Path(subprocess.check_output(
        [racket, "-e", "(display (find-system-path 'addon-dir))"], text=True
    )).resolve()
    residual = (bundle / "mp/f1-target.sim").read_text()
    observations = (bundle / "mp/interpreted.scm").read_bytes()
    baseline, error = execute(residual, bundle, racket, addon)
    if baseline != observations:
        raise ValueError(f"Exact Similix baseline failed under the scoring protocol: {error}")

    def grade(outputs, out):
        from tinker_multimodal.transform_cli import VerificationError

        candidate = outputs[heldout["id"]]["text"]
        (out / "candidate.sim").write_text(candidate)
        actual, failure = None, "no visible artifact"
        if candidate:
            try:
                actual, failure = execute(candidate, bundle, racket, addon)
            except VerificationError as error:
                failure = str(error)
        if actual is not None:
            (out / "candidate-observations.scm").write_bytes(actual)
        return {heldout["id"]: {"passed": actual == observations,
                                "error": failure or (None if actual == observations else "observations differ")}}

    return train, {heldout["id"]: heldout["messages"]}, grade


def measure(service, checkpoint, jobs, grade, out, renderer, cap):
    import tinker
    from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text
    from evaluate import strip_fence

    out.mkdir(parents=True, exist_ok=True)
    records_file = out / "samples.private.json"
    records = read(records_file) if records_file.exists() else {}
    def request(sampler, prompt, protocol):
        failures = []
        for attempt in range(3):
            try:
                sequence = sampler.sample(
                    prompt=prompt, num_samples=1, sampling_params=tinker.SamplingParams(
                        max_tokens=cap, temperature=0.0, stop=renderer.get_stop_sequences()
                    )
                ).result(timeout=240).sequences[0]
                message, _ = renderer.parse_response(list(sequence.tokens))
                _, answer = extract_tml_thinking_and_text(message)
                return {"protocol": protocol, "text": strip_fence(answer),
                        "tokens": len(sequence.tokens), "stop_reason": str(sequence.stop_reason),
                        "failed_attempts": failures}
            except Exception as exc:
                failures.append(type(exc).__name__)
                if attempt < 2:
                    time.sleep(2 ** attempt)
        return {"protocol": protocol, "failed_attempts": failures}

    pending = {}
    for job, messages in jobs.items():
        prompt = renderer.build_generation_prompt(messages, effort=0.0)
        protocol = {"checkpoint": checkpoint, "completion_cap": cap, "effort": 0.0,
                    "prompt_sha256": hashlib.sha256(json.dumps(messages).encode()).hexdigest(),
                    "prompt_tokens": int(prompt.length)}
        previous = records.get(job, {})
        if previous.get("protocol") != protocol or "text" not in previous:
            pending[job] = (prompt, protocol)
    if pending:
        sampler = service.create_sampling_client(model_path=checkpoint).result(timeout=90)
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {executor.submit(request, sampler, *inputs): job for job, inputs in pending.items()}
            for future in as_completed(futures):
                job = futures[future]
                record = future.result()
                records[job] = record
                write(records_file, records)
                print(f"{out.name} {job}: {record.get('tokens', record['failed_attempts'])}", flush=True)
    if any("text" not in records[job] for job in jobs):
        raise RuntimeError(f"Sampling exhausted retries in {out}")
    usage = {"prompt_tokens": sum(records[job]["protocol"]["prompt_tokens"] for job in jobs),
             "completion_tokens": sum(records[job]["tokens"] for job in jobs),
             "failed_attempts": sum(len(records[job]["failed_attempts"]) for job in jobs)}
    return {"checkpoint": checkpoint, "usage": usage, "scores": grade(records, out)}


def prune_recovery_samplers(final_sampler, previous_sampler, steps):
    import tinker

    sampler_directory, _, _ = final_sampler.rpartition("/")
    paths = {f"{sampler_directory}/stage17-step-{step:06d}" for step in range(1, steps)}
    if previous_sampler and previous_sampler != final_sampler:
        paths.add(previous_sampler)
    if paths:
        rest = tinker.RestClient()
        for path in sorted(paths):
            try:
                rest.delete_checkpoint_from_tinker_path(path).result(timeout=30)
                print(f"Pruned superseded recovery sampler {path}", flush=True)
            except Exception as exc:
                if getattr(exc, "status_code", None) != 404:
                    print(f"Recovery sampler cleanup failed for {path}: {type(exc).__name__}", flush=True)


def pilot(args, cfg, out):
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import (
        Stage17MixConfig, build_multimodal_sft_datums, run_stage17_unified_sft,
    )

    gate = read(args.gate)
    base = read(args.base)
    if gate["passed"] is not True or (gate["model"], gate["checkpoint"]) != (
        base["model"], base["sampler_checkpoint"]
    ) or gate["checkpoint"].replace("/sampler_weights/", "/weights/") != base["training_checkpoint"]:
        raise ValueError("Training checkpoint must match the passed Tier3C sampler")
    model = gate["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model),
                                      tokenizer_utils.get_tokenizer(model))
    data = ROOT / cfg["data"]
    if cfg["operator"] == "encoder":
        train, jobs, grade = encoder_data(data)
    elif cfg["operator"] == "projection":
        train, jobs, grade = projection_data(data, ROOT / cfg["bundle"], renderer)
    elif cfg["operator"] == "pseudo":
        sys.path.insert(0, str(ROOT / "tools/lm_pseudo"))
        # Import by path-specific name because Python already provides operator.
        from pseudo_operator import load_data

        train, jobs, grade = load_data(data)
    else:
        raise ValueError("Unknown operator")
    if any(row["split"] != "train" for row in train) or not train:
        raise ValueError("Expected only verified training rows")
    sizes = {row["id"]: build_multimodal_sft_datums(
        renderer, renderers.TrainOnWhat.CUSTOMIZED, row,
        effort=0.0, max_ctx=cfg["max_context"],
    )[1] for row in train}
    train_bytes = verified_training_bytes(data / "train.jsonl", train)
    protocol = {"config": cfg, "model": model, "baseline_sampler": gate["checkpoint"],
                "initial_training_checkpoint": base["training_checkpoint"], "rendered_rows": sizes,
                "train_sha256": hashlib.sha256(train_bytes).hexdigest(),
                "scope": "specialist-only"}
    if cfg["operator"] == "pseudo":
        protocol["sealed_prompt_sha256"] = {
            job: hashlib.sha256(json.dumps(messages).encode()).hexdigest()
            for job, messages in jobs.items()
        }
    inputs = out / "protocol.json"
    if inputs.exists() and read(inputs) != protocol:
        raise ValueError("Output directory belongs to a different training protocol")
    write(inputs, protocol)
    print(json.dumps(protocol, indent=2), flush=True)
    if args.check:
        return

    frozen_data = out / "verified-train.jsonl"
    pending = frozen_data.with_suffix(".tmp")
    pending.write_bytes(train_bytes)
    pending.replace(frozen_data)
    service = tinker.ServiceClient()

    def assess(checkpoint, phase):
        result = measure(service, checkpoint, jobs, grade, out / phase, renderer, cfg["completion_cap"])
        write(out / phase / "report.json", result)
        return result

    before = assess(gate["checkpoint"], "before")
    learner = Stage17MixConfig(
        model=model, initial_checkpoint=base["training_checkpoint"], output_dir=str(out),
        max_ctx=cfg["max_context"], effort=0.0, total_steps=cfg["steps"],
        sft_batch_size=len(train), num_tracks=(), num_train_tasks=0, num_eval_tasks=0,
        checkpoint_every=1, lr=cfg["learning_rate"], sft_sources=({"path": str(frozen_data)},),
    )
    state_path = out / "state.json"
    state = read(state_path) if state_path.exists() else {}
    previous_sampler = state.get("recovery_sampler_checkpoint")
    if not state.get("final"):
        run_stage17_unified_sft(learner, resume=bool(state))
        state = read(state_path)
    metrics = {row["step"]: row for row in rows(out / "metrics.jsonl")}
    if len(metrics) != cfg["steps"] or any(
        row.get("sft_skipped") != 0 or row.get("sft_datums") != len(train) for row in metrics.values()
    ):
        raise ValueError("Learner did not train all verified rows on each step")
    final_sampler = state["recovery_sampler_checkpoint"]
    prune_recovery_samplers(final_sampler, previous_sampler, cfg["steps"])
    after = assess(final_sampler, "after")
    write(out / "comparison.json", {
        **protocol, "before": before, "after": after,
        "training": {"steps": cfg["steps"], "rendered_tokens": sum(sizes.values()) * cfg["steps"],
                     "metrics": list(metrics.values()), "checkpoint": state["recovery_training_checkpoint"]},
        "cost_basis": "Token counts from successful requests. USD billing is unavailable in this report.",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--gate", type=Path, default=ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json")
    parser.add_argument("--base", type=Path, default=ROOT / "runs/inkling-v17-tier3c-polish-bridge-antiloop-num/summary.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = read(args.config)
    out = ROOT / cfg["output"]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pilot(args, cfg, out)


if __name__ == "__main__":
    main()
