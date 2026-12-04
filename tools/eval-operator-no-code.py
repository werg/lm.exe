#!/usr/bin/env python3
"""Compare frozen Wave 50/51 prompts against explicit shared lm.pseudo Apply."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
import hashlib
from io import StringIO
import json
from pathlib import Path
import re
from statistics import mean
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from tinker_multimodal.pseudo_runner import run as run_pseudo
from wave50_optimality_rl import make_wave50_infeasible_mutation, verify_wave50_prediction
from wave51_code_as_reasoning import _mutate_json_value, get_gold_assistant_text, verify_wave51_prediction
from wave51_track_d import _parse_png_ihdr_and_chunks

WAVES = {
    "wave50-end-to-end-optimality-rl": {
        "wave50a-jsplib-ft06": "input.jobs is an array of [machine, duration] pairs grouped by job.",
        "wave50a-jooken-knapsack2d": "input.values, input.weights, and input.capacities are arrays from the specification.",
    },
    "wave51-code-as-reasoning-step": {
        "w51a-eval-shampoo-rolling4-surges": "input is an array of objects with month and numeric sales fields.",
        "w51d-eval-png-ihdr-ffox-eval": "input is the array of integer bytes given as hex in the specification.",
    },
}

PSEUDO_SYSTEM = """Solve the user's specification by returning source for one executable lm.pseudo/1 CommonJS module.
The grader compiles the returned source into the shared IR and calls module.exports(input) once
with the supplied JSON data. Return the requested result object from that function.
Use functions, object literals, indexing, numeric arithmetic and comparisons, if, while,
var declarations in for loops, and normal string and array methods. Create an empty array
with ''.split(''). There are no array literals, bitwise operators, Node APIs, external
modules, or eval. For bitwise algorithms, use integer arithmetic. Return source only,
as plain text or one fenced block. The user's result schema applies to the function's
return value; the final response itself must be the executable source."""


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def input_data(row_id, prompt):
    if row_id.endswith("ft06"):
        jobs = [json.loads(value) for value in re.findall(r"^  Job \d+: (\[.*\])$", prompt, re.M)]
        if len(jobs) != 6:
            raise ValueError("Frozen job shop prompt changed")
        return {"jobs": jobs}
    if row_id.endswith("knapsack2d"):
        profits = re.search(r"^Item profits .*?: (\[.*\])$", prompt, re.M)
        dimensions = re.findall(r"^Weight dimension .*?`(\d+)`\): (\[.*\])$", prompt, re.M)
        if not profits or len(dimensions) != 2:
            raise ValueError("Frozen knapsack prompt changed")
        return {"values": json.loads(profits[1]), "weights": [json.loads(weights) for _, weights in dimensions],
                "capacities": [int(capacity) for capacity, _ in dimensions]}
    if "shampoo" in row_id:
        raw = re.search(r"```csv\n([^\x60]+)```", prompt)
        return [{"month": row["month"], "sales": float(row["sales"])} for row in csv.DictReader(StringIO(raw[1]))]
    raw = re.search(r"Hex bytes: `([a-f0-9]+)`", prompt)
    return list(bytes.fromhex(raw[1]))


def native_wave51(row_id, data):
    if "shampoo" in row_id:
        sales = [row["sales"] for row in data]
        averages = [mean(sales[index:index + 4]) for index in range(len(sales) - 3)]
        surges = [data[index]["month"] for index in range(1, len(data))
                  if (sales[index] - sales[index - 1]) / sales[index - 1] > 0.30]
        return {"cumulative_sales": round(sum(sales), 2), "max_4period_ma": round(max(averages), 4),
                "min_4period_ma": round(min(averages), 4), "mom_gt_30pct_surge_months": surges,
                "surge_count": len(surges)}
    parsed = _parse_png_ihdr_and_chunks(bytes(data))
    first = parsed["first_chunk"]
    ihdr = parsed["ihdr"]
    return {"signature_valid": first["crc_valid"], "chunk_type": first["type"], "chunk_length": first["length"],
            "width": ihdr["width"], "height": ihdr["height"], "bit_depth": ihdr["bit_depth"],
            "color_type": ihdr["color_type"], "crc32_hex": first["crc_hex"]}


def grade(wave, row, answer):
    result = verify_wave50_prediction(row, answer) if wave.startswith("wave50") else verify_wave51_prediction(row, answer)
    fields = ("passed", "score", "reason", "feasible", "objective", "naive_objective",
              "reference_objective", "optimality_ratio")
    return {key: result[key] for key in fields if key in result}


def preflight(runs):
    cohort = {}
    evidence = {}
    for wave, ids in WAVES.items():
        path = runs / wave / "eval.jsonl"
        raw = path.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        selected = {row["id"]: row for row in rows if row["id"] in ids}
        if selected.keys() != ids.keys():
            raise ValueError(f"Missing frozen rows in {path}")
        for row_id, row in selected.items():
            direct = [message for message in row["messages"] if message["role"] in ("system", "user")]
            if row["split"] != "eval" or [message["role"] for message in direct] != ["system", "user"]:
                raise ValueError(f"{row_id} is not a frozen single-turn evaluation")
            metadata = row["metadata"]
            if not metadata["realOss"] or not metadata["oss_repo"] or not metadata["oss_license"]:
                raise ValueError(f"Missing OSS provenance for {row_id}")
            data = input_data(row_id, direct[-1]["content"])
            if wave.startswith("wave50"):
                expected = row["verifier"]["instance"]
                if any(expected[key] != value for key, value in data.items()):
                    raise ValueError(f"Prompt and native feasibility oracle data disagree for {row_id}")
                positive = grade(wave, row, row["verifier"]["gold_solution"])
                negative = grade(wave, row, make_wave50_infeasible_mutation(row))
            else:
                native = native_wave51(row_id, data)
                positive = grade(wave, row, json.dumps(native))
                if not grade(wave, row, get_gold_assistant_text(row))["passed"]:
                    raise ValueError(f"Frozen gold completion failed for {row_id}")
                negative = grade(wave, row, json.dumps(_mutate_json_value(native)))
            if not positive["passed"] or negative["passed"]:
                raise ValueError(f"Grade controls failed for {row_id}")
            cohort[row_id] = (wave, row, data, direct, [
                {"role": "system", "content": PSEUDO_SYSTEM + "\n\nInput binding for this task. " + ids[row_id]},
                direct[-1],
            ])
            evidence[row_id] = {"wave": wave, "file_sha256": hashlib.sha256(raw).hexdigest(),
                                "original_prompt_sha256": digest(direct), "input_sha256": digest(data),
                                "oss_repo": metadata["oss_repo"], "oss_license": metadata["oss_license"],
                                "positive_control": positive, "negative_control": negative}

    catalog_path = runs / "interpreter-encoder/public.jsonl"
    with catalog_path.open() as stream:
        catalog = json.loads(next(stream))
    control = run_pseudo("lower", expression=catalog["expression"])
    outputs = [run_pseudo("apply-one", ir=control, args=[count]) for count in catalog["counts"]]
    if any(type(value) is not int for value in outputs) or outputs != catalog["expected"]:
        raise ValueError("Shared runtime failed the native gettext ABI control")
    abi = {"source_id": catalog["id"], "source_sha256": catalog["provenance"]["source_sha256"],
           "checked_counts": len(outputs)}
    for row_id, (wave, row, data, _, _) in cohort.items():
        if grade(wave, row, json.dumps(data))["passed"]:
            raise ValueError(f"Original input passed as the answer for {row_id}")
        evidence[row_id]["shared_runtime_abi_control"] = abi
        evidence[row_id]["original_input_rejected_as_answer"] = True
    return cohort, evidence


def strip_source(text):
    stripped = text.strip()
    match = re.fullmatch(r"```[^\n]*\n(.*?)\n```", stripped, re.S)
    return match[1] if match else stripped


def execute_pseudo(visible, data, wave, row):
    start = time.monotonic()
    evidence = {}
    try:
        source = strip_source(visible)
        if not source or len(source.encode()) > 65536:
            raise ValueError("No visible executable source or source exceeds the bound")
        artifact = run_pseudo("compile", source=source)
        evidence["artifact_sha256"] = digest(artifact)
        result = run_pseudo("apply-one", ir=artifact, args=[data])
        evidence.update(grade(wave, row, json.dumps(result, allow_nan=False)))
    except Exception as error:
        evidence.update(passed=False, score=0.0, reason=f"{type(error).__name__}: {str(error)[-500:]}")
    evidence["execution_seconds"] = round(time.monotonic() - start, 3)
    return evidence


def sample(cohort, gate, out, budget, effort):
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text

    model = gate["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model),
                                      tokenizer_utils.get_tokenizer(model))
    cache = out / "samples.private.json"
    records = json.loads(cache.read_text()) if cache.exists() else {}
    pending = {}
    for row_id, (_, _, _, direct, pseudo) in cohort.items():
        for arm, messages in (("direct", direct), ("pseudo", pseudo)):
            key = f"{row_id}/{arm}"
            prompt = renderer.build_generation_prompt(messages, effort=effort)
            cap = budget - prompt.length
            if cap <= 0:
                raise ValueError(f"Rendered prompt exhausts the total token budget for {key}")
            protocol = {"model": model, "checkpoint": gate["checkpoint"], "prompt_sha256": digest(messages),
                        "prompt_tokens": prompt.length, "generation_cap": cap, "effort": effort,
                        "total_token_cap": budget}
            cached = records.get(key, {})
            if cached.get("protocol") != protocol or "text" not in cached:
                pending[key] = (prompt, protocol)
    if not pending:
        return records

    service = tinker.ServiceClient()
    sampler = service.create_sampling_client(model_path=gate["checkpoint"]).result(timeout=90)

    def request(prompt, protocol):
        errors = []
        start = time.monotonic()
        for attempt in range(3):
            try:
                result = sampler.sample(prompt=prompt, num_samples=1, sampling_params=tinker.SamplingParams(
                    max_tokens=protocol["generation_cap"], temperature=0.0, stop=renderer.get_stop_sequences()
                )).result(timeout=240).sequences[0]
                message, _ = renderer.parse_response(list(result.tokens))
                _, visible = extract_tml_thinking_and_text(message)
                return {"protocol": protocol, "text": visible, "generated_tokens": len(result.tokens),
                        "stop_reason": str(result.stop_reason), "errors": errors,
                        "elapsed_seconds": round(time.monotonic() - start, 3)}
            except Exception as error:
                errors.append(type(error).__name__)
                if attempt < 2:
                    time.sleep(2 ** attempt)
        return {"protocol": protocol, "errors": errors, "elapsed_seconds": round(time.monotonic() - start, 3)}

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(request, *pair): key for key, pair in pending.items()}
        for future in as_completed(futures):
            key = futures[future]
            records[key] = future.result()
            write(cache, records)
            print(f"{key} {records[key].get('generated_tokens', records[key]['errors'])}", flush=True)
    return records


def score(cohort, records):
    result = {}
    for row_id, (wave, row, data, _, _) in cohort.items():
        pair = {}
        for arm in ("direct", "pseudo"):
            record = records[f"{row_id}/{arm}"]
            evidence = {k: v for k, v in record.items() if k != "text"}
            if "text" not in record:
                evidence.update(passed=None, reason="Sampling exhausted retries")
            elif arm == "direct":
                try:
                    evidence.update(grade(wave, row, record["text"]))
                except Exception as error:
                    evidence.update(passed=False, score=0.0, reason=f"Grade error: {type(error).__name__}")
            else:
                evidence.update(execute_pseudo(record["text"], data, wave, row))
            if "generated_tokens" in record:
                evidence["total_tokens"] = record["protocol"]["prompt_tokens"] + record["generated_tokens"]
            pair[arm] = evidence
        result[row_id] = pair
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--gate", type=Path, default=ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=8192)
    parser.add_argument("--effort", type=float, default=0.1)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    gate = json.loads(args.gate.read_text())
    if gate["passed"] is not True:
        raise ValueError("Expected a passing Tier3C canary gate")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cohort, controls = preflight(args.runs)
        write(args.output / "controls.json", controls)
        if not args.check:
            records = sample(cohort, gate, args.output, args.budget, args.effort)
            result = score(cohort, records)
            runtime_paths = ("tools/lm_pseudo/core.mjs", "tools/universal_ir/plural.mjs",
                             "training/tinker_multimodal/pseudo_runner.py")
            write(args.output / "report.json", {
                "scope": "quarantined evaluation", "checkpoint": gate["checkpoint"],
                "total_token_cap_per_arm": args.budget, "effort": args.effort, "pairs": result,
                "runtime_sha256": {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                                   for path in runtime_paths},
                "passed": {arm: sum(pair[arm]["passed"] is True for pair in result.values())
                           for arm in ("direct", "pseudo")},
                "sampling_failures": {arm: sum(pair[arm]["passed"] is None for pair in result.values())
                                      for arm in ("direct", "pseudo")},
            })


if __name__ == "__main__":
    main()
