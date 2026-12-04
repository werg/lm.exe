#!/usr/bin/env python3
"""Sample the gated Tier3C checkpoint on blind downstream SQLite operation streams."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import math
from pathlib import Path
import re
import time

from build import ROOT, blob, encode, exact
from tinker_js.canary_gate import require_passing_canary

DEFAULT_CASES = (
    "sqlite-utils/test_nested_atomic_rolls_back_to_savepoint",
    "sqlite-utils/test_executescript_does_not_commit_open_atomic_block",
    "sqlite-utils/test_nested_atomic_preserves_error_from_transaction_destroying_trigger",
    "peewee/test_simple_nested",
)
FIELDS = ("event", "in_transaction", "writer", "reader", "error")


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write(path, obj):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def score(expected, predicted):
    valid = isinstance(predicted, list) and all(isinstance(item, dict) for item in predicted)
    pairs = list(zip(expected, predicted)) if valid else []
    matched = sum(exact(actual, got) for actual, got in pairs)
    return {
        "passed": valid and len(predicted) == len(expected) and matched == len(expected),
        "checkpoints": len(expected), "matched_checkpoints": matched,
        "matched_fields": {field: sum(field in got and exact(actual[field], got[field]) for actual, got in pairs)
                           for field in FIELDS},
        "final_checkpoint_passed": valid and bool(predicted) and exact(expected[-1], predicted[-1]),
    }


def parse_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def accept_unique_statement_labels(predicted, receipt):
    if not isinstance(predicted, list):
        return predicted, 0
    labels = {}
    for index, event in enumerate(receipt["raw_events"]):
        sql = event["wire"].get("sql")
        if sql:
            label = sql.strip()
            labels[label] = index if label not in labels else None
    result, count = [], 0
    for item in predicted:
        event = item.get("event") if isinstance(item, dict) else None
        mapped = labels.get(event.strip()) if isinstance(event, str) else None
        if mapped is not None:
            item = {**item, "event": mapped}
            count += 1
        result.append(item)
    return result, count


def run(args, gate, rows, gold):
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text

    model = gate["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model),
                                      tokenizer_utils.get_tokenizer(model))
    result_file = args.data / "model-samples.private.json"
    records = json.loads(result_file.read_text()) if result_file.exists() else {}
    pending = {}
    for case, row in rows.items():
        prompt = renderer.build_generation_prompt(row["messages"], effort=args.effort)
        protocol = {"checkpoint": gate["checkpoint"], "model": model,
                    "messages_sha256": blob(encode(row["messages"]).encode()),
                    "native_receipt_sha256": row["native_receipt_sha256"],
                    "effort": args.effort, "max_tokens": args.max_tokens, "prompt_tokens": prompt.length}
        old = records.get(case, {})
        if old.get("protocol") != protocol or "text" not in old:
            pending[case] = (prompt, protocol)

    if pending:
        service = tinker.ServiceClient()
        sampler = service.create_sampling_client(model_path=gate["checkpoint"]).result(timeout=90)

        def request(prompt, protocol):
            errors = []
            start = time.monotonic()
            for attempt in range(3):
                try:
                    sequence = sampler.sample(prompt=prompt, num_samples=1, sampling_params=tinker.SamplingParams(
                        max_tokens=args.max_tokens, temperature=0.0, stop=renderer.get_stop_sequences()
                    )).result(timeout=240).sequences[0]
                    message, _ = renderer.parse_response(list(sequence.tokens))
                    _, visible = extract_tml_thinking_and_text(message)
                    return {"protocol": protocol, "text": visible, "tokens": len(sequence.tokens),
                            "stop_reason": str(sequence.stop_reason), "errors": errors,
                            "elapsed_seconds": round(time.monotonic() - start, 3)}
                except Exception as error:
                    errors.append(type(error).__name__)
                    if attempt < 2:
                        time.sleep(2 ** attempt)
            return {"protocol": protocol, "errors": errors}

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {executor.submit(request, *pair): case for case, pair in pending.items()}
            for future in as_completed(futures):
                case = futures[future]
                records[case] = future.result()
                write(result_file, records)
                print(f"{case} {records[case].get('tokens', records[case]['errors'])}", flush=True)

    results = {}
    for case in rows:
        record = records[case]
        visible = record.get("text", "").strip()
        match = re.fullmatch(r"```(?:json)?\s*(.*?)```", visible, re.S)
        try:
            prediction = json.loads(match[1] if match else visible,
                                    parse_constant=parse_number, parse_float=parse_number)
            parsed = True
        except ValueError:
            prediction, parsed = None, False
        receipt = gold[case]
        normalized, resolved = accept_unique_statement_labels(prediction, receipt)
        results[case] = {**{key: value for key, value in record.items() if key != "text"},
                         **score(receipt["expected"], normalized), "parsed": parsed,
                         "strict_integer_index_score": score(receipt["expected"], prediction),
                         "unambiguous_statement_labels": resolved, "sampling_error": "text" not in record}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "runs/operational-sqlite")
    parser.add_argument("--gate", type=Path, default=ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json")
    parser.add_argument("--case", action="append")
    parser.add_argument("--effort", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    gate = json.loads(args.gate.read_text())
    require_passing_canary(args.gate, model=gate["model"], initial_checkpoint=None)
    all_rows = {row["id"]: row for row in read(args.data / "blind.jsonl")}
    gold = {row["id"]: row for row in read(args.data / "receipts.private.jsonl")}
    cases = args.case or DEFAULT_CASES
    rows = {case: all_rows[case] for case in cases}
    for case, row in rows.items():
        receipt = gold[case]
        if (row["split"] != "blind" or [item["role"] for item in row["messages"]] != ["system", "user"]
                or receipt["prompt_sha256"] != blob(row["messages"][-1]["content"].encode())
                or row["native_receipt_sha256"] != blob(encode(receipt).encode())):
            raise ValueError(f"{case} has mismatched sealed prompts or native receipts")
        expected = receipt["expected"]
        stale = [*expected[:-2], {**expected[-3], "event": expected[-2]["event"]}, expected[-1]]
        if exact(stale, expected):
            stale[1] = {**expected[0], "event": expected[1]["event"]}
        if not score(expected, expected)["passed"] or score(expected, stale)["passed"]:
            raise ValueError(f"{case} failed exact and intermediate-only controls")
    if args.check:
        return
    with (args.data / "sample.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        results = run(args, gate, rows, gold)
        report = {"scope": "blind direct semantic forecasting", "checkpoint": gate["checkpoint"], "cases": results,
                  "passed": sum(value["passed"] for value in results.values()),
                  "strict_integer_index_passed": sum(value["strict_integer_index_score"]["passed"] for value in results.values()),
                  "matched_checkpoints": sum(value["matched_checkpoints"] for value in results.values()),
                  "total_checkpoints": sum(value["checkpoints"] for value in results.values()),
                  "prompt_tokens": sum(value["protocol"]["prompt_tokens"] for value in results.values()),
                  "completion_tokens": sum(value.get("tokens", 0) for value in results.values()),
                  "sampling_errors": sum(value["sampling_error"] for value in results.values())}
        write(args.data / "model-report.json", report)
        print(encode({key: value for key, value in report.items() if key != "cases"}))


if __name__ == "__main__":
    main()
