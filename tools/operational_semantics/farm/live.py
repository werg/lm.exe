#!/usr/bin/env python3
"""Sample a gated prose/fixed/active portfolio without opening blind gold."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import subprocess

from probe import FIXED, public_catalog, run, support

CONDITIONS = ("prose", "fixed", "active")
SYSTEM = (
    "Assess how the supplied upstream program behaves under the stated invocation. "
    "Place one valid JSON object in your final answer. Preserve value types, exit statuses, and ordering. "
    "Never invent a native observation."
)
PROSE = {
    "gnu-make": (
        "Make first expands prerequisite relationships and then selects recipes by comparing normal prerequisite "
        "timestamps against the target. An order-only prerequisite can run without making its dependent stale. "
        "Query mode returns 0 when up to date, 1 when work is needed, and 2 on error. Recipe commands are printed "
        "unless silenced by @. A leading - ignores failure. Target-specific variables can reach prerequisites; "
        "an override can defeat a command-line variable."
    ),
    "vimscript": (
        "Editor mappings execute on the current buffer, with positions and mode affecting text objects. "
        "An operator can replace paired delimiters without modifying surrounding content. "
        "A line changed in memory has no disk effect until it is written. Buffer-local options can select "
        "how transformations format their inserted delimiters."
    ),
    "webassembly": (
        "WebAssembly i32 values wrap modulo 2^32 and observables use signed i32 representation. "
        "Linear memory pages are 65,536 bytes. A load or store checks the entire requested byte range before "
        "access. A trap terminates that invocation; later independent invocations may continue. "
        "memory.grow returns the old size on success and i32 -1 on failure. Imported memory is shared with the host."
    ),
    "dot": (
        "DOT assigns default attributes to graph objects in their scope and expands edges into concrete endpoints. "
        "Subgraphs associate sets of existing node identities. Node names identify nodes across repeated statements. "
        "Edges can inherit attributes and preserve multiplicity in a non-strict graph. "
        "Layout geometry is outside this semantic view."
    ),
}


def serialize(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def decoded(text):
    text = text.strip()
    fence = re.fullmatch(r"```[^\n]*\n(.*?)\n```", text, re.S)
    def unique(items):
        if len({key for key, _ in items}) != len(items):
            raise ValueError("duplicate JSON object key")
        return dict(items)
    return json.loads(fence[1] if fence else text, object_pairs_hook=unique)


def display(result):
    payload = serialize(result)
    if len(payload.encode()) > 24000:
        raise ValueError("public observation exceeds the display budget")
    return payload


def digest(messages):
    return hashlib.sha256(serialize(messages).encode()).hexdigest()


def episode(row, mode, samples, cache, observe_cache):
    from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text
    import tinker

    path = samples.output / mode / (row["id"].replace("/", "__") + ".json")
    if path.exists():
        return json.loads(path.read_text())
    family = row["language"]
    text = row["messages"][0]["content"] + "\n\nOperational prose:\n" + PROSE[family]
    if mode == "fixed":
        text += f"\n\n{samples.dose} fixed public native observations:\n" + "\n".join(
            display(observe_cache[(family, serialize(request))]) for request in FIXED[family][:samples.dose])
    elif mode == "active":
        text += "\n\nPublic probe names and argument bounds:\n" + serialize(public_catalog(family))
    instructions = (
        "\n\nYou must run at least one public native probe before answering. "
        "Output {\"probe\":\"allowed public name\",\"args\":{...}} to request one. "
        f"You have {samples.dose} attempts. "
        "A probe cannot run or reveal blind cases. After probing, return {\"answer\": <the requested JSON result>}."
        if mode == "active" else
        "\n\nReturn {\"answer\": <the requested JSON result>}."
    )
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text + instructions}]
    journal = []
    successful_probes = 0

    def write(answer=None, error=None):
        record = {"id": row["id"], "language": family, "condition": mode, "successful_probes": successful_probes,
                  "messages": messages, "journal": journal, "error": error, "has_answer": error is None}
        if error is None:
            record["answer"] = answer
        support.atomic(path, json.dumps(record, ensure_ascii=False) + "\n")
        return record

    turns = samples.dose + 1 if mode == "active" else 1
    for turn in range(turns):
        max_tokens = samples.tokens
        model_input = samples.renderer.build_generation_prompt(messages, effort=samples.effort)
        if int(model_input.length) + max_tokens >= 65536:
            return write(error="context_limit")
        generation = {"prompt_sha256": digest(messages), "prompt_tokens": int(model_input.length), "max_tokens": max_tokens}
        try:
            response = samples.sampler.sample(prompt=model_input, num_samples=1, sampling_params=tinker.SamplingParams(
                max_tokens=max_tokens, temperature=0.0, stop=samples.renderer.get_stop_sequences())).result(timeout=180)
            sequence = response.sequences[0]
            tokens = list(sequence.tokens)
            parsed, _ = samples.renderer.parse_response(tokens)
            _, text = extract_tml_thinking_and_text(parsed)
            generation.update(tokens=len(tokens), stop_reason=str(sequence.stop_reason))
        except Exception as error:
            generation["exception"] = type(error).__name__
            journal.append(generation)
            return write(error="sampling_error")
        journal.append(generation)
        messages.append({"role":"assistant", "content":text or ""})
        try:
            payload = decoded(text or "")
        except ValueError:
            payload = None
        if isinstance(payload, dict) and set(payload) == {"answer"}:
            if mode != "active" or successful_probes:
                try:
                    serialize(payload["answer"])
                except ValueError:
                    return write(error="non_json_answer")
                return write(answer=payload["answer"])
            feedback = "A successful public probe is required before submitting."
        elif mode == "active" and turn < samples.dose:
            try:
                observation = run(cache, family, payload)
                feedback = "Public native observation:\n" + display(observation)
                successful_probes += 1
                generation["probe"] = payload
                generation["observed_sha256"] = hashlib.sha256(serialize(observation).encode()).hexdigest()
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                feedback = "Public probe rejected: " + str(error)[:220]
                generation["probe_error"] = True
        else:
            return write(error="no_final_json")
        remaining = samples.dose - turn - 1
        messages.append({"role": "user", "content": feedback + (
            f"\n{remaining} public probe attempts remain. Return another probe or a final answer." if remaining else
            "\nNo probe attempts remain. Return your final answer JSON now.")})
    return write(error="no_final_json")


class Sampler:
    def __init__(self, gate, args):
        import tinker
        from tinker_cookbook import model_info, renderers, tokenizer_utils

        self.effort, self.tokens, self.dose, self.output = args.effort, args.tokens, args.dose, args.out
        model = gate["model"]
        self.renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model),
                                               tokenizer_utils.get_tokenizer(model))
        self.sampler = tinker.ServiceClient().create_sampling_client(model_path=gate["checkpoint"]).result(timeout=60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=support.ROOT / "runs/operational-semantics-farm/blind.jsonl")
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=support.ROOT / "runs/operational-semantics-public-cache")
    parser.add_argument("--out", type=Path, default=support.ROOT / "runs/operational-semantics-live")
    parser.add_argument("--effort", type=float, default=0.1)
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--dose", type=int, choices=(1, 2), default=2)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    gate = json.loads(args.gate.read_text())
    if gate.get("passed") is not True:
        raise ValueError("sampling requires a passed checkpoint gate")
    rows = read_rows(args.prompts)
    if not rows or len({row["id"] for row in rows}) != len(rows) or any(row["split"] != "blind" or
                       row["language"] not in PROSE or len(row["messages"]) != 1 or
                       row["messages"][0]["role"] != "user" for row in rows):
        raise ValueError("the panel must contain only unique blind prompts")
    protocol = {"gate": {key: gate[key] for key in ("model","checkpoint")}, "effort": args.effort,
                "tokens": args.tokens, "probe_slots": args.dose, "fixed_examples": args.dose, "conditions": list(CONDITIONS),
                "prompts_sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
                "probe_code_sha256": hashlib.sha256(Path(__file__).with_name("probe.py").read_bytes()).hexdigest()}
    path = args.out / "protocol.json"
    if path.is_file() and json.loads(path.read_text()) != protocol:
        raise ValueError("existing sampling receipts use another protocol")
    support.atomic(path, json.dumps(protocol, indent=2) + "\n")
    fixed = {(family, serialize(request)): run(args.cache, family, request)
             for family, requests in FIXED.items() for request in requests[:args.dose]}
    support.atomic(args.out / "fixed-native-observations.json", json.dumps(list(fixed.values()), indent=2) + "\n")
    samples = Sampler(gate, args)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(episode, row, mode, samples, args.cache, fixed): (row["id"], mode)
                   for mode in CONDITIONS for row in rows}
        complete = []
        for future in as_completed(futures):
            record = future.result()
            complete.append(record)
            print(record["condition"], record["id"], record["successful_probes"],
                  "answer" if record["has_answer"] else record["error"], flush=True)
    for mode in CONDITIONS:
        selected = [record for record in complete if record["condition"] == mode]
        predictions = [{"id": row["id"], "result": row["answer"]} for row in selected if row["has_answer"]]
        support.atomic(args.out / (mode + "-predictions.jsonl"),
                       "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
