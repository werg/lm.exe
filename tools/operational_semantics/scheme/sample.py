"""Sample a single sealed operational-observation prompt on gated Tier3C."""
import argparse
import hashlib
import json
import os
from os.path import commonprefix
from pathlib import Path
import time

from build import ROOT, canonical, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "runs/operational-scheme-mp")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/operational-scheme-mp/tier3c")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    job = "mp-power:three-x-two-y:event-7"
    row, = [item for item in map(json.loads, (args.data / "dev.jsonl").read_text().splitlines()) if item["id"] == job]
    if row["split"] != "dev" or [entry["role"] for entry in row["messages"]] != ["user"]:
        raise ValueError("Expected a sealed dev row")

    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text
    from tinker_js.spec_to_exec import _read_tinker_api_key

    api_key = _read_tinker_api_key()
    if not api_key:
        raise RuntimeError("Missing Tinker authentication")
    os.environ["TINKER_API_KEY"] = api_key
    gate = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_text())
    if not gate["passed"]:
        raise ValueError("Expected the passing Tier3C checkpoint")
    model = gate["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    effort = 0.0
    before = renderer.build_generation_prompt(row["messages"], effort=effort).to_ints()
    suffixes = []
    for sentinel in ("alpha", "beta"):
        sample, _ = renderer.build_supervised_example(
            row["messages"] + [{"role": "assistant", "content": sentinel}], effort=effort,
        )
        tokens = sample.to_ints()
        if tokens[:len(before)] != before:
            raise ValueError("Renderer generation and supervised prefixes differ")
        suffixes.append(tokens[len(before):])
    prefix = commonprefix(suffixes)
    if renderer.tokenizer.decode(prefix) != "<|message_model|><|content_text|>":
        raise ValueError("Unexpected visible answer prefix")
    prompt = tinker.ModelInput.from_ints(before + prefix)
    sampler = tinker.ServiceClient().create_sampling_client(model_path=gate["checkpoint"]).result(timeout=60)
    start = time.monotonic()
    sequence = sampler.sample(
        prompt=prompt, num_samples=1, sampling_params=tinker.SamplingParams(
            max_tokens=1024, seed=17, temperature=0.0, stop=renderer.get_stop_sequences(),
        ),
    ).result(timeout=120).sequences[0]
    message, parsed = renderer.parse_response(prefix + list(sequence.tokens))
    _, prediction = extract_tml_thinking_and_text(message)
    (args.output / "candidate.json").write_text(prediction)
    gold = json.loads((args.data / "dev-gold.private.json").read_text())[job]
    verdict = "mismatch"
    field_matches = {}
    try:
        actual = json.loads(prediction)
        if canonical(actual) == canonical(gold):
            verdict = "matched"
        if isinstance(actual, dict):
            field_matches = {key: key in actual and canonical(actual[key]) == canonical(value)
                             for key, value in gold.items()}
    except (ValueError, TypeError):
        verdict = "invalid_json"
    report = {
        "id": job, "model": model, "checkpoint": gate["checkpoint"], "effort": effort,
        "max_tokens": 1024, "seed": 17, "temperature": 0.0, "visible_channel": True,
        "prompt_tokens": int(prompt.length), "completion_tokens": len(sequence.tokens),
        "prompt_sha256": hashlib.sha256(canonical(row["messages"]).encode()).hexdigest(),
        "candidate_sha256": hashlib.sha256(prediction.encode()).hexdigest(),
        "stop_reason": str(sequence.stop_reason), "parsed": bool(parsed),
        "verdict": verdict, "field_matches": field_matches, "elapsed_seconds": round(time.monotonic() - start, 3),
    }
    write(args.output / "sample.json", report)
    print(canonical(report), flush=True)


if __name__ == "__main__":
    main()
