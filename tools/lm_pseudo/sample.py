"""Sample one held-out CommonJS module using the passing Tier3C checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

ROW_ID = "mkdirp:lower:mkdirp/lib/use-native.js"
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev", type=Path)
    parser.add_argument("checkpoint_report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--effort", type=float, default=0.4)
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = (json.loads(line) for line in args.dev.read_text().splitlines() if line.strip())
    row, = [item for item in rows if item["id"] == ROW_ID]
    if row["split"] != "dev" or [item["role"] for item in row["messages"]] != ["user"]:
        raise ValueError("Expected the sealed developer evaluation prompt")
    gate = json.loads(args.checkpoint_report.read_text())
    if not gate["passed"] or gate["model"] != MODEL:
        raise ValueError("Expected the Tier3C canary report")

    from tinker_js.spec_to_exec import _read_tinker_api_key
    api_key = _read_tinker_api_key()
    if not api_key:
        raise RuntimeError("Missing Tinker authentication")
    os.environ["TINKER_API_KEY"] = api_key

    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text

    renderer = renderers.get_renderer(
        model_info.get_recommended_renderer_name(MODEL), tokenizer_utils.get_tokenizer(MODEL),
    )
    effort, max_tokens = args.effort, args.max_tokens
    prompt = renderer.build_generation_prompt(row["messages"], effort=effort)
    service = tinker.ServiceClient()
    sampler = service.create_sampling_client(model_path=gate["checkpoint"]).result()
    start = time.monotonic()
    response = sampler.sample(
        prompt=prompt,
        num_samples=1,
        sampling_params=tinker.SamplingParams(
            max_tokens=max_tokens, temperature=0.0, stop=renderer.get_stop_sequences(),
        ),
    ).result()
    sequence = response.sequences[0]
    message, parsed = renderer.parse_response(list(sequence.tokens))
    thinking, prediction = extract_tml_thinking_and_text(message)
    (args.output / "candidate.json").write_text(prediction)
    evidence = {
        "id": ROW_ID, "checkpoint": gate["checkpoint"], "model": MODEL,
        "max_tokens": max_tokens, "effort": effort, "temperature": 0.0,
        "prompt_tokens": int(prompt.length), "completion_tokens": len(sequence.tokens),
        "stop_reason": str(sequence.stop_reason), "parsed": bool(parsed),
        "thinking_chars": len(thinking or ""), "candidate_sha256": hashlib.sha256(prediction.encode()).hexdigest(),
        "prompt_sha256": hashlib.sha256(row["messages"][0]["content"].encode()).hexdigest(),
        "elapsed_seconds": round(time.monotonic() - start, 3),
    }
    (args.output / "sample.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
