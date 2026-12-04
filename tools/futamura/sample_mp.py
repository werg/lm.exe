"""Sample the gated Inkling checkpoint on the held-out MP first projection."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from export_supervision import MODEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_rows", type=Path)
    parser.add_argument("checkpoint_report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-tokens", type=int, default=8192)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.eval_rows.read_text().splitlines() if line.strip()]
    row, = [row for row in rows if row["id"] == "similix-f1-mp"]
    if row["split"] != "eval" or any(message["role"] != "user" for message in row["messages"]):
        raise ValueError("Expected the sealed MP prompt without any assistant messages")
    checkpoint = json.loads(args.checkpoint_report.read_text())
    if not checkpoint["passed"] or checkpoint["model"] != MODEL:
        raise ValueError("Expected a passing canary report for the tokenizer model")

    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text

    renderer = renderers.get_renderer(
        model_info.get_recommended_renderer_name(MODEL), tokenizer_utils.get_tokenizer(MODEL),
    )
    effort = 0.0
    prompt = renderer.build_generation_prompt(row["messages"], effort=effort)
    client = tinker.ServiceClient()
    sampler = client.create_sampling_client(model_path=checkpoint["checkpoint"]).result()
    args.output.mkdir(parents=True)
    t0 = time.monotonic()
    sample = sampler.sample(
        prompt=prompt,
        num_samples=1,
        sampling_params=tinker.SamplingParams(
            max_tokens=args.max_tokens, temperature=0.0, stop=renderer.get_stop_sequences(),
        ),
    ).result()
    sequence = sample.sequences[0]
    message, parsed = renderer.parse_response(list(sequence.tokens))
    thinking, prediction = extract_tml_thinking_and_text(message)
    (args.output / "candidate.sim").write_text(prediction)
    evidence = {
        "id": row["id"], "checkpoint": checkpoint["checkpoint"], "model": MODEL,
        "prompt_tokens": int(prompt.length), "max_tokens": args.max_tokens, "effort": effort,
        "completion_tokens": len(sequence.tokens), "stop_reason": str(sequence.stop_reason),
        "parsed": bool(parsed), "thinking_chars": len(thinking or ""), "sha256": hashlib.sha256(prediction.encode()).hexdigest(),
        "elapsed_seconds": round(time.monotonic() - t0, 3),
    }
    (args.output / "sample.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
