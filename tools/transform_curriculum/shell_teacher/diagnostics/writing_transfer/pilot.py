"""Measure both held writing rungs at the same frozen prompt, seed and output budget."""
import argparse
import json
import os
from pathlib import Path

from panel import ROOT, dump, digest, import_grade, make_rows
from compare import attempt
from collect import write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True, help="gated or a specific sampler checkpoint")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    gate = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_bytes())
    checkpoint = gate["checkpoint"] if args.checkpoint == "gated" else args.checkpoint
    rows = make_rows()
    settings = dict(checkpoint=checkpoint, model=gate["model"], turns=6, tokens=2600,
                    step_tokens=1750, seed=19, effort=0, reserve_calls=True)
    protocol = {**settings, "rows": {r["id"]: digest(dump(r).encode()) for r in rows}}
    protocol_path = args.out / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_bytes()) != protocol:
        raise ValueError("Held panel or checkpoint differs from the original protocol")
    write(protocol_path, dump(protocol).encode())

    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.spec_to_exec import _read_tinker_api_key
    os.environ["TINKER_API_KEY"] = _read_tinker_api_key()
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(gate["model"]),
                                      tokenizer_utils.get_tokenizer(gate["model"]))
    results, errors = [], {}
    sampler = tinker.ServiceClient().create_sampling_client(model_path=checkpoint).result(timeout=90)
    for row in rows:
        try:
            result = attempt(row, "incremental", settings, sampler, renderer, args.out, consumer_check=import_grade)
            result["qualified"] = result["final_tree_passed"] and result["library_consumer"]["passed"]
            results.append(result)
        except Exception as exc:
            errors[row["id"]] = f"{type(exc).__name__}: {exc}"
        write(args.out / "observed.json", (json.dumps({"runs": results, "errors": errors}, indent=2) + "\n").encode())
    if errors:
        raise ValueError(errors)
    print([(r["task"], r["spent_tokens"], r["qualified"]) for r in results])


if __name__ == "__main__":
    main()
