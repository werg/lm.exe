#!/usr/bin/env python3
"""Keep whole rendered trajectories that fit the Inkling context budget."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from tinker_js.multimodal_stage17 import hydrate_multimodal_messages
from tinker_cookbook import model_info
from tinker_cookbook.renderers import TrainOnWhat, get_renderer
from tinker_cookbook.tokenizer_utils import get_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free"
    )
    parser.add_argument("--max-context", type=int, default=65536)
    parser.add_argument("--input", default="train.jsonl")
    parser.add_argument("--output", default="sft.jsonl")
    args = parser.parse_args()
    renderer = get_renderer(
        model_info.get_recommended_renderer_name(args.model), get_tokenizer(args.model)
    )
    lengths = args.directory / "rendered-lengths.jsonl"
    cached = (
        {
            (r["sha256"], r["model"]): r["tokens"]
            for r in map(json.loads, lengths.open())
        }
        if lengths.exists()
        else {}
    )
    with lengths.open("a") as log, tempfile.TemporaryDirectory(
        dir=args.directory
    ) as tmp:
        target = Path(tmp) / args.output
        with target.open("w") as out, (args.directory / args.input).open() as rows:
            for line in rows:
                row = json.loads(line)
                digest = hashlib.sha256(line.encode()).hexdigest()
                tokens = cached.get((digest, args.model))
                if tokens is None:
                    msgs = hydrate_multimodal_messages(row["messages"], training=True)
                    examples = renderer.build_supervised_examples(
                        msgs, train_on_what=TrainOnWhat.CUSTOMIZED, effort=0.5
                    )
                    tokens = max(int(mi.length) for mi, _ in examples)
                    print(
                        json.dumps(
                            {
                                "id": row["id"],
                                "sha256": digest,
                                "model": args.model,
                                "tokens": tokens,
                            }
                        ),
                        file=log,
                        flush=True,
                    )
                if tokens <= args.max_context:
                    out.write(line)
        target.replace(args.directory / target.name)


if __name__ == "__main__":
    main()
