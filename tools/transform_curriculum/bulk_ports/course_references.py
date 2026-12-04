"""Render context-bounded prefixes of native-verified upstream trajectories."""
from bisect import bisect_right
import json

from collect import DEFAULT, ROOT, save, sha, store_rows
from tinker_cookbook import model_info, renderers, tokenizer_utils
from tinker_cookbook.renderers import TrainOnWhat
from tinker_js.multimodal_stage17 import hydrate_multimodal_messages


def main():
    directory = DEFAULT / "curriculum"
    model = json.loads((ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json").read_text())["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    source = directory / "reference-train.jsonl"
    derived = []
    summary = {}
    for row in map(json.loads, source.read_text().splitlines()):
        messages = row["messages"]
        turns = [idx + 1 for idx, message in enumerate(messages) if message["role"] == "assistant"]

        def length(end):
            prefix = hydrate_multimodal_messages(messages[:end], training=True)
            return max(model_input.length for model_input, _ in renderer.build_supervised_examples(
                prefix, train_on_what=TrainOnWhat.CUSTOMIZED,
            ))

        limit = bisect_right(turns, 60000, key=length)
        if not limit:
            raise ValueError(f"{row['id']}: first reference action exceeds the course context")
        end = turns[limit - 1]
        complete = end == turns[-1]
        if complete:
            example = row
        else:
            example = {key: value for key, value in row.items() if key not in {
                "messages", "passed", "artifact", "total_invocations", "public_invocations",
            }}
            example.update(id=row["id"] + "/prefix", messages=messages[:end], reference_trajectory_verified=True)
        derived.append(example)
        summary[example["id"]] = {"complete": complete, "prefix_messages": len(example["messages"]),
                                  "original_messages": len(messages), "max_tokens": length(end)}
    output = directory / "bounded-reference-train.jsonl"
    store_rows(output, derived)
    save(directory / "course-references.json", {
        "train_rows": len(derived), "original_reference_sha256": sha(source.read_bytes()),
        "exports": {output.name: sha(output.read_bytes())}, "references": summary,
    })


if __name__ == "__main__":
    main()
