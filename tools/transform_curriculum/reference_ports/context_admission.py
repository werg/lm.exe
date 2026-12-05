"""Keep reference replay exports within the Stage 5 supervised context limit."""
import argparse
import json
from pathlib import Path
import re

MAX_CONTEXT = 65536
LENGTH_ERROR = re.compile(r" length (\d+) exceeds max_ctx 65536$")


def qualify(root, rows):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    model = json.loads((root / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json").read_bytes())["model"]
    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)
    admitted, oversized, lengths, excluded = [], [], {}, []
    for row in rows:
        try:
            datums, count = build_multimodal_sft_datums(
                renderer, renderers.TrainOnWhat.CUSTOMIZED, row, max_ctx=MAX_CONTEXT, repo_root=root,
            )
        except ValueError as err:
            match = LENGTH_ERROR.search(str(err))
            if not match:
                raise
            excluded.append({"id": row["id"], "rendered_tokens": int(match[1])})
            oversized.append(row)
            continue
        if not datums or any(not any(w > 0 for w in datum.loss_fn_inputs["weights"].data) for datum in datums):
            raise ValueError(f"{row['id']}: missing supervised assistant target")
        lengths[row["id"]] = count
        admitted.append(row)
    report = {"model": model, "context_limit": MAX_CONTEXT, "maximum_rendered_tokens": max(lengths.values(), default=0),
              "rendered_tokens_by_row": lengths, "oversized": excluded}
    return admitted, oversized, report


def refreeze(root, output):
    import collect

    report = json.loads((output / "report.json").read_bytes())
    # Family-level evidence always retains the full verified native trajectory.
    rows = (json.loads(line) for route in report["routes"]
            for line in (output / route["families"] / "teacher.jsonl").read_bytes().splitlines())
    admitted, oversized, context = qualify(root, rows)
    if not admitted:
        raise ValueError(f"{output}: no replay fits the training context")
    raw = b"".join(collect.encode(row) + b"\n" for row in admitted)
    collect.save(output / "teacher.jsonl", raw)
    collect.save(output / "oversized-teacher.private.jsonl", b"".join(collect.encode(row) + b"\n" for row in oversized))
    report["exports"]["teacher"] = collect.sha(raw)
    report["training"]["teacher"] = len(admitted)
    report["teacher_context"] = context
    collect.save(output / "report.json", collect.encode(report) + b"\n")
    registry_path = output / "registry.json"
    registry = json.loads(registry_path.read_bytes())
    select = registry["inventory_entry"]["select"]
    if "teacher_context" not in select:
        select.append("teacher_context")
    collect.save(registry_path, collect.encode(registry) + b"\n")
    print(output.name, len(admitted), report["exports"]["teacher"], context["maximum_rendered_tokens"], context["oversized"], flush=True)


def main():
    import collect

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="+", type=Path)
    args = parser.parse_args()
    for output in args.output:
        refreeze(collect.ROOT, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
