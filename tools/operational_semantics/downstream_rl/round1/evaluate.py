"""Sample a frozen executor on deterministic IR or rescore recorded predictions offline."""
import argparse
import json
import os
from pathlib import Path
import sys

from tinker_multimodal.encoder_downstream import ExecutorReply
from tinker_multimodal.free_pseudo import PagedPackageExecutor, package_text
from tinker_multimodal.pseudo_runner import ROOT
from tinker_multimodal.pseudo_text import reference
from tinker_multimodal.round1_mastery import load_panel, score, size_band


def sampler(model, checkpoint, max_ctx, cap):
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.spec_to_exec import _read_tinker_api_key

    sys.path.insert(0, str(ROOT / "tools/transform_curriculum"))
    from agent_teacher import sample_turn
    from teacher import visible_prefix

    key = _read_tinker_api_key()
    if not key:
        raise ValueError("sampling credential required")
    os.environ["TINKER_API_KEY"] = key
    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)
    prefix = visible_prefix(renderer, 0)
    service = tinker.ServiceClient()
    options = {"base_model": model} if checkpoint == "base:" + model else {"model_path": checkpoint}
    client = service.create_sampling_client(**options).result(timeout=90)

    def call(text):
        prompt = renderer.build_generation_prompt([{"role": "user", "content": text}], effort=0)
        if prefix:
            prompt = tinker.ModelInput.from_ints(prompt.to_ints() + prefix)
        if prompt.length + cap > max_ctx:
            return ExecutorReply("", int(prompt.length), status="context_limit")
        try:
            ans = sample_turn(client, renderer, prompt, cap, prefix, 19)
        except Exception as exc:
            print("sampling failure:", type(exc).__name__, file=sys.stderr)
            return ExecutorReply("", int(prompt.length), status="unavailable")
        status = "ok"
        if ans["tokens"] >= cap or ans["stop_reason"] in {"length", "max_length", "max_tokens"}:
            status = "truncated"
        elif not ans["parsed"]:
            status = "invalid_response"
        return ExecutorReply(ans["visible"], ans["prompt_tokens"], ans["tokens"], status)
    return call


def rotation(cases):
    groups = {}
    for key, case in sorted(cases.items()):
        groups.setdefault(size_band(case["initialized"]), []).append(key)
    while groups:
        for band in sorted(groups):
            yield groups[band].pop()
            if not groups[band]:
                del groups[band]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True, help="frozen sampler path or base:<model>")
    parser.add_argument("--model")
    parser.add_argument("--sample", type=int, default=0, help="maximum additional cases, zero for offline scoring")
    parser.add_argument("--max-context", type=int, default=65536)
    parser.add_argument("--max-output", type=int, default=1500)
    parser.add_argument("--paged-turns", type=int, default=24)
    args = parser.parse_args()
    if args.sample < 0 or not 0 < args.max_output < args.max_context or not 1 <= args.paged_turns <= 24:
        parser.error("invalid sample or token budget")
    sha, panel = load_panel()
    path = args.predictions
    saved = json.loads(path.read_bytes()) if path.exists() else {
        "panel_sha256": sha, "checkpoint": args.checkpoint, "predictions": {}}
    score(panel, sha, saved, args.checkpoint)
    if args.sample:
        if not args.model or not (args.checkpoint == "base:" + args.model or
                                   args.checkpoint.startswith("tinker://") and "/sampler_weights/" in args.checkpoint):
            parser.error("sampling needs a model and a matching base or frozen sampler identifier")
        settings = {"model": args.model, "max_context": args.max_context, "max_output": args.max_output,
                    "reading_protocol": "paged-package-lm.pseudo/1", "seed": 19, "paged_turns": args.paged_turns}
        if saved.setdefault("sampling", settings) != settings:
            parser.error("prediction file has different sampling settings")
        executor = PagedPackageExecutor({"executor": (args.checkpoint, sampler(args.model, args.checkpoint,
                                                                              args.max_context, args.max_output))})
        done = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        for key in rotation(panel["cases"]):
            if saved["predictions"].get(key, {}).get("status") not in {None, "unavailable"}:
                continue
            case = panel["cases"][key]
            files = panel["packages"][case["package"]]["files"]
            package = package_text(files, case["entry"])
            reply, metrics = executor.apply("executor", package, case["fixture"], "lm.pseudo/1",
                                            guide=reference(compact_data=True), max_turns=args.paged_turns)
            saved["predictions"][key] = {**metrics, "case_id": key, "status": reply.status, "text": reply.text}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(saved, ensure_ascii=True) + "\n")
            tmp.replace(path)
            done += 1
            if done >= args.sample:
                break
    print(json.dumps(score(panel, sha, saved, args.checkpoint), indent=2))


if __name__ == "__main__":
    main()
