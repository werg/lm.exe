"""Measure one-shot and incremental writes against identical source, worlds and output budgets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile

from collect import ROOT, digest, dump, write
from tinker_multimodal.writing_packet import install_prompt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_teacher import prompt_for, sample_turn, visible_prefix, sha
from tinker_js.spec_to_exec import _read_tinker_api_key
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal import repo_snapshot
from tinker_multimodal.repo_artifact import publish
from tinker_multimodal.transform_cli import verify


def attempt(task, mode, settings, sampler, renderer, out, *, consumer_check=None, continuation_turn=False):
    directory = out / (task["id"].replace("/", "_") + "-" + mode)
    directory.mkdir(parents=True, exist_ok=True)
    spec = {**settings, "task": task["id"], "row_sha256": digest(dump(task).encode()), "mode": mode}
    protocol = directory / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_bytes()) != spec:
        raise ValueError(f"{directory} has a different protocol")
    write(protocol, dump(spec).encode())
    prefix = visible_prefix(renderer, 0)
    actions = []
    tokens = 0
    passed = False
    submitted = False
    with tempfile.TemporaryDirectory() as tmp, create_interactive_env(
        task, artifact_dir=Path(tmp), repo_store=out / "artifacts", max_turns=settings["turns"],
    ) as env:
        packet = install_prompt(env, task, mode)
        public_digest = digest(packet.encode())
        initial = repo_snapshot.snapshot(env._require_ws() / "dst")
        for idx in range(1 if mode == "one_shot" else settings["turns"] + int(continuation_turn)):
            if idx == settings["turns"]:
                # Preserve the original prompts and observations, including their remaining-turn count.
                env.max_turns += 1
                env.done = False
            prompt = prompt_for(renderer, env, 0, prefix)
            cap = min(settings["tokens"] - tokens, 65536 - int(prompt.length) - 16)
            if settings.get("step_tokens"):
                cap = min(cap, settings["step_tokens"])
            if cap <= 0:
                break
            cache = directory / f"{idx:02d}.private.json"
            if cache.is_file():
                sample = json.loads(cache.read_bytes())
                # In-process build timing in interactive feedback is not model input evidence.
                if sample["prompt_sha256"] != sha(prompt.to_ints()) or sample["cap"] != cap:
                    raise ValueError("cached prompt or budget differs")
            elif sampler is None:
                raise ValueError(f"{cache.name}: missing response for offline replay")
            elif settings.get("reserve_calls"):
                from agent_teacher import recorded_sample
                sample = recorded_sample(cache, sampler, renderer, prompt, cap, prefix, 19 + idx)
            else:
                sample = sample_turn(sampler, renderer, prompt, cap, prefix, 19 + idx)
                write(cache, dump(sample).encode())
            tokens += sample["tokens"]
            action = {"tokens": sample["tokens"], "prompt_tokens": int(prompt.length), "stop": sample["stop_reason"],
                      "prompt_sha256": sample["prompt_sha256"], "output_sha256": digest(sample["visible"].encode())}
            actions.append(action)
            if sample["stop_reason"] in {"length", "max_tokens", "max_length"}:
                action["failure"] = "output_budget"
                break
            if mode == "one_shot":
                try:
                    parsed = json.loads(sample["visible"])
                except ValueError:
                    parsed = None
                if not (isinstance(parsed, dict) and set(parsed) == {"edits"} and isinstance(parsed["edits"], list)):
                    action["failure"] = "expected_final_edits"
                    break
            result = env.step(sample["visible"])
            action["type"] = result.tool_name or "submit"
            if result.is_tool_call:
                obs = result.tool_result or {}
                action["ok"] = obs.get("ok")
                if result.tool_name == "repo.run_test":
                    action["public_pass"] = obs.get("passed")
                    canonical = json.loads(env.messages[-1]["content"])
                    canonical.pop("run_seconds", None)
                    env.messages[-1]["content"] = dump(canonical)
            else:
                submitted = True
                passed = result.passed
                action["reason"] = result.metrics.get("reason")
                break
        final = repo_snapshot.snapshot(env._require_ws() / "dst")
        # Score the checkpointed final tree even when the student expended all turns on reads.
        # This diagnostic is kept separate from whether it actually submitted that tree.
        grade = env._grade([*env.public_cases, *env.private_cases])
        semantic = {}
        try:
            handle = publish(env._require_ws() / "dst", env.store, **env.target_contract)
            for case in env.private_cases:
                report = verify(env.store, handle, [case])
                semantic[case["id"]] = {k: report[k] for k in ("passed", "reason", "mismatch") if k in report}
        except (OSError, ValueError, RuntimeError) as exc:
            semantic = {"unrunnable": str(exc)[:240]}
        consumer = consumer_check(env._require_ws() / "dst", [*env.public_cases, *env.private_cases]) if consumer_check else None
        return {**spec, **({"library_consumer": consumer} if consumer_check else {}),
                "source_packet_sha256": public_digest, "actions": actions, "spent_tokens": tokens,
                "changed_tree": initial != final, "submitted": submitted, "passed": passed,
                "final_tree_sha256": final, "final_tree_passed": grade["passed"], "final_reason": grade.get("reason"),
                "concealed_semantics_only": semantic}


def main():
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rows", type=Path, default=ROOT / "runs/editorconfig-ports/dev.jsonl")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--checkpoint", required=True)
    cli.add_argument("--direction", choices=["ruby-to-python", "python-to-ruby"], default="ruby-to-python")
    cli.add_argument("--rungs", nargs="+", choices=["entry", "resolution", "whole"], default=["entry", "whole"])
    cli.add_argument("--tokens", type=int, default=3072)
    cli.add_argument("--turns", type=int, default=6)
    args = cli.parse_args()
    gate = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_bytes())
    model = gate["model"]
    checkpoint = gate["checkpoint"] if args.checkpoint == "gated" else args.checkpoint
    os.environ["TINKER_API_KEY"] = _read_tinker_api_key()
    sampler = tinker.ServiceClient().create_sampling_client(model_path=checkpoint).result(timeout=90)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    settings = dict(checkpoint=checkpoint, model=model, turns=args.turns, tokens=args.tokens, seed=19, effort=0)
    tasks = {r["id"]: r for r in map(json.loads, args.rows.read_text().splitlines()) if r["split"] == "dev"}
    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        jobs = [pool.submit(attempt, tasks[f"editorconfig/{args.direction}/{rung}/dev"], mode,
                            settings, sampler, renderer, args.out) for rung in args.rungs for mode in ("one_shot", "incremental")]
        results = []
        errors = []
        for f in jobs:
            try:
                results.append(f.result())
            except Exception as exc:
                errors.append(str(exc))
    write(args.out / "observed.json", (json.dumps({"runs": results, "errors": errors}, indent=2) + "\n").encode())
    if errors:
        raise ValueError(errors)
    for rung in args.rungs:
        matched = [r for r in results if r["task"].endswith("/" + rung + "/dev")]
        if len({r["source_packet_sha256"] for r in matched}) != 1:
            raise ValueError("different source information in compared arms")
    print([(r["task"], r["mode"], r["passed"]) for r in results])


if __name__ == "__main__":
    main()
