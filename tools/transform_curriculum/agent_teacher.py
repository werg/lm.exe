"""Run a bounded and resumable model-driven teacher on an oversized OSS checkout."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
from pathlib import Path
import time

from build import ROOT, atomic
from teacher import visible_prefix
from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text, hydrate_multimodal_messages
from tinker_js.spec_to_exec import _read_tinker_api_key
from tinker_multimodal import repo_snapshot
from tinker_multimodal.large_repo_env import _extract_final_edits_patch, parse_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.transform_env import missing_source_copy


@dataclass(frozen=True)
class Budget:
    turns: int
    context: int
    step: int
    generated: int
    prompt: int

    def cap(self, prompt_size, spent):
        if prompt_size + spent["prompt"] > self.prompt:
            return 0
        return max(0, min(self.step, self.context - prompt_size - 16, self.generated - spent["generated"]))


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def save(path, value):
    atomic(path, json_text(value) + "\n")


def sha(value):
    return hashlib.sha256(json_text(value).encode()).hexdigest()


def source_notices(row):
    paths = row["verifier"].get("workspace_files", {}) or row.get("source_files", ())
    return sorted(path for path in paths if Path(path).name.casefold() in {"license", "copying", "copyright", "notice", "license.txt"})


def create_episode(row, output, budget):
    return create_interactive_env(
        row, artifact_dir=output / "session", repo_store=output / "target-artifacts",
        max_turns=budget.turns + 1, repo_context="stored", obs_role="tool",
    )


def add_navigation_contract(env, row):
    files = row.get("source_files", ())
    contract = row["verifier"]["target_contract"]
    copies = row["verifier"].get("required_source_copies")
    if copies is None:
        copies = {path: path for path in source_notices(row)}
    notice_steps = " ".join(f"Copy src://{src} to dst://{dst}." for dst, src in sorted(copies.items()))
    build = ("The offline Go builder has GO111MODULE=off and cannot fetch dependencies. "
             if contract["language"] == "go" else "")
    addition = (
        "\n\nWork in stages. The complete source closure is too large to include in a single model prompt. "
        f"In a fresh window without saved progress, begin with repo.read.requests for the entry src://{row['source_entry']} and one related interface. "
        "After handover, use the saved work and continue at its next action. Prioritize a compilable target and public feedback over exhaustive reading. "
        "Use mode 'file', maxBytes between 1200 and 3200, and reopen truncated pages with their nextCursor. "
        "Use repo.atlas for dependency components, repo.search to locate routines and repo.read.requests to batch small related views. "
        "Write the target incrementally in dst:// using repo.edit. "
        f"The verified target entry is dst://{contract['entry']}. {build}{notice_steps} "
        "Use repo.run_test to observe public build and behavior feedback. Repair in place and rerun. "
        "Use context.handover with a work note before leaving a nearly full window. The filesystem persists. "
        "Return a single tool call each turn. Submit final text only after the current target has passed public tests. "
        + (f"Declared source closure contains {len(files)} files." if files else "Use repo.atlas to inspect the archived source closure.")
    )
    env.messages[0]["content"] += addition
    env._initial_messages[0]["content"] += addition


def prompt_for(renderer, env, effort, prefix):
    import tinker

    hydrated = hydrate_multimodal_messages(env.messages, repo_root=ROOT, training=False)
    prompt = renderer.build_generation_prompt(hydrated, effort=effort)
    if prefix:
        prompt = tinker.ModelInput.from_ints(prompt.to_ints() + prefix)
    return prompt


def sample_turn(sampler, renderer, prompt, cap, prefix, seed):
    import tinker

    before = time.monotonic()
    future = sampler.sample(
        prompt=prompt, num_samples=1, sampling_params=tinker.SamplingParams(
            max_tokens=cap, temperature=0.0, seed=seed, stop=renderer.get_stop_sequences(),
        ),
    )
    seq = future.result(timeout=240).sequences[0]
    tokens = list(seq.tokens)
    parsed, visible_ok = renderer.parse_response(prefix + tokens)
    thinking, text = extract_tml_thinking_and_text(parsed)
    return {
        "prompt_tokens": int(prompt.length), "prompt_sha256": sha(prompt.to_ints()),
        "cap": cap, "tokens": len(tokens), "stop_reason": str(seq.stop_reason),
        "parsed": bool(visible_ok), "visible": text.strip(), "thinking": thinking,
        "elapsed_seconds": round(time.monotonic() - before, 3),
    }


def recorded_sample(path, sampler, renderer, prompt, cap, prefix, seed):
    """Reserve each call under the session lock, then reuse its exact response on restart."""
    digest = sha(prompt.to_ints())
    issued = path.with_name(path.name.removesuffix(".private.json") + ".issued.json")
    reservation = {"prompt_sha256": digest, "reserved_tokens": cap, "prompt_tokens": int(prompt.length)}
    if path.exists():
        sample = json.loads(path.read_bytes())
        if issued.exists():
            saved = json.loads(issued.read_bytes())
            if any(reservation.get(key) != value for key, value in saved.items()):
                raise ValueError(f"{path.name}: recovered call differs from its reservation")
    else:
        if issued.exists():
            raise ValueError(f"{issued.name}: unreconciled remote call; recover its response before reissuing")
        save(issued, reservation)
        sample = sample_turn(sampler, renderer, prompt, cap, prefix, seed)
        save(path, sample)
    if ((sample["prompt_sha256"], sample["prompt_tokens"], sample["cap"]) != (digest, int(prompt.length), cap)
            or not 0 <= sample["tokens"] <= cap):
        raise ValueError(f"{path.name}: response differs from its public prompt or token budget")
    return sample


def final_ready(env, row):
    root = env._require_ws()
    last = env._last_test or {}
    if last.get("passed") is not True or last.get("target_revision") != repo_snapshot.snapshot(root / "dst"):
        return False
    if (copies := row["verifier"].get("required_source_copies")) is not None:
        return missing_source_copy(root / "src", root / "dst", copies) is None
    source_files = [root / "src" / path for path in source_notices(row)]
    names = {path.name.casefold() for path in source_files}
    notices = {(path.name.casefold(), path.read_bytes()) for path in (root / "dst").rglob("*")
               if path.name.casefold() in names and path.is_file()}
    return all((path.name.casefold(), path.read_bytes()) in notices for path in source_files)


def execute_turn(env, row, sample):
    text = sample["visible"]
    if sample["stop_reason"] in {"length", "max_tokens", "max_length"} or not text:
        env.messages.append({"role": "user", "content": "The last response did not contain a complete action. Use one smaller tool call."})
        return None, {"action": "incomplete_completion"}
    try:
        tool = parse_tool_call(text)
    except ValueError:
        # The environment turns malformed tool syntax into public feedback.
        tool = ("malformed", {})
    if not tool and (not final_ready(env, row) or _extract_final_edits_patch(text) is not None):
        env.messages.append({"role": "user", "content": "Publish only after this target passes repo.run_test and includes the notice. Continue with a tool call."})
        return None, {"action": "premature_final"}
    result = env.step(text, thinking=sample.get("thinking"))
    observation = result.tool_result or {}
    trace = {
        "action": result.tool_name or "submit", "tool_ok": observation.get("ok"),
        "page_count": len(observation.get("results", [])) if result.tool_name == "repo.read" else None,
        "more_pages": observation.get("truncated", any(page.get("truncated") for page in observation.get("results", []))),
        "reason": observation.get("reason", observation.get("error")),
        "public_passed": observation.get("passed") if result.tool_name == "repo.run_test" else None,
    }
    return result, trace


def verified_distillation(env, row, result):
    if row["split"] != "train" or not result.passed or result.is_tool_call or not result.metrics.get("submitted_final"):
        return []
    windows = [window["pre_handover_messages"] for window in env.handover_events] + [env.messages]
    return [
        {"id": f'{row["id"]}-agent-teacher-{index}', "split": "train", "task_id": row["id"], "passed": True,
         "source": "native_verified_agent_teacher", "language": row["language"],
         "oss_repo": row["oss_repo"], "oss_commit": row["oss_commit"], "oss_license": row["oss_license"],
         "artifact": result.metrics["artifact"], "messages": messages}
        for index, messages in enumerate(windows)
        if any(message["role"] == "assistant" for message in messages)
    ]


def run(row, output, protocol, budget, renderer, sampler):
    finished = output / "result.json"
    if finished.is_file():
        return json.loads(finished.read_text())
    state_path = output / "state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {
        "trail": [], "spent": {"generated": 0, "prompt": 0}, "checkpoint": None, "handover_count": 0,
    }
    prefix = protocol["visible_prefix"]
    final = None
    stop = "turn_budget"
    with create_episode(row, output, budget) as env:
        add_navigation_contract(env, row)
        if state["checkpoint"]:
            env.restore_checkpoint(state["checkpoint"])
        if env.done:
            raise RuntimeError("Resume requires an unfinished environment checkpoint")
        while len(state["trail"]) < budget.turns:
            index = len(state["trail"])
            if index >= 4 and not state.get("build_prompted") and not env.navigation_metrics()["edited_files"]:
                env.messages.append({
                    "role": "user",
                    "content": "The initial reading phase is complete. Your next action should write the first compilable target and copy the upstream notice. Then call repo.run_test and iterate using its actual diagnostics. Read another source page only when a specific implementation question blocks the edit.",
                })
                state.update(checkpoint=env.save_checkpoint(), build_prompted=True)
                save(state_path, state)
            prompt = prompt_for(renderer, env, protocol["effort"], prefix)
            cap = budget.cap(int(prompt.length), state["spent"])
            if int(prompt.length) + budget.step + 16 > budget.context and env.compact_for_budget():
                # Commit the window transition before sampling so resume opens the same prompt.
                state.update(checkpoint=env.save_checkpoint(), handover_count=len(env.handover_events))
                save(state_path, state)
                prompt = prompt_for(renderer, env, protocol["effort"], prefix)
                cap = budget.cap(int(prompt.length), state["spent"])
            if cap < 256:
                stop = "token_budget"
                break
            pending = output / "samples" / f"{index:03d}.private.json"
            sample = recorded_sample(pending, sampler, renderer, prompt, cap, prefix, 17 + index)
            state["spent"]["prompt"] += sample["prompt_tokens"]
            state["spent"]["generated"] += sample["tokens"]
            final, trace = execute_turn(env, row, sample)
            trace.update(turn=index + 1, **{key: sample[key] for key in ("prompt_tokens", "tokens", "stop_reason", "cap")})
            state["trail"].append(trace)
            state["handover_count"] = len(env.handover_events)
            print(json_text(trace), flush=True)
            if final and final.done:
                stop = final.metrics.get("reason", "submitted")
                break
            state["checkpoint"] = env.save_checkpoint()
            save(state_path, state)

        # Only the final authoritative verifier can authorize export.
        passed = bool(final and final.done and final.passed)
        distillation = verified_distillation(env, row, final) if passed else []
        atomic(output / "train.jsonl", "".join(json_text(record) + "\n" for record in distillation))
        report = {
            "id": row["id"], "split": row["split"], "passed": passed, "reason": stop,
            "submitted_final": bool(final and final.metrics.get("submitted_final")),
            "budget": asdict(budget), "usage": state["spent"], "trail": state["trail"],
            "navigation": env.navigation_metrics(), "handover_count": state["handover_count"],
            "verified_distillation_rows": len(distillation),
            "candidate_artifact": final.metrics.get("artifact") if passed else None,
        }
        save(finished, report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=ROOT / "runs/wave53-native-closures/train.jsonl")
    parser.add_argument("--id", default="w53-libyaml-0")
    parser.add_argument("--output", type=Path, required=True)
    sampler_source = parser.add_mutually_exclusive_group()
    sampler_source.add_argument("--base", action="store_true")
    sampler_source.add_argument("--checkpoint", help="Immutable sampler checkpoint to use instead of the recorded gate checkpoint")
    parser.add_argument("--effort", type=float, default=0.0)
    parser.add_argument("--visible-channel", action="store_true")
    parser.add_argument("--turns", type=int, default=14)
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--step-tokens", type=int, default=4096)
    parser.add_argument("--generated-tokens", type=int, default=24576)
    parser.add_argument("--prompt-tokens", type=int, default=131072)
    args = parser.parse_args()
    budget = Budget(args.turns, args.context, args.step_tokens, args.generated_tokens, args.prompt_tokens)
    if not 1024 <= budget.context <= 65536 or min(budget.turns, budget.step, budget.generated, budget.prompt) < 1:
        parser.error("Budget must be positive and context between 1024 and 65536")
    row, = [item for item in map(json.loads, args.rows.read_text().splitlines()) if item["id"] == args.id]
    if row["verifier"]["kind"] != "repo_transform_cli":
        parser.error("Expected an independently verified native repository task")
    args.output.mkdir(parents=True, exist_ok=True)

    import os
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    api_key = _read_tinker_api_key()
    if not api_key:
        raise RuntimeError("Missing Tinker authentication")
    os.environ["TINKER_API_KEY"] = api_key
    gate = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_text())
    if not gate["passed"]:
        raise ValueError("Missing passing Tier3C control")
    model = gate["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    checkpoint = args.checkpoint or gate["checkpoint"]
    protocol = {
        "model": model, "sampler": model if args.base else checkpoint,
        "id": row["id"], "row_sha256": sha(row), "source_files": len(row.get("source_files", ())),
        "source_bytes": (sum(len(body.encode()) for body in row["verifier"]["workspace_files"].values())
                         if "workspace_files" in row["verifier"] else None),
        "effort": args.effort, "budget": asdict(budget), "visible_prefix": visible_prefix(renderer, args.effort) if args.visible_channel else [],
        "teacher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with (args.output / "pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = args.output / "protocol.json"
        if marker.is_file() and json.loads(marker.read_text()) != protocol:
            raise ValueError("Existing teacher session has a different protocol")
        save(marker, protocol)
        if (args.output / "result.json").is_file():
            print((args.output / "result.json").read_text(), flush=True)
            return
        client = tinker.ServiceClient()
        sampler = (client.create_sampling_client(base_model=model) if args.base else
                   client.create_sampling_client(model_path=checkpoint)).result(timeout=90)
        report = run(row, args.output, protocol, budget, renderer, sampler)
        print(json_text(report), flush=True)


if __name__ == "__main__":
    main()
