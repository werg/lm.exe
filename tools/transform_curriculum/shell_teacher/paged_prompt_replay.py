"""Replay a qualified shell archive through the paid prompt path without a sampler."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import tempfile

import tinker
from tinker_cookbook import model_info, renderers, tokenizer_utils

from paged_prompt import RESPONSE_MARGIN, PagedPrompt
from record import ROOT, save
from sample_shell import PAGED_GUIDE, shell_feedback, visible_feedback


def exchange(session, event):
    if event["kind"] == "page":
        return "PAGE " + json.dumps(event["request"]), visible_feedback({"kind": "page", "feedback": event["page"]})
    if event["kind"] == "public":
        return "PUBLIC", visible_feedback({"kind": "public", "feedback": event["public"]})
    log = json.loads((session / "logs" / event["transcript"]).read_bytes())
    original = base64.b64decode(log["script"]).decode()
    return original, visible_feedback({"kind": "shell", "feedback": shell_feedback(log, event)})


def replay(archive, context, budget):
    from agent_teacher import visible_prefix

    state = json.loads((archive / "state.json").read_bytes())
    result = json.loads((archive / "result.json").read_bytes())
    if not result["passed"] or result.get("source_context") != "paged":
        raise ValueError("expected an independently verified paged replay directory")
    guide = PAGED_GUIDE
    supplement = archive / "teacher-guidance.txt"
    if supplement.is_file():
        guide += "\n" + supplement.read_text()
    if state.get("public_after_write"):
        from writing_guidance import writing_guidance
        guide += "\n" + writing_guidance(json.loads((archive / "row.private.json").read_bytes()))
    initial = {"role": "user", "content": guide + "\n" + (archive / "task.txt").read_text()}
    model = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_bytes())["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    prefix = visible_prefix(renderer, 0)

    def render(messages):
        prompt = renderer.build_generation_prompt(messages, effort=0)
        return tinker.ModelInput.from_ints(prompt.to_ints() + prefix) if prefix else prompt

    def drive(session, staged):
        meter = PagedPrompt(session, initial, {"context_tokens": context, "prompt_tokens": budget}, render)
        transcript = []
        checkpoint_changed = False
        for index, event in enumerate(state["events"]):
            if staged:
                save(session / "state.json", {**state, "events": state["events"][:index]})
            previous = meter.handoffs
            prompt, cap = meter.prepare(1024)
            if prompt is None:
                break
            if meter.handoffs > previous:
                checkpoint = meter.messages[1]["content"]
                expected_tree = state["events"][index - 1]["after"]
                if expected_tree not in checkpoint or "Reopen source and fixtures with PAGE" not in checkpoint:
                    raise ValueError("handoff lost public workspace state")
                checkpoint_changed |= expected_tree != state["initial"]
            if prompt.length + cap + RESPONSE_MARGIN > context:
                raise ValueError("the per-window context budget was exceeded")
            transcript.append((hashlib.sha256(json.dumps(prompt.to_ints()).encode()).hexdigest(), cap, meter.handoffs))
            meter.charge(prompt)
            meter.exchange(*exchange(archive, event), index + 1)
        return transcript, meter.prompt_tokens, meter.handoffs, meter.stop, checkpoint_changed

    with tempfile.TemporaryDirectory() as work:
        session = Path(work)
        (session / "trees").symlink_to((archive / "trees").resolve(), target_is_directory=True)
        (session / "logs").symlink_to((archive / "logs").resolve(), target_is_directory=True)
        uninterrupted = drive(session, True)
        resumed = drive(archive, False)
    if uninterrupted != resumed or not uninterrupted[2] or uninterrupted[1] > budget:
        raise ValueError("replaying from a later recorder state changed the frozen prompt history")
    return {"rendered_calls": len(uninterrupted[0]), "prompt_tokens": uninterrupted[1],
            "handoffs": uninterrupted[2], "stop": uninterrupted[3], "changed_workspace_handoff": uninterrupted[4],
            "prompt_history_sha256": hashlib.sha256(json.dumps(uninterrupted[0]).encode()).hexdigest()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--session", required=True, type=Path)
    args = cli.parse_args()
    normal = replay(args.session, 9000, 131072)
    limited = replay(args.session, 9000, 24000)
    if not normal["changed_workspace_handoff"] or limited["stop"] != "prompt_budget":
        raise ValueError("expected a changed-workspace handoff and independent prompt-budget stop")
    print(json.dumps({"normal": normal, "prompt_limited": limited, "remote_samples": 0}, indent=2, sort_keys=True))
