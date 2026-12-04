"""Sample a public-feedback shell teacher and export only independently verified student writes."""
import argparse
import base64
import fcntl
import json
import os
import re
from pathlib import Path
import subprocess
import sys

from record import INLINE_SOURCE_HEADER, ROOT, save
from paged_prompt import DEFAULT_CONTEXT, DEFAULT_PROMPT_BUDGET, RESPONSE_MARGIN, PagedPrompt, limits
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RECORDER = Path(__file__).with_name("record.py")
SHELL_CONTEXT = 65536
GUIDE = """You are an engineer working in an ordinary Bash shell. /src is the original source and /work is the persistent target (current directory). Inspect and modify real files with normal commands. You can use Python, sed, cat, cp and other shell tools. Your target ships alone and must use its target runtime. Use build or public feedback to diagnose and repair your implementation. Finish by submitting the workspace. Respond with a Bash script (a fenced bash block is accepted), or the single word PUBLIC to run the public tests, or SUBMIT to seal the target. A JSON bash tool call with arguments.raw containing a script is also accepted. A successful public verification on the current bytes is required before submission."""
PAGED_GUIDE = GUIDE + """
Navigate the public source and fixtures with PAGE followed by one JSON object. Use
PAGE {"tool":"list","glob":"src://**/*"} and repeat with offset set to the returned next_offset.
Use PAGE {"tool":"search","glob":"src://**/*","pattern":"expression"} for bounded search.
Use PAGE {"tool":"read","path":"src://file","start_line":1,"end_line":60} for bounded reads.
Repeat the same read with cursor set to nextCursor to continue a truncated page.
Use public:// instead of src:// for exposed fixtures. Record a successful source read
before modifying /work. Use PAGE for the source excerpts that inform your changes.
Keep shell output short so the public conversation has room for further actions."""
NEXT_GUIDANCE = ("\nUse NEXT by itself to read the next source range, starting with the entry file "
                 "and continuing in path order. Manual PAGE requests leave the NEXT position unchanged. "
                 "Use the Bash byte-range commands for files NEXT cannot display.")


def shell_action(content, *, paged=False, next_source=False):
    content = content.strip()
    if next_source and content.upper() == "NEXT":
        return {"page": {"tool": "next"}}
    if paged and content.startswith("PAGE "):
        try:
            page = json.loads(content.removeprefix("PAGE "))
        except ValueError:
            return None
        if not isinstance(page, dict) or (next_source and page.get("tool") == "next"):
            return None
        return {"page": page}
    fenced = re.fullmatch(r"```(?:bash|sh)?\s*\n(.*?)\n```", content, re.S)
    if fenced:
        content = fenced.group(1)
    else:
        # Some base renderers emit an ordinary bash call along with a prose preamble.
        if "<tool_call>" in content and content.endswith("</tool_call>"):
            if content.count("<tool_call>") != 1:
                return None
            content = content.split("<tool_call>", 1)[1].removesuffix("</tool_call>").strip()
        if content.startswith("{"):
            try:
                call, end = json.JSONDecoder().raw_decode(content)
                suffix = content[end:].strip()
                # Some TML renderings expose the arguments followed by the outer
                # tool envelope's closing brace. Only accept that exact suffix.
                if suffix and not (suffix == "}" and isinstance(call, dict) and set(call) == {"raw"}):
                    return None
            except ValueError:
                if content.lstrip("{").lstrip().startswith('"'):
                    return None
                call = None
            if isinstance(call, dict):
                # Tool-native renderers can emit just the arguments of the sole Bash tool.
                if set(call) == {"raw"}:
                    args = call
                elif call.get("name") == "bash":
                    args = call.get("arguments")
                else:
                    return None
                if not isinstance(args, dict) or set(args) != {"raw"}:
                    return None
                content = args["raw"]
                if not isinstance(content, str):
                    return None
    if content.strip().upper() in {"PUBLIC", "SUBMIT"}:
        return {content.strip().lower(): True}
    return {"shell": content}


def chunk_feedback(step_tokens, cap, remaining):
    if not step_tokens or cap != step_tokens or remaining <= 0:
        return None
    return {"remaining_generated_tokens": remaining,
            "error": "The last reply reached the per-turn output cap before a complete command was received. "
                     "The workspace is unchanged. Write a smaller file or append one complete section, then check it."}


def visible_feedback(reply):
    if "visible_feedback" in reply:
        return reply["visible_feedback"]
    feedback = reply["feedback"]
    # Original shell calls rendered streams in this order before save() sorted
    # their keys on disk. Recreate those bytes for previously sampled turns.
    if reply["kind"] == "shell" and set(feedback) == {"exit", "stdout", "stderr"}:
        feedback = {key: feedback[key] for key in ("exit", "stdout", "stderr")}
    return json.dumps(feedback, ensure_ascii=False)


def shell_feedback(log, event):
    def view(key):
        data = base64.b64decode(log[key])
        return data[:12000].decode(errors="replace") + ("\n[output truncated]" if len(data) > 12000 else "")

    feedback = {"exit": event["exit"], "stdout": view("stdout"), "stderr": view("stderr")}
    if event.get("public_trigger") == "after_write":
        feedback.update(public_trigger=event["public_trigger"], public=event["public"])
    return feedback


def public_after_write_mode(session, requested):
    path = session / "teacher-protocol.json"
    if not path.exists():
        return True if requested is None else requested, True
    bound = json.loads(path.read_bytes())
    enabled = bound.get("public_after_write", False)
    if requested is not None and requested != enabled:
        raise ValueError("the bound sampler uses a different automatic public check mode")
    return enabled, "public_after_write" in bound


def record(session, action, *args, script=""):
    return subprocess.run([sys.executable, str(RECORDER), action, "--session", str(session), *args],
                          input=script.encode(), capture_output=True, timeout=360 if action == "exec" else 300)


def initial_prompt(guide, text, source_context, count_tokens, *, context, response_tokens):
    message = {"role": "user", "content": guide + "\n" + text}
    length = count_tokens([message])
    if source_context == "inline" and length + response_tokens + RESPONSE_MARGIN > context:
        text, marker, _ = text.rpartition(INLINE_SOURCE_HEADER)
        if not marker:
            raise ValueError("the complete teacher source section is missing")
        message["content"] = guide + "\n" + text
        length = count_tokens([message])
        source_context = "navigation"
    return message, length, source_context


def learn(args, session, *, replay_only=False):
    from agent_teacher import recorded_sample, sha, visible_prefix
    from tinker_js.spec_to_exec import _read_tinker_api_key
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from project import has_current_public_pass, validate_public_history
    gate = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_bytes())
    model = gate["model"]
    guide = PAGED_GUIDE if args.paged_writing_context else GUIDE
    supplement = session / "teacher-guidance.txt"
    if supplement.is_file():
        guide += "\n" + supplement.read_text()
    with args.rows.open() as fp:
        task, = [r for r in map(json.loads, fp) if r["id"] == args.task and r["split"] == "train"]
    automatic, bind_automatic = public_after_write_mode(session, getattr(args, "public_after_write", None))
    if automatic:
        from writing_guidance import writing_guidance
        guide += "\n" + writing_guidance(task)
    protocol = dict(task=task["id"], row_sha256=sha(task), checkpoint=args.checkpoint if args.checkpoint != "base" else "base:" + model,
                    model=model, turns=args.turns, tokens=args.tokens, seed=31,
                    instruction=args.instruction, expose_public_worlds=args.expose_public_worlds)
    if bind_automatic:
        protocol["public_after_write"] = automatic
    step_tokens = getattr(args, "step_tokens", None)
    if step_tokens is not None:
        if not 0 < step_tokens <= args.tokens:
            raise ValueError("per-turn cap must be positive and within the task's total budget")
        protocol["step_tokens"] = step_tokens
    if args.paged_writing_context:
        protocol["source_context"] = "paged"
        protocol["paged_prompt"] = limits(args)
    if not (session / "state.json").exists():
        if replay_only or (session / "teacher-protocol.json").exists():
            raise ValueError("missing recorder workspace for the bound sampling protocol")
        context_flag = "--paged-writing-context" if args.paged_writing_context else "--complete-writing-context"
        init = record(session, "init", "--rows", str(args.rows), "--task", args.task, context_flag,
                      "--public-after-write" if automatic else "--no-public-after-write",
                      "--instruction", args.instruction, *(["--expose-public-worlds"] if args.expose_public_worlds else []))
        if init.returncode:
            raise ValueError(init.stderr.decode()[-1500:])
    initial_state = json.loads((session / "state.json").read_bytes())
    if bool(initial_state.get("paged_writing_context")) != args.paged_writing_context:
        raise ValueError("the recorder was initialized with a different context mode")
    if bool(initial_state.get("public_after_write")) != automatic:
        raise ValueError("the recorder was initialized with a different automatic public check mode")
    validate_public_history(initial_state)
    if args.paged_writing_context and initial_state["events"] and not (session / "model-00.private.json").exists():
        raise ValueError("paged sampling requires a fresh recorder or its own saved conversation")
    source_context = initial_state.get("teacher_source_context")
    next_source = bool(source_context and args.paged_writing_context)
    if next_source:
        guide += NEXT_GUIDANCE
    protocol["guide_sha256"] = sha(guide)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    prefix = visible_prefix(renderer, 0)

    def render(history):
        prompt = renderer.build_generation_prompt(history, effort=0)
        return tinker.ModelInput.from_ints(prompt.to_ints() + prefix) if prefix else prompt

    task_text = (session / "task.txt").read_text()
    if source_context:
        initial, _, mode = initial_prompt(guide, task_text, source_context, lambda messages: int(render(messages).length),
                                         context=protocol.get("paged_prompt", {}).get("context_tokens", SHELL_CONTEXT),
                                         response_tokens=step_tokens or args.tokens)
        protocol["teacher_prompt"] = {"source_context": mode, "sha256": sha(initial["content"])}
    else:
        initial = {"role": "user", "content": guide + "\n" + task_text}
    from turn_extension import bind_protocol, continuation_caps
    if replay_only:
        if json.loads((session / "teacher-protocol.json").read_bytes()) != protocol:
            raise ValueError("the archived sampling protocol changed")
        history = session / "extensions.json"
        boundary = {int(i): v for i, v in json.loads(history.read_bytes()).items()} if history.exists() else {}
    else:
        boundary = bind_protocol(session, protocol, allow=getattr(args, "extend_turns", False))
    caps = continuation_caps(session, boundary, protocol["tokens"])
    summary = session / "teacher-result.json"
    if not replay_only and summary.exists() and json.loads(summary.read_bytes()).get("turns") == protocol["turns"]:
        return json.loads(summary.read_bytes())
    sampler = None
    if not replay_only:
        os.environ["TINKER_API_KEY"] = _read_tinker_api_key()
        sc = tinker.ServiceClient()
        sampler = (sc.create_sampling_client(base_model=model) if args.checkpoint == "base"
                   else sc.create_sampling_client(model_path=args.checkpoint)).result(timeout=90)
    messages = [initial]
    paged = PagedPrompt(session, messages[0], protocol["paged_prompt"], render) if args.paged_writing_context else None
    actions = []
    tokens = 0
    for i in range(args.turns):
        continuation = None
        if i in boundary:
            continuation = boundary[i]
            if i in caps:
                step_tokens = caps[i]
                continuation += f" Each response has a {step_tokens}-token cap. Use small complete writes."
        if paged:
            remaining = args.tokens - tokens
            if remaining <= 0:
                paged.stop = "generated_budget"
                break
            prompt, budget = paged.prepare(min(remaining, step_tokens or remaining), continuation)
        else:
            if continuation:
                messages.append({"role": "user", "content": continuation})
            prompt = render(messages)
            budget = min(SHELL_CONTEXT - int(prompt.length) - RESPONSE_MARGIN, args.tokens - tokens)
            if step_tokens is not None:
                budget = min(budget, step_tokens)
        if budget <= 0:
            break
        saved = session / f"model-{i:02d}.private.json"
        if replay_only and not saved.is_file():
            raise ValueError(f"missing sampled response for turn {i}")
        sample = recorded_sample(saved, sampler, renderer, prompt, budget, prefix, 31 + i)
        tokens += sample["tokens"]
        turn = {"tokens": sample["tokens"], "stop": sample["stop_reason"], "prompt_sha256": sample["prompt_sha256"]}
        if paged:
            paged.charge(prompt)
            turn.update(prompt_tokens=int(prompt.length), window=paged.handoffs)
        actions.append(turn)
        if sample["stop_reason"] in {"length", "max_tokens", "max_length"}:
            warning = chunk_feedback(step_tokens, budget, args.tokens - tokens)
            if warning is None:
                break
            reply = {"kind": "truncated", "feedback": warning,
                     "visible_feedback": json.dumps(warning, ensure_ascii=False)}
            path = session / f"action-{i:02d}.json"
            if replay_only:
                if json.loads(path.read_bytes()) != reply:
                    raise ValueError(f"truncation feedback changed on turn {i}")
            else:
                save(path, reply)
            turn["action"] = reply["kind"]
            if paged:
                paged.exchange(sample["visible"], visible_feedback(reply), paged.events)
            else:
                messages.extend([{"role": "assistant", "content": sample["visible"]},
                                 {"role": "user", "content": visible_feedback(reply)}])
            continue
        request = shell_action(sample["visible"], paged=args.paged_writing_context, next_source=next_source)
        receipt = session / f"action-{i:02d}.json"
        before_path = session / f"before-{i:02d}.json"
        state = json.loads((session / "state.json").read_bytes())
        if receipt.is_file():
            reply = json.loads(receipt.read_bytes())
        else:
            if replay_only:
                raise ValueError(f"missing action receipt for turn {i}")
            before = len(state["events"])
            if before_path.is_file():
                before = json.loads(before_path.read_bytes())["events"]
            else:
                save(before_path, {"events": before})
            if paged and before != paged.events:
                raise ValueError("paged recorder advanced outside the sampled conversation")
            if len(state["events"]) not in {before, before + 1}:
                raise ValueError("concurrent changes to sampled shell session")
            if isinstance(request, dict) and set(request) == {"shell"} and isinstance(request["shell"], str):
                kind = "shell"
                if len(state["events"]) == before:
                    invocation = record(session, "exec", script=request["shell"])
                    state = json.loads((session / "state.json").read_bytes())
                    if len(state["events"]) == before:
                        raise ValueError(f"Shell recorder failed: {invocation.stderr.decode()[-1500:]}")
                event = state["events"][before]
                log = json.loads((session / "logs" / event["transcript"]).read_bytes())
                if event["kind"] != "shell" or base64.b64decode(log["script"]).decode() != request["shell"]:
                    raise ValueError("recorded command differs from sample")
                feedback = shell_feedback(log, event)
            elif args.paged_writing_context and isinstance(request, dict) and "page" in request:
                kind = "page"
                advance = next_source and request["page"] == {"tool": "next"}
                if len(state["events"]) == before:
                    invocation = record(session, "page", script=json.dumps(request["page"]))
                    state = json.loads((session / "state.json").read_bytes())
                    if invocation.returncode:
                        feedback = {"error": invocation.stderr.decode(errors="replace").splitlines()[-1]}
                    elif advance:
                        feedback = json.loads(invocation.stdout)
                if len(state["events"]) > before:
                    event = state["events"][before]
                    if advance:
                        from project import next_page_feedback
                        feedback = next_page_feedback(event)
                    elif event["kind"] != kind or event["request"] != request["page"]:
                        raise ValueError("recorded navigation differs from the sample")
                    else:
                        feedback = event["page"]
            elif request == {"public": True}:
                kind = "public"
                if len(state["events"]) == before:
                    invocation = record(session, "public")
                    if invocation.returncode:
                        raise ValueError(invocation.stderr.decode()[-1500:])
                    state = json.loads((session / "state.json").read_bytes())
                event = state["events"][before]
                if event["kind"] != kind:
                    raise ValueError("prior event differs from the verification request")
                feedback = event["public"]
            elif request == {"submit": True}:
                kind = "submit"
                current = state["events"][-1]["after"] if state["events"] else state["initial"]
                verified = has_current_public_pass(state, current)
                if verified:
                    invocation = record(session, "finish")
                    if invocation.returncode:
                        raise ValueError(invocation.stderr.decode()[-1500:])
                    feedback = {"sealed": True}
                else:
                    feedback = {"error": "Run a successful public check on these bytes before submitting."}
            else:
                kind = "invalid"
                choices = "a Bash script, PUBLIC, or SUBMIT"
                if args.paged_writing_context:
                    choices = "a Bash script, PAGE, NEXT, PUBLIC, or SUBMIT" if next_source else "a Bash script, PAGE, PUBLIC, or SUBMIT"
                feedback = {"error": f"Expected {choices}."}
            reply = {"kind": kind, "feedback": feedback}
            reply["visible_feedback"] = json.dumps(feedback, ensure_ascii=False)
            if paged:
                reply["event_count"] = len(state["events"])
            save(receipt, reply)
        turn["action"] = reply["kind"]
        if paged:
            paged.exchange(sample["visible"], visible_feedback(reply), reply["event_count"])
        else:
            messages.extend([{"role": "assistant", "content": sample["visible"]},
                             {"role": "user", "content": visible_feedback(reply)}])
        if reply["feedback"].get("sealed"):
            break
    result = json.loads((session / "result.json").read_bytes()) if (session / "result.json").exists() else {}
    output = {**protocol, "tokens_used": tokens, "actions": actions, "submitted": bool(result),
              "passed": bool(result.get("passed")), "native": result}
    if caps:
        output["continuation_response_caps"] = caps
    if paged:
        output.update(prompt_tokens_used=paged.prompt_tokens, handoffs=paged.handoffs, budget_stop=paged.stop)
    if replay_only:
        if json.loads(json.dumps(output)) != json.loads(summary.read_bytes()):
            raise ValueError("replayed turns differ from the frozen result")
    else:
        save(summary, output)
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rows", type=Path, required=True)
    cli.add_argument("--task", required=True)
    cli.add_argument("--session", required=True, type=Path)
    cli.add_argument("--checkpoint", default="base")
    cli.add_argument("--turns", type=int, default=10)
    cli.add_argument("--extend-turns", action="store_true", help="Continue a turn-limited session inside its original generated-token cap.")
    cli.add_argument("--step-tokens", type=int, help="Limit each response and preserve space to retry a truncated write.")
    cli.add_argument("--tokens", type=int, default=4096)
    cli.add_argument("--instruction", default="")
    cli.add_argument("--expose-public-worlds", action="store_true",
                     help="Share the teacher's public native CLI fixtures with the projected student.")
    cli.add_argument("--paged-writing-context", action="store_true")
    cli.add_argument("--public-after-write", action=argparse.BooleanOptionalAction, default=None,
                     help="Run native public checks after each changed shell tree (default for new sessions).")
    cli.add_argument("--paged-context-tokens", type=int, default=DEFAULT_CONTEXT)
    cli.add_argument("--paged-prompt-tokens", type=int, default=DEFAULT_PROMPT_BUDGET)
    args = cli.parse_args()
    args.session.mkdir(exist_ok=True, parents=True)
    with (args.session / "sampler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(learn(args, args.session.resolve()), indent=2))
