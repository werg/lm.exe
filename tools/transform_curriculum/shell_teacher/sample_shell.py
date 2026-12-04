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

from record import ROOT, save
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_teacher import sample_turn, sha, visible_prefix
from tinker_js.spec_to_exec import _read_tinker_api_key

RECORDER = Path(__file__).with_name("record.py")
GUIDE = """You are an engineer working in an ordinary Bash shell. /src is the original source and /work is the persistent target (current directory). Inspect and modify real files with normal commands. You can use Python, sed, cat, cp and other shell tools. Your target ships alone and must use its target runtime. Use build or public feedback to diagnose and repair your implementation. Finish by submitting the workspace. Respond with a Bash script (a fenced bash block is accepted), or the single word PUBLIC to run the public tests, or SUBMIT to seal the target. A JSON bash tool call with arguments.raw containing a script is also accepted. A successful public verification on the current bytes is required before submission."""


def shell_action(content):
    content = content.strip()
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
                call = json.loads(content)
            except ValueError:
                call = None
            if isinstance(call, dict):
                args = call.get("arguments")
                if call.get("name") != "bash" or not isinstance(args, dict) or set(args) != {"raw"}:
                    return None
                content = args["raw"]
                if not isinstance(content, str):
                    return None
    if content.strip().upper() in {"PUBLIC", "SUBMIT"}:
        return {content.strip().lower(): True}
    return {"shell": content}


def record(session, action, *args, script=""):
    return subprocess.run([sys.executable, str(RECORDER), action, "--session", str(session), *args],
                          input=script.encode(), capture_output=True, timeout=300)


def learn(args, session):
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    gate = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_bytes())
    model = gate["model"]
    with args.rows.open() as fp:
        task, = [r for r in map(json.loads, fp) if r["id"] == args.task and r["split"] == "train"]
    protocol = dict(task=task["id"], row_sha256=sha(task), checkpoint=args.checkpoint if args.checkpoint != "base" else "base:" + model,
                    model=model, turns=args.turns, tokens=args.tokens, seed=31,
                    guide_sha256=sha(GUIDE), instruction=args.instruction, expose_public_worlds=args.expose_public_worlds)
    meta = session / "teacher-protocol.json"
    if meta.exists() and json.loads(meta.read_bytes()) != protocol:
        raise ValueError("the session was frozen for another sampler or task")
    save(meta, protocol)
    if not (session / "state.json").exists():
        init = record(session, "init", "--rows", str(args.rows), "--task", args.task, "--complete-writing-context",
                      "--instruction", args.instruction, *(["--expose-public-worlds"] if args.expose_public_worlds else []))
        if init.returncode:
            raise ValueError(init.stderr.decode()[-1500:])
    summary = session / "teacher-result.json"
    if summary.exists():
        return json.loads(summary.read_bytes())
    os.environ["TINKER_API_KEY"] = _read_tinker_api_key()
    sc = tinker.ServiceClient()
    sampler = (sc.create_sampling_client(base_model=model) if args.checkpoint == "base"
               else sc.create_sampling_client(model_path=args.checkpoint)).result(timeout=90)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    prefix = visible_prefix(renderer, 0)
    messages = [{"role": "user", "content": GUIDE + "\n" + (session / "task.txt").read_text()}]
    actions = []
    tokens = 0
    for i in range(args.turns):
        prompt = renderer.build_generation_prompt(messages, effort=0)
        if prefix:
            prompt = tinker.ModelInput.from_ints(prompt.to_ints() + prefix)
        budget = min(65536 - int(prompt.length) - 16, args.tokens - tokens)
        if budget <= 0:
            break
        saved = session / f"model-{i:02d}.private.json"
        if saved.is_file():
            sample = json.loads(saved.read_bytes())
            if sample["prompt_sha256"] != sha(prompt.to_ints()) or sample["cap"] != budget:
                raise ValueError("existing sample differs from frozen public conversation")
        else:
            sample = sample_turn(sampler, renderer, prompt, budget, prefix, 31 + i)
            save(saved, sample)
        tokens += sample["tokens"]
        turn = {"tokens": sample["tokens"], "stop": sample["stop_reason"], "prompt_sha256": sample["prompt_sha256"]}
        actions.append(turn)
        if sample["stop_reason"] in {"length", "max_tokens", "max_length"}:
            break
        request = shell_action(sample["visible"])
        receipt = session / f"action-{i:02d}.json"
        before_path = session / f"before-{i:02d}.json"
        state = json.loads((session / "state.json").read_bytes())
        if receipt.is_file():
            reply = json.loads(receipt.read_bytes())
        else:
            before = len(state["events"])
            if before_path.is_file():
                before = json.loads(before_path.read_bytes())["events"]
            else:
                save(before_path, {"events": before})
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
                def view(key):
                    data = base64.b64decode(log[key])
                    return data[:12000].decode(errors="replace") + ("\n[output truncated]" if len(data) > 12000 else "")
                feedback = {"exit": event["exit"], "stdout": view("stdout"), "stderr": view("stderr")}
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
                verified = any(e["kind"] == "public" and e["public"]["passed"] and e["after"] == state["events"][-1]["after"]
                               for e in state["events"])
                if verified:
                    invocation = record(session, "finish")
                    if invocation.returncode:
                        raise ValueError(invocation.stderr.decode()[-1500:])
                    feedback = {"sealed": True}
                else:
                    feedback = {"error": "Run a successful public check on these bytes before submitting."}
            else:
                kind = "invalid"
                feedback = {"error": "Expected a Bash script, PUBLIC, or SUBMIT."}
            reply = {"kind": kind, "feedback": feedback}
            save(receipt, reply)
        turn["action"] = reply["kind"]
        messages.extend([{"role": "assistant", "content": sample["visible"]},
                         {"role": "user", "content": json.dumps(reply["feedback"], ensure_ascii=False)}])
        if reply["feedback"].get("sealed"):
            break
    result = json.loads((session / "result.json").read_bytes()) if (session / "result.json").exists() else {}
    output = {**protocol, "tokens_used": tokens, "actions": actions, "submitted": bool(result),
              "passed": bool(result.get("passed")), "native": result}
    save(summary, output)
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rows", type=Path, required=True)
    cli.add_argument("--task", required=True)
    cli.add_argument("--session", required=True, type=Path)
    cli.add_argument("--checkpoint", default="base")
    cli.add_argument("--turns", type=int, default=10)
    cli.add_argument("--tokens", type=int, default=4096)
    cli.add_argument("--instruction", default="")
    cli.add_argument("--expose-public-worlds", action="store_true")
    args = cli.parse_args()
    args.session.mkdir(exist_ok=True, parents=True)
    with (args.session / "sampler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(learn(args, args.session.resolve()), indent=2))
