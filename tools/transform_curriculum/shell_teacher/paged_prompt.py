"""Bound the paid shell conversation using replayable public workspace handoffs."""
import base64
import json

from record import repo_snapshot

DEFAULT_CONTEXT = 16384
DEFAULT_PROMPT_BUDGET = 131072
RESPONSE_MARGIN = 16


def limits(args):
    context = args.paged_context_tokens
    prompt = args.paged_prompt_tokens
    if not 1024 <= context <= 65536 or prompt <= 0:
        raise ValueError("paged context must be 1024 to 65536 tokens and prompt budget must be positive")
    return {"version": 1, "context_tokens": context, "prompt_tokens": prompt}


def handoff(session, state, event_count):
    events = state["events"][:event_count]
    before = state["initial"]
    current = events[-1]["after"] if events else before
    trees = session / "trees"
    initial_files = {entry[0]: entry[1:] for entry in repo_snapshot.load_json(trees, before)}
    files = {entry[0]: entry[1:] for entry in repo_snapshot.load_json(trees, current)}
    edits = sorted(path for path in initial_files.keys() | files.keys()
                   if initial_files.get(path) != files.get(path))
    public = next((event for event in reversed(events) if "public" in event), None)
    shell = next((event for event in reversed(events) if event["kind"] == "shell"), None)
    diagnostic = None
    if shell and shell["exit"]:
        log = repo_snapshot.load_json(session / "logs", shell["transcript"])
        diagnostic = base64.b64decode(log["stderr"])[:600].decode(errors="replace")
    pages = [event["request"] for event in events if event["kind"] == "page" and event["page"]["ok"]]
    return {
        "work_tree_sha256": current,
        "work_paths": [path[:160] for path in sorted(files)[:24]],
        "changed_paths": [path[:160] for path in edits[:24]],
        "changed_path_count": len(edits),
        "last_shell_exit": shell["exit"] if shell else None,
        "last_shell_error": diagnostic,
        "last_public_check": ({
            "passed": public["public"]["passed"], "current_tree": public["after"] == current,
            "feedback": json.dumps(public["public"], sort_keys=True, ensure_ascii=False)[:1200],
            **({"trigger": public["public_trigger"]} if "public_trigger" in public else {}),
        } if public else None),
        "recent_navigation": [json.dumps(page, sort_keys=True, ensure_ascii=False)[:350] for page in pages[-3:]],
    }


class PagedPrompt:
    def __init__(self, session, initial, settings, render):
        self.session = session
        self.initial = initial
        self.messages = [initial]
        self.settings = settings
        self.render = render
        self.prompt_tokens = 0
        self.handoffs = 0
        self.events = 0
        self.has_exchange = False
        self.stop = None
        self.continuation = None

    def append(self, role, content):
        self.messages.append({"role": role, "content": content})

    def exchange(self, sample, feedback, event_count):
        if event_count not in (self.events, self.events + 1):
            raise ValueError("paged recorder history diverged from its sampled actions")
        self.events = event_count
        self.append("assistant", sample)
        self.append("user", feedback)
        self.has_exchange = True

    def prepare(self, response_tokens, continuation=None):
        if continuation:
            self.continuation = continuation
            self.append("user", continuation)
        prompt = self.render(self.messages)
        context = self.settings["context_tokens"]
        remaining = self.settings["prompt_tokens"] - self.prompt_tokens
        compacted = False
        if self.has_exchange and (prompt.length + response_tokens + RESPONSE_MARGIN > context
                                  or prompt.length > remaining):
            state = json.loads((self.session / "state.json").read_bytes())
            if len(state["events"]) < self.events:
                raise ValueError("paged recorder lost prior workspace history")
            progress = handoff(self.session, state, self.events)
            checkpoint = "Public workspace handoff. /work persists. Inspect current files with ls, sed or cat. "
            checkpoint += "Reopen source and fixtures with PAGE; repeat needed reads using their previous ranges. "
            if state.get("public_after_write"):
                checkpoint += "Changed shell writes run public checks automatically. Use PUBLIC to check again. Continue from this state: "
            else:
                checkpoint += "Run PUBLIC after changing /work. Continue from this state: "
            checkpoint += json.dumps(progress, sort_keys=True, ensure_ascii=False)
            self.messages = [self.initial, {"role": "user", "content": checkpoint}]
            if self.continuation:
                self.append("user", self.continuation)
            self.has_exchange = False
            compacted = True
            prompt = self.render(self.messages)
        if prompt.length > remaining:
            self.stop = "prompt_budget"
            return None, 0
        cap = min(response_tokens, context - int(prompt.length) - RESPONSE_MARGIN)
        if cap <= 0:
            self.stop = "context_budget"
            return None, 0
        self.handoffs += compacted
        return prompt, cap

    def charge(self, prompt):
        self.prompt_tokens += int(prompt.length)
