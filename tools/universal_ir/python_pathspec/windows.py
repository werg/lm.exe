"""Fit source reads and exact target writes into supervised training windows."""
import json

from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.pseudo_notation import module_document, module_reference, restore_module
from tinker_multimodal.round1_mastery import wire


LIMIT = 48_000
ENCODER_LIMIT = 56_000
ACTION_LIMIT = 4_096
CHUNK = 3_900


class Context:
    def __init__(self, config_path):
        from tinker_cookbook import model_info, renderers, tokenizer_utils
        from tinker_js.likelihood_opsd_rl import resolve_thinking_token_ids

        self.config = json.loads(config_path.read_bytes())
        model = self.config["model"]
        self.tokenizer = tokenizer_utils.get_tokenizer(model)
        self.renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), self.tokenizer)
        self.training = renderers.TrainOnWhat.CUSTOMIZED
        self.thinking = resolve_thinking_token_ids(self.renderer, self.tokenizer)

    def tokens(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def compact(self, env, added):
        prompt = self.renderer.build_generation_prompt(env.messages, effort=self.config["effort"])
        if prompt.length + added > LIMIT and not env.compact_for_budget():
            raise ValueError("the source and work state could not be handed over")

    def verify(self, row, action_limit, context_limit=LIMIT):
        from tinker_js.likelihood_opsd_rl import extract_turn_targets_from_row
        from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

        datums, length = build_multimodal_sft_datums(
            self.renderer, self.training, row, max_ctx=context_limit, effort=self.config["effort"])
        turns = extract_turn_targets_from_row(
            self.renderer, row, self.thinking, max_ctx=context_limit, effort=self.config["effort"])
        expected = sum(msg["role"] == "assistant" and msg.get("trainable") is not False
                       for msg in row["messages"])
        if len(turns) != expected or not turns or not datums:
            raise ValueError(f"{row['id']}: formatter skipped a supervised action")
        longest = max(len(turn["target_action_tokens"]) for turn in turns)
        if longest > action_limit or any(turn["teacher_thinking_prompt_mi"] is None for turn in turns):
            raise ValueError(f"{row['id']}: a supervised action or privileged context exceeded the budget")
        if any(not any(weight > 0 for weight in item.loss_fn_inputs["weights"].data) for item in datums):
            raise ValueError(f"{row['id']}: zero-weight SFT datum")
        return {"context":length, "actions":expected, "max_action":longest}


def writes(path, body):
    # This text is ordinary temporary workspace content. No partial module is submitted.
    marker = "\n__PATHSPEC_CONTINUE_MODULE__\n"
    if marker in body:
        raise ValueError(f"{path}: continuation marker would be ambiguous")
    sections = [body[i:i + CHUNK] for i in range(0, len(body), CHUNK)]
    first, *rest = sections
    file = "dst://" + path
    yield {"file":file, "content":first + (marker if rest else "")}
    for i, text in enumerate(rest):
        yield {"file":file, "old":marker, "new":text + (marker if i + 1 < len(rest) else "")}


def edit(env, context, change, tool):
    args = {"edits":[change]}
    if context is not None:
        action = format_tool_call("repo.edit", args)
        tokens = context.tokens(action)
        if tokens > ACTION_LIMIT:
            raise ValueError(f"{change['file']}: write action exceeded the token limit")
        context.compact(env, tokens + 400)
    tool("repo.edit", args)


def encoder_windows(row, modules, template, context):
    """Cover every exact target module once, with its complete pinned source text."""
    guide = module_reference(compact_data=True)
    workspace = row["verifier"]["workspace_files"]
    groups = [
        [path for path in modules if "/patterns/" not in path],
        [path for path in modules if "/patterns/" in path],
    ]
    documents, references = {}, []
    for paths in groups:
        source_refs = {
            "runtime": ["pathspec/patterns/gitignore/basic.py", "pathspec/patterns/gitignore/spec.py"],
            "grammar": ["pathspec/pattern.py", "pathspec/pathspec.py", "pathspec/gitignore.py"],
        }
        role = "grammar" if paths[0].startswith("pathspec/patterns/") else "runtime"
        supplied = list(dict.fromkeys(paths + source_refs[role]))
        prompt = (
            row["prompt"] + "\nEncode only these target modules in this window. "
            "Sibling modules use the same CommonJS package interface and are written in other windows. "
            "Return a JSON module map keyed by the original Python paths.\n"
            + wire(paths) + "\n" + guide + "\n"
            + "\n".join(f"{path}\n{workspace[path]}" for path in supplied)
        )
        expected = {path:module_document(modules[path]) for path in paths}
        answer = wire(expected)
        references.append({**template, "id":template["id"] + "/" + role, "target_module_group":role,
                           "messages":[{"role":"user","content":prompt},
                                       {"role":"assistant","content":answer,"train":True}]})
        restored = {path:restore_module(doc) for path, doc in json.loads(answer).items()}
        if restored.keys() & documents.keys():
            raise ValueError("encoder target windows overlap")
        documents.update(restored)
    if documents != modules:
        raise ValueError("encoder target windows did not reassemble the certified shared IR artifact")
    measurements = {r["id"]:context.verify(r, ENCODER_LIMIT, ENCODER_LIMIT) for r in references}
    return references, measurements
