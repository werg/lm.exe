"""Shared live window replay and Stage 17 qualification helpers."""
import json

from tinker_cookbook import model_info, renderers, tokenizer_utils
from tinker_cookbook.renderers import TrainOnWhat
from tinker_js.likelihood_opsd_rl import extract_turn_targets_from_row, resolve_thinking_token_ids
from tinker_js.multimodal_stage17 import build_multimodal_sft_datums, hydrate_multimodal_messages
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env


def tool(env, name, args):
    result = env.step(format_tool_call(name, args))
    if result.done or not result.tool_result or not result.tool_result["ok"]:
        raise ValueError(f"{name} did not complete successfully")
    return result.tool_result


def episode(row, session, store):
    return create_interactive_env(row, artifact_dir=session, repo_store=store,
                                  max_turns=256, repo_context="stored", obs_role="tool")


def require_byte_exact(root, expected):
    actual = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    if actual != {path: body.encode() for path, body in expected.items()}:
        raise ValueError("Reconstructed target differs from the upstream reference bytes")


def stable_observations(messages):
    # Public verification timings vary across machines and are irrelevant to replay.
    prepared = []
    for message in messages:
        if message["role"] == "tool" and message.get("name") == "repo.run_test":
            result = json.loads(message["content"])
            result.pop("run_seconds", None)
            message = {**message, "content": json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)}
        prepared.append(message)
    return prepared


def qualify(rows, *, model, max_context, root):
    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)
    thinking_ids = resolve_thinking_token_ids(renderer, tokenizer)
    metrics = []
    for row in rows:
        hydrated = hydrate_multimodal_messages(row["messages"], training=True)
        actions = sum(m["role"] == "assistant" for m in hydrated)
        if not actions or [m["trainable"] for m in hydrated] != [m["role"] == "assistant" for m in hydrated]:
            raise ValueError("Reference actions and observation masks differ")
        datums, length = build_multimodal_sft_datums(renderer, TrainOnWhat.CUSTOMIZED,
                                                       row, max_ctx=max_context, repo_root=root)
        positive = sum(sum(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums)
        if len(datums) != 1 or positive < actions or positive >= length:
            raise ValueError("Unexpected Stage17 reference window loss weights")
        turns = extract_turn_targets_from_row(renderer, row, thinking_ids, max_ctx=max_context)
        if len(turns) != actions:
            raise ValueError(f"{row['id']} lost an assistant action in normal likelihood rendering")
        metrics.append({"actions": actions, "tokens": length, "trainable_tokens": positive,
                        "likelihood_turns": len(turns)})
    return {"model": model, "max_context": max_context, "windows": metrics}
