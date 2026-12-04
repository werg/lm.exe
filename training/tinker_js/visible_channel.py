"""Recover the visible assistant header from the actual Inkling training renderer."""

def visible_prefix(renderer, effort):
    # Derive the role/channel header from this installed renderer. The two
    # completions must diverge exactly at the start of visible text.
    from os.path import commonprefix
    messages = [{"role":"user","content":"Translate."}]
    before = renderer.build_generation_prompt(messages, effort=effort).to_ints()
    candidates = []
    for sentinel in ("hello", "zero"):
        rendered, _ = renderer.build_supervised_example(messages + [{"role":"assistant","content":sentinel}], effort=effort)
        tokens = rendered.to_ints()
        if tokens[:len(before)] != before:
            raise ValueError("renderer generation and supervised prefixes differ")
        candidates.append(tokens[len(before):])
    prefix = commonprefix(candidates)
    if not prefix or renderer.tokenizer.decode(prefix) != "<|message_model|><|content_text|>":
        raise ValueError("unsupported visible channel framing")
    return prefix
