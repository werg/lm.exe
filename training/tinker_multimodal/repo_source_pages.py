"""Read the same revision-pinned pages the model sees during a repository demonstration."""
from .large_repo_env import format_tool_call


def source_read_budget(files):
    # The backend also bounds the JSON wire representation, including escaped characters.
    # This is a turn ceiling. A read stops immediately at the end of the actual file.
    return sum(1 + len(text.encode("utf-8")) // 384 for text in files)


def read_source(env, path, source):
    request = {"path": "src://" + path, "mode": "file", "maxBytes": 3200}
    offset = 0
    while True:
        reply = env.step(format_tool_call("repo.read", request)).tool_result
        if not reply["ok"]:
            raise ValueError(f"{path}: {reply['error']}")
        page = reply["content"]
        if not source.startswith(page, offset):
            raise ValueError(f"{path}: model-facing page differs from source at character {offset}")
        offset += len(page)
        if not reply.get("truncated"):
            if offset != len(source):
                raise ValueError(f"{path}: incomplete model-facing source")
            return
        if not page or not reply.get("nextCursor") or reply["nextCursor"] == request.get("cursor"):
            raise ValueError(f"{path}: source pagination stalled")
        request["cursor"] = reply["nextCursor"]
