"""Resolve a teacher's NEXT command into an ordinary bounded repository read."""
from tinker_multimodal import repo_snapshot


LINES_PER_PAGE = 40
# Native range reads load one full source file at a time. Keep that input bounded.
MAX_SOURCE_BYTES = 1024 * 1024
MAX_SKIP_NOTICES = 8
JS_SUFFIXES = {".js", ".cjs", ".mjs", ".jsx", ".ts", ".cts", ".mts", ".tsx"}
SHELL_FALLBACK = (
    "Use the shell for unsupported paths. For exact bytes in a regular file, "
    "run dd if=\"$file\" bs=1 skip=0 count=4096 status=none | base64 -w0 in /src "
    "and advance the offset by 4096."
)


def _line_count(path):
    # A paginated native view omits range metadata. Recover only the line count
    # after its last byte chunk, matching the native reader for this extension.
    with path.open("rb") as source:
        raw = source.read(MAX_SOURCE_BYTES + 1)
    if len(raw) > MAX_SOURCE_BYTES:
        raise ValueError("NEXT source grew outside its recorded snapshot")
    text = raw.decode("utf-8")
    if path.suffix.lower() in JS_SUFFIXES:
        return text.count("\n") + 1 if text else 0
    return len(text.splitlines())


def plan_next(session, state, source_entry):
    """Use only the last sequential event and manifest to resume the traversal."""
    revision = state["source"]
    manifest = repo_snapshot.load_json(session / "trees", revision)
    paths = sorted((path, kind) for path, _, kind, _ in manifest if kind != "directory")
    # The task identifies the actual entry, even if its path sorts later.
    paths.sort(key=lambda item: item[0] != source_entry)
    last = next((e for e in reversed(state["events"]) if e.get("traversal", {}).get("source") == revision), None)
    if last:
        previous = last["request"]
        path = previous["path"].removeprefix("src://")
        if cursor := last["page"].get("nextCursor"):
            return {**previous, "cursor": cursor}, {"source": revision}
        if last["page"]["ok"]:
            page = last["page"]
            total = page.get("total_lines", page.get("totalLines"))
            if total is None:
                total = _line_count(session / "src" / path)
            if previous["end_line"] < total:
                start = previous["end_line"] + 1
                return _range(path, start), {"source": revision}
        index = next(i for i, (name, _) in enumerate(paths) if name == path)
        paths = paths[index + 1:]

    traversal = {"source": revision}
    skipped = []
    skipped_count = 0
    for path, kind in paths:
        if kind != "file":
            reason = kind
        elif "\\" in path or path != path.rstrip() or len(path) > 512:
            reason = "path unsupported by PAGE"
        elif (session / "src" / path).stat().st_size > MAX_SOURCE_BYTES:
            reason = f"larger than {MAX_SOURCE_BYTES} bytes"
        else:
            request = _range(path, 1)
            break
        skipped_count += 1
        if len(skipped) < MAX_SKIP_NOTICES:
            skipped.append({"path": path[:512], "reason": reason})
    else:
        request = None
    if skipped_count:
        traversal.update(skipped=skipped, skipped_count=skipped_count)
    return request, traversal


def _range(path, start):
    return {"tool": "read", "path": "src://" + path, "start_line": start, "end_line": start + LINES_PER_PAGE - 1}


def traversal_feedback(page, traversal):
    """Decorate teacher feedback without changing the learner's native page."""
    feedback = dict(page)
    if traversal.get("skipped_count"):
        feedback.update(skipped=traversal["skipped"], skipped_count=traversal["skipped_count"])
    if traversal.get("skipped_count") or not page["ok"]:
        feedback["shell_fallback"] = SHELL_FALLBACK
    return feedback
