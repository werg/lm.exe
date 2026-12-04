from contextlib import nullcontext
import json
from types import SimpleNamespace
from unittest.mock import patch

from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv

from project import navigation_call, next_page_feedback, record_page
from record import repo_snapshot, save
from source_traversal import LINES_PER_PAGE, MAX_SOURCE_BYTES


class Workspace:
    """Use the native read implementation with the scratch source checkout."""

    target_files = ()

    def __init__(self, path):
        self.path = path
        self._read_files = set()

    def _require_ws(self):
        return self.path

    def step(self, call):
        tool = json.loads(call.splitlines()[1])
        assert tool["name"] == "repo.read"
        args = tool["arguments"]
        page = LargeRepoExecLoopEnv._read_one(
            self, {**args, "path": args["path"].replace("src://", "src/", 1)}, 8192,
        )
        return SimpleNamespace(tool_result=page, done=False)


def test_next_materializes_native_pages_and_resumes_after_manual_seek(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    # Long Unicode text exercises the native in-range byte cursors.
    (src / "z.py").write_text(("ä" * 150 + "\n") * (LINES_PER_PAGE + 3), encoding="utf-8")
    (src / "a.txt").write_text("end of automatic traversal")
    save(tmp_path / "row.private.json", {"source_entry": "z.py"})
    source = repo_snapshot.snapshot(src, tmp_path / "trees")
    state = {"source": source, "events": [], "paged_writing_context": True}

    def turn(request=None):
        nonlocal state
        with patch("project.episode", return_value=nullcontext(Workspace(tmp_path))):
            answer = record_page(tmp_path, state, "tree", request or {"tool": "next"})
        state = json.loads((tmp_path / "state.json").read_text())
        return answer

    first = turn()
    assert first["request"]["path"] == "src://z.py"
    assert first["nextCursor"]["offset"] > 0
    assert turn({"path": "src://a.txt", "start_line": 1, "end_line": 1})["content"] == "end of automatic traversal"
    chunks = [first["content"]]
    reply = turn()
    while reply["request"]["start_line"] == 1:
        assert reply["request"]["path"] == "src://z.py"
        chunks.append(reply["content"])
        reply = turn()
    assert "".join(chunks) == "\n".join(["ä" * 150] * LINES_PER_PAGE)
    assert reply["request"]["start_line"] == LINES_PER_PAGE + 1
    assert turn()["request"]["path"] == "src://a.txt"
    assert turn() == {"ok": True, "done": True}
    for event in state["events"]:
        assert navigation_call(Workspace(tmp_path), event["request"]) == event["page"]
        if event.get("traversal"):
            assert next_page_feedback(event)["request"] == event["request"]


def test_next_reports_unsupported_inputs_and_advances(tmp_path):
    from source_traversal import plan_next, traversal_feedback

    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_bytes(b"x" * (MAX_SOURCE_BYTES + 1))
    (src / "binary.js").write_bytes(b"\xff")
    (src / "image.png").write_bytes(b"\x00")
    (src / "last.txt").write_text("ok")
    revision = repo_snapshot.snapshot(src, tmp_path / "trees")
    state = {"source": revision, "events": []}
    request, traversal = plan_next(tmp_path, state, "a.txt")
    assert request["path"] == "src://binary.js"
    assert traversal["skipped"][0]["path"] == "a.txt"
    page = navigation_call(Workspace(tmp_path), request)
    assert page == {"ok": False, "error": "non_utf8_file", "use": "artifact.slice"}
    assert "dd " in traversal_feedback(page, traversal)["shell_fallback"]
    state["events"].append({"request": request, "page": page, "traversal": traversal})
    request, traversal = plan_next(tmp_path, state, "a.txt")
    assert request["path"] == "src://image.png"
    page = navigation_call(Workspace(tmp_path), request)
    assert page["error"] == "binary_file_not_readable:src/image.png"
    state["events"].append({"request": request, "page": page, "traversal": traversal})
    assert plan_next(tmp_path, state, "a.txt")[0]["path"] == "src://last.txt"
