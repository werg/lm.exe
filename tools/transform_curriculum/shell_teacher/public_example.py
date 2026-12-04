"""A readable example from the public CLI fixtures mounted in the teacher's shell."""
import base64
import codecs
import json
from stat import S_IMODE

from tinker_multimodal.repo_snapshot import manifest_digest


def byte_preview(encoded, limit=320):
    """Show exact short text, or hex for binary, without decoding an entire large stream."""
    size = len(encoded) // 4 * 3 - int(encoded.endswith("=")) - int(encoded.endswith("=="))
    raw = base64.b64decode(encoded[:4 * ((limit + 2) // 3)], validate=True)[:limit]
    try:
        text = codecs.getincrementaldecoder("utf-8")().decode(raw, final=len(raw) == size)
    except UnicodeDecodeError:
        text = None
    if text is not None and all(c.isprintable() or c in "\t\r\n" for c in text):
        preview = {"text": text}
        shown = len(text.encode("utf-8"))
    else:
        preview = {"hex": raw.hex()}
        shown = len(raw)
    if shown < size:
        preview.update(shown_bytes=shown, total_bytes=size)
    return preview


def public_example(row):
    verifier = row["verifier"]
    cases = verifier.get("public_cases", [])
    if not cases or not verifier.get("expose_public_cli_worlds"):
        return ""
    # Prefer a small successful case with something to inspect.
    def rank(case):
        expected = case["expected"]
        length = sum(len(data) for data in (case.get("stdin", ""), expected["stdout"], expected["stderr"]))
        return expected["exit"] != 0, not (case.get("stdin") or case.get("files")), length

    index, case = min(enumerate(cases), key=lambda pair: rank(pair[1]))
    expected = case["expected"]
    mount = f"/public/{index}"
    packet = {"fixture": mount, "stdin": byte_preview(case.get("stdin", "")),
              "exit": expected["exit"], "stdout": byte_preview(expected["stdout"]),
              "stderr": byte_preview(expected["stderr"])}
    settings = {key: case[key] for key in ("argv", "env") if case.get(key)}
    if settings:
        if len(json.dumps(settings)) <= 320:
            packet.update(settings)
        else:
            packet["invocation"] = mount + "/case.json"
    files = case.get("files", {})
    if files:
        packet["input_file_count"] = len(files)
        packet["input_file_examples"] = [
            {"path": path[:180], **byte_preview(files[path], 128)} for path in sorted(files)[:3]
        ]
    manifest = case.get("public_world_manifest")
    if manifest is not None and manifest_digest(manifest) == expected.get("world_sha256"):
        final = {path: (mode, kind) for path, mode, kind, _ in manifest}
        created = sorted(p for p, (_, kind) in final.items() if kind == "file" and p not in files)
        removed = sorted(files.keys() - final.keys())
        packet["expected_created_files"] = {"count": len(created), "examples": [
            {"path": path[:180], "mode": oct(S_IMODE(final[path][0]))} for path in created[:4]
        ]}
        packet["expected_removed_files"] = {"count": len(removed), "examples": [p[:180] for p in removed[:4]]}
    return ("Worked public example. Program paths are relative to the fixture's world/ directory. "
            f"The complete streams, input files and invocation are in {mount}.\n"
            + json.dumps(packet, ensure_ascii=False))
