"""Public, task-specific build instructions for the ordinary-shell teacher."""
import shlex
from pathlib import PurePosixPath


def writing_guidance(task):
    verifier = task["verifier"]
    target = verifier["target_contract"]
    entry = "/work/" + target["entry"]
    lines = [
        f"Start at /src/{task['source_entry']} and inspect one public fixture if /public is mounted. "
        "Read small ranges around the relevant functions. /work persists; /tmp starts empty on each shell call.",
        f"Get {entry} runnable early. Keep each write short enough to finish in one reply. "
        "Append a complete function or a section of a file at a time; files persist across turns.",
    ]
    for destination, source in sorted(verifier.get("required_source_copies", {}).items()):
        path = "/work/" + destination
        mkdir = shlex.join(["mkdir", "-p", "--", str(PurePosixPath(path).parent)])
        copy = shlex.join(["cp", "--preserve=mode", "--", "/src/" + source, path])
        lines.append(f"Copy the required upstream file before the first build:\n{mkdir} && {copy}")
    if target["language"] == "go":
        lines.append("The verifier builds Go offline with GO111MODULE=off.")
    lines.append("After a write that changes the target, the shell returns the public verifier's result. "
                 "Use the first build error or differing output to choose the next edit. Submit when the full public check passes.")
    return "\n".join(lines)
