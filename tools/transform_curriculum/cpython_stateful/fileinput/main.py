"""Expose the CPython FileInput workload as a JSON command sequence."""
import base64
import io
import json
import os
import sys

from upstream_fileinput import FileInput


def status(stream):
    return [stream.filename(), stream.lineno(), stream.filelineno(), stream.isfirstline(), stream.isstdin()]


def execute(request):
    binary = request.get("mode") == "rb"
    saved_in, saved_out = sys.stdin, sys.stdout
    alternate_input = base64.b64decode(request.get("input_bytes", "")) if binary else request.get("input", "")
    sys.stdin = (io.TextIOWrapper(io.BytesIO(alternate_input)) if binary else io.StringIO(alternate_input))
    options = {k: request[k] for k in ("mode", "inplace", "backup", "encoding", "errors") if k in request}
    for path, mode in request.get("modes", {}).items():
        os.chmod(path, mode)
    result = []
    try:
        with FileInput(request["files"], **options) as stream:
            for command in request["commands"]:
                op = command["op"]
                if op == "skip":
                    stream.nextfile()
                if op in ("read", "all", "uppercase"):
                    rows = []
                    lines = iter(stream) if op != "read" else iter([stream.readline()])
                    for line in lines:
                        rows.append([base64.b64encode(line).decode() if binary else line, status(stream)])
                        if op == "uppercase":
                            print(line[:-1].upper())
                    result.append(rows)
                if op == "write":
                    value = base64.b64decode(command["bytes"]) if binary else command["text"]
                    sys.stdout.write(value)
                if op == "status":
                    result.append(status(stream))
    finally:
        sys.stdin, sys.stdout = saved_in, saved_out
    return result


request = json.load(sys.stdin)
print(json.dumps(execute(request)))
