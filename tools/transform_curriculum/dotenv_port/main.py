"""Call the pinned dotenv package in a fresh process for each workload."""
import io
import json
import os
import sys

from dotenv import dotenv_values, get_key, load_dotenv, set_key, unset_key
from dotenv.parser import parse_stream


def execute(req):
    op = req["op"]
    if op == "parse":
        return [[b.key, b.value, b.original.string, b.original.line, b.error]
                for b in parse_stream(io.StringIO(req["text"]))]
    if op == "values":
        return dict(dotenv_values(stream=io.StringIO(req["text"]), interpolate=req["interpolate"]))
    encoding = req.get("encoding", "utf-8")
    if op == "get":
        return get_key(req["path"], req["key"], encoding=encoding)
    if op == "set":
        return set_key(req["path"], req["key"], req["value"], req.get("quote", "always"), req.get("export", False),
                       encoding=encoding)
    if op == "unset":
        return unset_key(req["path"], req["key"], encoding=encoding)
    if op == "load":
        success = load_dotenv(req["path"], override=req["override"], encoding=encoding)
        return [success, dict(os.environ)]
    raise ValueError(op)


out = []
os.environ.clear()
for req in json.load(sys.stdin):
    if "env" in req:
        os.environ.clear()
        os.environ.update(req["env"])
    out.append(execute(req))
print(json.dumps(out))
