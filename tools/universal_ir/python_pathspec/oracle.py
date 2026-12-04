"""Call the pinned Python PathSpec simple backend in a fresh native world."""
import json
from pathlib import Path
import sys
import warnings

sys.path.insert(0, "/source")
from pathspec import GitIgnoreSpec, PathSpec

warnings.simplefilter("ignore", DeprecationWarning)


def spec(syntax, lines, backend):
    if syntax == "git":
        return GitIgnoreSpec.from_lines(lines, backend=backend)
    return PathSpec.from_lines(syntax, lines, backend=backend)


def check(syntax, lines, files, options=None):
    opts = options or {}
    rules = spec(syntax, lines, opts.get("backend", "simple"))
    return [{"file": x.file, "include": x.include, "index": x.index}
            for x in rules.check_files(files, separators=opts.get("separators"))]


def select(syntax, lines, files, options=None):
    opts = options or {}
    rules = spec(syntax, lines, opts.get("backend", "simple"))
    return list(rules.match_files(files, separators=opts.get("separators"), negate=opts.get("negate")))


def from_file(syntax, path, files, options=None):
    with open(path, encoding="utf-8", newline="") as stream:
        return check(syntax, list(stream), files, options)


def check_tree(syntax, path, root, options=None):
    opts = options or {}
    with open(path, encoding="utf-8", newline="") as stream:
        rules = spec(syntax, stream, opts.get("backend", "simple"))
    checks = sorted(rules.check_tree_files(root, follow_links=False), key=lambda x: x.file)
    return [{"file": x.file, "include": x.include, "index": x.index} for x in checks]


methods = {"check": check, "select": select, "fromFile": from_file, "checkTree": check_tree}
results = []
for command in json.load(sys.stdin)["calls"]:
    try:
        results.append({"return": methods[command["method"]](*command["args"])})
    except (ValueError, KeyError) as error:
        results.append({"error": {"name": type(error).__name__, "message": str(error)}})
print(json.dumps(results))
