#!/usr/bin/env python3
"""Run bounded input variations of allowlisted public programs only."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import tempfile

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("operational_support_builder", HERE / "build.py")
support = importlib.util.module_from_spec(spec)
spec.loader.exec_module(support)

CATALOG = {
    "make.scope": ("make", {"targets": ["one", "two", "seven", "eight"],
                            "foo": "optional 1–16 characters from A-Z a-z 0-9 _ . or -",
                            "bar": "same alphabet as foo"}),
    "make.order_only": ("make", {"warm": "Boolean: run once before observing a repeated invocation"}),
    "make.recipe_error": ("make", {"target": "one or two", "ignore": "Boolean: pass -i or not"}),
    "vim.comment": ("commentary", {"line": "heading or description", "style": "slash, hash or block",
                                   "repetitions": "integer 1–3 GCC toggles"}),
    "wasm.rotate": ("wabt", {"text": "UTF-8 data, 1–48 bytes", "fill": "byte value 0–255 initially in memory"}),
    "wasm.loads": ("wabt", {"initial_byte": "byte value 0–255 for the first four bytes in the original data segment"}),
    "wasm.trap": ("wabt", {}),
    "dot.defaults": ("graphviz", {"graph": "compound or clust2", "shape": "default, box, ellipse or diamond",
                                  "color": "default, red, blue or green; default edge color"}),
}
FIXED = {
    "gnu-make": [
        {"probe": "make.scope", "args": {"targets": ["one", "two"], "foo": "from-cli", "bar": "value"}},
        {"probe": "make.order_only", "args": {"warm": True}},
    ],
    "vimscript": [
        {"probe": "vim.comment", "args": {"line": "heading", "style": "slash", "repetitions": 2}},
        {"probe": "vim.comment", "args": {"line": "description", "style": "block", "repetitions": 1}},
    ],
    "webassembly": [
        {"probe": "wasm.loads", "args": {"initial_byte": 255}},
        {"probe": "wasm.trap", "args": {}},
    ],
    "dot": [
        {"probe": "dot.defaults", "args": {"graph": "compound", "shape": "box", "color": "blue"}},
        {"probe": "dot.defaults", "args": {"graph": "clust2", "shape": "default", "color": "default"}},
    ],
}


def public_catalog(language):
    return {name: fields for name, (key, fields) in CATALOG.items()
            if support.PINS[key]["split"] == "train" and support.PINS[key]["language"] == language}


def spec_for(name):
    if name not in CATALOG:
        raise ValueError("unknown public probe")
    key, instructions = CATALOG[name]
    pin = support.PINS[key]
    if pin["split"] != "train":
        raise ValueError("probe source is not public")
    return pin, instructions


def choice(params, key, values, default):
    value = params.get(key, default)
    if value not in values:
        raise ValueError(f"{key} must be one of {tuple(values)}")
    return value


def boolean(params, key):
    value = params.get(key, False)
    if type(value) is not bool:
        raise ValueError(f"{key} must be Boolean")
    return value


def integer(params, key, low, high, default):
    value = params.get(key, default)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{key} must be an integer in [{low}, {high}]")
    return value


def make_probe(name, args, world):
    command = ["/usr/bin/make", "--no-print-directory", "-j1", "-f", "case.mk"]
    if name == "make.scope":
        source = "tests/scripts/features/targetvars"
        text = world.text(source).split("run_make_test('", 1)[1].split("\n',", 1)[0] + "\n"
        targets = args.get("targets", ["one", "two"])
        if not isinstance(targets, list) or not 1 <= len(targets) <= 4 or any(
            t not in ("one", "two", "seven", "eight") for t in targets
        ):
            raise ValueError("targets must be one to four public targets")
        command += targets
        for key in ("foo", "bar"):
            if key in args:
                value = args[key]
                if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,16}", value):
                    raise ValueError(f"{key} contains unsupported characters")
                command.append(f"{key.upper()}={value}")
    elif name == "make.order_only":
        source = "tests/scripts/features/order_only"
        text = world.text(source).split("run_make_test(q!", 1)[1].split("!,", 1)[0]
    else:
        source = "tests/scripts/features/errors"
        text = world.text(source).split("run_make_test(qq!", 1)[1].split("!,", 1)[0].replace(r"\t", "\t")
        command.append(choice(args, "target", ("one", "two"), "two"))
        if boolean(args, "ignore"):
            command.insert(1, "-i")
    world.write("case.mk", text)
    if name == "make.order_only" and boolean(args, "warm"):
        world.run(*command)
    before = {path: (world.path / path).stat().st_mtime_ns for path in ("foo", "bar", "baz") if (world.path / path).is_file()}
    result = world.run(*command, allowed=(0, 2))
    changes = {path: ("unchanged" if path in before and (world.path / path).stat().st_mtime_ns == before[path] else
                      "updated" if path in before else "created") for path in ("foo", "bar", "baz") if (world.path / path).is_file()}
    if changes:
        result["files"] = changes
    return source, {"case.mk": text}, result


def vim_probe(args, world):
    source = "plugin/commentary.vim"
    world.restore(source)
    readme = world.text("README.markdown").splitlines()
    initial = readme[0 if choice(args, "line", ("heading", "description"), "heading") == "heading" else 2]
    style = choice(args, "style", ("slash", "hash", "block"), "slash")
    comment = {"slash": "// %s", "hash": "# %s", "block": "/* %s */"}[style]
    repetitions = integer(args, "repetitions", 1, 3, 1)
    world.write("buffer", initial + "\n")
    commands = ["set nocompatible", f"source /work/{source}", "edit /work/buffer",
                f"let &l:commentstring = '{comment}'", "call cursor(1,3)", "let observed=[]"]
    commands += ["normal gcc", "call add(observed,getline(1))"] * repetitions
    commands += ['call writefile([json_encode(observed)], "/work/observed.json")', 'qa!']
    world.write("observe.vim", "\n".join(commands) + "\n")
    world.run("/usr/bin/vim", "-Nu", "NONE", "-i", "NONE", "-n", "-es", "-S", "/work/observe.vim")
    states = json.loads((world.path / "observed.json").read_text())
    return source, {"initial_line": initial, "commentstring": comment, "keys": ["gcc"] * repetitions}, {
        "buffer_after_each_action": states, "disk_file_unchanged": (world.path / "buffer").read_text() == initial + "\n",
    }


def wasm_probe(name, args, world):
    if name == "wasm.rotate":
        source = "wasm2c/examples/rot13/rot13.wat"
        text = world.text(source)
        data = args.get("text", "foo")
        if not isinstance(data, str) or not 1 <= len(data.encode()) <= 48:
            raise ValueError("text must contain 1–48 UTF-8 bytes")
        fill = integer(args, "fill", 0, 255, 0)
        world.write("guest.wat", text)
        world.write("observe.mjs", (HERE / "wasm_observe.mjs").read_bytes())
        world.run("/usr/bin/wat2wasm", "guest.wat", "-o", "guest.wasm")
        outcome = world.run("/usr/bin/node", "--disable-wasm-trap-handler", "observe.mjs", "rot13", "guest.wasm",
                            data={"values": [data], "fill": fill}, seconds=5)
        return source, {"guest.wat": text}, json.loads(outcome["stdout"])
    source = "test/interp/load.txt" if name == "wasm.loads" else "test/interp/trap-with-callstack.txt"
    text = world.text(source).split("(;; STDOUT", 1)[0]
    if name == "wasm.loads":
        initial = integer(args, "initial_byte", 0, 255, 255)
        original = r"\ff\ff\ff\ff"
        if text.count(original) < 1:
            raise ValueError("upstream initial segment changed")
        text = text.replace(original, ("\\%02x" % initial) * 4, 1)
    world.write("guest.wat", text)
    world.run("/usr/bin/wat2wasm", "guest.wat", "-o", "guest.wasm")
    outcome = world.run("/usr/bin/wasm-interp", "guest.wasm", "--run-all-exports", seconds=5)
    return source, {"guest.wat": text}, outcome


def dot_probe(args, world):
    graph = choice(args, "graph", ("compound", "clust2"), "compound")
    shape = choice(args, "shape", ("default", "box", "ellipse", "diamond"), "default")
    color = choice(args, "color", ("default", "red", "blue", "green"), "default")
    source = f"doc/dotguide/{graph}.dot"
    world.restore(source)
    command = ["/usr/bin/dot", "-Tdot_json"]
    if shape != "default":
        command.append("-Nshape=" + shape)
    if color != "default":
        command.append("-Ecolor=" + color)
    outcome = world.run(*command, source)
    graph = json.loads(outcome["stdout"])
    objects = graph["objects"]
    names = {node["_gvid"]: node["name"] for node in objects}
    nodes = {node["name"]: {key: node[key] for key in ("label", "shape", "style", "color") if key in node}
             for node in objects if "nodes" not in node}
    edges = [{"tail": names[e["tail"]], "head": names[e["head"]],
              **{key: e[key] for key in ("color", "dir", "label", "lhead", "ltail") if key in e}}
             for e in graph["edges"]]
    groups = {node["name"]: sorted(names[i] for i in node["nodes"]) for node in objects if "nodes" in node}
    return source, {source: world.text(source)}, {
        "directed": graph["directed"], "strict": graph["strict"], "subgraph_members": groups, "nodes": nodes,
        "edges": sorted(edges, key=lambda edge: json.dumps(edge, sort_keys=True)),
    }


def run(cache, language, request):
    if not isinstance(request, dict) or set(request) != {"probe", "args"}:
        raise ValueError("expected an object containing probe and args")
    name, args = request["probe"], request["args"]
    if not isinstance(name, str) or name not in public_catalog(language):
        raise ValueError("unknown probe for this language; blind programs are unavailable")
    pin, fields = spec_for(name)
    if not isinstance(args, dict) or args.keys() - fields.keys():
        raise ValueError("unknown probe arguments")
    cache.mkdir(parents=True, exist_ok=True)
    key, _ = CATALOG[name]
    git = support.checkout(cache, key, pin)
    with tempfile.TemporaryDirectory(prefix="lm-operational-public-probe-") as directory:
        world = support.World(Path(directory), git, pin)
        if language == "gnu-make":
            path, program, result = make_probe(name, args, world)
        elif language == "vimscript":
            path, program, result = vim_probe(args, world)
        elif language == "webassembly":
            path, program, result = wasm_probe(name, args, world)
        else:
            path, program, result = dot_probe(args, world)
        proof = {"repo": pin["repo"], "commit": pin["commit"], "path": path,
                 "sha256": support.sha(world.read(path))}
    return {"probe": name, "args": args, "program": program, "observed": result, "source": proof}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=tuple(FIXED), required=True)
    parser.add_argument("--cache", type=Path, default=support.ROOT / "runs/operational-semantics-cache")
    parser.add_argument("--request", help="JSON with probe and args; omit to list public probes")
    opts = parser.parse_args()
    output = run(opts.cache, opts.language, json.loads(opts.request)) if opts.request else public_catalog(opts.language)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
