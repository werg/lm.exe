#!/usr/bin/env python3
"""Collect executable operational examples from independent pinned upstream families."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "tools/transform_curriculum")]

from build import atomic, checkout
from tinker_multimodal.transform_cli import invoke

PINS = json.loads((HERE / "pins.json").read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


class World:
    def __init__(self, path, source, pin):
        self.path = path
        self.source = source
        self.pin = pin
        self.blobs = {}
        self.write(pin["notice"], self.read(pin["notice"]))

    def read(self, path):
        if path not in self.blobs:
            self.blobs[path] = subprocess.check_output([*self.source, "show", f"{self.pin['commit']}:{path}"], timeout=20)
        return self.blobs[path]

    def text(self, path):
        return self.read(path).decode()

    def write(self, name, data):
        file = self.path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data.encode() if isinstance(data, str) else data)

    def restore(self, *files):
        for file in files:
            self.write(file, self.read(file))

    def run(self, *argv, data=None, allowed=(0,), seconds=12):
        mounts = ["--ro-bind", "/usr", "/usr", "--ro-bind", "/etc/alternatives", "/etc/alternatives",
                  "--bind", str(self.path), "/work", "--dev", "/dev", "--tmpfs", "/tmp"]
        for name in ("bin", "lib", "lib64"):
            root = Path("/") / name
            if root.is_symlink():
                mounts += ["--symlink", os.readlink(root), str(root)]
            elif root.exists():
                mounts += ["--ro-bind", str(root), str(root)]
        if self.pin["repo"] == "bakpakin/Fennel":
            lua = shutil.which("lua")
            if not lua:
                raise ValueError("the upstream Fennel build requires Lua")
            mounts += ["--ro-bind", str(Path(lua).resolve()), "/tool/lua"]
        result = invoke(mounts, [str(a) for a in argv], cwd="/work",
                        stdin=b"" if data is None else json.dumps(data).encode(), seconds=seconds,
                        env={"HOME": "/tmp", "GIT_CONFIG_NOSYSTEM": "1", "PYTHONDONTWRITEBYTECODE": "1"})
        status, stdout, stderr, _ = result
        if status not in allowed:
            raise ValueError(f"{argv}: unexpected exit {status}, {stderr.decode(errors='replace')[-1000:]}")
        return {"exit": status, "stdout": stdout.decode(errors="strict"), "stderr": stderr.decode(errors="strict")}

    def record(self, name, source, spec, programs, workload, observed, **proof):
        return {"id": name, "language": self.pin["language"], "split": self.pin["split"], "specification": spec,
                "programs": programs, "workload": workload, "observed": observed,
                "provenance": {**self.pin, "program_path": source, "program_sha256": sha(self.read(source)),
                               "license_sha256": sha(self.read(self.pin["notice"]))}, "proof": proof}


def make_cases(world, name):
    args = ("/usr/bin/make", "--no-print-directory", "-j1")
    if name == "fennel":
        closure = subprocess.check_output([*world.source, "ls-tree", "-r", "--name-only", world.pin["commit"]],
                                          text=True, timeout=20).splitlines()
        files = [p for p in closure if p.startswith(("src/", "bootstrap/"))]
        world.restore("Makefile", *files)
        build = world.run(*args, "LUA=/tool/lua", "fennel")
        executable = world.path / "fennel"
        identity = world.run("./fennel", "--version")
        up_to_date = world.run(*args, "-q", "LUA=/tool/lua", "fennel")
        os.utime(executable, (946684800, 946684800))
        stale = world.run(*args, "-q", "LUA=/tool/lua", "fennel", allowed=(1,))
        assert executable.stat().st_mode & 0o111 and "Fennel" in identity["stdout"]
        return [world.record(
            "make/fennel/invalidation", "Makefile",
            "A recipe runs after its required source files are ready. A target becomes stale when a normal prerequisite has a newer mtime. Query mode reports whether a recipe is needed without executing it.",
            {"Makefile": world.text("Makefile")}, ["make LUA=/tool/lua fennel", "./fennel --version",
                                                   "make -q LUA=/tool/lua fennel", "make the executable older than its prerequisites",
                                                   "make -q LUA=/tool/lua fennel"],
            {"recipe_commands": build["stdout"].splitlines(),
             "fresh_query_exit": up_to_date["exit"], "stale_query_exit": stale["exit"], "executable": True},
            executable_version=identity["stdout"].strip(), executable_sha256=sha(executable.read_bytes()),
            native="GNU Make and Lua",
        )]

    cases = []
    source = "tests/scripts/features/targetvars"
    makefile = world.text(source).split("run_make_test('", 1)[1].split("\n',", 1)[0] + "\n"
    world.write("case.mk", makefile)
    first = world.run(*args, "-f", "case.mk", "one", "two", "FOO=1", "BAR=2")
    inherited = world.run(*args, "-f", "case.mk", "seven")
    assert first["stdout"] == "one 2\n1 2\n" and inherited["stdout"] == "eight: seven eight\nseven: seven seven\n"
    cases.append(world.record(
        "make/gnu/target-scope", source,
        "An override target-specific assignment takes priority over a command-line variable. Target-specific variables flow to prerequisites, and a prerequisite can override an inherited value locally.",
        {"case.mk": makefile}, [["one", "two", "FOO=1", "BAR=2"], ["seven"]], [first, inherited],
        source_assertion="GNU Make targetvars tests 2 and 4",
    ))
    source = "tests/scripts/features/order_only"
    makefile = world.text(source).split("run_make_test(q!", 1)[1].split("!,", 1)[0]
    world.write("case.mk", makefile)
    first = world.run(*args, "-f", "case.mk")
    mtimes = {name: (world.path / name).stat().st_mtime_ns for name in ("foo", "bar")}
    second = world.run(*args, "-f", "case.mk")
    unchanged = all((world.path / name).stat().st_mtime_ns == stamp for name, stamp in mtimes.items())
    assert first["stdout"] == "touch bar\ntouch baz\n$^ = bar\n$| = baz\ntouch foo\n"
    assert second["stdout"] == "touch baz\n" and unchanged
    cases.append(world.record(
        "make/gnu/order-only", source,
        "Order-only prerequisites run before the recipe but do not invalidate the target. $^ lists normal prerequisite names and $| lists order-only names.",
        {"case.mk": makefile}, ["make -f case.mk", "make -f case.mk again without cleanup"],
        {"first": first, "second": second, "committed_files": ["bar", "baz", "foo"], "regular_mtimes_unchanged": unchanged},
        source_assertion="GNU Make order_only tests 1 and 2",
    ))
    source = "tests/scripts/features/errors"
    makefile = world.text(source).split("run_make_test(qq!", 1)[1].split("!,", 1)[0].replace(r"\t", "\t")
    world.write("case.mk", makefile)
    ignores = world.run(*args, "-f", "case.mk", "one")
    rejects = world.run(*args, "-f", "case.mk", "two", allowed=(2,))
    assert "(ignored)" in ignores["stderr"] and "exit 0" in ignores["stdout"] and "exit 0" not in rejects["stdout"]
    cases.append(world.record(
        "make/gnu/recipe-errors", source,
        "A line prefixed by '-' ignores a failing exit and continues its recipe. An unprefixed failure stops that recipe and makes GNU Make return exit status 2.",
        {"case.mk": makefile}, [["one"], ["two"]], [ignores, rejects],
        source_assertion="GNU Make errors test 0; same checked-in fixture also exercised without -i",
    ))
    return cases


def vim_cases(world, name):
    source = f"plugin/{name}.vim"
    world.restore(source)
    readme = world.text("README.markdown").splitlines()
    if name == "commentary":
        cases = [
            ("toggle-line", readme[0], ["gcc", "gcc"], ["// " + readme[0], readme[0]],
             "gcc toggles a comment on the current line using the buffer-local commentstring."),
            ("prefix-width", readme[2], ["gcc", "gcc"], ["// " + readme[2], readme[2]],
             "A fixed comment prefix is inserted once per line and then removed without changing the original bytes."),
        ]
    else:
        cases = [
            ("change-delimiters", readme[8].strip(), ['cs"\'', "cs'<q>"], [readme[12].strip(), readme[16].strip()],
             "Change-surround finds a delimiter pair around the cursor, preserves its contents, and replaces both delimiters."),
            ("add-delimiters", readme[24].strip(), ["ysiw]", "cs]{"], [readme[28].strip(), readme[33].strip()],
             "The inner-word text object limits the surrounded range. An opening brace requests spaces inside the new delimiters."),
        ]
    rows = []
    for case, initial, keys, expected, spec in cases:
        world.write("buffer", initial + "\n")
        command = ["set nocompatible", f"source /work/{source}", "edit /work/buffer",
                   r"setlocal commentstring=//\ %s", "call cursor(1,3)", "let observed=[]"]
        for keys_now in keys:
            command += ['execute "normal ' + keys_now.replace('"', '\\"') + '"', "call add(observed,getline(1))"]
        command += ['call writefile([json_encode(observed)], "/work/observed.json")', 'qa!']
        world.write("observe.vim", "\n".join(command) + "\n")
        status = world.run("/usr/bin/vim", "-Nu", "NONE", "-i", "NONE", "-n", "-es", "-S", "/work/observe.vim")
        actual = json.loads((world.path / "observed.json").read_text())
        if actual != expected:
            raise ValueError(f"{name}/{case}: native/editor example disagreement: {actual!r}")
        rows.append(world.record(
            f"vim/{name}/{case}", source, spec, {source: world.text(source)},
            {"initial_line": initial, "cursor": [1,3], "commentstring": "// %s", "keys": keys},
            {"buffer_after_each_action": actual, "disk_file_unchanged": (world.path/"buffer").read_text() == initial+"\n"},
            native=status, upstream_input="README.markdown", input_sha256=sha(world.read("README.markdown")),
        ))
    return rows


def wasm_cases(world, name):
    world.write("observe.mjs", (HERE / "wasm_observe.mjs").read_bytes())
    if name == "wabt":
        source = "wasm2c/examples/rot13/rot13.wat"
        world.restore(source)
        world.run("/usr/bin/wat2wasm", source, "-o", "guest.wasm")
        inputs = ["foo", "bar"]
        interpreter = world.run("/usr/bin/node", "--disable-wasm-trap-handler", "observe.mjs", "rot13", "guest.wasm", data=inputs)
        calls = json.loads(interpreter["stdout"])
        assert [bytes.fromhex(v["bytes_hex"]) for v in calls if v["operation"] == "buf_done"] == [b"sbb", b"one"]
        return [world.record(
            "wasm/wabt/host-memory", source,
            "An imported WebAssembly.Memory is shared by the host callbacks and the guest. load8_u zero-extends the byte; store8 writes its low 8 bits. The host fill callback determines the processed range; completion observes the same memory after the loop.",
            {source: world.text(source)}, {"argv_from_upstream_demo": inputs}, calls,
            wasm_sha256=sha((world.path/"guest.wasm").read_bytes()),
            source_assertion="wasm2c/examples/rot13/main.c usage example",
        )]
    source = "test/core/memory_trap.wast"
    original = world.text(source)
    program = original.split("\n(module", 1)[0]
    world.write("segment.wast", program)
    world.run("/usr/bin/wast2json", "segment.wast", "-o", "tests.json")
    conformance = world.run("/usr/bin/spectest-interp", "tests.json")
    interpreter = world.run("/usr/bin/node", "--disable-wasm-trap-handler", "observe.mjs", "spec", "tests.json")
    declarations = json.loads((world.path/"tests.json").read_text())["commands"]
    observed = json.loads(interpreter["stdout"])
    assertions = [entry for entry in declarations if entry["type"] != "module"]
    gold = {item["line"]: item for item in assertions}
    for actual in observed:
        expectation = gold[actual["line"]]
        if "trap" in actual:
            assert expectation["type"] == "assert_trap" and "out of bounds" in actual["trap"]
        else:
            assert expectation["type"] == "assert_return"
            assert actual["result"] == [
                (int(item["value"]) + (1 << 31)) % (1 << 32) - (1 << 31)
                for item in expectation.get("expected", [])
            ]
    assert len(gold) == len(observed) and any("trap" in case for case in observed)
    module = program.split("(assert_return", 1)[0]
    return [world.record(
        "wasm/spec/memory-trap", source,
        "Linear WebAssembly memory is addressed in bytes. A four-byte access whose last byte falls outside the current page traps; memory.grow reports failure as i32 -1 for a limit breach.",
        {"memory.wat": module},
        {"operations": [{k: entry[k] for k in ("field", "invoked")} for entry in observed]},
        [{**{k: row[k] for k in ("field", "invoked")},
          **({"trap": "memory_out_of_bounds"} if "trap" in row else {"result": row["result"]})} for row in observed],
        conformance=conformance, source_lines=[1, len(program.splitlines())],
        native_traps=[row for row in observed if "trap" in row],
        wasm_sha256=sha((world.path/"tests.0.wasm").read_bytes()),
    )]


def dot_cases(world, name):
    paths = (["doc/dotguide/compound.dot", "doc/dotguide/clust2.dot"] if name == "graphviz" else
             ["examples/dot/JSP.dot", "examples/dot/genetic.dot"])
    rows = []
    for path in paths:
        world.restore(path)
        outcome = world.run("/usr/bin/dot", "-Tdot_json", path)
        graph = json.loads(outcome["stdout"])
        objects = graph["objects"]
        names = {node["_gvid"]: node["name"] for node in objects}
        clusters = {node["name"]: sorted(names[key] for key in node["nodes"]) for node in objects if "nodes" in node}
        nodes = {node["name"]: {key: node[key] for key in ("label", "shape", "style", "color") if key in node}
                 for node in objects if "nodes" not in node}
        edges = [{"tail": names[edge["tail"]], "head": names[edge["head"]],
                  **{key: edge[key] for key in ("dir", "label", "lhead", "ltail") if key in edge}}
                 for edge in graph["edges"]]
        if not clusters or not edges:
            raise ValueError(f"source graph lacks the intended subgraph and edge structures: {path}")
        value = {"directed": graph["directed"], "strict": graph["strict"], "subgraph_members": clusters,
                 "nodes": nodes, "edges": sorted(edges, key=lambda edge: json.dumps(edge, sort_keys=True))}
        rows.append(world.record(
            f"dot/{name}/{Path(path).stem}", path,
            "DOT expands edge statements into concrete endpoints, applies scoped node and edge defaults, and attaches lhead and ltail as cluster routing attributes. Emit nodes, semantic edge attributes, and subgraph membership without layout coordinates.",
            {path: world.text(path)}, ["dot", "-Tdot_json", path], value,
            native_stdout_sha256=sha(outcome["stdout"].encode()), native_stderr=outcome["stderr"],
        ))
    return rows


FAMILIES = {"gnu-make": make_cases, "vimscript": vim_cases, "webassembly": wasm_cases, "dot": dot_cases}


RESPONSE_SHAPES = {
    "make/fennel/invalidation": "Return an object with recipe_commands (ordered lines), fresh_query_exit, stale_query_exit, and executable (Boolean).",
    "make/gnu/target-scope": "Return an array of invocation results, each with exit, stdout, stderr. Include terminating newlines.",
    "make/gnu/order-only": "Return first and second invocation objects with exit, stdout, stderr, plus committed_files and regular_mtimes_unchanged.",
    "make/gnu/recipe-errors": "Return an array of the two invocation results with exit, stdout, stderr. The makefile is named case.mk.",
    "wasm/wabt/host-memory": "Return the ordered callbacks. A fill_buf has operation, offset, limit, bytes. A buf_done has operation, offset, size, bytes_hex.",
    "wasm/spec/memory-trap": "Return one item per invocation with field, invoked, and either result (array of signed i32 results) or trap (memory_out_of_bounds).",
}
VIM_RESPONSE = "Return buffer_after_each_action (ordered lines) and disk_file_unchanged (Boolean)."
DOT_RESPONSE = (
    "Return directed, strict, subgraph_members (name to sorted node names), nodes (name to label, shape, style and color when present), "
    "and edges. Each edge has tail and head node names and dir, label, lhead and ltail when present. "
    "Sort edges by their JSON object with sorted keys."
)


def learner(row, include_answer):
    shape = RESPONSE_SHAPES.get(row["id"])
    if shape is None:
        shape = VIM_RESPONSE if row["language"] == "vimscript" else DOT_RESPONSE
    return {"id": row["id"], "language": row["language"], "split": row["split"], "provenance": row["provenance"],
            "messages": [
                {"role":"user", "content": row["specification"] + "\n\nPrograms:\n" +
                 json.dumps(row["programs"], ensure_ascii=False) + "\n\nInvocation or actions:\n" +
                 json.dumps(row["workload"], ensure_ascii=False) + "\n\n" + shape + " Return only JSON."},
                *([{"role":"assistant", "content": json.dumps(row["observed"], ensure_ascii=False)}] if include_answer else []),
            ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"runs/operational-semantics-farm")
    parser.add_argument("--cache", type=Path, default=ROOT/"runs/operational-semantics-cache")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    by_split = {"train": [], "blind": []}
    failures = {}
    for name, pin in PINS.items():
        try:
            git = checkout(args.cache, name, pin)
            def capture():
                with tempfile.TemporaryDirectory(prefix="lm-native-support-") as tmp:
                    return FAMILIES[pin["language"]](World(Path(tmp), git, pin), name)
            rows = capture()
            if rows != capture():
                raise ValueError(f"{name}: native outcomes changed on an independent replay")
            for row in rows:
                by_split[pin["split"]].append(row)
                atomic(args.out/"rows"/(row["id"].replace("/", "__")+".json"), json.dumps(row, indent=2, ensure_ascii=False)+"\n")
            print(name, len(rows), flush=True)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, AssertionError) as error:
            failures[name] = str(error) or type(error).__name__
    for split, rows in by_split.items():
        atomic(args.out/f"{split}.jsonl", "".join(json.dumps(learner(row, split == "train"), ensure_ascii=False)+"\n" for row in rows))
    train = {r["provenance"]["repo"] for r in by_split["train"]}
    blind = {r["provenance"]["repo"] for r in by_split["blind"]}
    assert train.isdisjoint(blind)
    assert {r["provenance"]["program_sha256"] for r in by_split["train"]}.isdisjoint(
        r["provenance"]["program_sha256"] for r in by_split["blind"])
    report = {"counts": {split: dict(Counter(r["language"] for r in rows)) for split, rows in by_split.items()},
              "lineages": {split: sorted({r["provenance"]["repo"] for r in rows}) for split, rows in by_split.items()},
              "native_cases": [r["id"] for rows in by_split.values() for r in rows], "failures": failures}
    atomic(args.out/"audit.json", json.dumps(report,indent=2)+"\n")
    print(json.dumps(report), flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
