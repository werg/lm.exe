"""Compiled upstream program closures and independent CLI fixtures."""
import base64
from pathlib import PurePosixPath
import zlib


GO_TARGET = {"language": "go", "entry": "main.go",
             "build_cmd": ["/tool/go/bin/go", "build", "-trimpath", "-o", "/out/program", "."],
             "run_interface": {"kind": "cli", "exports": ["program"]}}


def native_workloads(name, paths, read):
    def fixture(path, args=(), *, use_file=False, deflate=False):
        data = read(path)
        case = {"argv": list(args), "lineage": [path], "required_exit": 0}
        if deflate:
            encoder = zlib.compressobj(wbits=-15)
            data = encoder.compress(data) + encoder.flush()
            case["fixture_encoding"] = "raw-deflate"
        encoded = base64.b64encode(data).decode()
        if use_file:
            basename = PurePosixPath(path).name
            case["files"] = {basename: encoded}
            case["argv"].append(basename)
        else:
            case["stdin"] = encoded
        return case

    def compiled(files, *flags):
        return {"files": sorted(files), "build_cmd": ["/usr/bin/cc", "-static", "-O1", *flags, "-o", "/out/program"]}

    if name == "libyaml":
        units = sorted(p for p in paths if p.startswith("src/") and p.endswith(".c"))
        entry = "tests/run-parser-test-suite.c"
        recipe = compiled([*units, "src/yaml_private.h", "include/yaml.h", entry],
                          "-Isrc", "-Iinclude", '-DYAML_VERSION_STRING="0.2.7"',
                          "-DYAML_VERSION_MAJOR=0", "-DYAML_VERSION_MINOR=2", "-DYAML_VERSION_PATCH=7",
                          *units, entry)
        cases = [fixture("examples/" + p + ".yaml", args, use_file=file) for p, args, file in [
            ("anchors", (), False), ("array", ("--flow", "keep"), True),
            ("global-tag", (), False), ("strings", ("--flow", "on"), True),
            ("numbers", ("--flow", "off"), False), ("yaml-version", (), True)]]
        yield entry, recipe, "Parse YAML and emit the upstream parser test suite event stream.", cases

    if name == "zlib":
        directory = "contrib/puff/"
        entry = directory + "pufftest.c"
        impl = directory + "puff.c"
        recipe = compiled([entry, impl, directory + "puff.h"], entry, impl)
        cases = [fixture(directory + "zeros.raw"), fixture("README", ["-w"], deflate=True),
                 fixture("LICENSE", ["-w"], deflate=True, use_file=True),
                 fixture("FAQ", deflate=True), fixture("INDEX", ["-w"], deflate=True)]
        yield entry, recipe, "Implement puff on valid raw DEFLATE streams, accepting stdin or a filename, reporting byte counts and writing decoded bytes with -w.", cases

    if name == "lua":
        entry = "lua.c"
        units = sorted(p for p in paths if "/" not in p and p.endswith(".c") and p not in {"onelua.c", "ltests.c"})
        headers = [p for p in paths if "/" not in p and p.endswith(".h")]
        recipe = compiled([*units, *headers], *units, "-lm")
        cases = [fixture("testes/" + p + ".lua", use_file=True) for p in ("goto", "utf8", "vararg", "closure")]
        yield entry, recipe, "Execute Lua source files with the upstream VM, libraries, and CLI.", cases
