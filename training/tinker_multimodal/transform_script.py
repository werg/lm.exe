"""Isolated target-language runtime closures for interpreted repository artifacts."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import re
import shutil
import subprocess


@dataclass(frozen=True)
class ScriptTarget:
    mounts: tuple[str, ...]
    argv: tuple[str, ...]
    tree: Path


def shared_objects(paths):
    # ldd sees only binaries from the trusted installed runtime.
    output = subprocess.check_output(["ldd", *map(str, paths)], text=True, stderr=subprocess.STDOUT)
    if "not found" in output:
        raise ValueError("unresolved shared library in the target runtime")
    return set(re.findall(r"^\s*(?:[^\s]+ => )?(/[^\s]+)\s+\(0x", output, re.MULTILINE))


@lru_cache(maxsize=3)
def runtime(language):
    if language == "ruby":
        binary = Path(shutil.which("ruby") or "/usr/bin/ruby").resolve(strict=True)
        if not binary.is_relative_to("/nix/store"):
            raise ValueError("Ruby target requires an installed Nix runtime closure")
        store_root = binary.parents[1]
        paths = subprocess.check_output(["nix-store", "-qR", str(store_root)], text=True).splitlines()
        if not all(Path(p).parent == Path("/nix/store") for p in paths):
            raise ValueError("invalid Ruby closure")
        args = [str(binary)]
    elif language == "python":
        binary = Path("/usr/bin/python3")
        lib = Path(subprocess.check_output([str(binary), "-IS", "-c",
                                            "import sysconfig;print(sysconfig.get_path('stdlib'))"], text=True).strip())
        paths = [str(binary), str(lib), *sorted(shared_objects([binary, *sorted((lib / "lib-dynload").glob("*.so"))]))]
        # -S disables site packages. Script path injection is needed for local modules.
        args = [str(binary), "-BS"]
    elif language == "javascript":
        binary = Path("/usr/bin/node")
        paths = [str(binary), *sorted(shared_objects([binary]))]
        # Debian externalizes some Node builtins into these individually packaged files.
        for name in ("cjs-module-lexer/dist/lexer.js", "cjs-module-lexer/lexer.js",
                     "undici/undici-fetch.js", "acorn/dist/acorn.js", "acorn-walk/dist/walk.js",
                     "minimatch/dist/cjs/index.bundle.js"):
            path = Path("/usr/share/nodejs") / name
            if path.is_file():
                paths.append(str(path))
        args = [str(binary), "--max-old-space-size=128"]
    else:
        raise ValueError(f"unknown script target language: {language}")
    mounts = []
    for path in paths:
        mounts.extend(["--ro-bind", path, path])
    return tuple(mounts), tuple(args)


def prepare(root, contract):
    language = contract["language"]
    suffixes = {"python": {".py"}, "javascript": {".js", ".cjs", ".mjs"}, "ruby": {".rb"}}
    if contract["build_cmd"] or Path(contract["entry"]).suffix not in suffixes[language]:
        raise ValueError("script CLI requires an empty build recipe and a target-language entry")
    mounts, argv = runtime(language)
    return ScriptTarget((*mounts, "--ro-bind", os.fspath(root), "/target"),
                        (*argv, "/target/" + contract["entry"]), root)
