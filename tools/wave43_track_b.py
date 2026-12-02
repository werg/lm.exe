#!/usr/bin/env python3
"""Track 43B — Ninja Real Incremental Builds on Pinned Upstream OSS C/C++ Projects.

Harvests 36 real 3-phase incremental build tasks (28 train across 9 C OSS repos +
8 eval across 4 strictly disjoint C/C++ OSS repos):
  Phase 1: Cold `ninja` build compiling real upstream targets + running upstream unit tests.
  Phase 2: Real edit (leaf `.c`/`.cpp`, selective `.h`/`.hpp` via `-MMD -MF` depfiles,
           generated header input/script, `restat = 1` no-cascade generator, or `build.ninja`
           per-target flag change) + incremental `ninja -d explain` rebuild.
  Phase 3: No-op `ninja` rebuild proving `ninja: no work to do.` (0 targets rebuilt) +
           upstream unit tests passing on the rebuilt binaries.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any

from wave43_common import (
    SCHEMA_NAME,
    TRACK_43B,
    WAVE_NAME,
    base_env,
    decode_json_gz_b64,
    encode_json_gz_b64,
    ensure_repo_cloned,
    extract_json_block,
    format_json_gold,
)

VERIFIER_KIND_43B = "wave43_ninja_incremental"

SYSTEM_PROMPT_43B = (
    "You are a precise C/C++ build-graph and Ninja incremental-build engineer. "
    "Carefully read the verbatim `build.ninja` dependency graph (rules, `depfile`/`deps = gcc`, "
    "`restat = 1` generators, per-target overrides), the real upstream OSS C/C++ header `#include` "
    "graph, the cold Phase-1 build targets, and the exact Phase-2 source/header/generator/build-rule "
    "edit. Predict the EXACT set of targets rebuilt in Phase 2 (`ninja -d explain`), sample targets "
    "that MUST NOT rebuild (skipped), the Phase-3 no-op rebuild result (`ninja: no work to do.`, "
    "0 targets rebuilt), and the rebuilt test binary execution result. "
    "Return ONLY a single JSON object inside a ```json ... ``` code block with keys: "
    "`phase1_cold_target_count`, `phase2_rebuilt_targets`, `phase2_skipped_targets_sample`, "
    "`phase3_noop_rebuilt_count`, `phase3_noop_message`, `test_exit_code`, `test_output_contains`."
)

_NINJA_STEP_RE = re.compile(r"^\[\d+/\d+\]\s+(?:CC|CXX|AR|LINK|GEN)\s+(.+?)\s*$")


def _parse_ninja_rebuilt_targets(stdout: str) -> list[str]:
    targets: list[str] = []
    for line in stdout.splitlines():
        m = _NINJA_STEP_RE.match(line.strip())
        if m:
            targets.append(m.group(1).strip())
    return targets


def _parse_ninja_explain_lines(stderr: str) -> list[str]:
    return [ln.strip() for ln in stderr.splitlines() if ln.strip().startswith("ninja explain:")]


def _read_repo_files(repo_dir: Path, rel_paths: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in rel_paths:
        p = repo_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing expected upstream file: {p}")
        out[rel] = p.read_text(encoding="utf-8", errors="replace")
    return out


def _apply_edit(work_dir: Path, edit: dict[str, Any]) -> None:
    rel = str(edit["path"])
    target = work_dir / rel
    if not target.is_file():
        raise FileNotFoundError(f"Edit target not found: {rel}")
    old_txt = target.read_text(encoding="utf-8", errors="replace")
    mode = str(edit.get("mode") or "replace")
    if mode == "replace":
        old_s = str(edit["old"])
        new_s = str(edit["new"])
        if old_s not in old_txt:
            raise ValueError(f"Edit old snippet not found in {rel}: {old_s!r}")
        new_txt = old_txt.replace(old_s, new_s, 1)
    elif mode == "append":
        new_txt = old_txt + str(edit["append"])
    elif mode == "write":
        new_txt = str(edit["content"])
    else:
        raise ValueError(f"Unknown edit mode: {mode}")
    # Wait briefly so Linux nanosecond mtime advances strictly past Phase-1 build outputs
    # WITHOUT placing the edited file's mtime in the future (which would break Phase-3 no-op!).
    time.sleep(0.03)
    target.write_text(new_txt, encoding="utf-8")


def _materialize_ws(files: dict[str, str], work_dir: Path) -> None:
    for rel, content in files.items():
        p = work_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if content.startswith("__SYMLINK__:"):
            target = content[len("__SYMLINK__:"):]
            if p.exists() or p.is_symlink():
                p.unlink()
            os.symlink(target, p)
        else:
            p.write_text(content, encoding="utf-8")


def _run_3phase_ninja(
    files: dict[str, str],
    edit: dict[str, Any],
    test_cmd: list[str],
    *,
    test_stdin: str = "",
) -> dict[str, Any]:
    """Execute the complete 3-phase Ninja incremental build & test oracle live."""
    with tempfile.TemporaryDirectory(prefix="w43b_ninja_") as td:
        ws = Path(td)
        _materialize_ws(files, ws)
        env = base_env()

        # Phase 1: Cold build + cold test
        p1 = subprocess.run(["ninja"], cwd=str(ws), env=env, capture_output=True, text=True, timeout=60)
        if p1.returncode != 0:
            raise RuntimeError(f"Phase 1 cold ninja failed:\nSTDOUT:{p1.stdout}\nSTDERR:{p1.stderr}")
        p1_targets = _parse_ninja_rebuilt_targets(p1.stdout)
        if not p1_targets:
            raise RuntimeError(f"Phase 1 cold ninja built 0 targets:\n{p1.stdout}")

        t1 = subprocess.run(
            test_cmd, cwd=str(ws), env=env, input=test_stdin, capture_output=True, text=True, timeout=30
        )
        if t1.returncode != 0:
            raise RuntimeError(
                f"Phase 1 test failed (rc={t1.returncode}):\nSTDOUT:{t1.stdout[:300]}\nSTDERR:{t1.stderr[:300]}"
            )

        # Phase 2: Real edit + incremental `ninja -d explain`
        _apply_edit(ws, edit)
        p2 = subprocess.run(
            ["ninja", "-d", "explain"], cwd=str(ws), env=env, capture_output=True, text=True, timeout=60
        )
        if p2.returncode != 0:
            raise RuntimeError(f"Phase 2 incremental ninja failed:\nSTDOUT:{p2.stdout}\nSTDERR:{p2.stderr}")
        p2_targets = _parse_ninja_rebuilt_targets(p2.stdout)
        p2_explains = _parse_ninja_explain_lines(p2.stderr)

        # Phase 3: No-op rebuild + rebuilt unit test
        p3 = subprocess.run(["ninja"], cwd=str(ws), env=env, capture_output=True, text=True, timeout=30)
        if p3.returncode != 0:
            raise RuntimeError(f"Phase 3 no-op ninja failed:\nSTDOUT:{p3.stdout}\nSTDERR:{p3.stderr}")
        p3_targets = _parse_ninja_rebuilt_targets(p3.stdout)
        p3_msg = p3.stdout.strip()

        t2 = subprocess.run(
            test_cmd, cwd=str(ws), env=env, input=test_stdin, capture_output=True, text=True, timeout=30
        )
        if t2.returncode != 0:
            raise RuntimeError(
                f"Phase 3 test failed (rc={t2.returncode}):\nSTDOUT:{t2.stdout[:300]}\nSTDERR:{t2.stderr[:300]}"
            )

        skipped_all = sorted(set(p1_targets) - set(p2_targets))
        return {
            "phase1_cold_targets": p1_targets,
            "phase1_cold_target_count": len(p1_targets),
            "phase2_rebuilt_targets": p2_targets,
            "phase2_skipped_targets": skipped_all,
            "phase2_explain_lines": p2_explains[:20],
            "phase3_noop_rebuilt_count": len(p3_targets),
            "phase3_noop_message": p3_msg,
            "test_exit_code": int(t2.returncode),
            "test_stdout": (t2.stdout or "").strip(),
            "test_stderr": (t2.stderr or "").strip(),
        }


# ---------------------------------------------------------------------------
# Reusable Ninja Build Graph Builder
# ---------------------------------------------------------------------------


def _gen_header_script() -> str:
    return (
        "#!/usr/bin/env python3\n"
        "import pathlib, sys\n"
        "src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])\n"
        "val = src.read_text(encoding='utf-8').strip()\n"
        "content = f'/* Generated from {src.name} */\\n#ifndef W43_GEN_TAG\\n#define W43_GEN_TAG \"{val}\"\\n#endif\\n'\n"
        "dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "if dst.exists() and dst.read_text(encoding='utf-8') == content:\n"
        "    sys.exit(0)  # restat-friendly: preserve mtime when bytes are identical\n"
        "dst.write_text(content, encoding='utf-8')\n"
    )


def _ninja_rules_header(*, cc: str = "gcc", cxx: str = "g++", cflags: str = "-O1 -Wall", cxxflags: str = "-O1 -std=c++17") -> str:
    return (
        f"cc = {cc}\n"
        f"cxx = {cxx}\n"
        f"cflags = {cflags}\n"
        f"cxxflags = {cxxflags}\n"
        "ldflags =\n\n"
        "rule cc\n"
        "  command = $cc -MMD -MF $out.d $cflags $extra_cflags -c $in -o $out\n"
        "  depfile = $out.d\n"
        "  deps = gcc\n"
        "  description = CC $out\n\n"
        "rule cxx\n"
        "  command = $cxx -MMD -MF $out.d $cxxflags $extra_cxxflags -c $in -o $out\n"
        "  depfile = $out.d\n"
        "  deps = gcc\n"
        "  description = CXX $out\n\n"
        "rule ar\n"
        "  command = rm -f $out && ar rcs $out $in\n"
        "  description = AR $out\n\n"
        "rule link_c\n"
        "  command = $cc $in $ldflags $libs -o $out\n"
        "  description = LINK $out\n\n"
        "rule link_cxx\n"
        "  command = $cxx $in $ldflags $libs -o $out\n"
        "  description = LINK $out\n\n"
        "rule gen_hdr\n"
        "  command = python3 $script $in $out\n"
        "  restat = 1\n"
        "  description = GEN $out\n\n"
    )


# ---------------------------------------------------------------------------
# 13 Real Pinned C/C++ OSS Project Definitions (9 Train + 4 Eval)
# ---------------------------------------------------------------------------


def _prep_lua(repo_dir: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    c_srcs = sorted(
        p.name
        for p in repo_dir.glob("*.c")
        if p.name not in ("luac.c", "onelua.c", "ltests.c")
    )
    h_srcs = sorted(p.name for p in repo_dir.glob("*.h"))
    files = _read_repo_files(repo_dir, c_srcs + h_srcs)
    lib_srcs = [f for f in c_srcs if f != "lua.c"]
    files["gen/gen_header.py"] = _gen_header_script()
    files["gen/version.in"] = "lua-w43-v1"
    files["version_info.c"] = (
        '#include <stdio.h>\n#include "gen/build_tag.h"\n'
        'int main(void) { printf("TAG=%s\\n", W43_GEN_TAG); return 0; }\n'
    )

    lines = [_ninja_rules_header(cflags="-O1 -I. -DLUA_USE_POSIX")]
    lines.append("build gen/build_tag.h: gen_hdr gen/version.in | gen/gen_header.py\n  script = gen/gen_header.py\n")
    lib_objs = []
    for f in lib_srcs:
        obj = f"obj/{Path(f).stem}.o"
        lib_objs.append(obj)
        extra = "  extra_cflags = -DW43_STR=1\n" if f == "lstrlib.c" else ""
        lines.append(f"build {obj}: cc {f}\n{extra}")
    lines.append("build obj/lua.o: cc lua.c\n")
    lines.append("build obj/version_info.o: cc version_info.c | gen/build_tag.h\n")
    lines.append(f"build liblua.a: ar {' '.join(lib_objs)}\n")
    lines.append("build bin/lua: link_c obj/lua.o liblua.a\n  libs = -lm -ldl\n")
    lines.append("build bin/version_info: link_c obj/version_info.o\n")
    lines.append("default bin/lua bin/version_info\n")
    files["build.ninja"] = "\n".join(lines)

    test_lua = ["./bin/lua", "-e", "assert(math.abs(-42)==42 and string.upper('w43')=='W43'); print('LUA_OK')"]
    tasks = [
        {
            "suffix": "leaf_lmathlib",
            "edit_kind": "leaf_c",
            "edit": {
                "path": "lmathlib.c",
                "mode": "append",
                "append": "\n/* wave43 leaf edit in lmathlib.c */\nstatic int w43_math_touch(void) { return 43; }\n",
            },
            "test_cmd": test_lua,
            "test_contains": ["LUA_OK"],
            "desc": "Edit leaf math library implementation `lmathlib.c` (only `obj/lmathlib.o`, `liblua.a`, `bin/lua` should rebuild).",
        },
        {
            "suffix": "header_llex",
            "edit_kind": "selective_header",
            "edit": {
                "path": "llex.h",
                "mode": "append",
                "append": "\n/* wave43 selective header edit in llex.h */\n#define W43_LLEX_REV 2\n",
            },
            "test_cmd": test_lua,
            "test_contains": ["LUA_OK"],
            "desc": "Edit selective internal header `llex.h` (only `.o` units whose `.d` depfile includes `llex.h`, plus `liblua.a` and `bin/lua`, should rebuild).",
        },
        {
            "suffix": "gen_header_version",
            "edit_kind": "generated_header",
            "edit": {"path": "gen/version.in", "mode": "write", "content": "lua-w43-v2\n"},
            "test_cmd": ["./bin/version_info"],
            "test_contains": ["TAG=lua-w43-v2"],
            "desc": "Edit generator input `gen/version.in` driving `gen/build_tag.h` (only generator, `obj/version_info.o`, and `bin/version_info` should rebuild; `liblua.a` and `bin/lua` stay untouched).",
        },
        {
            "suffix": "rule_cflag_lstrlib",
            "edit_kind": "build_rule_flag",
            "edit": {
                "path": "build.ninja",
                "mode": "replace",
                "old": "  extra_cflags = -DW43_STR=1",
                "new": "  extra_cflags = -DW43_STR=2",
            },
            "test_cmd": test_lua,
            "test_contains": ["LUA_OK"],
            "desc": "Modify per-target `extra_cflags` on `obj/lstrlib.o` in `build.ninja` (Ninja `.ninja_log` command invalidation rebuilds only `obj/lstrlib.o`, `liblua.a`, `bin/lua`).",
        },
    ]
    return files, tasks


def _prep_blake3(repo_dir: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    srcs = ["c/blake3.c", "c/blake3_dispatch.c", "c/blake3_portable.c", "c/blake3.h", "c/blake3_impl.h"]
    files = _read_repo_files(repo_dir, srcs)
    files["gen/gen_header.py"] = _gen_header_script()
    files["gen/vectors.in"] = "blake3-vec-v1"
    files["blake3_test.c"] = (
        '#include <stdio.h>\n#include <string.h>\n#include "c/blake3.h"\n#include "gen/vectors_tag.h"\n'
        'int main(void) {\n'
        '  blake3_hasher h; uint8_t out[BLAKE3_OUT_LEN]; char hex[65];\n'
        '  blake3_hasher_init(&h); blake3_hasher_update(&h, "", 0); blake3_hasher_finalize(&h, out, BLAKE3_OUT_LEN);\n'
        '  for (int i = 0; i < 32; i++) sprintf(hex + 2*i, "%02x", out[i]);\n'
        '  hex[64] = 0;\n'
        '  if (strcmp(hex, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262") != 0) return 1;\n'
        '  printf("BLAKE3_OK %s %s\\n", W43_GEN_TAG, hex);\n'
        '  return 0;\n'
        '}\n'
    )
    files["blake3_ver.c"] = (
        '#include <stdio.h>\n#include "c/blake3.h"\n'
        'int main(void) { printf("VER=%s\\n", blake3_version()); return 0; }\n'
    )
    flags = "-O1 -Ic -DBLAKE3_NO_SSE2 -DBLAKE3_NO_SSE41 -DBLAKE3_NO_AVX2 -DBLAKE3_NO_AVX512"
    lines = [
        _ninja_rules_header(cflags=flags),
        "build gen/vectors_tag.h: gen_hdr gen/vectors.in | gen/gen_header.py\n  script = gen/gen_header.py\n",
        "build obj/blake3.o: cc c/blake3.c\n",
        "build obj/blake3_dispatch.o: cc c/blake3_dispatch.c\n",
        "build obj/blake3_portable.o: cc c/blake3_portable.c\n",
        "build libblake3.a: ar obj/blake3.o obj/blake3_dispatch.o obj/blake3_portable.o\n",
        "build obj/blake3_test.o: cc blake3_test.c | gen/vectors_tag.h\n",
        "build obj/blake3_ver.o: cc blake3_ver.c\n",
        "build bin/blake3_test: link_c obj/blake3_test.o libblake3.a\n",
        "build bin/blake3_ver: link_c obj/blake3_ver.o libblake3.a\n",
        "default bin/blake3_test bin/blake3_ver\n",
    ]
    files["build.ninja"] = "\n".join(lines)

    tasks = [
        {
            "suffix": "leaf_portable",
            "edit_kind": "leaf_c",
            "edit": {
                "path": "c/blake3_portable.c",
                "mode": "append",
                "append": "\n/* wave43 leaf edit */\nstatic int w43_b3_leaf(void) { return 1; }\n",
            },
            "test_cmd": ["./bin/blake3_test"],
            "test_contains": ["BLAKE3_OK", "af1349b9f5f9a1a6"],
            "desc": "Edit leaf `c/blake3_portable.c` (rebuilds only `obj/blake3_portable.o`, `libblake3.a`, and both linked binaries; skips `obj/blake3.o`, `obj/blake3_dispatch.o`, `obj/blake3_test.o`, `obj/blake3_ver.o`).",
        },
        {
            "suffix": "header_impl",
            "edit_kind": "selective_header",
            "edit": {
                "path": "c/blake3_impl.h",
                "mode": "append",
                "append": "\n#define W43_B3_IMPL_REV 2\n",
            },
            "test_cmd": ["./bin/blake3_test"],
            "test_contains": ["BLAKE3_OK"],
            "desc": "Edit internal header `c/blake3_impl.h` (rebuilds library `.o` files via `.d` depfiles + `libblake3.a` + binaries, while skipping `obj/blake3_test.o` and `obj/blake3_ver.o`).",
        },
        {
            "suffix": "gen_vectors_tag",
            "edit_kind": "generated_header",
            "edit": {"path": "gen/vectors.in", "mode": "write", "content": "blake3-vec-v2\n"},
            "test_cmd": ["./bin/blake3_test"],
            "test_contains": ["BLAKE3_OK blake3-vec-v2"],
            "desc": "Edit generator input `gen/vectors.in` (rebuilds only `gen/vectors_tag.h`, `obj/blake3_test.o`, and `bin/blake3_test`).",
        },
    ]
    return files, tasks


def _prep_cmark(repo_dir: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    src_dir = repo_dir / "src"
    c_files = sorted(f"src/{p.name}" for p in src_dir.glob("*.c"))
    h_files = sorted(f"src/{p.name}" for p in src_dir.glob("*.h"))
    inc_files = sorted(f"src/{p.name}" for p in src_dir.glob("*.inc"))
    files = _read_repo_files(repo_dir, c_files + h_files + inc_files)
    files["gen/gen_header.py"] = _gen_header_script()
    files["gen/version.in"] = "0.31.1-w43"
    files["gen/cmark_export.h"] = "#ifndef CMARK_EXPORT_H\n#define CMARK_EXPORT_H\n#define CMARK_EXPORT\n#define CMARK_NO_EXPORT\n#endif\n"
    files["gen/cmark_version.h"] = (
        "#ifndef CMARK_VERSION_H\n#define CMARK_VERSION_H\n"
        "#define CMARK_VERSION ((0 << 16) | (31 << 8) | 1)\n"
        '#define CMARK_VERSION_STRING "0.31.1"\n#endif\n'
    )
    files["gen/config.h"] = "#ifndef CMARK_CONFIG_H\n#define CMARK_CONFIG_H\n#define HAVE_STDBOOL_H 1\n#endif\n"
    files["cmark_tag_tool.c"] = (
        '#include <stdio.h>\n#include "cmark.h"\n#include "gen/build_tag.h"\n'
        'int main(void) {\n'
        '  char *h = cmark_markdown_to_html("**hi**", 6, CMARK_OPT_DEFAULT);\n'
        '  printf("CMARK_OK %s %s", W43_GEN_TAG, h);\n'
        '  return 0;\n'
        '}\n'
    )

    lib_srcs = [f for f in c_files if f != "src/main.c"]
    lines = [
        _ninja_rules_header(cflags="-O1 -Isrc -Igen -I."),
        "build gen/build_tag.h: gen_hdr gen/version.in | gen/gen_header.py\n  script = gen/gen_header.py\n",
    ]
    lib_objs = []
    for f in lib_srcs:
        obj = f"obj/{Path(f).stem}.o"
        lib_objs.append(obj)
        lines.append(f"build {obj}: cc {f}\n")
    lines.append("build obj/main.o: cc src/main.c\n")
    lines.append("build obj/cmark_tag_tool.o: cc cmark_tag_tool.c | gen/build_tag.h\n")
    lines.append(f"build libcmark.a: ar {' '.join(lib_objs)}\n")
    lines.append("build bin/cmark: link_c obj/main.o libcmark.a\n")
    lines.append("build bin/cmark_tag_tool: link_c obj/cmark_tag_tool.o libcmark.a\n")
    lines.append("default bin/cmark bin/cmark_tag_tool\n")
    files["build.ninja"] = "\n".join(lines)

    tasks = [
        {
            "suffix": "leaf_html_renderer",
            "edit_kind": "leaf_c",
            "edit": {
                "path": "src/html.c",
                "mode": "append",
                "append": "\n/* wave43 leaf edit in html.c */\nstatic int w43_html_touch(void) { return 7; }\n",
            },
            "test_cmd": ["./bin/cmark"],
            "test_stdin": "# Wave43\n\n*bold*\n",
            "test_contains": ["<h1>Wave43</h1>", "<em>bold</em>"],
            "desc": "Edit leaf HTML renderer `src/html.c` (only `obj/html.o`, `libcmark.a`, and linked binaries rebuild; all other parser/renderer `.o` files are skipped).",
        },
        {
            "suffix": "header_houdini",
            "edit_kind": "selective_header",
            "edit": {
                "path": "src/houdini.h",
                "mode": "append",
                "append": "\n#define W43_HOUDINI_REV 2\n",
            },
            "test_cmd": ["./bin/cmark"],
            "test_stdin": "[a](https://example.com) & <x>\n",
            "test_contains": ["&amp;", "https://example.com"],
            "desc": "Edit selective header `src/houdini.h` (Ninja `.d` depfiles rebuild ONLY units including `houdini.h`, skipping `blocks.o`, `utf8.o`, `node.o`, `latex.o`, `man.o`).",
        },
        {
            "suffix": "gen_tag_tool",
            "edit_kind": "generated_header",
            "edit": {"path": "gen/version.in", "mode": "write", "content": "0.31.1-w43-r2\n"},
            "test_cmd": ["./bin/cmark_tag_tool"],
            "test_contains": ["CMARK_OK 0.31.1-w43-r2", "<strong>hi</strong>"],
            "desc": "Edit generator input `gen/version.in` (rebuilds only `gen/build_tag.h`, `obj/cmark_tag_tool.o`, `bin/cmark_tag_tool`; `libcmark.a` and `bin/cmark` are skipped).",
        },
        {
            "suffix": "leaf_tag_tool_only",
            "edit_kind": "leaf_c",
            "edit": {
                "path": "cmark_tag_tool.c",
                "mode": "replace",
                "old": '"CMARK_OK %s %s"',
                "new": '"CMARK_V2_OK %s %s"',
            },
            "test_cmd": ["./bin/cmark_tag_tool"],
            "test_contains": ["CMARK_V2_OK"],
            "desc": "Edit standalone consumer `cmark_tag_tool.c` (rebuilds only `obj/cmark_tag_tool.o` and `bin/cmark_tag_tool`, skipping `libcmark.a` and `bin/cmark`).",
        },
    ]
    return files, tasks


def _prep_expat(repo_dir: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    lib_dir = repo_dir / "expat" / "lib"
    lib_h = sorted(f"expat/lib/{p.name}" for p in lib_dir.glob("*.h"))
    lib_c = [
        "expat/lib/xmlparse.c",
        "expat/lib/xmltok.c",
        "expat/lib/xmlrole.c",
        "expat/lib/xmltok_impl.c",
        "expat/lib/xmltok_ns.c",
    ]
    # Also include any random_*.c/.h present in expat/lib if included by xmlparse.c
    extra_c = sorted(f"expat/lib/{p.name}" for p in lib_dir.glob("random_*.c"))
    if (lib_dir / "xcs.c").is_file():
        extra_c.append("expat/lib/xcs.c")
    ex_files = ["expat/examples/elements.c", "expat/examples/outline.c"]
    files = _read_repo_files(repo_dir, sorted(set(lib_c + extra_c + lib_h + ex_files)))

    files["gen/gen_header.py"] = _gen_header_script()
    files["gen/config.in"] = "expat-cfg-v1"
    files["gen/expat_config.h"] = (
        "#ifndef EXPAT_CONFIG_H\n#define EXPAT_CONFIG_H\n"
        "#define BYTEORDER 1234\n"
        "#define HAVE_MEMMOVE 1\n"
        "#define HAVE_STDINT_H 1\n"
        "#define HAVE_STDLIB_H 1\n"
        "#define HAVE_STRING_H 1\n"
        "#define HAVE_UNISTD_H 1\n"
        "#define XML_CONTEXT_BYTES 1024\n"
        "#define XML_NS 1\n"
        "#define XML_DTD 1\n"
        "#define XML_GE 1\n"
        "#define XML_DEV_URANDOM 1\n"
        '#include "build_tag.h"\n'
        "#endif\n"
    )
    compile_lib_c = ["expat/lib/xmlparse.c", "expat/lib/xmltok.c", "expat/lib/xmlrole.c"]
    if "expat/lib/xcs.c" in files:
        compile_lib_c.append("expat/lib/xcs.c")
    if "expat/lib/random_dev_urandom.c" in files:
        compile_lib_c.append("expat/lib/random_dev_urandom.c")

    lines = [
        _ninja_rules_header(cflags="-O1 -DHAVE_EXPAT_CONFIG_H -Igen -Iexpat/lib"),
        "build gen/build_tag.h: gen_hdr gen/config.in | gen/gen_header.py\n  script = gen/gen_header.py\n",
    ]
    lib_objs = []
    for f in compile_lib_c:
        obj = f"obj/{Path(f).stem}.o"
        lib_objs.append(obj)
        lines.append(f"build {obj}: cc {f} | gen/build_tag.h\n")
    lines.append(f"build libexpat.a: ar {' '.join(lib_objs)}\n")
    lines.append("build obj/elements.o: cc expat/examples/elements.c\n")
    lines.append("build obj/outline.o: cc expat/examples/outline.c\n")
    lines.append("build bin/elements: link_c obj/elements.o libexpat.a\n")
    lines.append("build bin/outline: link_c obj/outline.o libexpat.a\n")
    lines.append("default bin/elements bin/outline\n")
    files["build.ninja"] = "\n".join(lines)

    xml_in = "<root><item id='1'>ok</item></root>\n"
    tasks = [
        {
            "suffix": "leaf_elements_example",
            "edit_kind": "leaf_c",
            "edit": {
                "path": "expat/examples/elements.c",
                "mode": "append",
                "append": "\n/* wave43 leaf edit */\nstatic int w43_el_touch(void) { return 1; }\n",
            },
            "test_cmd": ["./bin/elements"],
            "test_stdin": xml_in,
            "test_contains": ["root", "item"],
            "desc": "Edit leaf example `expat/examples/elements.c` (only `obj/elements.o` and `bin/elements` rebuild; `libexpat.a` and `bin/outline` are skipped).",
        },
        {
            "suffix": "header_xmlrole",
            "edit_kind": "selective_header",
            "edit": {
                "path": "expat/lib/xmlrole.h",
                "mode": "append",
                "append": "\n#define W43_XMLROLE_REV 2\n",
            },
            "test_cmd": ["./bin/outline"],
            "test_stdin": xml_in,
            "test_contains": ["root", "item"],
            "desc": "Edit internal header `expat/lib/xmlrole.h` (rebuilds `obj/xmlrole.o` & `obj/xmlparse.o` + archive + binaries, skipping `obj/xmltok.o`, `obj/elements.o`, `obj/outline.o`).",
        },
        {
            "suffix": "gen_expat_config",
            "edit_kind": "generated_header",
            "edit": {"path": "gen/config.in", "mode": "write", "content": "expat-cfg-v2\n"},
            "test_cmd": ["./bin/elements"],
            "test_stdin": xml_in,
            "test_contains": ["root", "item"],
            "desc": "Edit generator input `gen/config.in` updating `gen/build_tag.h` included by `expat_config.h` (rebuilds library units + archive + binaries, skipping `obj/elements.o` and `obj/outline.o`).",
        },
    ]
    return files, tasks


def _prep_libtommath(repo_dir: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    c_needed = [
        "mp_init.c", "mp_init_size.c", "mp_init_copy.c", "mp_clear.c", "mp_grow.c",
        "mp_clamp.c", "mp_zero.c", "mp_set_u32.c", "mp_set_i32.c", "mp_set_u64.c",
        "mp_add.c", "mp_sub.c", "mp_cmp.c", "mp_cmp_mag.c", "mp_copy.c", "mp_exch.c",
        "mp_abs.c", "mp_neg.c", "s_mp_add.c", "s_mp_sub.c", "s_mp_zero_digs.c",
        "s_mp_copy_digs.c", "mp_get_i32.c", "mp_get_mag_u32.c", "mp_get_mag_u64.c",
    ]
    h_needed = [p.name for p in repo_dir.glob("*.h")]
    present_c = [f for f in c_needed if (repo_dir / f).is_file()]
    files = _read_repo_files(repo_dir, sorted(set(present_c + h_needed)))
    files["gen/gen_header.py"] = _gen_header_script()
    files["gen/ltm.in"] = "ltm-v1"
    files["ltm_test.c"] = (
        '#include <stdio.h>\n#include "tommath.h"\n#include "gen/ltm_tag.h"\n'
        'int main(void) {\n'
        '  mp_int a, b, c;\n'
        '  if (mp_init(&a) || mp_init(&b) || mp_init(&c)) return 1;\n'
        '  mp_set_u32(&a, 123456); mp_set_u32(&b, 654321);\n'
        '  if (mp_add(&a, &b, &c)) return 2;\n'
        '  int sum = mp_get_i32(&c);\n'
        '  mp_clear(&a); mp_clear(&b); mp_clear(&c);\n'
        '  if (sum != 777777) return 3;\n'
        '  printf("LTM_OK %s sum=%d\\n", W43_GEN_TAG, sum);\n'
        '  return 0;\n'
        '}\n'
    )
    lines = [
        _ninja_rules_header(cflags="-O1 -I."),
        "build gen/ltm_tag.h: gen_hdr gen/ltm.in | gen/gen_header.py\n  script = gen/gen_header.py\n",
    ]
    lib_objs = []
    for f in present_c:
        obj = f"obj/{Path(f).stem}.o"
        lib_objs.append(obj)
        lines.append(f"build {obj}: cc {f}\n")
    lines.append(f"build libtommath.a: ar {' '.join(lib_objs)}\n")
    lines.append("build obj/ltm_test.o: cc ltm_test.c | gen/ltm_tag.h\n")
    lines.append("build bin/ltm_test: link_c obj/ltm_test.o libtommath.a\n")
    lines.append("default bin/ltm_test\n")
    files["build.ninja"] = "\n".join(lines)

    tasks = [
        {
            "suffix": "leaf_mp_add",
            "edit_kind": "leaf_c",
            "edit": {
                "path": "mp_add.c",
                "mode": "append",
                "append": "\n/* wave43 leaf edit in mp_add.c */\nstatic int w43_mp_touch(void) { return 1; }\n",
            },
            "test_cmd": ["./bin/ltm_test"],
            "test_contains": ["LTM_OK ltm-v1 sum=777777"],
            "desc": "Edit leaf bignum unit `mp_add.c` (only `obj/mp_add.o`, `libtommath.a`, `bin/ltm_test` rebuild; 20+ other `mp_*.o` units are skipped).",
        },
        {
            "suffix": "header_tommath_private",
            "edit_kind": "selective_header",
            "edit": {
                "path": "tommath_private.h",
                "mode": "append",
                "append": "\n#define W43_LTM_PRIV_REV 2\n",
            },
            "test_cmd": ["./bin/ltm_test"],
            "test_contains": ["LTM_OK ltm-v1 sum=777777"],
            "desc": "Edit internal header `tommath_private.h` (rebuilds library `.o`s + `libtommath.a` + `bin/ltm_test`, skipping `obj/ltm_test.o` which only includes public `tommath.h`).",
        },
        {
            "suffix": "restat_noop_generator",
            "edit_kind": "restat_generator",
            "edit": {
                "path": "gen/gen_header.py",
                "mode": "append",
                "append": "# wave43 comment-only generator edit (output bytes unchanged)\n",
            },
            "test_cmd": ["./bin/ltm_test"],
            "test_contains": ["LTM_OK ltm-v1 sum=777777"],
            "desc": "Make a comment-only edit to `gen/gen_header.py` with `restat = 1`: ONLY `gen/ltm_tag.h` generator rule runs, output bytes & mtime stay unchanged, so ZERO `.o` files recompile and ZERO binaries relink!",
        },
    ]
    return files, tasks


def _prep_brieflz(repo_dir: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    rel_paths = sorted(
        set(
            ["include/brieflz.h", "src/brieflz.c", "src/depack.c", "src/depacks.c", "test/test_brieflz.c", "test/greatest.h"]
            + [f"src/{p.name}" for p in (repo_dir / "src").glob("brieflz_*.h")]
        )
    )
    files = _read_repo_files(repo_dir, rel_paths)
    files["gen/gen_header.py"] = _gen_header_script()
    files["gen/blz.in"] = "brieflz-v1"
    files["blz_meta.c"] = (
        '#include <stdio.h>\n#include "brieflz.h"\n#include "gen/blz_tag.h"\n'
        'int main(void) { printf("BLZ_META_OK %s max=%lu\\n", W43_GEN_TAG, blz_max_packed_size(128)); return 0; }\n'
    )
    lines = [
        _ninja_rules_header(cflags="-O1 -Iinclude -Isrc -Itest -I."),
        "build gen/blz_tag.h: gen_hdr gen/blz.in | gen/gen_header.py\n  script = gen/gen_header.py\n",
        "build obj/brieflz.o: cc src/brieflz.c\n  extra_cflags = -DW43_BLZ_REV=1\n",
        "build obj/depack.o: cc src/depack.c\n",
        "build obj/depacks.o: cc src/depacks.c\n",
        "build libbrieflz.a: ar obj/brieflz.o obj/depack.o obj/depacks.o\n",
        "build obj/test_brieflz.o: cc test/test_brieflz.c\n",
        "build obj/blz_meta.o: cc blz_meta.c | gen/blz_tag.h\n",
        "build bin/test_brieflz: link_c obj/test_brieflz.o libbrieflz.a\n",
        "build bin/blz_meta: link_c obj/blz_meta.o libbrieflz.a\n",
        "default bin/test_brieflz bin/blz_meta\n",
    ]
    files["build.ninja"] = "\n".join(lines)
    tasks = [
        {
            "suffix": "leaf_depacks_c",
            "edit_kind": "leaf_c",
            "edit": {"path": "src/depacks.c", "mode": "append", "append": "\nstatic int w43_blz_touch(void) { return 1; }\n"},
            "test_cmd": ["./bin/test_brieflz", "-t", "pack_numbers"],
            "test_contains": ["Pass:"],
            "desc": "Edit leaf `src/depacks.c` (rebuilds only `obj/depacks.o`, `libbrieflz.a`, and linked binaries; skips `obj/brieflz.o`, `obj/depack.o`, `obj/test_brieflz.o`, `obj/blz_meta.o`).",
        },
        {
            "suffix": "header_brieflz_lazy",
            "edit_kind": "selective_header",
            "edit": {"path": "src/brieflz_lazy.h", "mode": "append", "append": "\n#define W43_BLZ_LAZY_REV 2\n"},
            "test_cmd": ["./bin/test_brieflz", "-t", "pack_numbers"],
            "test_contains": ["Pass:"],
            "desc": "Edit selective internal header `src/brieflz_lazy.h` (rebuilds ONLY `obj/brieflz.o`, `libbrieflz.a`, and binaries; skips `obj/depack.o`, `obj/depacks.o`, `obj/test_brieflz.o`, `obj/blz_meta.o`).",
        },
        {
            "suffix": "rule_cflag_brieflz_o",
            "edit_kind": "build_rule_flag",
            "edit": {"path": "build.ninja", "mode": "replace", "old": "  extra_cflags = -DW43_BLZ_REV=1", "new": "  extra_cflags = -DW43_BLZ_REV=2"},
            "test_cmd": ["./bin/blz_meta"],
            "test_contains": ["BLZ_META_OK brieflz-v1"],
            "desc": "Change `extra_cflags` on `obj/brieflz.o` in `build.ninja` (rebuilds `obj/brieflz.o`, `libbrieflz.a`, and both linked binaries; skips `obj/depack.o`, `obj/depacks.o`, `obj/test_brieflz.o`, `obj/blz_meta.o`).",
        },
    ]
    return files, tasks


def _prep_dyad(repo_dir: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    files = _read_repo_files(repo_dir, ["src/dyad.c", "src/dyad.h"])
    files["gen/gen_header.py"] = _gen_header_script()
    files["gen/dyad.in"] = "dyad-v1"
    files["dyad_test.c"] = (
        '#include <stdio.h>\n#include "src/dyad.h"\n'
        'int main(void) { dyad_init(); int n = dyad_getStreamCount(); dyad_shutdown(); printf("DYAD_OK streams=%d ver=%s\\n", n, dyad_getVersion()); return n == 0 ? 0 : 1; }\n'
    )
    files["dyad_meta.c"] = (
        '#include <stdio.h>\n#include "gen/dyad_tag.h"\n'
        'int main(void) { printf("DYAD_META=%s\\n", W43_GEN_TAG); return 0; }\n'
    )
    lines = [
        _ninja_rules_header(cflags="-O1 -Isrc -I."),
        "build gen/dyad_tag.h: gen_hdr gen/dyad.in | gen/gen_header.py\n  script = gen/gen_header.py\n",
        "build obj/dyad.o: cc src/dyad.c\n",
        "build libdyad.a: ar obj/dyad.o\n",
        "build obj/dyad_test.o: cc dyad_test.c\n",
        "build obj/dyad_meta.o: cc dyad_meta.c | gen/dyad_tag.h\n",
        "build bin/dyad_test: link_c obj/dyad_test.o libdyad.a\n",
        "build bin/dyad_meta: link_c obj/dyad_meta.o\n",
        "default bin/dyad_test bin/dyad_meta\n",
    ]
    files["build.ninja"] = "\n".join(lines)
    tasks = [
        {
            "suffix": "leaf_dyad_c",
            "edit_kind": "leaf_c",
            "edit": {"path": "src/dyad.c", "mode": "append", "append": "\nstatic int w43_dyad_touch(void) { return 2; }\n"},
            "test_cmd": ["./bin/dyad_test"],
            "test_contains": ["DYAD_OK streams=0"],
            "desc": "Edit `src/dyad.c` (rebuilds only `obj/dyad.o`, `libdyad.a`, `bin/dyad_test`; skips `obj/dyad_test.o`, `obj/dyad_meta.o`, `bin/dyad_meta`).",
        },
        {
            "suffix": "header_dyad_h",
            "edit_kind": "selective_header",
            "edit": {"path": "src/dyad.h", "mode": "append", "append": "\n#define W43_DYAD_H_REV 2\n"},
            "test_cmd": ["./bin/dyad_test"],
            "test_contains": ["DYAD_OK streams=0"],
            "desc": "Edit `src/dyad.h` (rebuilds `obj/dyad.o`, `obj/dyad_test.o`, `libdyad.a`, `bin/dyad_test`; skips `obj/dyad_meta.o` and `bin/dyad_meta`).",
        },
        {
            "suffix": "gen_dyad_meta",
            "edit_kind": "generated_header",
            "edit": {"path": "gen/dyad.in", "mode": "write", "content": "dyad-v2\n"},
            "test_cmd": ["./bin/dyad_meta"],
            "test_contains": ["DYAD_META=dyad-v2"],
            "desc": "Edit `gen/dyad.in` (rebuilds only `gen/dyad_tag.h`, `obj/dyad_meta.o`, `bin/dyad_meta`).",
        },
    ]
    return files, tasks


def _prep_linenoise(repo_dir: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    files = _read_repo_files(repo_dir, ["linenoise.c", "linenoise.h"])
    files["ln_test.c"] = (
        '#include <stdio.h>\n#include <string.h>\n#include "linenoise.h"\n'
        'int main(void) {\n'
        '  if (!linenoiseHistorySetMaxLen(10)) return 1;\n'
        '  if (!linenoiseHistoryAdd("first")) return 2;\n'
        '  if (!linenoiseHistoryAdd("second")) return 3;\n'
        '  printf("LINENOISE_OK\\n");\n'
        '  return 0;\n'
        '}\n'
    )
    files["ln_probe.c"] = (
        '#include <stdio.h>\nint main(void) { printf("LN_PROBE_OK\\n"); return 0; }\n'
    )
    lines = [
        _ninja_rules_header(cflags="-O1 -I."),
        "build obj/linenoise.o: cc linenoise.c\n",
        "build liblinenoise.a: ar obj/linenoise.o\n",
        "build obj/ln_test.o: cc ln_test.c\n",
        "build obj/ln_probe.o: cc ln_probe.c\n",
        "build bin/ln_test: link_c obj/ln_test.o liblinenoise.a\n",
        "build bin/ln_probe: link_c obj/ln_probe.o\n",
        "default bin/ln_test bin/ln_probe\n",
    ]
    files["build.ninja"] = "\n".join(lines)
    tasks = [
        {
            "suffix": "leaf_linenoise_c",
            "edit_kind": "leaf_c",
            "edit": {"path": "linenoise.c", "mode": "append", "append": "\nstatic int w43_ln_touch(void) { return 3; }\n"},
            "test_cmd": ["./bin/ln_test"],
            "test_contains": ["LINENOISE_OK"],
            "desc": "Edit `linenoise.c` (rebuilds only `obj/linenoise.o`, `liblinenoise.a`, `bin/ln_test`; skips `obj/ln_test.o`, `obj/ln_probe.o`, `bin/ln_probe`).",
        },
        {
            "suffix": "header_linenoise_h",
            "edit_kind": "selective_header",
            "edit": {"path": "linenoise.h", "mode": "append", "append": "\n#define W43_LN_REV 2\n"},
            "test_cmd": ["./bin/ln_test"],
            "test_contains": ["LINENOISE_OK"],
            "desc": "Edit `linenoise.h` (rebuilds `obj/linenoise.o`, `obj/ln_test.o`, `liblinenoise.a`, `bin/ln_test`; skips `obj/ln_probe.o`, `bin/ln_probe`).",
        },
    ]
    return files, tasks


def _prep_munit(repo_dir: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    files = _read_repo_files(repo_dir, ["munit.c", "munit.h", "example.c"])
    files["gen/gen_header.py"] = _gen_header_script()
    files["gen/munit.in"] = "munit-v1"
    files["munit_meta.c"] = (
        '#include <stdio.h>\n#include "gen/munit_tag.h"\n'
        'int main(void) { printf("MUNIT_META=%s\\n", W43_GEN_TAG); return 0; }\n'
    )
    lines = [
        _ninja_rules_header(cflags="-O1 -std=gnu11 -I."),
        "build gen/munit_tag.h: gen_hdr gen/munit.in | gen/gen_header.py\n  script = gen/gen_header.py\n",
        "build obj/munit.o: cc munit.c\n",
        "build libmunit.a: ar obj/munit.o\n",
        "build obj/example.o: cc example.c\n",
        "build obj/munit_meta.o: cc munit_meta.c | gen/munit_tag.h\n",
        "build bin/munit_example: link_c obj/example.o libmunit.a\n",
        "build bin/munit_meta: link_c obj/munit_meta.o\n",
        "default bin/munit_example bin/munit_meta\n",
    ]
    files["build.ninja"] = "\n".join(lines)
    tasks = [
        {
            "suffix": "leaf_example_c",
            "edit_kind": "leaf_c",
            "edit": {"path": "example.c", "mode": "append", "append": "\nstatic int w43_munit_touch(void) { return 1; }\n"},
            "test_cmd": ["./bin/munit_example", "/example/compare"],
            "test_contains": ["OK"],
            "desc": "Edit upstream `example.c` (rebuilds only `obj/example.o` and `bin/munit_example`; skips `obj/munit.o`, `libmunit.a`, `obj/munit_meta.o`, `bin/munit_meta`).",
        },
        {
            "suffix": "header_munit_h",
            "edit_kind": "selective_header",
            "edit": {"path": "munit.h", "mode": "append", "append": "\n#define W43_MUNIT_REV 2\n"},
            "test_cmd": ["./bin/munit_example", "/example/compare"],
            "test_contains": ["OK"],
            "desc": "Edit shared `munit.h` (rebuilds `obj/munit.o`, `obj/example.o`, `libmunit.a`, `bin/munit_example`; skips `obj/munit_meta.o`, `bin/munit_meta`).",
        },
        {
            "suffix": "restat_noop_munit_gen",
            "edit_kind": "restat_generator",
            "edit": {"path": "gen/gen_header.py", "mode": "append", "append": "# noop restat comment\n"},
            "test_cmd": ["./bin/munit_meta"],
            "test_contains": ["MUNIT_META=munit-v1"],
            "desc": "Comment-only edit to `gen/gen_header.py` (`restat = 1`): ONLY `gen/munit_tag.h` generator runs; 0 `.o` files recompile and 0 binaries relink.",
        },
    ]
    return files, tasks


# --- 4 Strictly Disjoint Eval C/C++ OSS Repos ---


def _prep_pugixml(repo_dir: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    files = _read_repo_files(
        repo_dir,
        [
            "src/pugixml.cpp",
            "src/pugixml.hpp",
            "src/pugiconfig.hpp",
            "docs/samples/load_memory.cpp",
            "docs/samples/modify_add.cpp",
        ],
    )
    lines = [
        _ninja_rules_header(cxxflags="-O1 -std=c++17 -Isrc"),
        "build obj/pugixml.o: cxx src/pugixml.cpp\n",
        "build libpugixml.a: ar obj/pugixml.o\n",
        "build obj/load_memory.o: cxx docs/samples/load_memory.cpp\n",
        "build obj/modify_add.o: cxx docs/samples/modify_add.cpp\n",
        "build bin/load_memory: link_cxx obj/load_memory.o libpugixml.a\n",
        "build bin/modify_add: link_cxx obj/modify_add.o libpugixml.a\n",
        "default bin/load_memory bin/modify_add\n",
    ]
    files["build.ninja"] = "\n".join(lines)
    tasks = [
        {
            "suffix": "leaf_load_memory_cpp",
            "edit_kind": "leaf_cpp",
            "edit": {
                "path": "docs/samples/load_memory.cpp",
                "mode": "append",
                "append": "\n// wave43 leaf edit\nstatic int w43_pugi_touch() { return 1; }\n",
            },
            "test_cmd": ["./bin/load_memory"],
            "test_contains": ["mesh"],
            "desc": "Edit leaf C++ sample `docs/samples/load_memory.cpp` (only `obj/load_memory.o` and `bin/load_memory` rebuild; `obj/pugixml.o`, `libpugixml.a`, `obj/modify_add.o`, `bin/modify_add` are skipped).",
        },
        {
            "suffix": "header_pugiconfig_hpp",
            "edit_kind": "selective_header",
            "edit": {
                "path": "src/pugiconfig.hpp",
                "mode": "append",
                "append": "\n#define W43_PUGI_CFG_REV 2\n",
            },
            "test_cmd": ["./bin/modify_add"],
            "test_contains": ["node"],
            "desc": "Edit shared C++ config header `src/pugiconfig.hpp` (transitive `.d` depfiles rebuild `obj/pugixml.o`, `obj/load_memory.o`, `obj/modify_add.o`, `libpugixml.a`, and both binaries).",
        },
    ]
    return files, tasks


def _prep_greatest(repo_dir: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    files = _read_repo_files(
        repo_dir, ["greatest.h", "example_no_runner.c", "example_shuffle.c", "example_no_suite.c"]
    )
    # example_no_runner.c and example_no_suite.c are clean passing upstream tests!
    lines = [
        _ninja_rules_header(cflags="-O1 -I."),
        "build obj/example_no_runner.o: cc example_no_runner.c\n",
        "build obj/example_no_suite.o: cc example_no_suite.c\n",
        "build obj/example_shuffle.o: cc example_shuffle.c\n",
        "build bin/example_no_runner: link_c obj/example_no_runner.o\n",
        "build bin/example_no_suite: link_c obj/example_no_suite.o\n",
        "build bin/example_shuffle: link_c obj/example_shuffle.o\n",
        "default bin/example_no_runner bin/example_no_suite bin/example_shuffle\n",
    ]
    files["build.ninja"] = "\n".join(lines)
    tasks = [
        {
            "suffix": "leaf_example_no_suite",
            "edit_kind": "leaf_c",
            "edit": {
                "path": "example_no_suite.c",
                "mode": "append",
                "append": "\nstatic int w43_gr_touch(void) { return 1; }\n",
            },
            "test_cmd": ["./bin/example_no_suite", "-t", "standalone_pass"],
            "test_contains": ["Pass: 1, fail: 0"],
            "desc": "Edit leaf `example_no_suite.c` (only `obj/example_no_suite.o` and `bin/example_no_suite` rebuild; the other 2 test binaries are skipped).",
        },
        {
            "suffix": "header_greatest_h",
            "edit_kind": "selective_header",
            "edit": {"path": "greatest.h", "mode": "append", "append": "\n#define W43_GREATEST_REV 2\n"},
            "test_cmd": ["./bin/example_no_runner"],
            "test_contains": ["pass"],
            "desc": "Edit shared header-only library `greatest.h` (rebuilds all 3 `.o` units and all 3 binaries via `.d` depfiles).",
        },
    ]
    return files, tasks


def _prep_charm(repo_dir: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    files = _read_repo_files(repo_dir, ["src/charm.c", "src/charm.h"])
    files["gen/gen_header.py"] = _gen_header_script()
    files["gen/charm.in"] = "charm-v1"
    files["charm_aead_test.c"] = (
        '#include <stdio.h>\n#include <string.h>\n#include "src/charm.h"\n'
        'int main(void) {\n'
        '  uint32_t st1[12], st2[12];\n'
        '  unsigned char key[32] = {1}, iv[16] = {2}, tag[16];\n'
        '  unsigned char msg[] = "wave43-xoodoo-aead";\n'
        '  uc_state_init(st1, key, iv); uc_state_init(st2, key, iv);\n'
        '  uc_encrypt(st1, msg, sizeof(msg) - 1, tag);\n'
        '  if (uc_decrypt(st2, msg, sizeof(msg) - 1, tag, sizeof(tag)) != 0) return 1;\n'
        '  if (strcmp((char*)msg, "wave43-xoodoo-aead") != 0) return 2;\n'
        '  printf("CHARM_AEAD_OK\\n");\n'
        '  return 0;\n'
        '}\n'
    )
    files["charm_meta.c"] = (
        '#include <stdio.h>\n#include "src/charm.h"\n#include "gen/charm_meta.h"\n'
        'int main(void) {\n'
        '  uint32_t st[12]; unsigned char k[32] = {0}, iv[16] = {0}, h[32];\n'
        '  uc_state_init(st, k, iv); uc_hash(st, h, (const unsigned char*)"w43", 3);\n'
        '  printf("CHARM_META_OK %s %02x%02x\\n", W43_GEN_TAG, h[0], h[1]);\n'
        '  return 0;\n'
        '}\n'
    )
    lines = [
        _ninja_rules_header(cflags="-O1 -Isrc -I."),
        "build gen/charm_meta.h: gen_hdr gen/charm.in | gen/gen_header.py\n  script = gen/gen_header.py\n",
        "build obj/charm.o: cc src/charm.c\n",
        "build libcharm.a: ar obj/charm.o\n",
        "build obj/charm_aead_test.o: cc charm_aead_test.c\n",
        "build obj/charm_meta.o: cc charm_meta.c | gen/charm_meta.h\n",
        "build bin/charm_aead_test: link_c obj/charm_aead_test.o libcharm.a\n",
        "build bin/charm_meta: link_c obj/charm_meta.o libcharm.a\n",
        "default bin/charm_aead_test bin/charm_meta\n",
    ]
    files["build.ninja"] = "\n".join(lines)
    tasks = [
        {
            "suffix": "gen_charm_meta",
            "edit_kind": "generated_header",
            "edit": {"path": "gen/charm.in", "mode": "write", "content": "charm-v2\n"},
            "test_cmd": ["./bin/charm_meta"],
            "test_contains": ["CHARM_META_OK charm-v2"],
            "desc": "Edit generator input `gen/charm.in` (rebuilds only `gen/charm_meta.h`, `obj/charm_meta.o`, `bin/charm_meta`; skips `obj/charm.o`, `libcharm.a`, `obj/charm_aead_test.o`, `bin/charm_aead_test`).",
        },
        {
            "suffix": "header_charm_h",
            "edit_kind": "selective_header",
            "edit": {"path": "src/charm.h", "mode": "append", "append": "\n#define W43_CHARM_REV 2\n"},
            "test_cmd": ["./bin/charm_aead_test"],
            "test_contains": ["CHARM_AEAD_OK"],
            "desc": "Edit shared header `src/charm.h` (rebuilds `obj/charm.o`, `obj/charm_aead_test.o`, `obj/charm_meta.o`, `libcharm.a`, and both binaries).",
        },
    ]
    return files, tasks


def _prep_jwerle_fs(repo_dir: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    extra_fix = sorted(
        str(p.relative_to(repo_dir))
        for p in repo_dir.rglob("*")
        if p.is_file() and ".git" not in p.parts and (p.parts[-2] == "fixtures" or p.name in ("Makefile", "Readme.md", "README.md", "package.json"))
    )
    files = _read_repo_files(repo_dir, sorted(set(["fs.c", "fs.h", "test.c"] + extra_fix)))
    files["tmp/file"] = "seed\n"
    files["tmp/file.link"] = "__SYMLINK__:file"
    files["fs_probe.c"] = (
        '#include <stdio.h>\n#include "fs.h"\n'
        'int main(void) { int rc = fs_exists("fs.h"); printf("FS_PROBE_OK rc=%d\\n", rc); return rc == 0 ? 0 : 1; }\n'
    )
    lines = [
        _ninja_rules_header(cflags="-O1 -I."),
        "build obj/fs.o: cc fs.c\n",
        "build libfs.a: ar obj/fs.o\n",
        "build obj/test.o: cc test.c\n  extra_cflags = -DW43_FS_TEST=1\n",
        "build obj/fs_probe.o: cc fs_probe.c\n",
        "build bin/fs_test: link_c obj/test.o libfs.a\n",
        "build bin/fs_probe: link_c obj/fs_probe.o libfs.a\n",
        "default bin/fs_test bin/fs_probe\n",
    ]
    files["build.ninja"] = "\n".join(lines)
    tasks = [
        {
            "suffix": "leaf_fs_c",
            "edit_kind": "leaf_c",
            "edit": {"path": "fs.c", "mode": "append", "append": "\nstatic int w43_fs_touch(void) { return 4; }\n"},
            "test_cmd": ["./bin/fs_probe"],
            "test_contains": ["FS_PROBE_OK rc=0"],
            "desc": "Edit `fs.c` (rebuilds `obj/fs.o`, `libfs.a`, `bin/fs_test`, `bin/fs_probe`; skips `obj/test.o` and `obj/fs_probe.o`).",
        },
        {
            "suffix": "rule_cflag_test_o",
            "edit_kind": "build_rule_flag",
            "edit": {
                "path": "build.ninja",
                "mode": "replace",
                "old": "  extra_cflags = -DW43_FS_TEST=1",
                "new": "  extra_cflags = -DW43_FS_TEST=2",
            },
            "test_cmd": ["./bin/fs_test"],
            "test_contains": ["fs_open"],
            "desc": "Change `extra_cflags` on `obj/test.o` in `build.ninja` (rebuilds ONLY `obj/test.o` and `bin/fs_test`; skips `obj/fs.o`, `libfs.a`, `obj/fs_probe.o`, `bin/fs_probe`).",
        },
    ]
    return files, tasks


TRACK_43B_PROJECTS: list[dict[str, Any]] = [
    # 9 Train repos -> 28 train rows
    {"split": "train", "repo": "lua/lua", "license": "MIT", "lang": "c", "prep": _prep_lua},
    {"split": "train", "repo": "BLAKE3-team/BLAKE3", "license": "CC0-1.0", "lang": "c", "prep": _prep_blake3},
    {"split": "train", "repo": "commonmark/cmark", "license": "BSD-2-Clause", "lang": "c", "prep": _prep_cmark},
    {"split": "train", "repo": "libexpat/libexpat", "license": "MIT", "lang": "c", "prep": _prep_expat},
    {"split": "train", "repo": "libtom/libtommath", "license": "Unlicense", "lang": "c", "prep": _prep_libtommath},
    {"split": "train", "repo": "jibsen/brieflz", "license": "Zlib", "lang": "c", "prep": _prep_brieflz},
    {"split": "train", "repo": "rxi/dyad", "license": "MIT", "lang": "c", "prep": _prep_dyad},
    {"split": "train", "repo": "antirez/linenoise", "license": "BSD-2-Clause", "lang": "c", "prep": _prep_linenoise},
    {"split": "train", "repo": "nemequ/munit", "license": "MIT", "lang": "c", "prep": _prep_munit},
    # 4 Disjoint Eval repos -> 8 eval rows
    {"split": "eval", "repo": "zeux/pugixml", "license": "MIT", "lang": "cpp", "prep": _prep_pugixml},
    {"split": "eval", "repo": "silentbicycle/greatest", "license": "ISC", "lang": "c", "prep": _prep_greatest},
    {"split": "eval", "repo": "jedisct1/charm", "license": "ISC", "lang": "c", "prep": _prep_charm},
    {"split": "eval", "repo": "jwerle/fs.c", "license": "MIT", "lang": "c", "prep": _prep_jwerle_fs},
]


def _extract_include_summary(files: dict[str, str]) -> str:
    """Summarize real `#include "..."` edges across all project source/header files for the prompt."""
    inc_re = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)
    lines: list[str] = []
    for rel in sorted(files):
        if not rel.endswith((".c", ".cpp", ".h", ".hpp")):
            continue
        incs = sorted(set(inc_re.findall(files[rel])))
        if incs:
            lines.append(f"  - {rel}: {', '.join(incs)}")
    return "\n".join(lines[:60])


def verify_track_43b_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Run live 3-phase Ninja incremental build oracle and grade exact rebuilt targets & unit tests."""
    verifier = dict(row.get("verifier") or {})
    if pred_text is None:
        msgs = row.get("messages") or []
        pred_text = "".join(
            str(p.get("text") or "") for p in (msgs[-1].get("content") or []) if isinstance(p, dict)
        )

    try:
        pred = extract_json_block(pred_text)
    except Exception as exc:
        return {"passed": False, "error": f"json_parse_error: {exc}"}
    if not isinstance(pred, dict):
        return {"passed": False, "error": "prediction_not_object"}

    files = decode_json_gz_b64(verifier["workspace_files_gz_b64"])
    try:
        live = _run_3phase_ninja(
            files,
            verifier["edit"],
            verifier["test_cmd"],
            test_stdin=str(verifier.get("test_stdin") or ""),
        )
    except Exception as exc:
        return {"passed": False, "error": f"live_ninja_failed: {exc}"}

    # Strict live oracle checks:
    # 1. Exact rebuilt target set equality (neither under-rebuilding nor over-rebuilding!)
    pred_rebuilt = pred.get("phase2_rebuilt_targets")
    if not isinstance(pred_rebuilt, list):
        return {"passed": False, "error": "phase2_rebuilt_targets_not_list"}
    actual_rebuilt_set = set(live["phase2_rebuilt_targets"])
    pred_rebuilt_set = set(str(x) for x in pred_rebuilt)
    if pred_rebuilt_set != actual_rebuilt_set:
        missing = sorted(actual_rebuilt_set - pred_rebuilt_set)
        extra = sorted(pred_rebuilt_set - actual_rebuilt_set)
        return {
            "passed": False,
            "error": f"rebuilt_targets_mismatch: missing={missing} unexpected_extra={extra}",
        }

    # 2. Skipped targets sample must be valid Phase-1 targets that did NOT rebuild in Phase 2
    pred_skipped = pred.get("phase2_skipped_targets_sample")
    if not isinstance(pred_skipped, list):
        return {"passed": False, "error": "phase2_skipped_targets_sample_not_list"}
    all_cold_set = set(live["phase1_cold_targets"])
    for sk in pred_skipped:
        sks = str(sk)
        if sks not in all_cold_set or sks in actual_rebuilt_set:
            return {"passed": False, "error": f"invalid_skipped_target:{sks}"}
    if live["phase2_skipped_targets"] and not pred_skipped:
        return {"passed": False, "error": "missing_skipped_targets_sample"}

    # 3. Cold target count
    if int(pred.get("phase1_cold_target_count", -1)) != int(live["phase1_cold_target_count"]):
        return {
            "passed": False,
            "error": f"cold_count_mismatch: got={pred.get('phase1_cold_target_count')} live={live['phase1_cold_target_count']}",
        }

    # 4. Phase 3 no-op rebuild MUST be 0 targets and exact `ninja: no work to do.`
    if int(pred.get("phase3_noop_rebuilt_count", -1)) != 0 or live["phase3_noop_rebuilt_count"] != 0:
        return {"passed": False, "error": "phase3_noop_nonzero"}
    if str(pred.get("phase3_noop_message") or "").strip() != "ninja: no work to do.":
        return {"passed": False, "error": "phase3_noop_message_mismatch"}
    if live["phase3_noop_message"] != "ninja: no work to do.":
        return {"passed": False, "error": f"live_phase3_not_noop:{live['phase3_noop_message']}"}

    # 5. Rebuilt unit test execution MUST pass (exit code 0) and match expected output tokens
    if int(pred.get("test_exit_code", -1)) != 0 or live["test_exit_code"] != 0:
        return {"passed": False, "error": "test_exit_code_nonzero"}
    combined_out = live["test_stdout"] + "\n" + live["test_stderr"]
    for tok in verifier.get("test_contains") or []:
        if tok not in combined_out:
            return {"passed": False, "error": f"live_test_missing_token:{tok!r}"}
    pred_toks = pred.get("test_output_contains")
    if not isinstance(pred_toks, list) or sorted(str(x) for x in pred_toks) != sorted(
        str(x) for x in (verifier.get("test_contains") or [])
    ):
        return {"passed": False, "error": "test_output_contains_mismatch"}

    return {
        "passed": True,
        "error": "",
        "phase1_cold_target_count": live["phase1_cold_target_count"],
        "phase2_rebuilt_count": len(live["phase2_rebuilt_targets"]),
        "phase3_noop_rebuilt_count": live["phase3_noop_rebuilt_count"],
    }


def make_track_43b_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Build independent negative predictions proving under-rebuild, over-rebuild, and non-noop fail."""
    msgs = row.get("messages") or []
    gold_txt = "".join(str(p.get("text") or "") for p in msgs[-1]["content"])
    gold = extract_json_block(gold_txt)
    negs: dict[str, str] = {}

    # 1. Under-predict rebuilt targets (drop first target)
    n1 = copy.deepcopy(gold)
    if n1["phase2_rebuilt_targets"]:
        n1["phase2_rebuilt_targets"] = n1["phase2_rebuilt_targets"][1:]
    negs["under_rebuild"] = format_json_gold(n1)

    # 2. Over-predict rebuilt targets (claim an unrelated skipped target rebuilt, or add bogus target)
    n2 = copy.deepcopy(gold)
    if n2["phase2_skipped_targets_sample"]:
        n2["phase2_rebuilt_targets"].append(n2["phase2_skipped_targets_sample"][0])
    else:
        n2["phase2_rebuilt_targets"].append("obj/unrelated_extra.o")
    negs["over_rebuild"] = format_json_gold(n2)

    # 3. Claim Phase 3 no-op rebuild still rebuilt 1 target
    n3 = copy.deepcopy(gold)
    n3["phase3_noop_rebuilt_count"] = 1
    negs["noop_nonzero"] = format_json_gold(n3)

    return negs


def build_track_43b_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Harvest and live-execute all 36 Track 43B Ninja incremental build rows."""
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for proj in TRACK_43B_PROJECTS:
        slug = proj["repo"]
        lic = proj["license"]
        split = proj["split"]
        lang = proj["lang"]
        rtag = re.sub(r"[^a-z0-9]+", "_", slug.lower()).strip("_")

        try:
            repo_dir, sha = ensure_repo_cloned(slug)
            ws_files, tasks = proj["prep"](repo_dir)
            ws_gz_b64 = encode_json_gz_b64(ws_files)
            inc_summary = _extract_include_summary(ws_files)
        except Exception as exc:
            errors.append({"task_id": f"43B:{slug}", "error": f"{type(exc).__name__}: {exc}"})
            print(f"[43B] WARN {slug}: {exc}", flush=True)
            continue

        for t in tasks:
            rid = f"w43b_{split}_{rtag}_{t['suffix']}"
            try:
                live = _run_3phase_ninja(
                    ws_files,
                    t["edit"],
                    t["test_cmd"],
                    test_stdin=str(t.get("test_stdin") or ""),
                )
                combined_out = live["test_stdout"] + "\n" + live["test_stderr"]
                for tok in t.get("test_contains") or []:
                    if tok not in combined_out:
                        raise RuntimeError(f"Expected test output token {tok!r} not in {combined_out[:200]!r}")
                if live["phase3_noop_rebuilt_count"] != 0 or live["phase3_noop_message"] != "ninja: no work to do.":
                    raise RuntimeError(f"Phase 3 was not a clean no-op: {live['phase3_noop_message']!r}")

                skipped_sample = live["phase2_skipped_targets"][:8]
                gold_obj = {
                    "phase1_cold_target_count": live["phase1_cold_target_count"],
                    "phase2_rebuilt_targets": sorted(live["phase2_rebuilt_targets"]),
                    "phase2_skipped_targets_sample": skipped_sample,
                    "phase3_noop_rebuilt_count": 0,
                    "phase3_noop_message": "ninja: no work to do.",
                    "test_exit_code": 0,
                    "test_output_contains": list(t.get("test_contains") or []),
                }

                user_prompt = (
                    f"### Track 43B — Ninja 3-Phase Incremental Build Analysis\n"
                    f"- **Upstream OSS Project**: `{slug}` (`{lic}`, commit `{sha[:12]}`)\n"
                    f"- **Edit Category**: `{t['edit_kind']}`\n"
                    f"- **Task**: {t['desc']}\n\n"
                    f"### `build.ninja`\n"
                    f"```ninja\n{ws_files['build.ninja']}\n```\n\n"
                    f"### Source `#include` Graph\n"
                    f"{inc_summary}\n\n"
                    + (
                        f"### Generator Script (`gen/gen_header.py`)\n```python\n{ws_files['gen/gen_header.py']}```\n\n"
                        if "gen/gen_header.py" in ws_files
                        else ""
                    )
                    + f"### Phase-2 Edit Applied After Cold Build\n"
                    f"```json\n{json.dumps(t['edit'], indent=2, sort_keys=True)}\n```\n\n"
                    f"### Unit Test Command\n"
                    f"`{' '.join(t['test_cmd'])}` (expected tokens: `{json.dumps(t.get('test_contains') or [])}`)\n\n"
                    f"Predict the exact Phase-1/2/3 incremental build and test outcome JSON inside a ```json ... ``` block."
                )

                row = {
                    "schema": SCHEMA_NAME,
                    "id": rid,
                    "wave": WAVE_NAME,
                    "split": split,
                    "track": TRACK_43B,
                    "language": lang,
                    "messages": [
                        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT_43B}]},
                        {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
                        {"role": "assistant", "content": [{"type": "text", "text": format_json_gold(gold_obj)}]},
                    ],
                    "verifier": {
                        "kind": VERIFIER_KIND_43B,
                        "workspace_files_gz_b64": ws_gz_b64,
                        "edit": t["edit"],
                        "test_cmd": t["test_cmd"],
                        "test_stdin": str(t.get("test_stdin") or ""),
                        "test_contains": list(t.get("test_contains") or []),
                        "edit_kind": t["edit_kind"],
                    },
                    "metadata": {
                        "oss_repo": slug,
                        "oss_license": lic,
                        "oss_commit": sha,
                        "edit_kind": t["edit_kind"],
                        "phase1_cold_target_count": live["phase1_cold_target_count"],
                        "phase2_rebuilt_count": len(live["phase2_rebuilt_targets"]),
                        "phase2_skipped_count": len(live["phase2_skipped_targets"]),
                        "phase2_explain_sample": live["phase2_explain_lines"][:4],
                    },
                }
                (train_rows if split == "train" else eval_rows).append(row)
                print(
                    f"[43B] OK   {rid:42s} cold={live['phase1_cold_target_count']:2d} "
                    f"rebuilt={len(live['phase2_rebuilt_targets']):2d} "
                    f"skipped={len(live['phase2_skipped_targets']):2d}",
                    flush=True,
                )
            except Exception as exc:
                errors.append({"task_id": rid, "error": f"{type(exc).__name__}: {exc}"})
                print(f"[43B] WARN {rid}: {exc}", flush=True)

    return train_rows, eval_rows, errors


if __name__ == "__main__":
    tr, ev, errs = build_track_43b_rows()
    print(f"Track 43B smoke: train={len(tr)} eval={len(ev)} errors={len(errs)}")
    if tr:
        g = verify_track_43b_prediction(tr[0])
        negs = make_track_43b_negatives(tr[0])
        nres = {k: verify_track_43b_prediction(tr[0], v)["passed"] for k, v in negs.items()}
        print("Sample gold:", g)
        print("Sample negs (all must be False):", nres)
