"""Workload protocols transcribed from the pinned CPython regression tests."""
import ast
import base64

from native import content


def commands(*ops):
    return [{"op": op} for op in ops]


def check(test_source, name):
    if not any(node.name == name for node in ast.walk(ast.parse(test_source)) if isinstance(node, ast.FunctionDef)):
        raise ValueError(f"unbound upstream test {name}")
    return name


def fi_case(test, bodies, ops, *, after=None, directories=(), **options):
    files = {f"file{i}": body for i, body in enumerate(bodies, 1)}
    state = options.pop("state", {})
    return {"origin": test, "files": {**files, **state}, "dirs": directories,
            "request": {"files": list(files), "commands": commands(*ops), **options},
            "after": after or {}, "modes": options.get("modes", {})}


def fileinput(repo, pin):
    file = "Lib/test/test_fileinput.py"
    test = content(repo, pin, file)
    original_lines = ["".join(f"Line {i} of file {j}\n" for i in range(1, count + 1))
                      for j, count in enumerate([15, 10, 5, 1], 1)]
    fixtures = [
        fi_case("test_buffer_sizes", original_lines, ["status", "skip", "all", "status"]),
        fi_case("test_buffer_sizes", original_lines, ["read"] * 21 + ["status", "skip", "read"]),
        fi_case("test_buffer_sizes", original_lines, ["all", "status", "skip", "status"],
                files=["file1", "file2", "file3", "file4", "-"], input="Line 1 of stdin\nLine 2 of stdin\n"),
        fi_case("test_buffer_sizes", original_lines, ["uppercase"], inplace=True,
                after={f"file{i}": s.upper() for i, s in enumerate(original_lines, 1)}),
        fi_case("test_zero_byte_files", ["", "", "The only line there is.\n", ""], ["read", "status", "read", "status"]),
        fi_case("test_files_that_dont_end_with_newline", ["A\nB\nC", "D\nE\nF"], ["all", "status"]),
        fi_case("test_readline_binary_mode", [b"A\nB\r\nC\rD"], ["read"] * 5, mode="rb"),
        fi_case("test_readline", [b"A\nB\r\nC\r" + b"123456789\n" * 1000 + b"\x80"], ["read"] * 3, encoding="ascii"),
        fi_case("test_empty_files_list_specified_to_constructor", [], ["read", "status"]),
        fi_case("test_inplace_binary_write_mode", [b"Initial text."], ["read"], mode="rb", inplace=True,
                after={"file1": b"New line."}),
        fi_case("test_pathlike_file_inplace", ["Path-like file."], ["read"], inplace=True, backup=".backup",
                modes={"file1": 0o764}, state={"file1.backup": "Path-like file."},
                after={"file1": "Modified Path-like file.\n", "file1.backup": "Path-like file."}),
        fi_case("test_inplace_encoding_errors", [b"Initial text \x88"], ["read"], inplace=True,
                encoding="ascii", errors="replace", after={"file1": b"New line ?\n"}),
    ]
    fixtures[-3]["request"]["commands"].append({"op": "write", "bytes": base64.b64encode(b"New line.").decode()})
    fixtures[-2]["request"]["commands"].append({"op": "write", "text": "Modified Path-like file.\n"})
    fixtures[-1]["request"]["commands"].append({"op": "write", "text": "New line \x88\n"})
    for case in fixtures:
        case["origin"] = file + "/" + check(test, case["origin"])

    consumer = "Lib/test/test_compileall.py"
    compileall = content(repo, pin, consumer)
    include_cases = [node for node in ast.walk(ast.parse(compileall)) if isinstance(node, ast.FunctionDef) and
                     any(isinstance(c, ast.Constant) and c.value == "-i" for c in ast.walk(node))]
    assert len(include_cases) >= 4
    held = [
        fi_case("test_include_file_with_arg", [], ["all"], files=["compile.txt"], state={"compile.txt": "f1.py\nf2.py\n"}),
        fi_case("test_include_on_stdin", [], ["all"], files=["-"], input="f3.py\n"),
    ]
    names = {node.name for node in include_cases}
    for case in held:
        if case["origin"] not in names:
            raise ValueError(f"unbound include fixture {case['origin']}, have {names}")
        case["origin"] = consumer + "/" + case["origin"]
    held.append(fixtures.pop(-3))
    return fixtures, held


def fc_case(test, files, dirs, requests, returns):
    return {"origin": test, "files": files, "dirs": dirs, "request": requests, "returns": returns}


def filecmp(repo, pin, older):
    file = "Lib/test/test_filecmp.py"
    test = content(repo, pin, file)
    contents = "Contents of file go here.\n"
    changed = "D" + contents[1:]
    files = {
        "left/file": contents, "same/file": contents, "mismatch/file": contents,
        "mismatch/file2": "An extra file.\n", "different/file": contents,
        "different/file2": "Different contents.\n", "shallow/file": changed,
    }
    dirs = ["same/.hg", *(root + "/subdir" for root in ("left", "same", "mismatch", "different", "shallow"))]
    time = {path: 1600000000 for path in files}
    def q(op, right, left="left", **kwargs):
        return {"op":op, "left":left, "right":right, **kwargs}
    def dcase(name, requests, returns):
        return fc_case(name, files, dirs, [{**requests[0], "mtimes": time}, *requests[1:]], returns)
    simple = {"file": contents, "same": contents, "diff": contents + "An extra line.\n", "shallow": changed}
    same_time = {path: 1600000000 for path in simple}
    def fcase(name, requests, returns):
        return fc_case(name, simple, ["dir"], [{**requests[0], "mtimes": same_time}, *requests[1:]], returns)
    fixtures = [
        fcase("test_matching", [q("cmp", "file", "file"), q("cmp", "same", "file", shallow=False),
                                q("cmp", "shallow", "file")], [True, True, True]),
        fcase("test_different", [q("cmp", "diff", "file"), q("cmp", "dir", "file"),
                                 q("cmp", "shallow", "file", shallow=False)], [False, False, False]),
        fcase("test_cache_clear", [q("cmp", "same", "file", shallow=False),
                                   q("cmp", "diff", "file", shallow=False), {"op": "cache"},
                                   {"op": "cache", "clear": True}], [True, False, 1, 0]),
        dcase("test_cmpfiles", [q("cmpfiles", "same", names=["file"], shallow=False),
                                q("cmpfiles", "different", names=["file", "file2"])],
              [[["file"], [], []], [["file"], [], ["file2"]]]),
        dcase("test_cmpfiles_invalid_names", [q("cmpfiles", "same", names=["\0"])], [[[], [], ["\0"]]]),
        dcase("test_dircmp_identical_directories", [q("tree", "same", shallow=False)], None),
        dcase("test_dircmp_different_file", [q("report", "different"), q("report", "shallow", shallow=False)], [
            "diff left different\nOnly in different : ['file2']\nIdentical files : ['file']\nCommon subdirectories : ['subdir']\n",
            "diff left shallow\nDiffering files : ['file']\nCommon subdirectories : ['subdir']\n",
        ]),
        dcase("test_dircmp_different_directories", [q("tree", "mismatch", shallow=False),
                                                    q("tree", "different", "mismatch", shallow=False)], None),
        dcase("test_dircmp_shallow_same_file", [q("report", "shallow")],
              ["diff left shallow\nIdentical files : ['file']\nCommon subdirectories : ['subdir']\n"]),
    ]
    expected_report = ("diff left same\nIdentical files : ['file']\nCommon subdirectories : ['subdir']\n"
                       "\ndiff left/subdir same/subdir\n")
    held = [
        dcase("test_report_partial_closure", [q("partial", "same")], [expected_report]),
        dcase("test_report_full_closure", [q("full", "same")], [expected_report]),
    ]
    actual = ("__init__.py", "__main__.py", "_strptime.py")
    tree_files = {}
    for branch, revision in (("current", pin), ("previous", older)):
        for path in actual:
            tree_files[f"{branch}/{path}"] = content(
                repo, revision, "Lib/unittest/" + path if path != "_strptime.py" else "Lib/" + path)
    provenance = [f"CPython v3.13:Lib/{'unittest/' if path != '_strptime.py' else ''}{path}" for path in actual]
    provenance += [entry.replace("v3.13", "v3.12") for entry in provenance]
    for case in fixtures + held:
        case["origin"] = file + "/" + check(test, case["origin"])
    for case in fixtures + held:
        case["after"] = {}
        case["modes"] = {}
    held.append({
        "origin": "CPython-release-tree/unittest-and-strptime", "lineage": provenance,
        "files": tree_files, "dirs": [], "after": {}, "modes": {},
        "request": [q("cmpfiles", "previous", "current", names=list(actual), shallow=False)],
        "returns": [[["__main__.py"], ["__init__.py", "_strptime.py"], []]],
    })
    return fixtures, held
