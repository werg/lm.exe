"""Harvest path queries from PathSpec's authored tests and Black's fixtures."""
import ast
import subprocess


def read(repo, revision, path):
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{revision}:{path}"]).decode()


def source_functions(repo, revision, path):
    tree = ast.parse(read(repo, revision, path))
    return {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}


def rows_from_loop(function, targets):
    """Read the authored tuple/list in the named loop."""
    for node in ast.walk(function):
        if not isinstance(node, ast.For) or not isinstance(node.target, ast.Tuple):
            continue
        if [item.id for item in node.target.elts] == targets:
            return ast.literal_eval(node.iter)
    raise ValueError(f"{function.name}: missing authored parameter table {targets}")


def call(method, *args):
    return {"method": method, "args": list(args)}


def training(repo, revision):
    def group(name, path, calls, passes):
        return {"id":name, "calls":calls}, {path:name}, passes

    path = "tests/test_09_gitignore_ancestor_negation.py"
    tests = source_functions(repo, revision, path)
    cases = rows_from_loop(tests["test_excluded_ancestor"], ["lines", "paths"])
    calls = [call("check", "git", lines, paths) for lines, paths in cases]
    yield group("test_excluded_ancestor", path, calls, lambda obs: all(
        result["return"] == [{"file":file, "include":True, "index":0} for file in files]
        for (_, files), result in zip(cases, obs["calls"], strict=True)
    ))
    reincluded = rows_from_loop(tests["test_reincluded_ancestors"], ["lines", "path"])
    yield group("test_reincluded_ancestors", path, [call("select", "git", lines, [file])
                for lines, file in reincluded], lambda obs: all(row["return"] == [] for row in obs["calls"]))

    path = "tests/test_07_gitignore_end_anchor.py"
    tests = source_functions(repo, revision, path)
    samples = rows_from_loop(tests["test_pattern_filename_end"], ["source", "filename"])
    for syntax in ("git", "gitignore", "gitwildmatch"):
        queries = [call("select", syntax, [line], [file, file + "\n"], {"separators":["/"]}) for line, file in samples]
        yield group("test_pattern_filename_end/" + syntax, path, queries, lambda obs, samples=samples: all(
            row["return"] == [file] for (_, file), row in zip(samples, obs["calls"], strict=True)
        ))

    path = "tests/test_08_gitignore_bracket_slash.py"
    tests = source_functions(repo, revision, path)
    samples = rows_from_loop(tests["test_pattern_separator"], ["bracket", "matched"])
    for syntax in ("gitignore", "gitwildmatch", "git"):
        queries = [call("select", syntax, ["a" + bracket + "b"], ["a" + char + "b" for char in matched + "/"])
                   for bracket, matched in samples]
        yield group("test_pattern_separator/" + syntax, path, queries, lambda obs, samples=samples: all(
            row["return"] == ["a" + char + "b" for char in matched]
            for (_, matched), row in zip(samples, obs["calls"], strict=True)
        ))

    path = "tests/test_05_pathspec.py"
    tests = source_functions(repo, revision, path)
    names = ("test_01_check_file_1_include", "test_01_check_file_2_exclude", "test_01_check_file_3_unmatch")
    names = {name: tests[name] for name in names}
    for node in names.values():
        native = next(c for c in ast.walk(node) if isinstance(c, ast.Call) and
                      isinstance(c.func, ast.Name) and c.func.id == "CheckResult")
        file, included, index = [ast.literal_eval(arg) for arg in native.args]
        lines = next(ast.literal_eval(c.args[1]) for c in ast.walk(node)
                     if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                     and c.func.attr == "parameterize_from_lines")
        yield group(node.name, path, [call("check", "gitignore", lines, [file])], lambda obs, file=file, included=included, index=index:
                    obs["calls"] == [{"return":[{"file":file, "include":included, "index":index}]}])

    path = "tests/test_07_specs.py"
    tests = source_functions(repo, revision, path)
    function = tests["test_01_match_files_preserves_path_objects"]
    files = [ast.literal_eval(c.args[0]) for c in ast.walk(function)
             if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == "Path"]
    for syntax in ("git", "gitignore"):
        yield group("test_01_match_files_preserves_path_objects/" + syntax, path,
                    [call("select", syntax, ["*.txt"], files), call("select", syntax, ["*.txt"], files, {"negate":True})],
                    lambda obs, files=files: obs["calls"] == [{"return":[files[0], files[2], files[3]]}, {"return":[files[1]]}])

    path = "tests/test_07_gitignore_end_anchor.py"
    yield group("test_backend_literal_backslash", path,
                [call("select", "gitwildmatch", [r"foo\\Z"], [r"foo\Z", r"foo\z"], {"separators":["/"]})],
                lambda obs: obs["calls"] == [{"return":[r"foo\Z"]}])

    path = "tests/test_08_gitignore_bracket_slash.py"
    tests = source_functions(repo, revision, path)
    samples = rows_from_loop(tests["test_posix_like_body"], ["line", "char"])
    for syntax in ("git", "gitignore"):
        queries = [call("select", syntax, [line, "x" + line],
                        ["a", char, "xa", "x" + char, "dir/a", "b", "xb", line]) for line, char in samples]
        yield group("test_posix_like_body/" + syntax, path, queries, lambda obs, samples=samples: all(
            row["return"] == ["a", char, "xa", "x" + char, "dir/a"]
            for (_, char), row in zip(samples, obs["calls"], strict=True)
        ))

    path = "tests/test_06_gitignore.py"
    tests = source_functions(repo, revision, path)
    stream = tests["test_1_stream_lines"]
    product = next(n for n in ast.walk(stream) if isinstance(n, ast.Call) and
                   isinstance(n.func, ast.Attribute) and n.func.attr == "product")
    suffixes, endings = map(ast.literal_eval, product.args)
    for i, suffix in enumerate(suffixes):
        for j, ending in enumerate(endings):
            name = "foo" + suffix
            calls = [call("fromFile", "git", "rules", [name, "foo"])]
            fixture = {"id":f"{stream.name}/{i}/{j}", "calls":calls,
                       "files":[{"path":"rules", "text":name + ending}]}
            yield fixture, {path:stream.name}, lambda obs, name=name: obs["calls"] == [{"return":[
                {"file":name,"include":True,"index":0}, {"file":"foo","include":None,"index":None},
            ]}]


def black(repo, revision):
    source = "tests/test_black.py"
    tests = source_functions(repo, revision, source)
    for dirname, method in (
        ("gitignore_used_on_multiple_sources", "test_gitignore_used_on_multiple_sources"),
        ("ignore_directory_gitignore_tests", "test_gitignore_that_ignores_directory"),
    ):
        node = tests[method]
        assignment = next(n for n in node.body if isinstance(n, ast.Assign) and
                          any(isinstance(t, ast.Name) and t.id == "expected" for t in n.targets))
        selected = []
        for element in assignment.value.elts:
            parts = []
            while isinstance(element, ast.BinOp):
                parts.append(ast.literal_eval(element.right))
                element = element.left
            selected.append("/".join(reversed(parts)))
        prefix = "tests/data/" + dirname + "/"
        paths = subprocess.check_output(["git", "-C", str(repo), "ls-tree", "-r", "--name-only",
                                         revision, "--", prefix], text=True).splitlines()
        files = {path.removeprefix(prefix):read(repo, revision, path) for path in paths}
        paths_of_interest = [path for path in files if path.endswith(".py")]
        fixture = {"id":method, "calls":[call("fromFile", "gitwildmatch", "source/.gitignore", paths_of_interest),
                    call("checkTree", "gitwildmatch", "source/.gitignore", "source")],
                   "files":[{"path":"source/" + path, "text":body} for path, body in sorted(files.items())],
                   "dirs":sorted({"source", *("source/" + path.rsplit("/", 1)[0] for path in files if "/" in path)})}
        def assert_authored(obs, selected=selected):
            queries, tree = [row["return"] for row in obs["calls"]]
            expected = sorted(selected)
            return sorted(x["file"] for x in queries if not x["include"]) == expected and sorted(
                x["file"] for x in tree if x["file"].endswith(".py") and not x["include"]) == expected
        yield fixture, {source:method, **{path: "fixture" for path in paths}}, assert_authored
