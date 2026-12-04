"""Select original upstream INI inputs and assertions from the pinned test suite."""

import ast
from textwrap import dedent


def cases(test, example):
    tree = ast.parse(test)
    functions = {item.name: item for item in tree.body if isinstance(item, ast.FunctionDef)}
    token_table = next(item for item in tree.body
                       if isinstance(item, ast.AnnAssign) and item.target.id == "check_tokens").value

    def method(name, *args):
        return {"method": name, "args": list(args)}

    def file_case(name, path, text, provenance, check):
        return ({"id": name, "files": [{"path": path, "text": text}], "calls": [method("load", path)]},
                provenance, check)

    def test_nodes(test_name, call_name):
        return sorted((node for node in ast.walk(functions[test_name])
                       if isinstance(node, ast.Call) and
                       (isinstance(node.func, ast.Name) and node.func.id == call_name or
                        isinstance(node.func, ast.Attribute) and node.func.attr == call_name)),
                      key=lambda node: node.lineno)

    def returned(obs):
        return [call["return"] for call in obs["calls"]]

    yield file_case("readme-example", "example.ini", example, {"example.ini": "entire file"},
                    lambda obs: [s["name"] for s in returned(obs)[0]] == ["section1", "section2"])
    fixture = {"id": "tokenize-authored", "calls": []}
    expected = []
    for row in token_table.values:
        fixture["calls"].append(method("tokenize", "sample", ast.literal_eval(row.elts[0])))
        expected.append([[ast.literal_eval(arg) for arg in token.args] for token in row.elts[1].elts])
    yield fixture, {"testing/test_iniconfig.py": [token_table.lineno, token_table.end_lineno]}, (
        lambda obs: returned(obs) == expected)
    node = test_nodes("test_example_pypirc", "dedent")[0]
    yield ({"id": "pypirc-multiline", "calls": [method("load", "pypirc", dedent(ast.literal_eval(node.args[0])))]},
           {"testing/test_iniconfig.py": "test_example_pypirc"},
           lambda obs: returned(obs)[0][0]["items"][0]["value"] == "pypi\nother")
    node = test_nodes("test_iniconfig_from_file", "write_text")[0]
    yield file_case("test-from-file", "test.txt", ast.literal_eval(node.args[0]),
                    {"testing/test_iniconfig.py": "test_iniconfig_from_file"},
                    lambda obs: [s["name"] for s in returned(obs)[0]] == ["metadata"])
    for name in ("test_iniconfig_section_first", "test_iniconig_section_duplicate_fails",
                 "test_iniconfig_duplicate_key_fails", "test_iniconfig_lineof", "test_iter_file_order"):
        node = test_nodes(name, "IniConfig")[0]
        values = [ast.literal_eval(arg) for arg in node.args]
        values.extend(ast.literal_eval(item.value) for item in node.keywords if item.arg == "data")
        if name == "test_iniconfig_lineof":
            check = lambda obs: [[s["line"], s["items"][0]["line"]] for s in returned(obs)[0]] == [[1, 2], [3, 5]]
        elif name == "test_iter_file_order":
            check = lambda obs: [s["name"] for s in returned(obs)[0]] == ["section2", "section"]
        else:
            needle = {"test_iniconfig_section_first": "no section header defined",
                      "test_iniconig_section_duplicate_fails": "duplicate section",
                      "test_iniconfig_duplicate_key_fails": "duplicate name"}[name]
            check = lambda obs, needle=needle: needle in obs["calls"][0]["error"]["message"]
        yield {"id": name, "calls": [method("load", *values)]}, {"testing/test_iniconfig.py": name}, check

    for name, lineno in (("test_continuation_needs_perceeding_token", 1),
                         ("test_continuation_cant_be_after_section", 2),
                         ("test_section_cant_be_empty", 1)):
        node = test_nodes(name, "parse_a_error")[0]
        yield ({"id": name, "calls": [method("tokenize", "sample", ast.literal_eval(node.args[0]))]},
               {"testing/test_iniconfig.py": name},
               lambda obs, lineno=lineno: obs["calls"][0]["error"]["message"].startswith(f"sample:{lineno}: "))

    node = test_nodes("test_iniconfig_get_missing", "IniConfig")[0]
    values = [ast.literal_eval(arg) for arg in node.args]
    values.extend(ast.literal_eval(item.value) for item in node.keywords if item.arg == "data")
    yield ({"id": "lookup-default", "calls": [method("lookup", *values, "section", "int"),
                                              method("lookup", *values, "section", "missing", 1),
                                              method("lookup", *values, "section", "missing")]},
           {"testing/test_iniconfig.py": "test_iniconfig_get_missing"},
           lambda obs: returned(obs) == ["1", 1, None])
    node = functions["test_iscommentline_true"]
    decorator = node.decorator_list[0]
    yield ({"id": "comment-characters", "calls": [method("iscommentline", item)
                                                  for item in ast.literal_eval(decorator.args[1])]},
           {"testing/test_iniconfig.py": "test_iscommentline_true"},
           lambda obs: all(returned(obs)))
