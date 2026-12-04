"""Freeze JMESPath observations from independent sandboxed native interpreters."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

from tinker_multimodal.semantic_json import observation
from tinker_multimodal.transform_cli import invoke

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCES = ROOT / "runs/transform-sources"
OUTPUT = ROOT / "runs/operational-jmespath"
PINS = {
    "jmespath.py": ("jmespath/jmespath.py", "2812594e69d43098ef60f81f4efc404c071b0418", "MIT", "LICENSE"),
    "jmespath.js": ("jmespath/jmespath.js", "f5f85697449b517f3f41969192a1d9367c4a0465", "Apache-2.0", "LICENSE"),
    "jmespath.test": ("jmespath/jmespath.test", "53abcc37901891cf4308fcd910eab287416c4609", None, None),
    "jmespath-botocore": ("boto/botocore", "50f1047c9b84c8dcbc43441dc52c58250acafa79", "Apache-2.0", "LICENSE.txt"),
    "jmespath-awscli": ("aws/aws-cli", "dc5bac441d88ec3ea1e9717c23b7f957dbf9210c", "Apache-2.0", "LICENSE.txt"),
}
FILES = ("basic", "boolean", "current", "filters", "indices", "literal", "multiselect", "pipe", "wildcard")
NODES = {
    "field", "index", "current", "identity", "literal", "subexpression", "index_expression", "pipe",
    "comparator", "and_expression", "or_expression", "not_expression", "multi_select_dict",
    "multi_select_list", "key_val_pair", "flatten", "projection", "value_projection", "filter_projection",
}
OPERATIONS = {"flatten", "projection", "value_projection", "filter_projection"}


def dump(obj):
    # Preserve the input object's observed member traversal order for wildcard cases.
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(raw):
    return hashlib.sha256(raw if isinstance(raw, bytes) else raw.encode()).hexdigest()


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(dump(data) + "\n")
    temporary.replace(path)


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def store_rows(path, data):
    path.write_text("".join(dump(row) + "\n" for row in data))


def git(cache, pin, *args):
    return subprocess.check_output(["git", "-C", str(cache / pin), *args])


def blob(cache, pin, path):
    return git(cache, pin, "show", f"{PINS[pin][1]}:{path}")


def types(node):
    result = {node["type"]}
    for child in node.get("children", []):
        result.update(types(child))
    return result


def same(left, right):
    return observation(dump(left).encode()) == observation(dump(right).encode())


def compliance(cache):
    for name in FILES:
        path = f"test/compliance/{name}.json"
        data = blob(cache, "jmespath.js", path)
        standalone = blob(cache, "jmespath.test", f"tests/{name}.json")
        for group, spec in enumerate(json.loads(data)):
            for position, row in enumerate(spec["cases"]):
                if "result" not in row:
                    continue
                yield {
                    "id": f"compliance/{name}/{group}/{position}", "query": row["expression"], "data": spec["given"],
                    "upstream": row["result"], "split": "public",
                    "source": {"pin": "jmespath.js", "path": path, "sha256": sha(data),
                               "standalone_sha256": sha(standalone), "group": group, "case": position},
                }


def binding(fn, key):
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and any(
            ast.unparse(target) == key for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"{fn.name}: missing {key} upstream fixture")


def botocore(cache):
    path = "tests/unit/test_paginate.py"
    raw = blob(cache, "jmespath-botocore", path)
    cls = next(node for node in ast.parse(raw).body if isinstance(node, ast.ClassDef) and node.name == "TestSearchOverResults")
    setup = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "setUp")
    pages = binding(setup, "responses")
    for test in (n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")):
        search = next(n for n in ast.walk(test) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "search")
        assertion = next(n for n in ast.walk(test) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "assertEqual")
        query, aggregate = ast.literal_eval(search.args[0]), ast.literal_eval(assertion.args[0])
        for page, data in enumerate(pages):
            yield {
                "id": f"botocore/{test.name}/{page}", "query": query, "data": data, "split": "blind",
                "aggregate": aggregate, "page_group": test.name,
                "source": {"pin": "jmespath-botocore", "path": path, "sha256": sha(raw), "line": search.lineno, "page": page},
            }


def aws_cli(cache):
    path = "tests/functional/test_output.py"
    raw = blob(cache, "jmespath-awscli", path)
    named_tests = {"test_yaml_stream_uses_query", "test_yaml_stream_uses_query_across_each_response"}
    for test in (n for n in ast.walk(ast.parse(raw)) if isinstance(n, ast.FunctionDef) and n.name in named_tests):
        cmd = shlex.split(binding(test, "cmdline"))
        query = cmd[cmd.index("--query") + 1]
        pages = binding(test, "self.parsed_responses")
        assertion = next(n for n in ast.walk(test) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                         and n.func.attr == "assert_yaml_response_equal")
        expected = ast.literal_eval(assertion.args[1])
        for index, (data, value) in enumerate(zip(pages, expected, strict=True)):
            yield {
                "id": f"aws-cli/{test.name}/{index}", "query": query, "data": data, "split": "blind", "upstream": value,
                "source": {"pin": "jmespath-awscli", "path": path, "sha256": sha(raw), "line": test.lineno, "page": index},
            }


def oracle(cache, records):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for file in git(cache, "jmespath.py", "ls-tree", "-r", "--name-only", PINS["jmespath.py"][1], "jmespath").decode().splitlines():
            if file.endswith(".py"):
                target = root / file
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(blob(cache, "jmespath.py", file))
        (root / "jmespath.js").write_bytes(blob(cache, "jmespath.js", "jmespath.js"))
        for file in ("python_oracle.py", "javascript_oracle.cjs"):
            (root / file).write_bytes((HERE / file).read_bytes())
        mounts = ["--ro-bind", "/usr", "/usr", "--ro-bind", tmp, "/input", "--dev", "/dev", "--tmpfs", "/tmp"]
        for alias in ("/bin", "/lib", "/lib64"):
            path = Path(alias)
            if path.is_symlink():
                mounts.extend(["--symlink", os.readlink(path), alias])
            elif path.exists():
                mounts.extend(["--ro-bind", alias, alias])
        inputs = dump([[r["query"], r["data"]] for r in records]).encode()
        outcomes = []
        for cmd in (["/usr/bin/python3", "-B", "/input/python_oracle.py"], ["/usr/bin/node", "/input/javascript_oracle.cjs"]):
            status, stdout, stderr, _ = invoke(mounts, cmd, cwd="/input", stdin=inputs, seconds=20, memory_mb=1792)
            if status:
                raise ValueError(stderr[:500].decode(errors="replace"))
            outcomes.append(json.loads(stdout))
        return outcomes


def build(args):
    args.out.mkdir(parents=True, exist_ok=True)
    license_dir = args.out / "licenses"
    license_dir.mkdir(exist_ok=True)
    provenance = {}
    for name, (repo, commit, license, path) in PINS.items():
        raw = blob(args.sources, name, path) if path else None
        if raw:
            (license_dir / name).write_bytes(raw)
        provenance[name] = {"repo": repo, "commit": commit, "license": license, "license_file": path,
                            "license_sha256": sha(raw) if raw else None}
        if name == "jmespath-botocore":
            notice = blob(args.sources, name, "NOTICE")
            (license_dir / f"{name}-NOTICE").write_bytes(notice)
            provenance[name]["notice_sha256"] = sha(notice)
    records = [*compliance(args.sources), *botocore(args.sources), *aws_cli(args.sources)]
    python, js = oracle(args.sources, records)
    qualified, rejected, aggregates = [], {}, {}
    consumers = {r["query"] for r in records if r["split"] == "blind"}
    for row, left, right in zip(records, python, js, strict=True):
        if "value" not in left or "value" not in right or not same(left["value"], right["value"]):
            rejected[row["id"]] = "native_error_or_disagreement"
            continue
        if "upstream" in row and not same(row["upstream"], left["value"]):
            rejected[row["id"]] = "both_runtimes_differ_from_fixture"
            continue
        if row["split"] == "public" and row["query"] in consumers:
            rejected[row["id"]] = "query_reused_by_consumer"
            continue
        syntax = left["syntax"]
        observed_types = types(syntax)
        if observed_types - NODES or (row["split"] == "public" and not observed_types & OPERATIONS):
            rejected[row["id"]] = "outside_projection_fragment"
            continue
        value = left["value"]
        qualified.append({**row, "syntax": syntax, "expected": value})
        if "aggregate" in row:
            collection = aggregates.setdefault(row["page_group"], {"observed": [], "upstream": row["aggregate"]})
            collection["observed"].extend(value if isinstance(value, list) else [value])
    if len(aggregates) != 4 or any(not same(record["observed"], record["upstream"]) for record in aggregates.values()):
        raise ValueError("native page queries disagree with the upstream paginator assertions")
    if len([r for r in qualified if r["split"] == "blind"]) != len([r for r in records if r["split"] == "blind"]):
        raise ValueError("a consumer row did not qualify")
    public = [r for r in qualified if r["split"] == "public"]
    blind = [r for r in qualified if r["split"] == "blind"]
    store_rows(args.out / "public.jsonl", public)
    store_rows(args.out / "blind.private.jsonl", blind)
    store_rows(args.out / "blind-inputs.jsonl", [
        {key: r[key] for key in ("id", "query", "data", "syntax")} for r in blind
    ])
    write(args.out / "native.json", {
        "pins": provenance, "public": len(public), "blind": len(blind), "tested": len(records),
        "rejected": rejected, "paginator_assertions": len(aggregates),
        "panel_sha256": {file: sha((args.out / file).read_bytes())
                         for file in ("public.jsonl", "blind-inputs.jsonl", "blind.private.jsonl")},
        "source_receipts": [{"id": row["id"], "source": row["source"], "row_sha256": sha(dump(row))}
                            for row in qualified],
    })
    print(len(public), len(blind), len(rejected), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
