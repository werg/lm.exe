#!/usr/bin/env python3
"""Replay real OpenAPI local references and top-level Git attributes patterns."""
import argparse
from collections import Counter
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
PINS = json.loads((ROOT / "pins.json").read_text())
FORMATS = {"host-js": "host", "lm.pseudo/1": "pseudo"}
SPECS = {
    "pointer": (
        "Implement local OpenAPI JSON Pointer references. The reference starts with '#/'. "
        "Split the remaining text on '/', decode ~1 as '/' then ~0 as '~', and traverse each "
        "own property or decimal array index. Return the referenced JSON value. The input corpus "
        "contains percent-free, resolving references. Export a synchronous function (reference, document)."
    ),
    "attributes": (
        "Implement the top-level .gitattributes pattern matching subset found in the examples. "
        "An initial slash anchors the pattern at the root and is removed. A pattern with any slash "
        "matches from the root. A slashless pattern is matched against the basename of a tracked file. "
        "* matches zero or more non-slash characters, ? one non-slash character, bracket classes "
        "match one listed letter, **/ at a segment boundary matches zero or more complete directories "
        "and terminal /** matches descendants. Only matches of the entire relative path or basename "
        "are accepted. Export a synchronous function (pattern, paths) returning one Boolean per path."
    ),
}
MISSING = object()
SYSTEM = "Follow the task contract. Place only the executable source or JSON requested in the final answer."
PATTERN = re.compile(r"(?:[A-Za-z0-9._/+?*-]|\[[A-Za-z0-9]+\])+")


def digest(value):
    return hashlib.sha256(value).hexdigest()


def command(argv, cwd=None, *, input=None, env=None):
    return subprocess.run(argv, cwd=cwd, input=input, env=env, capture_output=True,
                          check=True, timeout=90).stdout


def write_jsonl(path, rows):
    with path.open("w") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)


def prepare(name, pin, cache):
    source = cache / name
    if not (source / ".git").is_dir():
        source.mkdir(parents=True, exist_ok=True)
        command(["git", "init", "-q"], source)
    if subprocess.run(["git", "cat-file", "-e", pin["sha"] + "^{commit}"], cwd=source,
                      capture_output=True, timeout=30).returncode:
        command(["git", "fetch", "--depth=1", pin["source"], pin["sha"]], source)
    return source


def blob(source, pin, path):
    return command(["git", "show", f"{pin['sha']}:{path}"], source)


def provenance(pin, notice, file_name, data):
    return {"source": pin["source"], "revision": pin["sha"], "license": pin["license"],
            "license_path": pin["notice"], "license_sha256": digest(notice),
            "path": file_name, "source_sha256": digest(data)}


def references(value, location=()):
    if isinstance(value, dict):
        reference = value.get("$ref")
        if isinstance(reference, str) and reference.startswith("#/") and "%" not in reference:
            yield reference, location + ("$ref",)
        for key, child in value.items():
            yield from references(child, location + (key,))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from references(child, location + (index,))


def project(document, tokens):
    # Retain exact keys and the referenced subtree. Preserve array indices.
    if not tokens:
        return document
    head, *rest = tokens
    if isinstance(document, list):
        index = int(head)
        return [None] * index + [project(document[index], rest)]
    return {head: project(document[head], rest)}


def pointer_cases(name, pin, source, notice):
    import jsonpointer

    version = command(["jq", "--version"]).decode().strip()
    for file_name in pin["files"]:
        data = blob(source, pin, file_name)
        document = json.loads(data)
        source_info = provenance(pin, notice, file_name, data)
        eligible = {}
        for reference, location in references(document):
            eligible.setdefault(reference, location)
        ordered = sorted(eligible, key=lambda reference: digest(reference.encode()))
        for reference in ordered[:8]:
            try:
                native = jsonpointer.resolve_pointer(document, reference[1:])
            except jsonpointer.JsonPointerException:
                continue
            pointer_tokens = jsonpointer.JsonPointer(reference[1:]).parts
            selected = project(document, pointer_tokens)
            if len(json.dumps(selected)) > 8_000:
                continue
            jq_path = []
            node = document
            for token in pointer_tokens:
                key = int(token) if isinstance(node, list) else token
                jq_path.append(key)
                node = node[key]
            jq_value = json.loads(command(["jq", "-c", "--argjson", "at", json.dumps(jq_path), "getpath($at)"],
                                          input=data))
            if canonical(jq_value) != canonical(native) or canonical(jsonpointer.resolve_pointer(selected, reference[1:])) != canonical(native):
                raise ValueError(f"Native or projection mismatch on {name}/{file_name}/{reference}")
            yield {"id": f"{name}/{file_name}/{reference}", "family": "pointer", "split": pin["split"],
                   "provenance": {**source_info, "reference_location": list(eligible[reference])},
                   "args": [reference, selected], "expected": native, "oracle": [version, "CPython jsonpointer"]}


def attribute_outcomes(temp, pattern, paths):
    # The temporary one-rule file isolates the source pattern from overriding
    # rules and from callers' global Git configuration.
    (temp / ".gitattributes").write_text(f"{pattern} probe-match\n")
    env = {"PATH": os.defpath, "HOME": str(temp), "GIT_CONFIG_NOSYSTEM": "1", "GIT_ATTR_NOSYSTEM": "1"}
    result = command(["git", "-c", "core.attributesFile=/dev/null", "check-attr", "--stdin", "-z",
                      "probe-match"], temp, input=("\0".join(paths) + "\0").encode(), env=env)
    entries = result.decode().split("\0")[:-1]
    expected = []
    for path, (name, attribute, value) in zip(paths, zip(entries[::3], entries[1::3], entries[2::3]), strict=True):
        if name != path or attribute != "probe-match" or value not in {"set", "unspecified"}:
            raise ValueError(f"Unexpected Git attribute observation for {path}")
        expected.append(value == "set")
    return expected


def attributes_cases(name, pin, source, notice):
    data = blob(source, pin, ".gitattributes")
    entries = command(["git", "ls-tree", "-r", "-z", pin["sha"]], source).split(b"\x00")[:-1]
    paths = []
    for entry in entries:
        metadata, raw_path = entry.split(b"\t", 1)
        if metadata.startswith((b"100644 ", b"100755 ")):
            path = raw_path.decode("utf-8", errors="ignore")
            if path.encode("utf-8") == raw_path and "\n" not in path:
                paths.append(path)
    tracked_digest = digest("\0".join(paths).encode())
    source_info = provenance(pin, notice, ".gitattributes", data)
    version = command(["git", "--version"]).decode().strip()
    seen = set()
    with tempfile.TemporaryDirectory(prefix="lm-attributes-oracle-") as work:
        temp = Path(work)
        command(["git", "init", "-q"], temp)
        for line_num, line in enumerate(data.decode().splitlines(), 1):
            fields = line.split()
            if len(fields) < 2:
                continue
            pattern = fields[0]
            if pattern in seen or not PATTERN.fullmatch(pattern) or pattern.endswith("/"):
                continue
            seen.add(pattern)
            outputs = attribute_outcomes(temp, pattern, paths)
            hits = [path for path, found in zip(paths, outputs) if found]
            misses = [path for path, found in zip(paths, outputs) if not found]
            if not hits or not misses:
                continue
            rank = lambda path: digest((pattern + "\0" + path).encode())
            sampled = sorted(sorted(hits, key=rank)[:8] + sorted(misses, key=rank)[:8], key=rank)
            native = attribute_outcomes(temp, pattern, sampled)
            yield {"id": f"{name}/.gitattributes/{line_num}", "family": "attributes", "split": pin["split"],
                   "provenance": {**source_info, "line": line_num, "tracked_paths_sha256": tracked_digest},
                   "args": [pattern, sampled], "expected": native, "oracle": [version, "git check-attr"]}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def execute(format_name, source, programs):
    stdin = json.dumps({"format": format_name, "source": source, "programs": [row["args"] for row in programs]})
    completed = subprocess.run(["node", str(ROOT / "apply.mjs")], input=stdin, encoding="utf-8",
                               capture_output=True, check=True, timeout=240)
    return json.loads(completed.stdout)


def scores(cases, predictions):
    outcomes = [
        {"id": case["id"], "passed": prediction is not MISSING and canonical(prediction) == canonical(case["expected"])}
        for case, prediction in zip(cases, predictions, strict=True)
    ]
    return {"matched": sum(case["passed"] for case in outcomes), "cases": len(cases),
            "failures": [case["id"] for case in outcomes if not case["passed"]]}


def baseline(case):
    program, argument = case["args"]
    if case["family"] == "attributes":
        return [fnmatch.fnmatchcase(path, program) for path in argument]
    return argument.get(program.removeprefix("#/")) if isinstance(argument, dict) else None


def prompt(family, format_name, examples):
    syntax = ("Return a JavaScript module." if format_name == "host-js" else
              "Return a JavaScript-shaped lm.pseudo/1 module. Use const bindings, if, function expressions, "
              "calls, string and array methods, returns, and recursion.")
    data = [{"arguments": row["args"], "result": row["expected"]} for row in examples]
    return SPECS[family] + "\n\n" + syntax + " Assign the function to module.exports.\n\n" + json.dumps(data)


def application_prompt(case, source=None):
    context = SPECS[case["family"]] if source is None else "Apply this previously encoded interpreter.\n\n" + source
    return context + "\n\nReturn only the JSON result. Arguments: " + json.dumps(case["args"])


def training(family, format_name, source, artifact_digest, programs):
    task = f"{family}/encode/{format_name}"
    yield {"id": task, "task_mode": "interpreter_encode", "split": "train", "lang": family,
           "provenance": [row["provenance"] for row in programs[:3]], "artifact_digest": artifact_digest,
           "messages": [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": prompt(family, format_name, programs[:3])},
                        {"role": "assistant", "content": source}]}
    for program in programs:
        task = f"{family}/apply/{format_name}/{program['id']}"
        yield {"id": task, "task_mode": "interpreter_apply", "split": "train", "lang": family,
               "provenance": [program["provenance"]], "artifact_digest": artifact_digest,
               "messages": [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": application_prompt(program, source)},
                            {"role": "assistant", "content": json.dumps(program["expected"], ensure_ascii=False)}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = []
    for name, pin in PINS.items():
        source = prepare(name, pin, args.sources)
        notice = blob(source, pin, pin["notice"])
        generate = pointer_cases if "files" in pin else attributes_cases
        cases.extend(generate(name, pin, source, notice))
    write_jsonl(args.out / "public.jsonl", [row for row in cases if row["split"] == "public"])
    write_jsonl(args.out / "blind.jsonl", [row for row in cases if row["split"] == "blind"])
    report = {"counts": dict(sorted(Counter(row["family"] + "/" + row["split"] for row in cases).items())),
              "pins": PINS, "matrix": {}, "notes": [
                  "Reference artifacts were authored by the experimenter and executed through shared Apply.",
                  "Baselines are deterministic incomplete semantics on the same blind programs.",
                  "Documents are projected to the original pointer path and data, checked against the full native input.",
              ]}
    train = []
    for family in SPECS:
        public, blind = ([row for row in cases if row["family"] == family and row["split"] == split]
                         for split in ("public", "blind"))
        if not public or not blind:
            raise RuntimeError(f"No {family} programs in a split")
        assert {row["provenance"]["source"] for row in public}.isdisjoint(row["provenance"]["source"] for row in blind)
        matrix = report["matrix"][family] = {"direct-incomplete": scores(blind, [baseline(case) for case in blind])}
        for format_name, extension in FORMATS.items():
            source = (ROOT / f"{family}.{extension}.js").read_text()
            observed = execute(format_name, source, public + blind)
            predictions = [result.get("value", MISSING) for result in observed["results"]]
            matrix[format_name] = {"artifact_digest": observed["artifact_digest"],
                                   "public": scores(public, predictions[:len(public)]),
                                   "blind": scores(blind, predictions[len(public):])}
            if matrix[format_name]["public"]["failures"] or matrix[format_name]["blind"]["failures"]:
                raise RuntimeError(f"{family}/{format_name} reference mismatch: {matrix[format_name]}")
            train.extend(training(family, format_name, source, observed["artifact_digest"], public))
    report["training_rows"] = len(train)
    write_jsonl(args.out / "train.jsonl", train)
    write_jsonl(args.out / "blind-prompts.jsonl", [
        {"id": row["id"], "family": row["family"], "prompt": application_prompt(row)}
        for row in cases if row["split"] == "blind"
    ])
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
