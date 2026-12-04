"""Freeze dual-runtime JSON Schema validity witnesses and separate blind outcomes."""
import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCES = ROOT / "runs/transform-sources"
OUTPUT = ROOT / "runs/operational-json-schema"
PINS = {
    "json-schema-suite": ("json-schema-org/JSON-Schema-Test-Suite", "e2a68a15cd490750fd6b95e604e4054d7d978d1f", ("LICENSE",)),
    "schemastore": ("SchemaStore/schemastore", "58bedbf12e62e6fadb51a27a7b8ba335364653eb", ("LICENSE", "NOTICE")),
}
VALIDATORS = ("draft7", "2019-09", "2020-12")
DRAFTS = {
    "6": tuple(VALIDATORS), "7": tuple(VALIDATORS), "2019": ("2019-09", "2020-12"),
    "=2019": ("2019-09",), "2020": ("2020-12",), "3,<=7": ("draft7",), "6,<=7": ("draft7",),
}
HELD_GROUPS = {"contains": {3, 10, 12, 14, 16, 18, 19, 20}, "dependentRequired": {6, 7, 8}}
CONSUMERS = {
    "libman": ("draft7", ("definitions", "fileMapping", "properties", "libraries")),
    "jsone": ("2019-09", ()),
}


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(raw):
    return hashlib.sha256(raw if isinstance(raw, bytes) else dump(raw).encode()).hexdigest()


def git(cache, repo, *command):
    return subprocess.check_output(["git", "-C", str(cache / repo), *command])


def read(cache, repo, path):
    return git(cache, repo, "show", f"{PINS[repo][1]}:{path}")


def select(node, path):
    for part in path:
        node = node[part]
    return node


def assert_local(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key in {"$ref", "$dynamicRef", "$recursiveRef"} and (
                not isinstance(value, str) or not value.startswith("#")
            ):
                raise ValueError(f"unapproved reference {value!r}")
            assert_local(value)
    elif isinstance(node, list):
        for child in node:
            assert_local(child)


def native(checks):
    from jsonschema import Draft7Validator, Draft201909Validator, Draft202012Validator
    from referencing import Registry

    validators = dict(zip(VALIDATORS, (Draft7Validator, Draft201909Validator, Draft202012Validator), strict=True))
    for check in checks:
        assert_local(check["schema"])
    result = subprocess.run(
        ["node", str(HERE / "oracle.cjs")], input=dump(checks), capture_output=True,
        text=True, timeout=90,
    )
    if result.returncode:
        raise ValueError(result.stderr)
    ajv = json.loads(result.stdout)
    for check, actual in zip(checks, ajv["answers"], strict=True):
        expected = validators[check["draft"]](check["schema"], registry=Registry()).is_valid(check["data"])
        if actual is not expected:
            raise ValueError((check, actual, expected))
    return ajv["version"], ajv["answers"]


def check(draft, schema, data):
    return {"draft": draft, "schema": schema, "data": data}


def component_schema(node, keyword):
    keys = ("contains", "minContains", "maxContains") if keyword == "contains" else ("dependencies", "dependentRequired")
    return {key: node[key] for key in keys if key in node}


def data_for(cache):
    import yaml

    for keyword, held_groups in HELD_GROUPS.items():
        path = f"validation/tests/{keyword}.json"
        raw = read(cache, "json-schema-suite", path)
        for group, spec in enumerate(json.loads(raw)["tests"]):
            for draft in DRAFTS.get(spec["compatibility"], ()):
                for number, item in enumerate(spec["tests"]):
                    yield {
                        **check(draft, spec["schema"], item["data"]),
                        "id": f"suite/{keyword}/{group}/{number}/{draft}",
                        "lab": keyword, "upstream": item["valid"],
                        "split": "blind" if group in held_groups else "train",
                        "provenance": {"repo": "json-schema-suite", "path": path, "sha256": digest(raw),
                                       "group": group, "case": number, "compatibility": spec["compatibility"]},
                    }
    names = git(cache, "schemastore", "ls-tree", "-r", "--name-only", PINS["schemastore"][1]).decode().splitlines()
    for consumer, (draft, path) in CONSUMERS.items():
        file = f"src/schemas/json/{consumer}.json"
        raw = read(cache, "schemastore", file)
        schema = json.loads(raw)
        keyword = "contains" if consumer == "libman" else "dependentRequired"
        for name in names:
            if not name.startswith((f"src/test/{consumer}/", f"src/negative_test/{consumer}/")):
                continue
            fixture = read(cache, "schemastore", name)
            data = json.loads(fixture) if name.endswith(".json") else yaml.safe_load(fixture)
            active = data["libraries"] if consumer == "libman" else data
            yield {
                **check(draft, component_schema(select(schema, path), keyword), active),
                "id": f"consumer/{consumer}/{Path(name).name}",
                "lab": keyword, "split": "blind", "consumer": check(draft, schema, data),
                "consumer_path": path, "consumer_expected": name.startswith("src/test/"),
                "provenance": {"repo": "schemastore", "path": file, "sha256": digest(raw),
                               "instance": name, "instance_sha256": digest(fixture)},
            }


def plans(rows):
    checks = []
    for row in rows:
        draft, schema, data = row["draft"], row["schema"], row["data"]
        lab = row["lab"]
        indexes = {"scope": len(checks)}
        checks.append(check(draft, schema, data))
        indexes["component"] = len(checks)
        checks.append(check(draft, component_schema(schema, lab), data))
        if lab == "contains":
            indexes["children"] = []
            if isinstance(data, list) and "contains" in schema:
                for item in data:
                    indexes["children"].append(len(checks))
                    checks.append(check(draft, schema["contains"], item))
            indexes["sibling"] = len(checks)
            checks.append(check(draft, {key: schema[key] for key in schema if key not in component_schema(schema, lab)}, data))
        if "consumer" in row:
            indexes["consumer"] = len(checks)
            checks.append(row["consumer"])
        row["indexes"] = indexes
    return checks


def finish(rows, answers):
    for row in rows:
        indexes = row.pop("indexes")
        row["valid"] = answers[indexes["scope"]]
        if "upstream" in row and row["valid"] is not row["upstream"]:
            raise ValueError(f"upstream validity disagrees with both runtimes in {row['id']}")
        row["component_valid"] = answers[indexes["component"]]
        row["sibling_valid"] = answers[indexes["sibling"]] if "sibling" in indexes else True
        matches = [answers[n] for n in indexes.get("children", [])]
        clause = component_schema(row["schema"], row["lab"])
        if row["lab"] == "contains":
            row["operation"] = [row["draft"], "contains", {
                "present": "contains" in clause, "array": isinstance(row["data"], list),
                "matches": matches, **{k: clause[k] for k in ("minContains", "maxContains") if k in clause},
            }]
        else:
            row["operation"] = [row["draft"], "dependentRequired", {
                **clause, "keys": list(row["data"]) if isinstance(row["data"], dict) else None,
            }]
        if "consumer" in indexes:
            row["consumer_valid"] = answers[indexes["consumer"]]
            if row["consumer_valid"] is not row["consumer_expected"]:
                raise ValueError(f"consumer fixture disagrees with both runtimes in {row['id']}")


def substituted(row, verdict):
    result = deepcopy(row["consumer"])
    node = select(result["schema"], row["consumer_path"])
    for key in component_schema(node, row["lab"]):
        del node[key]
    node.setdefault("allOf", []).append(verdict)
    return result


def write_jsonl(path, rows):
    path.write_text("".join(dump(row) + "\n" for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    licenses = args.out / "licenses"
    licenses.mkdir(exist_ok=True)
    pins = {}
    for name, (repo, commit, files) in PINS.items():
        pins[name] = {"repo": repo, "commit": commit, "licenses": {}}
        for filename in files:
            raw = read(args.sources, name, filename)
            (licenses / f"{name}-{filename}").write_bytes(raw)
            pins[name]["licenses"][filename] = digest(raw)

    rows = list(data_for(args.sources))
    version, answers = native(plans(rows))
    finish(rows, answers)
    consumers = [row for row in rows if "consumer" in row]
    _, replaced = native([substituted(row, row["component_valid"]) for row in consumers])
    if replaced != [row["consumer_valid"] for row in consumers]:
        raise ValueError("native operation replacement changed consumer outcomes")
    programs = {
        mode: {digest([row["draft"], row["schema"]]) for row in rows if row["split"] == mode}
        for mode in ("train", "blind")
    }
    if programs["train"] & programs["blind"]:
        raise ValueError("schema overlaps public and blind panels")
    write_jsonl(args.out / "blind-inputs.jsonl", (
        {key: row[key] for key in ("id", "draft", "schema", "data", "lab")}
        for row in rows if row["split"] == "blind"
    ))
    for mode in ("train", "blind"):
        write_jsonl(args.out / f"{mode}.private.jsonl", (row for row in rows if row["split"] == mode))
    cross_draft = []
    for row in rows:
        # Apply the same upstream schema and instance under the earlier dialect.
        # The suite's expected outcome belongs to its declared compatibility only.
        if (row["split"] != "blind" or row["lab"] != "contains" or row["draft"] != "2019-09"
                or not any(key in row["schema"] for key in ("minContains", "maxContains"))):
            continue
        alternate = {key: value for key, value in row.items()
                     if key in {"split", "lab", "schema", "data", "provenance"}}
        alternate.update(draft="draft7", id=row["id"] + "/cross-draft")
        cross_draft.append(alternate)
    if {digest([row["draft"], row["schema"]]) for row in cross_draft} & programs["train"]:
        raise ValueError("cross-draft schema overlaps public programs")
    _, alternate_answers = native(plans(cross_draft))
    finish(cross_draft, alternate_answers)
    write_jsonl(args.out / "cross-draft.private.jsonl", cross_draft)
    (args.out / "native.json").write_text(dump({
        "pins": pins, "runtimes": {"python-jsonschema": importlib.metadata.version("jsonschema"), "Ajv": version},
        "consumers": len(consumers), "oracle_checks": len(answers) + len(replaced), "cross_draft_checks": len(alternate_answers),
        "cross_draft_records": [{"id": row["id"], "observation_sha256": digest(row)} for row in cross_draft], "records": [
            {"id": row["id"], "draft": row["draft"], "split": row["split"],
             "lab": row["lab"], "provenance": row["provenance"], "observation_sha256": digest(row)}
            for row in rows
        ],
    }) + "\n")
    print(f"{len(rows)} rows, {len(consumers)} complete consumer replays, {len(answers) + len(replaced)} dual-runtime checks, plus {len(alternate_answers)} same-schema cross-draft checks")


if __name__ == "__main__":
    main()
