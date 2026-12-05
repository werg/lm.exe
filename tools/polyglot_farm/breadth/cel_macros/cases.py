"""Extract complete upstream expressions and original policy activations."""
from hashlib import sha256
import json
import re
import shlex

import yaml


def case(repos, project, path, title, program, input_=None, *, scope="suite", **extra):
    return {"project": project, "source_path": path, "source_location": title,
            "fixture_sha256": sha256((repos / project / path).read_bytes()).hexdigest(),
            "program": program.strip(), "input": input_ or {}, "scope": scope, **extra}


def conformance(repos):
    project, path = "cel-spec", "tests/simple/testdata/macros.textproto"
    data = (repos / project / path).read_text()
    for section in re.split(r"^section \{", data, flags=re.M)[1:]:
        family = re.search(r'name: "([^"]+)"', section)[1]
        for test in re.split(r"^  test\s*\{", section, flags=re.M)[1:]:
            title = re.search(r'name: "([^"]+)"', test)[1]
            program = json.loads(re.search(r'^    expr:\s*("(?:[^"\\]|\\.)*")', test, re.M)[1])
            # This profile represents string-keyed maps only.
            if re.search(r"[,\{]\s+?[0-9]+\s*:", program) or re.match(r"^!?\{\d+:", program):
                continue
            if re.search(r"\beval_error\s*[:{]", test):
                reference = {"error": "eval"}
            elif match := re.search(r"bool_value:\s*(true|false)", test):
                reference = {"value": match[1] == "true"}
            elif "list_value" in test:
                values = re.findall(r"values:\s*\{\s*(?:int64_value:\s*(-?\d+)|string_value:\s*(\"[^\"]*\"))", test)
                reference = {"value": [int(number) if number else json.loads(text) for number, text in values]}
            else:
                raise ValueError(f"{family}/{title} has no supported authored answer")
            yield case(repos, project, path, f"{family}/{title}", program, family=family, authored=reference)


def required_labels(repos):
    project = "cel-go"
    src = "policy/testdata/required_labels/policy.yaml"
    fixture = "policy/testdata/required_labels/tests.yaml"
    policy = yaml.safe_load((repos / project / src).read_text())
    rule = next(rule for rule in policy["rule"]["variables"] if rule["name"] == "missing")
    fixture_digest = sha256((repos / project / fixture).read_bytes()).hexdigest()
    for section in yaml.safe_load((repos / project / fixture).read_text())["section"]:
        for test in section["tests"]:
            values = {key: value["value"] for key, value in test["input"].items()}
            values["variables"] = {"want": values.pop("spec")["labels"]}
            names = re.search(r'labels: \[\\"([^"\\]+)\\"\]', test["output"])
            answer = [names[1]] if section["name"] == "missing" and names else []
            yield case(repos, project, src, f"{section['name']}/{test['name']}", rule["expression"], values,
                       scope="policy", family="filter", activation_path=fixture,
                       activation_sha256=fixture_digest, authored={"value": answer})


def admission(repos):
    project = "cel-go"
    src = "policy/testdata/k8s/policy.yaml"
    fixture = "policy/testdata/k8s/tests.yaml"
    data = yaml.safe_load((repos / project / src).read_text())["spec"]
    fixture_digest = sha256((repos / project / fixture).read_bytes()).hexdigest()
    for section in yaml.safe_load((repos / project / fixture).read_text())["section"]:
        for test in section["tests"]:
            resource = {key.split(".", 1)[1]: value["value"] for key, value in test["input"].items()}
            labels = resource["labels"]
            # Bind the two upstream optional-selection variables before evaluating the validation.
            variables = {"env": labels.get("environment", "prod"),
                         "break_glass": labels.get("break_glass", "false") == "true"}
            yield case(repos, project, src, test["name"], data["validations"][0]["expression"],
                       {"resource": resource, "variables": variables}, scope="policy", family="all",
                       activation_path=fixture, activation_sha256=fixture_digest, authored={"value": False})


def demo(repos):
    project, path = "cel-python", "demo/C7N_Rewrite.ipynb"
    raw = json.loads((repos / project / path).read_text())
    command = next("".join(cell["source"]) for cell in raw["cells"]
                   if "celdemo.py --cel 'Resource.Tags.filter" in "".join(cell.get("source", ()))
                   and "".join(cell["source"]).strip().endswith("*.json"))
    argv = shlex.split(command)
    program = argv[argv.index("--cel") + 1]
    for name in ("resource1.json", "resource.json"):
        fixture = "demo/" + name
        payload = (repos / project / fixture).read_bytes()
        answer = {"value": "Forbidden"} if name == "resource1.json" else {"error": "eval"}
        yield case(repos, project, path, name, program, {"Resource": json.loads(payload)},
                   scope="policy", family="filter", activation_path=fixture,
                   activation_sha256=sha256(payload).hexdigest(), authored=answer)


def chained_macros(repos):
    project, path = "cel-go", "cel/cel_test.go"
    raw = (repos / project / path).read_text()
    for function in ("TestContextEval", "BenchmarkContextEval"):
        body = re.search(rf"func {function}\(.*?\n\}}", raw, re.S)[0]
        program = json.loads(re.search(r'env.Compile\(("[^"]+")\)', body)[1])
        count = int(re.search(r"make\(\[\]int64, (\d+)\)", body)[1])
        if "items[i] = i" not in body:
            raise ValueError("the upstream loop initializer changed")
        expected = int(re.search(r"out != types.Int\((\d+)\)", body)[1])
        yield case(repos, project, path, function, program, {"items": list(range(count))},
                   scope="policy", family="map/filter", authored={"value": expected})



def nested(repos):
    project, path = "cel-go", "cel/folding_test.go"
    raw = (repos / project / path).read_text()
    seen = set()
    for line, text in enumerate(raw.splitlines(), 1):
        match = re.search(r"expr:\s*`(\[1, 2, 3\]\.map\(i, \[1, 2, 3\]\.map\(j, i \* j\)(?:\.filter\(k, k % 2 == 0\))?\))`", text)
        if match and match[1] not in seen:
            seen.add(match[1])
            yield case(repos, project, path, f"line {line}", match[1], scope="holdout", family="nested")


def claims_policy(repos):
    project, path = "cel-go", "codelab/solution/codelab.go"
    source = (repos / project / path).read_text()
    exercise = source.split("func exercise7() {", 1)[1].split("// exercise8", 1)[0]
    program = re.search(r"`([^`]+)`", exercise)[1]
    fields = dict(re.findall(r'"(sub|aud|iss)":\s*"([^"]+)"', exercise))
    start = exercise.split('"extra_claims": map[string][]string{', 1)[1].split("\n\t\t\t\t},", 1)[0]
    fields["extra_claims"] = {
        label: json.loads("[" + values + "]")
        for label, values in re.findall(r'"([^"]+)":\s*\{([^}]+)\}', start)
    }
    if len(fields["extra_claims"]) != 3:
        raise ValueError("the codelab activation changed")
    yield case(repos, project, path, "exercise7", program, {"jwt": fields},
               scope="policy", family="nested", authored={"value": True})

def inputs(repos):
    yield from conformance(repos)
    yield from required_labels(repos)
    yield from admission(repos)
    yield from demo(repos)
    yield from chained_macros(repos)
    yield from nested(repos)
    yield from claims_policy(repos)
