"""Cross-check authored language programs with two independent native interpreters."""

from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from corpus import expressions, calculators, stream_scripts

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = ROOT / "runs/lineage-coverage"
REPOS = OUT / "repos"
CACHE = ROOT / "runs/polyglot-breadth/native-suites/cache"
STAR = next(CACHE.glob("starlark-go-*-source"))
loader = importlib.util.spec_from_file_location("guest_campaign", HERE.parent / "encoder_campaign/build.py")
campaign = importlib.util.module_from_spec(loader)
loader.loader.exec_module(campaign)
from ledger import lineages, require_training_lineages
from tinker_multimodal.interpreter_apply import guest_prompt

PROJECTS = json.loads((HERE / "pins.json").read_text())
ENGINES = {
    "cel": ["cel-go", "cel-python"],
    "starlark": ["starlark-go", "starlark-rust"],
    "dc": ["GNU dc 1.4.1 (GNU bc 1.07.1)", "bc"],
    "sed": ["sed", "busybox"],
}
NAMES = {"cel": "CEL", "starlark": "Starlark", "dc": "dc", "sed": "sed"}
RULES = {
    "cel": "Closed scalar expressions over safe integers and booleans. Use CEL precedence, signed integer division truncated toward zero, signed remainder, comparisons, and Boolean operators for defined operands. Return a JSON scalar.",
    "starlark": "Closed scalar expressions with decimal numbers and booleans, unary signs and not, arithmetic, comparisons, and/or. Floor division rounds toward negative infinity and remainder has the divisor sign. Return a JSON scalar.",
    "dc": "Process the integer stack from left to right with default zero scale. Support decimal digits, underscore negation, arithmetic, register load/store, stack manipulation, bracketed macros with nesting, x and register comparisons. Print p with a newline and n without. Return exact stdout.",
    "sed": "Run the stdin stream line by line with persistent hold space and a fresh pattern space. Support decimal and last-line addresses, d/p/g/G/h/H/x and single-command ASCII substitutions with basic literal, anchor, dot and star patterns and g/p/I flags. Respect quiet and final newlines. Accept one command per program line. Return exact stdout.",
}
MUTATE = {
    "cel": ("return a + b;", "return a - b;"),
    "starlark": ("return a + b;", "return a - b;"),
    "dc": ("stack.push(a + b);", "stack.push(a - b);"),
    "sed": ("slice(start, pos) + replacement", 'slice(start, pos) + ""'),
}


def native_binary(variable, nix_pattern):
    if path := os.environ.get(variable):
        return Path(path).resolve(strict=True)
    found = next(Path("/nix/store").glob(nix_pattern), None)
    if found is None:
        raise FileNotFoundError(f"Set {variable} to the pinned runtime executable")
    return found


BINS = {
    "starlark": next(CACHE.glob("starlark-go-*-build/native_farm")),
    "cel": OUT / "build/cel-go",
    "dc": Path("/usr/bin/dc"),
    "sed": Path("/usr/bin/sed"),
    "gavin": native_binary("GAVIN_DC_BIN", "*-gavin-bc-7.1.0/bin/dc"),
    "busybox": native_binary("BUSYBOX_BIN", "*-busybox-1.36.1/bin/busybox"),
}
wire = campaign.wire


def digest(data):
    return sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".new")
    temp.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")
    temp.replace(path)


def rows(path, items):
    path.write_text("".join(wire(x) + "\n" for x in items))
    return digest(path.read_bytes())


def pin(project):
    slug, revision, lic, _ = PROJECTS[project]
    return dict(oss_repo="https://github.com/" + slug, oss_commit=revision, oss_license=lic)


def notices():
    result = []
    for project, (slug, revision, lic, name) in PROJECTS.items():
        root = STAR if project == "starlark-go" else REPOS / project
        if (
            root != STAR
            and subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
            != revision
        ):
            raise ValueError(f"{slug}: wrong checkout")
        copies = []
        for filename in [name] + (["NOTICE.md"] if project == "bc" else []):
            data = (root / filename).read_bytes()
            dest = OUT / "notices" / (project + "-source") / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            copies.append(
                dict(path=filename, sha256=digest(data), runs_copy=dest.relative_to(OUT.parent).as_posix())
            )
        result.append(dict(repo=slug, revision=revision, license=lic, checkout_copies=copies))
    return result


def equal_observation(first, second):
    if not first or not second or "value" not in first or "value" not in second:
        return False
    a, b = first["value"], second["value"]
    if type(a) in (int, float) and type(b) in (int, float):
        return a == b
    return wire(a) == wire(b)


def direct(argv, stdin=""):
    result = subprocess.run(
        argv,
        input=stdin,
        capture_output=True,
        text=True,
        timeout=5,
        env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
    )
    if result.returncode or result.stderr:
        return {"error": (result.stderr or str(result.returncode))[:240]}
    return {"value": result.stdout}


def native_pair(language, cases):
    programs = [c["program"] for c in cases]
    if language in ("cel", "starlark"):
        second = json.loads(
            subprocess.check_output(
                [OUT / "py/bin/python", HERE / "native_python.py", language],
                input=wire(programs),
                text=True,
                timeout=60,
            )
        )
        if language == "cel":
            first = json.loads(
                subprocess.check_output([BINS["cel"]], input=wire(programs), text=True, timeout=45)
            )
            return list(zip(first, second, strict=True))
    result = []
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "case.star"
        for i, case in enumerate(cases):
            try:
                if language == "starlark":
                    path.write_text("observed = (" + case["program"] + ")\n")
                    reply = json.loads(direct([BINS["starlark"], path])["value"])
                    a = (
                        {"value": reply["globals"]["observed"]}
                        if not reply.get("error")
                        else {"error": reply["error"]}
                    )
                    b = second[i]
                elif language == "dc":
                    a, b = [direct([BINS[key]], case["program"] + "\n") for key in ("dc", "gavin")]
                else:
                    args = (["-n"] if case["input"]["quiet"] else []) + ["-e", case["program"]]
                    a, b = [
                        direct(cmd + args, case["input"]["stdin"])
                        for cmd in ([BINS["sed"]], [BINS["busybox"], "sed"])
                    ]
            except (subprocess.TimeoutExpired, ValueError, KeyError) as error:
                a, b = {"error": str(error)}, None
            result.append((a, b))
    return result


def artifact(source):
    tree = campaign.run("compile", source=source)
    text = campaign.render(tree)
    assert campaign.parse(text) == tree
    return {
        "host": {"format": "host-js", "source": source},
        "tree": {"format": "lm.pseudo/1", "ir": tree},
        "form": {"format": "lm.pseudo/1", "text": text, "sha256": campaign.artifact_digest(tree)},
    }


def run_routes(target, cases):
    return {
        key: [
            item
            for offset in range(0, len(cases), 12)
            for item in campaign.route(target[key], cases[offset : offset + 12])
        ]
        for key in ("host", "tree")
    }


def common(case, form, mode):
    family = case["language"]
    projects = sorted(
        {
            case["project"],
            *(p for p in ENGINES[family] if p in PROJECTS),
            *(["starlark-pyo3"] if family == "starlark" else []),
        }
    )
    return {
        **pin(case["project"]),
        "language": NAMES[family],
        "family": family,
        "track": mode,
        "form": form,
        "provenance": [pin(p) for p in projects],
        "task_mode": mode,
        "source_path": case["source_path"],
        "source_location": case["location"],
        "source_sha256": digest(case["program"]),
        "native_engines": ENGINES[family],
    }


def make_rows(language, cases, target):
    output = defaultdict(list)
    for form in ("host", "pseudo"):
        support = [c for c in cases if c["split"] == "support"]
        prompt = (
            "Write a reusable "
            + NAMES[language]
            + " interpreter for the following bounded profile. "
            + RULES[language]
            + " Its arguments are (program, input). Native support examples\n"
            + wire([{k: c[k] for k in ("program", "input", "expected")} for c in support])
        )
        if form == "pseudo":
            answer = target["form"]["text"]
            prompt += "\n" + campaign.reference() + "\nReturn the positional lm.pseudo/1 artifact."
        else:
            answer = target["host"]["source"]
            prompt += "\nReturn a JavaScript module assigning module.exports."
        item = {
            **common(support[0], form, "interpreter_encode"),
            "split": "train",
            "id": f"lineage-pair/{language}/encode/{form}",
            "artifact_sha256": target["form"]["sha256"] if form == "pseudo" else digest(answer),
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer, "train": True},
            ],
        }
        output["encode"].append(item)
        for c in cases:
            if c["split"] == "support":
                continue
            mode = "neural_guest_apply" if form == "pseudo" else "neural_interpreter_apply"
            row = {
                **common(c, form, mode),
                "id": f"lineage-pair/{language}/{c['key']}/{form}",
                "split": c["split"],
            }
            if form == "pseudo":
                spec = {"artifact": target["form"], "guest": {"program": c["program"], "input": c["input"]}}
                row["guest_execution"] = spec
                prompt = guest_prompt(spec)
            else:
                row["host_artifact_sha256"] = digest(target["host"]["source"])
                prompt = (
                    "Execute this "
                    + NAMES[language]
                    + " program with the given interpreter. Return the JSON value.\n"
                    + target["host"]["source"]
                    + "\nGuest arguments\n"
                    + wire([c["program"], c["input"]])
                )
            expected = wire(c["expected"])
            verifier = {"kind": mode, "expected_json": expected}
            row["messages"] = [{"role": "user", "content": prompt}]
            assert campaign.dispatch_unified_verifier({**row, "verifier": verifier}, expected)["passed"]
            assert not campaign.dispatch_unified_verifier(
                {**row, "verifier": verifier}, '{"invalid_observation":true}'
            )["passed"]
            if c["split"] == "train":
                row["messages"].append({"role": "assistant", "content": expected, "train": True})
                row["verifier"] = verifier
                output["apply"].append(row)
            else:
                output["dev"].append(row)
                output["answers"].append({"id": row["id"], "expected_json": expected})
    return output


def stratify(candidates):
    by_path = defaultdict(list)
    for case in sorted(candidates, key=lambda x: x["key"]):
        by_path[case["source_path"]].append(case)
    return [c for group in itertools.zip_longest(*by_path.values()) for c in group if c]


def main():
    report = {
        "exports": {},
        "native_bindings": json.loads(
            subprocess.check_output([OUT / "py/bin/python", HERE / "native_python.py", "--fingerprint"])
        ),
        "families": {},
        "native_binary_sha256": {k: digest(v.read_bytes()) for k, v in BINS.items()},
    }
    license_entries = notices()
    streams = itertools.chain(expressions(REPOS, STAR), calculators(REPOS), stream_scripts(REPOS))
    families = defaultdict(dict)
    for c in streams:
        key = digest(wire([c["program"], c["input"]]))
        families[c["language"]].setdefault(key, {**c, "key": key})
    exports = defaultdict(list)
    receipts = []
    for language, candidates in families.items():
        path = HERE / ("expression.js" if language in ("starlark", "cel") else language + ".js")
        source = path.read_text().replace(
            "const language = 'CEL';", "const language = '" + NAMES[language] + "';"
        )
        target = artifact(source)
        before, after = MUTATE[language]
        assert source.count(before) == 1
        alternate = artifact(source.replace(before, after))
        ordered = stratify(candidates.values())
        tested = ordered[:180]
        checkpoint = OUT / "evidence" / (language + ".json")
        fingerprint = digest(
            wire(
                [
                    report["native_binary_sha256"],
                    report["native_bindings"],
                    list(PROJECTS.values()),
                    tested,
                    digest((HERE / "native_python.py").read_bytes()),
                ]
            )
        )
        cached = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
        if cached.get("fingerprint") != fingerprint:
            observations = []
            for start in range(0, len(tested), 20):
                group = tested[start : start + 20]
                try:
                    observations.extend(native_pair(language, group))
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    for case in group:
                        try:
                            observations.extend(native_pair(language, [case]))
                        except (OSError, ValueError, subprocess.SubprocessError) as failure:
                            observations.append([{"error": str(exc)[:150]}, {"error": str(failure)[:150]}])
            write(checkpoint, {"fingerprint": fingerprint, "observations": observations})
        else:
            observations = cached["observations"]
        aligned = []
        for c, (a, b) in zip(tested, observations, strict=True):
            receipt = {**c, "engines": ENGINES[language], "first": a, "second": b}
            receipts.append(receipt)
            if (
                equal_observation(a, b)
                and ("authored" not in c or wire(a["value"]) == wire(c["authored"]))
                and len(wire(a)) < 3000
            ):
                aligned.append({**c, "expected": a["value"]})
        by_key = {r["key"]: r for r in receipts if r["language"] == language}
        good = []
        runs = run_routes(target, aligned)
        mutated = run_routes(alternate, aligned)
        for i, c in enumerate(aligned):
            by_key[c["key"]]["artifacts"] = {k: runs[k][i] for k in runs}
            gold = {"value": c["expected"]}
            if all(equal_observation(runs[k][i], gold) for k in runs):
                c["mutation_detected"] = (
                    wire(mutated["host"][i]) == wire(mutated["tree"][i])
                    and "value" in mutated["host"][i]
                    and not equal_observation(mutated["host"][i], gold)
                )
                good.append(c)
        good = stratify(good)
        if len(good) < 4:
            raise ValueError(
                f"{language}: insufficient dual-native artifact matches ({len(good)} of {len(aligned)})"
            )
        # Reserve complete programs, across different inputs, before exposing support traces.
        unique = list(dict.fromkeys(c["program"] for c in good))
        held = set(unique[::5])
        seen = [c for c in good if c["program"] not in held]
        support = sorted(seen, key=lambda c: (not c["mutation_detected"], len(c["program"]), c["key"]))[:2]
        support_programs = {c["program"] for c in support}
        query_pool = [c for c in seen if c["program"] not in support_programs]
        witnesses = [c for c in query_pool if c["mutation_detected"]]
        if not witnesses:
            raise ValueError(f"{language}: concealed queries must distinguish the control")
        concealed = {witnesses[0]["program"], *[c["program"] for c in query_pool[-3:]]}
        for c in good:
            c["split"] = (
                "dev"
                if c["program"] in held
                else "support" if c["program"] in support_programs else "train"
            )
            if c["program"] in concealed:
                c["split"] = "encoder_query"
        batch = make_rows(language, [c for c in good if c["split"] != "encoder_query"], target)
        for kind, b in batch.items():
            exports[kind].extend(b)
        decisions = {
            c["key"]: {"partition": c["split"], "mutation_detected": c["mutation_detected"]} for c in good
        }
        for r in receipts:
            if r["language"] == language:
                r.update(decisions.get(r["key"], {"partition": "evidence_only"}))
        report["families"][language] = {
            "candidates": len(candidates),
            "tested": len(tested),
            "dual_native": len(aligned),
            "dual_artifact": len(good),
            "substitution_witnesses": sum(c["mutation_detected"] for c in good),
            "programs_by_partition": dict(Counter(c["split"] for c in good)),
            "engines": ENGINES[language],
        }
        print(language, report["families"][language], flush=True)
    for key, items in exports.items():
        if key in ("encode", "apply"):
            for row in items:
                require_training_lineages(lineages(row), row)
        report["exports"][key] = rows(OUT / (key + ".jsonl"), items)
    report["exports"]["receipts"] = rows(OUT / "evidence/receipts.jsonl", receipts)
    report["rows"] = {k: len(v) for k, v in exports.items()}
    write(OUT / "report.json", report)
    inventory_id = "independent-native-semantic-interpreter-pairs"
    paths = {k: f"lineage-coverage/{k}.jsonl" for k in ("encode", "apply")}
    write(
        OUT / "registry.json",
        {
            "inventory_entry": dict(
                id=inventory_id,
                operator="semantic_apply",
                workload="paired_language_implementations_and_ir",
                evidence="native_reference",
                path="lineage-coverage/report.json",
                rows=list(paths.values()),
                row_sha256={v: ["exports", k] for k, v in paths.items()},
                select=["exports", "families", "rows", "native_binary_sha256", "native_bindings"],
                supporting_notices=license_entries,
            ),
            "sources": [
                dict(
                    inventory=inventory_id,
                    path=v,
                    balance_by=["family", "form"],
                    pool="likelihood_rl_sources" if k == "encode" else "single_turn_sources",
                    **({"max_rows": 160} if k == "apply" else {}),
                )
                for k, v in paths.items()
            ],
        },
    )


if __name__ == "__main__":
    main()
