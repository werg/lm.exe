"""Qualify bounded CEL policy/macro guests using two native and two exported routes."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

from cases import inputs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BASE = "cel-macro-pairs"
INVENTORY = "native-cel-macro-policy-pairs"
LINEAGE = ROOT / "runs/lineage-coverage"
PROJECTS = {
    "cel-spec": ("cel-expr/cel-spec", "7f03cb5d0c005689a4bac8abb6818172b97f1f4b"),
    "cel-python": ("cloud-custodian/cel-python", "d304c0a3f0d38875dcc73ec265e2de01838ee61f"),
    "cel-go": ("google/cel-go", "1bf2472a30a005c3c3f37c6b58d0576ecfd5e478"),
}
SUPPORT = {"exists/list_elem_some_true", "all/list_empty", "exists_one/list_one_true",
           "map/list_one", "filter/list_some"}
HELD = {"exists/list_empty", "all/list_elem_error_shortcircuit", "exists_one/list_many",
        "map/list_many", "filter/map_filter_keys", "nested/filter_all", "nested/all_all"}
ENCODER_QUERIES = {"all/list_elem_none_true", "exists_one/list_one_false", "filter/list_all"}
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
RULES = (
    "Implement CEL over arrays, string-keyed JSON maps, strings, safe signed integers, booleans and null. "
    "Accept (program, input), where input binds declared variables. Parse JSON-style collections, field "
    "and index selection, arithmetic, Boolean and comparison operators, membership, conditionals, size "
    "and string prefix/suffix tests. Implement all, exists, exists_one, map and filter with lexical "
    "binders. Map receivers iterate their keys; list outputs retain list order. Signed division truncates "
    "toward zero. For all/exists, a decisive false/true overrides a predicate error, respectively."
)

loader = importlib.util.spec_from_file_location("cel_guest_campaign", HERE.parent / "encoder_campaign/build.py")
campaign = importlib.util.module_from_spec(loader)
loader.loader.exec_module(campaign)
from tinker_multimodal.interpreter_apply import guest_prompt

wire = campaign.wire


def digest(value):
    return sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()


def pin(name):
    repo, rev = PROJECTS[name]
    return {"oss_repo": "https://github.com/" + repo, "oss_commit": rev, "oss_license": "Apache-2.0"}


def provenance(out, repos):
    notices = []
    for name in PROJECTS:
        identity = pin(name)
        rev = subprocess.check_output(["git", "-C", repos / name, "rev-parse", "HEAD"], text=True).strip()
        if rev != identity["oss_commit"]:
            raise ValueError(f"{name}: unexpected upstream revision {rev}")
        raw = (repos / name / "LICENSE").read_bytes()
        dest = out / "notices" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        notices.append({"repo": identity["oss_repo"], "revision": rev, "license": identity["oss_license"],
                        "path": "LICENSE", "sha256": digest(raw), "runs_copy": f"{BASE}/notices/{name}"})
    return notices


def native_commands(out, repos, python):
    binary = out / "build" / "cel-go"
    binary.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "GOPROXY": "off", "GOSUMDB": "off", "GOMAXPROCS": "2"}
    subprocess.run(["go", "build", "-mod=vendor", "-trimpath", "-o", binary, HERE / "native.go"],
                   cwd=repos / "cel-go", env=env, timeout=160, check=True)
    return {"cel-go": [binary], "cel-python": [python, HERE / "native.py"]}



def module_fingerprint(repos, python):
    result = subprocess.check_output(
        [python, "-c", "import celpy; from pathlib import Path; print(Path(celpy.__file__).parent)"],
        text=True, timeout=15,
    )
    installed = Path(result.strip())
    source = repos / "cel-python" / "src/celpy"
    hashes = {}
    for path in sorted(source.iterdir()):
        if path.is_file():
            expected = path.read_bytes()
            if (installed / path.name).read_bytes() != expected:
                raise ValueError(f"installed CEL-Python source differs from the pin: {path.name}")
            hashes[path.name] = digest(expected)
    return hashes


def trainer_qualification(rows):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    tokenizer = tokenizer_utils.get_tokenizer(MODEL)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL), tokenizer)
    largest = 0
    for row in rows:
        result, size = build_multimodal_sft_datums(renderer, renderers.TrainOnWhat.CUSTOMIZED,
                                                  row, max_ctx=65536, repo_root=ROOT)
        if len(result) != 1 or not any(weight > 0 for weight in result[0].loss_fn_inputs["weights"].data):
            raise ValueError(f"{row['id']}: reference answer has no supervised tokens")
        largest = max(largest, size)
    return {"model": MODEL, "datums": len(rows), "max_context_tokens": largest}

def dispatch(items, call):
    results = []
    for start in range(0, len(items), 10):
        group = items[start:start + 10]
        try:
            batch = call(group)
            if len(batch) != len(group):
                raise ValueError("wrong number of observations")
            results.extend(batch)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            for case in group:
                try:
                    value, = call([case])
                except (OSError, ValueError, subprocess.SubprocessError) as failure:
                    value = {"error": "harness", "reason": str(failure or error)[:180]}
                results.append(value)
    return results


def native_command(argv, group):
    raw = subprocess.check_output(argv, input=wire(group), text=True, timeout=30)
    return json.loads(raw)


def partition(case):
    location = case["source_location"]
    if case["scope"] != "suite" or location in HELD or "error" in case.get("authored", {}):
        return "dev"
    if location in ENCODER_QUERIES:
        return "encoder_query"
    if location in SUPPORT:
        return "support"
    return "train"


def routes(source):
    ir = campaign.run("compile", source=source)
    text = campaign.render(ir)
    if campaign.parse(text) != ir:
        raise ValueError("positional artifact did not round-trip")
    artifact = {"format": "lm.pseudo/1", "text": text, "sha256": campaign.artifact_digest(ir)}
    return {"host": {"format": "host-js", "source": source},
            "pseudo": {"format": "lm.pseudo/1", "ir": ir}}, artifact


def agree(case, observations):
    first, second = observations["cel-go"], observations["cel-python"]
    if first != second or not ({"value", "error"} & first.keys()):
        return False
    if "authored" in case and wire(first) != wire(case["authored"]):
        return False
    ports = [observations["host"], observations["pseudo"]]
    if first == {"error": "eval"}:
        return all(port == {"error": "interpreter_failed"} for port in ports)
    return "value" in first and all(wire(port) == wire(first) for port in ports)


def training_cases(qualified, source, artifact):
    support = [item for item in qualified if item["split"] == "support"]
    assert {item["family"] for item in support} == {"all", "exists", "exists_one", "map", "filter"}
    project_pins = [pin(name) for name in PROJECTS]
    exports = {"encode": [], "apply": [], "dev": [], "answers": []}
    for form in ("host", "pseudo"):
        expected = source if form == "host" else artifact["text"]
        prompt = RULES + "\nNative support examples\n" + wire([
            {key: item[key] for key in ("program", "input", "expected")} for item in support
        ])
        if form == "host":
            prompt += "\nReturn a JavaScript module assigning module.exports."
        else:
            prompt += "\n" + campaign.reference() + "\nReturn an executable positional lm.pseudo/1 artifact."
        exports["encode"].append({**pin("cel-spec"), "provenance": project_pins, "id": f"cel-macro/encode/{form}",
                                  "language": "CEL", "family": "cel_macros", "track": "interpreter_encode", "task_mode": "interpreter_encode",
                                  "form": form, "artifact_sha256": digest(expected), "split": "train",
                                  "messages": [{"role": "user", "content": prompt},
                                               {"role": "assistant", "content": expected, "train": True}]})
        for item in qualified:
            if item["split"] in ("support", "encoder_query"):
                continue
            mode = "neural_interpreter_apply" if form == "host" else "neural_guest_apply"
            row = {**pin(item["project"]), "provenance": project_pins, "id": f"cel-macro/{item['id']}/{form}",
                   "language": "CEL", "family": "cel_macros", "track": mode, "task_mode": mode, "form": form, "split": item["split"],
                   "source_path": item["source_path"], "source_location": item["source_location"],
                   "source_sha256": digest(item["program"])}
            if form == "pseudo":
                spec = {"artifact": artifact, "guest": {"program": item["program"], "input": item["input"]}}
                row["guest_execution"] = spec
                prompt = guest_prompt(spec)
            else:
                row["host_artifact_sha256"] = digest(source)
                prompt = ("Execute the CEL program with the given interpreter and return the semantic JSON value.\n"
                          + source + "\nGuest arguments\n" + wire([item["program"], item["input"]]))
            answer = wire(item["expected"])
            verifier = {"kind": mode, "expected_json": answer}
            row["messages"] = [{"role": "user", "content": prompt}]
            if not campaign.dispatch_unified_verifier({**row, "verifier": verifier}, answer)["passed"]:
                raise ValueError("correct direct observation was rejected")
            if campaign.dispatch_unified_verifier({**row, "verifier": verifier}, '{"wrong_observation":true}')["passed"]:
                raise ValueError("bad direct observation was accepted")
            if row["split"] == "train":
                row["messages"].append({"role": "assistant", "content": answer, "train": True})
                row["verifier"] = verifier
                exports["apply"].append(row)
            else:
                exports["dev"].append(row)
                exports["answers"].append({"id": row["id"], "expected_json": answer})
    return exports


def jsonl(path, items):
    path.write_text("".join(wire(item) + "\n" for item in items))
    return digest(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / BASE)
    parser.add_argument("--repos", type=Path, default=LINEAGE / "repos")
    parser.add_argument("--python", type=Path, default=LINEAGE / "py/bin/python")
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    out, repos = args.out.resolve(), args.repos.resolve()
    out.mkdir(parents=True, exist_ok=True)
    notices = provenance(out, repos)
    cases = list(inputs(repos))
    for case in cases:
        case["split"] = partition(case)
        case["id"] = digest(wire([case["program"], case["input"]]))[:20]
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("duplicate exact program/input pairs")
    groups = {}
    for case in cases:
        key = case["program"]
        if key in groups and groups[key] != case["split"]:
            raise ValueError("a complete program crosses evidence partitions")
        groups[key] = case["split"]

    command = native_commands(out, repos, args.python)
    source = (HERE / "interpreter.js").read_text()
    artifacts, positional = routes(source)
    raw = {key: dispatch(cases, lambda group: native_command(argv, group)) for key, argv in command.items()}
    for key, target in artifacts.items():
        raw[key] = dispatch(cases, lambda group: campaign.route(target, group))
    mutate = source.replace("if (method === 'all' && !matches) return false;",
                            "if (method === 'all' && !matches) return true;")
    if mutate == source:
        raise ValueError("mutation did not replace the universal quantifier branch")
    replacement, _ = routes(mutate)
    altered = {key: dispatch(cases, lambda group: campaign.route(target, group))
               for key, target in replacement.items()}

    witnesses, kept, rejected, errors = [], [], [], []
    for index, case in enumerate(cases):
        observed = {key: values[index] for key, values in raw.items()}
        mutated = {key: values[index] for key, values in altered.items()}
        pass_ = agree(case, observed)
        witness = (pass_ and "value" in observed["cel-go"] and mutated["host"] == mutated["pseudo"]
                   and mutated["host"] != observed["cel-go"])
        item = {**case, "observed": observed, "mutated": mutated, "passed": pass_,
                "mutation_detected": witness}
        if witness:
            witnesses.append(case["id"])
        if not pass_:
            rejected.append(item)
        elif "value" in observed["cel-go"]:
            kept.append({**item, "expected": observed["cel-go"]["value"]})
        else:
            errors.append(item)
    query = [item for item in kept if item["split"] == "encoder_query"]
    if len(query) != len(ENCODER_QUERIES) or not any(item["mutation_detected"] for item in query):
        raise ValueError("the concealed encoder query panel did not distinguish the mutation")
    if len(witnesses) < 2:
        raise ValueError("the quantifier mutation did not change multiple retained cases")
    if not any(item["scope"] == "policy" and item["input"] for item in kept if item["split"] == "dev"):
        raise ValueError("no retained held policy with a real activation")

    exports = training_cases(kept, source, positional)
    trainer = trainer_qualification([*exports["encode"], *exports["apply"]])
    row_digests = {key: jsonl(out / f"{key}.jsonl", items) for key, items in exports.items()}
    receipts = [*kept, *errors, *rejected]
    receipt_digest = jsonl(out / "cases.jsonl", receipts)
    report = {
        "exports": row_digests, "rows": {key: len(rows) for key, rows in exports.items()},
        "suite": {"cases": len(cases), "accepted_values": len(kept), "accepted_eval_errors": len(errors),
                  "disagreements": len(rejected), "value_partitions": dict(Counter(item["split"] for item in kept)),
                  "held_nonempty_activations": sum(bool(item["input"]) for item in kept if item["split"] == "dev")},
        "artifacts": {"host_sha256": digest(source), "pseudo_sha256": positional["sha256"],
                      "pseudo_text_sha256": digest(positional["text"])},
        "native_driver_sha256": {name: digest((HERE / name).read_bytes()) for name in ("native.go", "native.py")},
        "case_receipt_sha256": receipt_digest, "mutation_witnesses": witnesses, "trainer": trainer,
        "native_bindings": {"cel_go_binary_sha256": digest(command["cel-go"][0].read_bytes()),
                            "cel_python_modules": module_fingerprint(repos, args.python)},
        "encoder_query_verdicts": [{key: item[key] for key in ("id", "family", "passed", "mutation_detected")}
                                   for item in query],
        "held_verdicts": [{key: item[key] for key in ("id", "source_location", "family", "scope", "passed")}
                          for item in receipts if item["split"] == "dev"],
    }
    (out / "artifact.lmpseudo").write_text(positional["text"])
    campaign.write(out / "report.json", report)
    if args.capture:
        campaign.write(HERE / "observed.json", report)
        blob = (out / "cases.jsonl").read_bytes()
        (HERE / "observations.jsonl.gz").write_bytes(gzip.compress(blob, mtime=0))
    elif json.loads((HERE / "observed.json").read_bytes()) != report:
        raise ValueError("fresh qualification differs from the frozen receipt")
    training = {f"{BASE}/{key}.jsonl": ["exports", key] for key in ("encode", "apply")}
    inventory = {"id": INVENTORY, "operator": "semantic_apply", "evidence": "native_reference",
                 "path": f"{BASE}/report.json", "rows": list(training), "row_sha256": training,
                 "select": list(report), "supporting_notices": notices,
                 "workload": "CEL_list_macros_and_policy_activations"}
    sources = [
        {"inventory": INVENTORY, "path": f"{BASE}/encode.jsonl", "pool": "likelihood_rl_sources",
         "balance_by": ["family", "form"]},
        {"inventory": INVENTORY, "path": f"{BASE}/apply.jsonl", "pool": "single_turn_sources",
         "balance_by": ["family", "form"]},
    ]
    campaign.write(out / "registry.json", {"inventory_entry": inventory, "sources": sources})
    print(json.dumps(report["suite"], sort_keys=True))


if __name__ == "__main__":
    main()
