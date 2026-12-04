"""Qualify paired JSON Logic and CertLogic interpreter artifacts."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile


if __name__ == "__main__" and sys.argv[1:] == ["--native"]:
    from json_logic import certLogic

    results = []
    for rule, data in json.load(sys.stdin):
        try:
            value = certLogic(rule, data)
            json.dumps(value, allow_nan=False)
            results.append({"value": value})
        except (ValueError, TypeError, ArithmeticError, ReferenceError, IndexError, KeyError) as error:
            results.append({"error": type(error).__name__})
    print(json.dumps(results, ensure_ascii=True, allow_nan=False))
    sys.exit(0)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "encoder_campaign"))
from build import (ROOT, artifact_digest, digest, dump, guest_prompt, invoke, mounts_for,
                   native_process_limit, parse, qualify_trainer, render, require_train_language, route, run, wire, write)
from tinker_js.multimodal_stage17 import dispatch_unified_verifier
from tinker_multimodal.pseudo_text import reference
from tinker_multimodal.semantic_json import observation

PINS = {
    "reference": ("jwadhams/json-logic-js", "c5c73601c90b11e98f6846609bac4dec203d1c18", "MIT"),
    "held": ("panzi/panzi-json-logic", "2a505c3f52835356b7d60929838595020bf2f8ab", "MIT"),
    "corpus": ("diegoholiveira/jsonlogic", "ecac6320d634f7f5d6bc0e05542da4a854f13dc2", "MIT"),
    "certfixtures": ("ehn-dcc-development/dgc-business-rules", "488f61cea7903302b34123e8f367670259445f4d", "Apache-2.0"),
}
OPS = frozenset("if ?: and or all some none map filter reduce var ! !! === !== == != > >= < <= + - * / % max min cat substr in merge missing missing_some".split())
HELD_FILES = ("if", "and", "comparison", "var", "equality", "in")
FORBIDDEN = frozenset({"__proto__", "prototype", "constructor"})
COMMON = "Evaluate the JSON rule and its JSON data context; return the flat JSON result. "
RULES = (
    "An object with one field is an operator; evaluate arrays element by element, passing other literals through. "
    "Accept the documented core operators only. var follows dot-separated own properties with optional fallback "
    "and returns the whole scope for an empty path. Empty arrays are falsey. "
    "and and or return operands and short-circuit. if evaluates only its selected branch. "
    "Array quantifiers and transformations give each iteration the element as its scope. "
    "Reduce uses current and accumulator in a nested scope. Missing data checks treat null and empty strings as absent."
)
DIALECTS = {
    "jsonlogic": ("Empty objects are truthy. if consumes condition/branch pairs and has an optional final fallback. "
                  "Use JS loose and strict comparisons as named. Evaluate a reduce seed in the outer scope."),
    "certlogic": ("Empty objects are falsey. if uses the first condition and its next two branches. "
                  "Structural equality compares field values recursively. The reduce scope also includes outer data "
                  "as data. The seed is a literal. For addition use the first two numeric operands."),
}


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True, timeout=60).strip()


def repositories(cache):
    sources = {}
    for key, (repo, revision, _) in PINS.items():
        path = cache / key
        if not path.exists():
            subprocess.run(["git", "init", "-q", str(path)], check=True)
            git(path, "fetch", "--depth=1", "https://github.com/" + repo, revision)
            git(path, "checkout", "--detach", "FETCH_HEAD")
        if git(path, "rev-parse", "HEAD") != revision or git(path, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError(f"{repo} differs from pinned source")
        sources[key] = path
    return sources


def lineage(key):
    repo, commit, license = PINS[key]
    return {"oss_repo": "https://github.com/" + repo, "oss_commit": commit, "oss_license": license}


def supported(rule, depth=0):
    if depth > 25:
        return False
    if isinstance(rule, str):
        return not any(part in FORBIDDEN for part in rule.split("."))
    if isinstance(rule, list):
        return all(supported(item, depth + 1) for item in rule)
    if isinstance(rule, dict):
        if len(rule) == 1:
            op, operands = next(iter(rule.items()))
            return op in OPS and supported(operands, depth + 1)
        return all(key not in FORBIDDEN for key in rule)
    return True


def same(left, right):
    return observation(wire(left).encode()) == observation(wire(right).encode())


def fixtures(repos):
    candidates = []
    for name in HELD_FILES:
        path = f"certlogic/specification/testSuite/{name}.json"
        raw = json.loads((repos["certfixtures"] / path).read_bytes())
        for i, authored in enumerate(raw["cases"]):
            for j, check in enumerate(authored["assertions"]):
                rule = check.get("certLogicExpression", authored.get("certLogicExpression"))
                if "expected" in check and supported(rule):
                    candidates.append({"id": f"held/{name}/{i}/{j}", "split": "dev", "key": "certfixtures",
                                       "source": path, "rule": rule, "data": check["data"],
                                       "authored": check["expected"], "operation": next(iter(rule), "literal")})
    held = {wire(item["rule"]) for item in candidates}
    prior_inputs = set()
    for path in ("internal/json_logic_tests.json", "internal/json_logic_pr_48_tests.json"):
        for i, case in enumerate(json.loads((repos["corpus"] / path).read_bytes())):
            if not isinstance(case, list) or len(case) != 3:
                continue
            rule, data, expected = case
            identity = wire([rule, data])
            if not isinstance(rule, dict) or not supported(rule) or wire(rule) in held or identity in prior_inputs:
                continue
            prior_inputs.add(identity)
            candidates.append({"id": f"public/{Path(path).stem}/{i}", "split": "train", "key": "corpus",
                               "source": path, "rule": rule, "data": data, "authored": expected,
                               "operation": next(iter(rule), "literal")})
    # Interleave operator groups so the serial bounded sweep sees diverse semantics.
    grouped = defaultdict(list)
    for case in candidates:
        grouped[(case["split"], case["operation"])].append(case)
    ordered = []
    while grouped:
        for key in sorted(grouped):
            ordered.append(grouped[key].pop(0))
            if not grouped[key]:
                del grouped[key]
    return ordered


def native(repos, variant, items):
    request = [[case["rule"], case["data"]] for case in items]
    with tempfile.TemporaryDirectory(prefix="native-jsonlogic-") as directory:
        work = Path(directory)
        mounts = mounts_for(work, {})
        if variant == "jsonlogic":
            mounts += ["--ro-bind", str(repos["reference"]), "/reference",
                       "--ro-bind", str(HERE / "native.mjs"), "/observe.mjs"]
            command = ["/usr/bin/node", "--single-threaded", "--max-old-space-size=96",
                       "--permission", "--allow-fs-read=/reference", "--allow-fs-read=/observe.mjs", "/observe.mjs"]
            env = {"HOME": "/tmp", "UV_THREADPOOL_SIZE": "1"}
        else:
            mounts += ["--ro-bind", str(repos["held"]), "/reference", "--ro-bind", str(Path(__file__)), "/observe.py"]
            command = ["/usr/bin/python3.13", "-B", "/observe.py", "--native"]
            env = {"HOME": "/tmp", "PYTHONPATH": "/reference"}
        code, stdout, stderr, _ = invoke(mounts, command, cwd="/work", stdin=wire(request).encode(),
                                         seconds=20, memory_mb=1792, env=env, process_limit=native_process_limit())
        if code or stderr or any(work.iterdir()):
            raise ValueError(f"{variant} native observer failed: {stderr.decode(errors='replace')[-250:]}")
        return json.loads(stdout)


def freeze(out):
    source = (HERE / "evaluator.js").read_text()
    assert source.count("const cert = false;") == 1
    bank = {}
    for name in DIALECTS:
        host = source if name == "jsonlogic" else source.replace("const cert = false;", "const cert = true;")
        tree = run("compile", source=host)
        text = render(tree)
        if parse(text) != tree:
            raise ValueError("the encoded interpreter did not round-trip")
        bank[name] = {"host": {"format": "host-js", "source": host},
                      "host_sha256": digest(host.encode()),
                      "tree": {"format": "lm.pseudo/1", "ir": tree},
                      "form": {"format": "lm.pseudo/1", "text": text, "sha256": artifact_digest(tree)}}
    write(out / "artifacts.json", bank)
    return bank


def grade_batched(items, call, label):
    results = []
    for start in range(0, len(items), 22):
        batch = items[start:start + 22]
        try:
            observed = call(batch)
            if len(observed) != len(batch):
                raise ValueError("observer returned a different number of cases")
            results.extend(observed)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            results.extend({"error": f"{label}: {error}"[:350]} for _ in batch)
    return results


def row(case, variant, form, artifact, alternate):
    expected = wire(case["values"][variant])
    spec = {"artifact": artifact["form"], "guest": {"program": case["rule"], "input": case["data"]}}
    answer = {"id": f"jsonlogic-pair/{case['id']}/{variant}/{form}", "split": case["split"],
              **lineage(case["key"]), "language": "JSON Logic", "family": case["operation"],
              "source_path": case["source"], "source_sha256": digest(wire(case["rule"]).encode()),
              "form": form, "dialect": variant}
    if form == "pseudo":
        prompt = guest_prompt(spec)
        answer.update(task_mode="neural_guest_apply", guest_execution=spec)
        verify = {"kind": "neural_guest_apply", "expected_json": expected}
    else:
        prompt = COMMON + "\n" + artifact["host"]["source"] + "\nGuest arguments\n" + wire([case["rule"], case["data"]])
        answer.update(task_mode="neural_interpreter_apply", host_artifact_sha256=artifact["host_sha256"])
        verify = {"kind": "neural_interpreter_apply", "expected_json": expected}
    answer["messages"] = [{"role": "user", "content": prompt}]
    grade = {**answer, "verifier": verify}
    if not dispatch_unified_verifier(grade, expected)["passed"]:
        raise ValueError("Stage17 rejected the native observation")
    other = next(key for key in DIALECTS if key != variant)
    if other in case["values"] and not same(case["values"][other], case["values"][variant]):
        if dispatch_unified_verifier(grade, wire(case["values"][other]))["passed"]:
            raise ValueError("Stage17 accepted the other native dialect output")
    if form == "pseudo":
        swapped = {**grade, "guest_execution": {**spec, "artifact": alternate["form"]}}
        if dispatch_unified_verifier(swapped, expected)["reason"] != "invalid_guest_artifact_binding":
            raise ValueError("Stage17 accepted a replaced artifact binding")
    if case["split"] == "train":
        answer["verifier"] = verify
        answer["messages"].append({"role": "assistant", "content": expected, "train": True})
        require_train_language(answer)
    return answer, {"id": answer["id"], "expected_json": expected}


def encode(cases, bank):
    targets = []
    for variant, artifact in bank.items():
        public = [e for e in cases if e["split"] == "train" and variant in e["values"]]
        public.sort(key=lambda e: (not e["contrast"], len(wire(e["rule"])), e["id"]))
        witnesses = [{"rule": e["rule"], "data": e["data"], "output": e["values"][variant]} for e in public[:3]]
        if not witnesses:
            raise ValueError("no author witnesses for " + variant)
        for form in ("host", "pseudo"):
            question = (COMMON + "Implement the reusable evaluator with export (rule, data). " +
                        RULES + " " + DIALECTS[variant] + "\n\nPublic native examples\n" + wire(witnesses) + "\n")
            if form == "pseudo":
                question += reference() + "\nReturn only the positional lm.pseudo/1 module."
                expected, sha = artifact["form"]["text"], artifact["form"]["sha256"]
            else:
                question += "Return only the JavaScript module assigning module.exports."
                expected, sha = artifact["host"]["source"], artifact["host_sha256"]
            item = {"id": f"jsonlogic-pair/encode/{variant}/{form}", "split": "train", **lineage(public[0]["key"]),
                    "language": "JSON Logic", "family": variant, "form": form, "task_mode": "interpreter_encode",
                    "source_path": public[0]["source"], "artifact_sha256": sha,
                    "messages": [{"role": "user", "content": question},
                                 {"role": "assistant", "content": expected, "train": True}]}
            require_train_language(item)
            targets.append(item)
    return targets


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/jsonlogic-paired")
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--resume-native-sha256", help="reuse the exact native receipt from a completed replay")
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    prior_artifacts = None
    if args.resume_native_sha256:
        prior_artifacts = (out / "artifacts.json").read_bytes()
    bank = freeze(out)
    if prior_artifacts is not None and prior_artifacts != (out / "artifacts.json").read_bytes():
        raise ValueError("the frozen artifacts changed since the preserved machine qualification")
    repos = repositories(out / "cache")
    queue = fixtures(repos)
    cases = [item for item in queue if item["split"] == "dev"]
    cases += [item for item in queue if item["split"] == "train"][:args.limit]
    for case in cases:
        case.update(program=case["rule"], input=case["data"], values={}, omissions={})
    public_count = sum(case["split"] == "train" for case in cases)
    print(f"Native/project panel {public_count} public, {len(cases)-public_count} held", flush=True)
    if args.resume_native_sha256:
        receipt = (out / "native.jsonl").read_bytes()
        if digest(receipt) != args.resume_native_sha256:
            raise ValueError("preserved native qualification digest differs")
        previous = [json.loads(line) for line in receipt.splitlines()]
        for case, prior in zip(cases, previous, strict=True):
            if any(not same(case[key], prior[key]) for key in ("id", "rule", "data", "source", "authored", "split")):
                raise ValueError("preserved native qualification no longer matches pinned fixture")
        cases = previous
    else:
        for name, artifact in bank.items():
            first = grade_batched(cases, lambda group: native(repos, name, group), "native")
            second = grade_batched(cases, lambda group: native(repos, name, group), "native repeat")
            hosts = grade_batched(cases, lambda group: route(artifact["host"], group), "host")
            trees = grade_batched(cases, lambda group: route(artifact["tree"], group), "IR")
            for case, native_value, repeat, host, tree in zip(cases, first, second, hosts, trees, strict=True):
                authored_variant = "jsonlogic" if case["split"] == "train" else "certlogic"
                if "value" not in native_value or not same(native_value, repeat):
                    case["omissions"][name] = {"native_unqualified": [native_value, repeat]}
                elif name == authored_variant and not same(native_value["value"], case["authored"]):
                    case["omissions"][name] = {"authored_differs": native_value}
                elif not same(native_value, host) or not same(native_value, tree):
                    case["omissions"][name] = {"machine_agreement": [native_value, host, tree]}
                else:
                    case["values"][name] = native_value["value"]
            print(name, sum(name in case["values"] for case in cases), "fully verified", flush=True)
        for case in cases:
            values = case["values"]
            case["contrast"] = set(values) == set(DIALECTS) and not same(*values.values())
        dump(out / "native.jsonl", cases)
    qualified = [case for case in cases if ("jsonlogic" if case["split"] == "train" else "certlogic") in case["values"]]
    contrasts = Counter(case["split"] for case in qualified if case["contrast"])
    if not contrasts["dev"] or not any(case["split"] == "train" for case in qualified):
        raise ValueError("missing public supervision or project-held real dialect contrast")
    train, dev, oracles = encode(qualified, bank), [], []
    for case in qualified:
        for name in case["values"]:
            other = next(key for key in DIALECTS if key != name)
            for form in ("host", "pseudo"):
                item, hidden = row(case, name, form, bank[name], bank[other])
                if case["split"] == "train":
                    train.append(item)
                else:
                    dev.append(item)
                    oracles.append(hidden)
    notice_dir = out / "notices"
    notice_dir.mkdir(exist_ok=True)
    pins = {}
    for key, root in repos.items():
        raw = (root / "LICENSE").read_bytes()
        (notice_dir / key).write_bytes(raw)
        repo, revision, license = PINS[key]
        pins[key] = {"repo": repo, "revision": revision, "license": license, "sha256": digest(raw)}
    exports = {"train": dump(out / "train.jsonl", train), "dev": dump(out / "dev.jsonl", dev),
               "dev_private": dump(out / "dev.private.jsonl", oracles),
               "artifacts": digest((out / "artifacts.json").read_bytes()), "native": digest((out / "native.jsonl").read_bytes())}
    report = {
        "train_rows": len(train), "dev_prompts": len(dev), "native_workloads": Counter(c["split"] for c in qualified),
        "rows_per_language": Counter(r["language"] for r in train), "rows_per_mode": Counter(r["task_mode"] for r in train),
        "rows_per_form": Counter(r["form"] for r in train), "families": Counter(c["operation"] for c in qualified),
        "native_contrasts": contrasts, "contrast_observations": [
            {"id": c["id"], "split": c["split"], "rule": c["rule"], "data": c["data"], "native": c["values"]}
            for c in qualified if c["contrast"]],
        "pins": pins, "trainer": qualify_trainer(train), "exports": exports,
    }
    write(out / "report.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "contrast_observations"}, indent=2))


if __name__ == "__main__":
    main()
