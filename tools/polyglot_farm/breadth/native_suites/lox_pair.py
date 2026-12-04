"""Pair dialect-aware Lox interpreter encoding with native guest Apply."""
from argparse import ArgumentParser
import ast
import json
from pathlib import Path
import tarfile
from urllib.request import urlopen

from collect import Case, HERE, PINS, ROOT, digest, dump, launch, native_process_limit
from collect import prepare, require_train_language, strip_tags, textual_cases, wire, write
from tinker_js.multimodal_stage17 import build_multimodal_sft_datums, dispatch_unified_verifier
from tinker_multimodal.interpreter_apply import digest as tree_digest, guest_prompt
from tinker_multimodal.pseudo_runner import apply_arguments, run
from tinker_multimodal.pseudo_text import parse, reference, render
from tinker_multimodal.semantic_json import observation

HOSTS = {"clox": False, "jlox": True}
HOST_RULE = {
    "clox": "Number equality follows IEEE comparisons, including NaN unequal to itself and signed zeros equal.",
    "jlox": "Number equality follows Java Double.equals, including NaN equal to itself and signed zeros distinct.",
}
RULES = (
    "Implement the print-and-variable fragment of Lox as module.exports(source, input). The input string is empty. "
    "Tokenize // comments, raw double-quoted strings, decimal numbers, literals, names and the documented operators. "
    "A statement may print an expression, initialize a variable, or evaluate an expression and discard the result. Bind names in statement order. "
    "Parse the whole source before executing statements. Parse parentheses and unary ! and -, then left-associative "
    "binary precedence from tightest to loosest: * /, + -, < <= > >=, == !=, and, or. "
    "Only nil and false are falsey. and and or evaluate lazily and return operands. "
    "Unary minus, numeric arithmetic and ordering require numbers. + also concatenates two strings. "
    "Equality never coerces types. Return an object with status, stdout, world_delta. "
    "A print emits the value followed by LF. The native nil text is nil. A runtime error stops with status 70 and "
    "preserves output already printed. Successful exit status is 0. Malformed syntax gives 65 and no output. "
    "The world_delta is an empty object. Scope covers the observed literal formatting in the examples."
)
TRAIN_GROUPS = {"operator", "logical_operator", "bool", "nil", "string", "number"}
PUBLIC = {"test/operator/add.lox", "test/number/nan_equality.lox"}
HELD_REPO = "SafraNako/lox-interpreter-from-scratch"
HELD_REVISION = "bffd89af75dfc7681925d2bfa290739155f4b9ed"
HELD_ARCHIVE_SHA256 = "3e37e14eede86b30f3efc43ace2384c11cab40103c1809c03328d62ca40b6c0c"
HELD_PATH = "tests/test_language.py"
HELD_FIXTURES = {
    "test_arithmetic_and_precedence",
    "test_division_by_zero_follows_ieee",
    "test_logical_operators_return_an_operand_and_short_circuit",
}

def equivalent(left, right):
    return observation(wire(left).encode()) == observation(wire(right).encode())


def lineage():
    repo, commit, _, license_id, _ = PINS["craftinginterpreters"]
    return {"oss_repo": "https://github.com/" + repo, "oss_commit": commit, "oss_license": license_id,
            "language": "Lox"}


def find_held(out, archive_path):
    if not archive_path.exists():
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://codeload.github.com/{HELD_REPO}/tar.gz/{HELD_REVISION}"
        with urlopen(url, timeout=60) as response:
            raw = response.read(8 * 1024 * 1024 + 1)
        if digest(raw) != HELD_ARCHIVE_SHA256:
            raise ValueError("held source archive differs from immutable pin")
        archive_path.write_bytes(raw)
    if digest(archive_path.read_bytes()) != HELD_ARCHIVE_SHA256:
        raise ValueError("held source archive differs from immutable pin")
    prefix = f"lox-interpreter-from-scratch-{HELD_REVISION}/"
    with tarfile.open(archive_path) as archive:
        notice = archive.extractfile(prefix + "LICENSE").read()
        fixture = archive.extractfile(prefix + HELD_PATH).read()
    (out / "held-LICENSE").write_bytes(notice)
    for node in ast.parse(fixture).body:
        if not isinstance(node, ast.FunctionDef) or node.name not in HELD_FIXTURES:
            continue
        assertion, = node.body
        call = assertion.test.left
        if not isinstance(call.func, ast.Name) or call.func.id != "prints":
            raise ValueError("held author oracle shape changed")
        source = ast.literal_eval(call.args[0])
        guest = source
        if node.name == "test_division_by_zero_follows_ieee":
            # Use the authored standalone equality statement without also
            # comparing platform-specific spellings of nonfinite numbers.
            guest, = [segment.strip() + ";" for segment in source.split(";") if "==" in segment]
        yield Case("craftinginterpreters", HELD_PATH, source, guest, {}, call.lineno)

def report_native(case, build, binary, limit):
    observations = {}
    for host, java in HOSTS.items():
        first, diagnostic = launch(case, build, binary, java=java, process_limit=limit)
        second, diagnostic_again = launch(case, build, binary, java=java, process_limit=limit)
        if first != second or diagnostic != diagnostic_again or first["status"] not in {0, 70}:
            raise ValueError(f"{host} native observation did not qualify")
        observations[host] = first
    return observations


def artifact_bank(out):
    source = (HERE / "lox-expressions.js").read_text()
    original = "return left === right;"
    assert source.count(original) == 1
    trees = {}
    for host, java in HOSTS.items():
        authored = source.replace(original, "return Object.is(left, right);") if java else source
        tree = run("compile", source=authored)
        text = render(tree)
        if parse(text) != tree:
            raise ValueError(f"{host} artifact did not round-trip")
        trees[host] = tree
    artifacts = {host: {"format": "lm.pseudo/1", "text": render(tree), "sha256": tree_digest(tree)}
                 for host, tree in trees.items()}
    write(out / "artifacts.json", artifacts)
    return trees, artifacts


def apply_row(entry, host, artifact, split):
    spec = {"artifact": artifact, "guest": {"program": entry["program"], "input": ""}}
    origin = ({"oss_repo": "https://github.com/" + HELD_REPO, "oss_commit": HELD_REVISION,
               "oss_license": "MIT", "language": "Lox"} if split == "dev" else lineage())
    row = {**origin, "id": f"lox-expression/{entry['path']}:{entry['line']}/{host}",
           "source_path": entry["path"], "source_sha256": entry["source_sha256"], "split": split,
           "task_mode": "neural_guest_apply", "guest_execution": spec, "family": host,
           "messages": [{"role": "user", "content": guest_prompt(spec)}]}
    verifier = {"kind": "neural_guest_apply", "expected_json": wire(entry["observations"][host])}
    if split == "train":
        row["messages"].append({"role": "assistant", "content": verifier["expected_json"], "train": True})
        row["verifier"] = verifier
    return row, verifier


def encode_row(host, public, artifacts):
    examples = [{"source": entry["program"], "native": entry["observations"][host]} for entry in public]
    support = [{key: entry[key] for key in ("path", "line", "source_sha256")} for entry in public]
    doc = RULES + "\n" + HOST_RULE[host] + "\n" + reference() + "\n" + wire(examples)
    prompt = doc + "\nReturn only the complete positional lm.pseudo/1 program. The artifact must accept unseen guests."
    return {**lineage(), "id": "lox-expression/encode/" + host, "split": "train", "task_mode": "interpreter_encode",
            "source_path": "java/com/craftinginterpreters/lox/Interpreter.java" if HOSTS[host] else "c/vm.c",
            "artifact_sha256": artifacts[host]["sha256"], "family": host, "public_support": support,
            "messages": [{"role": "user", "content": prompt},
                         {"role": "assistant", "content": artifacts[host]["text"], "train": True}]}


def verify_rows(rows):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_cookbook.renderers import TrainOnWhat

    model = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_text())["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    longest = 0
    for row in rows:
        require_train_language(row)
        datums, length = build_multimodal_sft_datums(renderer, TrainOnWhat.CUSTOMIZED,
                                                       row, max_ctx=16384, repo_root=ROOT)
        if len(datums) != 1 or not any(weight > 0 for weight in datums[0].loss_fn_inputs["weights"].data):
            raise ValueError("normal trainer did not supervise the encoded or native target")
        longest = max(longest, length)
    return {"model": model, "datums": len(rows), "max_context_tokens": longest}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/lox-expression-interpreter")
    parser.add_argument("--held-archive", type=Path, default=ROOT / "runs/lox-expression-interpreter-source/held.tar.gz")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/polyglot-breadth/native-suites/cache")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    trees, artifacts = artifact_bank(out)
    root, build, binary = prepare("craftinginterpreters", args.cache)
    (out / "LICENSE").write_bytes((root / "LICENSE").read_bytes())
    train_candidates = [case for case in textual_cases("craftinginterpreters", root)
                        if Path(case.path).parent.name in TRAIN_GROUPS and case.oracle["status"] in {0, 70}]
    cases = {"train": train_candidates, "dev": list(find_held(out, args.held_archive))}
    if len(cases["dev"]) != len(HELD_FIXTURES):
        raise ValueError("missing held upstream author fixtures")
    native, omissions, train, dev, oracles = [], {}, [], [], []
    process_limit = native_process_limit()
    for split, batch in cases.items():
        by_host = {host: apply_arguments(tree, [[case.guest, ""] for case in batch]) for host, tree in trees.items()}
        for i, case in enumerate(batch):
            identity = f"{case.path}:{case.line}"
            try:
                observations = report_native(case, build, binary, process_limit)
                if any("value" not in results[i] or not equivalent(results[i]["value"], observations[host])
                       for host, results in by_host.items()):
                    raise ValueError("frozen IR and native host observations disagree")
                if split == "train" and case.path != "test/number/nan_equality.lox":
                    oracle = case.oracle
                    if any(obs["status"] != oracle["status"] or obs["stdout"] != oracle["stdout"]
                           for obs in observations.values()):
                        raise ValueError("native hosts disagree with authored expectation")
            except (ValueError, RuntimeError, OSError) as exc:
                omissions[identity] = str(exc)
                continue
            entry = {"path": case.path, "line": case.line, "source_sha256": digest(case.source.encode()),
                     "executed_sha256": digest(case.guest.encode()), "program": case.guest,
                     "observations": observations, "contrast": not equivalent(*observations.values()), "split": split}
            native.append(entry)
            for host in HOSTS:
                other = next(key for key in HOSTS if key != host)
                row, verifier = apply_row(entry, host, artifacts[host], split)
                graded = {**row, "verifier": verifier}
                if not dispatch_unified_verifier(graded, verifier["expected_json"])["passed"]:
                    raise ValueError("normal loss verifier did not accept the native answer")
                swapped = dispatch_unified_verifier(graded, wire(observations[other]))
                if swapped["passed"] == entry["contrast"]:
                    raise ValueError("native cross-host answer control did not discriminate")
                forged = {**graded, "guest_execution": {**row["guest_execution"], "artifact": artifacts[other]}}
                if dispatch_unified_verifier(forged, verifier["expected_json"])["reason"] != "invalid_guest_artifact_binding":
                    raise ValueError("trainer admitted an inconsistent interpreter binding")
                if split == "train":
                    train.append(row)
                else:
                    dev.append(row)
                    oracles.append({"id": row["id"], "expected_json": verifier["expected_json"]})
    write(out / "omissions.json", omissions)
    public = [e for e in native if e["path"] in PUBLIC]
    if len(public) != len(PUBLIC) or not any(e["contrast"] for e in public):
        raise ValueError("missing public behavior-changing witness")
    if len(dev) != 2 * len(cases["dev"]) or not any(e["split"] == "dev" and e["contrast"] for e in native):
        raise ValueError("missing held behavior-changing witness")
    if {r["executed_sha256"] for r in native if r["split"] == "dev"} & {
        r["executed_sha256"] for r in native if r["split"] == "train"
    }:
        raise ValueError("training and held guest bytes overlap")
    encode = [encode_row(host, public, artifacts) for host in HOSTS]
    train_rows = encode + train
    report = {
        "train_rows": len(train_rows), "encode_rows": len(encode), "apply_rows": len(train), "held_rows": len(dev),
        "native_programs": len(native), "native_contrasts": [e for e in native if e["contrast"]],
        "host_artifacts": {"clox": digest(binary.read_bytes()),
                           "jlox_classes": {p.relative_to(build / "build/java").as_posix(): digest(p.read_bytes())
                                            for p in (build / "build/java").rglob("*.class")}},
        "encoded_artifacts": {host: artifact["sha256"] for host, artifact in artifacts.items()},
        "trainer": verify_rows(train_rows), "omissions": omissions,
        "exports": {"train": dump(out / "train.jsonl", train_rows),
                    "encode_train": dump(out / "encode-train.jsonl", encode),
                    "apply_train": dump(out / "apply-train.jsonl", train),
                    "dev": dump(out / "dev.jsonl", dev),
                    "dev_private": dump(out / "dev.private.jsonl", oracles), "native": dump(out / "native.jsonl", native)},
        "notices_sha256": digest((out / "LICENSE").read_bytes()),
        "held_project": {"repo": HELD_REPO, "revision": HELD_REVISION,
                         "archive_sha256": HELD_ARCHIVE_SHA256,
                         "notice_sha256": digest((out / "held-LICENSE").read_bytes())}, **lineage(),
    }
    write(out / "report.json", report)
    print(json.dumps({key: report[key] for key in ("train_rows", "encode_rows", "apply_rows", "held_rows", "exports")}, indent=2))


if __name__ == "__main__":
    main()
