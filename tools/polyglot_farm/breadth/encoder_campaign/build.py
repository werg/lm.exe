"""Release jointly qualified host and positional guest interpreters."""
from argparse import ArgumentParser
from collections import Counter
import inspect
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib


if __name__ == "__main__" and sys.argv[1:] == ["--native"]:
    import esolangs

    results = []
    for case in json.load(sys.stdin):
        options = case["input"]
        guest = esolangs.Language(case["language"])
        try:
            result = esolangs.run(case["language"], case["program"], stdin=options["stdin"],
                                  settings=guest.settings(**options["settings"]),
                                  seed=options["seed"],
                                  limits=esolangs.ExecutionLimits(max_steps=options["max_steps"]))
            results.append({"status": result.status, "output": result.observation.output})
        except (ValueError, RuntimeError) as error:
            results.append({"error": type(error).__name__})
    print(json.dumps(results, ensure_ascii=True))
    sys.exit(0)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "native_suites"))
from collect import ROOT, digest, dump, invoke, mounts_for, native_process_limit
from collect import require_train_language, wire, write

from esoteric import ARCHIVE_SHA256, LANGUAGES, REPO, REVISION, fixture_text
from esoteric_semantics import DEV
from tinker_js.multimodal_stage17 import build_multimodal_sft_datums, dispatch_unified_verifier
from tinker_multimodal.interpreter_apply import digest as artifact_digest, guest_prompt
from tinker_multimodal.pseudo_runner import run
from tinker_multimodal.pseudo_text import parse, reference, render


FAMILIES = {
    "brainfuck": {
        "rule": "Eight-bit modular tape cells grow in both directions. Match square brackets with nesting. "
                "Only ><+-.,[] are commands. Input consumes one character and stops on exhaustion. "
                "Output emits the cell byte. The instruction cap counts commands.",
        "alter": ("const modulus = 256;", "const modulus = 65536;"),
        "held": (),
    },
    "befunge": {
        "rule": "A rightward cursor traverses an 80-by-25 space-filled torus. Empty pops return zero. "
                "Digits push literals, string mode pushes bytes, arithmetic consumes right then left, "
                "branch commands consume truth values and the bridge advances twice. "
                "Numeric output appends space, character output emits the low byte, @ halts. "
                "Grid reads and writes pop y then x. This fragment excludes randomized direction.",
        "alter": ("const bridgeDistance = 2;", "const bridgeDistance = 1;"),
        "held": (),
    },
    "deadfish": {
        "rule": "The accumulator starts at zero. i increments, d decrements, s squares, o emits decimal plus LF. "
                "Reset only at exactly -1 or 256. Optional h halts. Ignore all other characters.",
        "alter": ("accumulator === 256", "accumulator >= 256"),
        "held": ("hello-ascii", "complexity-p0", "complexity-p2-repaired"),
    },
    "underload": {
        "rule": "Parentheses push their contents including nested quotations. : duplicates, ~ swaps, ! discards, "
                "* concatenates the lower stack element followed by the top, a wraps the top in parentheses, "
                "^ inserts the popped text before remaining instructions, S emits the popped string. "
                "Ignore whitespace. Count a quotation as one step.",
        "alter": ("stack.push(left + right);", "stack.push(right + left);"),
        "held": ("numeral-1024", "reverse-binary-minsky", "look-and-say"),
    },
    "slashes": {
        "rule": "A plain character emits itself. Backslash quotes the next character in ordinary text and fields. "
                "A /pattern/replacement/ rule repeatedly replaces the leftmost match in the unread source "
                "before reading resumes. An unfinished rule stops. Empty patterns run until the limit.",
        "alter": ("const firstMatch = true;", "const firstMatch = false;"),
        "held": ("hello-modifies-next", "bottles", "binary-to-unary", "unary-to-binary", "unary-to-roman"),
    },
    "subleq": {
        "rule": "Memory is both program and integer storage, with zero for unwritten cells. "
                "At a normal triple A B C write mem[B]-mem[A] to B; branch to C on a nonpositive result. "
                "A=-1 reads a byte into B, and B=-1 emits the low byte of mem[A]; both fall through. "
                "A negative or out-of-range program counter halts.",
        "alter": ("result <= 0 ? c", "result < 0 ? c"),
        "held": ("hello-loop",),
    },
    "nybbleist": {
        "rule": "The bounded direct-label fragment has X and Y as four-bit registers, initialized to zero. "
                "? reads a nibble high first; ! emits literal hex digits or register nibbles, "
                "packing high first and padding an unmatched final nibble with low zero. "
                "Subtraction wraps modulo 16. : sets a single-nibble label and # jumps through a literal or register. "
                "@ halts.",
        "alter": ("const highFirst = true;", "const highFirst = false;"),
        "held": ("hello",),
    },
}
REQUEST = (
    "The exported function takes (program, input). input contains stdin, max_steps, settings and seed. "
    "It returns exactly one JSON object with status and output. Preserve every output character. "
    "Use completed for normal termination and input_exhausted when the guest asks for unavailable input. "
    "The bounded evaluator may also report step_limit."
)


def cached_archive(cache, revision, sha256):
    path = cache / f"{revision}.tar.gz"
    if digest(path.read_bytes()) != sha256:
        raise ValueError(f"source archive digest mismatch for {revision}")
    return path


def extract(archive, target):
    if target.is_dir():
        return target
    with tempfile.TemporaryDirectory(dir=target.parent) as temp, tarfile.open(archive) as source:
        source.extractall(temp, filter="data")
        only, = Path(temp).iterdir()
        only.replace(target)
    return target


def source_identity(family, program):
    if family == "brainfuck":
        return digest(re.sub(r"[^][+\-<>.,]", "", program).encode())
    if family == "deadfish":
        return digest(re.sub(r"[^iosdh]", "", program).encode())
    if family == "befunge":
        return digest("\n".join(line.rstrip() for line in program.splitlines()).rstrip().encode())
    return digest(program.strip().encode())


def build_bank(out, families):
    bank, failures = {}, {}
    for family, spec in families.items():
        try:
            source = (HERE / f"{family}.js").read_text()
            original, change = spec["alter"]
            if source.count(original) != 1:
                raise ValueError(f"ambiguous substitution for {family}")
            targets = {}
            for variant, program in {"reference": source, "substitution": source.replace(original, change)}.items():
                tree = run("compile", source=program)
                text = render(tree)
                if parse(text) != tree:
                    raise ValueError("lossy positional IR transformation")
                form = {"format": "lm.pseudo/1", "text": text, "sha256": artifact_digest(tree)}
                targets[variant] = {"host": {"format": "host-js", "source": program},
                                    "tree": {"format": "lm.pseudo/1", "ir": tree}, "form": form,
                                    "host_sha256": digest(program.encode())}
            bank[family] = targets
        except (OSError, ValueError, RuntimeError) as error:
            failures[family] = {"error": str(error)[:450], "qualified": False}
    write(out / "artifacts.json", bank)
    return bank, failures


def native(root, python, items):
    with tempfile.TemporaryDirectory(prefix="native-encoder-campaign-") as directory:
        world = Path(directory)
        mounts = mounts_for(world, {}) + ["--ro-bind", str(root), "/upstream",
                                          "--ro-bind", str(Path(__file__).resolve()), "/observe.py"]
        tool = str(python)
        if not tool.startswith(("/usr/", "/nix/")):
            mounts += ["--ro-bind", tool, "/python"]
            tool = "/python"
        code, stdout, stderr, _ = invoke(mounts, [tool, "-B", "/observe.py", "--native"], cwd="/work",
                                         stdin=wire(items).encode(), env={"PYTHONPATH": "/upstream/src", "HOME": "/tmp"},
                                         seconds=22, memory_mb=1024, process_limit=native_process_limit())
        if code or stderr or any(world.iterdir()):
            raise ValueError(f"native observation failed ({code}): {stderr.decode(errors='replace')[-220:]}")
        return json.loads(stdout)


def route(artifact, items):
    request = {"artifact": artifact, "programs": [[case["program"], case["input"]] for case in items]}
    with tempfile.TemporaryDirectory(prefix="encoder-route-") as directory:
        mounts = mounts_for(Path(directory), {})
        for source, dest in (
            (HERE / "observe.mjs", "/app/encoder_campaign/observe.mjs"),
            (ROOT / "tools/lm_pseudo/core.mjs", "/app/lm_pseudo/core.mjs"),
            (ROOT / "node_modules/acorn", "/app/node_modules/acorn"),
        ):
            mounts += ["--ro-bind", str(source), dest]
        code, stdout, stderr, _ = invoke(
            mounts, ["/usr/bin/node", "--single-threaded", "--max-old-space-size=96", "--permission",
                     "--allow-fs-read=/app", "/app/encoder_campaign/observe.mjs"],
            cwd="/app", stdin=wire(request).encode(), env={"UV_THREADPOOL_SIZE": "1"}, seconds=24,
            memory_mb=1792, process_limit=native_process_limit(),
        )
        if code or stderr:
            raise ValueError(f"artifact route failed ({code}): {stderr.decode(errors='replace')[-250:]}")
        return json.loads(stdout)


def lineage(repo, revision, license):
    return {"oss_repo": "https://github.com/" + repo, "oss_commit": revision, "oss_license": license}


def fixtures(root, cache, out, families):
    cases = []
    notices = {"bangyen--esolangs": (REPO, REVISION, "GPL-3.0-or-later", root / "LICENSE")}
    for family, spec in families.items():
        manifest = root / LANGUAGES / family / "tests/cases.toml"
        table = tomllib.loads(manifest.read_text())
        for example in table["examples"]:
            program = fixture_text(manifest, example, "source")
            gold = fixture_text(manifest, example, "expected")
            if example.get("decode") or len(program.encode()) > 12000 or not gold or len(gold.encode()) > 15000:
                continue
            if family in {"brainfuck", "befunge"} and example.get("stop") == "steps":
                continue
            split = "dev" if example["id"] in spec["held"] else "train"
            cases.append({"id": f"{family}/{example['id']}", "family": family, "language": table["language"],
                          "program": program, "split": split, "source": manifest.relative_to(root).as_posix(),
                          "upstream_case": f"https://esolangs.org/w/index.php?oldid={table['oldid']}",
                          "input": {"stdin": example.get("stdin", ""), "settings": example.get("settings", {}),
                                    "max_steps": example.get("max_steps", 300000), "seed": example.get("seed")},
                          "gold": gold, "stop": example.get("stop", "halt"),
                          "lineage": lineage(REPO, REVISION, "GPL-3.0-or-later")})
    existing = ROOT / "runs/esoteric-semantics-final/native.private.json"
    baseline = json.loads(existing.read_bytes())
    projects = {
        "skx/bfcc": ("brainfuck", "GPL-2.0-or-later"),
        "catseye/Befunge-93": ("befunge", "CC0-1.0"),
    }
    for repo, (family, license) in projects.items():
        if family not in families:
            continue
        revision, sha256, notice = DEV[repo]
        project = extract(cached_archive(cache, revision, sha256), out / repo.replace("/", "--"))
        notices[repo.replace("/", "--")] = (repo, revision, license, project / notice)
        for previous in baseline["dev"]:
            if previous["project"] != repo or "oracle" not in previous or previous["id"].endswith(":factor"):
                continue
            program = (project / previous["source"]).read_bytes()
            if digest(program) != previous["raw_source_sha256"]:
                raise ValueError("held source does not match the previously independent native receipt")
            if "pangram" in previous["id"]:
                stdin = ("Pack my lunch box with five dozen liquor jugs.\n"
                         if previous["id"].endswith("-yes") else "semantic execution\n")
            else:
                input_file = (project / previous["source"]).with_suffix(".in")
                stdin = input_file.read_text() if input_file.is_file() else ""
            if digest(stdin.encode()) != previous["stdin_sha256"]:
                raise ValueError("held input does not match the previously independent native receipt")
            cases.append({"id": previous["id"].replace(":", "/"), "family": family, "language": previous["id"].split(":")[0],
                          "program": program.decode(), "source": previous["source"], "split": "dev",
                          "input": {"stdin": stdin, "settings": {}, "max_steps": 300000, "seed": None},
                          "independent_native_oracle": previous["reference_sha256"],
                          "gold": previous["oracle"]["output"], "stop": "halt",
                          "lineage": lineage(repo, revision, license)})
    prior_train_hashes = {prior["source_sha256"] for prior in baseline["train"] if "source_sha256" in prior}
    for case in cases:
        if case["split"] == "dev" and digest(case["program"].encode()) in prior_train_hashes:
            raise ValueError(f"{case['id']} was present in the prior esoteric training evidence")
    public_ids, held_ids = set(), set()
    for case in cases:
        key = (case["family"], source_identity(case["family"], case["program"]))
        target = public_ids if case["split"] == "train" else held_ids
        target.add(key)
    overlap = public_ids & held_ids
    cases = [case for case in cases if case["split"] == "dev"
             or (case["family"], source_identity(case["family"], case["program"])) not in overlap]
    return cases, notices, digest(existing.read_bytes())


def verify_family(family, cases, root, python, targets, out, budget):
    checkpoint = out / "checkpoints" / family
    checkpoint.mkdir(parents=True, exist_ok=True)
    records, aligned, pending = [], [], []
    for case in cases:
        key = digest(wire([case["language"], case["program"], case["input"], budget["protocol"]]).encode())
        receipt = checkpoint / (key + ".json")
        if receipt.exists():
            aligned.append({**case, "expected": json.loads(receipt.read_bytes())})
        else:
            pending.append((case, receipt))

    for start in range(0, len(pending), 5):
        group = pending[start:start + 5]
        subjects = [item[0] for item in group]
        try:
            first, second = (native(root, python, subjects) for _ in range(2))
            for (case, receipt), result, repeat in zip(group, first, second, strict=True):
                status = result.get("status")
                if result != repeat or result.get("output") != case["gold"]:
                    records.append({**case, "omission": "native differs from authored output or repeated observation"})
                elif (case["stop"] == "eof" and status != "input_exhausted"
                      or case["stop"] == "halt" and status != "completed"):
                    records.append({**case, "omission": "different authored termination contract"})
                else:
                    write(receipt, result)
                    aligned.append({**case, "expected": result})
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
            records.extend({**case, "omission": str(error)[:250]} for case in subjects)
    records.extend(aligned)
    if not aligned:
        return [], records
    views = {}
    for variant, entry in targets.items():
        for form in ("host", "tree"):
            results = []
            for start in range(0, len(aligned), 6):
                batch = aligned[start:start + 6]
                try:
                    results.extend(route(entry[form], batch))
                except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
                    results.extend({"error": str(error)[:250]} for _ in batch)
            views[(variant, form)] = results
    accepted = []
    for i, case in enumerate(aligned):
        exact = case["expected"]
        outcomes = [views[("reference", form)][i] for form in ("host", "tree")]
        if not all(item.get("value") == exact for item in outcomes):
            case["omission"] = {"reference_mismatch": outcomes}
            continue
        swaps = [views[("substitution", form)][i] for form in ("host", "tree")]
        # Runtime failures and timeouts provide weaker evidence than two
        # substitute artifacts agreeing on a completed, different result.
        if swaps[0] == swaps[1] and "value" in swaps[0] and swaps[0]["value"] != exact:
            case["substitution"] = swaps[0]["value"]
        accepted.append(case)
    return accepted, records


def apply_row(case, artifact, host_form, train):
    expected = wire(case["expected"])
    item = {
        **case["lineage"], "id": f"guest-campaign/{case['family']}/{host_form}/{case['id']}",
        "split": case["split"], "language": case["language"], "family": case["family"], "form": host_form,
        "source_path": case["source"], "source_sha256": digest(case["program"].encode()),
        "native_output_sha256": digest(expected.encode()),
    }
    if host_form == "pseudo":
        guest = {"program": case["program"], "input": case["input"]}
        spec = {"artifact": artifact["form"], "guest": guest}
        item.update(task_mode="neural_guest_apply", guest_execution=spec)
        prompt = guest_prompt(spec)
        verifier = {"kind": "neural_guest_apply", "expected_json": expected}
    else:
        item.update(task_mode="neural_interpreter_apply", host_artifact_sha256=artifact["host_sha256"])
        prompt = ("Execute the guest with the supplied host-js interpreter. " + REQUEST + "\n\n"
                  + artifact["host"]["source"] + "\nGuest arguments\n"
                  + wire([case["program"], case["input"]]))
        verifier = {"kind": "neural_interpreter_apply", "expected_json": expected}
    item["messages"] = [{"role": "user", "content": prompt}]
    grade = {**item, "verifier": verifier}
    if not dispatch_unified_verifier(grade, expected)["passed"]:
        raise ValueError("Stage17 rejected the native observation")
    if "substitution" in case and dispatch_unified_verifier(grade, wire(case["substitution"]))["passed"]:
        raise ValueError("Stage17 admitted the behavior-changing substitution")
    if train:
        item["messages"].append({"role": "assistant", "content": expected, "train": True})
        item["verifier"] = verifier
        require_train_language(item)
    return item, {"id": item["id"], "expected_json": expected}


def encode_rows(family, training, reference_artifact, alternate):
    pool = sorted(training, key=lambda e: (not bool(e.get("substitution")), len(e["program"]), e["id"]))[:2]
    witnesses = [{"program": e["program"], "input": e["input"], "native": e["expected"],
                  "source_sha256": digest(e["program"].encode())} for e in pool]
    rows = []
    for form in ("host", "pseudo"):
        positional = form == "pseudo"
        prompt = ("Implement a reusable interpreter for this bounded guest language. " + FAMILIES[family]["rule"]
                  + " " + REQUEST + "\n\nNative examples\n" + wire(witnesses) + "\n")
        if positional:
            prompt += reference() + "\nReturn only the complete positional lm.pseudo/1 module."
            answer = reference_artifact["form"]["text"]
            artifact_sha = reference_artifact["form"]["sha256"]
            wrong = alternate["form"]["text"]
        else:
            prompt += "Return only a standalone JavaScript module assigning module.exports."
            answer = reference_artifact["host"]["source"]
            artifact_sha = reference_artifact["host_sha256"]
            wrong = alternate["host"]["source"]
        row = {**pool[0]["lineage"], "id": f"guest-campaign/{family}/encode/{form}", "split": "train",
               "language": pool[0]["language"], "family": family, "form": form,
               "task_mode": "interpreter_encode", "source_path": pool[0]["source"],
               "artifact_sha256": artifact_sha, "wrong_artifact_sha256": digest(wrong.encode()),
               "messages": [{"role": "user", "content": prompt},
                            {"role": "assistant", "content": answer, "train": True}]}
        require_train_language(row)
        rows.append(row)
    return rows


def qualify_trainer(rows):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_cookbook.renderers import TrainOnWhat

    model = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_text())["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    longest = 0
    for row in rows:
        result, size = build_multimodal_sft_datums(renderer, TrainOnWhat.CUSTOMIZED,
                                                  row, max_ctx=16384, repo_root=ROOT)
        if len(result) != 1 or not any(weight > 0 for weight in result[0].loss_fn_inputs["weights"].data):
            raise ValueError("trained answer has no supervised tokens")
        longest = max(longest, size)
    return {"model": model, "datums": len(rows), "max_context_tokens": longest}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/guest-encoder-campaign")
    parser.add_argument("--only", nargs="+", choices=FAMILIES)
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/esoteric-published/cache")
    args = parser.parse_args()
    out, cache = args.out, args.cache
    out.mkdir(parents=True, exist_ok=True)
    roots = out / "sources"
    roots.mkdir(exist_ok=True)
    # Freeze all reference and alternate artifacts before opening guest files.
    baseline = ("brainfuck", "befunge", "deadfish", "underload", "slashes")
    families = {key: FAMILIES[key] for key in args.only or baseline}
    bank, failures = build_bank(out, families)
    families = {key: families[key] for key in bank}
    root = extract(cached_archive(cache, REVISION, ARCHIVE_SHA256), roots / "bangyen--esolangs")
    cases, notices, external = fixtures(root, cache, roots, families)
    python = Path(shutil.which("python3.13")).resolve(strict=True)
    worker_source = Path(__file__).read_text().split("\nHERE = ", 1)[0]
    control = [digest(worker_source.encode()), digest(inspect.getsource(native).encode()),
               digest(python.read_bytes()), ARCHIVE_SHA256,
               digest(Path(invoke.__code__.co_filename).read_bytes())]
    budget = {"protocol": digest(wire(control).encode())}
    trains, dev, oracles, operations = [], [], [], failures
    for family in families:
        try:
            subset = [case for case in cases if case["family"] == family]
            qualified, receipts = verify_family(family, subset, root, python, bank[family], out, budget)
            dump(out / f"{family}.native.jsonl", receipts)
            train = [case for case in qualified if case["split"] == "train"]
            held = [case for case in qualified if case["split"] == "dev"]
            swaps = [case["id"] for case in qualified if "substitution" in case]
            print(f"{family}: train={len(train)}, held={len(held)}, substitutions={len(swaps)}", flush=True)
            operations[family] = {
                "train_guests": len(train), "held_guests": len(held), "substitutions": swaps,
                "distinct_train_programs": len({source_identity(family, e["program"]) for e in train}),
                "distinct_held_programs": len({source_identity(family, e["program"]) for e in held}),
                "omissions": len(subset) - len(qualified), "qualified": bool(train and held and swaps),
            }
            if not operations[family]["qualified"]:
                continue
            ref, other = bank[family]["reference"], bank[family]["substitution"]
            trains.extend(encode_rows(family, train, ref, other))
            for case in qualified:
                for form in ("host", "pseudo"):
                    row, oracle = apply_row(case, ref, form, case["split"] == "train")
                    if case["split"] == "train":
                        trains.append(row)
                    else:
                        dev.append(row)
                        oracles.append(oracle)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            operations[family] = {"error": str(error)[:450], "qualified": False}
            print(f"{family}: {operations[family]}", flush=True)
    notice_dir = out / "notices"
    notice_dir.mkdir(exist_ok=True)
    pins = {}
    for name, (repo, revision, license, path) in notices.items():
        raw = path.read_bytes()
        (notice_dir / name).write_bytes(raw)
        pins[name] = {"repo": repo, "revision": revision, "license": license, "sha256": digest(raw)}
    if not trains:
        raise ValueError("no independent guest family was qualified")
    report = {
        "rows_per_language": Counter(r["language"] for r in trains),
        "rows_per_mode": Counter(r["task_mode"] for r in trains),
        "rows_per_form": Counter(r["form"] for r in trains),
        "train_rows": len(trains), "dev_prompts": len(dev), "families": operations, "pins": pins,
        "python_sha256": digest(python.read_bytes()), "native_protocol": budget["protocol"],
        "independent_native_receipt_sha256": external,
        "qualification_sha256": {family: digest((out / f"{family}.native.jsonl").read_bytes())
                                 for family in families if (out / f"{family}.native.jsonl").is_file()},
        "trainer": qualify_trainer(trains),
        "exports": {"train": dump(out / "train.jsonl", trains), "dev": dump(out / "dev.jsonl", dev),
                    "dev_private": dump(out / "dev.private.jsonl", oracles),
                    "artifacts": digest((out / "artifacts.json").read_bytes())},
    }
    write(out / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
