"""Generate and execute the pinned independent Flowchart F1-F3 stages."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = "inkling-v17-stage5-flowchart-f3"
REPO = "https://github.com/enotvtapke/partial-evaluator"
REVISION = "6eace521a7f6542c6718225547857a485bb42e8d"
LICENSE = "BSD-3-Clause"
GHC = Path("/nix/store/7337d9saaqw6qpwcqb4042mmdz8ic38n-ghc-9.12.4.20261102/bin/ghc")
DEFAULT_CONFS = (
    Path("/nix/store/15c4ans1lq3zk442bflrzjppgrpba5yn-unordered-containers-0.2.21"),
    Path("/nix/store/m4gqa75fnmjrrx5v5iwk5b9jxdhycflk-hashable-1.5.1.0"),
)
MIX = "src/Flowchart/Mix.hs"
AST = "src/Flowchart/AST.hs"
DIVISION = "src/Flowchart/DivisionCalculator.hs"
INTERPRETER = "src/Turing/Interpreter.hs"
GUEST = "test/Turing/TestPrograms.hs"
TAPES = [[1, 1, 0, 1, 0, 1], [0, 1], [1, 0], [1, 1, 1, 0, 0], [0]]
FLOWCHART_SOURCES = [
    MIX, AST, DIVISION, "src/Flowchart/DSL.hs", "src/Flowchart/LiveVariablesAnalyser.hs",
    "src/Flowchart/Interpreter/Builtin.hs", "src/Flowchart/Interpreter/EvalState.hs",
    "src/Flowchart/Interpreter/Interpreter.hs",
]


def sha(raw):
    return sha256(raw).hexdigest()


def wire(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], timeout=90)


def pinned(source):
    source.mkdir(parents=True, exist_ok=True)
    if not (source / ".git").exists():
        git(source, "init", "-q")
    check = subprocess.run(["git", "-C", str(source), "cat-file", "-e", REVISION + "^{commit}"],
                           capture_output=True, check=False)
    if check.returncode:
        git(source, "fetch", "--depth=1", REPO, REVISION)
    names = git(source, "ls-tree", "-r", "--name-only", REVISION).decode().splitlines()
    return {name: git(source, "show", f"{REVISION}:{name}") for name in names}


def isolated(args, mounts=(), seconds=45, allow_error=False):
    base = ["bwrap", "--unshare-all", "--die-with-parent", "--clearenv", "--setenv", "HOME", "/tmp",
            "--setenv", "PATH", "/usr/bin:/bin", "--ro-bind", "/nix/store", "/nix/store", "--ro-bind", "/usr", "/usr",
            "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]
    for entry in ("lib", "lib64", "bin"):
        top = Path("/") / entry
        if top.is_symlink():
            base += ["--symlink", str(top.readlink()), str(top)]
        else:
            base += ["--ro-bind", str(top), str(top)]
    start = perf_counter_ns()
    run = subprocess.run([*base, *mounts, *map(str, args)], capture_output=True, timeout=seconds)
    elapsed = perf_counter_ns() - start
    if run.returncode and not allow_error:
        raise ValueError(f"{list(map(str, args))}: {run.stderr.decode(errors='replace')[-3500:]}")
    return run, elapsed


def compile_tools(sources, work, ghc, closures):
    upstream = work / "upstream"
    for path, data in sources.items():
        dest = upstream / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    db = work / "db"
    db.mkdir()
    for closure in closures:
        configs = sorted(closure.rglob("*.conf"))
        if not configs:
            raise ValueError(f"No GHC package descriptions in {closure}")
        for config in configs:
            shutil.copyfile(config, db / config.name)
    mounts = ("--bind", str(work), "/work", "--chdir", "/work")
    isolated([str(ghc) + "-pkg", "recache", "--package-db", "/work/db"], mounts)
    common = [ghc, "-package-db", "/work/db", "-O1", "-Wno-x-partial"]
    isolated([*common, "-i/work/upstream/src", "-outputdir", "/work/build-upstream",
              "/work/upstream/app/Main.hs", "-o", "/work/upstream-generate"], mounts, seconds=100)
    for name in ("capture", "execute"):
        shutil.copyfile(HERE / f"{name}.hs", work / f"{name}.hs")
    # Keep upstream runProgram verbatim without requiring the Hspec test runner.
    capture_deps = work / "capture-deps"
    capture_deps.mkdir()
    original_utils = sources["test/TestUtils.hs"].decode()
    utilities = (
        "module TestUtils (runProgram) where\n"
        "import Flowchart.AST\n"
        "import Flowchart.Interpreter.Interpreter\n"
        "import Flowchart.Interpreter.EvalState\n"
        + original_utils[original_utils.index("runProgram ::"):]
    )
    (capture_deps / "TestUtils.hs").write_text(utilities)
    isolated([*common, "-i/work/upstream/src", "-i/work/capture-deps", "-i/work/upstream/test",
              "-outputdir", "/work/build-capture", "/work/capture.hs", "-o", "/work/bin-capture"],
             mounts, seconds=100)
    # The replay evaluator needs Read for the byte-exact Show representation.
    # No specializer, test fixture, guest or interpreter definition is linked.
    replay_sources = work / "replay"
    for name, body in sources.items():
        if not name.startswith("src/Flowchart/") or name == MIX:
            continue
        if name == AST:
            body = re.sub(rb"deriving \(([^)]+)\)", rb"deriving (\1, Read)", body)
        dest = replay_sources / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
    isolated([*common, "-i/work/replay/src", "-outputdir", "/work/build-execute",
              "/work/execute.hs", "-o", "/work/bin-execute"], mounts, seconds=100)
    return {
        "runtime_sources": sorted(path.relative_to(replay_sources).as_posix() for path in replay_sources.rglob("*.hs")),
        "read_only_ast_patch": sha((replay_sources / AST).read_bytes()),
    }


def run_stages(work):
    files = work / "captured"
    files.mkdir()
    baseline, generator_ns = isolated(["/tool"], ["--ro-bind", str(work / "upstream-generate"), "/tool"])
    isolated(["/tool", "capture"], ["--ro-bind", str(work / "bin-capture"), "/tool", "--bind",
                                    str(files), "/world", "--chdir", "/world"])
    f3_prefix = b"Third Futamura projection compiler generator for FlowChart:\n"
    if baseline.stdout != f3_prefix + (files / "f3.prog").read_bytes():
        raise ValueError("The direct F3 artifact changed relative to the upstream executable")
    for result, expected in (("f1.prog", "expected-target.prog"), ("f2.prog", "expected-compiler.prog")):
        if (files / result).read_bytes() != (files / expected).read_bytes():
            raise ValueError(f"{result} disagrees with the upstream golden artifact")
    execute = work / "bin-execute"

    def stage(mode, artifact, args=None, allow_error=False):
        mounts = ["--ro-bind", str(execute), "/tool", "--ro-bind", str(artifact), "/artifact"]
        if args is not None:
            mounts += ["--ro-bind", str(args), "/args"]
        return isolated(["/tool", mode, "/artifact", "/args"], mounts, allow_error=allow_error)

    produced, compiler_ns = stage("generate", files / "f3.prog", files / "compiler-input.values")
    (files / "f3-compiler.prog").write_bytes(produced.stdout)
    if produced.stdout != (files / "f2.prog").read_bytes():
        raise ValueError("Generated F3 compiler differs from the direct F2 upstream oracle")
    self_generated, self_ns = stage("generate", files / "f3.prog", files / "self-input.values")
    if self_generated.stdout != (files / "f3.prog").read_bytes():
        raise ValueError("The generated Flowchart compiler generator did not reproduce itself")
    target_times = {}
    for route, artifact in (("f2", "f2.prog"), ("f3", "f3-compiler.prog")):
        made, elapsed = stage("generate", files / artifact, files / "target-input.values")
        if made.stdout != (files / "f1.prog").read_bytes():
            raise ValueError(f"{route} target differs from the direct F1 upstream oracle")
        (files / f"{route}-target.prog").write_bytes(made.stdout)
        target_times[route] = elapsed

    # Independently compute the upstream machine's dynamic tape observations.
    def tape_value(items):
        return "List [" + ",".join(f"IntLiteral {x}" for x in items) + "]"

    expected = []
    for tape in TAPES:
        zero = tape.index(0)
        expected.append([1, *tape[zero + 1:]])
    oracle = ("[" + ",".join(map(tape_value, expected)) + "]").encode()
    if oracle != (files / "native-results.values").read_bytes():
        raise ValueError("Original interpreter disagreed with the arithmetic tape oracle")

    def observe(artifact, allow_error=False):
        return stage("apply", files / artifact, files / "tapes.values", allow_error=allow_error)

    applications = {}
    for artifact in ("f1.prog", "f2-target.prog", "f3-target.prog"):
        actual, elapsed = observe(artifact)
        if actual.stdout != oracle:
            raise ValueError(f"{artifact} disagreed with the full flat tape returns")
        applications[artifact] = {"observed": expected, "wall_ns": elapsed}
    wrong_generator, _ = stage("generate", files / "f2.prog", files / "compiler-input.values", allow_error=True)
    if wrong_generator.returncode == 0:
        raise ValueError("The real F2 compiler incorrectly passed the F3 compilation boundary")
    (files / "wrong-target-input.values").write_text("[[" + tape_value(TAPES[0]) + "]]")
    wrong_residual, _ = stage("apply", files / "wrong-target.prog", files / "wrong-target-input.values")
    if wrong_residual.stdout == ("[" + tape_value(expected[0]) + "]").encode():
        raise ValueError(f"The genuine search residual did not serve as a runnable wrong artifact: {wrong_residual}")
    parts, _ = stage("blocks", files / "f3.prog")
    return files, parts.stdout.decode(), stage, {
        "f3_direct_wall_ns": generator_ns, "f3_compiler_wall_ns": compiler_ns, "self_generation_wall_ns": self_ns,
        "self_generated_generator_sha256": sha(self_generated.stdout),
        "compilation_wall_ns": target_times, "applications": applications,
        "inputs": TAPES, "upstream_authored_case_indices": [0], "additional_holdout_case_indices": [1, 2, 3, 4],
        "wrong_compiler_as_generator": {"exit": wrong_generator.returncode,
                                        "stderr": wrong_generator.stderr.decode().strip()[:300]},
        "wrong_search_target": {"exit": wrong_residual.returncode, "actual": wrong_residual.stdout.decode()},
    }


def text_sections(sources, keys):
    return "\n\n".join(f"--- {key} ---\n{sources[key].decode()}" for key in keys)


def make_row(key, projection, prompt, answer, trace, source_names, artifact):
    return {
        "id": f"flowchart-native/{key}", "split": "train", "language": "haskell", "track": "futamura",
        "projection": projection, "passed": True, "oss_repo": REPO, "oss_commit": REVISION, "oss_license": LICENSE,
        "oss_files": source_names, "artifact_sha256": sha(artifact),
        "mechanistic_trace": trace,
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
    }


def plan(parts, tokenizer):
    variables, *payload = parts.splitlines()
    blocks = [line.split("\t", 1) for line in payload]
    if len({label for label, _ in blocks}) != len(blocks):
        raise ValueError("Generator block labels do not uniquely identify windows")
    windows = []
    end = 0
    while end < len(blocks):
        start = end
        answer = ""
        while end < len(blocks):
            attempt = "\n".join(filter(None, (answer, blocks[end][1])))
            if len(tokenizer.encode(attempt, add_special_tokens=False)) > 7000:
                break
            answer = attempt
            end += 1
        if end == start:
            raise ValueError(f"Single generated basic block exceeds the response cap: {blocks[start][0]}")
        windows.append(([label for label, _ in blocks[start:end]], answer))
    return variables, windows


def assemble(layout, answers):
    if len(layout["windows"]) != len(answers):
        raise ValueError("Missing or extra generator window")
    blocks = []
    for expected, answer in zip(layout["windows"], answers, strict=True):
        lines = answer.splitlines()
        labels = []
        for line in lines:
            match = re.match(r'^BasicBlock \(Label "([^"]+)"\) ', line)
            if not match:
                raise ValueError("Answer line is not a canonical Flowchart BasicBlock")
            labels.append(match[1])
        if expected != labels:
            raise ValueError("Generator block order, labels or count changed")
        blocks.extend(lines)
    return ("Prog (Program " + layout["variables"] + " [" + ",".join(blocks) + "])").encode()


def rows_for(sources, files, parts, stage):
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    sys.path.insert(0, str(HERE.parent / "lm_mix/transfer"))
    from windows import audit

    config = json.loads((ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json").read_bytes())
    model = config["model"]
    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)
    mix_prereqs = FLOWCHART_SOURCES
    programs = {route: (files / f"{route}.prog").read_bytes() for route in ("f1", "f2", "f3")}
    f1_sources = [*mix_prereqs, INTERPRETER, GUEST]
    f2_sources = [*mix_prereqs, INTERPRETER]
    f1 = make_row(
        "f1-turing-target", "F1",
        "Use the supplied Flowchart mix to specialize turingInterpreter with only the machine q fixed "
        "to replaceFirstOne. Derive the static-variable division via programStaticVars. Leave the right "
        "tape dynamic. Return the complete target as the canonical Haskell Show representation "
        "of a Value (Prog (Program ...)), without any surrounding text.\n\n"
        + text_sections(sources, f1_sources),
        programs["f1"].decode(),
        "The guest program q controls the static interpreter dispatch. The live dynamic value right "
        "is the input tape. Only residual checks and movements for this fixed program remain.",
        f1_sources, programs["f1"],
    )
    f2 = make_row(
        "f2-turing-compiler", "F2",
        "Self-apply the supplied Flowchart mix to generate a compiler for turingInterpreter. Apply "
        'programStaticVars mix ["program","staticVars"], then fix its inner program to turingInterpreter '
        'and its inner staticVars to programStaticVars turingInterpreter ["q"]. Leave the binding list '
        "vs0 dynamic. Return the complete compiler as the canonical Haskell Show representation "
        "of a Value (Prog (Program ...)), without any surrounding text.\n\n"
        + text_sections(sources, f2_sources),
        programs["f2"].decode(),
        "Self-application fixes the Turing interpreter and its binding-time division in the compiler. "
        "The compiler receives only the object machine binding for q and produces the dynamic-tape target.",
        f2_sources, programs["f2"],
    )
    apply = make_row(
        "apply-authored-turing-tape", "Apply",
        "Run the generated Flowchart target on the single dynamic right-tape argument "
        f"{json.dumps(TAPES[0])}. Return only the resulting flat JSON integer array, "
        "in the order produced by the Flowchart evaluator.\n\n"
        "Complete native target:\n" + programs["f1"].decode(),
        wire([1, 1, 0, 1]),
        "The generated machine advances over the leading ones, overwrites the first zero with one, "
        "and returns the remaining right tape from that position.",
        [INTERPRETER, GUEST, "test/Turing/InterpreterSpec.hs"], programs["f1"],
    )
    variables, windows = plan(parts, tokenizer)
    layout = {"variables": variables, "windows": [labels for labels, _ in windows]}
    receipts = {}
    rows = [f1, f2, apply]
    all_labels = [label for labels, _ in windows for label in labels]
    for index, (labels, answer) in enumerate(windows):
        first = all_labels.index(labels[0])
        last = first + len(labels) - 1
        rows.append(make_row(
            f"f3-generator-window-{index:02}", "F3",
            "Construct the compiler generator by the third Futamura projection. Evaluate mix on "
            'program=mix, staticVars=programStaticVars mix ["program","staticVars"], and vs0 with '
            "the very same mix program and its own static-variable division as the inner program "
            "and inner staticVars. The residual accepts a dynamic vs0 binding list with the "
            "interpreter program and its static-variable division.\n\n"
            f"Complete generator order by label: {', '.join(all_labels)}.\n"
            f"Emit only blocks {first} through {last} (0-based): {', '.join(labels)}. "
            "Use the canonical Haskell Show representation of each BasicBlock, one block per line, "
            "in that order. Do not include surrounding program syntax, separator commas or Markdown.\n\n"
            + text_sections(sources, mix_prereqs),
            answer,
            "The generator has static access to the mix implementation and its binding-time division. "
            "The dynamic input describes the next interpreter and its division. Each emitted block is "
            "assembled at its assigned position. The assembled generator must generate the authentic "
            "Turing compiler without the generic mixer.",
            mix_prereqs, programs["f3"],
        ))
    for row in rows:
        result = audit(renderer, tokenizer, row, config["max_ctx"], config.get("effort", 0.5),
                       config["likelihood_rl_max_thought_tokens"])
        if result["action_tokens"] > config["max_tokens"]:
            raise ValueError(f"{row['id']} exceeds the native course response limit: {result}")
        receipts[row["id"]] = result
    answers = [row["messages"][-1]["content"] for row in rows if row["projection"] == "F3"]
    assembled = assemble(layout, answers)
    if assembled != programs["f3"]:
        raise ValueError("The training completions did not reassemble the exact native generator")
    try:
        assemble(layout, answers[:-1])
    except ValueError:
        pass
    else:
        raise ValueError("Missing generator window was not rejected")
    candidate = files / "assembled-f3.prog"
    candidate.write_bytes(assembled)
    made_compiler, _ = stage("generate", candidate, files / "compiler-input.values")
    if made_compiler.stdout != programs["f2"]:
        raise ValueError("Reassembled training answers did not produce the verified compiler")
    return rows, layout, receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / BASE)
    parser.add_argument("--source", type=Path, default=ROOT / "runs" / BASE / "upstream")
    parser.add_argument("--ghc", type=Path, default=GHC)
    parser.add_argument("--package-closure", type=Path, action="append")
    args = parser.parse_args()
    base = args.out.resolve().relative_to(ROOT / "runs").as_posix()
    args.out.mkdir(parents=True, exist_ok=True)
    sources = pinned(args.source)
    version = isolated([args.ghc, "--version"])[0].stdout.decode().strip()
    with TemporaryDirectory(prefix="native-flowchart-f3-") as directory:
        work = Path(directory)
        toolchain = compile_tools(sources, work, args.ghc, args.package_closure or DEFAULT_CONFS)
        files, parts, stage, native = run_stages(work)
        rows, layout, lengths = rows_for(sources, files, parts, stage)
        blobs = {}
        for name in ("f3.prog", "f2.prog", "f1.prog"):
            raw = (files / name).read_bytes()
            packed = gzip.compress(raw, mtime=0)
            archive = name + ".gz"
            (args.out / archive).write_bytes(packed)
            blobs[name] = {"sha256": sha(raw), "size": len(raw), "archive": archive,
                           "archive_sha256": sha(packed)}
    raw = b"".join(wire(row).encode() + b"\n" for row in rows)
    (args.out / "train.jsonl").write_bytes(raw)
    (args.out / "LICENSE").write_bytes(sources["LICENSE"])
    dump(args.out / "layout.json", layout)
    counts = {projection: sum(row["projection"] == projection for row in rows) for projection in ("F1", "F2", "F3", "Apply")}
    receipt = {
        "repo": REPO, "revision": REVISION, "license": LICENSE, "compiler": version, "toolchain": toolchain,
        "source_sha256": {name: sha(sources[name]) for name in (
            *FLOWCHART_SOURCES, INTERPRETER, GUEST, "app/Main.hs", "test/Flowchart/MixSpec.hs",
            "test/Flowchart/TestPrograms.hs", "test/Turing/InterpreterSpec.hs",
        )},
        "artifacts": blobs, "native": native, "rows": counts, "renderer": lengths,
        "exports": {"train": sha(raw)}, "layout_sha256": sha((args.out / "layout.json").read_bytes()),
        "incomplete_construction_rejected": True, "assembled_generator_produced_verified_compiler": True,
        "qualification": {
            "unique_native_tapes": len(TAPES), "residual_applications": len(TAPES) * len(native["applications"]),
            "wrong_compiler_rejected": native["wrong_compiler_as_generator"]["exit"] != 0,
            "runnable_wrong_target_rejected": native["wrong_search_target"]["exit"] == 0,
            "self_generated_generator_sha256": native["self_generated_generator_sha256"],
        },
    }
    dump(args.out / "receipt.json", receipt)
    train = f"{base}/train.jsonl"
    identifier = "native-flowchart-futamura-projection"
    dump(args.out / "registry.json", {
        "inventory_entry": {
            "id": identifier, "operator": "specialize", "evidence": "native_reference",
            "path": f"{base}/receipt.json", "rows": [train], "row_sha256": {train: ["exports", "train"]},
            "select": ["artifacts", "exports", "qualification", "renderer", "rows", "assembled_generator_produced_verified_compiler"],
            "workload": "flowchart_self_application_and_turing_compilation", "effect": "pure_tape_return",
            "supporting_notices": [{
                "repo": REPO, "revision": REVISION, "license": LICENSE, "path": "LICENSE",
                "runs_copy": f"{base}/LICENSE", "sha256": sha(sources["LICENSE"]),
            }],
        },
        "sources": [{"path": train, "inventory": identifier, "pool": "likelihood_rl_sources", "privileged_trace": True}],
    })
    print(json.dumps({"rows": counts, "artifacts": blobs, "renderer": lengths}, indent=2))


if __name__ == "__main__":
    main()
