"""Build and qualify frozen Thue guest-Apply rows from pinned OSS fixtures."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tarfile
import tempfile
import tomllib

from tinker_js.multimodal_stage17 import build_multimodal_sft_datums, dispatch_unified_verifier
from tinker_multimodal.interpreter_apply import digest, guest_prompt, wire
from tinker_multimodal.pseudo_runner import apply_arguments, run
from tinker_multimodal.pseudo_text import parse, render
from tinker_multimodal.semantic_json import observation
from tinker_multimodal.transform_cli import invoke

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PINS = {
    "catseye/Thue": (
        "fe374a58c4529d8e7a9ff2394368c048045b6f24",
        "1fd9f109a12be078d33a4a8a5aead91a00be18e334b5dbb1cfa6b2a9725ed390",
    ),
    "bangyen/esolangs": (
        "203bf6fcd8f1bea0f73b2fba61d17aee0086aae6",
        "39fcdbd6545f02bec2b81f28ede00bae81ad714f1d3e6de4be18bdb5b521f441",
    ),
}
POLICIES = ("left", "right")
FIXTURES = "src/esolangs/languages/thue/tests/cases.toml"
STEP = '''\t strcpy (dataspace, tempspace);'''
OBSERVE = STEP + '''
         if (obs_steps++ < 6)
             fprintf(stderr, "STEP %d %ld %s\\n", temp, (long)(line - dataspace), dataspace);
         if (obs_steps >= 512) return 3;
'''
FINAL = ''' return (0);
}'''
RECORD_FINAL = ''' fprintf(stderr, "FINAL %s\\n", dataspace);
''' + FINAL


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def unpack(root, cache, repo):
    rev, expected = PINS[repo]
    raw = (cache / (rev + ".tar.gz")).read_bytes()
    if sha(raw) != expected:
        raise ValueError(f"{repo}: upstream archive integrity failure")
    with tarfile.open(fileobj=BytesIO(raw), mode="r:gz") as archive:
        archive.extractall(root, filter="data")
    return root / (repo.split("/")[1] + "-" + rev)


def instrument(source):
    for anchor in (STEP, FINAL, " order = 0;"):
        if source.count(anchor) != 1:
            raise ValueError("Pinned native instrumentation anchor changed")
    return (source.replace(STEP, OBSERVE)
            .replace(FINAL, RECORD_FINAL)
            .replace(" order = 0;", " int obs_steps = 0;\n order = 0;"))


def execute(work, argv, stdin=b""):
    mounts = ["--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
              "--ro-bind", "/etc/alternatives", "/etc/alternatives", "--dev", "/dev", "--tmpfs", "/tmp", "--bind", str(work), "/work"]
    status, stdout, stderr, _ = invoke(mounts, argv, cwd="/work", stdin=stdin, seconds=3)
    if status:
        raise ValueError(f"Native {argv[0]} exited {status}")
    return stdout.decode("ascii"), stderr.decode("ascii")


def native(work, program, stdin, policy):
    (work / "guest.t").write_bytes(program.encode("ascii"))
    argv = ["/work/trace", "/work/guest.t", policy[0]]
    stdout, stderr = execute(work, argv, stdin.encode("ascii"))
    original, diagnostics = execute(work, ["/work/original", *argv[1:]], stdin.encode("ascii"))
    lines = stderr.split("\n")
    if stdout != original or diagnostics or lines[-1] or not lines[-2].startswith("FINAL "):
        raise ValueError("Unexpected native diagnostic or instrumentation changed stdout")
    trace = []
    for line in lines[:-2]:
        tag, rule, index, state = line.split(" ", 3)
        if tag != "STEP":
            raise ValueError("Unexpected native transition")
        trace.append([int(rule), int(index), state])
    return {"state": lines[-2][6:], "output": stdout, "trace": trace}


def write_rows(path, rows):
    raw = "".join(wire(row) + "\n" for row in rows).encode()
    path.write_bytes(raw)
    return sha(raw)


def qualify_trainer(rows):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_cookbook.renderers import TrainOnWhat

    model = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_text())["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    max_length = 0
    for row in rows:
        datums, length = build_multimodal_sft_datums(renderer, TrainOnWhat.CUSTOMIZED,
                                                       row, max_ctx=16384, repo_root=ROOT)
        if len(datums) != 1 or not any(weight > 0 for weight in datums[0].loss_fn_inputs["weights"].data):
            raise ValueError("Expected one datum with a nonempty native answer loss mask")
        max_length = max(max_length, length)
    return {"model": model, "datums": len(rows), "max_context_tokens": max_length}


def collect(cache, out):
    out.mkdir(parents=True, exist_ok=True)
    source = (HERE / "rewrite.js").read_text()
    artifacts = {}
    trees = {}
    for policy in POLICIES:
        tree = run("compile", source=source.replace("rightmost = false", "rightmost = true")
                   if policy == "right" else source)
        compact = render(tree)
        if parse(compact) != tree:
            raise ValueError("Lossy opcode rendering")
        artifacts[policy] = {"format": "lm.pseudo/1", "text": compact, "sha256": digest(tree)}
        trees[policy] = tree
    (out / "artifacts.json").write_text(wire(artifacts) + "\n")
    names = {"train": "bangyen/esolangs", "dev": "catseye/Thue"}
    train, dev, hidden, controls, omissions = [], [], [], [], {}
    seen = set()
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        upstream = {name: unpack(root, cache, name) for name in PINS}
        work = root / "work"
        work.mkdir()
        c = upstream[names["dev"]] / "src/thue.c"
        (work / "thue.c").write_bytes(c.read_bytes())
        traced = instrument(c.read_text())
        (work / "trace.c").write_text(traced)
        for stem, target in [("thue", "original"), ("trace", "trace")]:
            execute(work, ["/usr/bin/cc", "-O2", "-o", target, stem + ".c"])
        original = tomllib.loads((upstream[names["train"]] / FIXTURES).read_text())
        public = [(r["id"], FIXTURES, r["source"].strip("\n") + "\n", r.get("stdin", ""))
                  for r in original["examples"] if not r.get("stop")]
        held = [(p.stem, p.relative_to(upstream[names["dev"]]).as_posix(), p.read_bytes().decode("latin-1"), "")
                for p in sorted((upstream[names["dev"]] / "eg").glob("*.t")) if p.stem not in ("incany", "truth-machine", "quine")]
        notices = {}
        for repo, path in upstream.items():
            raw = (path / "LICENSE").read_bytes()
            (out / f"{repo.split('/')[1]}-LICENSE.txt").write_bytes(raw)
            notices[repo] = sha(raw)
        for split, cases in [("train", public), ("dev", held)]:
            repo = names[split]
            for label, path, source, stdin in cases:
                identity = digest([line for line in source.splitlines() if line.strip()])
                if identity in seen:
                    omissions[f"{split}/{label}"] = "duplicate guest program"
                    continue
                try:
                    if not source.isascii() or not stdin.isascii() or not source.endswith("\n"):
                        raise ValueError("Outside ASCII newline-terminated native scope")
                    answers = {}
                    for policy in POLICIES:
                        result = native(work, source, stdin, policy)
                        vm, = apply_arguments(trees[policy], [[source, stdin]])
                        if "value" not in vm or observation(wire(vm["value"]).encode()) != observation(wire(result).encode()):
                            raise ValueError(f"Guest execution differed from native {policy} policy")
                        answers[policy] = result
                except (ValueError, RuntimeError) as exc:
                    omissions[f"{split}/{label}"] = str(exc)[:200]
                    continue
                seen.add(identity)
                contrast = answers["left"] != answers["right"]
                controls.append({"split": split, "guest": label, "program_sha256": identity,
                                 "matched_input_sha256": digest(stdin), "rejects_swapped": contrast,
                                 "same_terminal": all(answers["left"][key] == answers["right"][key]
                                                      for key in ("state", "output")),
                                 "trace_lengths": {k: len(v["trace"]) for k, v in answers.items()}})
                for policy in POLICIES:
                    other = "right" if policy == "left" else "left"
                    ident = f"thue-guest/{label}/{policy}/{identity[:12]}"
                    spec = {"artifact": artifacts[policy], "guest": {"program": source, "input": stdin}}
                    answer = wire(answers[policy])
                    row = {"id": ident, "task_mode": "neural_guest_apply", "language": "Thue",
                           "split": split, "oss_repo": "https://github.com/" + repo, "oss_commit": PINS[repo][0],
                           "oss_license": "GPL-3.0-or-later" if split == "train" else "LicenseRef-Thue",
                           "source_path": path, "guest_execution": spec, "program_sha256": identity,
                           "messages": [{"role": "user", "content": guest_prompt(spec)}]}
                    verifier = {"kind": "neural_guest_apply", "expected_json": answer}
                    grade_row = {**row, "verifier": verifier}
                    if not dispatch_unified_verifier(grade_row, answer)["passed"]:
                        raise ValueError("Normal trainer verifier rejected native answer")
                    malformed = {**row, "guest_execution": {**spec, "artifact": artifacts[other]}, "verifier": verifier}
                    if dispatch_unified_verifier(malformed, answer)["reason"] != "invalid_guest_artifact_binding":
                        raise ValueError("Normal trainer accepted an inconsistent artifact")
                    swapped = dispatch_unified_verifier(grade_row, wire(answers[other]))
                    if swapped["passed"] == contrast:
                        raise ValueError("Wrong-policy native answer qualification failed")
                    if split == "train":
                        row["messages"].append({"role": "assistant", "content": answer, "train": True})
                        train.append({**row, "verifier": verifier})
                    else:
                        dev.append(row)
                        hidden.append({"id": ident, "expected_json": answer})
        source_hash = sha(c.read_bytes())
    if not train or not dev or any(not any(c["split"] == s and c["rejects_swapped"] for c in controls)
                                  for s in ("train", "dev")):
        raise ValueError("Both splits need native-qualified paired contrasts")
    report = {
        "train_rows": len(train), "dev_prompts": len(dev), "controls": controls, "omissions": omissions,
        "exports": {"train": write_rows(out / "train.jsonl", train), "dev": write_rows(out / "dev.jsonl", dev),
                    "dev_oracle": write_rows(out / "dev.private.jsonl", hidden)},
        "pins": {name: {"revision": rev, "archive_sha256": sha256, "license_sha256": notices[name]}
                 for name, (rev, sha256) in PINS.items()},
        "artifact_sha256": {k: v["sha256"] for k, v in artifacts.items()},
        "native_source_sha256": source_hash, "instrumented_source_sha256": sha(traced.encode()),
        "trainer": qualify_trainer(train),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=ROOT / "runs/esoteric-published/cache")
    cli.add_argument("--out", type=Path, default=ROOT / "runs/thue-guest-apply")
    args = cli.parse_args()
    print(json.dumps(collect(args.cache, args.out), indent=2))
