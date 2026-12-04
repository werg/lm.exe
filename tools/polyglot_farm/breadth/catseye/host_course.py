"""Publish original Python interpreter packages with independent, native-verified guest queries."""

import argparse
import base64
import gzip
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE.parent / "native_suites"), str(ROOT / "training")]

from collect import digest, dump, wire, write
from tinker_js.likelihood_opsd_rl import build_privileged_hint_text
from tinker_multimodal import repo_snapshot
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.repo_artifact import checkout, publish
from tinker_multimodal.repo_source_pages import read_source, source_read_budget
from tinker_multimodal.transform_cli import verify


PINS = json.loads((HERE / "pins.json").read_bytes())
PROFILES = {
    "ALPACA": (("doc/ALPACA.markdown",), "src/alpaca/parser.py"),
    "Castile": (("doc/Grammar.md", "doc/Design.md"), "src/castile/parser.py"),
    "Exanoke": (("README.md",), None),
    "Xoomonk": (("README.md",), None),
}

DRIVER = '''
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile

request = json.load(sys.stdin)
root = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as work:
    guest = Path(work) / "guest"
    guest.write_bytes(request["program"].encode("utf-8"))
    sys.stdin = io.TextIOWrapper(io.BytesIO(request["stdin"].encode("utf-8")), encoding="utf-8")
    target = root / ENTRY
    sys.argv = [str(target), *FLAGS, str(guest)]
    runpy.run_path(str(target), run_name="__main__")
'''


def encoded(value):
    return base64.b64encode(value.encode()).decode()


def source_at(repo, revision, path):
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{revision}:{path}"], timeout=8)


def prepare(name, source, witnessed):
    meta = PINS[name]
    spec = witnessed["languages"][name]
    if spec["split"] != meta["split"] or spec["profile"] != meta or meta["host"] != "python3":
        raise ValueError("the proposed course differs from its frozen native scope or partition")
    repo = source / name
    files = subprocess.check_output(["git", "-C", str(repo), "ls-tree", "-r", "--name-only",
                                     meta["revision"], "--", "src"], text=True).splitlines()
    modules = {path: source_at(repo, meta["revision"], path).decode() for path in files if path.endswith(".py")}
    if not modules:
        raise ValueError("no complete Python interpreter modules at the pin")
    entry = meta["entry"]
    starter = {}
    if entry not in modules:
        # Keep the distribution's actual package launcher in the immutable scaffold.
        starter[entry] = source_at(repo, meta["revision"], entry).decode()
    starter["launch.py"] = f"ENTRY={entry!r}\nFLAGS={meta['argv']!r}\n" + DRIVER.lstrip()
    docs = {}
    for path in PROFILES[name][0]:
        raw = source_at(repo, meta["revision"], path).decode()
        # Falderal examples live in the documentation for these packages.
        # Keep prose and grammar while removing every exact test/input/output block.
        prose = re.sub(r"(?m)^    (?:[|+=?](?: .*)?|->.*)\r?\n?", "", raw)
        docs[path] = prose
    notice = source_at(repo, meta["revision"], meta["notice"])
    if digest(notice) != spec["notice"]["sha256"]:
        raise ValueError("license notice differs from the native corpus")
    docs["LICENSE"] = notice.decode()
    return meta, spec, modules, starter, docs


def cases_for(name, spec, witnessed_root):
    meta = spec["profile"]
    shots = set(spec["support_programs"])
    location = witnessed_root / (meta["split"] + "-receipts") / name
    records = sorted((json.loads(p.read_bytes()) for p in location.glob("*.json")), key=lambda r: r["line"])
    accepted = []
    for record in records:
        if (record["fixture_sha256"] != spec["fixture_sha256"]
                or record["runtime_sha256"] != spec["runtime_sha256"]
                or digest(record["program"].encode()) != record["program_sha256"]):
            raise ValueError("guest receipt changed from its pinned source or runtime")
        if record["expected_error"] is None and record["observation"]["status"] == 0:
            accepted.append(record)
    support = [item for item in accepted if item["program_sha256"] in shots]
    held = [item for item in accepted if item["program_sha256"] not in shots]
    distinct = {item["program_sha256"] for item in accepted}
    if len(distinct) != len(accepted) or len(support) != 2 or len(held) < 3:
        raise ValueError("need two original supports and three distinct successful query programs")
    # Keep the concealed encoder verifier independent from the separate Apply shard.
    limit = min(3, len(held) - 1)
    return support, held[:limit], held[limit:]


def cli(item, empty):
    observed = item["observation"]
    if observed["world"]:
        raise ValueError("this launch profile cannot substitute for a nonempty native world digest")
    payload = {"program": item["program"], "stdin": item["stdin"]}
    return {"id": item["program_sha256"], "stdin": encoded(wire(payload)),
            "expected": {"exit": observed["status"], "stdout": encoded(observed["stdout"]),
                         "stderr": encoded(observed["stderr"]), "world_sha256": empty}}


def check_no_fixture_text(docs, cases):
    for case in cases:
        guest = " ".join(case["program"].split())
        for path, text in docs.items():
            if guest and guest in " ".join(text.split()):
                raise ValueError(f"{path}: an unseen guest appears verbatim outside the removed assertions")


def publish_reference(row, edits, store):
    workspace = row["verifier"]["workspace_files"]
    turns = source_read_budget(workspace.values()) + len(edits) + 10
    with create_interactive_env(row, repo_store=store, obs_role="tool", max_turns=turns) as env:
        def tool(name, args):
            reply = env.step(format_tool_call(name, args)).tool_result
            if not reply["ok"]:
                raise ValueError(f"{name}: {reply}")
            return reply

        for path, text in workspace.items():
            read_source(env, path, text)
        for edit in edits:
            tool("repo.edit", {"edits": [edit]})
        if not tool("repo.run_test", {})["passed"]:
            raise ValueError("unmodified upstream host implementation failed the public tool verifier")
        result = env.step("Publish the complete Python interpreter package.")
        if not result.passed:
            raise ValueError(f"unmodified upstream host implementation failed concealed tests: {result.metrics}")
        messages = [{**message, **({"train": True} if message["role"] == "assistant" else {})}
                    for message in env.messages]
        return result.metrics["artifact"], messages


def qualify(name, witnessed, source, out):
    meta, spec, modules, starter, docs = prepare(name, source, witnessed["report"])
    support, concealed, apply = cases_for(name, spec, witnessed["root"])
    check_no_fixture_text(docs, concealed + apply)
    source_workspace = {**docs, "examples.json": wire([
        {field: item[field] for field in ("program", "stdin", "observation")} for item in support])}
    contract = {"language": "python", "entry": "launch.py", "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]}}
    starter["LICENSE"] = docs["LICENSE"]
    common = {"oss_repo": "https://github.com/" + meta["repository"], "oss_commit": meta["revision"],
              "oss_license": meta["license"], "source_language": name, "language": "python", "split": meta["split"],
              "provenance": [{"repo": meta["repository"], "revision": meta["revision"], "license": meta["license"]}]}
    intro = (f"Construct the complete Python interpreter package for {name}. "
             f"The installed launch.py invokes the supplied CLI with the original operation {meta['scope']}. "
             "Implement each target file, including the scanner, parser, evaluation and shared modules when listed. "
             "Use the upstream language documentation and the two public examples. "
             "Preserve the CLI stdout, stderr, status and complete final working filesystem for new programs.")
    ident = "catseye-host-encoder/" + name
    with tempfile.TemporaryDirectory() as temp:
        empty = repo_snapshot.snapshot(Path(temp))
    row = {**common, "id": ident, "task_id": ident, "track": "interpreter_host_encode", "prompt": intro,
           "source_entry": PROFILES[name][0][0], "source_files": sorted(source_workspace),
           "verifier": {"kind": "repo_transform_cli", "workspace_files": source_workspace,
                        "target_starter_files": starter, "target_edit_files": sorted(modules),
                        "required_source_copies": {"LICENSE": "LICENSE"},
                        "target_contract": contract,
                        "public_cases": [cli(item, empty) for item in support],
                        "private_cases": [cli(item, empty) for item in concealed]}}
    edits = [{"file": "dst://" + path, "content": text} for path, text in sorted(modules.items())]
    store = out / (meta["split"] + "-artifacts")
    artifact, messages = publish_reference(row, edits, store)
    extra = [cli(item, empty) for item in apply]
    if not verify(store, artifact, extra, public_feedback=False)["passed"]:
        raise ValueError("published host artifact disagrees with untouched Apply queries")
    with checkout(store, artifact["artifact_id"]) as (metadata, root):
        all_files = {file.relative_to(root).as_posix(): file.read_bytes().decode()
                     for file in sorted(root.rglob("*")) if file.is_file()}
        if metadata != artifact or all_files != {**starter, **modules}:
            raise ValueError("published host package omitted or changed upstream bytes")
        essential = PROFILES[name][1]
        control = None
        if essential:
            with tempfile.TemporaryDirectory() as work:
                wrong = Path(work)
                for path, text in all_files.items():
                    if path != essential:
                        destination = wrong / path
                        destination.parent.mkdir(exist_ok=True, parents=True)
                        destination.write_text(text)
                altered = publish(wrong, store, **contract)
            negative = verify(store, altered, [cli(concealed[0], empty)], public_feedback=False)
            if negative["passed"]:
                raise ValueError("the concealed native verifier accepted a package missing its parser")
            control = {"removed": essential, "rejected": True, "artifact_id": altered["artifact_id"]}
        else:
            opposite = next(item for item in support if item["observation"]["stdout"] != apply[0]["observation"]["stdout"])
            rejected_case = cli(apply[0], empty)
            rejected_case["expected"]["stdout"] = encoded(opposite["observation"]["stdout"])
            if verify(store, artifact, [rejected_case], public_feedback=False)["passed"]:
                raise ValueError("the held query accepted the output of a different authored program")
            control = {"different_support_stdout_rejected": True}

    witness = (f"Published upstream Python source files={len(modules)}. "
               f"Native public guest programs={len(support)}. CLI status, standard streams, and an empty final "
               "working filesystem agreed with independently rerun upstream observations.")
    encode = {**common, "id": ident + "/reference", "task_id": ident, "track": "interpreter_host_encode",
              "passed": True, "artifact": artifact, "mechanistic_trace": witness, "messages": messages}
    if "<mechanistic_trace>" not in build_privileged_hint_text(messages, turn_msg_index=1, row=encode):
        raise ValueError("the normal OPSD path rejected the observed qualification trace")
    bundle = {path: text for path, text in all_files.items() if path != "LICENSE"}
    applications = []
    for item in apply:
        observation = wire(item["observation"])
        prompt = (
            f"Execute this complete admitted Python interpreter package on the supplied {name} program and stdin. "
            "Follow launch.py and every imported module. Package and guest files are mounted separately from the fresh "
            "working filesystem. Return one JSON object with status, stdout, stderr and the complete final world.\n"
            f"Guest: {wire({'program': item['program'], 'stdin': item['stdin']})}\n" +
            "\n".join(f"{path}\n{body}" for path, body in bundle.items())
        )
        applications.append({**common, "id": ident + "/apply/" + item["program_sha256"][:16],
                             "task_id": ident, "track": "interpreter_host_apply", "passed": True,
                             "artifact_sha256": artifact["tree_sha256"], "artifact_id": artifact["artifact_id"],
                             "guest_program_sha256": item["program_sha256"], "mechanistic_trace": witness,
                             "messages": [{"role": "user", "content": prompt},
                                          {"role": "assistant", "content": observation, "train": True}],
                             "verifier": {"kind": "neural_interpreter_apply", "expected_json": observation}})
    result = {"split": meta["split"], "artifact": artifact, "upstream_python_modules": len(modules),
              "module_sha256": {path: digest(text.encode()) for path, text in modules.items()},
              "support_programs": [item["program_sha256"] for item in support],
              "concealed_programs": [item["program_sha256"] for item in concealed],
              "apply_programs": [item["program_sha256"] for item in apply],
              "negative": control, "notice": spec["notice"], "native_runtime_sha256": spec["runtime_sha256"]}
    return row, encode, applications, result


def artifact_capsule(out, split, projects):
    store = out / (split + "-artifacts")
    blobs = set()
    for spec in projects.values():
        if spec["split"] != split:
            continue
        artifact = spec["artifact"]
        descriptor = artifact["artifact_id"].removeprefix("sha256:")
        tree = artifact["tree_sha256"]
        blobs.update((descriptor, tree))
        blobs.update(value for _, _, kind, value in repo_snapshot.load_json(store, tree) if kind == "file")
    work = io.BytesIO()
    with tarfile.open(fileobj=work, mode="w") as archive:
        for name in sorted(blobs):
            raw = (store / name).read_bytes()
            if digest(raw) != name:
                raise ValueError("the artifact store contains a damaged blob")
            entry = tarfile.TarInfo(name)
            entry.size = len(raw)
            archive.addfile(entry, io.BytesIO(raw))
    data = gzip.compress(work.getvalue(), mtime=0)
    path = out / (split + "-artifact-store.tar.gz")
    path.write_bytes(data)
    return {"path": str(path.resolve().relative_to(ROOT)), "sha256": digest(data), "blobs": len(blobs)}


def preflight(train):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_js.likelihood_opsd_rl import extract_turn_targets_from_row, resolve_thinking_token_ids
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums, dispatch_unified_verifier

    model = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_bytes())["model"]
    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)
    thinking = resolve_thinking_token_ids(renderer, tokenizer)
    result = {}
    for role in ("encode", "apply"):
        receipts = []
        for row in train[role]:
            if role == "apply":
                gold = row["verifier"]["expected_json"]
                negative = json.loads(gold)
                negative["stdout"] += "\0"
                if not dispatch_unified_verifier(row, gold)["passed"] or dispatch_unified_verifier(row, wire(negative))["passed"]:
                    raise ValueError(f"{row['id']}: standard Apply grader did not discriminate")
            datums, tokens = build_multimodal_sft_datums(
                renderer, TrainOnWhat.CUSTOMIZED, row, max_ctx=65536, repo_root=ROOT)
            if not datums or not any(any(v > 0 for v in datum.loss_fn_inputs["weights"].data) for datum in datums):
                raise ValueError(f"{row['id']}: no supervised tokens")
            turns = extract_turn_targets_from_row(renderer, row, thinking, max_ctx=65536, repo_root=ROOT)
            eligible = [t for t in turns if t["teacher_thinking_prompt_mi"] is not None
                        and t["teacher_thinking_prompt_mi"].length + 64 < 65536]
            if not eligible or len(eligible) != len(turns):
                raise ValueError(f"{row['id']}: no complete privileged trace budget")
            receipts.append({"id": row["id"], "sft_tokens": tokens, "supervised_datums": len(datums),
                             "opsd_turns": len(eligible)})
        result[role] = receipts
    return {"model": model, "by_role": result}


def registry(out, projects):
    base = out.resolve().relative_to(ROOT / "runs")
    ident = "native-catseye-python-host-interpreters"
    sources = {role: str(base / f"train-{role}.jsonl") for role in ("write", "encode", "apply")}
    selection = []
    for role, path in sources.items():
        item = {"path": path, "inventory": ident,
                "pool": "visual_loop_sources" if role == "write" else "likelihood_rl_sources"}
        if role != "write":
            item["privileged_trace"] = True
        selection.append(item)
    return {
        "inventory": [{"id": ident, "operator": "interpreter", "evidence": "native_reference",
                       "path": str(base / "report.json"), "rows": list(sources.values()),
                       "row_sha256": {path: ["exports", Path(path).name] for path in sources.values()},
                       "select": ["exports", "rows", "projects", "artifact_capsules", "stage17", "failures"],
                       "runtime": "python", "workload": "complete_python_host_interpreter_encode_apply",
                       "effect": "process_streams_and_final_filesystem",
                       "supporting_notices": [r["notice"] for r in projects.values() if r["split"] == "train"]}],
        "auxiliary_sources": selection,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/catseye-breadth/sources")
    parser.add_argument("--witnessed", type=Path, default=ROOT / "runs/catseye-breadth/expanded")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/catseye-breadth/host-course")
    parser.add_argument("--skip-render", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    observed = json.loads((args.witnessed / "report.json").read_bytes())
    reports, failures = {}, {}
    partitions = {split: {role: [] for role in ("write", "encode", "apply")} for split in ("train", "dev")}
    for name in PROFILES:
        try:
            row, encode, applications, result = qualify(name, {"root": args.witnessed, "report": observed},
                                                         args.source, args.out)
            reports[name] = result
            split = result["split"]
            partitions[split]["write"].append(row)
            partitions[split]["encode"].append(encode)
            partitions[split]["apply"].extend(applications)
            print(f"{name}: {result['upstream_python_modules']} native modules and {len(applications)} Apply queries", flush=True)
        except (ValueError, KeyError, TypeError, OSError, RuntimeError, subprocess.SubprocessError) as error:
            failures[name] = str(error)[:350]
            print(f"{name}: {failures[name]}", flush=True)
    capsules = {split: artifact_capsule(args.out, split, reports) for split in partitions}
    for split, roles in partitions.items():
        for row in roles["apply"]:
            row["artifact_file"] = capsules[split]["path"]
    exports = {}
    for split, roles in partitions.items():
        for role, rows in roles.items():
            name = f"{split}-{role}.jsonl"
            exports[name] = dump(args.out / name, rows)
    receipt = {"exports": exports, "projects": reports, "failures": failures,
               "rows": {split: {role: len(rows) for role, rows in roles.items()} for split, roles in partitions.items()},
               "artifact_capsules": capsules,
               "source_receipt_sha256": digest((args.witnessed / "report.json").read_bytes())}
    write(args.out / "report.json", receipt)
    if not args.skip_render and partitions["train"]["apply"]:
        receipt["stage17"] = preflight(partitions["train"])
        write(args.out / "report.json", receipt)
        if not failures:
            write(args.out / "registry-entries.json", registry(args.out, reports))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
