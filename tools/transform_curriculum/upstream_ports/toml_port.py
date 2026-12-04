"""Verify an upstream Python-to-Go whole TOML decoder and a reduced-scope curriculum rung."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.semantic_json import observation
from tinker_multimodal.transform_cli import build_native, observe

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCES = ROOT / "runs/transform-sources/upstream-ports"
OUTPUT = ROOT / "runs/transform-upstream-ports"
PINS = {
    "tomli": ("hukkin/tomli", "73c3d102eb81fe0d2b87f905df4f740f8878d8da", "LICENSE"),
    "go-toml": ("BurntSushi/toml", "1e2c053f442c0ac99df1f5b56bae3feab98caa4f", "COPYING"),
    "toml-test": ("toml-lang/toml-test", "96fd088448ec0f4d9f061c730ed7854399c46faf", "LICENSE"),
}
SOURCE = ["/usr/bin/python3", "-B", "/source/main.py"]
TARGET = {"language": "go", "entry": "main.go", "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
          "run_interface": {"kind": "cli", "exports": ["program"]}}
CONTRACT = (
    "Read one UTF-8 TOML 1.0 document on stdin. Write a single semantically compared JSON value on stdout. "
    "Preserve the toml-test typed leaf tags bool, string, integer, float, datetime, datetime-local, "
    "date-local and time-local. Tables and arrays remain structural. Float finite values are lowercase "
    "16-digit binary64 hexadecimal strings, with either zero canonicalized to all zeros. Preserve "
    "nan, inf and -inf as distinct float values. Strip trailing fractional time zeros and spell UTC +00:00. "
    "Use empty stdout and stderr plus exit status 2 when parsing or UTF-8 decoding fails. "
    "Successful decoding exits 0 with empty stderr. Keep the final filesystem unchanged."
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(dump(data) + "\n")
    temporary.replace(path)


def git(cache, pin, *args):
    return subprocess.check_output(["git", "-C", str(cache / pin), *args])


def blob(cache, pin, path):
    return git(cache, pin, "show", f"{PINS[pin][1]}:{path}")


def listing(cache, pin):
    return git(cache, pin, "ls-tree", "-r", "--name-only", PINS[pin][1]).decode().splitlines()


def pin_receipts(cache):
    return {name: {"repo": repo, "revision": revision, "license": "MIT", "license_path": license_path,
                   "license_sha256": sha(blob(cache, name, license_path))}
            for name, (repo, revision, license_path) in PINS.items()}


def programs(cache):
    source_paths = [name for name in listing(cache, "tomli") if name.startswith("src/tomli/") and name.endswith(".py")]
    source_paths += ["tests/burntsushi.py", "LICENSE", "LICENSE-HEADER"]
    source = {Path(path).name if path.startswith("tests/") else path.removeprefix("src/"):
              blob(cache, "tomli", path).decode() for path in source_paths}
    source["main.py"] = (HERE / "source_cli.py").read_text()
    original = {"toml/" + path: path for path in listing(cache, "go-toml")
                if "/" not in path and path.endswith(".go") and not path.endswith("_test.go")}
    original.update({"toml/internal/tz.go": "internal/tz.go", "toml/tag/add.go": "internal/tag/add.go", "COPYING": "COPYING"})
    target = {}
    for location, path in original.items():
        text = blob(cache, "go-toml", path).decode()
        if path == "internal/tag/add.go":
            text = text.replace('"github.com/BurntSushi/toml/internal"', '"../internal"')
        else:
            text = text.replace('"github.com/BurntSushi/toml/internal"', '"./internal"')
        target[location] = text
    target["main.go"] = (HERE / "target_cli.go").read_text()
    target["LICENSE.tomli"] = source["LICENSE"]
    target["LICENSE-HEADER.tomli"] = source["LICENSE-HEADER"]
    return source, target, original


def materialize(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def fixture_paths(cache):
    index = blob(cache, "toml-test", "tests/files-toml-1.0.0").decode().splitlines()
    buckets = {}
    for name in index:
        if not name.endswith(".toml"):
            continue
        category = tuple(name.split("/")[:2])
        buckets.setdefault(category, []).append(name)
    return [path for group in sorted(buckets) for path in sorted(buckets[group], key=lambda p: sha(p.encode()))[:5]]


def collect_cases(cache, source, executable):
    import sys
    sys.path.insert(0, str(source))
    from burntsushi import normalize
    from source_cli import canonical

    def replay(name):
        raw = blob(cache, "toml-test", "tests/" + name)
        valid = name.startswith("valid/")
        trial = {"argv": [], "stdin": base64.b64encode(raw).decode(), "lineage": {
            "path": "tests/" + name, "sha256": sha(raw), "repo": PINS["toml-test"][0], "revision": PINS["toml-test"][1]}}
        baseline, _ = observe(trial, source, runtime=SOURCE)
        repeat, _ = observe(trial, source, runtime=SOURCE)
        actual, _ = observe(trial, executable)
        if baseline != repeat:
            raise ValueError(f"{name}: source observation changed")
        if baseline["exit"] != (0 if valid else 2) or actual["exit"] != (0 if valid else 2):
            return name, None, "native acceptance differs from the upstream fixture"
        if valid:
            expected_path = "tests/" + name.removesuffix(".toml") + ".json"
            expected = blob(cache, "toml-test", expected_path)
            spec = observation(dump(canonical(normalize(json.loads(expected)))).encode())
            if any(observation(base64.b64decode(r["stdout"])) != spec for r in (baseline, actual)):
                return name, None, "typed native output differs from upstream expected semantics"
            trial["stdout_codec"] = "json"
            trial["lineage"]["expected_sha256"] = sha(expected)
        elif baseline["stdout"] != actual["stdout"]:
            return name, None, "invalid-document output differs"
        if any(baseline[k] != actual[k] for k in ("stderr", "exit", "world_sha256")):
            return name, None, "native streams or world state differ"
        trial["expected"] = baseline
        return name, trial, None

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(replay, fixture_paths(cache)))
    qualified = [trial for _, trial, _ in results if trial]
    excluded = {name: issue for name, _, issue in results if issue}
    return qualified, excluded


def split(cases):
    groups = {}
    for case in cases:
        key = tuple(Path(case["lineage"]["path"]).parts[1:3])
        groups.setdefault(key, []).append(case)
    public = [group[0] for group in groups.values() if len(group) > 1]
    held = [case for case in cases if case not in public]
    return public, held


def build(args):
    source, target, original = programs(args.sources)
    pins = pin_receipts(args.sources)
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        materialize(base / "source", source)
        materialize(base / "target", target)
        executable = build_native(base / "target", TARGET)
        cases, excluded = collect_cases(args.sources, base / "source", executable)
    public, held = split(cases)
    if min(len(public), len(held)) < 6:
        raise ValueError("insufficient public and private cases")
    identity = {
        "pins": pins, "tested": len(cases) + len(excluded), "qualified": len(cases), "excluded": excluded,
        "public": len(public), "private": len(held),
        "target_upstream": {location: {"path": path, "sha256": sha(blob(args.sources, "go-toml", path))}
                            for location, path in original.items()},
        "source_upstream": {path: sha(blob(args.sources, "tomli", path)) for path in listing(args.sources, "tomli")
                            if path.startswith("src/tomli/") or path in ("LICENSE", "LICENSE-HEADER", "tests/burntsushi.py")},
        "source_files": {name: sha(text.encode()) for name, text in source.items()},
        "target_files": {name: sha(text.encode()) for name, text in target.items()},
        "case_receipts": [case["lineage"] for case in cases],
    }
    prompt = ("Port the complete Tomli decoder as an offline Go CLI using the shared TOML test interface. "
              + CONTRACT + " Use a package-local target implementation and preserve licenses. The static Go executable "
              "has no dependency on the source checkout or network.")
    row = {
        "id": "upstream-toml-python-to-go", "schema": "repo-transform-cli/v1", "split": "train",
        "repo_id": pins["tomli"]["repo"], "oss_repo": pins["tomli"]["repo"], "oss_commit": pins["tomli"]["revision"],
        "oss_license": pins["tomli"]["license"], "target_oss_repo": pins["go-toml"]["repo"],
        "target_oss_commit": pins["go-toml"]["revision"], "target_oss_license": pins["go-toml"]["license"],
        "language": "go", "source_files": sorted(source), "source_entry": "main.py", "source_cmd": SOURCE,
        "track": "whole_workload_translation", "prompt": prompt,
        "verifier": {"kind": "repo_transform_cli", "workspace_files": source, "target_contract": TARGET,
                     "public_cases": public, "private_cases": held},
    }
    save(args.out / "row.json", row)
    save(args.out / "target-reference.json", target)
    save(args.out / "native.json", identity)
    print(f"{len(cases)} qualified, {len(excluded)} excluded, {len(public)} public, {len(held)} private", flush=True)


def prefill(env, target):
    for path in sorted(target):
        if path != "main.go":
            step = env.step(format_tool_call("repo.edit", {"edits": [{"file": "dst://" + path, "content": target[path]}]}))
            if not step.tool_result["ok"]:
                raise ValueError(step.tool_result["error"])
    env.messages = [env.messages[0], {"role": "user", "content":
        "The pinned Go parser, type tagger and licenses are supplied. Implement main.go only. "
        "Import ./toml and ./toml/tag. Call toml.Decode(string, &decoded) and tag.Add(\"\", decoded). "
        "The tagger uses nested maps and arrays and emits type/value string leaves. "
        "Some arrays of tables use []map[string]any. The trusted static build runs with modules disabled."}]


def capture(args):
    row = json.loads((args.out / "row.json").read_text())
    target = json.loads((args.out / "target-reference.json").read_text())
    receipt = json.loads((args.out / "native.json").read_text())
    if receipt["target_files"] != {name: sha(text.encode()) for name, text in target.items()}:
        raise ValueError("target bytes changed since native qualification")
    if row["split"] != "train":
        raise ValueError("reference export is train only")
    for mode in ("full", "bridge"):
        with tempfile.TemporaryDirectory() as tmp, create_interactive_env(
            row, artifact_dir=Path(tmp), repo_store=args.out / "artifacts", max_turns=40
        ) as env:
            def tool(name, arguments):
                reply = env.step(format_tool_call(name, arguments)).tool_result
                if not reply["ok"]:
                    raise ValueError(reply["error"])
                return reply

            files = sorted(target)
            if mode == "bridge":
                prefill(env, target)
                files = ["main.go"]
            tool("repo.read", {"requests": [
                {"path": "src://main.py", "mode": "file"},
                {"path": "src://burntsushi.py", "mode": "file"},
            ]})
            tool("repo.atlas", {"tree": "src"})
            for path in files:
                tool("repo.edit", {"edits": [{"file": "dst://" + path, "content": target[path]}]})
            public = tool("repo.run_test", {})
            if not public["passed"]:
                raise ValueError(public["reason"])
            final = env.step("Publish the complete target repository.")
            if not final.passed:
                raise ValueError(final.metrics.get("reason"))
            record = {
                "id": row["id"] + "/" + mode, "task_id": row["id"], "split": "train", "passed": True,
                "source": "outcome_verified_upstream_reference", "mode": mode,
                "oss_repo": row["oss_repo"], "oss_commit": row["oss_commit"], "oss_license": row["oss_license"],
                "target_oss_repo": row["target_oss_repo"], "target_oss_commit": row["target_oss_commit"],
                "target_oss_license": row["target_oss_license"], "artifact": final.metrics["artifact"],
                "public_verified": public["verified_cases"], "private_verified": final.metrics["verified_cases"] - public["verified_cases"],
                "messages": env.messages,
            }
            if mode == "bridge":
                record["starter_files"] = {name: target[name] for name in target if name != "main.go"}
            save(args.out / (mode + "-reference.json"), record)
            print(mode, record["public_verified"], record["private_verified"], flush=True)
    files = ("full-reference.json", "bridge-reference.json")
    (args.out / "train.jsonl").write_text("".join((args.out / name).read_text() for name in files))


def model_probe(args):
    import re
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text
    from tinker_js.visible_channel import visible_prefix

    row = json.loads((args.out / "row.json").read_text())
    target = json.loads((args.out / "target-reference.json").read_text())
    gate = json.loads(args.gate.read_text())
    if gate["passed"] is not True:
        raise ValueError("expected gated sampler")
    model = gate["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    effort = 0.1
    prefix = visible_prefix(renderer, effort)
    with tempfile.TemporaryDirectory() as tmp, create_interactive_env(
        row, artifact_dir=Path(tmp), repo_store=args.out / "artifacts", max_turns=30
    ) as env:
        prefill(env, target)
        source = row["verifier"]["workspace_files"]["main.py"]
        tool = env.step(format_tool_call("repo.read", {"path": "src://main.py", "mode": "file"}))
        if not tool.tool_result["ok"]:
            raise ValueError("the source adapter was unavailable")
        messages = env.messages[:2] + [{"role": "user", "content":
            "Here is the complete source adapter:\n" + source + "\nReturn only complete Go source for main.go. "
            "The supplied packages handle full TOML decoding and tag production. Preserve their behavior and normalize float and date representations."}]
        model_input = renderer.build_generation_prompt(messages, effort=effort)
        if prefix:
            model_input = tinker.ModelInput.from_ints(model_input.to_ints() + prefix)
        budget = 8192
        identity = sha(dump([messages, gate["checkpoint"], budget, effort]).encode())
        receipt = args.out / "model-sample.private.json"
        if receipt.exists():
            sampled = json.loads(receipt.read_text())
            if sampled["identity"] != identity:
                raise ValueError("model sampling protocol changed")
        else:
            client = tinker.ServiceClient().create_sampling_client(model_path=gate["checkpoint"]).result(timeout=60)
            seq = client.sample(prompt=model_input, num_samples=1, sampling_params=tinker.SamplingParams(
                max_tokens=budget, temperature=0.0, stop=renderer.get_stop_sequences())).result(timeout=160).sequences[0]
            tokens = list(seq.tokens)
            message, _ = renderer.parse_response(prefix + tokens)
            _, text = extract_tml_thinking_and_text(message)
            sampled = {"identity": identity, "text": text or "", "stop": str(seq.stop_reason),
                       "generated_tokens": len(tokens), "prompt_tokens": int(model_input.length)}
            save(receipt, sampled)
        from tinker_multimodal.large_repo_env import parse_tool_call
        frames = [sampled]
        actions = []
        client = None
        for turn in range(1, 5):
            last = frames[-1]
            source = last["text"].strip()
            match = re.fullmatch(r"```(?:go)?\s*\n(.*?)\n```", source, re.S)
            if match:
                source = match[1]
            if last["stop"] != "stop" or source.startswith("package main"):
                break
            try:
                request = parse_tool_call(source)
            except ValueError:
                request = None
            if request and request[0] == "repo.edit":
                edits = request[1].get("edits", [])
                if len(edits) == 1 and edits[0].get("file") == "dst://main.go":
                    source = edits[0].get("content", "")
                break
            if not request or request[0] not in {"repo.read", "repo.atlas", "repo.list", "repo.search"} or turn == 4:
                break
            response = env.step(source).tool_result
            actions.append(request[0])
            messages.extend([{"role": "assistant", "content": source}, {"role": "user", "content":
                "Static repository view:\n" + dump(response)[:16000] +
                "\nReturn direct Go source or use exactly one repo.edit action for dst://main.go."}])
            remaining = budget - sum(frame["generated_tokens"] for frame in frames)
            if remaining <= 0:
                break
            model_input = renderer.build_generation_prompt(messages, effort=effort)
            if prefix:
                model_input = tinker.ModelInput.from_ints(model_input.to_ints() + prefix)
            frame_path = args.out / f"model-followup-{turn}.private.json"
            fingerprint = sha(dump([messages, gate["checkpoint"], remaining, effort]).encode())
            if frame_path.exists():
                frame = json.loads(frame_path.read_text())
                if frame["identity"] != fingerprint:
                    raise ValueError("continuation protocol changed")
            else:
                if client is None:
                    client = tinker.ServiceClient().create_sampling_client(model_path=gate["checkpoint"]).result(timeout=60)
                seq = client.sample(prompt=model_input, num_samples=1, sampling_params=tinker.SamplingParams(
                    max_tokens=remaining, temperature=0.0, stop=renderer.get_stop_sequences())).result(timeout=160).sequences[0]
                tokens = list(seq.tokens)
                message, _ = renderer.parse_response(prefix + tokens)
                _, text = extract_tml_thinking_and_text(message)
                frame = {"identity": fingerprint, "text": text or "", "stop": str(seq.stop_reason),
                         "generated_tokens": len(tokens), "prompt_tokens": int(model_input.length)}
                save(frame_path, frame)
            frames.append(frame)
        result = {
            "checkpoint": gate["checkpoint"], "mode": "preseeded upstream parser bridge", "passed": False,
            "model_frames": [{k: v for k, v in frame.items() if k != "text"} for frame in frames],
            "static_tools": actions, "max_generated_tokens": budget,
        }
        if frames[-1]["stop"] == "stop" and isinstance(source, str) and source.startswith("package main"):
            edit = env.step(format_tool_call("repo.edit", {"edits": [{"file": "dst://main.go", "content": source + "\n"}]}))
            if not edit.tool_result["ok"]:
                raise ValueError(edit.tool_result["error"])
            public = env.step(format_tool_call("repo.run_test", {})).tool_result
            result["public_passed"] = public["passed"]
            result["reason"] = public["reason"]
            if public["passed"]:
                final = env.step("Publish the complete target repository.")
                result.update({"passed": final.passed, "reason": final.metrics["reason"],
                               "public_verified": public["verified_cases"],
                               "final_verified": final.metrics.get("verified_cases"), "artifact": final.metrics.get("artifact")})
        else:
            result["reason"] = "missing complete Go source"
        save(args.out / "model-observed.json", result)
        print(dump(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("build", "capture", "sample"))
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--gate", type=Path, default=ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json")
    args = parser.parse_args()
    {"build": build, "capture": capture, "sample": model_probe}[args.phase](args)


if __name__ == "__main__":
    main()
