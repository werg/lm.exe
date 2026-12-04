"""Build exact public semantics rows and independently sourced gated evaluation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from io import BytesIO
import json
from pathlib import Path
import re
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory
import tomllib
from urllib.request import urlopen

from esoteric import LANGUAGES, REVISION, acquire, decode, fixture_text

if sys.argv[1:] != ["--worker"]:
    from run import ROOT, digest, invoke, mounts_for, write

DEV = {
    "skx/bfcc": ("1d2e4a06084a9d54b646a6a04b361e57ccb173af", "eeeaf39a408ab91128e9dce2793cb916d45f51cd23e11545066a87d669aab536", "LICENSE"),
    "catseye/Befunge-93": ("8fe4065c0415b6f6fa6f699798fa9b64737aadc1", "2cc6d6d0cb0aa218bd71066bfba6353d4293a0fe1e9e385eeb1bc044c568f7d1", "LICENSE"),
    "catseye/Thue": ("fe374a58c4529d8e7a9ff2394368c048045b6f24", "1fd9f109a12be078d33a4a8a5aead91a00be18e334b5dbb1cfa6b2a9725ed390", "LICENSE"),
}
REQUEST = "Return only JSON with keys status and output. Use completed or input_exhausted for status. Preserve every output character."
THUE_REQUEST = "Return only JSON with keys status, output, and final_state. Use completed for termination, preserve every output character, and report the final rewrite string with boundary line breaks removed."
GATE = "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json"


def wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def state(vm, rewrite=False):
    if rewrite:
        return {"ip": vm.ip, "rewrite": vm.snapshot()[0]}
    return {"ip": vm.ip, "ip_shape": vm.ip_shape, "pointer": vm.ptr,
            "first_memory_cells": vm.memory[:8], "top_of_stack": [str(value) for value in vm.stack[-6:]]}


def worker():
    import esolangs
    from esolangs.vm import complete_vm, make_vm
    item = json.load(sys.stdin)
    language, source, stdin = item["language"], item["source"], item["stdin"]
    settings = esolangs.Language(language).settings(**item["settings"])
    kwargs = {"stdin": stdin, "settings": settings, "seed": item.get("seed")}
    result = esolangs.run(language, source, **kwargs, limits=esolangs.ExecutionLimits(max_steps=item.get("max_steps", 300_000)))
    answer = {"status": result.status, "output": decode(item.get("decode"), result.observation.output)}
    rewrite = language == "Thue"
    vm = make_vm(language, source, **kwargs)
    prefix = []
    for step in range(8):
        if vm.halted or vm.output:
            break
        prefix.append({"before_step": step, **state(vm, rewrite)})
        try:
            vm.step()
        except esolangs.exceptions.EsolangError:
            break
    if item.get("final_state"):
        completed = make_vm(language, source, **kwargs)
        complete_vm(completed, max_steps=300_000)
        answer["final_state"] = state(completed, True)["rewrite"].strip("\n")
    print(wire({"answer": answer, "prefix": prefix}))


def unpack(content, root):
    with tarfile.open(fileobj=BytesIO(content), mode="r:gz") as archive:
        archive.extractall(root, filter="data")
    return next(root.iterdir())


def observation(pinned, tool, work):
    with TemporaryDirectory(prefix="native-operational-esoteric-") as directory:
        root = Path(directory)
        tools = Path(__file__).resolve().parent
        mounts = mounts_for(root, {}) + ["--ro-bind", str(pinned), "/upstream",
            "--ro-bind", str(tools / "esoteric.py"), "/esoteric.py",
            "--ro-bind", str(Path(__file__).resolve()), "/operational.py"]
        status, stdout, stderr, _ = invoke(mounts, [str(tool), "-B", "/operational.py", "--worker"],
                                          cwd="/work", stdin=wire(work).encode(),
                                          env={"PYTHONPATH": "/upstream/src", "HOME": "/tmp"}, seconds=14)
        if status or stderr or any(root.iterdir()):
            raise ValueError(f"{status}: {stderr.decode(errors='replace')[-600:]}")
        return json.loads(stdout)


def show_prompt(work, prefix=None):
    source = {"language": work["language"], "program": work["source"], "stdin": work["stdin"],
              "dialect_settings": work.get("settings", {})}
    if work.get("decode"):
        source["output_view"] = {"unpad": "Strip spaces and NULs at either edge of each output line, retaining newlines.",
                                 "codes": "Concatenate the decimal code point of every output character.",
                                 "acgt": "Replace A, C, G and T with N.",
                                 "bits_lsb": "Pack every eight output bits into one character, least significant bit first.",
                                 "bits_msb": "Pack every eight output bits into one character, most significant bit first."}[work["decode"]]
    request = THUE_REQUEST if work.get("final_state") else REQUEST
    prompt = request + "\n\n" + json.dumps(source, ensure_ascii=False, indent=2)
    if prefix is not None:
        prompt += "\n\nThe pinned interpreter reported these initial machine states before output. " \
                  "Continue execution from the observed prefix.\n" + wire(prefix)
    return prompt


def train_row(receipt, pinned, tool):
    row = {"id": receipt["id"], "source_sha256": receipt["source_sha256"], "language": receipt["language"]}
    try:
        manifest = pinned / receipt["fixture"]
        data = tomllib.loads(manifest.read_text())
        spec = next(item for item in data["examples"] if receipt["id"].endswith("/" + item["id"]))
        source = fixture_text(manifest, spec, "source")
        if digest(source.encode()) != receipt["source_sha256"]:
            raise ValueError("Source differs from published qualification")
        work = {"language": data["language"], "source": source, "stdin": spec.get("stdin", ""),
                "settings": spec.get("settings", {}), "seed": spec.get("seed"), "decode": spec.get("decode")}
        expected = {"output": receipt["expected"], "status": receipt["observed"][0]["status"]}
        result = observation(pinned, tool, work)
        prefix = result["prefix"]
        if result["answer"] != expected or not prefix:
            raise ValueError("Native replay disagrees or does not yield a pre-output state")
        record = {"id": "esoteric:" + row["id"], "split": "train", "task": "esoteric-operational-apply",
                  "oss_repo": "https://github.com/bangyen/esolangs", "oss_commit": REVISION,
                  "published_case": receipt["published_source"], "language": row["language"],
                  "messages": [{"role": "user", "content": show_prompt(work, prefix)},
                               {"role": "assistant", "content": wire(expected), "train": True}]}
        directory = LANGUAGES / receipt["implementation_id"]
        body = directory / "interpreter.py"
        if not (pinned / body).is_file():
            body = directory / "interpreter/__init__.py"
        return row | {"record": record, "trace_sha256": digest(wire(prefix).encode()), "steps": len(prefix),
                      "interpreter": str(body), "interpreter_sha256": digest((pinned / body).read_bytes())}
    except Exception as error:
        return row | {"error": str(error)}


def acquire_dev(cache, name, revision, sha256):
    cache.mkdir(parents=True, exist_ok=True)
    file = cache / f"{revision}.tar.gz"
    if file.exists():
        data = file.read_bytes()
    else:
        with urlopen(f"https://codeload.github.com/{name}/tar.gz/{revision}", timeout=30) as response:
            data = response.read(8 * 1024 * 1024 + 1)
    if digest(data) != sha256:
        raise ValueError(f"{name} development archive SHA-256 mismatch")
    if not file.exists():
        file.write_bytes(data)
    return data


def run_c(reference, c_file, program_file, stdin, *, before=(), after=()):
    with TemporaryDirectory(prefix="native-esoteric-reference-") as temp:
        root = Path(temp)
        mounts = mounts_for(root, {}) + ["--ro-bind", str(reference), "/reference"]
        status, stdout, stderr, _ = invoke(mounts, ["/usr/bin/cc", "-O2", "/reference/" + c_file, "-o", "/work/ref"],
                                          cwd="/work", seconds=10)
        if status:
            raise ValueError(stderr.decode(errors="replace")[-600:])
        status, stdout, stderr, _ = invoke(mounts, ["/work/ref", *before, "/reference/" + program_file, *after], cwd="/work",
                                          stdin=stdin.encode(), seconds=10)
        if status or stderr:
            raise ValueError(f"C oracle exited {status}: {stderr.decode(errors='replace')[-600:]}")
        return stdout.decode()


def dev_cases(projects):
    bf = "skx/bfcc"
    funge = "catseye/Befunge-93"
    thue = "catseye/Thue"
    for name in ("factor", "fibonacci", "bizzfuzz"):
        stem = f"examples/{name}"
        path = projects[bf] / (stem + ".in")
        yield (bf, "Brainfuck", stem + ".bf", name, path.read_text() if path.exists() else "", stem + ".out")
    yield funge, "Befunge", "eg/pangram.bf", "pangram-yes", "Pack my lunch box with five dozen liquor jugs.\n", ""
    yield funge, "Befunge", "eg/pangram.bf", "pangram-no", "semantic execution\n", ""
    yield funge, "Befunge", "eg/testbrdg.bf", "torus-bridge", "", ""
    for name in ("inc", "dec", "add_bin"):
        yield thue, "Thue", f"eg/{name}.t", name, "", ""


def qualify_dev(item, projects, pinned, tool, seen):
    project, name, source_file, case, stdin, expected_file = item
    ident = f"{name.lower()}:{case}"
    repo = projects[project]
    row = {"id": ident, "project": project, "revision": DEV[project][0], "source": source_file,
           "expected_upstream_path": expected_file or None}
    try:
        data = (repo / source_file).read_bytes()
        source = data.decode("utf-8" if name != "Thue" else "latin-1")
        material = re.sub(r"[^][+\-<>.,]", "", source) if name == "Brainfuck" else source.strip()
        source_id = digest(material.encode())
        if digest(data) in seen or source_id in seen:
            raise ValueError("Duplicates a public training program")
        work = {"language": name, "source": source, "stdin": stdin, "settings": {},
                "final_state": name == "Thue", "max_steps": 8_000_000 if case == "factor" else 300_000}
        if name == "Brainfuck":
            reference = (repo / expected_file).read_bytes().decode("utf-8")
            oracle = {"status": "completed", "output": reference}
        elif name == "Befunge":
            reference = run_c(repo, "src/bef.c", source_file, stdin, before=("-q",))
            oracle = {"status": "completed", "output": reference}
        else:
            reference = run_c(repo, "src/thue.c", source_file, stdin, after=("d",))
            final = re.search(r'^Final:  "(.*)"$', reference, re.M)
            if final is None:
                raise ValueError("Original C runtime did not emit final rewrite text")
            oracle = {"status": "completed", "output": "", "final_state": final[1]}
        first = observation(pinned, tool, work)
        second = observation(pinned, tool, work)
        if first != second or first["answer"] != oracle or not first["prefix"]:
            raise ValueError("Independent witness mismatch: " + wire({"reference": oracle, "observed": first["answer"]})[:500])
        if "final_state" in oracle and any(step.get("rewrite", "").strip("\n") == oracle["final_state"] for step in first["prefix"]):
            raise ValueError("Prefix exposed the final rewrite state")
        row.update(oracle=oracle, raw_source_sha256=digest(data), stdin_sha256=digest(stdin.encode()),
                   canonical_source_sha256=source_id, prefix_sha256=digest(wire(first["prefix"]).encode()),
                   snapshots=len(first["prefix"]), reference_sha256=digest(reference.encode()))
        prompts = {arm: {"id": ident, "split": "dev", "messages": [{"role": "user",
                   "content": show_prompt(work, first["prefix"] if arm == "native-prefix" else None)}]}
                   for arm in ("input-only", "native-prefix")}
        return row | {"prompts": prompts}
    except Exception as error:
        return row | {"error": str(error)}


def jsonl(path, rows):
    path.write_text("".join(wire(row) + "\n" for row in rows))


def build(out, public_receipt, cache):
    out.mkdir(parents=True, exist_ok=True)
    tool = Path(shutil.which("python3.13") or shutil.which("python3.12") or "/missing-python").resolve(strict=True)
    existing = json.loads(public_receipt.read_text())
    qualified = [row for row in existing["receipts"] if row["passed"] and not row["count_exclusion"]]
    with ExitStack() as stack:
        pinned = unpack(acquire(cache), Path(stack.enter_context(TemporaryDirectory())))
        with ThreadPoolExecutor(max_workers=8) as pool:
            train = list(pool.map(lambda row: train_row(row, pinned, tool), qualified))
        seen = set()
        for row in qualified:
            manifest = pinned / row["fixture"]
            data = tomllib.loads(manifest.read_text())
            spec = next(item for item in data["examples"] if row["id"].endswith("/" + item["id"]))
            source = fixture_text(manifest, spec, "source")
            seen.update((row["source_sha256"], digest(source.strip().encode())))
            if row["language"] == "Brainfuck":
                seen.add(digest(re.sub(r"[^][+\-<>.,]", "", source).encode()))
        projects = {}
        pins = {}
        for name, (revision, sha256, license_path) in DEV.items():
            content = acquire_dev(cache, name, revision, sha256)
            projects[name] = unpack(content, Path(stack.enter_context(TemporaryDirectory())))
            license_data = (projects[name] / license_path).read_bytes()
            (out / (name.replace("/", "-") + "-LICENSE.txt")).write_bytes(license_data)
            pins[name] = {"revision": revision, "archive_sha256": digest(content), "license_sha256": digest(license_data)}
        with ThreadPoolExecutor(max_workers=6) as pool:
            dev = list(pool.map(lambda row: qualify_dev(row, projects, pinned, tool, seen), dev_cases(projects)))
    public = [row.pop("record") for row in train if "record" in row]
    jsonl(out / "train.jsonl", public)
    for arm in ("input-only", "native-prefix"):
        jsonl(out / (arm + ".dev.jsonl"), [row["prompts"][arm] for row in dev if "prompts" in row])
    for row in dev:
        row.pop("prompts", None)
    write(out / "native.private.json", {"train": train, "dev": dev, "projects": pins})
    print(wire({"train": len(public), "dev": len([row for row in dev if "oracle" in row]),
                "rejected": [row for row in dev if "error" in row]}), flush=True)



def sample(out, force_visible=True):
    import os
    from time import monotonic
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text
    from tinker_js.spec_to_exec import _read_tinker_api_key
    from tinker_js.visible_channel import visible_prefix

    gate = json.loads((ROOT / GATE).read_text())
    model = gate["model"]
    if not gate["passed"] or model != "thinkingmachines/Inkling-2-Mini:peft:65536:free":
        raise ValueError("Expected the passing Tier3C canary checkpoint")
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model),
                                      tokenizer_utils.get_tokenizer(model))
    os.environ["TINKER_API_KEY"] = _read_tinker_api_key()
    service = tinker.ServiceClient()
    sampler = service.create_sampling_client(model_path=gate["checkpoint"]).result(timeout=90)
    native = json.loads((out / "native.private.json").read_text())
    expected = {row["id"]: row["oracle"] for row in native["dev"] if "oracle" in row}
    config = {"model": model, "checkpoint": gate["checkpoint"], "effort": 0.0, "temperature": 0.0,
              "completion_cap": 768, "arms": ["input-only", "native-prefix"],
              "force_visible": force_visible, "grade": "exact status, stream and optional final rewrite state"}
    mode = "visible" if force_visible else "unforced"
    prefix = visible_prefix(renderer, config["effort"]) if force_visible else []
    write(out / f"neural-{mode}-protocol.json", config)
    pending = []
    for arm in config["arms"]:
        rows = [json.loads(line) for line in (out / (arm + ".dev.jsonl")).read_text().splitlines()]
        if set(row["id"] for row in rows) != set(expected):
            raise ValueError(f"{arm} does not match the frozen native panel")
        for row in rows:
            pending.append((arm, row))

    def each(job):
        arm, row = job
        item = {"arm": arm, "id": row["id"], "prompt_sha256": digest(wire(row["messages"]).encode())}
        result_path = out / f"attempts-{mode}" / (arm + "-" + row["id"].replace(":", "-") + ".json")
        if result_path.exists():
            cached = json.loads(result_path.read_text())
            if cached.get("prompt_sha256") == item["prompt_sha256"] and cached.get("checkpoint") == config["checkpoint"]:
                return cached
        item["checkpoint"] = config["checkpoint"]
        start = monotonic()
        try:
            ordinary = renderer.build_generation_prompt(row["messages"], effort=config["effort"])
            prompt = tinker.ModelInput.from_ints(ordinary.to_ints() + prefix)
            item["prompt_tokens"] = int(prompt.length)
            result = sampler.sample(prompt=prompt, num_samples=1, sampling_params=tinker.SamplingParams(
                max_tokens=config["completion_cap"], temperature=config["temperature"],
                stop=renderer.get_stop_sequences())).result(timeout=2400).sequences[0]
            message, parsed = renderer.parse_response(prefix + list(result.tokens))
            _, prediction = extract_tml_thinking_and_text(message)
            item.update(completion_tokens=len(result.tokens), stop_reason=str(result.stop_reason),
                        parsed=bool(parsed), prediction=prediction)
            item["exact"] = json.loads(prediction) == expected[row["id"]]
        except Exception as error:
            item.update(exact=False, error=str(error))
        item["seconds"] = round(monotonic() - start, 3)
        write(result_path, item)
        return item

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(each, pending))
    summary = {}
    for arm in config["arms"]:
        rows = [row for row in results if row["arm"] == arm]
        summary[arm] = {"exact": sum(row["exact"] for row in rows), "cases": len(rows),
                        "prompt_tokens": sum(row.get("prompt_tokens", 0) for row in rows),
                        "completion_tokens": sum(row.get("completion_tokens", 0) for row in rows)}
    write(out / f"neural-{mode}.json", {"protocol": config, "summary": summary, "results": results})
    print(wire(summary), flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/esoteric-semantics")
    parser.add_argument("--public-receipt", type=Path,
                        default=Path(__file__).with_name("esoteric-observed-2026-12-04.json"))
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/esoteric-published/cache")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--unforced", action="store_true", help="Run the raw renderer without a visible channel prefix")
    args = parser.parse_args()
    if args.sample:
        sample(args.out, force_visible=not args.unforced)
    else:
        build(args.out, args.public_receipt, args.cache)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        main()
