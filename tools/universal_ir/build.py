"""Qualify paired direct and IR-mediated translations from pinned gettext catalogs."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import tempfile
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"training"), str(ROOT/"tools/interpreter_encoder")]
from receipts import REPO_PROTOCOL, key, protocol, read, write, validate_handles
from corpus import SOURCES, open_catalog
from tinker_multimodal.pseudo_notation import module_document, restore_module
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.pseudo_runner import run
from tinker_multimodal.repo_artifact import checkout
from tinker_multimodal.repo_source_pages import read_source, source_read_budget
from tinker_multimodal.repo_snapshot import snapshot


C = {"language": "c", "entry": "main.c", "build_cmd": ["/usr/bin/cc", "-O2", "-static", "main.c", "-o", "/out/program"],
     "run_interface": {"kind": "cli", "exports": ["program"]}}
IR = {"language": "lm.pseudo/1", "entry": "index.ir.json", "build_cmd": [],
      "run_interface": {"kind": "pseudo_apply", "exports": ["index(count)"]}}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as pending:
        pending.write(value)
    Path(pending.name).replace(path)


def lines(values):
    return "".join(json.dumps(value)+"\n" for value in values)


def byte_lines(values):
    raw = "".join(str(v)+"\n" for v in values).encode()
    return base64.b64encode(raw).decode()


def make_row(row, split, route, source, target, cases):
    digest = hashlib.sha256(row["id"].encode()).hexdigest()[:16]
    source_is_ir = route == "ir-to-c"
    filename = "index.ir.json" if source_is_ir else "Plural-Forms.txt"
    output = ("Produce an executable lm.pseudo/1 module exporting one function of n. Return a numeric index. "
              "Represent C integer truth and lazy branches explicitly." if target == IR else
              "Build a standalone C CLI. Read one nonnegative count per line of stdin and print its decimal form index and newline.")
    return {"id": f"gettext-{digest}-{route}", "schema":"repo-transform-cli/v1", "split": split, "track": route,
            "language": target["language"], "source_entry": filename, "source_files": [filename],
            "lineage": row["id"], "oss_repo": row["provenance"]["repo"], "oss_commit": row["provenance"]["revision"],
            "oss_license": row["provenance"]["license"], "provenance": row["provenance"],
            "prompt": f"Translate {filename}, preserving its integer plural-form decision for exactly representable nonnegative counts. "+output,
            "verifier":{"kind":"repo_transform_cli", "workspace_files": {filename: source}, "target_contract": target,
                        "public_cases":cases[:1], "private_cases":cases[1:]}}


def submit(row, text, store, *, read_workspace=False):
    source = row["verifier"]["workspace_files"][row["source_entry"]]
    sources = (row["verifier"]["workspace_files"] if read_workspace
               else {row["source_entry"]: source})
    with tempfile.TemporaryDirectory() as tmp, create_interactive_env(row, artifact_dir=Path(tmp), repo_store=store,
                                                                      max_turns=source_read_budget(sources.values()) + 4) as env:
        def tool(name, args):
            reply = env.step(format_tool_call(name, args)).tool_result
            if not reply["ok"]:
                raise ValueError(reply["error"])
            return reply
        for filename, body in sources.items():
            read_source(env, filename, body)
        entry = row["verifier"]["target_contract"]["entry"]
        tool("repo.edit", {"edits":[{"file":"dst://"+entry, "content":text}]})
        result = tool("repo.run_test", {})
        if not result["passed"]:
            raise ValueError(str(result))
        final = env.step("Submit the translated repository.")
        if not final.passed:
            raise ValueError(final.metrics.get("reason"))
        return final.metrics["artifact"], env.messages


def chain(row, split, empty_world, store):
    source = row["expression"]
    ir = run("lower", expression=source)
    inputs, expected = row["counts"], row["expected"]
    chunks = [slice(0, 3), slice(3, None)]
    samples = [{"counts":inputs[s], "indices":expected[s]} for s in chunks]
    native = [{"stdin":byte_lines(sample["counts"]), "initial_world_sha256":empty_world,
               "expected":{"stdout":byte_lines(sample["indices"]), "stderr":"", "exit":0, "world_sha256":empty_world}}
              for sample in samples]
    if not all(sample["counts"] for sample in samples):
        raise ValueError("Both public and private counts are required")
    episodes, replays, artifacts = [], [], {}
    restored, emitted_c = None, None
    for route in ("catalog-to-ir", "ir-to-c", "catalog-to-c"):
        target = IR if route == "catalog-to-ir" else C
        if route == "ir-to-c":
            # Consumer obtains only the published IR checkout. No catalog source is mounted.
            with checkout(store, artifacts["catalog-to-ir"]["artifact_id"]) as (meta, tree):
                restored = (tree/meta["entry"]).read_text()
                emitted_c = run("emit", ir=restore_module(json.loads(restored)))
        episode = make_row(row, split, route, restored if route == "ir-to-c" else source,
                           target, samples if target == IR else native)
        solution = json.dumps(module_document(ir), separators=(",",":")) if target == IR else emitted_c
        handle, messages = submit(episode, solution, store)
        artifacts[route] = handle
        episodes.append(episode)
        if split == "train":
            replays.append({"id":episode["id"]+"-ref", "task_id":episode["id"], "lineage":row["id"],
                            "split":split, "passed":True, "source":"native_verified_ir_reference", "operator":route,
                            "oss_repo":episode["oss_repo"], "oss_commit":episode["oss_commit"], "oss_license":episode["oss_license"],
                            "messages":messages, "artifact":handle})
    return episodes, replays, artifacts


def main():
    import ctypes
    import locale
    import os
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"runs/interpreter-encoder")
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--msgfmt", default="msgfmt")
    parser.add_argument("--out", type=Path, default=ROOT/"runs/universal-ir")
    args = parser.parse_args()
    sources = args.sources or args.data/"upstream-cache/sources"
    os.environ.pop("LANGUAGE", None)
    locale.setlocale(locale.LC_ALL, "en_US.UTF-8")
    libc = ctypes.CDLL(None)
    libc.bindtextdomain.argtypes = libc.bind_textdomain_codeset.argtypes = [ctypes.c_char_p] * 2
    libc.bindtextdomain.restype = libc.bind_textdomain_codeset.restype = ctypes.c_char_p
    libc.dngettext.argtypes = [ctypes.c_char_p] * 3 + [ctypes.c_ulong]
    libc.dngettext.restype = ctypes.c_char_p
    episodes = {"train": [], "dev":[]}
    replays, evidence, failures = [], {}, {}
    fingerprint = protocol((*REPO_PROTOCOL, "tools/interpreter_encoder/corpus.py"),
                           ((args.msgfmt,"--version"), ("cc","--version"), ("node","--version"), ("bwrap","--version")))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        empty = snapshot(root)
        (root/"en_US/LC_MESSAGES").mkdir(parents=True)
        for label, split, project in (("public", "train", "django"), ("blind", "dev", "git")):
            pin = SOURCES[project]
            path = sources/(project+"-"+pin["revision"])
            for line in (args.data/(label+".jsonl")).read_text().splitlines():
                row = json.loads(line)
                try:
                    upstream = path/row["provenance"]["path"]
                    identity = key([fingerprint, split, row, hashlib.sha256(upstream.read_bytes()).hexdigest()])
                    receipt = args.out/"receipts"/(key(row["id"])+".json")
                    cached = read(receipt,identity,lambda r: validate_handles(args.out/"artifacts",r["result"]["handles"].values()))
                    if cached is not None:
                        rows, traces, result = cached["episodes"], cached["replay"], cached["result"]
                    else:
                        original = open_catalog(path/row["provenance"]["path"], path, project, root, args.msgfmt, libc)
                        if original["provenance"] != row["provenance"] or original["expression"] != row["expression"]:
                            raise ValueError("Pinned catalog differs from interpreter corpus")
                        if [original["observed"][n] for n in row["counts"]] != row["expected"]:
                            raise ValueError("Native libintl observations have changed")
                        rows, traces, handles = chain(row, split, empty, args.out/"artifacts")
                        result = {"lineage":row["id"], "split":split, "counts":len(row["counts"]), "handles":handles}
                        save(args.out/"rows"/(rows[0]["id"]+".json"), json.dumps({"episodes":rows,"replay":traces,"result":result}))
                        write(receipt,identity,{"episodes":rows,"replay":traces,"result":result})
                    episodes[split].extend(rows)
                    replays.extend(traces)
                    evidence[row["id"]] = result
                    print(row["id"], "verified", flush=True)
                except (KeyError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                    failures[row["id"]] = str(error)
                    print(row["id"], str(error), flush=True)
    for split, rows in episodes.items():
        save(args.out/(split+".jsonl"), lines(rows))
    save(args.out/"reference-train.jsonl", lines(replays))
    save(args.out/"audit.json", json.dumps({"verified":evidence,"failures":failures}, indent=2))
    return int(bool(failures) or not replays or not episodes["dev"])


if __name__ == "__main__":
    raise SystemExit(main())
