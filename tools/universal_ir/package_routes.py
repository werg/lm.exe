"""Translate pinned whole CommonJS packages into independently runnable IR repository artifacts."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from receipts import REPO_PROTOCOL, key, protocol, read, write, validate_handles
from build import ROOT, save, lines
from tinker_multimodal.pseudo_notation import module_document
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.pseudo_package import execute
from tinker_multimodal.repo_source_pages import read_source, source_read_budget


def package(value, store):
    sources = value["sources"]
    entry = next(name for name in (value["entry"], value["entry"]+".js", value["entry"]+"/index.js") if name in sources)
    target = {"language":"lm.pseudo/1","entry":entry+".ir.json","build_cmd":[],
              "run_interface":{"kind":"pseudo_apply","exports":["commonjs"]}}
    cases = []
    for fixture in value["cases"]:
        first,_ = execute("native",sources,entry,fixture)
        second,_ = execute("native",sources,entry,fixture)
        if first != second:
            raise ValueError(f"{fixture['id']}: native evidence did not reproduce")
        cases.append({"fixture":fixture, "observable":first})
    name, split = value["id"],value["split"]
    pin = value["provenance"][entry.split("/")[0]]
    row = {"id":"package-to-ir-"+name,"schema":"repo-transform-cli/v1","track":"whole_package_to_ir","split":split,
           "source_entry":entry,"source_files":list(sources),"language":"lm.pseudo/1","oss_repo":pin["repository"],
           "oss_commit":pin["revision"],"oss_license":pin["license"],"provenance":value["provenance"],
           "prompt":f"Translate every reachable module of {name} into executable lm.pseudo/1. For each original "
                    "module such as pkg/index.js write pkg/index.js.ir.json containing the module instruction tree. "
                    "Preserve module loading, return values, errors, asynchronous calls, and all final working files.",
           "verifier":{"kind":"repo_transform_cli","workspace_files":{**sources,**value["notices"]},"target_contract":target,
                       "public_cases":cases[:1], "private_cases":cases[1:]}}
    with tempfile.TemporaryDirectory() as tmp, create_interactive_env(row,artifact_dir=Path(tmp),repo_store=store,
                                                                      max_turns=source_read_budget(sources.values())+len(sources)+4) as env:
        def tool(name, args):
            reply = env.step(format_tool_call(name,args)).tool_result
            if not reply["ok"]:
                raise ValueError(reply["error"])
            return reply
        for path in sources:
            read_source(env, path, sources[path])
            tool("repo.edit",{"edits":[{"file":"dst://"+path+".ir.json","content":json.dumps(module_document(value["modules"][path]),separators=(",",":"))}]})
        tool("repo.edit",{"edits":[{"file":"dst://"+name,"copy_from":"src://"+name} for name in value["notices"]]})
        public = tool("repo.run_test",{})
        if not public["passed"]:
            raise ValueError(str(public))
        final = env.step("Publish the complete translated package.")
        if not final.passed:
            raise ValueError(str(final.metrics))
        handle = final.metrics["artifact"]
        replay = {"id":row["id"]+"-ref","task_id":row["id"],"split":split,"passed":True,"artifact":handle,
                  "source":"verified_package_translation","messages":env.messages,"oss_repo":pin["repository"],
                  "oss_commit":pin["revision"],"oss_license":pin["license"]}
    return row,handle,replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"runs/universal-ir-package-routes")
    args = parser.parse_args()
    packages = json.loads(subprocess.check_output(["node",str(Path(__file__).with_name("export-packages.mjs"))]))
    rows, replays, receipts, failures = {"train":[],"dev":[]}, [], {}, {}
    fingerprint = protocol((*REPO_PROTOCOL, "tools/universal_ir/package_routes.py", "tools/universal_ir/export-packages.mjs"),
                           (("node","--version"), ("bwrap","--version")))
    for value in packages:
        try:
            identity = key([fingerprint, value])
            receipt = args.out/"receipts"/(value["id"]+".json")
            result = read(receipt,identity,lambda r: validate_handles(args.out/"artifacts",[r[1]]))
            if result is None:
                result = package(value,args.out/"artifacts")
                write(receipt,identity,result)
            row, handle, replay = result
            split = row["split"]
            rows[split].append(row)
            if split=="train":
                replays.append(replay)
            receipts[row["id"]] = {"modules":len(row["source_files"]),"cases":len(value["cases"]),"artifact":handle,"split":split}
            save(args.out/"rows"/(row["id"]+".json"),json.dumps(row))
            print(row["id"],"verified",flush=True)
        except (ValueError, TypeError, KeyError, RuntimeError, OSError, subprocess.SubprocessError) as error:
            failures[value["id"]] = str(error)
    for split,data in [*rows.items(),("reference-train",replays)]:
        save(args.out/(split+".jsonl"),lines(data))
    save(args.out/"audit.json",json.dumps({"qualified":receipts,"failures":failures},indent=2))
    print(failures,flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
