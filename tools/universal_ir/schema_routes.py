"""Publish real schema-to-IR artifacts and compile their restored modules into Go."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import subprocess
from receipts import REPO_PROTOCOL, key, protocol, read, write, validate_handles

from build import ROOT, save, lines, submit
from header_go import emit
from schema_corpus import object_bytes, FORMAT_REPO, SCHEMA_REV
from tinker_multimodal.pseudo_notation import module_document, restore_module
from tinker_multimodal.repo_artifact import checkout
from tinker_multimodal.repo_snapshot import snapshot


def qualified(data, out, empty):
    from sys import path
    path.insert(0,str(ROOT/"tools/transform_curriculum"))
    from native_sources import GO_TARGET

    program = json.loads(data.read_text())
    name = program["entry"]
    cases = program["cases"]
    source_path = program["schema_path"]
    schema = object_bytes("kaitai-formats",FORMAT_REPO,SCHEMA_REV,source_path).decode()
    proof = hashlib.sha256(data.read_bytes()).hexdigest()
    binary_inputs = [{"stdin":base64.b64encode((c["hex"]+"\n").encode()).decode(),
                      "expected":{"stdout":base64.b64encode(json.dumps(c["value"]).encode()).decode(),
                                  "world_sha256":empty,"exit":0,"stderr":""}, "stdout_codec":"json"}
                     for c in cases]
    pseudo = {"language":"lm.pseudo/1","entry":"index.ir.json","build_cmd":[],
              "run_interface":{"kind":"pseudo_apply","exports":["parse(hex)"]}}
    rows, traces, handles = [], [], {}
    for route in ("schema-to-ir","ir-to-go"):
        if route == "schema-to-ir":
            target, inputs, files = pseudo,cases,{source_path:schema}
            entry = source_path
            prompt = (f"Translate the {source_path} fixed header projection to a shared lm.pseudo/1 module. "
                      "Export a function taking the header bytes as a hexadecimal string. Return a JSON record. "
                      "Represent raw byte fields as lowercase hex. The contract covers valid files.")
            solution = json.dumps(module_document(program["ir"]),separators=(",",":"))
        else:
            target, inputs, entry = GO_TARGET,binary_inputs,"index.ir.json"
            with checkout(out/"artifacts",handles["schema-to-ir"]["artifact_id"]) as (descriptor,root):
                ir_text = (root/descriptor["entry"]).read_text()
            files = {entry:ir_text}
            prompt = ("Translate the complete shared IR module to an offline Go CLI. Read one line of hexadecimal "
                      "input and print the resulting JSON object on stdout. All cases are valid headers.")
            solution = emit(restore_module(json.loads(ir_text)))
        prompt += " Required fields: "+", ".join(program["fields"])+"."
        row = {"id":f"{name}-{route}","schema":"repo-transform-cli/v1","track":route,"split":"train","language":target["language"],
               "oss_repo":FORMAT_REPO,"oss_commit":SCHEMA_REV,"oss_license":program["license"],"source_entry":entry,"source_files":[entry],
               "upstream_schema":source_path,"upstream_fixture_commits":sorted({c["commit"] for c in cases}),
               "native_proof_sha256":proof,"prompt":prompt,"verifier":{"kind":"repo_transform_cli","workspace_files":files,
                   "target_contract":target,"public_cases":inputs[:1],"private_cases":inputs[1:]}}
        handle, messages = submit(row, solution, out/"artifacts")
        handles[route] = handle
        rows.append(row)
        traces.append({"id":row["id"]+"-ref","task_id":row["id"],"split":"train","passed":True,
                       "oss_repo":FORMAT_REPO,"oss_commit":SCHEMA_REV,"oss_license":program["license"],
                       "source":"native_verified_schema_translation","operator":route,"artifact":handle,"messages":messages})
    return {"proof":proof,"rows":rows,"replay":traces,"artifacts":handles}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"runs/universal-ir-kaitai")
    parser.add_argument("--out",type=Path,default=ROOT/"runs/universal-ir-kaitai-routes")
    parser.add_argument("--workers",type=int,default=3)
    args = parser.parse_args()
    audit = json.loads((args.data/"audit.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        empty = snapshot(Path(tmp))
    fingerprint = protocol((*REPO_PROTOCOL, "tools/universal_ir/schema_routes.py", "tools/universal_ir/header_go.py",
                            "tools/transform_curriculum/native_sources.py"),
                           (("go","version"), ("node","--version"), ("bwrap","--version")))
    def process(name):
        try:
            data = args.data/"programs"/(name+".json")
            identity = key([fingerprint, hashlib.sha256(data.read_bytes()).hexdigest(), SCHEMA_REV, empty])
            receipt = args.out/"receipts"/(name+".json")
            result = read(receipt, identity, lambda record: validate_handles(args.out/"artifacts", record["artifacts"].values()))
            if result is None:
                result = qualified(data,args.out,empty)
                write(receipt,identity,result)
            save(args.out/"rows"/(name+".json"),json.dumps(result))
            return result,None
        except (ValueError,RuntimeError,KeyError,TypeError,OSError,subprocess.SubprocessError) as exc:
            return {},str(exc)
    rows, replays, receipts, failures = [], [], {}, {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name, (result,error) in zip(audit["qualified"],pool.map(process,audit["qualified"])):
            if error:
                failures[name] = error
            else:
                rows.extend(result["rows"])
                replays.extend(result["replay"])
                receipts[name] = result["artifacts"]
            print(name,error if error else "verified",flush=True)
    save(args.out/"train.jsonl",lines(rows))
    save(args.out/"reference-train.jsonl",lines(replays))
    save(args.out/"audit.json",json.dumps({"qualified":receipts,"failures":failures},indent=2))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
