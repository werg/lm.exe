"""Replay a sampled jq interpreter repair through the normal whole-repository transformation interface."""
import argparse
import json
from pathlib import Path
import tempfile

from edit_shared_ir import ROOT, at, cases, key, load, locations, save
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.pseudo_notation import restore_module
from tinker_multimodal.pseudo_text import render
from tinker_multimodal.repo_artifact import checkout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"runs/repo-ir-repair")
    parser.add_argument("--runs",type=Path,default=ROOT/"runs")
    args = parser.parse_args()
    runs, out = args.runs,args.out
    edits = runs/"typed-ir-edits"
    scores = json.loads((edits/"report.json").read_text())
    before = scores["operator"]["artifact"]
    after = scores["operator-public-repair"]["artifact"]
    if before == after or scores["operator"]["public"] >= scores["operator-public-repair"]["public"]:
        raise ValueError("no sampled public repair")
    original, expected = [(edits/"ir"/(h+".json")).read_text() for h in (before,after)]
    tree = restore_module(json.loads(original))
    path = locations(tree)["fallback-operator"]
    sampled = load(edits/"operator-public-repair.private.jsonl")[0]
    value = sampled["text"].strip()
    if value != at(restore_module(json.loads(expected)),path):
        raise ValueError("published operand differs from sample")
    # Only public real programs are used to produce the training episode. Reserve every
    # distinct filter with a different spelling as a verifier query for this repair.
    public = [r for r in cases(runs,"train") if r["language"]=="jq"]
    examples = [r for r in public if r["args"][0]==".foo // 42"]
    rest = [r for r in public if r["args"][0]!=".foo // 42"]
    def checks(rows):
        return [{"arguments":r["args"],"expected_json":r["gold"],"native_case":r["id"]} for r in rows]
    entry = "index.ir.json"
    contract = {"language":"lm.pseudo/1","entry":entry,"build_cmd":[],
                "run_interface":{"kind":"pseudo_apply","exports":["apply(filter,inputs)"]}}
    row = {"id":"jq-repair-sampled-fallback","split":"train","track":"transform_shared_ir",
           "source_entry":entry,"source_files":[entry],"language":"lm.pseudo/1","oss_repo":public[0]["repo"],
           "oss_commit":public[0]["revision"],"oss_license":public[0]["license"],"input_artifact_sha256":before,
           "prompt":"Repair stream fallback in this jq interpreter. Preserve its parser, module ABI, and all other stream behavior.",
           "verifier":{"kind":"repo_transform_cli","workspace_files":{entry:original},"target_contract":contract,
                       "public_cases":checks(examples),"private_cases":checks(rest)}}
    with tempfile.TemporaryDirectory() as tmp, create_interactive_env(row,max_turns=12,artifact_dir=Path(tmp),repo_store=out/"artifacts") as env:
        def tool(name, args):
            result = env.step(format_tool_call(name,args)).tool_result
            if not result["ok"]:
                raise ValueError(str(result))
            return result
        target = "dst://"+entry
        tool("repo.edit",{"edits":[{"file":target,"copy_from":"src://"+entry}]})
        first = tool("repo.run_test",{})
        if first["passed"] or first["reason"]!="apply_mismatch":
            raise ValueError("public witnesses did not distinguish the original artifact")
        index = tool("repo.read",{"path":target,"mode":"ir","view":"symbols","node":[]})
        if "combine" not in index["content"]:
            raise ValueError("missing stream combinator in symbol index")
        view = tool("repo.read",{"path":target,"mode":"ir","view":"text","node":path})
        tool("repo.edit",{"edits":[{"file":target,"ir_replace":{"node":path,"nodeSha256":view["nodeSha256"],"text":render(value)}}]})
        if not tool("repo.run_test",{})["passed"]:
            raise ValueError("sampled patch failed public verification")
        result = env.step("Publish the repaired shared IR.")
        if not result.passed:
            raise ValueError(str(result.metrics))
        handle = result.metrics["artifact"]
        with checkout(out/"artifacts",handle["artifact_id"]) as (metadata, root):
            restored = json.loads((root/metadata["entry"]).read_text())
            if restore_module(restored) != restore_module(json.loads(expected)):
                raise ValueError("restored repository does not contain the sampled instructions")
        demonstration = {"id":row["id"]+"-ref","split":"train","passed":True,"oss_repo":row["oss_repo"],
                         "oss_commit":row["oss_commit"],"oss_license":row["oss_license"],"artifact":handle,"messages":env.messages,
                         "source":"reference_navigation_with_sampled_public_ir_edit"}
    for name,obj in [("train",row),("reference-train",demonstration)]:
        save(out/(name+".jsonl"),json.dumps(obj)+"\n")
    receipt = {"input":before,"output":after,"artifact":handle,"verified_cases":result.metrics["verified_cases"],
               "public":len(examples),"inner_queries":len(rest),"initial_public_passed":first["passed"],
               "task_sha256":key(row),"trajectory_sha256":key(demonstration)}
    save(out/"report.json",json.dumps(receipt,indent=2))
    print(receipt)


if __name__=="__main__":
    main()
