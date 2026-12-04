"""Freeze an encoder's shared IR and measure a separate model's execution of unseen source programs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from jq_induction import ROOT,HERE,load,domain,fragment,args as jq_arguments,sample_jobs
from jq_packets import save,key
from tinker_multimodal.pseudo_notation import module_document,restore_module,module_reference
from tinker_multimodal.pseudo_runner import run
from tinker_multimodal.semantic_json import observation


def canonical(value):
    return json.dumps(value,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def install(out,name,ir,encoder):
    document=module_document(ir)
    if restore_module(document)!=ir:raise ValueError("compact artifact round trip failed")
    raw=canonical(document)
    digest=hashlib.sha256(raw.encode()).hexdigest()
    dest=out/"ir"/(digest+".json")
    if dest.exists() and dest.read_text()!=raw:raise ValueError("published IR content changed")
    save(dest,raw)
    return {"name":name,"sha256":digest,"bytes":len(raw.encode()),"encoder":encoder}


def freeze(out,runs):
    # This function only uses encoder responses and public training evidence.
    records={r["job"]:r for r in load(runs/"jq-kernel/samples.private.jsonl")}
    grade=json.loads((runs/"jq-kernel/report.json").read_text())
    source=(HERE/"stream.js").read_text()
    left,rest=source.split("/*SEMANTICS*/"); _,right=rest.split("/*END_SEMANTICS*/")
    artifacts={}
    for job,arm in [("rules-witnesses","qualified"),("interface","alternative")]:
        result=grade["sampled"][job]["lm.pseudo/1"];record=records[job]
        if job=="rules-witnesses" and result["public"]!=grade["public"]:
            raise ValueError("selected operational instruction module failed public training queries")
        if record["stop_reason"]!="stop":raise ValueError("incomplete sample")
        src=left+"("+record["text"].strip().removesuffix(";")+")"+right
        ir=run("compile",source=src)
        # JS hashes artifact descriptors in compact insertion order.
        descriptor={"format":"lm.pseudo/1","ir":ir}
        if hashlib.sha256(canonical(descriptor).encode()).hexdigest()!=result["artifact"]:
            raise ValueError("jq interpreter differs from frozen encoder artifact")
        artifacts["jq/"+arm]=install(out,"jq/"+arm,ir,{"checkpoint":grade["checkpoint"],"job":job,
                    "prompt_sha256":record["prompt_sha256"],"scaffold":"parser, primitives and packaging supplied",
                    "public_passed":result["public"],"public_count":grade["public"]})
    pointer=next(r for r in load(runs/"interpreter-encoder-languages/encoded.private.jsonl") if r["job"]=="pointer/encode/lm.pseudo/1")
    ir=run("compile",source=pointer["text"])
    if ir!=json.loads((runs/"grand-pointer-composition/sampled-interpreter.json").read_text()):
        raise ValueError("pointer sample differs from published interpreter")
    pin=json.loads((runs/"grand-pointer-composition/report.json").read_text())["sample"]
    artifacts["pointer/qualified"]=install(out,"pointer/qualified",ir,{"checkpoint":pin["checkpoint"],"job":pointer["job"],
                      "prompt_sha256":pointer["prompt_sha256"],"scaffold":"complete interpreter synthesized from public evidence"})
    manifest=out/"frozen-encoders.json";body=json.dumps(artifacts,indent=2)
    if manifest.exists() and manifest.read_text()!=body:raise ValueError("encoder protocol changed")
    save(manifest,body)
    return artifacts


def cases(runs,split):
    result=[]
    q=load(runs/"operational-jq"/(("train" if split=="train" else "blind")+"-observations.jsonl"))
    for r in q:
        if fragment(r["program"]) and domain(r):
            result.append({"id":r["evidence"],"language":"jq","args":jq_arguments(r),"gold":"["+",".join(r["outputs"])+"]",
                           "repo":r["source"][0],"revision":r["source"][1],"split":split})
    p=load(runs/"interpreter-encoder-languages"/(("public" if split=="train" else "blind")+".jsonl"))
    # Select a compact developer panel by immutable source ID and input size only.
    pointers=sorted((r for r in p if r["family"]=="pointer" and len(canonical(r["args"]).encode())<=9000),
                    key=lambda r:key(r["id"]))
    for r in pointers[:8] if split!="train" else pointers:
        result.append({"id":r["id"],"language":"pointer","args":r["args"],"gold":canonical(r["expected"]),
                       "repo":r["provenance"]["source"],"revision":r["provenance"]["revision"],"split":split})
    return result


def vm_outputs(out,artifact,rows):
    # Runs entirely in the verifier. These predictions are never in a model prompt.
    document=json.loads((out/"ir"/(artifact["sha256"]+".json")).read_text())
    request={"artifact":{"format":"lm.pseudo/1","ir":restore_module(document)},
             "programs":[{"mode":"semantic-json","args":r["args"]} for r in rows]}
    reply=subprocess.run(["node",str(ROOT/"tools/interpreter_encoder/apply.mjs")],input=canonical(request),
                         text=True,capture_output=True,check=True,timeout=240)
    return {r["id"]:canonical(o["value"]) if "value" in o else None
            for r,o in zip(rows,json.loads(reply.stdout)["results"],strict=True)}


def prompt(case,ir=None):
    task=("Execute the jq source filter on the input stream. Your answer is a JSON array of emitted values, in order."
          if case["language"]=="jq" else "Execute the local JSON Pointer on the input document and return the resolved JSON value.")
    with_ir="" if ir is None else ("\nThe frozen lm.pseudo/1 module below is the interpreter. Mentally apply its exported function "
              "to (source program, input). Follow the supplied module even if it differs from familiar language behavior.\n"+
              module_reference()+"\nInterpreter:\n"+ir)
    program,data=case["args"]
    return task+with_ir+"\nSource program:\n"+program+"\nInput:\n"+canonical(data)+"\nReturn only the resulting JSON."


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"runs/neural-interpreter-apply")
    parser.add_argument("--runs",type=Path,default=ROOT/"runs")
    parser.add_argument("--sample",action="store_true")
    downstream=parser.add_mutually_exclusive_group()
    downstream.add_argument("--base",action="store_true")
    downstream.add_argument("--checkpoint",help="evaluate the same frozen panel with a specialist sampler")
    opts=parser.parse_args();out=opts.out
    artifacts=freeze(out,opts.runs)
    # Blind programs and expected observations are opened only after the encoder artifact has been frozen.
    gate=json.loads((opts.runs/"eval-v17-tier3c-final-canary-gate/canary_gate.json").read_text())
    if not gate["passed"]:raise ValueError("missing gated baseline")
    train,blind=(cases(opts.runs,s) for s in ("train","blind"))
    groups={};targets={};jobs={};examples=[]
    for language in ("pointer","jq"):
        group=[c for c in train+blind if c["language"]==language]
        for arm in (["direct","qualified"] if language=="pointer" else ["direct","qualified","alternative"]):
            aid=language+"/"+arm
            ir=None
            if arm!="direct":
                handle=artifacts[aid]
                ir=(out/"ir"/(handle["sha256"]+".json")).read_text()
                targets[aid]=vm_outputs(out,handle,group)
            for c in group:
                q=prompt(c,ir)
                label=aid+"/"+key(c["id"])[:18]
                if c["split"]=="train":
                    if arm=="qualified" and targets[aid][c["id"]] is not None and observation(targets[aid][c["id"]].encode())==observation(c["gold"].encode()):
                        examples.append({"id":"neural-apply/"+label,"split":"train","task_mode":"neural_interpreter_apply",
                            "oss_repo":c["repo"],"oss_commit":c["revision"],"encoded_interpreter_sha256":handle["sha256"],
                            "source_program":c["args"][0],"verifier":{"kind":"neural_interpreter_apply",
                            "expected_json":c["gold"],"native_case":c["id"]},
                            "messages":[{"role":"user","content":q},{"role":"assistant","content":c["gold"]}]})
                    continue
                groups[label]=(aid,c)
                jobs[label]=(label,q,2048)
    save(out/"train.jsonl","".join(json.dumps(r)+"\n" for r in examples))
    if not opts.sample:return 0
    selected=out/("trained-"+key(opts.checkpoint)[:16] if opts.checkpoint else "base" if opts.base else "gated")
    if opts.base: gate={**gate,"checkpoint":None}
    if opts.checkpoint: gate={**gate,"checkpoint":opts.checkpoint}
    marker=selected/"protocol";pid=key([artifacts,list(jobs.values()),gate["checkpoint"],gate["model"],0.0,True])
    if marker.is_file() and marker.read_text()!=pid:raise ValueError("downstream sampling protocol differs")
    save(marker,pid)
    path=selected/"samples.private.jsonl";partial=selected/"partial.private.jsonl"
    records={r["job"]:r for p in (path,partial) if p.is_file() for r in load(p) if "text" in r}
    missing=[j for j in jobs.values() if j[0] not in records]
    if missing:
        save(path,"".join(json.dumps(r)+"\n" for r in records.values()))
        records.update(sample_jobs(gate,missing,partial,0.0,visible_channel=True))
    save(path,"".join(json.dumps(r)+"\n" for r in records.values()))
    scores={}; outcomes={}
    for job,(aid,c) in groups.items():
        rec=records[job];native=observation(c["gold"].encode()); pred=None
        if rec.get("stop_reason")=="stop":
            try:pred=observation(rec["text"].strip().encode())
            except (ValueError,TypeError):pass
        counts=scores.setdefault(aid,{"cases":0,"valid_json":0,"native_match":0,"vm_match":0 if aid in targets else None,
                            "vm_native_match":0 if aid in targets else None,"prompt_tokens":0,"completion_tokens":0})
        counts["cases"]+=1;counts["valid_json"]+=pred is not None;counts["native_match"]+=pred==native
        counts["prompt_tokens"]+=rec.get("prompt_tokens",0);counts["completion_tokens"]+=rec.get("tokens",0)
        vm=targets.get(aid,{}).get(c["id"]);expected=observation(vm.encode()) if vm is not None else None
        if aid in targets:
            counts["vm_match"]+=expected is not None and pred==expected
            counts["vm_native_match"]+=expected==native
        outcomes[job]={"native":pred==native,"follows_ir":pred==expected if expected is not None else None}
    different=[c for c in blind if c["language"]=="jq" and targets["jq/alternative"][c["id"]] is not None
               and observation(targets["jq/qualified"][c["id"]].encode())!=observation(targets["jq/alternative"][c["id"]].encode())]
    contrasts={"distinct_results":len(different),"follows_both_modules":sum(all(outcomes[a+"/"+key(c["id"])[:18]]["follows_ir"]
               for a in ("jq/qualified","jq/alternative")) for c in different)}
    save(selected/"report.json",json.dumps({"downstream":gate["checkpoint"] or gate["model"],"protocol":pid,
                 "scores":scores,"artifact_substitution":contrasts,"training_rows":len(examples),"rows":outcomes},indent=2))
    print(scores,contrasts,flush=True)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
