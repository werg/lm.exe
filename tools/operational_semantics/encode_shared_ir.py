"""Train and sample encoders that write shared IR instructions directly, then seal the assembled interpreter."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from neural_interpreter import ROOT,canonical,freeze,install,vm_outputs,cases,load,save,key,sample_jobs
from tinker_multimodal.pseudo_notation import module_reference,pack,unpack,restore_module
from tinker_multimodal.semantic_json import observation


def nodes(v,path=()):
    if isinstance(v,dict):
        yield path,v
        for k,x in v.items():yield from nodes(x,(*path,k))
    elif isinstance(v,list):
        for i,x in enumerate(v):yield from nodes(x,(*path,i))


def at(root,path):
    for k in path:root=root[k]
    return root


def locations(ir):
    par=next(p+("value",) for p,n in nodes(ir) if n.get("binding")=={"name":"combine"} and n.get("value",{}).get("op")=="function")
    body=par+("body",)
    filt=next(p for p,n in nodes(at(ir,body)) if n.get("op")=="call" and n.get("callee",{}).get("property",{}).get("value")=="filter")
    expression=body+filt+("args",0,"body","body",0,"value")
    return {"fallback-operator":expression+("operator",),"fallback-predicate":expression,"stream-operation":body}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,default=ROOT/"runs")
    parser.add_argument("--out",type=Path,default=ROOT/"runs/direct-ir-encoder")
    parser.add_argument("--reuse",type=Path,help="reuse only responses for identical encoder prompts and checkpoint")
    parser.add_argument("--sample",action="store_true")
    args=parser.parse_args();out=args.out
    base=freeze(out/"reference",args.runs)
    bank={lang:restore_module(json.loads((out/"reference/ir"/(base[lang+"/qualified"]["sha256"]+".json")).read_text()))
          for lang in ("jq","pointer")}
    public=cases(args.runs,"train")
    jqrules=json.loads((args.runs/"operational-jq/public-semantics.json").read_text())
    topics=[entry for title,entry in jqrules.items() if title.startswith(("Comma:","Pipe:","Alternative operator:"))]
    jq_evidence="\n".join(t["rule"].split("\n\n")[0]+"\n"+canonical([{k:x[k] for k in ("program","input","outputs")} for x in t["examples"][:2]]) for t in topics)
    ptr=[c for c in public if c["language"]=="pointer"]
    ptr_evidence=("Local OpenAPI JSON Pointers start with #/. Split the remainder on '/', decode ~1 then ~0, traverse the document, "
                  "and return the value. The source subset contains resolving, percent-free local references. "
                  "Export (reference,document). Public input/output observations:\n"+canonical([{"arguments":c["args"],"output":json.loads(c["gold"])} for c in ptr[:3]]))
    jobs=[];plans={};references=[]
    formats=locations(bank["jq"])
    for name,lang,path in ([(n,"jq",p) for n,p in formats.items()]+[("whole-pointer","pointer",())]):
        ir=bank[lang]
        if path:
            context=copy.deepcopy(ir)
            at(context,path[:-1])[path[-1]]={"hole":name}
            skeleton=canonical({"format":"lm.pseudo/1","notation":"positional","body":pack(context["body"])})
            shape=("one JSON string choosing the logical operator for the two existing tests; use either && or ||" if name=="fallback-operator" else
                   "one expression returning true exactly when the emission v survives jq fallback" if name=="fallback-predicate" else
                   "the complete block for function(op,left,right,input) implementing pipe, comma and fallback")
            question=("Fill the single hole in the following shared IR interpreter with "+shape+". Return only the missing "
                      "positional JSON instruction tree. The complete module will be handed to another model to execute jq.\n"+
                      module_reference()+"\n"+jq_evidence+"\nPublic skeleton:\n"+skeleton+"\nWrite only the replacement node now.")
            target=pack(at(ir,path))
        else:
            question=("Encode the language below as one complete lm.pseudo/1 positional JSON module. A downstream model "
                      "will read that module and execute unseen source programs without tools.\n"+module_reference()+"\n"+ptr_evidence+
                      "\nWrite only the complete module document.")
            target=json.loads((out/"reference/ir"/(base["pointer/qualified"]["sha256"]+".json")).read_text())
        plans[name]=(lang,path)
        jobs.append((name,question,2048 if path else 4096))
        references.append({"id":"direct-ir/"+name,"split":"train","track":"encode_shared_ir","route":"component" if path else "whole",
                    "oss_repo":next(c["repo"] for c in public if c["language"]==lang),
                    "oss_commit":next(c["revision"] for c in public if c["language"]==lang),
                    "verified_artifact_sha256":base[lang+"/qualified"]["sha256"],"messages":[{"role":"user","content":question},
                    {"role":"assistant","content":canonical(target)}]})
    for lang in bank:
        cohort=[c for c in public if c["language"]==lang]
        preds=vm_outputs(out/"reference",base[lang+"/qualified"],cohort)
        if any(preds[c["id"]] is None or observation(preds[c["id"]].encode())!=observation(c["gold"].encode()) for c in cohort):
            raise ValueError("stored reference no longer qualifies on public programs")
    save(out/"train.jsonl","".join(json.dumps(r)+"\n" for r in references))
    if not args.sample:return 0
    gate=json.loads((args.runs/"eval-v17-tier3c-final-canary-gate/canary_gate.json").read_text())
    if not gate["passed"]:raise ValueError("missing gated sampler")
    identity=key([jobs,gate["checkpoint"],0.0,True]);marker=out/"protocol"
    if marker.is_file() and marker.read_text()!=identity:raise ValueError("sampling protocol changed")
    save(marker,identity)
    file=out/"samples.private.jsonl";partial=out/"partial.private.jsonl"
    samples={r["job"]:r for p in (file,partial) if p.is_file() for r in load(p) if "text" in r}
    if args.reuse:
        archived=load(args.reuse/"samples.private.jsonl")
        prior_jobs=[j for j in jobs if j[0] in {r["job"] for r in archived}]
        if key([prior_jobs,gate["checkpoint"],0.0,True])!=(args.reuse/"protocol").read_text():
            raise ValueError("older encoder has a different sampling frame")
        for r in archived:
            samples.setdefault(r["job"],r)
    missing=[j for j in jobs if j[0] not in samples]
    if missing:
        save(file,"".join(json.dumps(r)+"\n" for r in samples.values()))
        samples.update(sample_jobs(gate,missing,partial,0.0,visible_channel=True))
    save(file,"".join(json.dumps(r)+"\n" for r in samples.values()))
    accepted={};report={}
    def evaluate(job,rec):
        lang,path=plans[job]
        checks=[c for c in public if c["language"]==lang]
        item={"public_total":len(checks),"public_pass":0,"tokens":rec.get("tokens"),"stop":rec.get("stop_reason")}
        artifact=None
        try:
            if rec.get("stop_reason")!="stop":raise ValueError("incomplete sample")
            observation(rec["text"].encode())
            payload=json.loads(rec["text"])
            if path:
                if job=="fallback-operator" and (not isinstance(payload,str) or payload not in ("&&","||")):
                    raise ValueError("the operator field accepts one string, && or ||")
                ir=copy.deepcopy(bank[lang]);at(ir,path[:-1])[path[-1]]=unpack(payload)
            else:ir=restore_module(payload)
            artifact=install(out,lang+"/"+job,ir,{"checkpoint":gate["checkpoint"],"job":rec["job"],"prompt_sha256":rec["prompt_sha256"],
                                            "output_format":"direct lm.pseudo/1 JSON","scaffold":"one masked node" if path else "none"})
            predictions=vm_outputs(out,artifact,checks)
            for c in checks:
                v=predictions[c["id"]]
                if v is not None and observation(v.encode())==observation(c["gold"].encode()):item["public_pass"]+=1
                elif "first_public_difference" not in item:
                    item["first_public_difference"]={"args":c["args"],"expected":c["gold"],"actual":v}
            item["artifact"]=artifact["sha256"]
        except (ValueError,TypeError,KeyError) as error:item["error"]=str(error)[:160]
        return item,artifact
    for job,(lang,path) in plans.items():
        item,artifact=evaluate(job,samples[job])
        report[job]=item
        if artifact and item["public_pass"]==item["public_total"]:accepted[lang+"/"+job]=artifact
    # Public repair is a different experiment. Keep the first attempt and its grade.
    # This focused slice was named before opening any blind programs or model predictions.
    job="fallback-predicate"; previous=samples[job];previous_grade=report[job]
    for turn in range(1,4):
        if previous_grade["public_pass"]==previous_grade["public_total"]:break
        label=f"{job}/public-repair-{turn}"
        q=("A jq interpreter calls its .filter predicate on an emitted value named v. Keep that value only if it is "
           "neither false nor null. Other values, including zero and the empty string, must survive. "
           "Return ONE valid JSON expression in the existing positional lm.pseudo/1 IR. The available forms here "
           "are [\"logical\",operator,left,right], [\"binary\",operator,left,right], [\"get\",name], and [\"literal\",value]. "
           "The supported operators include && and !==. Your last answer and the public grader response follow.\n"+
           previous.get("text","")[:3000]+"\n"+json.dumps(previous_grade)+"\nReturn the corrected expression alone.")
        saved=out/(label.replace("/","_")+".private.jsonl")
        if saved.exists():
            rec=load(saved)[0]
            if rec["prompt_sha256"]!=hashlib.sha256(q.encode()).hexdigest():raise ValueError("public repair protocol changed")
        else:rec=sample_jobs(gate,[(label,q,512)],saved,0.0,visible_channel=True)[label]
        previous_grade,artifact=evaluate(job,rec)
        report[label]=previous_grade;previous=rec
        if artifact and previous_grade["public_pass"]==previous_grade["public_total"]:
            accepted["jq/direct-repaired-predicate"]=artifact
    # Seal using public evidence alone. Blind programs have not been opened.
    save(out/"qualified.json",json.dumps(accepted,indent=2))
    save(out/"report.json",json.dumps(report,indent=2))
    print(report,flush=True)
    return 0
if __name__=="__main__":
    raise SystemExit(main())
