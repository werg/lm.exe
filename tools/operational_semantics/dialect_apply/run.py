"""Measure whether a downstream model follows two different native-verified dialects of the same program."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import copy

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from neural_interpreter import ROOT,canonical,key,load,save,install,sample_jobs
from tinker_multimodal.pseudo_text import parse,reference,render
from tinker_multimodal.pseudo_notation import restore_module
from tinker_multimodal.pseudo_runner import apply_arguments
from tinker_multimodal.semantic_json import observation

DIALECTS=("draft7","2019-09")


def specialization(ir,draft):
    """Specialize the two named bindings in this audited, closed interpreter."""
    tree=copy.deepcopy(ir)
    operation,assignment=tree["body"]
    exported=assignment["value"]["value"]
    if operation.get("op")!="define" or operation.get("name")!="operation" or exported.get("name")!="validate":
        raise ValueError("unexpected interpreter entry points")
    for function in (operation,exported):
        if function["params"].pop(0)!={"name":"draft"}:raise ValueError("unexpected interpreter signature")
    def fold(x):
        if isinstance(x,list):return [fold(i) for i in x]
        if not isinstance(x,dict):return x
        if x=={"op":"get","name":"draft"}:return {"op":"literal","value":draft}
        if x=={"op":"get","name":"operation"} or x=={"name":"draft"}:
            raise ValueError("unexpected reference or shadowing in this module")
        if x.get("op")=="call" and x["callee"]=={"op":"get","name":"operation"}:
            if x["args"][0]!={"op":"get","name":"draft"}:raise ValueError("non-static forwarded argument")
            return {**x,"args":fold(x["args"][1:])}
        v={k:fold(t) for k,t in x.items()}
        op=v.get("op")
        if op=="binary" and v["operator"]=="===" and all(v[k].get("op")=="literal" for k in ("left","right")):
            a,b=(v[k]["value"] for k in ("left","right"))
            if isinstance(a,str) and isinstance(b,str):return {"op":"literal","value":a==b}
        if op=="logical" and v["left"].get("op")=="literal" and type(v["left"]["value"]) is bool:
            if v["operator"]=="&&":return v["right"] if v["left"]["value"] else v["left"]
            if v["operator"]=="||":return v["left"] if v["left"]["value"] else v["right"]
        if op=="if" and v["test"].get("op")=="literal" and type(v["test"]["value"]) is bool:
            return (v["yes"] if v["test"]["value"] else v["no"]) or {"op":"block","body":[]}
        return v
    result=fold(tree)
    raw=render(result)
    if parse(raw)!=result or any(name in raw for name in DIALECTS):raise ValueError("dialect not fully specialized")
    return result


def same_case(r):
    return key([r["schema"],r["data"]])


def pairs(rows):
    by_key={}
    for r in rows:
        if r["draft"] not in DIALECTS:
            continue
        group=by_key.setdefault(same_case(r),{})
        previous=group.setdefault(r["draft"],r)
        if type(r["valid"]) is not bool or previous["valid"] is not r["valid"]:
            raise ValueError("inconsistent native verdict for identical schema, input and dialect")
    return {k:v for k,v in by_key.items() if set(v)==set(DIALECTS)}


def question(row,ir=None,draft=None):
    text=("Apply the supplied shared IR validator mentally. It exports validate(schema, instance). "
          "The supplied artifact determines the validation semantics. Return a JSON Boolean.\n"+reference()+"\n"+ir
          if ir else "Execute JSON Schema "+draft+" validation. Return a JSON Boolean.")
    return text+"\nSchema:\n"+canonical(row["schema"])+"\nInstance:\n"+canonical(row["data"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"runs/dialect-artifact-apply")
    parser.add_argument("--sample",action="store_true")
    parser.add_argument("--checkpoint",help="measure a specialist on the frozen gated-sampler protocol")
    args=parser.parse_args();out=args.out
    db=ROOT/"runs/operational-json-schema"
    raw=(db/"direct-ir/artifact.json").read_bytes()
    # The sampled guard had been chosen and persisted using only the public differential.
    source=json.loads(raw)["ir"]
    bank={d:specialization(source,d) for d in DIALECTS}
    handles={d:install(out,d,v,{"source":hashlib.sha256(raw).hexdigest(),"static_argument":d}) for d,v in bank.items()}
    save(out/"frozen.json",json.dumps(handles,indent=2))
    public=pairs(load(db/"direct-ir/public.jsonl"))
    blind=pairs(load(db/"cross-draft.private.jsonl")+load(db/"blind.private.jsonl"))
    if set(public)&set(blind):raise ValueError("same schema/input appears in train and dev")
    public_schemas={key(v[DIALECTS[0]]["schema"]) for v in public.values()}
    if public_schemas & {key(v[DIALECTS[0]]["schema"]) for v in blind.values()}:raise ValueError("cross-split schema reuse")
    pin=json.loads((db/"native.json").read_text())["pins"]["json-schema-suite"]
    prompts=[];targets={};rows=[];contrast={};controls={}
    for split,panel in [("train",public),("dev",blind)]:
        keys=sorted(panel)
        contrast[split]=[k for k in keys if panel[k]["draft7"]["valid"]!=panel[k]["2019-09"]["valid"]]
        for draft,ir in bank.items():
            r=[panel[k][draft] for k in keys]
            # Require both specialized artifact and original caller to agree with the two recorded upstream oracles.
            dynamic=[[c["schema"],c["data"]] for c in r]
            a=apply_arguments(ir,dynamic)
            b=apply_arguments(source,[[draft,*x] for x in dynamic])
            for c,x,y in zip(r,a,b,strict=True):
                if any(type(o.get("value")) is not bool or o["value"]!=c["valid"] for o in (x,y)):
                    raise ValueError("specialization changed native behavior")
            controls[split+"/"+draft]=len(keys)
            for k,c in zip(keys,r,strict=True):
                for arm in (["frozen"] if split=="train" else ["frozen","named-direct"]):
                    ident="/".join([k[:18],arm,draft]);target=canonical(c["valid"])
                    q=question(c,ir=render(ir) if arm=="frozen" else None,draft=draft)
                    if split=="train":
                        rows.append({"id":"dialect-apply/"+ident,"split":"train","track":"neural_dialect_apply","task_mode":"neural_interpreter_apply",
                            "oss_repo":pin["repo"],"oss_commit":pin["commit"],"oss_license":"MIT","native_case":c["id"],"encoded_interpreter_sha256":handles[draft]["sha256"],
                            "messages":[{"role":"user","content":q},{"role":"assistant","content":target}],
                            "verifier":{"kind":"neural_interpreter_apply","expected_json":target}})
                    else:
                        prompts.append((ident,q,64));targets[ident]=target
    save(out/"train.jsonl","".join(json.dumps(r)+"\n" for r in rows))
    report={"controls":controls,"public_pairs":len(public),"dev_pairs":len(blind),"contrasting_pairs":{k:len(v) for k,v in contrast.items()},
            "surfaces":{d:{"sha256":v["sha256"],"text_bytes":len(render(bank[d]).encode())} for d,v in handles.items()},
            "train_rows":len(rows),"scope":"schema validity fragment and previously inspected development pool"}
    save(out/"protocol.json",json.dumps(report,indent=2))
    if args.sample:
        gate=json.loads((ROOT/"runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_text())
        if not gate["passed"]:raise ValueError("checkpoint failed its gate")
        if args.checkpoint:
            gate={**gate,"checkpoint":args.checkpoint}
            out=out/("trained-"+key(args.checkpoint)[:16])
        ident=key([prompts,gate["checkpoint"],True,0.0])
        marker=out/"sampler-protocol"
        if marker.exists() and marker.read_text()!=ident:raise ValueError("changed prompts or checkpoint")
        save(marker,ident)
        file=out/"samples.private.jsonl";partial=out/"partial.private.jsonl"
        samples={r["job"]:r for p in (file,partial) if p.is_file() for r in load(p) if "text" in r}
        missing=[x for x in prompts if x[0] not in samples]
        if missing:
            save(file,"".join(json.dumps(r)+"\n" for r in samples.values()))
            samples.update(sample_jobs(gate,missing,partial,0.0,visible_channel=True))
        save(file,"".join(json.dumps(r)+"\n" for r in samples.values()))
        scores={};correct={}
        for job,q,_ in prompts:
            rec=samples[job];_,arm,draft=job.split("/")
            if rec["prompt_sha256"]!=hashlib.sha256(q.encode()).hexdigest():raise ValueError("mismatched prompt")
            try:
                obs=observation(rec.get("text","").encode())
                valid=rec.get("stop_reason")=="stop" and obs[0]=="bool"
            except ValueError:valid=False
            correct[job]=valid and obs==observation(targets[job].encode())
            s=scores.setdefault(arm,{"correct":0,"valid":0,"total":0,"prompt_tokens":0,"generated_tokens":0})
            s["correct"]+=correct[job];s["valid"]+=valid;s["total"]+=1
            s["prompt_tokens"]+=rec.get("prompt_tokens",0);s["generated_tokens"]+=rec.get("tokens",0)
        for arm,s in scores.items():
            s["both_right_on_different_outcomes"]=sum(all(correct["/".join([k[:18],arm,d])] for d in DIALECTS) for k in contrast["dev"])
        report.update(scores=scores,sampler=gate["checkpoint"],prompt_protocol=ident)
    save(out/"report.json",json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
