"""Hold the parser fixed and test induction of the jq stream semantics exercised by native queries."""
import argparse
import hashlib
import json
from pathlib import Path
from jq_induction import ROOT, HERE, load, replay, fragment, domain, sample_jobs
from jq_packets import key, save

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"runs/operational-jq")
    parser.add_argument("--out",type=Path,default=ROOT/"runs/jq-kernel")
    parser.add_argument("--sample",action="store_true")
    opt=parser.parse_args()
    gate=json.loads((ROOT/"runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_text())
    if not gate["passed"]:raise ValueError("gate did not pass")
    src=(HERE/"stream.js").read_text()
    left,rest=src.split("/*SEMANTICS*/"); _,right=rest.split("/*END_SEMANTICS*/")
    # Keep only queries reaching a binary stream operator. A replacement callback
    # that always throws must be distinguishable for every admitted case.
    public,blind=([r for r in load(opt.data/(s+"-observations.jsonl")) if fragment(r["program"]) and domain(r)]
                 for s in ("train","blind"))
    error="function () {throw new Error('missing semantic clause')}"
    _, reached, _=replay(left+error+right,"host-js",public+blind)
    chosen=[c for c,passes in zip(public+blind,reached,strict=True) if not passes]
    public=[c for c in chosen if c["split"]=="train"];blind=[c for c in chosen if c["split"]=="blind"]
    if not public or not blind:raise ValueError("no demonstrated operator dependency")
    witnesses=[r for r in public if r["label"].startswith(("Comma:","Pipe:","Alternative operator:"))]
    rules="\n".join(dict.fromkeys(r["rule"].split("\n\n")[0] for r in witnesses))
    examples=json.dumps([{"filter":r["program"],"input":r["input"],"output_stream":r["outputs"]} for r in witnesses])
    traces={r["evidence"]:r for r in load(ROOT/"runs/operational-jq-traces/public-traces.jsonl")}
    transitions=[{"filter":r["program"],"trace":traces[r["evidence"]]["steps"]} for r in witnesses
                 if r["evidence"] in traces and len(traces[r["evidence"]]["steps"])<=24][:4]
    contexts={"interface":"", "witnesses":examples,"rules-witnesses":rules+"\n"+examples,
              "rules-witnesses-traces":rules+"\n"+examples+"\n"+json.dumps(transitions)}
    contract=("A jq interpreter's parser and primitive evaluator are provided. Implement its remaining operation as "
              "a single JavaScript function expression, function(op,left,right,input). The op is '|', ',' or '//'. "
              "left and right are already executable filters, each taking one JSON value and returning an array of emissions. "
              "Your function must return an array of emissions. Use ordinary JavaScript functions, arrays and their methods. "
              "Do not call jq. Return only the function expression, with no trailing semicolon.")
    jobs=[(k,contract+"\n"+v+"\nNow write the function expression for the three operational rules.",2048) for k,v in contexts.items()]
    combined=public+blind
    report={"public":len(public),"blind":len(blind),"query_scope":"operator reached, lossless JSON values",
            "support":[r["evidence"] for r in witnesses],"reference":{},"sampled":{}}
    for kind in ("host-js","lm.pseudo/1"):
        digest,flags,reason=replay(src,kind,combined)
        if not all(flags):raise ValueError(f"{kind} reference failed: {reason}")
        report["reference"][kind]={"passed":len(flags),"digest":digest}
    if opt.sample:
        out=opt.out;path=out/"samples.private.jsonl";partial=out/"partial.private.jsonl"
        proto=key([jobs,gate["checkpoint"],0.0,True,hashlib.sha256(src.encode()).hexdigest()])
        marker=out/"sample.protocol"
        if marker.exists() and marker.read_text()!=proto:raise ValueError("sampling protocols differ")
        save(marker,proto)
        records={r["job"]:r for p in (path,partial) if p.is_file() for r in load(p) if "text" in r}
        missing=[j for j in jobs if j[0] not in records]
        if missing:
            save(path,"".join(json.dumps(r)+"\n" for r in records.values()))
            records.update(sample_jobs(gate,missing,partial,0.0,visible_channel=True))
        save(path,"".join(json.dumps(r)+"\n" for r in records.values()))
        report["checkpoint"]=gate["checkpoint"]
        replays=[]
        public_ids=[c["evidence"] for c in public]
        for job,record in records.items():
            body=record.get("text","").strip().removesuffix(";")
            report["sampled"][job]={}
            for kind in ("host-js","lm.pseudo/1"):
                digest,flags,reason=replay(left+"("+body+")"+right,kind,combined) if body else (None,[False]*len(combined),"missing answer")
                report["sampled"][job][kind]={"artifact":digest,"error":reason,"public":sum(flags[:len(public)]),
                                              "blind":sum(flags[len(public):]),"tokens":record.get("tokens")}
            public_perfect=all(arm["public"]==len(public) for arm in report["sampled"][job].values())
            if public_perfect and record.get("stop_reason")=="stop" and record["tokens"]<record["max_tokens"]:
                prompt=next(text for name,text,_ in jobs if name==job)
                replays.append({"id":"jq-kernel/"+job,"task_mode":"induce_operational_semantics","split":"train","lang":"jq",
                    "passed":True,"oss_repo":public[0]["source"][0],"oss_commit":public[0]["source"][1],
                    "source":"gated_teacher_public_native_verification","public_receipts":public_ids,
                    "teacher":gate["checkpoint"],"parser_sha256":hashlib.sha256(src.encode()).hexdigest(),
                    "messages":[{"role":"user","content":prompt},{"role":"assistant","content":body}]})
            save(out/"report.json",json.dumps(report,indent=2))
        save(out/"reference-train.jsonl","".join(json.dumps(r)+"\n" for r in replays))
    save(opt.out/"report.json",json.dumps(report,indent=2))
    return 0
if __name__=="__main__":
    raise SystemExit(main())
