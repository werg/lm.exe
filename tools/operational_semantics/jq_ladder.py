"""Fade semantics, precedence parsing and lexical support from an executable jq interpreter."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from jq_active import make
from jq_induction import ROOT,HERE,load,domain,fragment,replay
from jq_packets import save, key, digest_file, read, write
from tinker_multimodal.interpreter_parts import assemble
from tinker_multimodal.repo_artifact import checkout
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env

# Track increasing scope along two independent axes before composing them.
RUNGS={
    "stream-operation":("combine",),
    "projection-operation":("read","field"),
    "precedence":("alternative","comma","pipe"),
    "semantic-operations":("combine","read","field"),
    "parser":("suffix","term","alternative","comma","pipe"),
    "parser-and-semantics":("suffix","term","alternative","comma","pipe","combine","read","field"),
    "whole-interpreter":(),
}
CONTRACTS={
    "combine":"Execute comma, pipe and fallback across ordered emission streams. Its child functions take one input and return an array.",
    "read":"Implement jq indexing on nulls, objects and arrays; return a value or throw on incompatible types.",
    "field":"Return a filter applying field lookup and supporting the optional suffix.",
    "alternative":"Parse fallback at the tightest of the three binary precedence levels and return an executable filter.",
    "comma":"Parse comma streams between fallback and pipe precedence.",
    "pipe":"Parse pipe at the outermost binary precedence and return an executable filter.",
    "suffix":"Parse chained lookups, iteration and optional suffixes on the given filter.",
    "term":"Parse identity, field shorthand, grouping, array construction, empty and scalar literals.",
}


def mask(source,spans,names):
    scaffold="";cursor=0;slots={};answers={}
    for name in sorted(names,key=lambda n:spans[n][0]):
        start,end=spans[name]
        scaffold+=source[cursor:start]
        marker="/* hole "+name+" */"
        slots[name]=[len(scaffold),len(scaffold)+len(marker)]
        scaffold+=marker
        answers[name]=source[start:end]
        cursor=end
    scaffold+=source[cursor:]
    if slots and assemble(scaffold,slots,answers)!=source:raise ValueError("scaffold reconstruction differs")
    return scaffold,slots,answers


def check_rows(rows,flags):
    return [{"arguments":[r["program"],[json.loads(s) for s in r["input_values"]]],
             "expected_array":"["+",".join(r["outputs"])+"]","receipt":r["evidence"],"affected":not correct}
            for r,correct in zip(rows,flags,strict=True)]


def problem(name,kind,split,source,scaffold,slots,target,support,query,flags,binary,store):
    support_keys={r["program_key"] for r in support}
    if support_keys & {r["program_key"] for r in query}:raise ValueError("support and query programs overlap")
    ident="jq-fade-"+kind.split("/")[0]+"-"+name+"-"+split
    row=make(ident,split,kind,support,query,binary)
    v=row["verifier"]
    v["public_checks"]=check_rows(support,[flags[r["evidence"]] for r in support])
    v["query"]=check_rows(query,[flags[r["evidence"]] for r in query])
    v["reconstruction"]={"rung":name,"slots":slots}
    v["workspace_files"]["examples.json"]=json.dumps([{"filter":c["arguments"][0],"inputs":c["arguments"][1],
                                              "emissions_json":c["expected_array"]} for c in v["public_checks"]])
    if slots:v["workspace_files"]["scaffold.js"]=scaffold
    row.update(track="reconstruct_interpreter",rung=name,query_runtime="jq",renderer_format=kind)
    row["prompt"]+=" Public examples are in examples.json. "+' '.join(CONTRACTS[n] for n in slots)
    solution=json.dumps(target) if slots else source
    with tempfile.TemporaryDirectory() as tmp,create_interactive_env(row,max_turns=12,repo_store=store,artifact_dir=Path(tmp)) as env:
        def tool(n,a):
            r=env.step(format_tool_call(n,a)).tool_result
            if not r["ok"]:raise ValueError(r["error"])
            return r
        for path in (["scaffold.js"] if slots else [])+["examples.json"]:
            req={"path":path,"mode":"file","maxBytes":3200};parts=[]
            while True:
                obs=tool("repo.read",req);parts.append(obs["content"])
                if not obs.get("truncated"):break
                req["cursor"]=obs["nextCursor"]
            if "".join(parts)!=v["workspace_files"][path]:raise ValueError("incomplete context")
        grade=tool("repo.run_test",{"candidate":target if slots else source})
        if not grade["passed"]:raise ValueError(str(grade))
        result=env.step(solution)
        if not result.passed:raise ValueError(str(result.metrics))
        messages=env.messages
    demonstration={"id":ident+"-verified","task_id":ident,"split":split,"passed":True,"oss_repo":row["oss_repo"],
                   "oss_commit":row["oss_commit"],"artifact":result.metrics["artifact"],"messages":messages,
                   "source":"native_verified_interpreter_reconstruction","rung":name}
    info={"rung":name,"format":kind,"split":split,"answer_bytes":len(solution.encode()),"supplied_source_bytes":len(scaffold.encode()) if slots else 0,
          "hidden":len(query),"affected_hidden":result.metrics["affected_cases"],"artifact":result.metrics["artifact"]["artifact_id"]}
    return row,demonstration,info


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"runs/operational-jq")
    parser.add_argument("--out",type=Path,default=ROOT/"runs/jq-interpreter-ladder")
    opts=parser.parse_args()
    public,blind=([r for r in load(opts.data/(s+"-observations.jsonl")) if fragment(r["program"]) and domain(r)]
                 for s in ("train","blind"))
    version=json.loads((opts.data/"report.json").read_text())["runtimes"]["jq"]["sha256"]
    source=(HERE/"stream.js").read_text()
    deps=[Path(__file__),HERE/"function_spans.mjs",HERE/"jq_active.py",HERE/"jq_induction.py",
          ROOT/"tools/interpreter_encoder/languages/apply.mjs",ROOT/"tools/interpreter_encoder/apply.mjs",
          ROOT/"training/tinker_multimodal/language_probe_env.py",ROOT/"training/tinker_multimodal/interpreter_parts.py",
          ROOT/"training/tinker_multimodal/large_repo_env.py",ROOT/"training/tinker_multimodal/semantic_json.py",
          ROOT/"tools/interpreter_encoder/worker.mjs",ROOT/"tools/lm_pseudo/core.mjs",
          ROOT/"node_modules/acorn/dist/acorn.mjs",Path("/usr/bin/node"),Path("/usr/bin/bwrap")]
    protocol=key([source, version, public, blind, [digest_file(p) for p in deps]])
    spans=json.loads(subprocess.check_output(["node",str(HERE/"function_spans.mjs")],input=source.encode()))
    # Select the interior training holdout by immutable source-program identity.
    keys=sorted({c["program_key"] for c in public});inner=set(keys[::3])
    base=[c for c in public if c["program_key"] not in inner]
    training=[c for c in public if c["program_key"] in inner]
    pools={"train":[],"dev":[],"reference-train":[]};receipts={};failures={}
    for rung,names in RUNGS.items():
        scaffold,slots,target=mask(source,spans,names)
        broken=assemble(scaffold,slots,{n:"throw new Error('incomplete interpreter')" for n in names}) if names else "module.exports = () => { throw new Error('missing interpreter'); }"
        combined=public+blind
        mask_key=key([protocol,broken])
        mask_path=opts.out/"verified"/(mask_key+".json")
        unchanged=read(mask_path,mask_key,lambda _:None)
        if unchanged is None:
            try:
                artifact,unchanged,error=replay(broken,"host-js",combined)
                if not artifact:raise ValueError("component reachability control failed to build: "+str(error))
            except (ValueError,OSError,subprocess.SubprocessError) as error:
                failures[rung+"/reachability"]=str(error)
                continue
            write(mask_path,mask_key,unchanged)
        flags={r["evidence"]:ok for r,ok in zip(combined,unchanged,strict=True)}
        for kind in ("host-js","lm.pseudo/1"):
            for split,support,query in (("train",base,training),("dev",public,blind)):
                try:
                    store=opts.out/"artifacts"
                    identity=key([protocol,rung,kind,split])
                    entry=opts.out/"verified"/(identity+".json")
                    def valid(cached):
                        with checkout(store,cached[2]["artifact"]):pass
                    cached=read(entry,identity,valid)
                    if cached is None:
                        row,demonstration,info=problem(rung,kind,split,source,scaffold,slots,target,support,query,flags,version,store)
                        write(entry,identity,[row,demonstration if split=="train" else None,info])
                    else:
                        row,demonstration,info=cached
                    pools[split].append(row);receipts[row["id"]]=info
                    if split=="train":pools["reference-train"].append(demonstration)
                    for file,record in (("row",row),("metrics",info)):
                        save(opts.out/"rows"/row["id"]/(file+".json"),json.dumps(record))
                    print(row["id"],info["affected_hidden"],"/",info["hidden"],flush=True)
                except (ValueError,TypeError,RuntimeError,OSError,subprocess.SubprocessError) as error:
                    failures[(rung+"/"+kind+"/"+split)]=str(error)
    for n,rows in pools.items():save(opts.out/(n+".jsonl"),"".join(json.dumps(r)+"\n" for r in rows))
    save(opts.out/"audit.json",json.dumps({"qualified":receipts,"failures":failures},indent=2))
    print(failures,flush=True)
    return int(bool(failures))

if __name__=="__main__":
    raise SystemExit(main())
