"""Qualify active induction episodes using real public jq probes and sealed native query outputs."""
import argparse
import json
from pathlib import Path
import tempfile

from jq_induction import ROOT, HERE, load, fragment, domain, args as arguments
from jq_packets import save, key
from tinker_multimodal.language_probe_env import KIND
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env


def make(row_id,split,kind,support,query,binary):
    if not query or not support or {r["program_key"] for r in support} & {r["program_key"] for r in query}:
        raise ValueError("public probes and sealed queries must use distinct filters")
    first = support[0]
    public = [{"program":r["program"],"input":r["input"]} for r in support]
    rules = {r["label"]:r["rule"].split("\n\n")[0] for r in support}
    files = {"rules.txt":"\n\n".join(f"{title}\n{text}" for title,text in rules.items()),
             "programs.json":json.dumps([r["program"] for r in public]),"inputs.json":json.dumps([r["input"] for r in public])}
    return {"id":row_id,"split":split,"language":"jq","track":"active_interpreter_encode",
        "oss_repo":first["source"][0],"oss_commit":first["source"][1],"oss_license":"see upstream COPYING",
        "sealed_query_projects":sorted({r["source"][0] for r in query}),
        "prompt":"Infer a jq interpreter from the public packet and native probes. Export a "+kind+
            " function via module.exports. It takes (filter, inputs) and returns all emissions in order. "
            "Support identity, chained fields, arrays, indices, iteration, pipes, comma, optional, alternative, empty and JSON literals. "
            "Use JavaScript-shaped source for the shared IR. Input numbers in this fragment are losslessly representable.",
        "verifier":{"kind":KIND,"public":public,"workspace_files":files,"jq_sha256":binary,"probe_budget":4,"interpreter_format":kind,
            "query":[{"arguments":arguments(r),"expected_array":"["+",".join(r["outputs"])+"]","receipt":r["evidence"]} for r in query]}}


def verify(row,store,source):
    with tempfile.TemporaryDirectory() as tmp, create_interactive_env(row,repo_store=store,artifact_dir=Path(tmp),max_turns=10) as env:
        def tool(name,arguments):
            r=env.step(format_tool_call(name,arguments)).tool_result
            if not r["ok"]:raise ValueError(r["error"])
            return r
        for path in ["programs.json","inputs.json"]:
            tool("repo.read",{"path":path,"mode":"file"})
        p=row["verifier"]["public"]
        for i,j in [(0,0),(1,0),(1,1)]:
            if i>=len(p):break
            tool("repo.run_test",{"program":i,"input":j})
        if any(c["receipt"] in str(env.messages) for c in row["verifier"]["query"]):
            raise ValueError("sealed receipts leaked to student")
        result=env.step(source)
        if not result.passed:raise ValueError(str(result.metrics))
        return result.metrics,env.messages


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"runs/operational-jq")
    parser.add_argument("--out",type=Path,default=ROOT/"runs/jq-active")
    opts=parser.parse_args()
    train,blind=([r for r in load(opts.data/(s+"-observations.jsonl")) if fragment(r["program"]) and domain(r)]
                 for s in ("train","blind"))
    binary=json.loads((opts.data/"report.json").read_text())["runtimes"]["jq"]["sha256"]
    source=(HERE/"stream.js").read_text()
    partitions={}
    for r in train:partitions.setdefault(r["program_key"],[]).append(r)
    keys=sorted(partitions)
    rows,replays,evidence,failures={"train":[],"dev":[]},[],{},{}
    for fmt in ("host-js","lm.pseudo/1"):
        for split,fold in (("train",0),("train",1),("train",2),("dev",0)):
            name=f"active-jq-{fmt.split('/')[0]}-{split}-{fold}"
            selected=keys[fold::3] if split=="train" else []
            query=[r for k in selected for r in partitions[k]] if selected else blind
            support=[partitions[k][0] for k in keys if k not in selected]
            try:
                row=make(name,split,fmt,support,query,binary)
                metrics,messages=verify(row,opts.out/"artifacts",source)
                rows[split].append(row)
                evidence[name]={"matched":metrics["matched"],"query_programs":metrics["query_programs"],
                                "artifact":metrics["artifact"],"support_filters":len(support)}
                if split=="train":
                    replays.append({"id":name+"-ref","split":split,"task_id":name,"passed":True,
                                    "oss_repo":row["oss_repo"],"oss_commit":row["oss_commit"],"artifact":metrics["artifact"],
                                    "messages":messages,"source":"native_verified_active_induction"})
                print(name,metrics["matched"],"/",metrics["query_programs"],flush=True)
            except (ValueError,OSError,RuntimeError) as error:
                failures[name]=str(error)
    for name,data in [*rows.items(),("reference-train",replays)]:
        save(opts.out/(name+".jsonl"),"".join(json.dumps(r)+"\n" for r in data))
    save(opts.out/"audit.json",json.dumps({"qualified":evidence,"failures":failures},indent=2))
    print(failures,flush=True)
    return int(bool(failures))

if __name__=="__main__":
    raise SystemExit(main())
