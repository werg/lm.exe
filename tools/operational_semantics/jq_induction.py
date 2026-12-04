"""Measure reconstruction of jq execution semantics from optional syntax, rules and witnessed executions."""
import argparse
import hashlib
import math
import json
from pathlib import Path
import re
import subprocess
import sys

from jq_packets import ROOT, key, save, stream_identity

HERE = Path(__file__).parent
sys.path.insert(0,str(ROOT/"tools/interpreter_encoder"))
from evaluate import sample_jobs

# This readable fragment selector sees program text only. General-stream training
# examples outside the induction fragment remain in the native execution corpus.
TOKEN = re.compile(r'\s+|\.[A-Za-z_][A-Za-z_0-9]*|"(?:\\.|[^"\\])*"|//|[.\[\](),|?]|-?\d+(?:\.\d+)?|empty\b|null\b|true\b|false\b')
def fragment(program):
    return ".." not in program and not re.search(r'\.\s*"',program) and ''.join(TOKEN.findall(program)) == program

def domain(case):
    # This interpreter API transports JS numbers and JSON literals. Record a
    # broader fixed-panel score as well, including inputs it cannot represent.
    def safe(raw):
        try:
            def binary64(number):
                value = float(number)
                if not math.isfinite(value):
                    raise ValueError("outside binary64 range")
                return value
            value = json.loads(raw,parse_int=binary64,parse_float=binary64)
            return stream_identity([json.dumps(value)]) == stream_identity([raw])
        except (OverflowError, ValueError):
            return False
    strings = re.findall(r'"(?:\\.|[^"\\])*"',case["program"])
    return all(safe(v) for v in case["input_values"]+strings)

def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def args(case):
    return [case["program"],[json.loads(v) for v in case["input_values"]]]

def replay(source, kind, cases):
    payload = {"format":kind,"source":source,"programs":[args(c) for c in cases]}
    observed = subprocess.run(["node",str(ROOT/"tools/interpreter_encoder/languages/apply.mjs")],
                              input=json.dumps(payload),text=True,capture_output=True,timeout=240)
    if observed.returncode:
        return None,[False]*len(cases), next((line[:240] for line in observed.stderr.splitlines() if line.startswith(("Error:", "SyntaxError:"))),"rejected")
    result = json.loads(observed.stdout)
    flags = []
    for case,actual in zip(cases,result["results"],strict=True):
        values = actual.get("value")
        flags.append(isinstance(values,list) and stream_identity([json.dumps(v,allow_nan=False) for v in values])==stream_identity(case["outputs"]))
    return result["artifact_digest"],flags,None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"runs/operational-jq")
    parser.add_argument("--out",type=Path,default=ROOT/"runs/jq-induction")
    parser.add_argument("--gate",type=Path,default=ROOT/"runs/eval-v17-tier3c-final-canary-gate/canary_gate.json")
    parser.add_argument("--visible-channel",action="store_true")
    parser.add_argument("--traces",type=Path,help="include a separately labeled public native transition arm")
    parser.add_argument("--sample",action="store_true")
    options=parser.parse_args()
    public,blind=([r for r in load(options.data/(s+"-observations.jsonl")) if fragment(r["program"])] for s in ("train","blind"))
    if not public or not blind or set(r["program_key"] for r in public)&set(r["program_key"] for r in blind):
        raise ValueError("empty or overlapping public/blind program panel")
    gbase=ROOT/"runs/language-grammars"
    info=next(r for r in load(gbase/"catalog.jsonl") if r["repo"]=="flurie/tree-sitter-jq")
    raw=(gbase/"blobs"/info["blobs"]["src/grammar.json"]).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=info["blobs"]["src/grammar.json"]: raise ValueError("corrupt grammar")
    rules=json.loads(raw)["rules"]
    grammar=json.dumps({n:rules[n] for n in ("query","_term","suffix","index")},separators=(",",":"))
    in_domain = [c for c in public if domain(c)]
    witnesses={}
    for c in in_domain:
        witnesses.setdefault(c["label"],[]).append(c)
    support=[case for group in witnesses.values() for case in group[:2]]
    examples=json.dumps([{"program":c["program"],"inputs":args(c)[1],"emissions":[json.loads(v) for v in c["outputs"]]} for c in support],separators=(",",":"))
    manual="\n".join(label+" — "+cs[0]["rule"].split("\n\n")[0] for label,cs in witnesses.items())
    regimes={"grammar":grammar, "examples":examples, "rules-examples":manual+"\n"+examples, "grammar-rules-examples":grammar+"\n"+manual+"\n"+examples}
    if options.traces:
        traces = {r["evidence"]:r for r in load(options.traces/"public-traces.jsonl")}
        chosen = []
        for candidate in support:
            trace = traces.get(candidate["evidence"])
            if trace and len(trace["steps"]) <= 48 and len(chosen)<8:
                chosen.append({k:trace[k] for k in ("program","input","steps")})
        if not chosen: raise ValueError("missing public native transitions")
        regimes["rules-examples-traces"]=manual+"\n"+examples+"\nNative VM transitions. Each emit appends a result.\n"+json.dumps(chosen,separators=(",",":"))
    contract=("Implement a jq stream interpreter. Export a function using module.exports. Arguments are a filter string "
              "and an array of JSON inputs; return the array of emissions in order. Cover identity, object and array "
              "indexing, iteration, pipes, comma, brackets, grouping, optional, alternative, empty and literals. "
              "The native probes are valid, terminating JSON filters in this bounded vocabulary. Return complete source. ")
    gate=json.loads(options.gate.read_text())
    if not gate["passed"]:raise ValueError("expected gated sampler")
    reference=(HERE/"stream.js").read_text()
    results, jobs, prompts, replay_rows = {}, [], {}, []
    kinds=("host-js","lm.pseudo/1")
    for kind in kinds:
        for regime,context in regimes.items():
            body=contract+("Use ordinary JavaScript. " if kind=="host-js" else
                           "Use the executable JavaScript-shaped lm.pseudo/1 subset. Use function declarations, arrays, regex, const and let, if, while, for-of, JS methods. ")+"\n"+context
            job=kind.replace("/","_")+"/"+regime
            prompts[job]=body
            jobs.append((job,body,6144))
    results["references"]={}
    for kind in kinds:
        digest,flags,error=replay(reference,kind,public+blind)
        results["references"][kind]={"artifact":digest,"error":error,"public":[sum(flags[:len(public)]),len(public)],
                                     "blind":[sum(flags[len(public):]),len(blind)],
                                     "public_failed":[c["label"] for c,f in zip(public,flags) if not f],
                                     "blind_failed":[c["label"] for c,f in zip(blind,flags[len(public):]) if not f]}
        results["references"][kind]["public_binary64_json_literals"]=[sum(f for c,f in zip(public,flags) if domain(c)),len(in_domain)]
        if all(f for c,f in zip(public,flags) if domain(c)):
            for regime in sorted(regimes.keys() - {"grammar"}):
                job=kind.replace("/","_")+"/"+regime
                replay_rows.append({"id":"jq-encode/"+job,"task_mode":"interpreter_encode","split":"train","lang":"jq",
                            "oss_repo":"jqlang/jq","oss_commit":public[0]["source"][1],"artifact_digest":digest,
                            "scope":"JSON literal / lossless binary64 fragment", "public_receipts":[c["evidence"] for c in in_domain],
                            "messages":[{"role":"user","content":prompts[job]},{"role":"assistant","content":reference}]})
    out=options.out
    save(out/"train.jsonl","".join(json.dumps(r)+"\n" for r in replay_rows))
    save(out/"encode-prompts.json",json.dumps(prompts))
    results.update({"visible_channel":options.visible_channel,"qualified_public":len(in_domain),"support_examples":len(support),"public":len(public),"blind":len(blind),"grammar":info["repo"],
                    "scored":"all ordered emissions, including zero vs null vs arrays","sampled":{}})
    if options.sample:
        path=out/"samples.private.jsonl"
        identity=key([jobs, gate["model"],gate["checkpoint"],0.05,options.visible_channel])
        marker=out/"sample.protocol"
        if marker.exists() and marker.read_text()!=identity:raise ValueError("sampling protocols differ")
        save(marker,identity)
        records={r["job"]:r for p in (path,out/"partial.private.jsonl") if p.exists() for r in load(p) if "text" in r}
        missing=[j for j in jobs if j[0] not in records]
        if missing:
            save(path,"".join(json.dumps(r)+"\n" for r in records.values()))
            records.update(sample_jobs(gate,missing,out/"partial.private.jsonl",0.05,visible_channel=options.visible_channel))
        save(path,"".join(json.dumps(r)+"\n" for r in records.values()))
        results["checkpoint"]=gate["checkpoint"]
        for job,record in records.items():
            kind=next(k for k in kinds if job.startswith(k.replace("/","_")+"/"))
            digest,flags,error=replay(record.get("text",""),kind,public+blind) if record.get("text") else (None,[False]*(len(public)+len(blind)),"no visible candidate")
            results["sampled"][job]={"artifact":digest,"error":error,"tokens":record.get("tokens"),"prompt_tokens":record["prompt_tokens"],
                    "public_passed":sum(flags[:len(public)]),"blind_passed":sum(flags[len(public):])}
            save(out/"report.json",json.dumps(results,indent=2))
    save(out/"report.json",json.dumps(results,indent=2))
    print(json.dumps(results),flush=True)

if __name__=="__main__":
    main()
