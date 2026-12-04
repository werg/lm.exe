"""Qualify reproducible operational differences on pinned jq programs across jq and gojq."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import yaml

from jq_packets import ROOT, JQ, PEER, MANUAL, TESTS, source, candidates, key, save, json_stream, stream_identity, digest_file, filter_key
from tinker_multimodal.transform_cli import invoke


def native(binary,case):
    mounts=["--ro-bind",str(binary),"/bin/engine","--ro-bind","/lib","/lib","--ro-bind","/lib64","/lib64",
            "--tmpfs","/tmp","--dev","/dev"]
    status, stdout, stderr, _=invoke(mounts,["/bin/engine","-c","--",case["program"]],cwd="/tmp",stdin=case["input"].encode(),
                                     seconds=3,memory_mb=1792)
    if status not in (0,3,5) or max(len(stdout),len(stderr))>8192:raise ValueError("outside bounded JSON filter ABI")
    return {"status":status,"outputs":json_stream(stdout.decode()),"diagnostic":stderr.decode()}


def same(a,b):
    return a["status"]==b["status"] and stream_identity(a["outputs"])==stream_identity(b["outputs"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"runs/operational-jq")
    parser.add_argument("--out",type=Path,default=ROOT/"runs/jq-dialects")
    parser.add_argument("--gojq",type=Path,required=True)
    parser.add_argument("--peer-source",type=Path,default=ROOT/"runs/transform-sources/gojq")
    options=parser.parse_args()
    base=json.loads((options.data/"report.json").read_text())
    bins=[Path(shutil.which("jq")).resolve(),options.gojq.resolve()]
    for path in bins:
        if digest_file(path)!=base["runtimes"][path.name]["sha256"]:raise ValueError("native binary lineage mismatch")
    manual=yaml.safe_load(source(ROOT/"runs/transform-sources/jq",JQ,MANUAL))
    tests=yaml.safe_load(source(options.peer_source,PEER,TESTS))
    rejected={key(r["source"]) for r in base["excluded"]}
    cases=[c for c in candidates(manual,tests) if key(c["source"]) in rejected]
    rows={"train":[],"blind":[]};proof={};excluded={}
    def one(case):
        try:
            a,b=(native(path,case) for path in bins)
            if same(a,b):raise ValueError("native status and JSON stream agree")
            origin=a if case["split"]=="train" else b
            if origin["status"]!=0 or stream_identity(case["outputs"])!=stream_identity(origin["outputs"]):
                raise ValueError("upstream fixture expectation differs on its own implementation")
            if [a,b]!=[native(path,case) for path in bins]:raise ValueError("unstable native repeat")
            return [a,b],None
        except (ValueError,OSError,subprocess.SubprocessError) as error:return [],str(error)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for c,(results,error) in zip(cases,pool.map(one,cases),strict=True):
            ident="jq-delta-"+key(c["source"])[:18]
            if error:excluded[ident]=error;continue
            outputs=dict(zip(("jq","gojq"),results,strict=True))
            proof[ident]={"source":c["source"],"split":c["split"],"program":c["program"],"input":c["input"],"observations":outputs}
            def answer(v):
                return '{"status":'+str(v["status"])+',"emissions":['+','.join(v["outputs"])+']}'
            gold="{"+",".join(json.dumps(name)+":"+answer(v) for name,v in outputs.items())+"}"
            prompt=("Run the same jq filter under jq-1.8.1 and the pinned gojq. Predict each exit status and ordered JSON emissions. "
                    'Return {"jq":{"status":N,"emissions":[...]},"gojq":{"status":N,"emissions":[...]}}.\nFilter:\n'+
                    c["program"]+"\nInput:\n"+c["input"])
            rows[c["split"]].append({"id":ident,"split":c["split"],"track":"dialect_execution",
                "oss_repo":c["source"][0],"oss_commit":c["source"][1],"source":c["source"],"program_sha":filter_key(c["program"]),
                "messages":[{"role":"user","content":prompt}]+([{"role":"assistant","content":gold}] if c["split"]=="train" else [])})
    for s,records in rows.items():save(options.out/(s+".jsonl"),"".join(json.dumps(r)+"\n" for r in records))
    save(options.out/"observations.private.json",json.dumps(proof,indent=2))
    report={"runtimes":base["runtimes"],"counts":{k:len(v) for k,v in rows.items()},
            "phase_pairs":dict(Counter(str(tuple(x["status"] for x in r["observations"].values())) for r in proof.values())),
            "qualified":{i:key(r) for i,r in proof.items()},"exclusions":excluded}
    save(options.out/"report.json",json.dumps(report,indent=2))
    print(report["counts"],report["phase_pairs"],flush=True)
    return int(not all(rows.values()))

if __name__=="__main__":
    raise SystemExit(main())
