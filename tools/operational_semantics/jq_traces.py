"""Expose real input-to-emission and backtracking observations from public jq interpreter runs."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil

from jq_packets import ROOT, digest_file, key, read, save, stream_identity, write
from tinker_multimodal.transform_cli import invoke

TRACE_LINE = re.compile(r'^([0-9]{4,}) ([A-Z][A-Z_0-9]*)([^\t]*)\t(.*)$')
DEBUG_PART = re.compile(r'"(?:\\.|[^"\\])*"| \([0-9]+\)')


def transitions(raw):
    steps, outputs = [], []
    for line in raw.splitlines():
        match = TRACE_LINE.fullmatch(line)
        if match:
            addr, opcode, operand, stack = match.groups()
            rewind = stack.endswith("\t<backtracking>")
            if rewind:
                stack = stack.removesuffix("\t<backtracking>")
            # jq appends memory reference counts after values. Preserve quoted
            # application data byte-for-byte, even if a string contains a count.
            stack = DEBUG_PART.sub(lambda m: m[0] if m[0][0]=='"' else "",stack)
            steps.append({"pc":int(addr),"op":opcode,"operand":operand.strip(),"stack":stack,
                          "backtrack":rewind})
        elif (binding := re.fullmatch(r"V([0-9]+) = (.*)",line)):
            stack_value = DEBUG_PART.sub(lambda m: m[0] if m[0][0]=='"' else "",binding[2])
            steps.append({"slot":int(binding[1]),"value":stack_value})
        else:
            json.loads(line)
            outputs.append(line)
            steps.append({"emit":line})
    return steps,outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"runs/operational-jq")
    parser.add_argument("--out",type=Path,default=ROOT/"runs/operational-jq-traces")
    options=parser.parse_args()
    rows=[json.loads(line) for line in (options.data/"train-observations.jsonl").open()]
    report=json.loads((options.data/"report.json").read_text())
    jq=Path(shutil.which("jq")).resolve(strict=True)
    if digest_file(jq)!=report["runtimes"]["jq"]["sha256"]:raise ValueError("jq binary changed since qualification")
    protocol=key([report["protocol"],digest_file(Path(__file__))])
    def process(case):
        try:
            if case["split"]!="train":raise ValueError("trace bank is public-only")
            identity=key([protocol,case["evidence"]])
            dest=options.out/"receipts"/(identity+".json")
            cached=read(dest,identity,lambda r: stream_identity(r["emissions"]))
            if cached:return cached,None
            code,stdout,stderr,_=invoke(["--ro-bind",str(jq),"/engine","--ro-bind","/lib","/lib","--ro-bind","/lib64","/lib64",
                    "--dev","/dev","--tmpfs","/tmp"],["/engine","--debug-trace","-c","--",case["program"]],
                    cwd="/tmp",stdin=case["input"].encode(),seconds=3)
            if code or stderr:raise ValueError("debug run failed")
            steps,emissions=transitions(stdout.decode())
            if not steps or stream_identity(emissions)!=stream_identity(case["outputs"]):raise ValueError("instrumentation changes emissions")
            if not any("op" in step for step in steps):raise ValueError("no native transitions")
            result={"program":case["program"],"input":case["input"],"label":case["label"],"operational_rule":case["rule"],
                    "evidence":case["evidence"],"source":case["source"],"emissions":emissions,"steps":steps}
            write(dest,identity,result)
            return result,None
        except (ValueError,OSError) as exc:
            return None,{"case":case["evidence"],"error":str(exc)}
    qualified,failures=[],[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for record,error in pool.map(process,rows):
            if error:failures.append(error)
            else:qualified.append(record)
    save(options.out/"public-traces.jsonl","".join(json.dumps(r)+"\n" for r in qualified))
    ops=Counter(step["op"] for r in qualified for step in r["steps"] if "op" in step)
    summary={"protocol":protocol,"traces":len(qualified),"rules":len({r["label"] for r in qualified}),
             "native_transitions":sum(ops.values()),"opcode_counts":dict(ops),
             "backtracks":sum(s.get("backtrack",False) for r in qualified for s in r["steps"]),"exclusions":failures}
    save(options.out/"report.json",json.dumps(summary,indent=2))
    print(len(qualified),summary["native_transitions"],summary["backtracks"],len(failures),flush=True)
    return int(not qualified)

if __name__=="__main__":
    raise SystemExit(main())
