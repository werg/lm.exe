"""Build jq semantic evidence from its manual and a different implementation's conformance suite."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"training"), str(ROOT/"tools/transform_curriculum"), str(ROOT/"tools/universal_ir")]
from wave51 import git_blob
from receipts import key, digest_file, read, write
from tinker_multimodal.semantic_json import observation
from tinker_multimodal.transform_cli import invoke

JQ = ("jqlang/jq", "2b0e51cfb1cc8b6608c0caf4aab299944317a99f")
PEER = ("itchyny/gojq", "3cd8942ffc971b0f1392fbb891f83126922bf271")
MANUAL = "docs/content/manual/v1.8/manual.yml"
TESTS = "cli/test.yaml"


def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as pending:
        pending.write(text)
    Path(pending.name).replace(path)


def source(cache, project, path):
    repo, rev = project
    return git_blob(cache, "https://github.com/" + repo + ".git", rev, path)


def filter_key(program):
    # Ignore token spacing and line comments outside strings. Preserve token
    # boundaries (e.g. identifiers) and every byte of quoted strings.
    return key(re.findall(r'"(?:\\.|[^"\\])*"|[a-zA-Z0-9_]+|//=?|\|=|\.\.|\S',
                          re.sub(r'("(?:\\.|[^"\\])*")|#[^\n]*',lambda m:m[1] or " ",program)))


def json_stream(text):
    decoder = json.JSONDecoder()
    values = []
    remaining = text.lstrip()
    while remaining:
        _, end = decoder.raw_decode(remaining)
        raw = remaining[:end]
        observation(raw.encode())  # duplicate fields and non-finite numbers are ineligible
        values.append(raw)
        remaining = remaining[end:].lstrip()
    return values


def stream_identity(values):
    return [observation(v.encode()) for v in values]


def candidates(manual, suite):
    for section in manual["sections"]:
        for entry in section.get("entries", []):
            for i, example in enumerate(entry.get("examples", [])):
                if not all(k in example for k in ("program", "input", "output")):
                    continue
                yield {"split":"train", "label":entry["title"], "topic":section["title"],
                       "rule":entry["body"].strip(), "program":example["program"], "input":example["input"],
                       "outputs": example["output"], "source":[*JQ,MANUAL,entry["title"],i]}
    for i, case in enumerate(suite):
        args = case.get("args") or []
        if (len(args) not in (1, 2) or (len(args)==2 and args[0]!="-c")
                or not isinstance(args[-1],str) or args[-1].startswith("-") or case.get("exit_code",0)!=0
                or not isinstance(case.get("input"),str) or "expected" not in case):
            continue
        try:
            values = json_stream(case["expected"])
        except (ValueError,TypeError):
            continue
        yield {"split":"blind", "label":case["name"], "topic":"gojq conformance",
               "program":args[-1], "input":case["input"], "outputs":values, "source":[*PEER,TESTS,i]}


def observe(binary, program, stdin):
    mounts = ["--ro-bind",str(binary),"/bin/engine","--ro-bind","/lib","/lib","--ro-bind","/lib64","/lib64",
              "--dev","/dev","--tmpfs","/tmp"]
    status, stdout, stderr, _ = invoke(mounts,["/bin/engine","-c","--",program],cwd="/tmp",stdin=stdin.encode(),
                                      seconds=3, memory_mb=1792)
    if status or stderr:
        raise ValueError(f"{binary.name} status {status}, stderr {stderr[:120]!r}")
    return json_stream(stdout.decode())


def qualify(case, binaries, protocol, out):
    if len(case["program"])>2000 or len(case["input"])>8192 or len(str(case["outputs"]))>8192:
        raise ValueError("outside bounded text contract")
    inputs = json_stream(case["input"])
    expected = case["outputs"]
    gold = stream_identity(expected)
    identity = key([protocol,case])
    receipt = out/"receipts"/(identity+".json")
    result = read(receipt,identity,lambda r: stream_identity(r["observed"]))
    if result is None:
        runs = [observe(exe,case["program"],case["input"]) for exe in binaries]
        if any(stream_identity(values)!=gold for values in runs):
            raise ValueError("native stream differs from upstream expectation")
        result = {"observed":runs[0], "runtime_stream_sha256":[key(values) for values in runs]}
        write(receipt,identity,result)
    return {**case,"input_values":inputs,"outputs":result["observed"],"evidence":identity,"program_key":filter_key(case["program"])}


def row(case, rule=None):
    query = "Execute the jq filter on the JSON input stream. Return a JSON array containing all emissions in order. An empty stream is []."
    if rule:
        query += "\nOperational rule from the jq manual:\n" + rule
    query += "\nFilter:\n"+case["program"]+"\nInput stream:\n"+case["input"]
    return {"id":"jq-"+case["evidence"][:20],"split":case["split"],"track":"operational_apply",
            "oss_repo":case["source"][0],"oss_commit":case["source"][1], "provenance":case["source"],"native_receipt":case["evidence"],
            "messages":[{"role":"user","content":query}]+([{"role":"assistant","content":"["+ ",".join(case["outputs"])+"]"}]
                        if case["split"]=="train" else [])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"runs/operational-jq")
    parser.add_argument("--gojq",type=Path,required=True,help="gojq built at the Wave 52 pin")
    parser.add_argument("--peer-source",type=Path,default=ROOT/"runs/transform-sources/gojq")
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    binaries = [Path(shutil.which("jq")).resolve(),args.gojq.resolve(strict=True)]
    build_info = subprocess.check_output(["go","version","-m",str(binaries[1])]).decode()
    if "vcs.revision="+PEER[1] not in build_info or "vcs.modified=false" not in build_info:
        raise ValueError("gojq lacks immutable build provenance")
    manual_cache = ROOT/"runs/transform-sources/jq"
    manual = yaml.safe_load(source(manual_cache,JQ,MANUAL))
    suite = yaml.safe_load(source(args.peer_source,PEER,TESTS))
    for repo,project,notice,cache in (("jq",JQ,"COPYING",manual_cache),("gojq",PEER,"LICENSE",args.peer_source)):
        save(args.out/"sources"/(repo+".LICENSE"),source(cache,project,notice).decode())
    grammar = source(manual_cache,JQ,"src/parser.y")
    save(args.out/"sources"/"parser.y",grammar.decode())
    versions = {str(b.name):{"version": subprocess.check_output([b,"--version"]).decode().strip(),"sha256":digest_file(b)} for b in binaries}
    dependencies = [digest_file(p) for p in (Path(__file__), ROOT/"training/tinker_multimodal/transform_cli.py",
                    ROOT/"training/tinker_multimodal/semantic_json.py",Path("/lib/x86_64-linux-gnu/libjq.so.1"),
                    Path("/lib/x86_64-linux-gnu/libonig.so.5"))]
    protocol = key([versions,dependencies,build_info])
    work = list(candidates(manual,suite))
    # Hold out the peer repository and exclude its queries if their filter is already public.
    public_filters = {filter_key(c["program"]) for c in work if c["split"]=="train"}
    seen = set()
    jobs, excluded = [], []
    for case in work:
        program = filter_key(case["program"])
        sample = key([program,case["input"]])
        if (case["split"]=="blind" and program in public_filters) or sample in seen:
            continue
        seen.add(sample)
        jobs.append(case)
    def process(case):
        try:
            return qualify(case,binaries,protocol,args.out),None
        except (OSError,ValueError,TypeError,subprocess.SubprocessError) as error:
            return None,{"source":case["source"],"error":str(error)}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        verified = []
        for record,error in pool.map(process,jobs):
            if error: excluded.append(error)
            else: verified.append(record)
    by_split = {s:[c for c in verified if c["split"]==s] for s in ("train","blind")}
    for split,cases in by_split.items():
        save(args.out/(split+".jsonl"),"".join(json.dumps(row(c))+"\n" for c in cases))
        save(args.out/(split+"-observations.jsonl"),"".join(json.dumps(c)+"\n" for c in cases))
    # The encoder gets a public rules-and-witness packet. Limit per-rule context while
    # retaining the full rule and all public observed examples in the evidence bank.
    bank = {}
    for c in by_split["train"]:
        entry = bank.setdefault(c["label"],{"rule":c["rule"],"topic":c["topic"],"source":c["source"][:4],"examples":[]})
        entry["examples"].append({k:c[k] for k in ("program","input","outputs","evidence")})
    save(args.out/"public-semantics.json",json.dumps(bank,indent=2))
    report = {"runtimes":versions,"sources":{"public":JQ,"blind":PEER},"grammar_sha256":hashlib.sha256(grammar).hexdigest(),
              "native_examples":{s:len(c) for s,c in by_split.items()},"manual_rules":len(bank),
              "public_topics":dict(Counter(c["topic"] for c in by_split["train"])),
              "behaviors":{s:{"empty_stream":sum(not c["outputs"] for c in cs),"null_value":sum(c["outputs"]==["null"] for c in cs),
                                "multiple_emissions":sum(len(c["outputs"])>1 for c in cs)} for s,cs in by_split.items()},
              "qualified_scope":"successful JSON input/output stream semantics; caught errors can appear as values",
              "excluded":excluded,"protocol":protocol}
    save(args.out/"report.json",json.dumps(report,indent=2))
    print(report["native_examples"],"manual rules",len(bank),"excluded",len(excluded),flush=True)
    return int(not all(by_split.values()))


if __name__=="__main__":
    raise SystemExit(main())
