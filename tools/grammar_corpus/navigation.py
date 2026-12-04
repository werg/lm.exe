"""Qualify bounded navigation episodes against jq on actual pinned grammar specifications."""
import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

import networkx as nx
from acquire import ROOT, atomic
from tinker_multimodal.grammar_env import KIND, symbols
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env


def adapt(record, inputs, out, split):
    blob = record["blobs"]["src/grammar.json"]
    raw = (inputs/"blobs"/blob).read_bytes()
    if hashlib.sha256(raw).hexdigest() != blob:
        raise ValueError("grammar digest mismatch")
    grammar = json.loads(raw)
    rules = grammar["rules"]
    # Independent recursive jq traversal guards the Python reader before any
    # reference actions are produced. Do not retain duplicate symbol sets.
    cmd = ["jq","-c",'.rules | map_values([.. | objects | select(.type == "SYMBOL") | .name] | unique)']
    reference = json.loads(subprocess.check_output(cmd,input=raw,timeout=60))
    candidates = []
    for name in sorted(rules):
        refs = symbols(rules[name])
        if refs != reference[name]:
            raise ValueError("native jq disagrees with structural lookup")
        size = len(json.dumps(rules[name],ensure_ascii=False).encode())
        if 2 <= len(refs) <= 24 and size <= 18000:
            candidates.append((size,name,refs))
    if not candidates:
        return [],[]
    cases = sorted(candidates)
    chosen = []
    for pos in (0,len(cases)//2,len(cases)-1):
        if not any(case[2] == cases[pos][2] for case in chosen):
            chosen.append(cases[pos])
    archive = out/"sources"/(blob+".tar.gz")
    if not archive.is_file():
        archive.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=archive.parent,delete=False) as pending:
            with tarfile.open(fileobj=pending,mode="w:gz") as tar:
                for key,digest in record["blobs"].items():
                    data = (inputs/"blobs"/digest).read_bytes()
                    if hashlib.sha256(data).hexdigest()!=digest:
                        raise ValueError("upstream notice or grammar changed")
                    member = tarfile.TarInfo(key)
                    member.size = len(data)
                    tar.addfile(member,io.BytesIO(data))
        Path(pending.name).replace(archive)
    rows, replays = [], []
    for _, name, refs in chosen:
        ident = "grammar-"+blob[:16]+"-"+hashlib.sha256(name.encode()).hexdigest()[:12]
        row = {"id":ident,"schema":"grammar-navigation/v1","track":"inspect_language_specification","language":grammar["name"],
               "split":split, "oss_repo":record["repo"],"oss_commit":record["commit"],"source_sha256":blob,
               "notice":record["notice"],"notice_sha256":record["blobs"][record["notice"]],
               "prompt":f"In the pinned {grammar['name']} grammar, which distinct named SYMBOL nodes occur anywhere "
                        f"inside the definition of {name!r}? Return their names sorted as a JSON array.",
               "verifier":{"kind":KIND,"repo_archive_path":str(archive.resolve()),"expected":refs}}
        with create_interactive_env(row,max_turns=20) as env:
            request = {"path":"src/grammar.json","mode":"symbol","name":name,"maxBytes":2000}
            pieces = []
            while True:
                obs = env.step(format_tool_call("repo.read",request)).tool_result
                if not obs["ok"]:
                    raise ValueError(obs["error"])
                pieces.append(obs["content"])
                if not obs.get("truncated"):
                    break
                request["cursor"] = obs["nextCursor"]
            if symbols(json.loads("".join(pieces))) != refs or not env.step(json.dumps(refs)).passed:
                raise ValueError("bounded model-facing read did not reproduce native jq")
            if split=="train":
                replays.append({"id":ident+"-ref","task_id":ident,"split":split,"passed":True,
                    "source":"upstream_grammar_navigation","oss_repo":record["repo"],"oss_commit":record["commit"],
                    "notice_sha256":row["notice_sha256"],"messages":env.messages})
        rows.append(row)
    return rows,replays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"runs/language-grammars")
    parser.add_argument("--out",type=Path,default=ROOT/"runs/grammar-navigation")
    args = parser.parse_args()
    records = [json.loads(l) for l in (args.data/"catalog.jsonl").read_text().splitlines()]
    graph = nx.Graph()
    selected = {}
    for r in records:
        digest = r["blobs"].get("src/grammar.json")
        if digest:
            selected.setdefault(digest,r)
            for label in [r["repo"], "name:"+r["grammar_name"], *("name:"+a for a in r["aliases"])]:
                graph.add_edge("sha:"+digest,label)
    # Keep forks, shared contents, language aliases and same-repo subgrammars in
    # the same split. Development measures grammar navigation, not execution.
    assignments = {}
    for family in nx.connected_components(graph):
        stable = "\n".join(sorted(label for label in family if not label.startswith("sha:")))
        split = "dev" if int(hashlib.sha256(stable.encode()).hexdigest()[:8],16)%10==0 else "train"
        assignments.update({key[4:]:split for key in family if key.startswith("sha:")})
    outputs, traces, errors = defaultdict(list), [], {}
    for blob, record in selected.items():
        try:
            rows, demonstrations = adapt(record,args.data,args.out,assignments[blob])
            outputs[assignments[blob]].extend(rows)
            traces.extend(demonstrations)
        except (ValueError, KeyError, RuntimeError, OSError, subprocess.SubprocessError) as error:
            errors[record["repo"]+"/"+record["subpath"]] = str(error)
    for split,rows in [*outputs.items(),("reference-train",traces)]:
        atomic(args.out/(split+".jsonl"),"".join(json.dumps(r)+"\n" for r in rows))
    audit = {"unique_inputs":len(selected),"rows":{s:len(rows) for s,rows in outputs.items()},"failures":errors}
    atomic(args.out/"audit.json",json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2),flush=True)
    return int(not traces or not outputs["dev"] or bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
