"""Freeze native table probes before evaluating composition against independent upstream text assertions."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PIN = "f1aacd88bcf434e3b218d7dcc955f843c652ad6d"
REPO = ROOT / "runs/transform-sources/liblouis"
OUT = ROOT / "runs/braille-semantics"
SAFE_NAME = re.compile(r"[A-Za-z0-9._+-]+\.(?:tbl|ctb|utb|dis|uti|cti)$")
OP = {"letter","lowercase","uppercase","digit","litdigit","space","sign","punctuation","math","always","word","largesign"}
GUIDE = ("Execute the frozen forward Braille table projection on the input. Its entries were observed by running "
         "the pinned liblouis table on tokens appearing in its source rules. At each position take the longest matching "
         "token, append its cell string unchanged and advance. The table below contains every matching entry plus distractors. "
         "Return the resulting Unicode string as JSON.\n")


def wire(x):
    return json.dumps(x, separators=(",", ":"), ensure_ascii=False, sort_keys=True)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=1024)
def source(path):
    return subprocess.check_output(["git","-C",str(REPO),"show",PIN+":"+path])


def names(value):
    if isinstance(value,dict):
        value=value.get("__assert-match")
    if not isinstance(value,str):
        return ()
    result=tuple(v.strip() for v in value.split(","))
    return result if all(SAFE_NAME.fullmatch(v) for v in result) else ()


def fixtures(path):
    raw=source(path).decode()
    before=raw.split("\ndisplay:",1)[0].split("\ntable:",1)[0]
    if not re.search(r"copying and distribution of this file",before,re.I) or "without royalty" not in before:
        return
    node=yaml.compose(raw,Loader=yaml.BaseLoader)
    if not isinstance(node,yaml.MappingNode):
        return
    def load(n):
        if isinstance(n, yaml.ScalarNode):
            return n.value
        if isinstance(n, yaml.MappingNode):
            return {k.value: load(v) for k,v in n.value}
        if isinstance(n, yaml.SequenceNode):
            return [load(v) for v in n.value]
        raise ValueError("unknown fixture field")
    display,tables,mode=(),(),"forward"
    for key,val in node.value:
        k=key.value
        if k=="display":
            display=names(load(val))
        elif k=="table":
            tables=names(load(val))
        elif k=="flags":
            opts=load(val)
            mode=opts.get("testmode","forward") if isinstance(opts,dict) and set(opts)<={"testmode"} else None
        elif k=="tests" and tables and display and mode in ("forward","bothDirections") and isinstance(val,yaml.SequenceNode):
            for case in val.value:
                if isinstance(case,yaml.SequenceNode) and len(case.value)==2 and all(isinstance(n,yaml.ScalarNode) for n in case.value):
                    text,expected=[n.value for n in case.value]
                    if (2<=len(text)<=72 and 1<=len(expected)<=120 and "\\" not in text
                        and all(c==" " or "\u2800"<=c<="\u28ff" for c in expected)
                        and len(text.strip())>=2 and len(set(text))>1):
                        yield display+tables, {"path":path,"line":case.start_mark.line+1,"text":text,"expected":expected}, before


def inventory(tables, all_files):
    visited=set()
    probes=set()
    def read(name):
        if name in visited or name not in all_files:
            return
        visited.add(name)
        for line in source("tables/"+name).decode("utf-8-sig",errors="replace").splitlines():
            parts=line.split()
            if len(parts)<2:
                continue
            if parts[0]=="include" and SAFE_NAME.fullmatch(parts[1]):
                read(parts[1])
            elif parts[0] in OP and len(parts)>=3:
                word=parts[1]
                if re.fullmatch(r"\\x[0-9A-Fa-f]{4}",word):
                    word=chr(int(word[2:],16))
                elif word==r"\s":
                    word=" "
                if 1<=len(word)<=7 and "\\" not in word and word.isprintable():
                    probes.add(word)
    for n in tables:
        read(n)
    # The lexical inventory depends only on source opcodes, never on a test's input or answer.
    return sorted(probes,key=lambda x:(len(x),sha(x.encode())))[:3200],sorted(visited)


def native(tables, inputs, tree):
    cmd=["bwrap","--unshare-all","--new-session","--die-with-parent","--clearenv","--setenv","LOUIS_TABLEPATH","/tables",
         "--ro-bind",str(tree),"/tables","--ro-bind","/usr/bin/python3","/usr/bin/python3",
         "--ro-bind","/usr/lib","/usr/lib","--ro-bind","/lib","/lib","--ro-bind","/lib64","/lib64",
         "--setenv","PYTHONDONTWRITEBYTECODE","1","--ro-bind",str(HERE/"worker.py"),"/worker.py","--tmpfs","/tmp",
         "--chdir","/tmp","/usr/bin/python3","-I","/worker.py"]
    p=subprocess.run(cmd,input=wire([{"tables":tables,"inputs":inputs}]).encode(),capture_output=True,timeout=30,check=True)
    obj=json.loads(p.stdout)
    if obj["liblouis"]!="3.36.0":
        raise ValueError("liblouis runtime changed")
    return obj["observations"][0]


def run_group(task):
    tables,rows,all_files,tree=task
    lexical,closure=inventory(tables,all_files)
    if not lexical:
        return [],{},Counter({"empty source inventory":1})
    probes=native(tables,lexical,tree)
    if probes is None:
        return [],{},Counter({"unavailable upstream table":1})
    dictionary={s:b for s,b in zip(lexical,probes,strict=True) if b and all(c==" " or "\u2800"<=c<="\u28ff" for c in b)}
    fingerprint=sha(wire(dictionary).encode())
    answers=native(tables,[r["text"] for r in rows],tree)
    if answers is None:
        return [],{},Counter({"unavailable upstream query table":1})
    keys=sorted(dictionary,key=lambda x:(-len(x),x))
    by_first=defaultdict(list)
    for s in keys:
        by_first[s[0]].append(s)
    passed=[]
    rejected=Counter()
    for r,answer in zip(rows,answers,strict=True):
        text=r["text"]
        if answer!=r["expected"]:
            rejected["native differs from fixture"]+=1
            continue
        if text in dictionary:
            rejected["query is a static probe"]+=1
            continue
        i=0
        parts=[]
        while i<len(text):
            word=next((k for k in by_first[text[i]] if text.startswith(k,i)),None)
            if word is None:
                break
            parts.append(word);i+=len(word)
        if i!=len(text) or len(parts)<2 or "".join(dictionary[s] for s in parts)!=answer:
            rejected["composition cannot reproduce contextual rules"]+=1
            continue
        # Exact relevance filtering. A dropped token cannot match at any position in this query.
        relevant={k for k in keys if k in text}
        extra=[k for k in lexical if k in dictionary and k not in relevant][:4]
        table={k:dictionary[k] for k in sorted(relevant.union(extra))}
        if len(set(table[s] for s in parts))<2 or len(wire(table).encode())>6000:
            rejected["constant or oversized projection"]+=1
            continue
        passed.append((r,table,fingerprint))
    return passed,{"tables":tables,"dictionary":fingerprint,"rule_files":closure,
                   "source_probe_count":len(lexical),"frozen_entries":len(dictionary)},rejected


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    tablepaths=subprocess.check_output(["git","-C",REPO,"ls-tree","-r","--name-only",PIN,"tables"],text=True).splitlines()
    all_files={n[7:] for n in tablepaths}
    testpaths=subprocess.check_output(["git","-C",REPO,"ls-tree","-r","--name-only",PIN,"tests/braille-specs"],text=True).splitlines()
    grouped=defaultdict(dict)
    headers={}
    skipped=Counter()
    for path in testpaths:
        if path.endswith(".yaml"):
            try:
                for t,r,header in fixtures(path):
                    grouped[t].setdefault((r["text"],r["expected"]),r)
                    headers[path]=header
            except (ValueError,yaml.YAMLError,UnicodeError) as exc:
                skipped[type(exc).__name__]+=1
    cohorts={"train":[],"dev":[]}
    hidden=[]
    receipts=[]
    applied=set()
    source_projects=Counter()
    with tempfile.TemporaryDirectory() as work:
        tree=Path(work)/"tables"
        # git archive uses the pinned tree, so locally installed rule tables cannot change the oracle.
        archive=subprocess.check_output(["git","-C",REPO,"archive",PIN,"tables"])
        import io,tarfile
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(work,filter="data")
        def collect_one(pair):
            t,observations=pair
            try:
                return t,run_group((t,list(observations.values()),all_files,tree))
            except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
                return t,([],{},Counter({"native worker: "+type(exc).__name__:1}))
        with ThreadPoolExecutor(max_workers=4) as pool:
            for t,(rows,receipt,reasons) in pool.map(collect_one,sorted(grouped.items())):
                skipped.update(reasons)
                if receipt:
                    receipt["upstream_eligible_queries"]=len(grouped[t])
                    receipt["qualified_queries"]=len(rows)
                    receipts.append(receipt)
                for r,table,digest in rows:
                    key=sha(wire([table,r["text"]]).encode())
                    if key in applied:
                        continue
                    applied.add(key)
                    # Hold an entire normalized script/rule family together across display variants.
                    family=t[-1].split(".")[0].split("-")[0].lower()
                    split="dev" if int(sha(family.encode())[:8],16)%8==0 else "train"
                    msgs=[{"role":"user","content":GUIDE+wire({"rules":table,"input":r["text"]})}]
                    answer=wire(r["expected"])
                    uid="braille-apply/"+key
                    row={"id":uid,"split":split,"language":"Liblouis tables","track":"native_braille_projection_apply",
                         "oss_repo":"liblouis/liblouis","oss_commit":PIN,"oss_license":"FSFAP",
                         "source_path":r["path"],"source_line":r["line"],"source_table":t[-1],"rule_family":family,
                         "frozen_dictionary_sha256":digest,"messages":msgs}
                    if split=="train":
                        msgs.append({"role":"assistant","content":answer,"train":True})
                        row["verifier"]={"kind":"neural_interpreter_apply","expected_json":answer}
                    else:
                        hidden.append({"id":uid,"expected_json":answer})
                    cohorts[split].append(row)
                    source_projects[family]+=1
    # Remove repeated upstream query/answer pairs across display or language variants.
    private={r["id"]:r["expected_json"] for r in hidden}
    def query_answer(row):
        request=json.loads(row["messages"][0]["content"].removeprefix(GUIDE))
        expected=private[row["id"]] if row["split"]=="dev" else row["verifier"]["expected_json"]
        return request["input"],expected
    held={query_answer(r) for r in cohorts["dev"]}
    held_artifacts={r["frozen_dictionary_sha256"] for r in cohorts["dev"]}
    before=len(cohorts["train"])
    cohorts["train"]=[r for r in cohorts["train"] if query_answer(r) not in held and r["frozen_dictionary_sha256"] not in held_artifacts]
    skipped["overlap with reserved observation or dictionary"]=before-len(cohorts["train"])
    source_projects=Counter(r["rule_family"] for rs in cohorts.values() for r in rs)
    exports={}
    for name,rows in {**cohorts,"private-dev":hidden}.items():
        raw="".join(wire(r)+"\n" for r in sorted(rows,key=lambda x:x["id"])).encode()
        tmp=OUT/(name+".tmp");tmp.write_bytes(raw);tmp.replace(OUT/(name+".jsonl"))
        exports[name]=sha(raw)
    notices={r["source_path"]:headers[r["source_path"]] for rs in cohorts.values() for r in rs}
    (HERE/"fixture-notices.json.gz").write_bytes(gzip.compress(wire(notices).encode(),mtime=0))
    report={"revision":PIN,"native_liblouis":"3.36.0","rows":{s:len(r) for s,r in cohorts.items()},
            "represented_table_families":dict(source_projects),"tables":receipts,"exclusions":dict(skipped),"exports":exports}
    (OUT/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["rows"],len(source_projects),len(receipts),skipped)


if __name__=="__main__":
    main()
