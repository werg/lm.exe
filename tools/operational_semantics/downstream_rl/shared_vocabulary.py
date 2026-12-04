"""Generate paired producer and executor SFT/OPSD examples from observed public OSS scenarios."""
import hashlib
import json
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor

from paired import ROOT, execute, run, sha
from tinker_multimodal.pseudo_text import render
from tinker_multimodal.pseudo_notation import module_document, module_reference
from tinker_js.likelihood_opsd_rl import build_privileged_hint_text

HERE=Path(__file__).resolve().parent
OUT=ROOT/"runs/shared-vocabulary"
NEW="9c6478a85899a9318547a6e9514b0403166d8c5c"
DEP="a853a4aedc63c69fcdc62b77643d75b0d162a098"
REPOS=["universal-ir-package-routes-v2","lm-pseudo-parsers-routes","universal-ir-package-expansion",
       "ir-bulk-packages/merged","ir-bulk-packages/debian/merged"]


def wire(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)


def git(repo,rev,name):
    return subprocess.check_output(["git","-C",str(ROOT/"runs/collection-deps"/repo),"show",rev+":"+name]).decode()


def package_rows():
    for src in REPOS:
        with (ROOT/"runs"/src/"train.jsonl").open() as file:
            for line in file:
                row=json.loads(line)
                v=row["verifier"]
                if v["target_contract"]["run_interface"].get("exports")!=["commonjs"]:
                    continue
                names=row.get("source_files",[])
                files={p:v["workspace_files"][p] for p in names if p in v["workspace_files"] and p.endswith((".js",".cjs"))}
                if len(files)!=len(names) or not files:
                    continue
                entry=v["target_contract"]["entry"].removesuffix(".ir.json")
                yield row,files,files,entry,v["public_cases"][0]


def versions():
    # Use a literal authored by the newer upstream release. Its expected output applies only to that release.
    origin="test/write-file-sync.test.js"
    tests=git("jsonfile-6",NEW,origin)
    calls=["const file = path.join(TEST_DIR, 'somefile2.json')","const obj = { name: 'jp' }","jf.writeFileSync(file, obj, { finalEOL: false })"]
    if ("\n".join("      "+v for v in calls) not in tests or
        "assert.strictEqual(rawData[rawData.length - 1], '}')" not in tests):
        raise ValueError("pinned upstream observation changed")
    fx={"id":"upstream-finalEOL-false","calls":[{"method":"writeFileSync","args":["somefile2.json",{"name":"jp"},{"finalEOL":False}]}]}
    older=next((r,f,e) for r,f,s,e,c in package_rows() if r["id"]=="package-to-ir-jsonfile")
    old,files,entry=older
    old_source=files[entry]
    newer={"jsonfile/index.js":git("jsonfile-6",NEW,"index.js"),"jsonfile/utils.js":git("jsonfile-6",NEW,"utils.js"),
           "universalify/index.js":git("universalify-2",DEP,"index.js")}
    def extract(code,signature):
        # The two pinned top-level declarations close with an unindented brace.
        idx=code.index("function "+signature+" (")
        return code[idx:code.index("\n}",idx)+2]
    fixture_ref={"repo":"jprichardson/node-jsonfile","commit":NEW,"license":"MIT","path":origin}
    for release,source,pin,dependency in [("5.0.0",files,old["oss_commit"],old["provenance"]["universalify"]),
            ("6.1.0",newer,NEW,{"repository":"RyanZim/universalify","revision":DEP,"license":"MIT"})]:
        # Only the synchronous write route is projected. Execute the full original package independently.
        projected="const _fs = require('fs');\n"+extract(source.get("jsonfile/utils.js",source[entry]),"stringify") + "\n"+extract(source[entry],"writeFileSync")+"\nmodule.exports={writeFileSync};"
        r={**old,"id":"jsonfile-sync-"+release,"oss_commit":pin,"provenance":{"fixture":fixture_ref,"dependency":dependency}}
        native,_=execute("native",source,entry,fx)
        data=native["world"][0]["text"]
        if json.loads(data)!={"name":"jp"} or data.endswith("\n")!=(release=="5.0.0"):
            raise ValueError("source version failed discriminating native assertion")
        yield r,source,{entry:projected},entry,{"fixture":fx,"observable":native}


def prepare(item):
    row,sources,projection,entry,case=item
    fx=case["fixture"]
    ir={name:run("compile",source=code,compactData=True) for name,code in projection.items()}
    student={name:module_document(module) for name,module in ir.items()}
    native,_=execute("native",sources,entry,fx)
    repeat,_=execute("native",sources,entry,fx)
    trace=[]
    vm,_=execute("pseudo",ir,entry,fx,trace=trace)
    if not (native==repeat==case["observable"]==vm) or not trace:
        raise ValueError("native, upstream, and VM disagree or control trace missing")
    if len(wire(student).encode())>130000:
        raise ValueError("large positional target requires interactive route")
    hint="Shared IR VM counters sampled after each exported call, in order (cumulative).\n"
    hint+="\n".join(f"{i+1}. modules={','.join(t['modules'])}; function calls={t['calls']}; branches taken={t['taken']}, skipped={t['skipped']}; catches={t['caught']}" for i,t in enumerate(trace))
    common={k:row[k] for k in ("oss_repo","oss_commit","oss_license","split","language")}
    if "provenance" in row:
        common["provenance"]=row["provenance"]
    cohort=row["id"]+"/"+fx["id"]
    common.update(passed=True,native_corpus_id=cohort,native_output_sha256=sha(native),artifact_sha256=sha(ir),mechanistic_trace=hint)
    interface=fx if "id" not in fx else {k:v for k,v in fx.items() if k!="id"}
    upstream_text="\n".join(name+"\n"+source for name,source in sorted(projection.items()))
    if len(upstream_text)>95000:
        raise ValueError("source requires repository navigation")
    build=("Translate the following CommonJS modules to the executable shared lm.pseudo/1 positional notation. "
           "Return one JSON object mapping module paths to complete module documents. Keep exported behavior and effects for new inputs. "
           "Encode each required module.\n"+module_reference(compact_data=True)+"\nEntry: "+entry+"\n"+upstream_text)
    apply=("Execute the following frozen lm.pseudo/1 CommonJS package in a fresh filesystem (root mode 448, umask 022). "
           "Calls, including callbacks and promises, resolve in their given order. Report JSON with ordered calls "
           '(each {"return":value} or {"error":details}), final world entries (relative path, type, decimal mode and text or base64), '
           'and root_mode. Use {"$undefined":true} for undefined.\nEntry: '+entry+"\n"+
           "\n".join(name+"\n"+render(module) for name,module in sorted(ir.items()))+"\nInitial world and calls: "+wire(interface))
    rows=[]
    for role,prompt,answer in [("encoder",build,wire(student)),("executor",apply,wire(native))]:
        record={**common,"id":"shared-vocabulary/"+role+"/"+cohort,"track":role+"_sft_opsd",
                "messages":[{"role":"user","content":prompt},{"role":"assistant","content":answer,"train":True}]}
        if role=="executor":
            record["verifier"]={"kind":"neural_package_apply","expected_json":answer}
        # Encoder output is a reference for SFT and on-policy likelihood; outcome RL uses repo_transform_cli.
        if hint in prompt or "<mechanistic_trace>" not in build_privileged_hint_text(row=record,messages=record["messages"],turn_msg_index=1):
            raise ValueError("privileged teacher/student view separation failed")
        rows.append(record)
    return rows


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    items=[*package_rows(),*versions()]
    seen=set()
    picks=[]
    for item in items:
        ident=sha([item[2],item[3],item[4]["fixture"]])
        if ident not in seen:
            picks.append(item);seen.add(ident)
    def attempt(item):
        try:return prepare(item),None
        except (ValueError,TypeError,KeyError,RuntimeError,subprocess.SubprocessError) as e:
            return None,{"id":item[0]["id"],"error":str(e)[:250]}
    outputs={"encoder":[],"executor":[]}
    errors=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for result,err in pool.map(attempt,picks):
            if err:
                errors.append(err);continue
            for role,row in zip(outputs,result,strict=True):
                outputs[role].append(row)
    checks={}
    for role,rows in outputs.items():
        raw="".join(wire(r)+"\n" for r in rows).encode()
        tmp=OUT/(role+".tmp");tmp.write_bytes(raw);tmp.replace(OUT/(role+".jsonl"))
        checks[role]=hashlib.sha256(raw).hexdigest()
    pair=[r for r in outputs["executor"] if "jsonfile-sync-" in r["id"]]
    if len(pair)!=2 or pair[0]["native_output_sha256"]==pair[1]["native_output_sha256"]:
        raise ValueError("missing natural changed-behavior release pair: "+str(errors[-2:]))
    report={"exports":checks,"rows":{r:len(s) for r,s in outputs.items()},"attempted":len(picks),
            "root_projects":len({r["oss_repo"].lower().removeprefix("https://github.com/") for r in outputs["encoder"]}),
            "distinct_native_outcomes":len({r["native_output_sha256"] for r in outputs["executor"]}),
            "release_pair":[{"id":r["id"],"artifact":r["artifact_sha256"],"outcome":r["native_output_sha256"]} for r in pair],
            "omissions":errors}
    (OUT/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["rows"],report["root_projects"],report["omissions"],flush=True)


if __name__=="__main__":
    main()
