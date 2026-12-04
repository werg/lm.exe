"""Measure native -> generated shared IR -> independent neural Apply on a filesystem workload."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"tools/transform_curriculum"))
from agent_teacher import sample_turn,save,sha
from teacher import visible_prefix
from tinker_js.spec_to_exec import _read_tinker_api_key
from tinker_multimodal.downstream_package import composed_reward,verify_downstream
from tinker_multimodal.pseudo_package import execute
from tinker_multimodal.pseudo_runner import run
from tinker_multimodal.pseudo_text import render

CASES=("callback-and-promise","append-and-overwrite")
ENTRY="jsonfile/index.js"
FIRST="function stringify (obj, options) {"
NEXT="function writeFileWithCallback"


def encode(sources,body):
    entry=sources[ENTRY]
    before,rest=entry.split(FIRST)
    _,after=rest.split(NEXT)
    generated={**sources,ENTRY:before+FIRST+"\n"+body+"\n}\n\n"+NEXT+after}
    return {name:run("compile",source=data) for name,data in generated.items()}


def application(ir,fixture):
    # The fixture identifier is bookkeeping. It sometimes describes the intended outcome.
    inputs={k:v for k,v in fixture.items() if k!="id"}
    return ("Execute the complete supplied lm.pseudo/1 package on these ordered calls. Begin in a fresh "
            "filesystem with root mode 448 (0700), umask 022. A callback or promise is awaited. Return only "
            'a JSON object {"calls":[{"return":...} or {"error":{"name":...,"message":...}}],'
            '"world":[{"path":...,"type":"file","text":...,"mode":...}],"root_mode":448}. '
            'Use {"$undefined":true} for an undefined return. Include all final files and directories, '
            "including initial files that still exist. Paths are relative, and modes are decimal. "
            "Report exact file contents, including newlines.\nEntry: "+ENTRY+"\n"+
            "\n".join(name+"\n"+render(module) for name,module in sorted(ir.items()))+
            "\nInitial world and calls: "+json.dumps(inputs,ensure_ascii=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    opt=parser.parse_args()
    out=opt.out
    out.mkdir(parents=True,exist_ok=True)
    import tinker
    from tinker_cookbook import model_info,renderers,tokenizer_utils
    gate=json.loads((ROOT/"runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_bytes())
    if not gate["passed"]:
        raise ValueError("unqualified executor baseline")
    model=gate["model"]
    row=next(r for line in (ROOT/"runs/universal-ir-package-routes-v2/train.jsonl").read_text().splitlines()
             if (r:=json.loads(line))["id"]=="package-to-ir-jsonfile")
    sources={name:row["verifier"]["workspace_files"][name] for name in row["source_files"]}
    protocol={"row_sha256":sha(row),"producer_model":model,"executor_model":gate["checkpoint"],
              "private_training_fixture_ids":CASES,"pipeline":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    manifest=out/"protocol.json"
    if manifest.exists() and json.loads(manifest.read_bytes())!=json.loads(json.dumps(protocol)):
        raise ValueError("protocol changed; use a new directory")
    save(manifest,protocol)
    credential=_read_tinker_api_key()
    if not credential:
        raise ValueError("missing sampling credential")
    os.environ["TINKER_API_KEY"]=credential
    renderer=renderers.get_renderer(model_info.get_recommended_renderer_name(model),tokenizer_utils.get_tokenizer(model))
    prefix=visible_prefix(renderer,0.0)
    service=tinker.ServiceClient()
    def sample(name,client,text,tokens):
        prompt=renderer.build_generation_prompt([{"role":"user","content":text}],effort=0.0)
        if prefix:
            prompt=tinker.ModelInput.from_ints(prompt.to_ints()+prefix)
        if prompt.length+tokens>=65536:
            raise ValueError("artifact and response exceed model context")
        cache=out/(name+".json")
        if cache.exists():
            result=json.loads(cache.read_bytes())
            if sha(prompt.to_ints())!=result["prompt_sha256"]:
                raise ValueError("stale candidate")
        else:
            result=sample_turn(client,renderer,prompt,tokens,prefix,17)
            result.pop("thinking",None);save(cache,result)
        if result["stop_reason"] in ("max_tokens","length","max_length"):
            return ""
        return result["visible"]
    producer=service.create_sampling_client(base_model=model).result(timeout=90)
    entry=sources[ENTRY]
    body=entry.split(FIRST)[1].split(NEXT)[0].rsplit("}",1)[0].strip()
    prompt=("Rewrite this OSS jsonfile formatting component for the shared IR's JS-shaped frontend. "
            "Simplify its implementation while preserving behavior and all bytes written by callers. "
            "Output only a JSON object with one field body containing executable statements for the existing "
            "function's body. Its two arguments are obj and options. Do not include an enclosing function.\n"+FIRST+"\n"+body+"\n}")
    proposed=sample("producer",producer,prompt,800)
    try:
        generated=json.loads(proposed)["body"]
        if not isinstance(generated,str) or not generated.strip():
            raise ValueError("no function body")
        candidate=encode(sources,generated)
    except (ValueError,TypeError,KeyError,RuntimeError) as exc:
        save(out/"report.json",{"producer_compiled":False,"reason":str(exc)[:240],"score":0})
        return
    save(out/"frozen-ir.json",candidate)
    candidate_hash=sha(candidate)
    public=row["verifier"]["public_cases"][0]
    private={c["fixture"]["id"]:c for c in row["verifier"]["private_cases"]}
    wrong=encode(sources,'return JSON.stringify(obj);')
    # The two arms have separate model sessions and budgets. The executor receives neither native answers nor source.
    executor=service.create_sampling_client(model_path=gate["checkpoint"]).result(timeout=90)
    reports=[]
    for arm,ir,case in [("candidate",candidate,private[c]) for c in CASES]+[("wrong_ir",wrong,private[CASES[0]])]:
        fixture=case["fixture"]
        native,_=execute("native",sources,ENTRY,fixture)
        repeated,_=execute("native",sources,ENTRY,fixture)
        if native!=repeated or native!=case["observable"]:
            raise ValueError("native reference drift")
        observed,_=execute("pseudo",ir,ENTRY,fixture)
        text=application(ir,fixture)
        answer=sample(arm+"-"+fixture["id"],executor,text,800)
        reports.append({"arm":arm,"fixture":fixture["id"],"artifact_sha256":sha(ir),
                        "native_sha256":sha(native),"ir_observation_sha256":sha(observed),"prediction_sha256":sha(answer),
                        **composed_reward(native,observed,answer)})
    if reports[-1]["machine_matches_native"]:
        raise ValueError("wrong IR was not discriminating on the chosen filesystem workload")
    # Only public training observations can become fresh single-turn executor examples.
    native,_=execute("native",sources,ENTRY,public["fixture"])
    vm,_=execute("pseudo",candidate,ENTRY,public["fixture"])
    if vm==native==public["observable"] and all(r["machine_matches_native"] for r in reports if r["arm"]=="candidate"):
        answer=json.dumps(native,ensure_ascii=False)
        supervised={k:row[k] for k in ("oss_repo","oss_commit","oss_license","split","language")}
        supervised.update(id="teacher-ir/jsonfile/public-world/"+candidate_hash[:16],track="execute_generated_ir_world",
                          artifact_sha256=candidate_hash,teacher=model,
                          messages=[{"role":"user","content":application(candidate,public["fixture"])},
                                    {"role":"assistant","content":answer,"train":True}],
                          verifier={"kind":"neural_package_apply","expected_json":answer})
        if not verify_downstream(supervised,answer)["passed"]:
            raise ValueError("public teacher target failed its own grader")
        save(out/"public-train.jsonl",supervised)
    save(out/"report.json",{"row_id":row["id"],"source_sha256":sha(sources),"candidate_sha256":candidate_hash,
                            "producer_compiled":True,"producer_component":"stringify","executor":gate["checkpoint"],
                            "public_training_rows":int((out/"public-train.jsonl").exists()),"observations":reports})
    print([(r["arm"],r["fixture"],r["machine_matches_native"],r["executor_matches_native"],r["score"]) for r in reports],flush=True)


if __name__=="__main__":
    main()
