"""Sample a teacher on an upstream interpreter scaffold; freeze after public feedback, then grade once."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agent_teacher import sample_turn, save, sha
from teacher import visible_prefix
from tinker_js.spec_to_exec import _read_tinker_api_key
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env


def public_packet(row):
    files=row["verifier"]["workspace_files"]
    sections=[row["prompt"],"Fill the missing bodies in scaffold.js. Replace only the /* hole NAME */ comment inside each function. The name, signature and enclosing braces already exist in scaffold.js. A body string starts with statements such as if or return. An enclosing function expression here is invalid. Return just a JSON object mapping slot names to those body strings, without fences."]
    for name in ("rules.txt","examples.json","scaffold.js"):
        sections.append(name+"\n"+files[name])
    return [{"role":"user","content":"\n\n".join(sections)}]


def collect(row, out, model, renderer, sampler, attempts, token_cap, prefix):
    if row["split"]!="train" or row["verifier"]["kind"]!="native_language_probe_encode":
        raise ValueError("the component teacher requires a training interpreter-encoding task")
    record=out/"result.json"
    ident={"teacher":model,"row_sha256":sha(row),"attempts":attempts,"token_cap":token_cap,
           "collector":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"prefix":prefix}
    out.mkdir(parents=True,exist_ok=True)
    identity=out/"protocol.json"
    if identity.is_file() and json.loads(identity.read_bytes())!=ident:
        raise ValueError("changed teacher protocol; use a different output directory")
    save(identity, ident)
    if record.is_file():
        return json.loads(record.read_bytes())
    # Sole inputs to model generation are public support material, its own answers and public test feedback.
    public=public_packet(row)
    transcript=list(public)
    history=[]
    frozen=out/"frozen.json"
    with create_interactive_env(row,max_turns=attempts+3,artifact_dir=out/"session",repo_store=out/"artifacts") as env:
        for index in range(attempts):
            import tinker
            prompt=renderer.build_generation_prompt(transcript,effort=0.0)
            if prefix:
                prompt=tinker.ModelInput.from_ints(prompt.to_ints()+prefix)
            if prompt.length+token_cap>=65536:
                raise ValueError("packet exceeds teacher context")
            path=out/f"turn-{index}.json"
            if path.exists():
                sample=json.loads(path.read_bytes())
                if sha(prompt.to_ints())!=sample["prompt_sha256"]:
                    raise ValueError("cached response belongs to a different public prompt")
            else:
                sample=sample_turn(sampler,renderer,prompt,token_cap,prefix,17+index)
                # Retain visible proposals and receipts only.
                sample.pop("thinking",None)
                save(path,sample)
            text=sample["visible"]
            passed=False
            feedback="Return a complete JSON object of function body strings."
            if sample["stop_reason"] not in ("length","max_tokens","max_length") and text:
                try:
                    candidate=json.loads(text)
                    if not isinstance(candidate,dict) or not all(isinstance(v,str) for v in candidate.values()):
                        raise ValueError("expected string-valued object")
                    if any(v.strip().startswith(("function(", "function (", "function "+k+"(")) for k,v in candidate.items()):
                        raise ValueError("You supplied an entire function. Remove its function signature and outer braces; retain its statements.")
                    observed=env.step(format_tool_call("repo.run_test",{"candidate":text})).tool_result
                    passed=observed.get("passed") is True
                    feedback=json.dumps(observed,ensure_ascii=False)
                except (ValueError,TypeError) as exc:
                    feedback=str(exc)[:300]
            history.append({"attempt":index+1,"public_passed":passed,"generated_tokens":sample["tokens"],
                            "prompt_tokens":sample["prompt_tokens"]})
            transcript.append({"role":"assistant","content":text})
            if passed:
                artifact={"candidate":text,"teacher":model,"row_id":row["id"]}
                if frozen.exists() and json.loads(frozen.read_bytes())!=artifact:
                    raise ValueError("frozen candidate changed")
                save(frozen,artifact)
                # Terminal: no private information is fed into another sampling round.
                final=env.step(text)
                good=final.done and final.passed
                report={"passed":good,"matched_unseen":final.metrics.get("matched",0),"queries":final.metrics.get("query_programs",0),
                        "artifact":final.metrics.get("artifact"),"reason":final.metrics.get("reason"),
                        "frozen_sha256":sha(artifact)}
                if good:
                    target={k:row[k] for k in ("oss_repo","oss_commit","oss_license","language","split")}
                    target.update(id=row["id"]+"/teacher",task_id=row["id"],source="verified_model_teacher",teacher=model,
                                  track="teacher_interpreter_component",artifact=report["artifact"],
                                  messages=[*public,{"role":"assistant","content":text,"train":True}])
                    save(out/"one-shot-train.jsonl",target)
                    if index:
                        for msg in transcript:
                            if msg["role"]=="assistant":
                                msg["trainable"]=False
                        transcript[-1]["trainable"]=True
                        save(out/"repair-train.jsonl",{**target,"id":target["id"]+"/repair","messages":transcript})
                break
            transcript.append({"role":"user","content":"Public check on your candidate:\n"+feedback})
        else:
            report={"passed":False,"reason":"no public pass; private query unused","artifact":None}
    report.update(id=row["id"],teacher=model,attempts=history)
    save(record,report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows",type=Path,required=True)
    parser.add_argument("--id",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--attempts",type=int,default=2)
    parser.add_argument("--tokens",type=int,default=1400)
    args=parser.parse_args()
    if args.attempts<1 or args.tokens<1:
        parser.error("budgets must be positive")
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    model=json.loads((ROOT/"runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_bytes())["model"]
    row,=[r for line in args.rows.read_text().splitlines() if (r:=json.loads(line))["id"]==args.id]
    key=_read_tinker_api_key()
    if not key:
        raise ValueError("missing teacher sampler credential")
    os.environ["TINKER_API_KEY"]=key
    renderer=renderers.get_renderer(model_info.get_recommended_renderer_name(model),tokenizer_utils.get_tokenizer(model))
    sampler=tinker.ServiceClient().create_sampling_client(base_model=model).result(timeout=90)
    report=collect(row,args.out,model,renderer,sampler,args.attempts,args.tokens,visible_prefix(renderer,0.0))
    print(report,flush=True)


if __name__=="__main__":
    main()
