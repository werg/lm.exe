"""Edit typed operands and expressions of a frozen shared IR using public language evidence."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from encode_shared_ir import at, locations
from neural_interpreter import ROOT, canonical, cases, freeze, install, key, load, sample_jobs, save, vm_outputs
from tinker_multimodal.pseudo_notation import restore_module
from tinker_multimodal.pseudo_text import parse, render
from tinker_multimodal.semantic_json import observation


def decode(answer, field):
    if field == "operator":
        # This UI edits a typed operator field, so the learner enters its literal value.
        if answer not in ("&&", "||"):
            raise ValueError("enter exactly one operator token")
        return answer
    value = parse(answer)
    if not isinstance(value, dict) or value.get("op") not in ("logical", "binary", "unary", "conditional", "get", "literal"):
        raise ValueError("an expression instruction is required")
    return value


def check(out, handle, rows):
    predictions = vm_outputs(out, handle, rows)
    return sum(value is not None and observation(value.encode()) == observation(c["gold"].encode())
               for c in rows if (value := predictions[c["id"]]) is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"runs/typed-ir-edits")
    parser.add_argument("--runs", type=Path, default=ROOT/"runs")
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    out = args.out
    frozen = freeze(out/"reference", args.runs)["jq/qualified"]
    document = json.loads((out/"reference/ir"/(frozen["sha256"]+".json")).read_text())
    ir = restore_module(document)
    public = [r for r in cases(args.runs,"train") if r["language"] == "jq"]
    examples = [{"source":r["args"][0], "inputs":r["args"][1], "emissions":json.loads(r["gold"])}
                for r in public if "//" in r["args"][0]]
    manual = json.loads((args.runs/"operational-jq/public-semantics.json").read_text())
    rule = next(entry["rule"].split("\n\n")[0] for name,entry in manual.items() if name.startswith("Alternative operator:"))
    paths = locations(ir)
    expr = paths["fallback-predicate"]
    parent = at(ir,expr[:-1])
    question = ("Complete the instruction for jq stream fallback in the current lm.pseudo/1 interpreter.\n"
                +rule+"\nPublic execution examples:\n"+canonical(examples)+"\n")
    expression = at(ir,expr)
    inputs = render(expression["left"])+", "+render(expression["right"])
    tasks = {
        "operator": (paths["fallback-operator"], question+"The cursor is on the operator field of logical(HOLE, "
                     +inputs+"). Enter exactly one operator token, && or ||. Respond with the token alone."),
        "expression": (expr, question+"The cursor is on the expression in "+render({**parent,expr[-1]:{"hole":True}})
                      +'. Return one expression in shared IR text. Use $v for the emitted value, @false and @null for literals, '
                      +'and logical(OP,left,right) or binary(OP,left,right) for operators. Quote the operator as a JSON string.'),
    }
    jobs = [(name, prompt, 256) for name, (_,prompt) in tasks.items()]
    rows = []
    for name,(path,prompt) in tasks.items():
        target = at(ir,path) if name == "operator" else render(at(ir,path))
        if decode(target,name) != at(ir,path):
            raise ValueError("reference edit lost information")
        rows.append({"id":"jq-ir-edit/"+name,"split":"train","track":"encode_shared_ir","task_mode":"typed_ir_edit",
                     "oss_repo":public[0]["repo"],"oss_commit":public[0]["revision"],"oss_license":public[0]["license"],"artifact_sha256":frozen["sha256"],
                     "messages":[{"role":"user","content":prompt},{"role":"assistant","content":target}]})
    if check(out/"reference",frozen,public) != len(public):
        raise ValueError("stored reference fails native public outcomes")
    save(out/"train.jsonl","".join(json.dumps(r)+"\n" for r in rows))
    if not args.sample:
        return
    gate = json.loads((args.runs/"eval-v17-tier3c-final-canary-gate/canary_gate.json").read_text())
    if not gate["passed"]:
        raise ValueError("checkpoint failed its gate")
    pid = key([gate["checkpoint"], frozen["sha256"], jobs, 0.0, True])
    marker = out/"protocol"
    if marker.is_file() and marker.read_text() != pid:
        raise ValueError("different experiment already occupies this directory")
    save(marker,pid)
    file = out/"samples.private.jsonl"
    samples = {r["job"]:r for r in load(file) if "text" in r} if file.exists() else {}
    additional = [job for job in jobs if job[0] not in samples]
    if additional:
        samples.update(sample_jobs(gate,additional,out/"partial.private.jsonl",0.0,visible_channel=True))
        save(file,"".join(json.dumps(r)+"\n" for r in samples.values()))
    scores = {}
    qualified = {}
    def evaluate(label,name,path,prompt,rec):
        try:
            if rec.get("stop_reason") != "stop" or rec["prompt_sha256"] != hashlib.sha256(prompt.encode()).hexdigest():
                raise ValueError("incomplete or mismatched response")
            result = copy.deepcopy(ir)
            at(result,path[:-1])[path[-1]] = decode(rec["text"].strip(),name)
            handle = install(out,label,result,{"job":label,"checkpoint":gate["checkpoint"],"protocol":pid})
            observed = vm_outputs(out,handle,public)
            differences = [c for c in public if observed[c["id"]] is None or
                           observation(observed[c["id"]].encode()) != observation(c["gold"].encode())]
            matched = len(public)-len(differences)
            scores[label] = {"artifact":handle["sha256"],"public":matched,"public_total":len(public)}
            if matched == len(public):
                qualified[label] = handle
            else:
                c = differences[0]
                scores[label]["public_feedback"] = {"source_and_input":c["args"],"emissions":c["gold"],"observed":observed[c["id"]]}
        except (ValueError,TypeError) as err:
            scores[label] = {"error":str(err),"public_total":len(public)}
    for name,(path,prompt) in tasks.items():
        evaluate(name,name,path,prompt,samples[name])
    for name,(path,prompt) in tasks.items():
        if name in qualified:
            continue
        feedback = scores[name].get("public_feedback",scores[name].get("error"))
        prompt += ("\nYour previous edit "+samples[name].get("text","<no answer>")+" produced this public result: "
                   +canonical(feedback)+"\nThe edited expression is the keep predicate in a stream filter. "
                   "It must return a Boolean for each emission. Show only your replacement.")
        label = name+"-public-repair"
        file = out/(label+".private.jsonl")
        rec = load(file)[0] if file.exists() else sample_jobs(gate,[(label,prompt,256)],file,0.0,visible_channel=True)[label]
        evaluate(label,name,path,prompt,rec)
    save(out/"qualified.json",json.dumps(qualified,indent=2))
    blind = [r for r in cases(args.runs,"blind") if r["language"] == "jq"]
    for name,handle in qualified.items():
        scores[name].update(blind=check(out,handle,blind),blind_total=len(blind),
                            identical_to_downstream_control=handle["sha256"] == frozen["sha256"])
    save(out/"report.json",json.dumps(scores,indent=2))
    print(scores,flush=True)


if __name__ == "__main__":
    main()
