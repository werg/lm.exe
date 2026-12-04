"""Recheck a frozen producer and saved executor predictions without issuing another model request."""
import argparse
import hashlib
import json
from pathlib import Path

from paired import CASES, ENTRY, ROOT, application, encode, execute, save, sha
from tinker_multimodal.downstream_package import composed_reward, verify_downstream

HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot",type=Path,required=True)
    opt=parser.parse_args()
    pilot=opt.pilot
    source_path=ROOT/"runs/universal-ir-package-routes-v2/train.jsonl"
    row=next(row for line in source_path.read_text().splitlines() if (row:=json.loads(line))["id"]=="package-to-ir-jsonfile")
    sources={name:row["verifier"]["workspace_files"][name] for name in row["source_files"]}
    protocol=json.loads((pilot/"protocol.json").read_bytes())
    original=json.loads((pilot/"report.json").read_bytes())
    if not original["producer_compiled"] or protocol["row_sha256"]!=sha(row):
        raise ValueError("unqualified or stale pilot")
    producer=json.loads((pilot/"producer.json").read_bytes())
    body=json.loads(producer["visible"])["body"]
    artifact=encode(sources,body)
    if sha(artifact)!=original["candidate_sha256"] or artifact!=json.loads((pilot/"frozen-ir.json").read_bytes()):
        raise ValueError("reconstructed teacher artifact changed")
    wrong=encode(sources,'return JSON.stringify(obj);')
    private={c["fixture"]["id"]:c for c in row["verifier"]["private_cases"]}
    verified=[]
    for r in original["observations"]:
        ir=artifact if r["arm"]=="candidate" else wrong
        case=private[r["fixture"]]
        native,_=execute("native",sources,ENTRY,case["fixture"])
        machine,_=execute("pseudo",ir,ENTRY,case["fixture"])
        prediction=json.loads((pilot/(r["arm"]+"-"+r["fixture"]+".json")).read_bytes())["visible"]
        if native!=case["observable"] or sha(native)!=r["native_sha256"] or sha(machine)!=r["ir_observation_sha256"]:
            raise ValueError("isolated native or shared VM recheck diverged")
        verified.append({**r,**composed_reward(native,machine,prediction)})
    if len(verified)!=len(CASES)+1 or verified[-1]["machine_matches_native"]:
        raise ValueError("invalid matched panel")
    if not all(r["machine_matches_native"] for r in verified if r["arm"]=="candidate"):
        raise ValueError("candidate failed independent training inputs")
    example=json.loads((pilot/"public-train.jsonl").read_bytes())
    public=row["verifier"]["public_cases"][0]
    native,_=execute("native",sources,ENTRY,public["fixture"])
    machine,_=execute("pseudo",artifact,ENTRY,public["fixture"])
    if (native!=machine or native!=public["observable"] or
        not verify_downstream(example,json.dumps(native))["passed"] or
        example["messages"][0]["content"]!=application(artifact,public["fixture"])):
        raise ValueError("public training example differs from its frozen artifact")
    example["provenance"]=row["provenance"]
    directory=ROOT/"runs/generated-package-apply"
    directory.mkdir(exist_ok=True,parents=True)
    save(directory/"train.jsonl",example)
    original_body=sources[ENTRY].split("function stringify (obj, options) {")[1].split("function writeFileWithCallback")[0].rsplit("}",1)[0].strip()
    copied=body.strip()==original_body
    report={**original,"observations":verified,"protocol":protocol,"exports":{"train":hashlib.sha256((directory/"train.jsonl").read_bytes()).hexdigest()},
            "ledger":{"native_qualified_model_components":1,"teacher_body_matches_source":copied,"distinct_teacher_component_bodies":int(not copied),"complete_model_authored_packages":0,"public_executor_rows":1,
                      "private_training_queries":len(CASES),"swapped_artifact_controls":1}}
    save(directory/"report.json",report)
    (HERE/"observed.json").write_text(json.dumps(report,indent=2)+"\n")
    (HERE/"teacher.json").write_text(json.dumps({"teacher":protocol["producer_model"],"provenance":row["provenance"],
         "component":"stringify","body":body,"artifact_sha256":sha(artifact),"prompt_sha256":producer["prompt_sha256"]},indent=2)+"\n")
    print(report["exports"])


if __name__=="__main__":
    main()
