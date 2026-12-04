"""Regrade a frozen teacher answer after a shared IR runtime change; never resample on private feedback."""
import argparse
import hashlib
import json
from pathlib import Path
from collect import ROOT, public_packet, save, sha
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    protocol=json.loads((args.session/"protocol.json").read_bytes())
    original=json.loads((args.session/"result.json").read_bytes())
    index=len(original["attempts"])-1
    sample=json.loads((args.session/f"turn-{index}.json").read_bytes())
    rows=ROOT/"runs/jq-interpreter-ladder-final/train.jsonl"
    row=next(row for line in rows.read_text().splitlines() if (row:=json.loads(line))["id"]==original["id"])
    if (row["split"]!="train" or sha(row)!=protocol["row_sha256"] or original["passed"] or
        original["reason"]!="no public pass; private query unused"):
        raise ValueError("expected an authenticated public-only failed attempt")
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    binding={"candidate_sha256":sha(sample["visible"]),"source_sample_prompt_sha256":sample["prompt_sha256"],
             "teacher":original["teacher"],"row_sha256":sha(row),"core_sha256":hashlib.sha256((ROOT/"tools/lm_pseudo/core.mjs").read_bytes()).hexdigest()}
    path=out/"frozen.json"
    if path.exists() and json.loads(path.read_bytes())!=binding:
        raise ValueError("regrade binding changed")
    save(path,binding)
    with create_interactive_env(row,max_turns=3,artifact_dir=out/"session",repo_store=out/"artifacts") as env:
        p=env.step(format_tool_call("repo.run_test",{"candidate":sample["visible"]})).tool_result
        if not p.get("passed"):
            raise ValueError("frozen answer still fails independent public tests")
        final=env.step(sample["visible"])
        if not final.passed:
            raise ValueError("frozen answer fails private checks")
        m=final.metrics
        supervised={k:row[k] for k in ("oss_repo","oss_commit","oss_license","language","split")}
        supervised.update(id=row["id"]+"/teacher",source="verified_model_teacher",task_id=row["id"],
                          track="teacher_shared_interpreter_component",teacher=original["teacher"],
                          artifact_sha256=m["artifact"]["artifact_id"],messages=[*public_packet(row),
                            {"role":"assistant","content":sample["visible"],"train":True}])
        save(out/"train.jsonl",supervised)
        report={"binding":binding,"public_matched":p["matched"],"public_affected":p["affected_matched"],
                "private_matched":m["matched"],"private_programs":m["query_programs"],
                "private_affected":m["affected_matched"],"private_regressions":m["regressions"],
                "original_attempts":original["attempts"],"artifact":m["artifact"],
                "exports":{"train":hashlib.sha256((out/"train.jsonl").read_bytes()).hexdigest()}}
        save(out/"report.json",report)
        Path(__file__).with_name("observed.json").write_text(json.dumps(report,indent=2)+"\n")
        print(report["exports"])


if __name__=="__main__":
    main()
