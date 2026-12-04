"""Freeze native held-out package cases for old/new executor cross-play using only authored OSS fixtures."""
from collections import Counter
import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
from paired import ROOT, execute, sha
from shared_vocabulary import wire

sys.path.insert(0,str(ROOT/"tools/operator_portfolio"))
from ledger import lineages

HERE=Path(__file__).resolve().parent
OUT=ROOT/"runs/shared-vocabulary-holdout"


def main():
    course=json.loads((ROOT/"tools/operator_portfolio/specialist-inputs.json").read_bytes())
    registered={spec["path"]:spec["sha256"] for specmap in course["specialists"].values() for specs in specmap.values() for spec in specs}
    reserved=set()
    import hashlib
    for name,pin in registered.items():
        raw=(ROOT/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=pin:
            raise ValueError("unregistered course revision: "+name)
        for line in raw.splitlines():
            if line:
                reserved.update(r for r,_,_ in lineages(json.loads(line)))
    # Include newly prepared warmup rows even before the next course pack.
    for line in (ROOT/"runs/shared-vocabulary/encoder.jsonl").read_text().splitlines():
        reserved.update(r for r,_,_ in lineages(json.loads(line)))
    jobs=[]
    skipped=Counter()
    for cohort in ["ir-bulk-packages/merged","ir-bulk-packages/debian/merged"]:
        file=ROOT/"runs"/cohort/"dev.jsonl"
        for line in file.read_text().splitlines():
            r=json.loads(line)
            if r["split"]!="dev" or not lineages(r) or any(repo in reserved for repo,_,_ in lineages(r)):
                skipped["training-lineage overlap"]+=1
                continue
            v=r["verifier"]
            sources={p:v["workspace_files"][p] for p in r["source_files"]}
            entry=r["source_entry"]
            inputs=sorted([c for c in v["private_cases"] if c.get("upstream_fixture")],key=lambda c:sha(c["fixture"]))
            for case in inputs[:4]:
                jobs.append({"id":r["id"]+"/"+case["fixture"]["id"],"package_id":r["id"],"split":"heldout","oss_repo":r["oss_repo"],
                             "provenance":r["provenance"],"oss_commit":r["oss_commit"],"oss_license":r["oss_license"],
                             "entry":entry,"sources":sources,"fixture":case["fixture"],"native":case["observable"]})
    def replay(case):
        try:
            for _ in range(2):
                out,_=execute("native",case["sources"],case["entry"],case["fixture"])
                if wire(out)!=wire(case["native"]):
                    raise ValueError("native replay disagrees")
            return case,None
        except (ValueError,RuntimeError,OSError) as exc:
            return None,str(exc)[:240]
    qualified=[]
    seen=set()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for case,err in pool.map(replay,jobs):
            if err:
                skipped[err]+=1
                continue
            key=sha([case["oss_repo"],case["entry"],{k:v for k,v in case["fixture"].items() if k!="id"}])
            if key not in seen:
                qualified.append(case);seen.add(key)
    OUT.mkdir(exist_ok=True,parents=True)
    raw="".join(wire(c)+"\n" for c in sorted(qualified,key=lambda c:c["id"])).encode()
    file=OUT/"cases.private.jsonl"
    # Avoid replacing a frozen experiment with a different case set.
    if file.exists() and file.read_bytes()!=raw:
        raise ValueError("frozen held case set changed")
    file.write_bytes(raw)
    report={"scope":"Package development panel, independent of this Stage 5 train corpus. Native cases only; no model evaluation.",
            "held_queries":len(qualified),"held_root_projects":len({c["oss_repo"].lower() for c in qualified}),
            "registered_train_sources_checked":len(registered),"course_source_map_sha256":sha(registered),
            "held_manifest_sha256":hashlib.sha256(raw).hexdigest(),"excluded":dict(skipped)}
    (HERE/"held-projects-observed.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    main()
