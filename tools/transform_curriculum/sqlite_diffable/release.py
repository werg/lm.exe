"""Reconstruct the normal-shell teacher, run it against held databases and publish verified train rungs."""
import argparse
import copy
import gzip
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import sys

from collect import HERE, OUT, ROOT, SOURCE, fetch, lines, ref, write
sys.path.insert(0,str(HERE.parent/"shell_teacher"))
from evidence import pack, restore_members
from record import episode
from project import qualification
from tinker_multimodal import repo_snapshot
from tinker_multimodal.repo_artifact import publish
from tinker_multimodal.transform_cli import verify

RELEASE = OUT / "release"


def teaching_row(row):
    row = copy.deepcopy(row)
    ver = row["verifier"]
    witness = next(c for c in ver["private_cases"] if c["id"]=="libsql/template/dump")
    ver["private_cases"].remove(witness)
    ver["public_cases"].append(witness)
    row["id"] = row["task_id"] = "sqlite-diffable/whole/wal-public/train"
    return row


def main():
    args = argparse.ArgumentParser(description=__doc__)
    modes = args.add_mutually_exclusive_group()
    modes.add_argument("--archive-session", action="store_true")
    modes.add_argument("--verify-only", action="store_true", help="Replay into memory and compare with the published course.")
    options = args.parse_args()
    archive = HERE/"teacher.json.gz"
    if options.archive_session:
        pack(OUT/"teacher-repair",archive)
    bundle = json.loads(gzip.decompress(archive.read_bytes()))
    state = bundle["state"]
    row = teaching_row(json.loads((OUT/"train.jsonl").read_bytes()))
    held = json.loads((OUT/"dev.jsonl").read_bytes())
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        restore_members(root,bundle)
        repo_snapshot.restore(root/"work",root/"trees",state["sealed"])
        with episode(row,root) as env:
            (env._require_ws()/"src").rename(root/"src")
        if repo_snapshot.snapshot(root/"src") != state["source"]:
            raise ValueError("the restored source differs from the verified teacher's task")
        result, views = qualification(root,row,state)
        if not result["passed"] or len(views)!=2: raise ValueError(result)
        ver=held["verifier"]
        target=publish(root/"work",root/"artifacts",**ver["target_contract"])
        if target!=result["artifact"]: raise ValueError("inconsistent sealed tree")
        assessment={}
        cases = ver["public_cases"]+ver["private_cases"]
        for c in cases:
            report=verify(root/"artifacts",target,[c])
            assessment[c["id"]]={k:report[k] for k in ("passed","reason","mismatch") if k in report}
        if not all(report["passed"] for report in assessment.values()):
            raise ValueError(f"held worlds failed: {assessment}")
        train = [row]
        target_files={p.relative_to(root/"work").as_posix():p.read_text() for p in (root/"work").rglob("*") if p.is_file()}
        for name,scopes in (("dump",{"dump","exclude"}),("load",{"load","replace","exists"}),("objects",{"ndjson-file","array"})):
            rung=copy.deepcopy(row)
            rung["id"]=rung["task_id"]="sqlite-diffable/"+name+"/train"
            rung["prompt"]+=" Complete the missing "+name+".js using the supplied target starter."
            v=rung["verifier"]
            panel=[c for c in v["public_cases"]+v["private_cases"] if c["id"].split("/")[-1] in scopes]
            v.update(target_starter_files={k:body for k,body in target_files.items() if k!=name+".js"},
                     target_edit_files=[name+".js"],public_cases=panel[:1],private_cases=panel[1:])
            with episode(rung,root) as env:
                submitted=env.step(json.dumps({"edits":[{"file":"dst://"+name+".js","content":target_files[name+".js"]}]}))
                if not submitted.passed or submitted.metrics["artifact"]!=target: raise ValueError(rung["id"])
            train.append(rung)
        controls={}
        for module in (root/"work").glob("*.js"):
            moved=root/module.name
            module.rename(moved)
            try:
                broken=publish(root/"work",root/"artifacts",**ver["target_contract"])
                controls[module.name]=not verify(root/"artifacts",broken,cases[:1])["passed"]
            except ValueError:
                controls[module.name]=True
            finally:
                moved.rename(module)
        if not all(controls.values()): raise ValueError("missing-module control passed")
    out={"interactive":lines(train),"teacher":lines(views)}
    notices=[]
    fixtures=json.loads((HERE/"fixtures.json").read_bytes())
    for pin in [dict(SOURCE,notices=["LICENSE"],split="train"),*fixtures]:
        for filename in pin["notices"]:
            data=fetch(pin,filename).read_bytes()
            key=sha256(data).hexdigest()
            dest=RELEASE/(pin["split"]+"-notices")/key
            if options.verify_only:
                if dest.read_bytes() != data:
                    raise ValueError(f"notice differs: {dest}")
            else:
                write(dest,data)
            if pin["split"]=="train":
                notices.append({**ref(pin),"sha256":key,"path":filename,"runs_copy":dest.relative_to(ROOT/"runs").as_posix()})
    exports={k:sha256(data).hexdigest() for k,data in out.items()}
    names={f"sqlite-diffable-ports/release/{k}.jsonl":k for k in exports}
    inv="native-multifile-sqlite-diffable"
    summary={"training":{k:len(data.splitlines()) for k,data in out.items()},"exports":exports,
             "artifact":target,"archive_sha256":sha256(archive.read_bytes()).hexdigest(),"held":assessment,
             "removed_module_controls":controls,"teacher":{k:result[k] for k in ("private_fixture_count","public_fixture_count","shell_steps","views")}}
    registry={"inventory_entry":{"id":inv,"operator":"transpile","evidence":"native_reference","path":"sqlite-diffable-ports/release/report.json",
              "select":["training","exports","artifact","teacher"],"row_sha256":{n:["exports",k] for n,k in names.items()},
              "rows":list(names),"supporting_notices":notices},
              "sources":[{"path":n,"inventory":inv,"pool":"visual_loop_sources" if k=="interactive" else "likelihood_rl_sources",
                          **({"privileged_trace":True} if k=="teacher" else {})} for n,k in names.items()]}
    if options.verify_only:
        if any((RELEASE / (k + ".jsonl")).read_bytes() != data for k, data in out.items()):
            raise ValueError("published training bytes differ from fresh replay")
        if json.loads((HERE / "observed.json").read_bytes()) != summary or json.loads((RELEASE / "registry.json").read_bytes()) != registry:
            raise ValueError("published receipt or registration differs from fresh replay")
        print("Exact archive replay matched", summary["training"], len(assessment), "held worlds", flush=True)
        return
    for k,data in out.items():write(RELEASE/(k+".jsonl"),data)
    for path in (RELEASE/"report.json",HERE/"observed.json"):
        write(path,(json.dumps(summary,indent=2,sort_keys=True)+"\n").encode())
    write(RELEASE/"registry.json",lines([registry]))
    print(summary["training"],sum(c["passed"] for c in assessment.values()),len(cases),flush=True)


if __name__=="__main__":
    main()
