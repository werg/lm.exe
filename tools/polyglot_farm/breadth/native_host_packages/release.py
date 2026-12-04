"""Write train-only course registration and independent replay evidence."""
import json
from native import HERE, ROOT, ENGINE, OUT, PIN, REPO, digest, dump, save


def main():
    release = OUT / "release"
    report = json.loads((release/"observed.json").read_bytes())
    controls = json.loads((release/"substitutions.json").read_bytes()) if (release/"substitutions.json").is_file() else []
    native = {}
    for path in sorted((OUT/"native").glob("*.json")):
        rec = json.loads(path.read_bytes())
        accepted = rec.get("result",{}).get("cases",[])
        if accepted:
            native[rec["language"]["name"]] = {"id":path.stem,"verified_cases":len(accepted),"authored_guests":len({c["program"] for c in accepted}),
                                             "artifact":rec["result"]["package_sha256"],"receipt_sha256":digest(path.read_bytes())}
    complete = report["accepted"]
    train = {k:v for k,v in complete.items() if v["split"]=="train"}
    dev = {k:v for k,v in complete.items() if v["split"]=="dev"}
    exports = {}
    counts = {}
    names = {}
    pools = {"write":"visual_loop_sources","encode":"likelihood_rl_sources","apply":"single_turn_sources"}
    for mode in pools:
        path = release/("train-"+mode+".jsonl")
        raw=path.read_bytes()
        exports[mode]=digest(raw)
        if exports[mode]!=report["exports"]["train-"+mode]:raise ValueError("shard digest mismatch")
        counts[mode]=len(raw.splitlines())
        names[path.relative_to(ROOT/"runs").as_posix()]=mode
    notice=(ENGINE/"license.md").read_bytes()
    dest=release/"train-notices"/digest(notice)
    save(dest,notice)
    inv = "native-js-guest-interpreter-packages"
    receipt = {"source":{"repo":REPO,"revision":PIN},"exports":exports,"train_counts":counts,"train_artifacts":train,
               "substrate_sha256":digest((ROOT/report["archive"]).read_bytes()),"native_languages":native,
               "strict_substitutions":controls,"dev_artifacts":dev,"omitted":report["omissions"]}
    save(HERE/"observed.json",(json.dumps(receipt,sort_keys=True,indent=2)+"\n").encode())
    save(release/"registration-receipt.json",dump({k:receipt[k] for k in ("exports","train_counts","train_artifacts","substrate_sha256")}))
    registry = {"inventory":[{"id":inv,"operator":"interpreter","evidence":"native_reference","path":"esolang-native-units/release/registration-receipt.json",
          "select":["exports","train_counts","substrate_sha256"],"rows":list(names),"row_sha256":{n:["exports",k] for n,k in names.items()},
          "supporting_notices":[{"repo":REPO,"revision":PIN,"license":"Unlicense","path":"license.md","runs_copy":dest.relative_to(ROOT/"runs").as_posix(),"sha256":digest(notice)}]}],
          "sources":[{"path":n,"inventory":inv,"pool":pools[k],**({"privileged_trace":True} if k=="encode" else {})} for n,k in names.items()]}
    save(release/"registry.json",dump(registry))
    print(counts, len(native),len(dev),"dev languages",len(controls),"substitutions")


if __name__=="__main__":
    main()
