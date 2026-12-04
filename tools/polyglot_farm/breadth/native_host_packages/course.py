"""Release native-qualified, guest-disjoint interpreter writes and conditional Apply tasks."""
import base64
import gzip
import io
import json
from pathlib import Path
import tarfile

from native import HERE, ROOT, ENGINE, OUT, PIN, REPO, admitted, digest, dump, prepare, save
from tinker_multimodal import repo_snapshot
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.transform_env import TransformRepoEnv


def encode(data):
    return base64.b64encode(data).decode()


def unpack(data):
    text = base64.b64decode(data)
    try:
        return text.decode()
    except UnicodeDecodeError:
        return {"hex": text.hex()}


def lines(rows):
    return b"".join(dump(obj) + b"\n" for obj in rows)


def runtime_archive():
    files = [ENGINE / "index.js", ENGINE / "package.json", ENGINE / "license.md"]
    for folder in ("src", "node_modules"):
        for path in sorted((ENGINE / folder).rglob("*")):
            rel = path.relative_to(ENGINE)
            if set(rel.parts) & {"test","tests","hw-progs","langs","docs",".bin"} or path.name.startswith("."):
                continue
            if path.is_file() and not path.is_symlink() and (path.suffix in {".js",".json",".txt"} or path.name.lower().startswith(("license","copying"))):
                files.append(path)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for path in sorted(files):
            data = path.read_bytes()
            info = tarfile.TarInfo(path.relative_to(ENGINE).as_posix())
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    raw = gzip.compress(buf.getvalue(), mtime=0)
    path = OUT / "release" / (digest(raw) + ".tar.gz")
    save(path, raw)
    return path.relative_to(ROOT).as_posix()


def public_view(c):
    return dict(program=unpack(c["program"]), stdin=unpack(c["stdin"]), output=unpack(c["expected"]), adapters=c["adapters"])


def cli_case(c, name, empty):
    args = {"language":name, "cases":[{k:c[k] for k in ("program","stdin","adapters")}]}
    return {"id": c["path"] + "/" + digest(dump(args))[:12], "stdin":encode(dump(args)), "stdout_codec":"json",
            "expected":{"stdout":encode(dump([{"stdout":c["expected"]}])), "stderr":"", "exit":0, "world_sha256":empty}}


def tasks(saved, archive, empty):
    info, result = saved["language"], saved["result"]
    name, ident = info["name"], info["id"]
    source = ENGINE / "src/langs" / ident
    package = {p.relative_to(source).as_posix():p.read_bytes().decode() for p in sorted(source.rglob("*")) if p.is_file()}
    if digest(dump(package)) != result["package_sha256"]:
        raise ValueError(f"{name}: package changed after native observation")
    cases = result["cases"]
    # Prefer an input-sensitive public guest. A second guest source must remain concealed.
    distinct = sorted(set(c["program"] for c in cases), key=lambda v:(-len({c["expected"] for c in cases if c["program"]==v}), len(v),v))
    if len(distinct) < 2:
        return None
    supports = [c for c in cases if c["program"] == distinct[0]]
    queries = [c for c in cases if c["program"] != distinct[0]]
    # A family whose held queries all print a fixed greeting provides no Apply discrimination.
    if all(c.get("hello") for c in queries) and any(not c.get("hello") for c in supports):
        supports, queries = queries, supports
    support = [public_view(c) for c in supports[:6]]
    docs = {p:t for p,t in package.items() if p.endswith((".txt",".md")) and len(t)<9000}
    program_files = {"src/langs/"+ident+"/"+p:t for p,t in package.items() if p not in docs}
    if not program_files or sum(len(s) for s in program_files.values()) > 57000:
        return None
    readme = (f"Construct the runnable JavaScript interpreter package for {name}. "
              "The CommonJS entry exports run(source: Buffer, input: Buffer, options), returning a Buffer or a Promise of one. "
              "The checked-in harness supplies the upstream binary/text adapters and shared parser/runtime APIs. "
              "Inspect the starter tree for their implementations. Write the missing package modules. "
              "Programs beyond the supplied examples will be run in fresh worlds.\nLanguage format: " +
              json.dumps({k:v for k,v in info.items() if k in {"id","name","inputFormat","outputFormat","outputOnly"}}))
    source_files = {"CONTRACT.txt":readme,"examples.json":json.dumps(support,ensure_ascii=False,indent=2),
                    **{"grammar/"+p:t for p,t in docs.items()}}
    split = "dev" if ident in {"golden-sunrise","realm","double-helix","ecnart","transceternal","gummy-bear","jumplang","zfc-plus-plus"} else "train"
    rid = "native-host-interpreter/" + ident
    common = dict(oss_repo=REPO,oss_commit=PIN,oss_license="Unlicense",split=split,source_language=name,
                  language="javascript",provenance=[{"repo":REPO,"revision":PIN,"license":"Unlicense"}])
    harness = (HERE / "run.cjs").read_text().replace("require('/engine')","require('./index.js')")
    row = {**common, "id":rid,"task_id":rid,"track":"interpreter_host_encode","prompt":readme,
           "source_entry":"CONTRACT.txt","source_files":sorted(source_files),
           "verifier":{"kind":"repo_transform_cli","workspace_files":source_files,"target_starter_tar_gz":archive,
            "target_starter_files":{"run.cjs":"delete globalThis.navigator;\n"+harness,"esolangs.json":json.dumps([info]),
                                    **{"src/langs/"+ident+"/"+p:t for p,t in docs.items()}},
            "target_edit_files":sorted(program_files),
            "target_contract":{"language":"javascript","entry":"run.cjs","build_cmd":[],"run_interface":{"kind":"cli","exports":["program"]}},
            "public_cases":[cli_case(c,name,empty) for c in supports],"private_cases":[cli_case(c,name,empty) for c in queries]}}
    edits = [{"file":"dst://"+p,"content":body} for p,body in program_files.items()]
    corpus = digest(dump(package))
    witness = f"Published host package {corpus}. Two isolated executions recovered the authored guest output bytes in forward and reverse order."
    actions = [{**common,"id":rid+"/sft","track":"interpreter_host_encode","passed":True,"mechanistic_trace":witness,
                "messages":[{"role":"user","content":readme+'\n'+json.dumps(source_files,ensure_ascii=False)+'\nReturn a JSON object with edits to these destination paths: '+json.dumps(sorted(program_files))},
                            {"role":"assistant","content":dump({"edits":edits}).decode(),"train":True}]}]
    applies = []
    for c in queries:
        view = public_view(c)
        expected = dump({"output":view.pop("output")}).decode()
        prompt = ("Execute the guest with the supplied JavaScript interpreter package. Return the single JSON output member. "
                  "Use a string for UTF-8 bytes and an object with a hex member for other bytes. "
                  f"Upstream language: {name}. Node Buffer and the named upstream runtime APIs are available.\n"+
                  json.dumps({"guest":view,"package":package},ensure_ascii=False))
        applies.append({**common,"id":rid+"/apply/"+digest(dump(c))[:16],"track":"interpreter_host_apply","passed":True,
                        "source_path":c["path"],"artifact_sha256":corpus,"mechanistic_trace":witness,
                        "messages":[{"role":"user","content":prompt},{"role":"assistant","content":expected,"train":True}],
                        "verifier":{"kind":"neural_interpreter_apply","expected_json":expected}})
    return row, edits, actions, applies


def main():
    import tempfile
    prepare()
    archive = runtime_archive()
    with tempfile.TemporaryDirectory() as tmp:
        empty = repo_snapshot.snapshot(Path(tmp))
    groups = {split:{name:[] for name in ("write","encode","apply")} for split in ("train","dev")}
    accepted, omissions = {}, {}
    for path in sorted((OUT/"native").glob("*.json")):
        saved = json.loads(path.read_bytes())
        if not saved.get("result",{}).get("cases") or not admitted(saved["language"]):
            continue
        result = tasks(saved,archive,empty)
        if result is None: continue
        row, edits, actions, applies = result
        split = row["split"]
        check = OUT / "checks" / (digest(dump([row, edits, Path(__file__).read_text()])) + ".json")
        try:
            if check.is_file():
                proof = json.loads(check.read_bytes())
            else:
                with tempfile.TemporaryDirectory() as tmp, create_interactive_env(row, artifact_dir=Path(tmp), repo_store=OUT/"artifacts") as env:
                    reference = env.step(dump({"edits":edits}).decode())
                    if not reference.passed:
                        raise ValueError(str(reference.metrics)[:450])
                    proof = {k:reference.metrics[k] for k in ("verified_cases","artifact")}
                save(check,dump(proof))
            accepted[row["id"]] = {"split":split, "native_cases":len(saved["result"]["cases"]), "guest_programs":len({c["program"] for c in saved["result"]["cases"]}),
                                  "verified_cases":proof["verified_cases"],"artifact":proof["artifact"]["artifact_id"]}
            groups[split]["write"].append(row)
            groups[split]["encode"].extend(actions)
            groups[split]["apply"].extend(applies)
        except (ValueError,RuntimeError,OSError) as exc:
            omissions[row["id"]]=str(exc)
        print(row["id"], "accepted" if row["id"] in accepted else omissions[row["id"]],flush=True)
    release = OUT/"release"
    exports = {}
    for split, shards in groups.items():
        for name, rows in shards.items():
            raw = lines(rows)
            key = split+"-"+name
            exports[key] = digest(raw)
    report = {"exports":exports,"accepted":accepted,"omissions":omissions,"archive":archive}
    prior=release/"observed.json"
    if prior.exists() and not set(json.loads(prior.read_bytes())["accepted"]).issubset(accepted):
        save(release/"failed-attempt.json",dump(report))
        raise ValueError("previously verified interpreter package unavailable")
    for split, shards in groups.items():
        for name, rows in shards.items():
            save(release/(split+"-"+name+".jsonl"),lines(rows))
    save(prior,dump(report))


if __name__=="__main__":
    main()
