"""Generate and execute independent interpreter/guest/compiler compositions with Similix and cogen."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/"training"))
from tinker_multimodal.transform_cli import invoke
from tinker_multimodal.semantic_json import observation

COGEN="8aef5822bb49b22b840a8f7ac0f9b27d7112e1cf"
SIM="44ac2d70fbb1367bb6029d1267a7adc282b5415a"
GUESTS=("power","factor","kmp")


def ensure_pin(path,repository,revision):
    if not path.exists():
        path.mkdir(parents=True)
        subprocess.run(["git","init","-q",str(path)],check=True)
    if subprocess.run(["git","-C",str(path),"cat-file","-e",revision+"^{commit}"],
                      capture_output=True).returncode:
        subprocess.run(["git","-C",str(path),"fetch","--depth=1","https://github.com/"+repository+".git",revision],
                       check=True,timeout=90)


def object_at(repo,revision,path):
    return subprocess.check_output(["git","-C",str(repo),"show",revision+":"+path])


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path,raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(raw)
    Path(f.name).replace(path)


def extra_declarations(interpreter,standard):
    supplied={line.split()[-1].strip(")") for line in standard.splitlines() if line.startswith("(defprim")}
    operators=set(re.findall(r"\(if \(eq\? tag '([^ )]+)\)",interpreter))-{"if"}
    # Only the actual primitive interface is extended. The specializer consumes all upstream interpreter clauses.
    return "".join(f'({"defprim-abort-eoi" if n=="error" else "defprim"} {n} {n})\n' for n in sorted(operators-supplied)).encode()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"runs/futamura-cross-cogen")
    parser.add_argument("--cogen",type=Path,default=ROOT/"runs/transform-sources/cogen")
    parser.add_argument("--similix",type=Path,default=ROOT/"runs/futamura-similix-verified/upstream")
    parser.add_argument("--held-append",action="store_true",help="Verify the unselected upstream append guest.")
    opt=parser.parse_args()
    ensure_pin(opt.cogen,"darius/cogen",COGEN)
    ensure_pin(opt.similix,"shih-liang/Similix",SIM)
    out=opt.out.resolve();out.mkdir(parents=True,exist_ok=True)
    binary=Path(shutil.which("racket")).resolve(strict=True)
    version=subprocess.check_output([binary,"--version"]).decode().strip()
    # Bind the Racket distribution and its installed packages, without mounting the host home or checkout.
    mount=["--ro-bind",str(binary.parents[1]),str(binary.parents[1]),"--tmpfs","/tmp","--dev","/dev","--proc","/proc"]
    user_pkgs=Path.home()/".local/share/racket"
    for path in [Path("/lib"),Path("/lib64"),user_pkgs]:
        if path.exists():mount+=["--ro-bind",str(path),str(path)]
    def execute(folder,command,extra=()):
        code,stdout,stderr,wall=invoke([*mount,"--bind",str(folder),"/work",*extra],
                        [str(binary),*command],cwd="/work",env={"HOME":str(Path.home())},seconds=90,memory_mb=2048)
        if code:raise ValueError((stdout+stderr).decode(errors="replace")[-1400:])
        return stdout,wall
    names=subprocess.check_output(["git","-C",str(opt.similix),"ls-tree","--name-only",SIM+":system"]).decode().splitlines()
    for profile in ("full","residual"):
        for name in names:
            if name=="cogen.sim" or (profile=="residual" and name=="spec.sim"):continue
            write(out/"runtime"/profile/name,object_at(opt.similix,SIM,"system/"+name))
    write(out/"licenses"/"cogen-GPL",object_at(opt.cogen,COGEN,"LICENSE"))
    write(out/"licenses"/"similix-COPYING",object_at(opt.similix,SIM,"COPYING"))
    interpreter=object_at(opt.cogen,COGEN,"terp.scm")
    standard=(out/"runtime/full/scheme.adt").read_text()
    extras=extra_declarations(interpreter.decode(),standard)
    sources={"terp.scm":interpreter,"terp.sim":b'(loadt "extra.adt")\n'+interpreter,"extra.adt":extras}
    inputs={k:sha(v) for k,v in sources.items()}
    harness=[(HERE.parent/"similix.scm").read_bytes(),(HERE/"stages.scm").read_bytes()]
    common=sha(json.dumps([COGEN,SIM,version,inputs,[sha(b) for b in harness],sha(Path(__file__).read_bytes())]).encode())
    def stage(dest,stage_name,files,outputs):
        receipt=dest/"steps"/(stage_name+".json")
        signature=sha(json.dumps([common,{k:sha(v) for k,v in sorted(files.items())},outputs]).encode())
        if receipt.is_file():
            d=json.loads(receipt.read_bytes())
            if (d.get("protocol")==signature and set(d.get("outputs",{}))==set(outputs.values()) and
                    all((dest/k).is_file() and sha((dest/k).read_bytes())==v for k,v in d["outputs"].items())):
                return d
        with tempfile.TemporaryDirectory() as tmp:
            ws=Path(tmp)
            for name,raw in files.items():(ws/name).write_bytes(raw)
            for n,b in zip(("similix.scm","stages.scm"),harness,strict=True):(ws/n).write_bytes(b)
            profile="full" if stage_name in ("generate-cogen","direct-compiler","direct-target") else "residual"
            stdout,wall=execute(ws,["-I","r5rs","-f","similix.scm","--","/runtime/",stage_name,"stages.scm"],
                               ["--ro-bind",str(out/"runtime"/profile),"/runtime"])
            hashes={}
            for generated,filename in outputs.items():
                raw=(ws/generated).read_bytes()
                if not raw:raise ValueError("empty "+generated)
                write(dest/filename,raw);hashes[filename]=sha(raw)
            record={"protocol":signature,"outputs":hashes,"mounted":sorted(files),"runtime":profile,"seconds":wall}
            write(dest/"steps"/(stage_name+".log"),stdout)
            write(receipt,json.dumps(record,indent=2).encode())
            return record
    stage(out,"generate-cogen",{},{"cogen-derived.sim":"cogen-derived.sim"})
    compile_inputs={k:v for k,v in sources.items() if k!="terp.scm"}
    for n,stage_name in (("f2","direct-compiler"),("f3","derived-compiler")):
        files=dict(compile_inputs)
        if n=="f3":files["cogen-derived.sim"]=(out/"cogen-derived.sim").read_bytes()
        stage(out,stage_name,files,{n+"-compiler.sim":n+"-compiler.sim"})
    def guest(name):
        dest=out/name;dest.mkdir(exist_ok=True)
        try:
            path="programs/"+name+".scm";program=object_at(opt.cogen,COGEN,path)
            tests=object_at(opt.cogen,COGEN,"test.scm")
            with tempfile.TemporaryDirectory() as tmp:
                ws=Path(tmp);(ws/"read.rkt").write_bytes((HERE/"read_cases.rkt").read_bytes());(ws/"tests.scm").write_bytes(tests)
                raw,_=execute(ws,["read.rkt","tests.scm",path]);cases=json.loads(raw)
                write(dest/"cases.json",raw);entry=(ws/"entry.scm").read_bytes();dynamic=(ws/"inputs.scm").read_bytes()
            static={"program.scm":program,"entry.scm":entry}
            stage(dest,"interpret",{"terp.scm":interpreter,"inputs.scm":dynamic,**static},
                  {"answers.scm":"native.scm","timings.scm":"native-times.scm"})
            stage(dest,"direct-target",{**compile_inputs,**static},{"f1.sim":"f1.sim"})
            for n in ("f2","f3"):
                compiler=n+"-compiler.sim"
                stage(dest,"compile-"+n,{compiler:(out/compiler).read_bytes(),"extra.adt":extras,**static},{n+".sim":n+".sim"})
            timing={}
            expected=[c["expected"] for c in cases]
            for n in ("native","f1","f2","f3"):
                if n!="native":
                    stage(dest,"run-"+n,{n+".sim":(dest/(n+".sim")).read_bytes(),"extra.adt":extras,"inputs.scm":dynamic},
                          {"answers.scm":n+"-answers.scm","timings.scm":n+"-times.scm"})
                with tempfile.TemporaryDirectory() as tmp:
                    ws=Path(tmp)
                    (ws/"observations.scm").write_bytes((dest/("native.scm" if n=="native" else n+"-answers.scm")).read_bytes())
                    (ws/"read.rkt").write_bytes((HERE/"read_observations.rkt").read_bytes())
                    raw,_=execute(ws,["read.rkt","observations.scm"])
                    values=json.loads(raw)
                if observation(json.dumps(expected).encode())!=observation(json.dumps(values).encode()):
                    raise ValueError(n+" disagrees with upstream expectations")
                timing[n]=statistics.median(map(float,(dest/(n+"-times.scm")).read_text().split()))/(100*len(values))
            return {"status":"verified","cases":len(cases),"guest_path":path,"source":sha(program),"tests_sha256":sha(tests),
                    "residuals":{n:{"bytes":(dest/(n+".sim")).stat().st_size,"sha256":sha((dest/(n+".sim")).read_bytes())} for n in ("f1","f2","f3")},
                    "warm_median_ms_per_case":timing}
        except (ValueError,OSError,RuntimeError,subprocess.SubprocessError) as err:
            return {"status":"failed","error":str(err)}
    selected=("append",) if opt.held_append else GUESTS
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=dict(zip(selected,pool.map(guest,selected),strict=True))
    report={"interpreter":"darius/cogen","commit":COGEN,"specializer":"shih-liang/Similix","specializer_commit":SIM,
            "runtime":version,"protocol":common,"shared_generators":{n:sha((out/n).read_bytes()) for n in ["cogen-derived.sim","f2-compiler.sim","f3-compiler.sim"]},
            "subjects":results}
    write(out/"report.json",json.dumps(report,indent=2).encode());print(results,flush=True)
    return int(any(r["status"]!="verified" for r in results.values()))


if __name__=="__main__":
    raise SystemExit(main())
