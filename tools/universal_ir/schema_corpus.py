"""Lower real Kaitai binary-header projections and compare to full upstream compiled parsers."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import urllib.request

import yaml
from wave51 import ROOT, SCHEMA_REV, git_blob
from build import save, lines
from tinker_multimodal.pseudo_runner import run
from tinker_multimodal.pseudo_notation import pack, unpack
from tinker_multimodal.transform_cli import invoke
from tinker_multimodal.semantic_json import observation

HERE = Path(__file__).parent.resolve()
CACHE = ROOT/"runs/transform-sources"
FORMAT_REPO = "kaitai-io/kaitai_struct_formats"
RUNTIME = "54076c90b5c81348c0d4d005d769247d0497a007"
COMPILER_INTEGRITY = "GJYIS7w8y6oh91GcDwUXMbbOhKzTQqMx4CXVw8iY12xJgCEEvYaoobgxMvi8XTzV/8uDSPYk5GP+Z/KfPuiEsA=="
PROJECTS = {"Pillow":("python-pillow/Pillow","232f0acdd8ee9a97c8be9f56a4f52e80ee676dc0"),
            "image":("golang/image","884d13f747188b6b8581f58ddb403e7a98874f3c")}
PROJECTS["pyshp"] = ("GeospatialPython/pyshp","0518b8d619319c8a1e4c2f27554b9ada84340617")
PROJECTS["pretty-midi"] = ("craffel/pretty-midi","0df351ff2949ef80e788343e952fe15e473f0cde")
PROJECTS["fluidsynth"] = ("FluidSynth/fluidsynth","7ac8e2bfd932cdcd72bbbf977f88d4f173ba349d")

WORK = {
    "image/gif":[("Pillow","Tests/images/"+p) for p in ("hopper.gif","test.colors.gif","hopper_resized.gif")],
    "image/bmp":[("image","testdata/"+p) for p in ("bmp_1bpp.bmp","bmp_4bpp.bmp","colormap-251.bmp")]+[("Pillow","Tests/images/hopper.bmp")],
    "image/ico":[("Pillow",p) for p in ("docs/resources/favicon.ico","Tests/images/hopper.ico","Tests/images/hopper_256x256.ico")],
    "image/pcx":[("Pillow","Tests/images/"+p) for p in ("pil184.pcx","odd_stride.pcx","p_4_planes.pcx")],
    "image/tga":[("Pillow","Tests/images/"+p) for p in ("p_8.tga","la.tga","tga_id_field.tga")],
    "image/webp":[("Pillow","Tests/images/hopper.webp"),("Pillow","Tests/images/flower.webp"),("image","testdata/blue-purple-pink.lossless.webp")],
    "font/ttf":[("image","font/gofont/ttfs/"+p) for p in ("Go-Regular.ttf","Go-Italic.ttf","Go-Mono.ttf")]+[("Pillow","Tests/fonts/FreeMono.ttf")],
    "media/standard_midi_file":[("fluidsynth","test/èmpty.mid"),("fluidsynth","test/ⓉⒺⓈⓉ.mid"),("pretty-midi","example.mid")],
}


for name, ext in (("geospatial/shapefile_main","shp"), ("geospatial/shapefile_index","shx"), ("database/dbf","dbf")):
    WORK[name] = [("pyshp",f"tests/shapefiles/{asset}.{ext}") for asset in ("merge","edit","blockgroups")]


def object_bytes(cache, repo, rev, path):
    return git_blob(CACHE/cache, "https://github.com/"+repo+".git", rev, path)


def fetch_compiler(dest):
    package = CACHE/"ksc-js/kaitai-struct-compiler-0.11.0.tgz"
    def valid(raw):
        return base64.b64encode(hashlib.sha512(raw).digest()).decode() == COMPILER_INTEGRITY
    raw = package.read_bytes() if package.exists() else b""
    if not valid(raw):
        with urllib.request.urlopen("https://registry.npmjs.org/kaitai-struct-compiler/-/kaitai-struct-compiler-0.11.0.tgz", timeout=60) as response:
            raw = response.read()
        if not valid(raw):
            raise ValueError("Upstream compiler integrity verification failed")
        package.parent.mkdir(parents=True, exist_ok=True)
        package.write_bytes(raw)
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        dest.write_bytes(archive.extractfile("package/kaitai-struct-compiler.js").read())


def schemas(entry):
    result = {}
    def load(path):
        path = str(path)
        key = Path(path).stem
        if key in result:
            return
        raw = object_bytes("kaitai-formats", FORMAT_REPO, SCHEMA_REV, path+".ksy")
        value = result[key] = yaml.safe_load(raw)
        for ref in value["meta"].get("imports", []):
            child = ref[1:] if ref.startswith("/") else Path(path).parent/ref
            load(child)
    load(entry)
    return result


def fields(schema):
    # Process contiguous fixed-width prefix only. Dynamic and bit-level fields
    # terminate the prefix, so subsequent fields never receive invented offsets.
    offset, result = 0, {}
    def visit(seq, prefix=""):
        nonlocal offset
        for field in seq:
            if "if" in field or "repeat" in field or "process" in field:
                return False
            name = prefix+field["id"]
            kind = field.get("type")
            size = field.get("size")
            if "contents" in field:
                value = field["contents"]
                width = len(value.encode() if isinstance(value,str) else value)
                operation = "hex"
            elif isinstance(kind,str) and re.fullmatch(r"[us][124](?:le|be)?", kind):
                width = int(kind[1])
                operation = ("readUInt" if kind[0] == "u" else "readInt") + (kind[2:] or schema["meta"]["endian"]).upper()
            elif isinstance(kind,str) and re.fullmatch(r"f[48](?:le|be)?",kind):
                width = int(kind[1])
                operation = ("readFloat" if width == 4 else "readDouble") + (kind[2:] or schema["meta"]["endian"]).upper()
            elif kind == "str" and isinstance(size,int) and field.get("encoding",schema["meta"].get("encoding","")).lower() in {"ascii","utf-8"}:
                width, operation = size, "utf8"
            elif isinstance(kind,str) and kind in schema.get("types", {}):
                nested = schema["types"][kind]
                if nested.get("params") or nested.get("meta") or not nested.get("seq") or (size is not None and not isinstance(size,int)):
                    return False
                start = offset
                if not visit(nested["seq"], name+"."):
                    return False
                if size is not None:
                    if offset > start + size:
                        raise ValueError("Nested fields exceed fixed substream")
                    offset = start + size
                continue
            else:
                return False
            result[name] = (operation,offset,width)
            offset += width
        return True
    visit(schema["seq"])
    return result, offset


def module(layout):
    props = []
    for field,(method, offset, width) in layout.items():
        key = json.dumps(field)
        if method in {"hex","utf8"}:
            expr = f"bytes.toString('{method}', {offset}, {offset+width})"
        elif method.startswith(("readFloat","readDouble")):
            expr = f"bytes.{method}({offset})"
        else:
            expr = f"bytes.{method}({offset}, {width})"
        props.append(key+": "+expr)
    return run("compile", source="module.exports = function(hex) { const bytes = Buffer.from(hex, 'hex'); return {"
               +", ".join(props)+"}; };")


def official(root, schema_id, layouts, fixture):
    runner = root/"schema_oracle.py"
    runner.write_bytes((HERE/runner.name).read_bytes())
    spec = {"module":schema_id, "class":"".join(p.title() for p in schema_id.split("_")), "fields":list(layouts)}
    mounts = ["--ro-bind","/usr","/usr","--ro-bind","/lib","/lib","--ro-bind","/lib64","/lib64",
              "--ro-bind",str(root),"/parser","--ro-bind",str(fixture),"/input","--tmpfs","/tmp","--dev","/dev"]
    status, stdout, stderr, _ = invoke(mounts, ["/usr/bin/python3","-I","/parser/schema_oracle.py"], cwd="/tmp",
                                       stdin=json.dumps(spec).encode(), seconds=10)
    if status:
        raise ValueError(stderr.decode(errors="replace")[-650:])
    return json.loads(stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"runs/universal-ir-kaitai")
    args = parser.parse_args()
    proofs, errors, train = {}, {}, []
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        ksc = tmp/"compiler.cjs"
        fetch_compiler(ksc)
        runtime = object_bytes("ks-python", "kaitai-io/kaitai_struct_python_runtime", RUNTIME, "kaitaistruct.py")
        for path, assets in WORK.items():
            try:
                formats = schemas(path)
                entry = Path(path).name
                schema = formats[entry]
                layout, size = fields(schema)
                if len(layout)<2:
                    raise ValueError("Fewer than two fixed header fields")
                ir = module(layout)
                if ir != unpack(pack(ir)):
                    raise ValueError("IR serialization is lossy")
                root = tmp/entry
                root.mkdir()
                (root/"kaitaistruct.py").write_bytes(runtime)
                compiled = subprocess.run(["node", str(HERE/"compile-ksy.cjs"),str(ksc)],
                    input=json.dumps({"entry":entry,"schemas":formats}),text=True,capture_output=True,timeout=60)
                if compiled.returncode:
                    raise ValueError(compiled.stderr[-800:])
                for name,source in json.loads(compiled.stdout).items():
                    if name != Path(name).name or not name.endswith(".py"):
                        raise ValueError("Unexpected output from upstream compiler")
                    (root/name).write_text(source)
                cases = []
                for project, filename in assets:
                    try:
                        repo, revision = PROJECTS[project]
                        raw = object_bytes(project,repo,revision,filename)
                        fixture = tmp/"asset"
                        fixture.write_bytes(raw)
                        native = official(root,entry,layout,fixture)
                        visible = raw[:size].hex()
                        observed = run("apply-one", ir=ir, args=[visible])
                        if observation(json.dumps(native).encode()) != observation(json.dumps(observed).encode()):
                            raise ValueError("Compiled Kaitai and IR disagree")
                        cases.append({"hex":visible,"value":observed,"repo":repo,"commit":revision,
                                      "path":filename,"sha256":hashlib.sha256(raw).hexdigest()})
                    except (OSError,ValueError,subprocess.SubprocessError) as error:
                        errors[filename] = str(error)
                if len(cases)<2 or len({json.dumps(c["value"],sort_keys=True) for c in cases}) < 2:
                    raise ValueError("Insufficient independent discriminating observations")
                proof = {"entry":entry,"schema_path":path+".ksy","license":schema["meta"].get("license"),"schema_commit":SCHEMA_REV,
                         "fields":list(layout),"prefix_bytes":size,"cases":cases,"ir":ir}
                save(args.out/"programs"/(entry+".json"),json.dumps(proof))
                proofs[entry] = {k:proof[k] for k in ("schema_path","fields","prefix_bytes","license")}
                proofs[entry]["verified"] = len(cases)
                notation = json.dumps(pack(ir),separators=(",",":"))
                for case in cases:
                    prompt = f"Apply the positional lm.pseudo/1 module to one hex input and return its JSON record.\n{notation}\nInput: {case['hex']}"
                    train.append({"id":entry+"-"+case["sha256"][:12], "split":"train","track":"apply_pseudo_binary_header",
                                  "oss_repo":FORMAT_REPO, "oss_commit":SCHEMA_REV,"oss_license":proof["license"],
                                  "fixture":{k:case[k] for k in ("repo","commit","path","sha256")},
                                  "messages":[{"role":"user","content":prompt},{"role":"assistant","content":json.dumps(case["value"])}]})
                print(path, len(layout), len(cases), flush=True)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                errors[path] = str(error)
    # Different images and fonts can share an exact header. Preserve all native
    # receipts while training each distinct program/input pair just once.
    unique = {}
    for row in train:
        key = row["messages"][0]["content"]
        if key in unique:
            if unique[key]["messages"][1] != row["messages"][1]:
                raise ValueError("Identical program/input has conflicting answers")
            unique[key]["additional_fixtures"].append(row["fixture"])
        else:
            unique[key] = {**row,"additional_fixtures":[]}
    train = list(unique.values())
    save(args.out/"train.jsonl",lines(train))
    save(args.out/"audit.json",json.dumps({"qualified":proofs,"exclusions":errors},indent=2))
    print(errors,flush=True)
    return int(not train)


if __name__ == "__main__":
    raise SystemExit(main())
