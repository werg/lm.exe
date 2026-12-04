"""Reproduce the six complete upstream Open Location Code runtime packages and native fixture panels."""
import base64
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "training"))
from tinker_multimodal import transform_script
from tinker_multimodal.transform_cli import build_native, observe

OUT = ROOT / "runs/location-code-ports"
SOURCE = {"repo": "https://github.com/google/open-location-code", "revision": "83986da0156bbf51fba33d0327d8ca4b7f955c89", "license": "Apache-2.0"}
HELD = {"repo": "https://github.com/eggert/tz", "revision": "115529ec750b60d9e1f29212f1cb9b842c83ef82", "license": "Public-Domain"}
PACKAGES = {
    "python": ("python", ["openlocationcode/__init__.py", "openlocationcode/openlocationcode.py"], "main.py"),
    "javascript": ("js/src", ["openlocationcode.js"], "main.cjs"),
    "ruby": ("ruby", ["lib/plus_codes.rb", "lib/plus_codes/code_area.rb", "lib/plus_codes/open_location_code.rb"], "main.rb"),
    "go": ("go", ["olc.go", "shorten.go", "decode.go", "encode.go"], "main.go"),
    "c": ("c/src", ["olc.c", "olc.h", "olc_private.h"], "main.c"),
    "cpp": ("cpp", ["codearea.cc", "codearea.h", "openlocationcode.cc", "openlocationcode.h"], "main.cc"),
}
BUILDS = {
    "go": ["/tool/go/bin/go", "build", "-trimpath", "-o", "/out/program", "."],
    "c": ["/usr/bin/cc", "-O2", "-static", "main.c", "lib/olc.c", "-o", "/out/program", "-lm"],
    "cpp": ["/usr/bin/c++", "-std=c++17", "-O2", "-static", "main.cc", "lib/openlocationcode.cc", "lib/codearea.cc", "-o", "/out/program"],
}


def checkout(pin, local):
    if not local.exists():
        local.parent.mkdir(exist_ok=True, parents=True)
        subprocess.run(["git", "init", "-q", str(local)], check=True)
    if subprocess.run(["git", "-C", str(local), "cat-file", "-e", pin["revision"] + "^{commit}"], capture_output=True).returncode:
        subprocess.run(["git", "-C", str(local), "fetch", "--quiet", "--depth=1", pin["repo"], pin["revision"]], check=True)
    return local


def content(repo, pin, path):
    return subprocess.check_output(["git", "-C", str(repo), "show", pin["revision"] + ":" + path]).decode()


def files(repo, lang):
    directory, paths, entry = PACKAGES[lang]
    prefix = "olc/" if lang == "go" else ("lib/" if lang in ("c", "cpp") else "")
    return {entry: (HERE / "adapters" / entry).read_text(), "LICENSE": content(repo, SOURCE, "LICENSE"),
            **{prefix + p: content(repo, SOURCE, f"{directory}/{p}") for p in paths}}


def contract(lang):
    return {"language": lang, "entry": PACKAGES[lang][2], "build_cmd": BUILDS.get(lang, []),
            "run_interface": {"kind": "cli", "exports": ["program"]}}


def encode(raw):
    return base64.b64encode(raw).decode()


def decode(raw):
    return base64.b64decode(raw, validate=True).decode()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n").encode()


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fp:
        fp.write(data)
    Path(fp.name).replace(path)


def key(value):
    return sha256(json_bytes(value)).hexdigest()


def panels(repo, tz):
    items = {}
    def add(op, fields, answer, origin):
        query = "\t".join([op, *fields])
        if query in items:
            if items[query]["answer"] != answer:
                raise ValueError(f"contradictory upstream example {origin}")
            items[query]["origin"].append(origin)
        else:
            items[query] = {"op": op, "query": query, "answer": answer, "origin": [origin]}
    for filename in ("encoding.csv", "decoding.csv", "validityTests.csv", "shortCodeTests.csv"):
        for n, line in enumerate(content(repo, SOURCE, "test_data/" + filename).splitlines(), 1):
            if not line.strip() or line.startswith("#"):
                continue
            r = next(csv.reader([line]))
            origin = f"test_data/{filename}:{n}"
            if filename == "encoding.csv":
                add("encode", [r[0], r[1], r[4]], r[5], origin)
            elif filename == "decoding.csv":
                bounds = [str(round(Decimal(v) * scale)) for v, scale in zip(r[2:6], (25000000, 8192000) * 2)]
                add("decode", r[:1], "\t".join([r[1], *bounds]), origin)
            elif filename == "validityTests.csv":
                add("validity", r[:1], "\t".join(str(int(v == "true")) for v in r[1:]), origin)
            else:
                if r[4] in ("B", "S"):
                    add("shorten", r[:3], r[3], origin)
                if r[4] in ("B", "R"):
                    add("recover", [r[3], r[1], r[2]], r[0], origin)
    official = sorted(items.values(), key=lambda item: key(item["query"]))
    def angle(text, width):
        body = text[1:]
        degrees = int(body[:width]) + int(body[width:width + 2]) / 60
        if body[width + 2:]:
            degrees += int(body[width + 2:]) / 3600
        return str(-degrees if text.startswith("-") else degrees)
    held = []
    for line in content(tz, HELD, "zone1970.tab").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        _, raw, zone, *_ = line.split("\t")
        a, b = re.fullmatch(r"([+-]\d+)([+-]\d+)", raw).groups()
        query = "\t".join(["encode", angle(a, 2), angle(b, 3), "10"])
        if query not in items:
            held.append({"op": "encode", "query": query, "origin": ["zone1970.tab:" + zone]})
    return official, held


def capture(group, program):
    case = {"argv": [], "stdin": encode(("\n".join(r["query"] for r in group) + "\n").encode())}
    actual, _ = observe(case, program)
    if actual["exit"] or actual["stderr"] or actual["world_sha256"] != case["initial_world_sha256"]:
        raise ValueError(f"unsuccessful native capture {actual['exit']}: {decode(actual['stderr'])[:800]}")
    values = decode(actual["stdout"]).splitlines()
    if len(values) != len(group):
        raise ValueError("the adapter did not produce exactly one result per input")
    return values, actual["world_sha256"]


def run_engine(lang, tree, items, dest):
    for path, body in tree.items():
        p = dest / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    spec = contract(lang)
    program = build_native(dest, spec) if spec["build_cmd"] else transform_script.prepare(dest, spec)
    answers = {}
    for start in range(0, len(items), 48):
        group = items[start:start + 48]
        values, world = capture(group, program)
        repeated, check_world = capture(group, program)
        if values != repeated or world != check_world:
            raise ValueError(f"non-repeatable {lang} capture")
        answers.update((r["query"], value) for r, value in zip(group, values))
    return answers, world


def collect():
    repo = checkout(SOURCE, OUT / "upstream")
    tz = checkout(HELD, ROOT / "runs/transform-sources/tz")
    official, held = panels(repo, tz)
    results, failures, reports = {}, {}, {}
    sources = {}
    for lang in PACKAGES:
        tree = sources[lang] = files(repo, lang)
        stamp = key([tree, official, held, contract(lang), sha256(Path(__file__).read_bytes()).hexdigest()])
        receipt = OUT / "native" / (lang + ".json")
        try:
            old = json.loads(receipt.read_bytes()) if receipt.is_file() else {}
            if old.get("stamp") != stamp or key(old.get("answers")) != old.get("answers_sha256"):
                with tempfile.TemporaryDirectory() as work:
                    answers, world = run_engine(lang, tree, official + held, Path(work))
                old = {"stamp": stamp, "answers_sha256": key(answers), "answers": answers, "world": world}
                save(receipt, json_bytes(old))
            results[lang] = old["answers"]
            reports[lang] = {"tree_sha256": key(tree), "observations_sha256": key(results[lang]), "world": old["world"],
                             "disagreements": [r["origin"] for r in official if results[lang][r["query"]] != r["answer"]]}
            print(lang, "observed", len(results[lang]), "upstream mismatches", len(reports[lang]["disagreements"]), flush=True)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            failures[lang] = str(exc)
            print(lang, str(exc), flush=True)
    save(OUT / "native-report.json", json_bytes({"languages": reports, "failures": failures}))
    return sources, official, held, results, reports


if __name__ == "__main__":
    collect()
