"""Collect independent native repository pairs on shared upstream cases."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import shutil
import subprocess
import tempfile

from tinker_multimodal.semantic_json import observation
from tinker_multimodal.transform_cli import build_native, invoke

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT = ROOT / "runs/bulk-ports"
PINS = json.loads((HERE / "pins.json").read_text())
TARGET = {"language": "go", "entry": "main.go", "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
          "run_interface": {"kind": "cli", "exports": ["program"]}}
FAMILIES = {
    "patch": ("json-patch-tests", ("python-json-patch", "js-json-patch", "go-json-patch", "ruby-hana")),
    "csv": ("csv-spectrum", ("go", "ruby-csv", "js-csv-parse")),
    "yaml": ("yaml-test-suite", ("yaml-python", "yaml-js", "yaml-go")),
    "toml": ("toml-test", ("tomli", "go-toml", "toml-go-pelletier", "toml-js")),
}
LANGUAGES = {
    "python-json-patch": "python", "js-json-patch": "javascript", "go-json-patch": "go", "ruby-hana": "ruby",
    "go": "go", "ruby-csv": "ruby", "js-csv-parse": "javascript", "yaml-python": "python", "yaml-js": "typescript",
    "yaml-go": "go", "tomli": "python", "go-toml": "go", "toml-go-pelletier": "go", "toml-js": "typescript",
}
CONTRACTS = {
    "patch": "Apply each RFC 6902 patch to its JSON document. Respect ordered mutation, typed comparisons and pointer escaping.",
    "csv": "Decode each CSV document using its first record as the ordered set of header names. Return an array of row objects.",
    "yaml": "Decode every YAML document in each stream, in order, as JSON-compatible structured data.",
}


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(dump(data) + "\n")
    temporary.replace(path)


def store_rows(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text("".join(dump(item) + "\n" for item in data))
    temporary.replace(path)


def checkout(args, pin):
    manifest = PINS[pin]
    paths = [args.cache / pin]
    if "cache" in manifest:
        paths.insert(0, ROOT / "runs" / manifest["cache"])
    return next((path for path in paths if path.is_dir()), paths[-1])


def git(args, pin, *argv):
    return subprocess.check_output(["git", "-C", str(checkout(args, pin)), *argv], timeout=60)


def tree_checkout(args, pin, data):
    if data:
        full = args.cache / f"{pin}-data"
        if full.is_dir():
            return full
    return checkout(args, pin)


def tree_command(args, pin, operation, *, data):
    path = tree_checkout(args, pin, data)
    return subprocess.check_output(["git", "-C", str(path), *operation], timeout=60)


def blob(args, pin, path, *, data=False):
    revision = PINS[pin]["data_revision" if data else "revision"]
    return tree_command(args, pin, ["show", f"{revision}:{path}"], data=data)


def listing(args, pin, *, data=False):
    revision = PINS[pin]["data_revision" if data else "revision"]
    return tree_command(args, pin, ["ls-tree", "-r", "--name-only", revision], data=data).decode().splitlines()


def fetch(args):
    # Fetch only the declared Git objects; generated programs never access Git or the network.
    for family in args.family:
        fixture, engines = FAMILIES[family]
        names = {fixture, *engines}
        if family == "patch":
            names.add("python-json-pointer")
        for name in sorted(names):
            spec = PINS[name]
            path = checkout(args, name)
            path.mkdir(parents=True, exist_ok=True)
            if not (path / ".git").exists() and not (path / "objects").exists():
                subprocess.run(["git", "init", "-q", str(path)], timeout=30, check=True)
            for revision in [spec["revision"], *([spec["data_revision"]] if "data_revision" in spec else [])]:
                status = subprocess.run(["git", "-C", str(path), "cat-file", "-e", revision + "^{commit}"],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
                if status.returncode:
                    subprocess.run(["git", "-C", str(path), "fetch", "-q", "--depth=1", "--filter=blob:none",
                                    "https://github.com/" + spec["repository"] + ".git", revision], check=True, timeout=160)


def json_stream(raw):
    decoder = json.JSONDecoder()
    text = raw.decode()
    values = []
    position = 0
    while text[position:].strip():
        while text[position].isspace():
            position += 1
        value, position = decoder.raw_decode(text, position)
        values.append(value)
    return values


def tag_canon(value):
    if isinstance(value, list):
        return [tag_canon(item) for item in value]
    if not isinstance(value, dict):
        raise ValueError("TOML requires typed leaves")
    if set(value) != {"type", "value"} or not isinstance(value["type"], str):
        return {key: tag_canon(item) for key, item in value.items()}
    tag, data = value["type"], value["value"]
    if tag == "float":
        number = Decimal(data)
        data = str(number.normalize()) if number and number.is_finite() else "0" if number.is_zero() else str(number)
    elif tag == "integer":
        data = str(int(data))
    elif tag.startswith(("datetime", "time")):
        data = re.sub(r"(\.\d*?[1-9])0+(?=[+-]|Z|$)|\.0+(?=[+-]|Z|$)", r"\1", data)
        if data.endswith("Z"):
            data = data[:-1] + "+00:00"
    return {"type": tag, "value": data}


def expected(value):
    return {"ok": True, "value": value}


def case(family, pin, filename, data, result, raw, position=None):
    if family == "toml" and result.get("ok"):
        result = expected(tag_canon(result["value"]))
    identity = sha(dump(data))
    return {"id": f"{family}/{identity[:20]}", "input_sha256": identity, "input": data, "expected": result,
            "upstream": {"repository": PINS[pin]["repository"], "revision": PINS[pin].get("data_revision", PINS[pin]["revision"]),
                         "path": filename, "fixture_sha256": sha(raw), "case": position}}


def cases(args, family):
    pin = FAMILIES[family][0]
    if family == "patch":
        for path in ("spec_tests.json", "tests.json"):
            raw = blob(args, pin, path)
            for index, row in enumerate(json.loads(raw)):
                if row.get("disabled") or "doc" not in row or "patch" not in row:
                    continue
                request = {key: row[key] for key in ("doc", "patch")}
                # The cohort measures ordinary document editing, not security test payloads.
                if any(marker in dump(request) for marker in ("__proto__", "/constructor/prototype")):
                    continue
                output = {"ok": False} if "error" in row else expected(row.get("expected", row["doc"]))
                yield case(family, pin, path, request, output, raw, index)
    elif family == "csv":
        names = set(listing(args, pin))
        for path in sorted(names):
            if not path.startswith("csvs/") or not path.endswith(".csv"):
                continue
            reference = "json/" + PurePosixPath(path).name.removesuffix(".csv") + ".json"
            if reference not in names:
                continue
            raw = blob(args, pin, path)
            yield case(family, pin, path, raw.decode(), expected(json.loads(blob(args, pin, reference))), raw)
    elif family == "yaml":
        names = set(listing(args, pin, data=True))
        for path in sorted(names):
            if not path.endswith("/in.yaml"):
                continue
            base = path.removesuffix("in.yaml")
            raw = blob(args, pin, path, data=True)
            if len(raw) > 16000:
                continue
            if base + "error" in names:
                output = {"ok": False}
            elif base + "in.json" in names:
                output = expected(json_stream(blob(args, pin, base + "in.json", data=True)))
            else:
                continue
            yield case(family, pin, path, raw.decode(), output, raw)
    else:
        index = blob(args, pin, "tests/files-toml-1.0.0").decode().splitlines()
        for filename in index:
            if not filename.endswith(".toml"):
                continue
            path = "tests/" + filename
            raw = blob(args, pin, path)
            try:
                text = raw.decode()
            except UnicodeDecodeError:
                continue  # Request ABI is decoded UTF-8 JSON text.
            if filename.startswith("valid/"):
                output = expected(json.loads(blob(args, pin, path.removesuffix(".toml") + ".json")))
            else:
                output = {"ok": False}
            yield case(family, pin, path, text, output, raw)


def materialize(root, files):
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


def extract(args, pin, files, source_prefix="", dest_prefix=""):
    return {dest_prefix + path.removeprefix(source_prefix): blob(args, pin, path).decode() for path in files}


def exported_go(args, pin, prefix, destination, convention):
    names = [name for name in listing(args, pin) if name.startswith(prefix)
             and name.endswith(".go") and not name.endswith("_test.go") and convention(name.removeprefix(prefix))]
    return extract(args, pin, names, prefix, destination)


def relocate_go(files, root, module):
    """Only make repository-local imports relative for offline GO111MODULE=off Apply."""
    for name, source in list(files.items()):
        if not name.endswith(".go"):
            continue

        def relative(match):
            target = root + (match.group(1) or "").removeprefix("/")
            location = posixpath.relpath(target.rstrip("/"), str(PurePosixPath(name).parent))
            return '"' + ("./" if not location.startswith(".") else "") + location + '"'

        files[name] = re.sub(r'"' + re.escape(module) + r'(/[^"]*)?"', relative, source)


def sandbox(command, root, stdin, *, seconds=20, mounts=()):
    base = ["--ro-bind", "/usr", "/usr", "--ro-bind", str(root), "/input",
            "--tmpfs", "/tmp", "--dev", "/dev"]
    for directory in ("/bin", "/lib", "/lib64"):
        path = Path(directory)
        if path.is_symlink():
            base.extend(["--symlink", os.readlink(path), directory])
        elif path.is_dir():
            base.extend(["--ro-bind", directory, directory])
    status, stdout, stderr, _ = invoke([*base, *mounts], command, cwd="/input", stdin=stdin,
                                      seconds=seconds, memory_mb=1792)
    if status:
        raise ValueError(f"{command[0]} exited {status}: {stderr[:400].decode(errors='replace')}")
    return json.loads(stdout)


def transpile(root, files):
    source = {"compile.cjs": (HERE / "adapters/transpile.cjs").read_text()}
    materialize(root, source)
    compiler = ROOT / "node_modules/typescript"
    if not compiler.is_dir():
        raise ValueError("pinned repository Typescript compiler is unavailable")
    return sandbox(["/usr/bin/node", "compile.cjs"], root, dump(files).encode(), mounts=[
        "--ro-bind", str(compiler.resolve()), "/compiler",
    ])


def go_toml(args, engine):
    if engine == "go-toml":
        files = exported_go(args, engine, "", "toml/", lambda n: "/" not in n)
        files.update(extract(args, engine, ["internal/tz.go"], "", "toml/"))
        files["toml/tag/add.go"] = blob(args, engine, "internal/tag/add.go").decode()
        relocate_go(files, "toml/", "github.com/BurntSushi/toml")
        algorithm = 'var value any; err := toml.Unmarshal([]byte(text),&value); if err != nil {return nil,err}; return tag.Add("",value),nil'
        imports = '"./toml"; "./toml/tag"'
    else:
        files = exported_go(args, engine, "", "toml/", lambda n: "/" not in n or n.startswith(
            ("internal/parserbridge/", "internal/tracker/", "unstable/")) and not n.startswith("unstable/edit/"))
        files["toml/tag/add.go"] = blob(args, engine, "internal/testsuite/add.go").decode()
        relocate_go(files, "toml/", "github.com/pelletier/go-toml/v2")
        files["toml/tag/bridge.go"] = "package testsuite\nfunc Tags(v interface{}) interface{} { return addTag(v) }\n"
        algorithm = 'var value any; err := toml.Unmarshal([]byte(text),&value); if err != nil {return nil,err}; return testsuite.Tags(value),nil'
        imports = '"./toml"; "./toml/tag"'
    files["main.go"] = """package main
import ("encoding/json"; "os"; %s)
func decode(text string) (any,error) { %s }
func main() {
    var inputs []string
    if json.NewDecoder(os.Stdin).Decode(&inputs) != nil { os.Exit(2) }
    outputs := make([]any, 0, len(inputs))
    for _, text := range inputs {
        value,err := decode(text)
        if err != nil { outputs=append(outputs,map[string]any{"ok":false}); continue }
        outputs=append(outputs,map[string]any{"ok":true,"value":value})
    }
    if json.NewEncoder(os.Stdout).Encode(outputs)!=nil { os.Exit(1) }
}
""" % (imports, algorithm)
    return files


def prepare(args, root, family, engine):
    language = LANGUAGES[engine]
    files = {}
    if language == "go":
        if family == "patch":
            files = exported_go(args, engine, "v5/", "patch/", lambda n: "/" not in n or n.startswith("internal/json/"))
            relocate_go(files, "patch/", "github.com/evanphx/json-patch/v5")
        elif family == "csv":
            files = exported_go(args, engine, "src/encoding/csv/", "csv/", lambda n: "/" not in n)
        elif family == "yaml":
            files = exported_go(args, engine, "", "yaml/", lambda n: "/" not in n)
        if family == "toml":
            files = go_toml(args, engine)
        else:
            files["main.go"] = (HERE / "adapters" / f"{family}.go").read_text()
        files["LICENSE"] = blob(args, engine, PINS[engine]["notice"]).decode()
        materialize(root, files)
        exe = build_native(root, TARGET)
        path = root / "program"
        path.write_bytes(exe)
        path.chmod(0o555)
        return files, ["/input/program"], [], sha(exe)
    if language == "python":
        if engine == "python-json-patch":
            files = extract(args, engine, ["jsonpatch.py"])
            files["jsonpointer.py"] = blob(args, "python-json-pointer", "jsonpointer.py").decode()
            files["LICENSE.jsonpointer"] = blob(args, "python-json-pointer", "LICENSE.txt").decode()
        elif engine == "yaml-python":
            files = extract(args, engine, [p for p in listing(args, engine) if p.startswith("lib/yaml/") and p.endswith(".py")], "lib/")
        elif engine == "tomli":
            files = extract(args, engine, [p for p in listing(args, engine) if p.startswith("src/tomli/") and p.endswith(".py")], "src/")
            files["burntsushi.py"] = blob(args, engine, "tests/burntsushi.py").decode()
        files["main.py"] = (HERE / "adapters/python.py").read_text()
        command = ["/usr/bin/python3", "-B", "main.py", family]
        mounts = []
    elif language == "ruby":
        if family == "patch":
            files = extract(args, engine, ["lib/hana.rb"], "lib/")
        else:
            files = extract(args, engine, [p for p in listing(args, engine) if p.startswith("lib/") and p.endswith(".rb")], "lib/")
        files["main.rb"] = (HERE / "adapters/ruby.rb").read_text()
        ruby = shutil.which("ruby")
        if not ruby or not Path("/nix/store").is_dir():
            raise ValueError("Ruby runtime and its pinned Nix closure are not installed")
        command = [str(Path(ruby).resolve()), "main.rb", family]
        mounts = ["--ro-bind", "/nix/store", "/nix/store"]
    else:
        if family == "patch":
            selected = [p for p in listing(args, engine) if p.startswith("commonjs/") and p.endswith(".js")]
            files = extract(args, engine, ["index.js", *selected], "", "patch/")
        elif family == "csv":
            prefix = "packages/csv-parse/dist/cjs/"
            files = extract(args, engine, [p for p in listing(args, engine) if p.startswith(prefix) and p.endswith(".cjs")],
                            prefix, "csv/")
        else:
            prefix = family + "/"
            selected = [p for p in listing(args, engine) if p.startswith("src/") and p.endswith(".ts")]
            original = extract(args, engine, selected, "src/", prefix)
            files = transpile(root, original)
        files["main.cjs"] = (HERE / "adapters/javascript.cjs").read_text()
        command = ["/usr/bin/node", "main.cjs", family]
        mounts = []
    files["LICENSE"] = blob(args, engine, PINS[engine]["notice"]).decode()
    materialize(root, files)
    return files, command, mounts, sha(Path(command[0]).read_bytes())


def normalize(family, result):
    if not isinstance(result, dict) or type(result.get("ok")) is not bool:
        raise ValueError("invalid native observation envelope")
    if not result["ok"]:
        return {"ok": False}
    return expected(tag_canon(result["value"]) if family == "toml" else result["value"])


def same(left, right):
    return observation(dump(left).encode()) == observation(dump(right).encode())


def native_batch(run, family, batch):
    try:
        payload = dump([row["input"] for row in batch]).encode()
        first, second = run(payload), run(payload)
        outcomes = []
        for row, left, right in zip(batch, first, second, strict=True):
            value = normalize(family, left)
            outcomes.append({
                "id": row["id"], "observed": value, "runtime_error": left.get("error"),
                "deterministic": same(value, normalize(family, right)), "upstream_match": same(value, row["expected"]),
            })
        return outcomes
    except (ValueError, KeyError, TypeError, ArithmeticError, subprocess.SubprocessError) as error:
        if len(batch) == 1:
            return [{"id": batch[0]["id"], "observed": None, "runtime_error": str(error)[-500:],
                     "deterministic": False, "upstream_match": False}]
        middle = len(batch) // 2
        return native_batch(run, family, batch[:middle]) + native_batch(run, family, batch[middle:])


def native(args, family, engine, panel, identity):
    dest = args.out / family / engine
    dest.mkdir(parents=True, exist_ok=True)
    receipt = dest / "native.json"
    if receipt.is_file():
        value = json.loads(receipt.read_text())
        if value["identity"] == identity and len(value["outcomes"]) == len(panel):
            return value
    with tempfile.TemporaryDirectory() as tmp:
        files, command, mounts, binary = prepare(args, Path(tmp), family, engine)
        outcomes = []
        checkpoint = dest / "batches" / identity
        checkpoint.mkdir(parents=True, exist_ok=True)

        def invoke_native(payload):
            return sandbox(command, Path(tmp), payload, mounts=mounts)

        for offset in range(0, len(panel), 64):
            batch = panel[offset:offset + 64]
            saved = checkpoint / f"{offset}.json"
            if saved.is_file():
                batch_outcomes = json.loads(saved.read_text())
                if [row["id"] for row in batch_outcomes] != [row["id"] for row in batch]:
                    raise ValueError(f"{engine}: checkpoint inputs differ at offset {offset}")
            else:
                batch_outcomes = native_batch(invoke_native, family, batch)
                save(saved, batch_outcomes)
            outcomes.extend(batch_outcomes)
    if family != "toml":
        save(dest / "source-files.json", files)
    evidence = {"identity": identity, "repository": PINS[engine]["repository"], "revision": PINS[engine]["revision"],
                "language": LANGUAGES[engine], "binary_sha256": binary,
                "source_file_sha256": {name: sha(text) for name, text in files.items()}, "outcomes": outcomes}
    save(receipt, evidence)
    return evidence


def masked_panel(records):
    unique = {}
    disagreements = set()
    for row in records:
        key = row["input_sha256"]
        if key in unique and not same(unique[key]["expected"], row["expected"]):
            disagreements.add(key)
        unique.setdefault(key, row)
    return [row for key, row in unique.items() if key not in disagreements], len(disagreements)


def verify_family(args, family):
    all_records = list(cases(args, family))
    panel, conflicts = masked_panel(all_records)
    if not panel:
        raise ValueError(f"{family}: no usable cases")
    identity = sha(dump([PINS, panel, {str(path.relative_to(HERE)): sha(path.read_bytes())
                                      for path in [Path(__file__), *(HERE / "adapters").iterdir()]}]))
    root = args.out / family
    root.mkdir(exist_ok=True, parents=True)
    store_rows(root / "panel.jsonl", panel)
    engines = {}
    failures = {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(native, args, family, engine, panel, identity): engine
                   for engine in FAMILIES[family][1]}
        for future in as_completed(futures):
            name = futures[future]
            try:
                engines[name] = future.result()
                print(f"{family}/{name}: {sum(r['upstream_match'] for r in engines[name]['outcomes'])}/{len(panel)}", flush=True)
            except Exception as error:
                failures[name] = f"{type(error).__name__}: {str(error)[-900:]}"
                print(f"{family}/{name}: {failures[name]}", flush=True)
    pairs = {}
    for first, second in combinations(sorted(engines), 2):
        result = [left["id"] for left, right in zip(engines[first]["outcomes"], engines[second]["outcomes"], strict=True)
                  if left["upstream_match"] and right["upstream_match"] and left["deterministic"] and right["deterministic"]]
        pairs[f"{first}/{second}"] = {"cases": len(result), "case_ids": result}
    stats = {"upstream_records": len(all_records), "unique_cases": len(panel), "conflicting_inputs_excluded": conflicts,
             "engines": {name: {"matched": sum(r["upstream_match"] and r["deterministic"] for r in evidence["outcomes"]),
                                "language": evidence["language"], "binary_sha256": evidence["binary_sha256"]}
                         for name, evidence in engines.items()},
             "pairs": pairs, "failures": failures}
    save(root / "report.json", stats)
    return stats


def build(args):
    args.out.mkdir(parents=True, exist_ok=True)
    notice_dir = args.out / "notices"
    notice_dir.mkdir(exist_ok=True)
    reports = {family: json.loads((args.out / family / "report.json").read_text())
               for family in FAMILIES if family not in args.family and (args.out / family / "report.json").is_file()}
    for family in args.family:
        reports[family] = verify_family(args, family)
    for name, pin in PINS.items():
        path = checkout(args, name)
        if path.exists():
            (notice_dir / name).write_bytes(blob(args, name, pin["notice"]))
    for name, supplement in (("yaml-go", "NOTICE"), ("ruby-csv", "COPYING"), ("tomli", "LICENSE-HEADER")):
        if checkout(args, name).exists():
            (notice_dir / f"{name}.{supplement}").write_bytes(blob(args, name, supplement))
    save(args.out / "report.json", {
        "families": reports, "pins": PINS,
        "distinct_case_inputs": sum(meta["unique_cases"] for meta in reports.values()),
        "native_programs": sum(len(meta["engines"]) for meta in reports.values()),
        "distinct_implementation_repo_pairs": sum(sum(pair["cases"] > 0 for pair in meta["pairs"].values())
                                                  for meta in reports.values()),
        "qualified_pair_case_comparisons": sum(sum(pair["cases"] for pair in meta["pairs"].values())
                                               for meta in reports.values()),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fetch", "collect"))
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--cache", type=Path, default=DEFAULT / "sources")
    parser.add_argument("--family", choices=FAMILIES, nargs="+", default=list(FAMILIES))
    args = parser.parse_args()
    {"fetch": fetch, "collect": build}[args.phase](args)


if __name__ == "__main__":
    main()
