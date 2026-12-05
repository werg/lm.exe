"""Collect pinned native peer packages, upstream tests, and sandbox-verified port lessons.

Run from the repo root with PYTHONPATH=training and the training Python environment.
The default output under runs/reference-oss-ports contains the Stage 5 registry
fragment, notices, public/private interactive tests, and verified replay traces.
Native divergences stay in the per-family private reports for future work.
"""
import argparse
import ast
import base64
from collections import Counter
import hashlib
import io
import ipaddress
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
import zlib
from urllib.request import urlopen

import adapters
from context_admission import qualify
from tinker_multimodal import repo_snapshot, transform_cli, transform_script
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.semantic_json import observation

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/operator_portfolio"))
from ledger import lineages, require_training_lineages, require_train_language
PINS = json.loads(Path(__file__).with_name("pins.json").read_text())
NOTICE = re.compile(r"(licen[cs]e|copying|notice|copyright)(?:[._-].*)?$", re.I)
ENTRY = {"javascript": "main.mjs", "python": "main.py", "ruby": "main.rb", "go": "main.go"}
FAMILIES = {
    "json5": ("pyjson5", "json5js"),
    "punycode": ("simpleidn", "punycode-js"),
    "levenshtein": ("leven-js", "leven-go"),
    "mime-accept": ("falcon-mimeparse", "negotiator"),
    "pep440": ("packaging-py", "pep440"),
    "html-entities": ("he-js", "html-ruby"),
    "ip-address": ("ip-py", "ip-js"),
    "lz-base64": ("lz-modern", "lz-js"),
}
FIRST_FAMILIES = tuple(FAMILIES)
FAMILIES.update({
    "crc32-stream": ("crc-ruby", "crc-js"),
    "crockford-integer": ("crockford-py", "crockford-ruby"),
    "shell-words": ("shellquote-js", "shellquote-go"),
    "dbf-file-read": ("dbf-py", "node-dbf"),
})
SCOPE = {
    "dbf-file-read": "Each request contains a dBase table file path, zero-based active record offset, and "
        "record limit. Read the file, skipping deleted records. Return the ordered active row range as objects keyed "
        "by native field names. Include only C, N and F fields, with Latin-1 character decoding. Return an error if "
        "the table cannot be read. The fixture panel is scoped to the common projected results.",
    "crc32-stream": "Each request contains a binary file path and a positive chunk length in bytes. "
        "Read that file in binary mode using consecutive chunks up to that length. Preserve CRC-32 "
        "ISO-HDLC state between reads. Return one unsigned 32-bit rolling checksum after each nonempty read.",
    "crockford-integer": "Each request contains a method, a string and options. For encode, interpret "
        "the string as a base 10 nonnegative integer and encode in Crockford Base32 with optional "
        "right-aligned hyphen grouping via split. For decode, return a base 10 decimal string. "
        "Normalize maps allowed aliases to uppercase without hyphens. Return an error for invalid values.",
    "shell-words": "Split each request's one shell word-list string into a JSON array of decoded words. "
        "Match the shared quoting, adjacency, whitespace and escaping behavior for ordinary words. "
        "Do not execute the string or expand operators, environment variables, or globs.",
    "json5": "Each request contains one JSON5 document as a string. Parse it with native JSON5 defaults. "
        "Represent arrays as [\"array\", [...recursive members...]], objects as [\"object\", {key: recursiveMember}], "
        "finite scalars as [\"scalar\", value], and nonfinite numbers as [\"nonfinite\", \"NaN\"| \"Infinity\"| \"-Infinity\"]. "
        "Return a parse failure as {\"error\":true}.",
    "punycode": "Each request contains an operation ('encode' or 'decode') and one string. Apply the raw "
        "RFC 3492 Bootstring transform. Return the resulting string or {\"error\":true} for malformed input.",
    "levenshtein": "Each request contains two strings. Compute their exact uncapped Levenshtein distance "
        "with unit-cost insertion, deletion and substitution. Shared cases use ASCII or BMP code points.",
    "mime-accept": "Each request contains the available media types in preference order and an HTTP Accept "
        "field value. Return the shared preferred type or null when no type qualifies. Qualify against the supplied "
        "fixtures. They cover shared wildcard, quality and specificity behavior.",
    "html-entities": "Each request contains a string of HTML text. Decode the shared named and numeric "
        "character references in text content, preserving ordinary text and leaving unknown references intact.",
    "ip-address": "Each request contains an IPv4 or IPv6 address string. Return network-order packed octets "
        "as a JSON array, or an error for malformed input in the common grammar.",
    "lz-base64": "Each request contains an operation ('encode' or 'decode') and text. Apply the LZ-String "
        "Base64 codec, retaining the native string representation including Base64 padding.",
    "pep440": "Each request contains one string. Return its canonical PEP 440 version text, or null when the string is invalid.",
}


def run(argv, cwd):
    env = dict(os.environ, GOMAXPROCS="2", UV_CONCURRENT_BUILDS="1", UV_CONCURRENT_DOWNLOADS="1",
               UV_CONCURRENT_INSTALLS="1", UV_NO_PROGRESS="1", npm_config_audit="false", npm_config_fund="false")
    return subprocess.check_output(argv, cwd=cwd, env=env, stderr=subprocess.PIPE, timeout=100)


def encode(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()


def save(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(raw)
    temporary.replace(path)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def b64(raw):
    return base64.b64encode(raw).decode()


def pin(name):
    repository, commit, license_, _, _ = PINS[name]
    return {"repo": f"https://github.com/{repository}", "revision": commit, "license": license_}


def checkout(sources, name):
    home = sources / name
    home.mkdir(parents=True, exist_ok=True)
    if not (home / ".git").exists():
        run(["git", "init", "-q"], home)
    commit = pin(name)["revision"]
    try:
        run(["git", "cat-file", "-e", commit + "^{commit}"], home)
    except subprocess.CalledProcessError:
        run(["git", "fetch", "--depth=1", pin(name)["repo"], commit], home)
    run(["git", "checkout", "-q", "--detach", commit], home)
    return home


def paths(home, name):
    return run(["git", "ls-tree", "-r", "--name-only", pin(name)["revision"]], home).decode().splitlines()


def at(home, name, path):
    return run(["git", "show", f"{pin(name)['revision']}:{path}"], home)


def ns_notices(home, name):
    return {path: at(home, name, path) for path in paths(home, name) if "/" not in path and NOTICE.fullmatch(path)}


def contract(name):
    language = PINS[name][3]
    return {"language": language, "entry": ENTRY[language],
            "build_cmd": ["/tool/go/bin/go", "build", "-p", "2", "-o", "/out/program", "."] if language == "go" else [],
            "run_interface": {"kind": "cli", "exports": ["program"]}}


def tar_files(package, prefix):
    with tarfile.open(fileobj=io.BytesIO(package), mode="r:gz") as archive:
        return {member.name.removeprefix(prefix): archive.extractfile(member).read()
                for member in archive.getmembers() if member.isfile() and member.name.startswith(prefix)}


def closure(home, name):
    language = PINS[name][3]
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        if language == "javascript":
            published = {"pep440": "@renovatebot/pep440@6.0.1", "node-dbf": "node-dbf@0.4.0"}
            package = [published[name]] if name in published else ["--offline"]
            npm = run(["npm", "pack", "--ignore-scripts", "--json", "--pack-destination", str(work), *package], home)
            archive = (work / json.loads(npm)[0]["filename"]).read_bytes()
            files = tar_files(archive, "package/")
            installation = "published npm package verified against tagged source" if name == "pep440" else "npm pack of the pinned tree"
            if name == "node-dbf":
                integrity = "8bc727dc6cbea6636357d1bab87fd94aacd7a93a11ed9cb737eed5c67bd3e9deee9a537bc9b9fb4f57c6775abf89c5a8e07291ea29cd2aa37d848239c3310274"
                if hashlib.sha512(archive).hexdigest() != integrity:
                    raise ValueError(f"{name}: published npm pack changed")
                files = {path: raw for path, raw in files.items() if not path.startswith(("test/", "bin/"))}
                files.update({path: at(home, name, path) for path in ("src/parser.js", "src/header.js")})
                installation = "published npm reader runtime by registry integrity and gitHead, plus pinned source modules"
        elif language == "python":
            if name == "dbf-py":
                url = ("https://files.pythonhosted.org/packages/4c/94/51349e43503e30ed7b4ecfe68a8809cdb58f722c0feb79d18b1f1e36fe74/"
                       "dbfread-2.0.7-py2.py3-none-any.whl")
                with urlopen(url, timeout=30) as response:
                    archive = response.read()
                if sha(archive) != "f604def58c59694fa0160d7be5d0b8d594467278d2bb6a47d46daf7162c84cec":
                    raise ValueError(f"{name}: published wheel integrity changed")
                installation = "runtime import of the published wheel, verified against the pinned source"
            else:
                run(["uv", "build", "--wheel", "--out-dir", str(work), str(home)], work)
                wheel, = work.glob("*.whl")
                archive = wheel.read_bytes()
                installation = "runtime import of wheel contents built from the pinned tree"
            with zipfile.ZipFile(io.BytesIO(archive)) as package:
                files = {path: package.read(path) for path in package.namelist()
                         if not path.endswith("/") and ".dist-info/" not in path}
        elif language == "ruby":
            gem = work / "package.gem"
            spec, = home.glob("*.gemspec")
            run(["gem", "build", spec.name, "--output", str(gem)], home)
            archive = gem.read_bytes()
            with tarfile.open(gem) as package:
                files = tar_files(package.extractfile("data.tar.gz").read(), "")
            installation = "runtime require of gem contents built from the pinned tree"
        else:
            files = {path: at(home, name, path) for path in paths(home, name)
                     if path in {"go.mod", "go.sum", "License.txt", "LICENSE", "README.md", "README"}
                     or ("/" not in path and path.endswith(".go") and not path.endswith("_test.go"))}
            installation = "offline native build and import of the pinned runtime source"
    tracked = set(paths(home, name))
    for path, raw in files.items():
        original = "src/" + path if name in {"packaging-py", "lz-modern"} else path
        if name == "pep440" and path == "package.json":
            metadata = json.loads(raw)
            if metadata["version"] != "6.0.1":
                raise ValueError(f"{name}: published package version changed")
            committed = json.loads(at(home, name, original))
            committed.pop("packageManager")
            committed["scripts"].pop("prepare")
            if {**metadata, "version": committed["version"]} == committed:
                continue
        if name == "node-dbf" and path in {"lib/parser.js", "lib/header.js"}:
            # Compiled release files are bound by the distribution integrity above.
            continue
        if original not in tracked or at(home, name, original) != raw:
            raise ValueError(f"{name}: packed file differs from pinned runtime source: {path}")
    notices = ns_notices(home, name)
    if not notices:
        raise ValueError(f"{name}: missing upstream notice")
    tree = {"upstream/" + path: raw for path, raw in files.items()}
    tree.update(notices)
    if name == "pep440":
        tree.update({"upstream/" + path: raw for path, raw in notices.items()})
    encode_adapter = adapters.program if any(name in FAMILIES[family] for family in FIRST_FAMILIES) else adapters.stateful_program
    tree[ENTRY[language]] = encode_adapter(name, language).encode()
    return tree, {"name": name, **pin(name), "installation": installation, "files": sorted(files),
                  "runtime_tree_bytes": sum(map(len, tree.values())),
                  "closure_sha256": sha(encode({path: sha(raw) for path, raw in tree.items()}))}


JS_LITERAL = r"""'(?:[^'\\]|\\.)*'"""
GO_LITERAL = r'''"(?:[^"\\]|\\.)*"'''


def fixtures(homes, family):
    ordinals = Counter()

    def records(name, path, pairs):
        digest = sha(at(homes[name], name, path))
        for request, expected in pairs:
            index = ordinals[name, path]
            ordinals[name, path] += 1
            yield {"origin": name, "path": path, "index": index,
                   "fixture_sha256": digest, "request": request, "upstream_expected": expected}

    def fixture(name, path):
        return at(homes[name], name, path).decode()

    if family == "json5":
        home = homes["json5-tests"]
        for path in paths(home, "json5-tests"):
            suffix = Path(path).suffix
            if "/" in path and not path.startswith("todo/") and suffix in {".json", ".json5", ".txt", ".js"}:
                yield from records("json5-tests", path, [([fixture("json5-tests", path)], {"valid": suffix in {".json", ".json5"}})])
    elif family == "punycode":
        path = "tests/tests.js"
        raw = fixture("punycode-js", path).split("'domains':")[0]
        for decoded, encoded in re.findall(rf"'decoded':\s*({JS_LITERAL}),\s*'encoded':\s*({JS_LITERAL})", raw):
            text = ast.literal_eval(decoded)
            text = text.encode("utf-16", "surrogatepass").decode("utf-16", "surrogatepass")
            value = ast.literal_eval(encoded)
            yield from records("punycode-js", path, [(["encode", text], {"value": value}), (["decode", value], {"value": text})])
    elif family == "levenshtein":
        name, path = "leven-js", "test.js"
        matches = re.findall(rf"assert.equal\(leven\(({JS_LITERAL}),\s*({JS_LITERAL})\),\s*(\d+)\)", fixture(name, path))
        yield from records(name, path, [([ast.literal_eval(a), ast.literal_eval(b)], {"value": int(n)}) for a, b, n in matches])
        name, path = "leven-go", "levenshtein_test.go"
        matches = re.findall(rf"\{{({GO_LITERAL}),\s*({GO_LITERAL}),\s*(\d+)\}}", fixture(name, path))
        yield from records(name, path, [([json.loads(a), json.loads(b)], {"value": int(n)}) for a, b, n in matches])
    elif family == "mime-accept":
        name, path = "falcon-mimeparse", "testdata.json"
        yield from records(name, path, [(row[0], {"value": row[1] or None}) for row in json.loads(fixture(name, path))["best_match"]])
        name, path = "negotiator", "test/mediaType.js"
        text = fixture(name, path)
        for header, body in re.findall(rf"whenAccept\(({JS_LITERAL}), function \(\) \{{(.*?)\n  \}}\)", text, re.S):
            matches = re.findall(rf"this\.negotiator\.mediaType\((\[[^\]\n]+\])\), ({JS_LITERAL}|undefined)", body)
            for types, result in matches:
                yield from records(name, path, [([ast.literal_eval(types), ast.literal_eval(header)],
                                                 {"value": None if result == "undefined" else ast.literal_eval(result)})])
    elif family == "html-entities":
        name, path = "html-ruby", "spec/decoding_spec.rb"
        quoted = r'(?:"(?:[^"\\]|\\.)*"|' + JS_LITERAL + ')'
        matches = re.findall(rf"expect\(codec.decode\(({quoted})\)\)\s*\.to eq\(({quoted})\)", fixture(name, path))
        yield from records(name, path, [([ast.literal_eval(a)], {"value": ast.literal_eval(b)}) for a, b in matches])
        name, path = "he-js", "tests/tests.js"
        matches = re.findall(rf"he.decode\(({JS_LITERAL})\),\s*({JS_LITERAL}),", fixture(name, path))
        yield from records(name, path, [([ast.literal_eval(a)], {"value": ast.literal_eval(b)}) for a, b in matches])
    elif family == "ip-address":
        name, path = "ip-js", "test/ipaddr.test.js"
        text = fixture(name, path)
        literals = re.findall(rf"(?:parse|isValid|isIPv4|isIPv6)\(({JS_LITERAL})\)", text)
        yield from records(name, path, [([ast.literal_eval(value)], None) for value in literals])
        name, path = "ip-py", "test_ipaddress.py"
        literals = re.findall(rf"(?:ip_address|IPv4Address|IPv6Address)\(({JS_LITERAL})\)", fixture(name, path))
        yield from records(name, path, [([ast.literal_eval(value)], None) for value in literals])
    elif family == "lz-base64":
        name, path = "lz-modern", "src/tests/test_encodings.py"
        module = ast.parse(fixture(name, path))
        vectors = {}
        for statement in module.body:
            if isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Name):
                key = statement.targets[0].id
            elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
                key = statement.target.id
            else:
                continue
            if key in {"INPUTS", "JS_BASE64"}:
                vectors[key] = ast.literal_eval(statement.value)
        pairs = zip(vectors["INPUTS"], vectors["JS_BASE64"], strict=True)
        for plain, compressed in pairs:
            yield from records(name, path, [(["encode", plain], {"value": compressed}), (["decode", compressed], {"value": plain})])
        for path in ("README.md", "package.json", "bower.json", "typings/lz-string.d.ts", "bin/bin.js"):
            yield from records("lz-js", path, [(["encode", fixture("lz-js", path)], None)])
        for path in ("README.md", "pyproject.toml", "src/lzstring/__init__.py"):
            yield from records(name, path, [(["encode", fixture(name, path)], None)])
    elif family == "dbf-file-read":
        for name, prefix in (("node-dbf", "test/fixtures/"), ("dbf-corp", "test/fixtures/")):
            for path in paths(homes[name], name):
                if not path.startswith(prefix) or not path.endswith(".dbf") or "corrupt" in path:
                    continue
                raw = at(homes[name], name, path)
                if len(raw) > 16000:
                    continue
                header_rows = int.from_bytes(raw[4:8], "little")
                asset = f"inputs/assets/{sha(raw)[:16]}.dbf"
                batches = [(0, 3)] if header_rows < 6 else [(0, 3), (3, 3)]
                for skip, count in batches:
                    for record in records(name, path, [([asset, skip, count], None)]):
                        yield {**record, "assets": {asset: b64(raw)}}
    elif family == "crc32-stream":
        name = "crc-js"
        files = ("types/tsconfig.json", "types/index.d.ts", "crc32.js", "crc32c.js", "test.js",
                 "bin/crc32.njs", "misc/bits.js", "misc/table.js", "test_files/uccat.txt", "README.md")
        for path in files:
            raw = at(homes[name], name, path)
            chunk = 1021 if len(raw) > 4000 else 257
            values = [zlib.crc32(raw[:end]) for end in range(chunk, len(raw), chunk)]
            values.append(zlib.crc32(raw))
            asset = f"inputs/assets/{sha(raw)[:16]}.bin"
            for record in records(name, path, [([asset, chunk], {"value": values})]):
                yield {**record, "assets": {asset: b64(raw)}}
    elif family == "crockford-integer":
        name, path = "crockford-py", "test.py"
        module = ast.parse(fixture(name, path))
        for statement in ast.walk(module):
            if not isinstance(statement, ast.Call) or not isinstance(statement.func, ast.Attribute):
                continue
            method = statement.func.attr
            if method == "assertEqual":
                candidate, outcome = statement.args
                if not isinstance(candidate, ast.Call):
                    continue
                op, argument, keywords = candidate.func.attr, candidate.args[0], candidate.keywords
                expected = {"value": str(ast.literal_eval(outcome))}
            elif method == "assertRaises":
                error, function, argument = statement.args
                if error.id != "ValueError":
                    continue
                op, keywords = function.attr, statement.keywords
                expected = {"error": True}
            else:
                continue
            options = {keyword.arg: ast.literal_eval(keyword.value) for keyword in keywords}
            value = ast.literal_eval(argument)
            if set(options) - {"split"} or not isinstance(value, (str, int)):
                continue
            yield from records(name, path, [([op, str(value), options], expected)])
        name, path = "crockford-ruby", "spec/crockford_spec.rb"
        pairs = re.findall(rf"expect\(Crockford.decode_number\(({GO_LITERAL})\)\).to eq\((\d+)\)", fixture(name, path))
        yield from records(name, path, [(["decode", json.loads(text), {}], {"value": value}) for text, value in pairs])
        pairs = re.findall(rf"expect\(Crockford.encode_number\((\d+)\)\).to eq\(({GO_LITERAL})\)", fixture(name, path))
        yield from records(name, path, [(["encode", value, {}], {"value": json.loads(text)}) for value, text in pairs])
    elif family == "shell-words":
        name, path = "shellquote-js", "test/parse.js"
        matches = re.findall(rf"(?:same|deepEqual)\(\s*parse\(({JS_LITERAL}|{GO_LITERAL})\)", fixture(name, path))
        yield from records(name, path, [([ast.literal_eval(text)], None) for text in matches])
        name, path = "shellquote-go", "unquote_test.go"
        text = fixture(name, path)
        for word, tokens in re.findall(rf"\{{({GO_LITERAL}), \[\]string\{{([^}}]*)\}}\}}", text):
            yield from records(name, path, [([json.loads(word)], {"value": [json.loads(token) for token in re.findall(GO_LITERAL, tokens)]})])
        for word in re.findall(rf"\{{({GO_LITERAL}), Unterminated\w+Error\}}", text):
            yield from records(name, path, [([json.loads(word)], {"error": True})])
    else:
        name, path = "pep440", "test/fixture.js"
        for section in re.split(r"const (?:INVALID_)?VERSIONS = \[", fixture(name, path))[1:]:
            text = section.split("];")[0]
            yield from records(name, path, [([ast.literal_eval(text)], None) for text in re.findall(JS_LITERAL, text)])
        path = "test/version.test.js"
        pairs = re.findall(rf"\[({JS_LITERAL}),\s*({JS_LITERAL})\]", fixture(name, path))
        yield from records(name, path, [([ast.literal_eval(a)], {"value": ast.literal_eval(b)}) for a, b in pairs])


def reciprocal_callers(homes, family):
    if family == "html-entities":
        name, path = "he-js", "tests/tests.js"
        raw = at(homes[name], name, path)
        pairs = re.findall(rf"'decoded':\s*({JS_LITERAL}),\s*'encoded':\s*({JS_LITERAL})", raw.decode())
        for index, (text, encoded) in enumerate(pairs[:32]):
            yield {"request": [ast.literal_eval(encoded)], "upstream_expected": {"value": ast.literal_eval(text)},
                   "origin": name, "path": path, "index": index, "fixture_sha256": sha(raw)}
    elif family == "ip-address":
        name, path = "ip-caller", "test/data/valid-ipv6-addresses.json"
        raw = at(homes[name], name, path)
        for index, row in enumerate(json.loads(raw)[:50]):
            address = row["address"]
            if "/" in address or "%" in address:
                continue
            try:
                packed = list(ipaddress.IPv6Address(address).packed)
            except ValueError:
                continue
            yield {"request": [address], "upstream_expected": {"value": packed},
                   "origin": name, "path": path, "index": index, "fixture_sha256": sha(raw)}
    else:
        name, path = "crc-ruby", "spec/crc32_spec.rb"
        raw = at(homes[name], name, path)
        driver = at(homes[name], name, "spec/crc_examples.rb")
        if b"middle = (string.length / 2)" not in driver:
            raise ValueError("the upstream caller no longer splits at the midpoint")
        text = re.search(rf"let\(:string\) \{{ ({JS_LITERAL}) \}}", raw.decode()).group(1)
        checksum = re.search(rf"let\(:expected\) \{{ ({JS_LITERAL}) \}}", raw.decode()).group(1)
        payload = ast.literal_eval(text).encode()
        chunk = len(payload) // 2
        asset = f"inputs/assets/{sha(payload)[:16]}.bin"
        values = [zlib.crc32(payload[:chunk]), int(ast.literal_eval(checksum), 16)]
        yield {"request": [asset, chunk], "upstream_expected": {"value": values},
               "origin": name, "path": path, "index": 0, "fixture_sha256": sha(raw),
               "driver_path": "spec/crc_examples.rb", "driver_sha256": sha(driver),
               "assets": {asset: b64(payload)}}


def materialize(root, files):
    for path, data in files.items():
        save(root / path, data)


def batch(name, records, public=False):
    data = {"inputs/cases.json": encode([row["request"] for row in records])}
    stdin = encode(list(data))
    for record in records:
        data.update({path: base64.b64decode(raw) for path, raw in record.get("assets", {}).items()})
    case = {"id": name, "files": {path: b64(raw) for path, raw in data.items()}, "stdin": b64(stdin),
            "stdout_codec": "json"}
    if "answer" not in records[0]:
        return case
    answers = [row["answer"] for row in records]
    journal = "".join("error\n" if row.get("error") else "ok\n" for row in answers).encode()
    manifest = [] if public else None
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        materialize(root, {**data, "generated/processed.txt": journal})
        (root / "generated").chmod(0o755)
        (root / "generated/processed.txt").chmod(0o644)
        digest = repo_snapshot.snapshot(root, manifest_out=manifest)
    case["expected"] = {"exit": 0, "stdout": b64(encode(answers)), "stderr": "", "world_sha256": digest}
    if public:
        case["public_world_manifest"] = manifest
    return case


def native(name, root, files, records):
    materialize(root, files)
    target = contract(name)
    if target["build_cmd"]:
        program = transform_cli.build_native(root, target)
    else:
        program = transform_script.prepare(root, target)
    case = batch("upstream-fixtures", records)
    actual, _ = transform_cli.observe(case, program)
    if actual["exit"] or actual["stderr"]:
        raise ValueError(f"{name}: native execution failed {base64.b64decode(actual['stderr'])[-1000:]!r}")
    rows = json.loads(base64.b64decode(actual["stdout"]))
    if not isinstance(rows, list) or len(rows) != len(records):
        raise ValueError(f"{name}: expected {len(records)} result rows")
    observed = batch("upstream-fixtures", [{**record, "answer": row} for record, row in zip(records, rows, strict=True)])
    if differences := transform_cli.mismatches(observed, actual):
        raise ValueError(f"{name}: native stdout or filesystem: {differences}")
    return rows, actual


def classify(records, a, b):
    shared, divergences = [], []
    for row, left, right in zip(records, a, b, strict=True):
        expected = row["upstream_expected"]
        same = observation(encode(left), "json") == observation(encode(right), "json")
        if expected is not None and "valid" in expected:
            grounded = expected["valid"] == ("value" in left) == ("value" in right)
        elif expected is not None:
            grounded = observation(encode(expected), "json") == observation(encode(left), "json")
        else:
            grounded = True
        if same and grounded:
            shared.append({**row, "answer": left})
        else:
            divergences.append({**row, "reason": "native_difference" if not same else "upstream_fixture_mismatch",
                                "source_observation": left, "target_observation": right})
    return shared, divergences


def lesson(family, source, target, lineage, files, public, concealed):
    ident = f"reference-oss-ports/{family}/{source}-to-{target}"
    source_pin, target_pin = pin(source), pin(target)
    return {
        "id": ident, "task_id": ident, "split": "train", "domain": family,
        "track": "paired_independent_upstream_port", "source_language": PINS[source][3],
        "source_entry": "upstream/" + PINS[source][4], "language": PINS[target][3],
        "oss_repo": source_pin["repo"], "oss_commit": source_pin["revision"], "oss_license": source_pin["license"],
        "target_oss_repo": target_pin["repo"], "target_oss_commit": target_pin["revision"],
        "target_oss_license": target_pin["license"], "provenance": [pin(name) for name in sorted(lineage)],
        "prompt": (
            "Port the scoped behavior of the supplied upstream package into the target language. "
            + SCOPE[family] + " Read a JSON array of input paths on stdin. Each path contains an array of requests. "
            "Process them in order and write one JSON array on stdout with {\"value\":result} for each success "
            "and {\"error\":true} for each declared error. Create generated/processed.txt with an ok or error "
            "line per result. Set generated to mode 0755 and processed.txt to mode 0644. Preserve the input tree, emit no stderr, and run offline. "
            "Copy the required upstream notices into source-notices/ as specified."
        ),
        "verifier": {
            "kind": "repo_transform_cli", "target_contract": contract(target),
            "workspace_files": {path: raw.decode() for path, raw in files.items()},
            "required_source_copies": {f"source-notices/{path}": path for path in files if NOTICE.fullmatch(path)},
            "public_cases": [public], "private_cases": [concealed], "expose_public_cli_worlds": True,
        },
    }


def replay(task, files, caller_cases=()):
    source_entry = task["source_entry"]
    with tempfile.TemporaryDirectory() as work, create_interactive_env(
        task, artifact_dir=Path(work), max_turns=128,
    ) as env:
        def tool(name, args):
            reply = env.step(format_tool_call(name, args))
            if not (reply.tool_result and reply.tool_result["ok"] and not reply.done):
                raise ValueError(f"{name}: {str(reply.tool_result)[:600]}")
            return reply.tool_result

        pages = []
        source_lines = task["verifier"]["workspace_files"][source_entry].splitlines()
        for start in range(1, min(len(source_lines), 121), 40):
            request = {"path": "src://" + source_entry, "mode": "range", "start_line": start,
                       "end_line": start + 39, "maxBytes": 3500}
            pages.append({"request": request, "response_sha256": sha(encode(tool("repo.read", request)))})
        edits = [{"file": "dst://" + path, "content": raw.decode()} for path, raw in sorted(files.items())]
        edits.extend({"file": "dst://" + path, "copy_from": "src://" + source}
                     for path, source in task["verifier"]["required_source_copies"].items())
        for start in range(0, len(edits), 5):
            tool("repo.edit", {"edits": edits[start:start + 5]})
        public = tool("repo.run_test", {})
        if not public["passed"]:
            raise ValueError(f"public replay: {public}")
        env.messages[-1]["content"] = json.dumps({k: v for k, v in public.items() if k != "run_seconds"}, sort_keys=True)
        final = env.step("Publish the complete independently implemented reference workspace.")
        if not final.passed or not final.metrics.get("submitted_final"):
            raise ValueError(f"concealed replay: {final.metrics}")
        provenance_fields = ("split", "language", "source_language", "oss_repo", "oss_commit", "oss_license",
                             "target_oss_repo", "target_oss_commit", "target_oss_license", "provenance", "track")
        artifact = final.metrics["artifact"]
        if caller_cases:
            caller_receipt = transform_cli.verify(env.store, artifact, caller_cases)
            if not caller_receipt["passed"]:
                raise ValueError(f"caller replay: {caller_receipt}")
        teacher = {**{field: task[field] for field in provenance_fields}, "task_id": task["id"],
                   "id": task["id"] + "/native-peer-replay", "passed": True, "view": "incremental",
                   "source": "verified_page_conditioned_independent_package_peer",
                   "artifact": artifact, "artifact_id": artifact["artifact_id"], "messages": env.messages}
        receipt = {"task": task["id"], "source_pages": pages, "artifact": artifact,
                   "source_files": len(task["verifier"]["workspace_files"]), "target_files": len(edits),
                   **({"caller_verified": len(caller_cases)} if caller_cases else {})}
        return teacher, receipt


def collect_family(sources, output, family, *, reciprocal=False):
    pair = tuple(reversed(FAMILIES[family])) if reciprocal else FAMILIES[family]
    support = {"json5": {"json5-tests"}, "dbf-file-read": {"dbf-corp"}}
    names = set(pair) | support.get(family, set())
    checkout_names = names | ({"ip-caller"} if reciprocal and family == "ip-address" else set())
    homes = {name: checkout(sources, name) for name in sorted(checkout_names)}
    unique = {}
    for fixture in fixtures(homes, family):
        unique.setdefault(encode(fixture["request"]), fixture)
    records = list(unique.values())
    callers = []
    if reciprocal:
        callers = [row for row in reciprocal_callers(homes, family) if encode(row["request"]) not in unique]
        if not callers:
            raise ValueError(f"{family}: no independently authored caller cases disjoint from training")
    if not records:
        raise ValueError("no upstream tests found")
    trees, packages, observations, native_reports, caller_observations = {}, [], {}, {}, {}
    with tempfile.TemporaryDirectory() as work:
        for name in pair:
            files, installed = closure(homes[name], name)
            if reciprocal and name == "crc-ruby":
                # Digest::CRC32 imports the common accumulator and has a pure Ruby fallback.
                runtime = {"upstream/lib/digest/crc.rb", "upstream/lib/digest/crc32.rb", "main.rb"}
                files = {path: raw for path, raw in files.items() if path in runtime or NOTICE.fullmatch(path)}
                installed["delivered_scope"] = "published pure Ruby CRC32 accumulator and implementation"
                installed["delivered_runtime_sha256"] = sha(encode({path: sha(raw) for path, raw in files.items()}))
            trees[name] = files
            packages.append(installed)
            observations[name], actual = native(name, Path(work) / name, files, records)
            if callers:
                caller_observations[name], _ = native(name, Path(work) / (name + "-caller"), files, callers)
            native_reports[name] = {
                "executed": len(records), "exit": actual["exit"], "stdout_sha256": sha(base64.b64decode(actual["stdout"])),
                "stderr_sha256": sha(base64.b64decode(actual["stderr"])), "final_world_sha256": actual["world_sha256"],
            }
    shared, divergences = classify(records, *(observations[name] for name in pair))
    save(output / "native-differences.private.json", encode(divergences) + b"\n")
    save(output / "native-panel.private.json", encode(shared) + b"\n")
    if len(shared) < 6:
        raise ValueError(f"only {len(shared)} independently matched fixtures")
    caller = []
    if callers:
        caller, caller_differences = classify(callers, *(caller_observations[name] for name in pair))
        save(output / "native-caller-differences.private.json", encode(caller_differences) + b"\n")
    elif family == "dbf-file-read":
        caller = [row for row in shared if row["origin"] == "node-dbf"]
    caller_cases = [batch("upstream-caller-private", caller)] if caller else []
    if (family == "dbf-file-read" or reciprocal) and not caller:
        raise ValueError("the package's caller fixture did not independently match")
    order = sorted((row for row in shared if row not in caller), key=lambda row: sha(encode(row["request"])))
    if family == "dbf-file-read":
        # Keep each binary document and all of its record windows in a single case partition.
        documents = sorted({row["request"][0] for row in order})
        public_docs = set(documents[::4])
        public_set = [row for row in order if row["request"][0] in public_docs]
        concealed_set = [row for row in order if row["request"][0] not in public_docs]
    else:
        public_set, concealed_set = order[::4], [row for i, row in enumerate(order) if i % 4]
    public = batch("public-upstream-fixtures", public_set, public=True)
    concealed = batch("concealed-upstream-fixtures", concealed_set)
    if caller:
        save(output / "native-caller.private.json", encode(caller) + b"\n")
        for name in {row["origin"] for row in caller} - names:
            for path, raw in ns_notices(homes[name], name).items():
                save(output / "caller-notices.private" / name / path, raw)
    routes = [pair]
    if not reciprocal and family in {"levenshtein", "mime-accept", "lz-base64", "crockford-integer", "shell-words", "dbf-file-read"}:
        routes.append(tuple(reversed(pair)))
    rows, teachers, replays, failures = [], [], [], []
    dev_tasks, dev_teachers, dev_replays = [], [], []
    for source, target in routes:
        try:
            task = lesson(family, source, target, names, trees[source], public, concealed)
            teacher, receipt = replay(task, trees[target], caller_cases)
            try:
                for candidate in (task, teacher):
                    require_train_language(candidate)
                    require_training_lineages(lineages(candidate), candidate)
            except ValueError as restricted:
                dev_tasks.append({**task, "split": "dev"})
                dev_teachers.append({**teacher, "split": "dev"})
                dev_replays.append({**receipt, "reason": str(restricted)})
            else:
                rows.append(task)
                teachers.append(teacher)
                replays.append(receipt)
        except (ValueError, OSError, subprocess.SubprocessError) as err:
            failures.append({"source": source, "target": target, "error": str(err)[:1500]})
    for label, held in (("dev-interactive", dev_tasks), ("dev-teacher", dev_teachers)):
        if held:
            save(output / f"{label}.jsonl", b"".join(encode(row) + b"\n" for row in held))
    notices = []
    for name in sorted(names if rows else []):
        for path, raw in ns_notices(homes[name], name).items():
            copy = output / "notices" / name / path
            save(copy, raw)
            notices.append({**pin(name), "path": path, "sha256": sha(raw),
                            "runs_copy": copy.relative_to(ROOT / "runs").as_posix()})
    return rows, teachers, notices, {
        "families": family, "scope": SCOPE[family], "packages": packages, "native": native_reports,
        "fixture_count": len(records), "fixture_lineage_counts": Counter(row["origin"] for row in records),
        "shared_count": len(shared), "shared_sha256": sha(encode(shared)),
        "training_scope": {"public_requests": len(public_set), "concealed_requests": len(concealed_set)},
        **({"caller_requests": len(caller), "caller_fixtures_sha256": sha(encode(caller)),
            "caller_lineages": [pin(name) for name in sorted({row["origin"] for row in caller})]} if caller else {}),
        "difference_counts": Counter(row["reason"] for row in divergences),
        "differences_sha256": sha(encode(divergences)), "replays": replays, "failed_replays": failures,
        "development_replays": dev_replays,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--phase", choices=("package-ports", "native-io", "reciprocal-native"), default="package-ports")
    parser.add_argument("--family", choices=FAMILIES, action="append")
    args = parser.parse_args()
    reciprocal = args.phase == "reciprocal-native"
    base, defaults, ident = {
        "package-ports": ("reference-oss-ports", FIRST_FAMILIES, "native-reference-oss-package-ports"),
        "native-io": ("reference-native-io", [name for name in FAMILIES if name not in FIRST_FAMILIES],
                      "native-reference-oss-io-ports"),
        "reciprocal-native": ("reference-reciprocal-ports", ("ip-address", "html-entities", "crc32-stream"),
                              "native-reference-reciprocal-package-ports"),
    }[args.phase]
    output = (args.output or ROOT / "runs" / base).resolve()
    if args.family and not args.output:
        parser.error("--family requires a separate --output under runs/")
    prefix = output.relative_to(ROOT / "runs").as_posix()
    rows, traces, notices, reports, failures, development = [], [], [], [], [], []
    for family in args.family or defaults:
        try:
            cache = base
            if reciprocal:
                cache = "reference-native-io" if family == "crc32-stream" else "reference-oss-ports"
            sources = (args.sources or ROOT / "tmp" / cache).resolve()
            result = collect_family(sources, output / family, family, reciprocal=reciprocal)
            tasks, teachers, supporting, report = result
            rows.extend(tasks)
            traces.extend(teachers)
            notices.extend(supporting)
            dev_replays = report.pop("development_replays")
            if dev_replays:
                development.append({**report, "development_replays": dev_replays})
            if tasks:
                reports.append(report)
            for name, records in (("interactive", tasks), ("teacher", teachers)):
                save(output / family / f"{name}.jsonl", b"".join(encode(row) + b"\n" for row in records))
            print(f"{family}: matched {report['shared_count']}/{report['fixture_count']}, released {len(tasks)}", flush=True)
            for error in report["failed_replays"]:
                print(error, flush=True)
        except (ValueError, OSError, subprocess.SubprocessError) as err:
            failure = {"family": family, "error": str(err)[:1000]}
            if getattr(err, "stderr", None):
                failure["stderr"] = err.stderr.decode(errors="replace")[-2000:]
            failures.append(failure)
            print(failure, flush=True)
    traces, oversized, teacher_context = qualify(ROOT, traces)
    save(output / "oversized-teacher.private.jsonl", b"".join(encode(row) + b"\n" for row in oversized))
    exports = {}
    for name, records in (("interactive", rows), ("teacher", traces)):
        if not records:
            continue
        raw = b"".join(encode(row) + b"\n" for row in records)
        save(output / f"{name}.jsonl", raw)
        exports[name] = sha(raw)
    report = {"exports": exports, "training": {"interactive": len(rows), "teacher": len(traces)},
              "routes": reports, "failures": failures, "teacher_context": teacher_context}
    if development:
        save(output / "development.private.json", encode(development) + b"\n")
    save(output / "report.json", encode(report) + b"\n")
    grouped_notices = {}
    for notice in notices:
        key = (notice["repo"], notice["revision"], notice["license"])
        group = grouped_notices.setdefault(key, {field: notice[field] for field in ("repo", "revision", "license")})
        group.setdefault("checkout_copies", []).append({field: notice[field] for field in ("path", "sha256", "runs_copy")})
    inputs = {f"{prefix}/{name}.jsonl": name for name in exports}
    registry = {
        "inventory_entry": {
            "id": ident, "operator": "transpile", "evidence": "native_reference",
            "path": f"{prefix}/report.json", "rows": list(inputs), "select": ["exports", "training", "routes", "teacher_context"],
            "row_sha256": {path: ["exports", name] for path, name in inputs.items()}, "supporting_notices": list(grouped_notices.values()),
        },
        "sources": [{"path": path, "inventory": ident,
                     "pool": "visual_loop_sources" if kind == "interactive" else "likelihood_rl_sources"}
                    for path, kind in inputs.items()],
    }
    if rows:
        save(output / "registry.json", encode(registry) + b"\n")
    else:
        (output / "registry.json").unlink(missing_ok=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
