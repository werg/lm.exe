"""Generate held cases using independent OSS configuration files and mkdirp fixtures."""
import argparse
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen

from prepare import (BASE, CONFIG, HERE, ROOT, claim, contract, digest, operation_case,
                     pinned, write)
from tinker_multimodal import transform_script
from tinker_multimodal.transform_cli import observe

EXTERNAL = {
    "strip-json-comments": {
        "repo": "microsoft/vscode", "rev": "bf9252a2fb45be6893dd8870c0bf37e2e1766d61",
        "license": "MIT", "notice": "LICENSE.txt",
        "paths": {
            ".vscode/settings.json": "8187e3620e3eacaf0d5caf66d78d72d3db246f70deb8324859f97c978c69a38c",
            "build/tsconfig.json": "28121351d4fc9dd176a119408b8383137efb60a3e36bf17fbc6fb20acba4b32c",
            "LICENSE.txt": "9480271317925265e806a9a196aaa33410a962fa9d4d1e248a4a5187bc8c9df9",
        },
    },
    "ini": {
        "repo": "php/php-src", "rev": "b437f2b32eb364c9496d24abcc734272e5c9c980",
        "license": "PHP-3.01", "notice": "LICENSE",
        "paths": {
            "php.ini-development": "69ff6ad06ebfd040c708e42fcb8e49e5ce3d37939cc168a91ba09ab42f6b174d",
            "php.ini-production": "8d6fcbbcff186958a3609e277f8db249122a89d01e8401b1861f5bd4283f148a",
            "LICENSE": "b42e4df5e50e6ecda1047d503d6d91d71032d09ed1027ba1ef29eed26f890c5a",
        },
    },
}


def download(out, pin):
    cache = out / "external" / pin["repo"]
    for path, sha in pin["paths"].items():
        local = cache / path
        if not local.is_file():
            url = f"https://raw.githubusercontent.com/{pin['repo']}/{pin['rev']}/{path}"
            with urlopen(url, timeout=30) as response:
                raw = response.read()
            if digest(raw) != sha:
                raise ValueError(f"{url}: unexpected bytes returned")
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(raw)
        if digest(local.read_bytes()) != sha:
            raise ValueError(f"{local}: corrupted cache")
    return cache


def external_cases(out, name):
    pin = EXTERNAL[name]
    cache = download(out, pin)
    for path in pin["paths"]:
        if path == pin["notice"]:
            continue
        fixture = (cache / path).read_bytes().decode()
        args = ([fixture, {"whitespace": False, "trailingCommas": True}]
                if name == "strip-json-comments" else ["decode", fixture])
        yield operation_case(cache, pin, f"external/{pin['repo']}/{path}", [
            {"origin": path, "title": "Whole upstream configuration file", "args": args},
        ])


def mkdirp_state_cases(checkout):
    conf = CONFIG["mkdirp"]
    path = "test/index.js"
    raw = (checkout / path).read_text()
    title = "basic making of dirs should work"
    if title not in raw or "t.testdir({ a: {} })" not in raw:
        raise ValueError("the upstream stateful fixture changed")
    for mode, names in (("default", ("a/async", "a/native-async")),
                        ("manual", ("a/manual-sync", "a/manual-async"))):
        if any(f"${{dir}}/{name}" not in raw for name in names):
            raise ValueError("the upstream stateful example changed")
        argv = ["--print", *names, *(["--manual"] if mode == "manual" else [])]
        for exists in (False, True):
            yield {"id": f"held/existing-tree/{mode}/{exists}", "argv": argv,
                   "directories": ["a", *names] if exists else ["a"],
                   "lineage": [claim(checkout, conf, path, title)]}


def case_panel(out, name):
    conf = CONFIG[name]
    checkout = pinned(out, name, conf)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for path in conf["paths"]:
            dest = root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((checkout / path).read_bytes())
        entry = conf.get("adapter", conf["entry"])
        if "adapter" in conf:
            (root / entry).write_bytes((HERE / entry).read_bytes())
        program = transform_script.prepare(root, contract("javascript", entry))
        cases = []
        for case in mkdirp_state_cases(checkout) if name == "mkdirp" else external_cases(out, name):
            expected, _ = observe(case, program)
            if expected["exit"] or expected["stderr"]:
                raise ValueError(f"{name}: independent oracle failed for {case['id']}")
            case["expected"] = expected
            cases.append(case)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / BASE)
    args = parser.parse_args()
    failures = []
    for name in CONFIG:
        try:
            cases = case_panel(args.out, name)
            write(args.out / name / "additional-held.json", cases)
            print(name, len(cases))
        except (ValueError, OSError, RuntimeError) as exc:
            failures.append((name, repr(exc)))
    if failures:
        raise SystemExit(failures)


if __name__ == "__main__":
    main()
