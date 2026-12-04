"""Reproduce pinned source CLI observations for repository-transformation episodes."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from tinker_multimodal.transform_cli import build_native, observe
from native_sources import GO_TARGET, native_workloads


def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(content.encode())
            f.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def blob(data):
    return base64.b64encode(data).decode()


def checkout(parent, name, pin):
    path = parent / name
    if not path.exists():
        path.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(path)], check=True)
    git = ["git", "-C", str(path)]
    if subprocess.run([*git, "cat-file", "-e", pin["commit"] + "^{commit}"], capture_output=True).returncode:
        subprocess.run([*git, "fetch", "-q", "--depth=1", "https://github.com/" + pin["repo"] + ".git",
                        pin["commit"]], check=True, timeout=180)
    return git


def workload(name, read, paths):
    def stdin(path, argv=()):
        return {"argv": list(argv), "stdin": blob(read(path)), "lineage": [path]}

    def files(pairs, argv):
        return {"argv": argv, "files": {dest: blob(read(source)) for dest, source in pairs},
                "lineage": [source for _, source in pairs]}

    yield from native_workloads(name, paths, read)

    if name == "ninja":
        entry = "src/inline.sh"
        yield entry, ["/bin/sh", "/source/" + entry], "Encode stdin bytes as a C header for argv[1], preserving exact escaping and line breaks.", [
            stdin(path, [var]) for path, var in [("src/browse.py","kBrowsePy"), ("src/browse.h","kHeader"),
                                                ("src/build_log.h","kBuildLog"), ("COPYING","kLicense")]]
    if name == "mawk-snapshots":
        for script, inputs, objective in [
            ("ct_length", ["examples/ct_length.awk", "examples/eatc.awk", "test/full-awk.dat", "examples/deps.awk"],
             "Rewrite bare length references in AWK source read from stdin."),
            ("eatc", ["array.h", "array.c", "bi_vars.h", "bi_funct.c"], "Remove C comments from stdin with the upstream whitespace rules."),
            ("nocomment", ["bi_vars.h", "array.h", "bi_funct.c", "array.c"], "Apply the record-separator based C comment filter to stdin.")]:
            entry = "examples/" + script + ".awk"
            yield entry, ["/usr/bin/mawk", "-f", "/source/" + entry], objective, [stdin(p) for p in inputs]
    if name == "tz":
        for mode in ("rearguard", "vanguard"):
            entry = "ziguard.awk"
            args = ["/usr/bin/mawk", "-v", "DATAFORM="+mode, "-f", "/source/" + entry]
            yield entry, args, "Convert tzdata source on stdin to " + mode + " form.", [
                stdin(p) for p in ("europe", "australasia", "africa", "northamerica")]
    if name == "libexpat":
        entry = "expat/tests/udiffer.py"
        texts = ["expat/tests/xmltest.log.expected", "expat/tests/README.md", "expat/tests/xmltest.sh"]
        yield entry, ["/usr/bin/python3", "-I", "/source/"+entry], "Compare two text files with the upstream unified-diff convention, labels and exit status.", [
            files([("a", texts[i]), ("b", texts[j])], ["a", "b"]) for i,j in [(0,0),(0,1),(1,2),(2,2)]]
    if name == "liblouis":
        entry = "tables/maketablelist.sh"
        groups = [sorted(p for p in paths if p.startswith("tables/" + prefix) and p.endswith((".utb", ".ctb", ".uti", ".cti")))[:8]
                  for prefix in ("en-", "da-", "sv-", "de-")]
        assert all(groups)
        yield entry, ["/bin/sh","/source/"+entry], "Generate Makefile.am.new from a working directory of real braille table files.", [
            files([(Path(p).name,p) for p in group],[]) for group in groups]
    if name == "json":
        entry = "tools/amalgamate/amalgamate.py"
        includes = [(p,p) for p in paths if p.startswith("include/nlohmann/") and p.endswith((".h",".hpp"))]
        cases = []
        for config, verbose in [("config_json_fwd.json","no"),("config_json_view.json","no"),
                                ("config_json.json","no"),("config_json_fwd.json","yes")]:
            c = files([*includes, ("conf.json", "tools/amalgamate/"+config)], ["-c","conf.json","-s",".","-v",verbose])
            c["directories"] = ["single_include/nlohmann"]
            cases.append(c)
        yield entry, ["/usr/bin/python3","-I","/source/"+entry], "Amalgamate C++ headers using the supplied config and include closure, preserving the generated files and CLI output.", cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"runs/wave53-repo-transform")
    parser.add_argument("--cache",type=Path,default=ROOT/"runs/transform-sources")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    catalog = json.loads(Path(__file__).with_name("sources.json").read_text())
    partitions = {"train": [], "dev": []}
    failures = []
    for name,pin in catalog.items():
        try:
            git = checkout(args.cache, name, pin)
            def read(path):
                return subprocess.check_output([*git, "show", pin["commit"]+":"+path])
            paths = subprocess.check_output([*git,"ls-tree","-r","--name-only",pin["commit"]],text=True).splitlines()
            for index, (entry, cmd, objective, cases) in enumerate(workload(name,read,paths)):
                ident = f"w53-{name}-{index}"
                try:
                    compiled = isinstance(cmd, dict)
                    source_files = cmd["files"] if compiled else [entry]
                    code = {p: read(p).decode() for p in dict.fromkeys([*source_files, pin["license_file"]])}
                    digest = hashlib.sha256()
                    for value in (pin, cmd, objective, cases, code, platform.uname()[:3]):
                        digest.update(json.dumps(value, sort_keys=True).encode())
                    for path in [Path(__file__), ROOT/"training/tinker_multimodal/transform_cli.py",
                                 ROOT/"training/tinker_multimodal/repo_snapshot.py", Path(__file__).with_name("native_sources.py"),
                                 Path(cmd["build_cmd"][0] if compiled else cmd[0]),
                                 *(Path("/usr/bin") / name for name in ("bwrap","cc","sort","grep","cat","ls","sed","od"))]:
                        digest.update(hashlib.sha256(path.read_bytes()).digest())
                    evidence = digest.hexdigest()
                    row_path = args.out/"rows"/(ident+".json")
                    if row_path.is_file():
                        saved = json.loads(row_path.read_text())
                        if saved.get("oracle_evidence_sha256") == evidence:
                            partitions[pin["split"]].append(json.dumps(saved))
                            print(ident, "cached", flush=True)
                            continue
                    with tempfile.TemporaryDirectory() as tmp:
                        root = Path(tmp)
                        for path,content in code.items():
                            fp = root/path
                            fp.parent.mkdir(exist_ok=True,parents=True)
                            fp.write_text(content)
                        program = build_native(root, cmd) if compiled else root
                        runtime = None if compiled else cmd
                        for case in cases:
                            first, _ = observe(case, program, runtime=runtime)
                            second, _ = observe(case, program, runtime=runtime)
                            if "required_exit" in case and first["exit"] != case["required_exit"]:
                                raise ValueError(f"{case['lineage']}: unexpected exit {first['exit']}: "
                                                 + base64.b64decode(first['stderr'])[:500].decode(errors='replace'))
                            if first != second:
                                raise ValueError("nondeterministic source observation")
                            case["expected"] = first
                        if not any(c["expected"]["stdout"] or c["expected"]["stderr"] or c["expected"]["exit"]
                                   or c["expected"]["world_sha256"] != c["initial_world_sha256"] for c in cases[2:]):
                            raise ValueError("constant no-op passes private observations")
                    target = {"language":"c","entry":"main.c","build_cmd":["/usr/bin/cc","-O2","-static","main.c","-o","/out/program"],
                              "run_interface":{"kind":"cli","exports":["program"]}}
                    if compiled:
                        target = GO_TARGET
                    row = {"id":ident,"schema":"repo-transform-cli/v1","split":pin["split"],"repo_id":pin["repo"],"oracle_evidence_sha256":evidence,
                           "oss_repo":pin["repo"],"oss_commit":pin["commit"],"oss_license":pin["license"],
                           "language":target["language"],"source_files":source_files,"track":"whole_workload_translation","source_entry":entry,"source_cmd":cmd,
                           "prompt":f"Translate the upstream {pin['repo']} workload {entry} into an offline {target['language']} CLI. {objective} "+
                                    "Preserve stdout, stderr, exit status, and final working files. The generated static executable runs alone.",
                           "verifier":{"kind":"repo_transform_cli","workspace_files":code,"target_contract":target,
                                       "public_cases":cases[:2],"private_cases":cases[2:]}}
                    encoded=json.dumps(row,ensure_ascii=True)
                    atomic(args.out/"rows"/(ident+".json"),encoded+"\n")
                    partitions[pin["split"]].append(encoded)
                    print(ident, "native twice", len(cases), flush=True)
                except Exception as exc:
                    failures.append([ident,str(exc)])
        except Exception as exc:
            failures.append([name,str(exc)])
    for split,rows in partitions.items():
        atomic(args.out/(split+".jsonl"), "".join(r+"\n" for r in rows))
    atomic(args.out/"audit.json",json.dumps({"qualified":{k:len(v) for k,v in partitions.items()},"failures":failures},indent=2))
    print("failures",failures)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
