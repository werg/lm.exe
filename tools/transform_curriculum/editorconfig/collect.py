"""Cross-check two full EditorConfig implementations on real consumers' config trees."""
import argparse
import base64
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

from tinker_multimodal import transform_script
from tinker_multimodal.transform_cli import mismatches, observe
from tinker_multimodal.multi_env import create_interactive_env

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CORES = {
    "python": {"dir": "core", "repo": "https://github.com/editorconfig/editorconfig-core-py",
               "revision": "2dc9ef6e88f70add3ed8be7038f32f6d45a27fcb", "license": "BSD-2-Clause AND PSF-2.0",
               "notices": ["COPYING", "LICENSE.PSF", "LICENSE.BSD"], "entry": "main.py"},
    "ruby": {"dir": "ruby", "repo": "https://github.com/editorconfig/editorconfig-core-ruby",
             "revision": "f5972e3cafe5211497200a21c25f161815f8536e", "license": "MIT",
             "notices": ["LICENSE.md"], "entry": "main.rb"},
}


def encode(raw):
    return base64.b64encode(raw).decode()


def digest(raw):
    return sha256(raw).hexdigest()


def dump(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args], timeout=60)


def ensure(repo, pin):
    repo.mkdir(parents=True, exist_ok=True)
    if not (repo / ".git").exists():
        git(repo, "init", "-q")
    if subprocess.run(["git", "-C", repo, "cat-file", "-e", pin["revision"] + "^{commit}"],
                      capture_output=True).returncode:
        git(repo, "fetch", "--quiet", "--depth=1", pin["repo"], pin["revision"])
    return repo


def paths(repo, pin):
    entries = git(repo, "ls-tree", "-rz", pin["revision"]).split(b"\0")
    return [entry.split(b"\t", 1)[1].decode() for entry in entries if entry.startswith((b"100644 ", b"100755 "))]


def blob(repo, pin, name):
    return git(repo, "show", pin["revision"] + ":" + name)


def contract(lang):
    return dict(language=lang, entry=CORES[lang]["entry"], build_cmd=[], run_interface={"kind": "cli", "exports": ["program"]})


def implementation(out, root, lang):
    pin = CORES[lang]
    repo = ensure(out / pin["dir"], pin)
    names = [name for name in paths(repo, pin)
             if name in pin["notices"] or name.startswith(("editorconfig/", "lib/")) and name.endswith((".rb", ".py"))]
    files = {path: blob(repo, pin, path).decode() for path in names}
    files[pin["entry"]] = (HERE / pin["entry"]).read_text()
    for path, body in files.items():
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body)
    return files, transform_script.prepare(root, contract(lang))


def workload(out, name, pin, programs):
    repo = ensure(out / "consumers" / name, pin)
    files = paths(repo, pin)
    configs = {p: encode(blob(repo, pin, p)) for p in files if Path(p).name == ".editorconfig"}
    # Every name is a real tracked path, including dotfiles and files below nested configs.
    # An editor may query settings before it has created the file. Only config bytes are read.
    groups = {}
    for p in sorted(files, key=lambda x: digest(x.encode())):
        parent_configs = tuple(str(parent / ".editorconfig") for parent in Path(p).parents
                               if str(parent / ".editorconfig") in configs)
        key = (parent_configs, Path(p).suffix, p.startswith("."), len(Path(p).parts) > 2)
        groups.setdefault(key, []).append(p)
    queries = [group[i] for i in range(4) for group in groups.values() if len(group) > i][:196]
    if not configs or len(queries) < 2:
        raise ValueError("missing config or distinct tracked paths")
    entry = dict(repo=pin["repo"], revision=pin["revision"], license=pin["license"])
    results = []
    faithful = []
    failures = []
    for start in range(0, len(queries), 32):
        batch = queries[start:start + 32]
        case = {"id": f"{name}/{start}", "files": configs, "stdin": encode(dump(batch).encode()),
                "stdout_codec": "json", "lineage": [entry]}
        by_lang = {}
        for lang, program in programs.items():
            observation, _ = observe(case, program)
            if observation["exit"] or observation["stderr"] or observation["world_sha256"] != case["initial_world_sha256"]:
                raise ValueError(f"{lang} failed fresh-world observation for {name}/{start}: {observation['stderr'][:160]}")
            labels = json.loads(base64.b64decode(observation["stdout"]))
            if not isinstance(labels, list) or len(labels) != len(batch) or any(type(x) != dict for x in labels):
                raise ValueError("native output lost the filename batch boundary")
            by_lang[lang] = labels
            if lang == "python":
                faithful.append({**case, "expected": observation})
        if by_lang["ruby-dotmatch"] != by_lang["python"]:
            raise ValueError(f"{name}/{start}: compatibility port differs from the original Python source")
        agreed = []
        for i, p in enumerate(batch):
            if by_lang["python"][i] == by_lang["ruby"][i]:
                agreed.append((p, by_lang["python"][i]))
            else:
                failures.append({"path": p, **{k: values[i] for k, values in by_lang.items()}})
        if not agreed:
            continue
        case["stdin"] = encode(dump([p for p, _ in agreed]).encode())
        case["expected"] = dict(exit=0, stdout=encode(dump([v for _, v in agreed]).encode()),
                                stderr="", world_sha256=case["initial_world_sha256"])
        for lang in CORES:
            actual, _ = observe(case, programs[lang])
            if diff := mismatches(case, actual):
                raise ValueError(f"{lang}/{name} filtered batch differs on {diff}")
        results.append(case)
    return results, faithful, {"sampled_queries": len(queries), "configs": sorted(configs), "disagreements": failures}


def row(source, target, files, starter, rung, split, public, private, references):
    ident = f"editorconfig/{source}-to-{target}/{rung}/{split}"
    origin, dest = CORES[source], CORES[target]
    ver = {"kind": "repo_transform_cli", "workspace_files": files, "target_contract": contract(target),
           "required_source_copies": {"source-notices/" + p: p for p in origin["notices"]},
           "public_cases": public, "private_cases": private}
    if starter:
        ver["target_starter_files"] = starter
    notices = origin["notices"]
    prompt = (f"Port the project configuration lookup from {source} to {target}. The CLI reads a JSON array "
              "of repository-relative filenames and writes a JSON array of property maps in input order. "
              "Read the real .editorconfig hierarchy for each path even if the requested file does not exist. "
              "Apply the source library's matching, precedence and property defaults. Do not modify the project. "
              f"Keep the original source notices {', '.join(notices)} in dst://source-notices/. ")
    if starter:
        prompt += "Complete the supplied target implementation. "
    return {"id": ident, "task_id": ident, "schema": "repo-transform-cli/v1", "split": split,
            "track": "whole_workload_translation", "domain": "editorconfig", "language": target,
            "source_language": source, "source_entry": origin["entry"], "source_files": sorted(files),
            "oss_repo": origin["repo"], "oss_commit": origin["revision"], "oss_license": origin["license"],
            "target_oss_repo": dest["repo"], "target_oss_commit": dest["revision"], "target_oss_license": dest["license"],
            "provenance": references, "prompt": prompt, "verifier": ver}


def collect(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return collect_locked(out)


def publish_results(out, rows, summary):
    report = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode()
    if summary["route_errors"] or any("error" in observation for observation in summary["consumers"].values()):
        write(out / "last-failed-attempt.json", report)
        raise ValueError(f"Incomplete collection. Details at {out / 'last-failed-attempt.json'}")
    for name, content in rows.items():
        write(out / (name + ".jsonl"), content)
    write(out / "observed.json", report)


def collect_locked(out):
    receipts = out / "receipts"
    receipts.mkdir(exist_ok=True)
    pins = json.loads((HERE / "consumers.json").read_text())
    with tempfile.TemporaryDirectory() as work:
        sources, programs = {}, {}
        for lang in CORES:
            sources[lang], programs[lang] = implementation(out, Path(work) / lang, lang)
        # Ruby's File.fnmatch? omits wildcard matches on dot-prefixed path components by default.
        # The Python implementation translates to regex and includes those paths.
        rb = "lib/editor_config.rb"
        baseline = sources["ruby"][rb]
        flag = "flags = File::FNM_PATHNAME | File::FNM_EXTGLOB"
        if baseline.count(flag) != 1:
            raise ValueError("unexpected upstream fnmatch implementation")
        compatible = {**sources["ruby"], rb: baseline.replace(flag, flag + " | File::FNM_DOTMATCH")}
        patched = Path(work) / "ruby-dotmatch"
        for name, body in compatible.items():
            dest = patched / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(body)
        programs["ruby-dotmatch"] = transform_script.prepare(patched, contract("ruby"))
        observers = [Path(__file__), Path(transform_script.__file__), ROOT / "training/tinker_multimodal/transform_cli.py",
                     ROOT / "training/tinker_multimodal/semantic_json.py", ROOT / "training/tinker_multimodal/repo_snapshot.py"]
        build = {"sources": {lang: digest(dump(files).encode()) for lang, files in [*sources.items(), ("ruby-dotmatch", compatible)]},
                 "observer": [digest(path.read_bytes()) for path in observers],
                 "runtimes": {lang: digest(Path(p.argv[0]).read_bytes()) for lang, p in programs.items()}}
        def run(item):
            name, pin = item
            try:
                key = digest(dump([name, pin, build]).encode())
                path = receipts / (key + ".json")
                if path.exists():
                    saved = json.loads(path.read_bytes())
                    if digest(dump(saved["result"]).encode()) != saved["sha256"]:
                        raise ValueError(f"{name}: damaged native receipt")
                    return name, *saved["result"]
                cases, faithful, stats = workload(out, name, pin, programs)
                result = [cases, faithful, stats]
                write(path, dump({"sha256": digest(dump(result).encode()), "result": result}).encode())
                return name, cases, faithful, stats
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                return name, [], [], {"error": str(exc)}
        panels = {k: (v, faithful, s) for k, v, faithful, s in map(run, pins.items())}
    exports = {}
    assessments = []
    route_build = [digest(p.read_bytes()) for p in (HERE / "context_packet.py", ROOT / "training/tinker_multimodal/transform_env.py",
                   ROOT / "training/tinker_multimodal/writing_packet.py", ROOT / "training/tinker_multimodal/large_repo_env.py")]
    errors = {}
    for split in ("train", "dev"):
        records, sft = [], []
        names = [k for k in sorted(panels) if pins[k]["split"] == split and panels[k][0]]
        # One public batch from one consumer. The private grader also sees wholly distinct consumers.
        cases = [case for name in names for case in panels[name][0]]
        if len(names) < 2:
            errors[split] = "Insufficient independent public and private consumer projects"
            continue
        public, private = cases[:1], cases[1:]
        refs = [dict(repo=pins[n]["repo"], revision=pins[n]["revision"], license=pins[n]["license"]) for n in names]
        for src, dst in (("ruby", "python"), ("python", "ruby")):
            if src == "python":
                cases = [case for name in names for case in panels[name][1]]
                public, private = cases[:1], cases[1:]
            target = compatible if dst == "ruby" else sources[dst]
            modules = ["editorconfig/ini.py", "editorconfig/handler.py", "editorconfig/fnmatch.py"] if dst == "python" else ["lib/editor_config.rb"]
            rungs = {"entry": [CORES[dst]["entry"]], "resolution": modules, "whole": sorted(target)}
            if dst == "ruby":
                rungs["compatibility"] = ["lib/editor_config.rb"]
            for rung, missing in rungs.items():
                starter = {k: v for k, v in target.items() if k not in missing}
                if rung == "compatibility":
                    starter = dict(sources["ruby"])
                task = row(src, dst, sources[src], starter, rung, split, public, private, refs)
                if src == "ruby":
                    task["prompt"] += " The certified shared profile covers paths on which the two upstream implementations agree."
                if rung == "compatibility":
                    task["prompt"] += (" The supplied Ruby port disagrees with the Python source on some filenames. "
                                       "Repair the mismatch using the source as the authority.")
                edits = [{"file": "dst://" + path, "content": target[path]} for path in missing]
                edits.extend({"file": "dst://source-notices/" + p, "copy_from": "src://" + p} for p in CORES[src]["notices"])
                key = digest(dump([task, edits, route_build, build]).encode())
                path = receipts / (key + ".json")
                try:
                    if path.exists():
                        proof = json.loads(path.read_bytes())
                        if digest(dump(proof["payload"]).encode()) != proof["sha256"]:
                            raise ValueError("damaged route receipt")
                        handle, views = proof["payload"]
                    else:
                        with tempfile.TemporaryDirectory() as tmp, create_interactive_env(
                            task, artifact_dir=Path(tmp), repo_store=out / "artifacts", max_turns=8,
                        ) as env:
                            reference = env.step(dump({"edits": edits}))
                            if not reference.passed:
                                raise ValueError(f"reference failed {reference.metrics}")
                            handle = reference.metrics["artifact"]
                        from context_packet import paired_views
                        views = paired_views(task, edits, handle, out) if split == "train" else []
                        payload = [handle, views]
                        write(path, dump({"sha256": digest(dump(payload).encode()), "payload": payload}).encode())
                except (ValueError, RuntimeError, OSError) as exc:
                    errors[task["id"]] = str(exc)
                    continue
                records.append(task)
                sft.extend(views)
                assessments.append({"id": task["id"], "target_artifact": handle, "required_files": missing,
                                    "public_cases": len(public), "concealed_cases": len(private)})
        for filename, rows in [(split, records)] + ([("paired-train", sft)] if sft else []):
            exports[filename] = "".join(dump(item) + "\n" for item in rows).encode()
    summary = {"consumers": {k: s for k, (_, _, s) in panels.items()}, "exports": {k: digest(v) for k, v in exports.items()}, "routes": assessments,
               "route_errors": errors}
    publish_results(out, exports, summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "runs/editorconfig-ports")
    args = cli.parse_args()
    print(collect(args.out.resolve())["exports"])
