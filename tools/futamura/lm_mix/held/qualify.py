"""Replay a frozen model interpreter on held GitHub OpenAPI programs and a native consumer."""
import argparse
from decimal import Decimal
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from urllib.request import urlopen

from jsonpointer import resolve_pointer
from referencing import Registry

HERE = Path(__file__).resolve().parent
REVISION = "1a0299db2bb18ac99a6321d1211d9da8664a9dba"
REPOSITORY = "https://github.com/github/rest-api-description"
BASE = f"https://raw.githubusercontent.com/github/rest-api-description/{REVISION}/"
DOCUMENTS = {
    "github": ("descriptions/api.github.com/api.github.com.json", "6eb826da17b3cdafa6612c46ef8195a44288b731b755b52031191cc6f23dd171"),
    "ghes-3.18": ("descriptions/ghes-3.18/ghes-3.18.json", "8d5e02e375e40f4bc0ce248b59da135837ef7af8d8fcda9c49379538d1013bc6"),
    "ghes-3.19": ("descriptions/ghes-3.19/ghes-3.19.json", "eb1b1332bffbefd0d1a90100fa057f4b1248ff2b957427b109ba2d3945ac4501"),
}
CONSUMER = "openapi_schema_validator-0.6.3-py3-none-any.whl"
CONSUMER_URL = "https://files.pythonhosted.org/packages/21/c6/ad0fba32775ae749016829dace42ed80f4407b171da41313d1a3a5f102e4/" + CONSUMER
CONSUMER_SHA = "f3b9870f4e556b5a62a1c39da72a6b4b16f3ad9c73dc80084b1b11e74ba148a3"
ENDPOINTS = {
    "root": "/", "app": "/app", "meta": "/meta", "rate-limit": "/rate_limit",
    "repository": "/repos/{owner}/{repo}", "gist": "/gists/{gist_id}", "license": "/licenses/{license}",
    "issue": "/repos/{owner}/{repo}/issues/{issue_number}", "git-ref": "/repos/{owner}/{repo}/git/ref/{ref}",
    "language": "/repos/{owner}/{repo}/languages", "readme": "/repos/{owner}/{repo}/readme",
    "organization": "/orgs/{org}", "release": "/repos/{owner}/{repo}/releases/latest",
    "thread": "/notifications/threads/{thread_id}", "caches": "/repos/{owner}/{repo}/actions/caches",
}


def sha(body):
    return sha256(body).hexdigest()


def dump(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def typed(value):
    if isinstance(value, dict):
        return "object", {key: typed(item) for key, item in value.items()}
    if isinstance(value, list):
        return "array", [typed(item) for item in value]
    if type(value) in (int, float):
        return "number", Decimal(str(value))
    return type(value).__name__, value


def artifact(path, url, expected, limit):
    if not path.exists():
        with urlopen(url, timeout=60) as incoming:
            body = incoming.read(limit + 1)
        if len(body) > limit or sha(body) != expected:
            raise ValueError(f"source digest mismatch: {path.name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    body = path.read_bytes()
    if sha(body) != expected:
        raise ValueError(f"cached source digest mismatch: {path.name}")
    return body


def response(document, endpoint):
    media = document["paths"][endpoint]["get"]["responses"]["200"]["content"]["application/json"]
    [ref] = media["schema"].values()
    if set(media["schema"]) != {"$ref"} or not ref.startswith("#/") or "%" in ref:
        raise ValueError(f"{endpoint}: no supported local response schema")
    if "examples" in media:
        key, example = sorted(media["examples"].items())[0]
        if "$ref" in example:
            locator = example["$ref"]
            example = resolve_pointer(document, locator[1:])
        else:
            locator = None
        return ref, key, locator, example["value"]
    return ref, None, None, media["example"]


def run_flow(arguments, mode, payload):
    return subprocess.run(
        ["node", str(HERE / "flow.mjs"), mode, str(arguments.out)], input=dump(payload).encode(),
        timeout=120, cwd=HERE.parents[3], check=True, capture_output=True,
    ).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--source", type=Path, default=Path("runs/lm-mix-held/source"))
    parser.add_argument("--tools", type=Path, default=Path("runs/lm-mix-held/toolchain"))
    parser.add_argument("--restore", action="store_true", help="restore the exact published held stages")
    parser.add_argument("--grade", nargs=2, metavar=("STAGE", "ARTIFACT"),
                        help="replace interpreter, generator, compiler, or target, then grade native observations")
    parser.add_argument("--reference", choices=ENDPOINTS, help="grade one static program on all held documents")
    args = parser.parse_args()
    candidate = None
    if args.grade:
        stage, source = args.grade
        if stage not in {"interpreter", "generator", "compiler", "target"}:
            parser.error("unknown grade stage")
        if args.restore or (stage == "target" and not args.reference):
            parser.error("--grade cannot restore stages, and target grading requires --reference")
        raw = Path(source).read_bytes()
        candidate = {"stage": stage, "sha256": sha(raw)}
        candidate_artifact = raw.decode() if stage == "interpreter" and Path(source).suffix == ".cjs" else json.loads(raw)
    elif args.reference:
        parser.error("--reference is only available with --grade")
    default = "candidate" if candidate else "qualified"
    args.out = (args.out or Path("runs/lm-mix-held") / default).resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    file = args.tools.resolve() / CONSUMER
    artifact(file, CONSUMER_URL, CONSUMER_SHA, 100_000)
    sys.path.insert(0, str(file))
    from openapi_schema_validator import OAS30ReadValidator

    docs = {}
    docs_path = []
    for name, (source, expected) in DOCUMENTS.items():
        file = args.source.resolve() / f"{name}.json"
        docs[name] = json.loads(artifact(file, BASE + source, expected, 18_000_000))
        docs_path.append(str(file))
    endpoints = {args.reference: ENDPOINTS[args.reference]} if args.reference else ENDPOINTS
    refs = {name: response(docs["github"], endpoint)[0] for name, endpoint in endpoints.items()}
    if len(set(refs.values())) != len(refs):
        raise ValueError("the panel must cover distinct static schema references")

    # The stage receives the original program strings only. Its working worlds
    # never receive full OpenAPI documents, examples, or the native oracle.
    if args.restore:
        evidence = HERE / "evidence"
        archive = evidence / "stages.tar.xz"
        release = json.loads((evidence / "release.json").read_bytes())
        if sha(archive.read_bytes()) != release["stages_archive_sha256"]:
            raise ValueError("portable stages archive digest changed")
        with tarfile.open(archive) as source:
            source.extractall(args.out, filter="data")
    try:
        if not args.restore:
            run_flow(args, "compile", {"refs": refs, "candidate": {**candidate, "artifact": candidate_artifact}
                                      if candidate else None})
        observed = json.loads(run_flow(args, "apply", {"refs": refs, "docs": docs_path, "controls": not candidate}))
    except subprocess.CalledProcessError as error:
        failure = error.stderr.decode(errors="replace").strip()
        if not candidate or "bwrap:" in failure:
            raise RuntimeError(failure) from error
        if "unexpected static binding" in failure:
            failure = "unexpected static binding"
        report = {"candidate": candidate, "passed": False, "stage_error": failure, "scored_worlds": 0}
        (args.out / "grade.json").write_text(json.dumps(report, indent=2) + "\n")
        print(dump(report))
        return 1
    staged = json.loads((args.out / "stages.json").read_bytes())

    bank = []
    controls = []
    grade = []
    for name, endpoint in endpoints.items():
        results = observed["results"][name]
        for index, (version, document) in enumerate(docs.items()):
            ref, key, locator, example = response(document, endpoint)
            if ref != refs[name]:
                raise ValueError(f"{name}: the held document changed its native reference")
            expected_schema = resolve_pointer(document, ref[1:])
            source_schema = results["encoded"][index]
            actual_schema = results["target"][index]
            section = {"value": expected_schema}
            source_match = typed(source_schema) == typed(section)
            target_match = typed(actual_schema) == typed(section)
            # The consumer receives the resolved schema, with the original
            # OpenAPI components available to its ordinary $ref implementation.
            def consume(schema):
                validator = OAS30ReadValidator({"allOf": [schema], "components": document["components"]},
                                               registry=Registry())
                errors = [{"keyword": err.validator, "instance_path": list(err.absolute_path),
                           "schema_path": list(err.absolute_schema_path)} for err in validator.iter_errors(example)]
                return {"valid": not errors, "diagnostics": sorted(errors, key=dump)}
            expected = consume(expected_schema)
            try:
                consumer = consume(actual_schema["value"]) if "value" in actual_schema else None
            except (TypeError, ValueError, AttributeError):
                if not candidate:
                    raise
                consumer = None
            consumer_match = consumer == expected
            if candidate:
                grade.append({"program": name, "document": version, "interpreter_matches": source_match,
                              "target_matches": target_match, "consumer_matches": consumer_match})
                continue
            if not (source_match and target_match and consumer_match):
                raise ValueError(f"{name}/{version}: interpreter, target, or consumer differs from native")
            bank.append({
                "id": f"github-openapi/{version}/{name}", "split": "dev",
                "fixture": {"document": version, "endpoint": endpoint, "method": "get", "status": "200",
                            "media_type": "application/json", "example": key, "example_reference": locator,
                            "reference": ref},
                "observable": {"schema_sha256": sha(dump(expected_schema).encode()), "consumer": expected},
                "provenance": {"repository": REPOSITORY, "revision": REVISION, "license": "MIT",
                               "path": DOCUMENTS[version][0], "sha256": DOCUMENTS[version][1]},
            })
            if name == "root":
                wrong = consume(observed["wrong_target"][index]["value"])
                if wrong == expected:
                    raise ValueError("wrong target reached the same native consumer observation")
                controls.append({"document": version, "correct": expected["valid"], "wrong": wrong["valid"]})
    if candidate:
        passed = all(all(row[field] for field in ("interpreter_matches", "target_matches", "consumer_matches"))
                     for row in grade)
        report = {"candidate": candidate, "passed": passed, "scored_worlds": len(grade), "worlds": grade,
                  "artifacts": staged["stages"]}
        (args.out / "grade.json").write_text(json.dumps(report, indent=2) + "\n")
        print(dump({key: report[key] for key in ("candidate", "passed", "scored_worlds")}))
        return int(not passed)
    raw = "".join(dump(row) + "\n" for row in bank).encode()
    if args.restore and sha(raw) != release["case_bank_sha256"]:
        raise ValueError("portable replay changed the held consumer observations")
    (args.out / "development.jsonl").write_bytes(raw)
    report = {
        **staged, "split": "dev", "repository": REPOSITORY, "revision": REVISION, "documents": DOCUMENTS,
        "distinct_static_references": len(refs), "case_count": len(bank),
        "target_executions": len(bank), "encoded_interpreter_executions": len(bank),
        "native_example_validation_passes": sum(row["observable"]["consumer"]["valid"] for row in bank),
        "native_example_validation_rejections": sum(not row["observable"]["consumer"]["valid"] for row in bank),
        "case_bank_sha256": sha(raw), "wrong_target_actual_consumer": controls,
        "consumer": {
            "package": "openapi-schema-validator", "revision": "140092da18d0c994c7b766a5f0e07d4c795f7c0f",
            "version": importlib.metadata.version("openapi-schema-validator"), "wheel_sha256": CONSUMER_SHA,
            "jsonschema_version": importlib.metadata.version("jsonschema"),
            "jsonpointer_version": importlib.metadata.version("jsonpointer"),
        },
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(dump({key: report[key] for key in ("distinct_static_references", "case_count", "native_example_validation_passes",
                                             "native_example_validation_rejections", "wrong_target_actual_consumer")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
