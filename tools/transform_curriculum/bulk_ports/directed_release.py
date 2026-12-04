"""Publish additional directions and replay actual target artifacts against order controls."""
import argparse
import base64
import gzip
import json
from pathlib import Path
import tempfile

from collect import DEFAULT, ROOT, dump, save, sha, store_rows
from tinker_multimodal import repo_snapshot
from tinker_multimodal.repo_artifact import checkout
from tinker_multimodal.transform_cli import verify

HERE = Path(__file__).resolve().parent


def members(store, handle):
    descriptor = handle["artifact_id"].removeprefix("sha256:")
    manifest = handle["tree_sha256"]
    return {descriptor, manifest, *(val for _, _, kind, val in repo_snapshot.load_json(store, manifest) if kind == "file")}


def order_control(cases):
    for case in cases:
        batch = json.loads(base64.b64decode(case["stdin"]))
        expected = json.loads(base64.b64decode(case["expected"]["stdout"]))
        for i in range(1, len(batch)):
            if dump(expected[i]) != dump(expected[0]):
                batch[0], batch[i] = batch[i], batch[0]
                return {**case, "stdin": base64.b64encode(dump(batch).encode()).decode()}
    raise ValueError("could not construct a discriminating input-order control")


def archive(out, parent):
    report = json.loads((out / "observed.json").read_bytes())
    rows = {r["id"]: r for r in map(json.loads, (out / "train.jsonl").read_text().splitlines())}
    known = {r["id"].removeprefix("bulk-ports/") for r in map(json.loads, parent.read_text().splitlines())}
    new = [r for k, r in sorted(rows.items()) if k.removeprefix("directed/") not in known]
    path = out / "additional-train.jsonl"
    store_rows(path, new)
    report["exports"]["additional"] = sha(path.read_bytes())
    report["additional_routes"] = len(new)
    keys = set()
    for route in report["routes"]:
        keys.update(members(out / "artifacts", route["artifact"]))
    data = {}
    for key in sorted(keys):
        raw = (out / "artifacts" / key).read_bytes()
        if sha(raw) != key:
            raise ValueError("corrupt artifact blob")
        data[key] = base64.b64encode(raw).decode()
    archive = out / "reference-artifacts.json.gz"
    archive.write_bytes(gzip.compress(dump(data).encode(), mtime=0))
    report["reference_archive_sha256"] = sha(archive.read_bytes())
    save(out / "directed-observed.json", report)
    return report


def replay(archive, rows_path, report):
    if sha(archive.read_bytes()) != report["reference_archive_sha256"]:
        raise ValueError("wrong artifact archive")
    if sha(rows_path.read_bytes()) != report["exports"]["additional"]:
        raise ValueError("wrong training pool")
    rows = {row["id"]: row for row in map(json.loads, rows_path.read_text().splitlines())}
    observations = []
    with tempfile.TemporaryDirectory() as tmp:
        store = Path(tmp)
        for key, encoded in json.loads(gzip.decompress(archive.read_bytes())).items():
            data = base64.b64decode(encoded, validate=True)
            if sha(data) != key:
                raise ValueError("invalid archive blob")
            (store / key).write_bytes(data)
        for route in report["routes"]:
            if route["id"] not in rows:
                continue
            row = rows[route["id"]]
            v = row["verifier"]
            case = order_control(v["private_cases"])
            with checkout(store, route["artifact"]["artifact_id"]) as (metadata, _):
                if metadata != route["artifact"]:
                    raise ValueError("descriptor mismatch")
            positive = verify(store, route["artifact"], v["public_cases"] + v["private_cases"])
            negative = verify(store, route["artifact"], [case])
            passed = positive["passed"] and not negative["passed"] and negative.get("mismatch") == ["stdout"]
            if not passed:
                raise ValueError(f"{row['id']}: restored oracle or input-order control failed")
            observations.append({"id": row["id"], "hidden_order_control_rejected": True,
                                 "native_batches": positive["verified_cases"]})
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "replay"])
    parser.add_argument("--out", type=Path, default=ROOT / "runs/directed-native-ports")
    parser.add_argument("--archive", type=Path, default=HERE / "directed-artifacts.json.gz")
    args = parser.parse_args()
    if args.action == "pack":
        report = archive(args.out, DEFAULT / "curriculum/train.jsonl")
        print(report["additional_routes"], report["exports"])
    else:
        report = json.loads((HERE / "directed-observed.json").read_bytes())
        result = replay(args.archive, args.out / "additional-train.jsonl", report)
        save(args.out / "replay.json", {"controls_rejected": len(result), "routes": result})
        print(len(result))


if __name__ == "__main__":
    main()
