"""Rebuild reusable project-held evaluation rows and reject an input permutation per target."""
from pathlib import Path
import json
import tempfile
import time

from course import batch, faithful_target, task
from native import HERE, OUT, HELD, collect, contract, decode, encode, json_bytes, key, save, sha256
from tinker_multimodal import transform_script
from tinker_multimodal.repo_artifact import publish, checkout
from tinker_multimodal.transform_cli import build_native, verify_cases


def main():
    sources, official, held, answers, reports = collect()
    if {r["query"] for r in official} & {r["query"] for r in held}:
        raise ValueError("held inputs cross into the training verifier")
    rows, graded, errors = [], {}, {}
    for src in sources:
        for dst in sources:
            if src == dst:
                continue
            native = answers[src]
            world = reports[src]["world"]
            panels = [batch(held[i:i+48], native, world) for i in range(0, len(held), 48)]
            row = task(src, dst, sources[src], panels[:1], panels[1:], repair=False)
            row.update(split="dev", id=row["id"]+"/tzdb", task_id=row["id"]+"/tzdb", provenance=[*row["provenance"], HELD])
            files = faithful_target(src, dst, sources[dst])
            ident = key([files, contract(dst), panels])
            cache = OUT/"held-targets"/(ident + ".json")
            if cache.exists():
                graded[ident] = json.loads(cache.read_bytes())
            if ident not in graded:
                with tempfile.TemporaryDirectory() as work:
                    root = Path(work)/"target"
                    for name, body in files.items():
                        path = root/name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(body)
                    store = Path(work)/"store"
                    handle = publish(root, store, **contract(dst))
                    bad = dict(panels[-1])
                    bad["stdin"] = encode(("\n".join(reversed(decode(bad["stdin"]).splitlines()))+"\n").encode())
                    try:
                        with checkout(store, handle["artifact_id"]) as (spec, restored):
                            for attempt in range(3):
                                try:
                                    program = (build_native(restored, spec) if spec["build_cmd"]
                                               else transform_script.prepare(restored, spec))
                                    break
                                except (ValueError, RuntimeError) as err:
                                    if attempt == 2 or "resource temporarily unavailable" not in str(err).lower():
                                        raise
                                    time.sleep(4 * (attempt + 1))
                            good = verify_cases(program, panels, False, None, {})
                            control = verify_cases(program, [bad], False, None, {})
                            if not good["passed"] or control.get("mismatch") != ["stdout"]:
                                raise ValueError("held native or wrong-order control failed")
                    except (OSError, ValueError, RuntimeError) as err:
                        errors[f"{src}/{dst}"] = str(err)
                        continue
                    graded[ident] = {"artifact":handle, "inputs":len(held), "batches":good["verified_cases"],
                                     "wrong_order_rejected":True}
                    save(cache, json_bytes(graded[ident]))
            rows.append(row)
    if errors:
        save(OUT/"held-errors.json", json_bytes(errors))
        raise ValueError("Incomplete held verification, see held-errors.json")
    data = b"".join(json_bytes(r) for r in rows)
    save(OUT/"dev.private.jsonl", data)
    receipt = {"dev_rows":len(rows), "dev_sha256":sha256(data).hexdigest(),
               "held_lineage":HELD, "verified_distinct_target_panels":len(graded), "observations":graded}
    save(HERE/"held-observed.json", json_bytes(receipt))
    print(len(rows), len(graded), len(held))


if __name__ == "__main__":
    main()
