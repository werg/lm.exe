"""Freeze the execution-first operator pilot's train files independently of mutable builder output."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

ROOT=Path(__file__).resolve().parents[2]
SOURCES={"native-jq":"operational-jq/train.jsonl", "jq-encode":"jq-induction-visible/train.jsonl",
         "active-problems":"jq-active/train.jsonl","active-replay":"jq-active/reference-train.jsonl",
         "sampled-semantics":"jq-kernel/reference-train.jsonl","mp-states":"operational-scheme-mp/train.jsonl",
         "native-families":"operational-semantics-farm/train.jsonl","sql-states":"operational-sqlite/train.jsonl"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"runs/operator-active-inputs")
    options=parser.parse_args()
    manifest={}
    options.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=options.out.parent) as tmp:
        target=Path(tmp)/"inputs"
        target.mkdir()
        for name,src in SOURCES.items():
            raw=(ROOT/"runs"/src).read_bytes()
            rows=[json.loads(line) for line in raw.splitlines() if line.strip()]
            if not rows or any(r["split"]!="train" or r.get("passed") is False for r in rows):
                raise ValueError(f"{name} contains unqualified rows")
            if len({r["id"] for r in rows})!=len(rows):raise ValueError(f"duplicate IDs in {src}")
            if name=="active-problems" and any(r["sealed_query_projects"]!=["jqlang/jq"] for r in rows):
                raise ValueError("foreign blind query in active training")
            (target/(name+".jsonl")).write_bytes(raw)
            manifest[name]={"source":src,"rows":len(rows),"sha256":hashlib.sha256(raw).hexdigest()}
        (target/"manifest.json").write_text(json.dumps(manifest,indent=2))
        if options.out.exists():
            if any(not (options.out/p.name).is_file() or p.read_bytes()!=(options.out/p.name).read_bytes() for p in target.iterdir()):
                raise ValueError("existing frozen input set differs; select a new output directory")
        else:target.rename(options.out)
    print(json.dumps({n:r["rows"] for n,r in manifest.items()}))

if __name__=="__main__":
    main()
