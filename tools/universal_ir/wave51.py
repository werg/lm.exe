"""Reproduce the PNG no-code operator on a genuine Kaitai schema and upstream images."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import zlib

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"training"))
from tinker_multimodal.pseudo_notation import pack, unpack
from tinker_multimodal.pseudo_runner import run

SCHEMA_REV = "7b411518edba02593a4a0d675156118b6a86a6a5"
DATA_REV = "192178cf90a83fedccbab80c1f067c29cac6a697"


def git_blob(cache, remote, revision, path):
    if not (cache/".git").exists():
        cache.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(cache)], check=True)
    git = ["git", "-C", str(cache)]
    if subprocess.run([*git, "cat-file", "-e", revision+"^{commit}"], capture_output=True).returncode:
        subprocess.run([*git, "fetch", "-q", "--depth=1", remote, revision], check=True, timeout=180)
    return subprocess.check_output([*git, "show", revision+":"+path])


def png_module(schema):
    # This adapter exposes the Wave 51 fields of the fixed-layout IHDR prefix.
    # Later chunks and invalid-file diagnostics are outside the projection.
    if schema["meta"]["endian"] != "be":
        raise ValueError("Unsupported byte order")
    fields, offset = {}, 0

    def visit(sequence):
        nonlocal offset
        for field in sequence:
            name = field["id"]
            if "contents" in field:
                raw = field["contents"]
                data = raw.encode() if isinstance(raw, str) else bytes(raw)
                fields[name] = (offset, len(data), data.hex())
                offset += len(data)
            elif field.get("type") == "ihdr_chunk":
                visit(schema["types"]["ihdr_chunk"]["seq"])
            else:
                size = {"u4":4,"u1":1}[field["type"]]
                fields[name] = (offset, size, None)
                offset += size

    seq = schema["seq"]
    stop = next(i for i, f in enumerate(seq) if f["id"] == "chunks")
    visit(seq[:stop])
    def number(key):
        start, size, _ = fields[key]
        return f"bytes.readUIntBE({start}, {size})"

    start, size, signature = fields["magic"]
    t, length, _ = fields["ihdr_type"]
    crc, width, _ = fields["ihdr_crc"]
    props = {"signature_valid":f"bytes.toString('hex', {start}, {start+size}) === '{signature}'",
             "chunk_type":f"bytes.toString('ascii', {t}, {t+length})", "chunk_length":number("ihdr_len"),
             **{key:number(key) for key in ("width","height","bit_depth","color_type")},
             "crc32_hex":f"bytes.toString('hex', {crc}, {crc+width})"}
    expression = ", ".join(f"{key}: {value}" for key,value in props.items())
    source = "module.exports = function(hex) { const bytes = Buffer.from(hex, 'hex'); return {" + expression + "}; };"
    return run("compile", source=source), offset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"runs/universal-ir-wave51")
    parser.add_argument("--rows", type=Path, default=ROOT/"runs/wave51-code-as-reasoning-step/train.jsonl")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    schema = git_blob(ROOT/"runs/transform-sources/kaitai-formats", "https://github.com/kaitai-io/kaitai_struct_formats.git",
                      SCHEMA_REV, "image/png.ksy")
    ir, size = png_module(yaml.safe_load(schema))
    compact = pack(ir)
    if unpack(compact) != ir:
        raise ValueError("IR codec round trip failed")
    notation = json.dumps(compact, separators=(",",":"), ensure_ascii=False)
    sha = hashlib.sha256(notation.encode()).hexdigest()
    outputs, failures = [], {}
    for line in args.rows.read_text().splitlines():
        row = json.loads(line)
        if row.get("split") != "train" or row.get("metadata", {}).get("category") != "binary_png_rfc2083":
            continue
        try:
            path = row["metadata"]["oss_source_file"]
            data = git_blob(ROOT/"runs/tinker-num-real-data/raw_repos/vega-datasets", "https://github.com/vega/vega-datasets.git",
                            DATA_REV, path)
            message = next(m["content"] for m in row["messages"] if m["role"] == "user")
            visible = bytes.fromhex(re.search(r"Hex bytes: `([a-fA-F0-9]+)`", message)[1])
            if visible != data[:size]:
                raise ValueError("Prompt bytes differ from pinned asset")
            with Image.open(io.BytesIO(data)) as image:
                dims = image.size
                image.verify()
            result = run("apply-one", ir=unpack(compact), args=[visible.hex()])
            if result != row["verifier"]["expected"] or (result["width"],result["height"]) != dims:
                raise ValueError("IR disagrees with native image/row")
            if result["crc32_hex"] != f"{zlib.crc32(visible[12:-4]):08x}":
                raise ValueError("Chunk checksum disagrees with zlib")
            damaged = bytearray(visible)
            damaged[19] ^= 1
            if run("apply-one", ir=ir, args=[damaged.hex()]) == result:
                raise ValueError("Width mutation was undetected")
            outputs.append({**row, "verified_pseudo_scaffold": {
                "notation": notation, "sha256": sha, "format":"lm.pseudo/1-positional", "operator":"read_png_ihdr",
                "schema_revision":SCHEMA_REV, "data_revision":DATA_REV, "schema_sha256":hashlib.sha256(schema).hexdigest(),
                "input_sha256":hashlib.sha256(visible).hexdigest(), "asset_sha256":hashlib.sha256(data).hexdigest()}})
        except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as error:
            failures[row["id"]] = str(error)
    from build import save
    save(args.out/"train.jsonl", "".join(json.dumps(r)+"\n" for r in outputs))
    save(args.out/"audit.json", json.dumps({"verified":[r["id"] for r in outputs], "failures":failures,
                                          "ir_json_bytes":len(json.dumps(ir,separators=(",",":")).encode()),
                                          "ir_positional_bytes":len(notation.encode())}, indent=2))
    print(len(outputs), "verified", failures)
    return int(bool(failures) or not outputs)


if __name__ == "__main__":
    raise SystemExit(main())
